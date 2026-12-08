# work_mem, sort/hash spills, and PG 18/19 AIO

`work_mem` sets the memory ceiling per execution node for sorts, hash joins, hash aggregates, materializations, window aggregates, bitmap heap scans, and memoize caches. Setting it too low hurts query performance; setting it too high globally triggers Linux OOM kills.

## How each node responds to `work_mem` pressure

Not every execution node spills to disk the same way:

- **Temp-file spills (`Sort`, `Hash Join`, `HashAggregate`, `Material`, `WindowAgg`, `CTE Scan`):** when memory exceeds `work_mem` (or `hash_mem_multiplier * work_mem` for hash nodes, default `hash_mem_multiplier = 2.0`), PostgreSQL writes temporary files to disk (`temp_blks_written`, `Storage: Disk`).
- **Bitmap Heap Scan (lossy rechecks, no temp spill):** when exact tuple pointers exceed `work_mem`, the bitmap degrades to **lossy** page-level entries (`Heap Blocks: lossy=...`), forcing CPU rechecks of every tuple on those pages (`Rows Removed by Index Recheck`) instead of spilling a temp file.
- **Memoize (evictions and overflows, no temp spill):** when cached parameter results exceed `work_mem * hash_mem_multiplier`, `Memoize` **evicts** older entries or overflows instead of writing temp files. Watch `Evictions` and `Overflows` (and PG 19 hit-ratio estimates) in `EXPLAIN (ANALYZE, BUFFERS)`.

## Sizing global vs local `work_mem`

- Default `work_mem` is **`4MB`**.
- **Per-node, not per-query:** one query with 2 `Sort` nodes and 3 `Hash Join` nodes can allocate memory 5 separate times, and parallel workers (`max_parallel_workers_per_gather`) multiply allocations further.
- **Why simple formulas are only a rough upper bound:** dividing RAM by `max_connections * 4 to 5` omits `hash_mem_multiplier`, parallel worker multipliers, `autovacuum_work_mem` / `maintenance_work_mem`, per-backend overhead, and container/cgroup memory caps.
- **Practical sizing strategy:** size against the **effective memory limit** (cgroup cap or host RAM minus `shared_buffers`, OS cache, and autovacuum/maintenance headroom), measured **active concurrency**, and observed plan shapes. Keep global `work_mem` conservative (often `4MB` to `16MB` on high-concurrency OLTP behind a pooler like PgBouncer), then raise it **locally** per transaction or reporting role for measured spills, lossy bitmaps, or `Memoize` evictions. Re-check `EXPLAIN (ANALYZE, BUFFERS)` after raising `work_mem`: plan flips (such as `GroupAggregate` to `HashAggregate`) can be non-monotonic and slower if cache behavior worsens.

## Detecting and sizing temp-file spills

Follow this sequence before changing global `work_mem`:

1. **Check database-level spills (`pg_stat_database`):**

```sql
-- verify: pg17+ (catalog)
select
  datname,
  temp_files,
  pg_size_pretty(temp_bytes) as temp_size,
  pg_size_pretty(
    (temp_bytes / nullif(temp_files, 0))::bigint
  ) as avg_temp_file
from pg_stat_database
where datname = current_database();
```

2. **Find the exact spilling queries (`pg_stat_statements`):**

```sql
-- verify: pg17+ (catalog)
select
  queryid,
  calls,
  temp_blks_written,
  pg_size_pretty(temp_blks_written * current_setting('block_size')::bigint) as temp_written,
  round((total_exec_time / nullif(calls, 0))::numeric, 2) as mean_ms,
  left(regexp_replace(query, '\s+', ' ', 'g'), 90) as query_preview
from pg_stat_statements
where temp_blks_written > 0
order by temp_blks_written desc
limit 20;
```

3. **Log peak spill sizes carefully:** set `log_temp_files = '10MB'` (lower to `'1MB'` or `0` briefly only if log volume is safe) to measure peak individual temp file sizes.
4. **Optimize SQL and indexes first:** a missing composite index often causes an unnecessary multi-hundred-MB `Sort` that disappears once indexed.
5. **Raise `work_mem` locally before globally:** set higher limits only for heavy reporting queries or dedicated roles instead of exposing all OLTP sessions to OOM risk:

```sql
-- Per transaction (safest):
begin;
set local work_mem = '128MB';
-- run analytical query
commit;

-- Or per dedicated reporting role:
alter role analytics_ro set work_mem = '128MB';
```

To inspect memory usage inside the current session, query `pg_backend_memory_contexts`:

```sql
-- verify: pg17+ (catalog)
select
  name,
  level,
  pg_size_pretty(total_bytes) as total_size,
  pg_size_pretty(used_bytes) as used_size,
  pg_size_pretty(free_bytes) as free_size
from pg_backend_memory_contexts
order by total_bytes desc
limit 15;
```

## PG 18 `EXPLAIN` memory/disk visibility

In PG 17, `EXPLAIN (ANALYZE, BUFFERS)` showed memory vs disk usage on `Sort` and `Hash` nodes, leaving spills inside other nodes hidden. PG 18 adds explicit `Storage: Memory / Disk` and peak memory reporting to **`Material`**, **`WindowAgg`**, and **`CTE Scan`** nodes as well. Look for `Storage: Disk` on those nodes when diagnosing unexpected `temp_blks_written`.

## PG 18 and PG 19 asynchronous I/O (AIO)

Sequential scans, bitmap heap scans, and `VACUUM` benefit directly from PostgreSQL's Asynchronous I/O subsystem:

- **PG 18:**
  - `io_method` (`PGC_POSTMASTER`, requires restart): `'worker'` (default across platforms), `'io_uring'` (Linux builds with `liburing`), or `'sync'` (legacy fallback).
  - `io_workers` (PG 18 only, default `3`; `PGC_SIGHUP`, reloadable without restart): static pool of I/O worker processes. Raise modestly (for example, `6` to `12`) on fast NVMe systems with concurrent scan-heavy workloads.
  - `effective_io_concurrency` default increased from `1` (PG 17) to **`16`** (PG 18+), improving read-ahead on SSD/NVMe storage.
- **PG 19:** replaces static `io_workers` with dynamic worker scaling:
  - `io_min_workers` (default `2`), `io_max_workers` (default `8`), and `io_worker_idle_timeout`.
  - Scales I/O workers up automatically during heavy scan bursts and retires idle workers afterward.
- **Cold Bitmap Heap Scan caveat:** benchmark cold scans before keeping defaults: PG 18/19 `io_method = 'worker'` can run ~2x slower than `'sync'` on cold Bitmap Heap Scans until worker concurrency is tuned (`io_workers` on PG 18, `io_min_workers`/`io_max_workers` on PG 19) or `'io_uring'` is used on Linux.

Inspect current memory and AIO configuration, plus live AIO handles on PG 18+:

```sql
-- verify: pg17+ (catalog)
select name, setting, unit, context
from pg_settings
where name in (
  'work_mem', 'hash_mem_multiplier', 'temp_file_limit',
  'effective_io_concurrency', 'io_method', 'io_workers',
  'io_min_workers', 'io_max_workers'
)
order by name;
```

```sql
-- verify: pg18+ (catalog)
select *
from pg_aios
limit 20;
```
