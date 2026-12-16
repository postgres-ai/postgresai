# pg_stat_statements macro triage

Macro optimization ranks the whole workload first to choose the query groups with the highest impact before running `EXPLAIN` on individual statements.

## The three derived metrics (`dM/dt`, `dM/dc`, `%M`)

Most `pg_stat_statements` counters (`calls`, `plans`, `total_plan_time`, `total_exec_time`, `rows`, `shared_blks_hit`, `shared_blks_read`, `shared_blks_dirtied`, `wal_bytes`) are cumulative. Take two snapshots over an interval `dt` and compute three derivatives for each metric `M`:

1. **`dM/dt` (rate/sec) for resource load:**
   - `calls / dt`: QPS; `(total_plan_time + total_exec_time) / dt`: active server seconds per wall second (CPU, lock, I/O waits).
   - `(shared_blks_hit + shared_blks_read) / dt`: logical buffer flow (x `block_size`, default 8 KiB, for MiB/s); `wal_bytes / dt`: WAL rate.
2. **`dM/dc` (average/call) for user latency:**
   - `(total_plan_time + total_exec_time) / nullif(calls, 0)`: mean total latency; `(shared_blks_hit + shared_blks_read) / nullif(calls, 0)`: mean buffer visits.
   - `total_plan_time / nullif(plans, 0)`: mean planning-event time (requires `track_planning = on`, `off` by default; `total_plan_time / nullif(calls, 0)` is amortized planning cost per call).
   - `rows / nullif(calls, 0)`: mean rows returned (high values on OLTP often expose missing `LIMIT`).
3. **`%M` (workload share) to prioritize:** filter `toplevel = true` so nested statements are not double-counted; target groups holding >20% of total time, buffers, dirtied blocks, or WAL.

## Critical caveats

- **Failed/timed-out queries are invisible:** statements aborted by `statement_timeout`, `lock_timeout`, or errors do **not** increment `calls`, `total_exec_time`, or `rows` (with `track_planning = on`, a query that plans then fails can still show `plans > 0, calls = 0`). Check logs and `pg_stat_activity`.
- **`shared_blks_read` is not pure disk I/O:** many `shared_buffers` misses hit the OS page cache. Pair with `shared_blk_read_time` (`track_io_timing = on`), `pg_stat_io`, or `pg_stat_kcache`.
- **Buffer counts are visits, not distinct pages:** hitting one page 100 times adds 100 to `shared_blks_hit`.
- **In-flight queries and evictions:** check `pg_stat_activity` (join `query_id`) for active queries; raise `pg_stat_statements.max` if `pg_stat_statements_info.dealloc` climbs.

## Server vs extension version differences (PG 17, 18, 19)

New columns require both the server major version and `ALTER EXTENSION pg_stat_statements UPDATE;`. Check versions, `track_planning`, and eviction health first:

```sql
-- verify: pg17+ (catalog)
select
  e.extversion,
  current_setting('pg_stat_statements.track_planning') as track_planning,
  i.dealloc, i.stats_reset, clock_timestamp() - i.stats_reset as stats_age
from pg_extension e
cross join pg_stat_statements_info i
where e.extname = 'pg_stat_statements';
```

- **PG 17 (ext 1.11):** renamed `blk_read_time`/`blk_write_time` to `shared_blk_*_time`, added `local_blk_*_time`, `stats_since`, `minmax_stats_since`.
- **PG 18 (ext 1.12):** added `parallel_workers_to_launch`, `parallel_workers_launched`, `wal_buffers_full`, plus list squashing for both inline literals (`IN (1, 2, 3)` and `IN (1, 2, 3, 4)`) and `PARAM_EXTERN` parameter lists (`IN ($1, $2)` and `IN ($1, $2, $3, $4)`), folding them into one `queryid`.
- **PG 19 (ext 1.13):** added `generic_plan_calls` and `custom_plan_calls`. PG 19 also sets `jit = off` by default (a server GUC change affecting baseline timings).

## Two-snapshot workload diff pattern

If `pgai mon sql` (`postgresai`) is available, query historical deltas directly. Otherwise, capture two `clock_timestamp()` snapshots in `psql` keyed on `(dbid, userid, queryid, toplevel)` while guarding against `stats_reset` and `dealloc` (`CREATE TEMP VIEW` / `CREATE TEMP TABLE` fail on read-only standbys with `25006`; diff snapshots client-side on replicas):

```sql
-- verify: pg17+ (catalog)
-- Step 1: create reusable snapshot view and capture baseline ('before')
drop table if exists pg_temp.pgss_snaps;
create or replace temp view pgss_now as
select
  clock_timestamp() as snap_ts, i.stats_reset, i.dealloc,
  s.dbid, s.userid, s.queryid, s.toplevel, s.stats_since,
  s.calls, s.plans, s.total_plan_time, s.total_exec_time,
  s.rows, s.shared_blks_hit, s.shared_blks_read,
  s.shared_blk_read_time, s.wal_bytes, s.query
from pg_stat_statements s
cross join pg_stat_statements_info i;

create temp table pgss_snaps as select 'before'::text as label, * from pgss_now;

-- Wait N minutes under representative load, then run Step 2:
insert into pgss_snaps select 'after', * from pgss_now;

with bounds as (
  select
    extract(epoch from (max(snap_ts) filter (where label = 'after')
      - min(snap_ts) filter (where label = 'before'))) as dt_sec,
    (max(stats_reset) filter (where label = 'after')
      is distinct from max(stats_reset) filter (where label = 'before')) as reset_occurred,
    max(dealloc) filter (where label = 'after')
      - min(dealloc) filter (where label = 'before') as dealloc_delta
  from pgss_snaps
),
delta as (
  select
    s2.dbid, s2.userid, s2.queryid, s2.toplevel, s2.query,
    s2.calls - coalesce(s1.calls, 0) * f.same as d_calls,
    s2.plans - coalesce(s1.plans, 0) * f.same as d_plans,
    s2.total_plan_time - coalesce(s1.total_plan_time, 0) * f.same as d_plan_ms,
    s2.total_exec_time - coalesce(s1.total_exec_time, 0) * f.same as d_exec_ms,
    s2.rows - coalesce(s1.rows, 0) * f.same as d_rows,
    (s2.shared_blks_hit + s2.shared_blks_read)
      - coalesce(s1.shared_blks_hit + s1.shared_blks_read, 0) * f.same as d_blks,
    s2.shared_blk_read_time - coalesce(s1.shared_blk_read_time, 0) * f.same as d_read_ms,
    s2.wal_bytes - coalesce(s1.wal_bytes, 0) * f.same as d_wal_bytes
  from pgss_snaps s2
  left join pgss_snaps s1
    on s1.label = 'before'
   and (s1.dbid, s1.userid, s1.queryid, s1.toplevel)
     = (s2.dbid, s2.userid, s2.queryid, s2.toplevel)
  cross join lateral (
    select (s1.queryid is not null and s2.stats_since is not distinct from s1.stats_since)::int as same
  ) f
  where s2.label = 'after' and s2.toplevel
),
filtered as (select * from delta where d_calls > 0),
totals as (
  select nullif(sum(d_plan_ms + d_exec_ms), 0) as all_ms, nullif(sum(d_blks), 0) as all_blks
  from filtered
)
select
  d.dbid, d.userid, d.queryid, b.reset_occurred, b.dealloc_delta,
  d.d_calls as calls,
  round((100.0 * (d.d_plan_ms + d.d_exec_ms) / t.all_ms)::numeric, 1) as time_pct,
  round(((d.d_plan_ms + d.d_exec_ms) / 1000.0 / greatest(b.dt_sec, 0.001))::numeric, 3) as sec_per_sec,
  round(((d.d_plan_ms + d.d_exec_ms) / nullif(d.d_calls, 0))::numeric, 2) as mean_ms,
  round((d.d_plan_ms / nullif(d.d_plans, 0))::numeric, 2) as mean_per_plan_ms,
  round((d.d_plan_ms / nullif(d.d_calls, 0))::numeric, 2) as plan_ms_per_call,
  round((d.d_rows::numeric / nullif(d.d_calls, 0)), 1) as rows_per_call,
  round((d.d_blks::numeric / nullif(d.d_calls, 0)), 1) as blks_per_call,
  round((100.0 * d.d_blks / t.all_blks)::numeric, 1) as blks_pct,
  round(d.d_read_ms::numeric, 1) as io_read_ms,
  pg_size_pretty(d.d_wal_bytes) as d_wal_size,
  left(regexp_replace(d.query, '\s+', ' ', 'g'), 80) as query_preview
from filtered d
cross join bounds b
cross join totals t
order by (d.d_plan_ms + d.d_exec_ms) desc
limit 20;
```

On PG 19+ (extension 1.13+), inspect generic vs custom plan splits directly:

```sql
-- verify: pg19+ (catalog)
select
  queryid,
  calls,
  generic_plan_calls,
  custom_plan_calls,
  round((100.0 * generic_plan_calls / nullif(calls, 0))::numeric, 1) as generic_pct,
  round((total_exec_time / nullif(calls, 0))::numeric, 2) as mean_exec_ms,
  left(regexp_replace(query, '\s+', ' ', 'g'), 80) as query_preview
from pg_stat_statements
where generic_plan_calls > 0
order by generic_plan_calls desc
limit 20;
```

## Choosing the next action

- High `calls/sec` with low `mean_ms` (<1 ms): fix application chatty loops (N+1, caching, batching) rather than tuning SQL.
- High `mean_per_plan_ms` or `plan_ms_per_call` relative to `mean_ms`: inspect over-indexing, partition count, and prepared statements.
- High `blks_per_call` or `mean_ms`: run `EXPLAIN (ANALYZE, BUFFERS)` on representative parameters.
- High `wal_bytes` or `shared_blks_dirtied`: inspect write amplification, non-HOT `UPDATE`s, and redundant indexes.
