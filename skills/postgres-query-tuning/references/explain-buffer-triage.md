# EXPLAIN (ANALYZE, BUFFERS) triage

Use `EXPLAIN (ANALYZE, BUFFERS)` for single-query tuning. Evaluate buffer visits alongside wall-clock latency, temp I/O, and worker counts.

## Request buffers, settings, and safety

Run `EXPLAIN` with `ANALYZE`, `BUFFERS`, `SETTINGS`, and `WAL` (`WAL` catches surprise write amplification as well as hint-bit full-page image WAL writes even on `SELECT` after a checkpoint). In PG 18+, `EXPLAIN ANALYZE` enables `BUFFERS` by default (`BUFFERS FALSE` disables it); passing `BUFFERS` explicitly works across PG 17, 18, and 19:

```sql
explain (analyze, buffers, settings, wal)
select id, status, created_at
from orders
where account_id = 42
  and status = 'open'
order by created_at desc
limit 20;
```

**Execution safety:** `EXPLAIN ANALYZE` **executes** the statement. `statement_timeout` does not stop writes that finish before timeout. Even inside `BEGIN; EXPLAIN (ANALYZE, BUFFERS, WAL) ...; ROLLBACK;`, rollback cannot undo sequence consumption, generated WAL, locks already held, or external side effects from triggers or functions (a volatile `SELECT` carries the same risk). Default to plain `EXPLAIN` on production, and run mutating `EXPLAIN ANALYZE` only on an isolated restore or snapshot-pinned copy-on-write clone with external effects contained.

## Compare buffer visits and latency

Wall-clock time shifts with buffer/OS cache warmth, CPU contention, and storage latency. Buffer visits (`shared hit + shared read`) give a more stable measure of work done, but they are **neither strictly deterministic** (visibility-map state, concurrent writes, and parallel scheduling vary counts) **nor equal to physical disk bytes** (repeated hits on one 8 KiB page count multiple times, and `shared read` can hit the OS page cache). Report latency, temp I/O, and workers alongside buffers:

- Read `shared hit + shared read` on the top node (root totals include child nodes).
- Multiply total buffer visits by `block_size` (default 8 KiB) to gauge logical page volume (100,000 buffer visits = ~781 MiB processed).
- Aim to reduce buffer visits by orders of magnitude (for example, 50,000 down to 10), even if a warm-cache run finishes in 25 ms.
- On a disposable test clone, use `pg_buffercache_evict()` (PG 17+) or `pg_buffercache_evict_relation()` / `pg_buffercache_evict_all()` (PG 18+) to compare cold-cache and warm-cache plans without restarting PostgreSQL.

## High-signal plan diagnostics

Inspect plans bottom-up (innermost node first) and check six failure patterns:

### 1. High `Rows Removed by Filter`

If a node scans 500,000 rows to return 20 (`Rows Removed by Filter: 499980`), the index is missing a filter column or PostgreSQL picked a `Seq Scan`. Add the selective column to the index or create a partial index.

If you see `Rows Removed by Index Recheck` on a `Bitmap Heap Scan`, check for `Heap Blocks: lossy=...`. Lossy bitmaps happen when `work_mem` is too small for exact tuple pointers, forcing page-level rechecks.

### 2. Estimated vs actual row divergence and `CREATE STATISTICS`

Compare estimated `rows=<est>` against `actual rows=<act>` **per loop**. A 10x to 1000x mismatch drives wrong join order (`Nested Loop` over 200,000 rows instead of `Hash Join`) and wrong scan type. Common causes:

- Stale or missing statistics: run `ANALYZE table_name;` (especially right after `ADD COLUMN` or bulk loads).
- Non-sargable expressions (`WHERE lower(email) = ...`): rewrite the predicate or add an expression index and run `ANALYZE`.
- Skewed columns: raise `ALTER TABLE ... ALTER COLUMN ... SET STATISTICS` and run `ANALYZE`.
- **Correlated columns on the same table:** PostgreSQL assumes column independence by default, multiplying selectivities (`P(city) * P(zip_code)`). Create extended statistics (`dependencies` for functional correlation, `mcv` for combined equality frequencies) and run `ANALYZE`:

```sql
-- Skewed 2-column fixture (100k rows; city -> zip_code 1:1):
create temp table addresses_demo as
select
  g as id,
  'city_' || (g % 100) as city,
  'zip_' || (g % 100) as zip_code
from generate_series(1, 100000) g;

analyze addresses_demo;

-- Before: independence assumption estimates ~10 rows vs 1,000 actual:
explain (analyze, buffers)
select * from addresses_demo where city = 'city_1' and zip_code = 'zip_1';

create statistics addresses_demo_city_zip_stats (dependencies, mcv)
  on city, zip_code
  from addresses_demo;

analyze addresses_demo;

-- After: extended stats bring the estimate close to 1,000 rows:
explain (analyze, buffers)
select * from addresses_demo where city = 'city_1' and zip_code = 'zip_1';
```

**Applicability limit:** `CREATE STATISTICS` models columns and expressions within **one table** only (never cross-table joins). Fixing row estimates can also flip a warm-RAM `Nested Loop` to a slower `Hash Join` if `random_page_cost` is still `4.0`; re-check `EXPLAIN` after `ANALYZE`.

### 3. `loops` multiplier and PG 18 fractional `rows`

In `EXPLAIN ANALYZE`, `actual time` and `actual rows` are **per loop**. Compare `rows=<est>` directly against `actual rows` per loop; multiply `actual rows * loops` only to calculate **total emitted rows**:

- On PG 17, `actual rows` rounds to an integer, so `rows=0 loops=5000` can hide 2,000 emitted rows (0.4 per loop).
- On PG 18+, PostgreSQL prints fractional `rows` (such as `rows=0.40 loops=5000`), removing that rounding blind spot.
- Watch for high `loops` on the inner side of a `Nested Loop` with large buffer totals.

### 4. `Index Searches` (PG 18+)

PG 18 prints `Index Searches: N` on index scan nodes. Each search is a B-tree root-to-leaf descent: `Index Searches: 1` is one clean range scan; `Index Searches: 1200` on an `IN (...)` list or PG 18 Skip Scan signals repeated probes that a better leading composite key can collapse.

### 5. `Heap Fetches` on `Index Only Scan`

An `Index Only Scan` skips the heap only when the visibility map marks a page all-visible. High `Heap Fetches` signals autovacuum lag; tune per-table autovacuum thresholds or run `VACUUM`.

### 6. Planning memory, serialization, and disabled nodes

- `EXPLAIN (ANALYZE, BUFFERS, MEMORY)` (PG 17+) reports planner memory consumption.
- `EXPLAIN (ANALYZE, SERIALIZE)` (PG 17+) measures TOAST decompression and output serialization cost.
- On PG 18+, `Disabled: true` flags nodes forced despite `enable_* = off`.

## PG 19 additions: `EXPLAIN (ANALYZE, IO)` and plan advice

- **`EXPLAIN (ANALYZE, IO)`:** reports scan-node read-stream prefetch stats (`Prefetch: ...`) and I/O request counts, wait counts, sizes, and concurrency (`I/O: count=... waits=... size=... in-progress=...`), **not** storage wait time in ms; pair with `track_io_timing = on` + `BUFFERS` (`I/O Timings:`) to separate CPU time from storage wait time.
- **Other PG 19 `EXPLAIN` additions:** `EXPLAIN (ANALYZE, WAL)` adds WAL full-page image bytes (`fpi bytes` / `wal_fpi_bytes`, distinct from `wal_fpi` count), and `Memoize` nodes report hit-ratio estimates.
- **`pg_plan_advice` vs `pg_stash_advice`:**
  - **`pg_plan_advice`** is a loadable module (`shared_preload_libraries` or `LOAD 'pg_plan_advice'`). Run `EXPLAIN (PLAN_ADVICE)` to emit advice, and test hints via `SET pg_plan_advice.advice = '...';`.
  - **`pg_stash_advice`** builds on `pg_plan_advice` to persist and match stashed advice strings across sessions without changing application SQL.
  - **Advice lifecycle:** re-run `EXPLAIN (PLAN_ADVICE)` after applying advice to confirm each hint is matched/honored (not conflicting/ignored). Treat stashed advice as a temporary regression stabilizer, reset session tests, and **remove stale stash entries** once underlying statistics, indexes, or SQL are fixed:

```sql
-- Session-scoped test and reset (pg_plan_advice; INDEX_SCAN takes relation + index name):
set pg_plan_advice.advice = 'INDEX_SCAN(orders public.orders_account_id_idx)';
explain (plan_advice) select id from orders where account_id = 42;
reset pg_plan_advice.advice;

-- Remove a persisted stash entry (pg_stash_advice; pass the target query_id):
select pg_set_stashed_advice('stash_name', 1234567890, null);
```
