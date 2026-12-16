# EXPLAIN (ANALYZE, BUFFERS) and plan flags

Inspect buffer visits alongside latency, temp I/O, and parallel worker counts when evaluating query plans. Wall-clock latency shifts with CPU speed, SSD throughput, and cache state, while buffer counts show how much page work PostgreSQL performed.

## Compare buffer visits alongside latency

In `EXPLAIN (ANALYZE, BUFFERS)`, each `shared hit` or `shared read` counts one 8 KiB buffer pool visit (at standard `block_size = 8192`). Keep two limits in mind when reading buffer counts:

- **Buffer visits are not distinct pages or physical disk bytes.** Visiting the same 8 KiB buffer 10 times prints `shared hit=10` (80 KiB of buffer accesses, not 80 KiB of unique data or disk transfer). OS page-cache hits and storage read-ahead also separate `shared read` from physical disk bytes.
- **Buffer visits are not strictly deterministic across runs.** Concurrent cache pressure, visibility-map coverage (`Heap Fetches`), and heap bloat change hit/read splits and total visits.

Optimize queries to lower total shared buffer visits (`hit + read`), and report **execution time, temp I/O, and parallel worker counts** alongside buffers so you catch CPU, spill, and scheduling regressions as well.

## Execution safety warning for `EXPLAIN ANALYZE`

**`EXPLAIN ANALYZE` actually executes the statement.** Default to plain `EXPLAIN` (without `ANALYZE`) on production:

- A `statement_timeout` does **not** prevent a fast `DELETE`, `UPDATE`, or `INSERT` from completing and committing before the timeout expires.
- Wrapping writes in `BEGIN; EXPLAIN (ANALYZE, BUFFERS) ...; ROLLBACK;` prevents row changes from committing, **but `ROLLBACK` cannot undo** sequence advances (`nextval()`), generated WAL, locks held during execution (and queued app queries), or external side effects in triggers or volatile functions.
- A `SELECT` calling a volatile function (or writing via CTEs/triggers) carries the same risk. Run `EXPLAIN ANALYZE` on writes or volatile queries **only on an isolated copy** with external side effects contained.

## Standard `EXPLAIN` flags across PG 16, 17, 18, and 19

### Baseline command (PG 17+)

On an isolated test copy (wrap DML in `BEGIN; ... ROLLBACK;` only after confirming no external side effects):

```sql
-- verify: pg17+ (catalog)
explain (analyze, buffers, settings, wal)
select count(*) from pg_class where relkind = 'r';
```

- `BUFFERS`: shared, local, and temp buffer hits, reads, dirtied, and written per node.
- `SETTINGS`: prints every non-default planner GUC active in the session so reviewers can reproduce the plan.
- `WAL`: prints WAL records, full-page images (`fpi`), and `bytes` generated (catches surprise write amplification and hint-bit/FPI spikes even on `SELECT` after a checkpoint).

### Version-specific options to know

- **PG 16+ `GENERIC_PLAN`:** Inspects the parameterized plan for `$1`, `$2` without concrete literals. Cannot be combined with `ANALYZE`:

```sql
-- verify: pg17+ (catalog)
explain (generic_plan)
select relname from pg_class where oid = $1;
```

- **PG 17+ `MEMORY` and `SERIALIZE`:**
  - `MEMORY` reports planner memory usage (`Memory: used=... allocated=...`), useful for complex joins or large partition counts.
  - `SERIALIZE TEXT` (or `SERIALIZE BINARY`) measures output conversion and detoasting of large `TOAST` values, which plain `EXPLAIN ANALYZE` skips:

```sql
-- verify: pg17+ (catalog)
explain (analyze, buffers, memory, serialize text)
select oid, relname from pg_class limit 50;
```

- **PG 18+ defaults and new lines:**
  - `EXPLAIN ANALYZE` enables `BUFFERS` **by default** (pass `BUFFERS FALSE` to suppress it). Keep `BUFFERS` explicit in scripts that also run on PG 17.
  - **`Index Searches: N`** appears on index nodes. Watch this on B-tree Skip Scans and `= ANY(array)` lookups; high `Index Searches` indicates repeated B-tree descents.
  - Fractional `rows` averages across loops (for example `rows=0.25 loops=4` instead of rounding to `0`).
  - `Disabled: true` flags nodes chosen despite `enable_* = off`, and `Material`, `WindowAgg`, and CTE nodes report memory and disk usage.

- **PG 19+ `IO` and WAL FPI bytes:**
  - `EXPLAIN (ANALYZE, IO)` reports scan-node prefetch queue stats (average/max distance and queue capacity) and issued I/O requests (total count, average request size in blocks, I/O waits, and average concurrent requests). WAL output adds full-page image byte totals, and `Memoize` nodes print cache hit-ratio estimates:

```sql
-- verify: pg19+ (catalog)
explain (analyze, buffers, io, wal)
select count(*) from pg_class where relkind = 'r';
```

## Five red flags to check in every plan

1. **High `Rows Removed by Filter` (or `Rows Removed by Index Recheck`):** Postgres read far more rows than it returned. Add the filtered column to the index, put equality columns before range columns, or test a partial index.
2. **Estimated vs actual rows off by >10x:** Compare estimated `rows=...` per invocation against actual `rows=...` **per loop** (`actual rows` is already per-loop; multiply `actual rows * loops` only to calculate total emitted rows across all loops). Large gaps point to missing `ANALYZE`, stale stats, unindexable expressions, or correlated columns needing `CREATE STATISTICS`.
3. **High `Heap Fetches` on `Index Only Scan`:** Non-zero `Heap Fetches` means the visibility map does not mark those heap pages all-visible. Run `VACUUM` on the table (or tune autovacuum) so the index-only scan stops hitting the heap.
4. **Memory pressure (`temp read/written`, lossy bitmaps, `Memoize` evictions):** `Sort Method: external merge Disk` or `temp read/written` shows a sort, hash join, or hash aggregate spilling out of `work_mem` to disk. Under `work_mem` pressure, `Bitmap Heap Scan` degrades to **lossy** page-level bitmaps (`Heap Blocks: lossy=...`) forcing extra heap rechecks rather than spilling to disk, and `Memoize` evicts or overflows cache entries. Tune `work_mem` cautiously (per operation, not per connection) or add a matching index.
5. **High `Buffers: shared hit+read` per returned row:** For OLTP point lookups, target single-digit to low-double-digit buffers per row. Thousands of buffers for a `LIMIT 10` query signal a wrong index choice, mismatched sort order, or severe bloat.
