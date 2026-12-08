# Bloat and online repack

Bloat is unused free space inside heap or index pages left behind after `VACUUM` removes large batches of dead tuples. Moderate table bloat (under 30-40%) is often harmless and leaves room for HOT `UPDATE`s on the same page. High bloat (above 50-70% on large relations) wastes disk, shrinks effective cache capacity, and slows scans.

## Why `VACUUM FULL` causes outages

Do not run `VACUUM FULL` on a live production table:

- It holds an `ACCESS EXCLUSIVE` lock for the entire duration, blocking all `SELECT`, `INSERT`, `UPDATE`, and `DELETE` queries.
- It rewrites the full table and every index from scratch, requiring up to 2x the relation's disk space simultaneously.
- It emits heavy WAL volume that can spike replication lag and fill `pg_wal` or archive queues.

Use `VACUUM FULL` only on offline tables, scratch tables, or non-production clones.

## Measuring bloat safely

Before compacting a table, measure both wasted bytes and the root cause of bloat:

- **Fast catalog estimates:** Queries based on `pg_stats` (`avg_width`, `null_frac`) and `pg_class.relpages` run without extensions and finish in seconds, but can report 30-40% false-positive bloat on tables with alignment padding or variable-width columns. Run them infrequently (daily or weekly), not every minute.
- **`pgstattuple` measurements:** Install `pgstattuple`. `pgstattuple_approx('public.orders')` skips visibility-map all-visible pages, so its live-tuple and free-space figures are **estimates** rather than exact counts; use full `pgstattuple()` only when exact page-by-page counts justify a full sequential scan. Use `pgstatindex('public.orders_pkey')` for B-tree leaf density.
- **Dead tuples vs heap bloat:** Dead-tuple percentage (`dead_pct`) measures unvacuumed dead tuples, not post-vacuum free space (heap bloat). High `dead_pct` points to autovacuum lag or a pinned `xmin` horizon, not necessarily a table that needs repacking.

Check the largest tables and their dead-tuple ratios first. Size functions (`pg_relation_size`, `pg_indexes_size`, `pg_total_relation_size`) still take `AccessShareLock` on each relation and can queue behind pending `ACCESS EXCLUSIVE` DDL, so set a short `lock_timeout` even for diagnostic size scans:

```sql
-- verify: pg17+ (catalog)
set lock_timeout = '200ms';

select
  format('%I.%I', s.schemaname, s.relname) as relation,
  pg_size_pretty(pg_relation_size(s.relid)) as heap_size,
  pg_size_pretty(pg_indexes_size(s.relid)) as idx_size,
  pg_size_pretty(pg_total_relation_size(s.relid)) as total_size,
  s.n_live_tup,
  s.n_dead_tup,
  round(100.0 * s.n_dead_tup / nullif(s.n_live_tup + s.n_dead_tup, 0), 1) as dead_pct
from pg_stat_user_tables s
order by pg_total_relation_size(s.relid) desc
limit 20;

reset lock_timeout;
```

## Online index bloat cleanup (PG 17-19)

Indexes degrade under heavy `UPDATE` and `DELETE` workloads even when heap bloat stays low. Rebuild bloated indexes online with `REINDEX CONCURRENTLY`:

```sql
-- Do NOT set a short lock_timeout here: waiting for open writers aborts REINDEX CONCURRENTLY and leaves _ccnew invalid
set lock_timeout = 0;
reindex index concurrently public.orders_created_at_idx;
```

Operational notes for `REINDEX CONCURRENTLY`:

- It takes `ShareUpdateExclusiveLock` during the build and waits for active transactions before swapping and dropping the old index. A short `lock_timeout` (such as `2s`) cancels the wait under open writers and leaves an invalid `_ccnew` index behind; use `lock_timeout = 0` for the concurrent reindex session.
- It holds back the `xmin` horizon while running. Check expected build duration, disk headroom, and WAL rate before running it on very large relations.
- If it fails or is canceled mid-run, it can leave an invalid `_ccnew` or `_ccold` index behind. Check the same-database `pg_stat_progress_create_index` anti-join query in [ad-hoc-health-diagnostics.md](ad-hoc-health-diagnostics.md) (checking both heap `relid` and `index_relid`) before dropping invalid indexes with `DROP INDEX CONCURRENTLY`.

## Online table compaction on PG 17 and PG 18

Before PG 19, compact bloated tables online with external tools:

- **`pg_repack`:** Installs temporary triggers and a log table, copies live rows into a new table, builds indexes, replays logged changes, and swaps files under a brief `ACCESS EXCLUSIVE` lock. Requirements: a primary key or unique `NOT NULL` index on the table, and free disk equal to at least 2x the table plus indexes. Pass `--wait-timeout` and `--no-kill-backend` first on sensitive OLTP systems so you control lock retries.
- **`pg_squeeze`:** Uses logical decoding (`wal_level = logical`) inside a background worker instead of write triggers, reducing write amplification on hot tables.

Do not schedule blind weekly full-table repacks. Fix the root cause of bloat first (autovacuum tuning, `xmin` horizon leaks, unbatched updates) and repack only when absolute reclaimable bytes justify the disk, WAL, and lock cost.

## PG 19 native `REPACK (CONCURRENTLY)`

PostgreSQL 19 introduces built-in `REPACK` and `REPACK (CONCURRENTLY)` to compact tables online without third-party extensions:

```sql
-- Compact a table online without ordering
repack (concurrently) public.orders;

-- Compact and cluster along an index online
repack (concurrently) public.orders using index orders_pkey;
```

Verify these exact `REPACK (CONCURRENTLY)` semantics before running it in production:

- **MVCC snapshot hazard:** A transaction whose snapshot was taken **before repacking started** and that first accesses the table after the swap sees an empty table. Avoid running `REPACK (CONCURRENTLY)` alongside long transactions started earlier that may later query the table.
- **Concurrent change ceiling:** Fails if more than ~104 million concurrent **`UPDATE` and `DELETE`** row changes occur on the table during the run (concurrent `INSERT`s do not count toward this limit).
- **Replica identity index requirement:** Requires a valid, unique, non-deferrable index matching the table's replica identity (for example, a non-deferrable primary key with default replica identity, or `REPLICA IDENTITY USING INDEX`). Having a primary key alone is insufficient if `REPLICA IDENTITY FULL` or `REPLICA IDENTITY NOTHING` is set, or if the only primary key is `DEFERRABLE`.
- **Eligible targets:** Ordinary permanent heap tables and eligible leaf partitions qualify. Cannot run on a partitioned parent directly (repack leaf partitions individually), unlogged tables, materialized views, tables with invalid indexes (fix or drop them first), or inside an explicit transaction block.
- **Disk, WAL, `xmin`, and final lock:** Requires up to 2x disk space, generates full-copy WAL, holds a long `backend_xid` (pinning `xmin`), uses a logical slot (`max_repack_replication_slots`, default `5`), and takes a brief final `ACCESS EXCLUSIVE` lock during swap.

Monitor active `REPACK` runs on PG 19+:

```sql
-- verify: pg19+ (catalog)
select *
from pg_stat_progress_repack;
```

## Index integrity verification with `amcheck`

After storage incidents, OS/glibc collation upgrades, or suspected corruption, verify indexes with the core `amcheck` extension:

```sql
create extension if not exists amcheck;

-- B-tree check (AccessShareLock; safe on live traffic and physical hot standbys)
select bt_index_check('public.orders_pkey', heapallindexed => true);

-- PG 18+: GIN index check
select gin_index_check('public.documents_body_gin_idx');
```

- **`bt_index_parent_check()` cannot run on a physical hot standby** (it requires lock/transaction behavior unsupported in recovery). Use `bt_index_check()` on hot standbys, and schedule `bt_index_parent_check()` on a writable instance (primary or isolated restored clone) during an acceptable write-blocking window (`ShareLock`).

## Proactive bloat prevention

- Tune autovacuum per table and keep the `xmin` horizon moving.
- Consider partitioning high-churn time-series or queue-like tables when measured retention, vacuum duration, or reclaimable bytes justify dropping/truncating partitions instead of running bulk `DELETE`s.
- Batch large `UPDATE` and `DELETE` jobs into short transactions (1-2 seconds) and pause for autovacuum between batches.
- Keep `fillfactor` below 100 (for example, `fillfactor = 80` or `85`) on update-heavy tables whose updated columns are not indexed to increase HOT `UPDATE`s.
