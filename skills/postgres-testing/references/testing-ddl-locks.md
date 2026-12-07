# Testing DDL locks and table rewrites

A migration that takes 5 ms on an empty DB can stall production by grabbing `ACCESS EXCLUSIVE`, rewriting or scanning a large heap, or queuing behind active reads. Verify four properties **independently** on a realistic table or clone: lock mode (`pg_locks`), heap rewrite (`relfilenode`), scan duration (`\timing`), and max canary query delay under contention.

## 1. Inspect exact locks inside `BEGIN ... ROLLBACK`

For transactional DDL (`ALTER TABLE`, `DROP COLUMN`, `ADD CONSTRAINT`), enable `\timing on`, run inside `BEGIN ... ROLLBACK`, and query `pg_locks` before rollback (the same `SELECT` works standalone):

```sql
-- verify: pg17+ (catalog)
-- Wrap with \timing on / begin; <candidate DDL>; ... rollback; when testing DDL
select
  l.locktype,
  coalesce(c.relname, l.relation::text) as target,
  l.mode, l.granted, l.fastpath
from pg_locks l
left join pg_class c on c.oid = l.relation
where l.pid = pg_backend_pid()
  and l.locktype in ('relation', 'object')
order by l.mode, target;
```

**Non-transactional DDL:** `CREATE INDEX CONCURRENTLY`, `DROP INDEX CONCURRENTLY`, `VACUUM`, and `REPACK (CONCURRENTLY)` (PG 19+) cannot run inside `BEGIN`; test them on a disposable clone.

## 2. Check heap rewrites (`relfilenode`) and scan duration separately

If `ALTER TABLE` changes `pg_class.relfilenode`, PostgreSQL rewrote the heap under `ACCESS EXCLUSIVE` (for example `INT` to `BIGINT`, volatile defaults, or `STORED` generated columns). `pg_relation_filenode('public.orders')` returns `NULL` for partitioned parents (`relkind = 'p'`), hiding child-partition rewrites. Iterate `pg_partition_tree('public.orders')` with `where isleaf` inside `BEGIN ... ROLLBACK` with `\timing on` to check ordinary tables and partitioned leaves alike:

```sql
\timing on
begin;
create temp table before_nodes on commit drop as
select relid, pg_relation_filenode(relid) as filenode
from pg_partition_tree('public.orders')
where isleaf;

alter table public.orders add column notes text default '';

select b.relid, b.filenode as before_filenode, pg_relation_filenode(b.relid) as after_filenode
from before_nodes b
where pg_relation_filenode(b.relid) is distinct from b.filenode;
rollback;
```

- **Row returned (`before_filenode <> after_filenode`):** **full heap rewrite** under `ACCESS EXCLUSIVE` on that table or leaf partition; redesign as expand-and-contract or batched backfill.
- **Zero rows returned:** proves **only** no heap file replacement, not fast metadata-only execution. `ALTER COLUMN ... SET NOT NULL` (without a validated `CHECK` or PG 18+ `NOT VALID` + `VALIDATE`) still scans the full heap under `ACCESS EXCLUSIVE`. Check `\timing` on production-sized data.
- PG 18+ virtual generated columns (`GENERATED ALWAYS AS (...)`) skip heap rewrites; explicit `STORED` columns still rewrite.

## 3. Test `lock_timeout` retries and canary latency under contention

Set a short `lock_timeout` (`50ms` to `200ms`) with a client-side retry loop for `ACCESS EXCLUSIVE` DDL. Account for two `deadlock_timeout` interactions:

- **Autovacuum cancellation requires `deadlock_timeout < lock_timeout`:** PostgreSQL cancels a blocking non-wraparound autovacuum worker only when `ProcSleep()` fires `CheckDeadLock()` after `deadlock_timeout` elapses (default `1s`). With `lock_timeout = '100ms'` and `deadlock_timeout = '1s'`, DDL aborts with `55P03` before autovacuum cancellation ever runs (anti-wraparound autovacuum is never auto-cancelled).
- **Give `VALIDATE CONSTRAINT` (`SHARE UPDATE EXCLUSIVE`) a longer `lock_timeout`:** `SHARE UPDATE EXCLUSIVE` does not block application reads or writes, so a longer `lock_timeout` (`2s` to `5s`, above the `1s` `deadlock_timeout`) lets `ProcSleep()` / `CheckDeadLock()` cancel non-wraparound autovacuum without starving traffic or requiring session-level `deadlock_timeout` grants.

Verify retry behavior and canary impact with three concurrent sessions:

1. **Session 1 (blocker):** Hold `ACCESS SHARE` (`BEGIN; SELECT 1 FROM public.orders LIMIT 1;`) or `ROW EXCLUSIVE` while running Sessions 2 and 3.
2. **Session 2 (migration):** Run with `SET lock_timeout = '100ms'`. Confirm fast failure (`SQLSTATE 55P03` / `lock_not_available`), sleep, retry, and success once Session 1 commits.
3. **Session 3 (canary app query):** Run repeated `SELECT` queries during retries. A canary `SELECT` **will** queue behind Session 2's waiting `ACCESS EXCLUSIVE` request during each attempt; verify max canary latency stays `<= lock_timeout + normal execution time` and clears once Session 2 times out and sleeps.

Measure actual lock wait duration with `pg_locks.waitstart` (not `state_change` or `query_start`):

```sql
-- verify: pg17+ (catalog)
select
  a.pid as blocked_pid,
  pg_blocking_pids(a.pid) as blocking_pids,
  a.wait_event_type,
  a.wait_event,
  now() - min(l.waitstart) as lock_wait_duration,
  now() - a.query_start as query_age,
  left(a.query, 120) as blocked_query
from pg_stat_activity a
join pg_locks l
  on l.pid = a.pid
  and not l.granted
where cardinality(pg_blocking_pids(a.pid)) > 0
group by a.pid, a.wait_event_type, a.wait_event, a.query_start, a.query
order by lock_wait_duration desc nulls last;
```

To log short waits in test server logs, enable `log_lock_waits = on` (default in PG 19; off by default in PG 17 and 18) and lower `deadlock_timeout` **below** `lock_timeout` (for example `deadlock_timeout = '50ms'` when `lock_timeout = '100ms'`). A `1s` `deadlock_timeout` misses `100ms` waits. Both `deadlock_timeout` and `log_lock_waits` are `PGC_SUSET` parameters: changing either at session level requires superuser or `GRANT SET ON PARAMETER deadlock_timeout, log_lock_waits TO <role>;` (PG 15+). `pg_read_all_settings` is read-only and does not permit `SET`.

## 4. Inspect `INVALID` indexes safely

A cancelled or failed `CREATE INDEX CONCURRENTLY` or `REINDEX INDEX CONCURRENTLY` leaves an `INVALID` index that still slows writes while skipping reads (and blocks PG 19 `REPACK (CONCURRENTLY)`). Run this diagnostic after index migrations:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  t.relname as table_name,
  ic.relname as index_name,
  ic.relkind,
  i.indisvalid,
  i.indisready,
  pg_get_indexdef(ic.oid) as index_def
from pg_index i
join pg_class ic on ic.oid = i.indexrelid
join pg_class t on t.oid = i.indrelid
join pg_namespace n on n.oid = ic.relnamespace
where (not i.indisvalid or not i.indisready)
  and not exists (
    select 1
    from pg_stat_progress_create_index p
    where p.datid = (select oid from pg_database where datname = current_database())
      and (p.relid = i.indrelid or p.index_relid = i.indexrelid or (p.relid is null and p.index_relid is null))
  )
order by n.nspname, t.relname, ic.relname;
```

Before dropping anything:

- **The `NOT EXISTS` filter excludes tables and indexes with an active build in `pg_stat_progress_create_index` for the current database** (run as superuser or `pg_read_all_stats`; the `is null` guard fails closed if another role's progress OIDs are masked). Still do not treat a partitioned parent index shell (`relkind = 'I'`, waiting for child partition indexes to attach) as an abandoned failure.
- Check `indisready`: a failed index with `indisready = true` still receives writes, and a failed ready **unique** index still enforces uniqueness.
- Save `index_def` (including any `WHERE` predicate or operator class), inspect dependencies and partition attachments, drop the abandoned index with `DROP INDEX CONCURRENTLY`, and recreate it using the **exact** original definition.
