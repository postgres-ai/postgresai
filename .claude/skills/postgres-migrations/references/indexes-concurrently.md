# Concurrent Indexes, Partitions, and Parallel Rebuilds

Standard `CREATE INDEX` takes a `SHARE` lock that blocks all `INSERT`, `UPDATE`, and `DELETE` statements for the full build. Standard `DROP INDEX` takes `ACCESS EXCLUSIVE` and blocks reads too. Use `CONCURRENTLY` on live tables.

## Safe `CREATE INDEX CONCURRENTLY` Rules

- **Run outside any transaction block, on a direct or session-pooled connection.** In Rails, use `disable_ddl_transaction!`. Never use transaction pooling (where `SET`, DDL, and `RESET` can hit different backends).
- **Name every index explicitly.** Generated names truncate or collide with `WHERE` clauses, `USING`, `ORDER`, operator classes, or expressions.
- **Do not rely on `IF NOT EXISTS` alone.** It checks only the index **name**, not its definition, predicate, or validity (`indisvalid`). Re-running after a failure silently succeeds while leaving the `INVALID` index in place.
- **Disable `statement_timeout` temporarily** and `RESET statement_timeout` right after (in `try ... finally`).
- **Bound total indexes per table (~10-15 max).** Extra indexes amplify writes and break HOT updates (which also require free same-page space) whenever a column in a non-summarizing index, `WHERE` predicate, or expression changes; summarizing indexes like BRIN do not block HOT. Many indexes also pressure `LockManager` fast-path lock slots (16 in PG 17, `max_locks_per_transaction` default 64 in PG 18 and 128 in PG 19).
- **Nullable uniqueness (PG 15+):** Prefer `CREATE UNIQUE INDEX CONCURRENTLY idx_t_c ON t (c) NULLS NOT DISTINCT` over two partial indexes.

```sql
set statement_timeout = 0;
create index concurrently idx_orders_org_created
  on orders (org_id, created_at desc)
  where deleted_at is null;
reset statement_timeout;
```

## Monitor Progress and Recover `INVALID` Indexes

Monitor active builds in the current database via `pg_stat_progress_create_index` (filter `p.datid` first before casting `p.relid::regclass`):

```sql
-- verify: pg17+ (catalog)
select
  p.pid,
  p.relid::regclass as table_name,
  i.relname as index_name,
  p.command,
  p.phase,
  p.blocks_done,
  p.blocks_total,
  p.tuples_done,
  p.tuples_total,
  p.lockers_done,
  p.lockers_total
from pg_stat_progress_create_index p
left join pg_class i on i.oid = p.index_relid
where p.datid = (select oid from pg_database where datname = current_database());
```

A failed `CREATE INDEX CONCURRENTLY` leaves an `INVALID` index (`indisvalid = false`). The planner ignores it, writes still maintain it once `indisready = true`, and a failed **unique** index with `indisready = true` still enforces uniqueness.

Before dropping any invalid index, exclude active builds in the current database and partitioned parent shells (`i.relkind = 'I'`). On PG 19 `REINDEX CONCURRENTLY` waiting for writers, `p.index_relid` can be `0` or the old index OID rather than `_ccnew`, so exclude any match on `p.relid = ix.indrelid` or `p.index_relid = ix.indexrelid`. Also verify phase, `pg_locks`, owning constraints (`pg_constraint`), partition attachments (`pg_inherits`), and `pg_get_indexdef()` before dropping:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  t.relname as table_name,
  i.relname as index_name,
  ix.indisready,
  ix.indisunique,
  pg_size_pretty(pg_relation_size(i.oid)) as index_size,
  pg_get_indexdef(ix.indexrelid) as index_def
from pg_index ix
join pg_class i on i.oid = ix.indexrelid
join pg_class t on t.oid = ix.indrelid
join pg_namespace n on n.oid = i.relnamespace
where not ix.indisvalid
  and i.relkind = 'i'
  and not exists (
    select 1
    from pg_stat_progress_create_index p
    where p.datid = (select oid from pg_database where datname = current_database())
      and (p.relid = ix.indrelid or p.index_relid = ix.indexrelid or (p.relid is null and p.index_relid is null))
  )
order by pg_relation_size(i.oid) desc;
```

Run as superuser or `pg_read_all_stats` so PostgreSQL does not mask other roles' progress OIDs to `NULL` (the `is null` guard fails closed so hidden active builds are never dropped). Drop an abandoned invalid index with `DROP INDEX CONCURRENTLY IF EXISTS <name>;` (under `SET statement_timeout = 0` / `RESET statement_timeout`), then recreate the **exact** `pg_get_indexdef()` definition (preserving predicates like `WHERE deleted_at IS NULL`).

For interrupted `REINDEX INDEX CONCURRENTLY`, distinguish suffixes before dropping:
- **`_ccnew`:** Failed replacement index; drop with `DROP INDEX CONCURRENTLY`, then retry `REINDEX CONCURRENTLY`.
- **`_ccold`:** Obsolete old index from an interrupted final drop; confirm the new index is valid, ready, and owns any constraint or partition attachment before dropping.

## Partitioned Tables and Concurrent Detach

PostgreSQL rejects `CREATE INDEX CONCURRENTLY` on a partitioned parent. Use top-down or bottom-up:

**Top-down (`ON ONLY` + attach):**
```sql
-- 1. Shell index on parent only (relkind = 'I', brief lock_timeout retry)
create index idx_events_created_at on only events (created_at);
-- 2. Build concurrently on each partition (outside tx), then attach (metadata-only)
create index concurrently idx_events_2026_01_created_at on events_2026_01 (created_at);
alter index idx_events_created_at attach partition idx_events_2026_01_created_at;
```

**Bottom-up:** Build `CREATE INDEX CONCURRENTLY` on every child partition first, then verify every leaf partition in `pg_partition_tree('events')` has a valid (`indisvalid = true`) matching index before running `CREATE INDEX` on the parent inside a `lock_timeout` retry loop. If any partition is missing a valid matching index (such as a newly created partition or a failed `INVALID` build), `CREATE INDEX` on the parent builds that partition's index non-concurrently under `SHARE`, blocking writes on it.

### Detaching Partitions Concurrently

Run `ALTER TABLE parent DETACH PARTITION child CONCURRENTLY;` outside a transaction block. Preconditions:
- **Fails if a `DEFAULT` partition exists** on the parent (even empty).
- **Cannot run inside a transaction block.**
- **Acquires `ACCESS EXCLUSIVE` on the child** in its final phase (`SHARE UPDATE EXCLUSIVE` on parent).
- **Interrupted detach:** If left pending (`pg_inherits.inhdetachpending = true`), finish with `ALTER TABLE parent DETACH PARTITION child FINALIZE;`.

## Parallel Index Builds and Deadlock-Free Parallel `REINDEX`

- **Parallel builds:** Tune `max_parallel_maintenance_workers` and `maintenance_work_mem`. Parallel B-tree works on PG 17-19; PG 17 adds parallel BRIN; PG 18 adds parallel GIN.
- **Deadlock-free parallel `REINDEX`:** Parallel `REINDEX INDEX CONCURRENTLY` on two indexes of one table can deadlock on `ShareUpdateExclusiveLock` and virtualxid waits. Shard work across `N` workers by table hash (`abs(hashtext(schemaname || '.' || tablename)) % N = worker_id`), or use `reindexdb -j N --concurrently` (since PG 13), which avoids same-table deadlocks at database, schema, or table scope (not when passing multiple `-i` indexes on the same table).

## Snapshot Waits and `DROP INDEX CONCURRENTLY` Restrictions

- **Concurrent waits:** `CREATE INDEX CONCURRENTLY` waits for writers before its scan, then waits for eligible same-database snapshots older than its second scan before setting `indisvalid = true`. `DROP INDEX CONCURRENTLY` waits for transactions that could use the index. A standby's `hot_standby_feedback` is **not** a local `virtualxid` in that wait; inspect `pg_stat_progress_create_index.phase` and local blocking PIDs first.
- **`DROP INDEX CONCURRENTLY` limits:** Cannot drop a partitioned parent index or a constraint-owned index (`PRIMARY KEY`, `UNIQUE`, `EXCLUDE`). Drop/swap the constraint or detach/drop partitions first.
- **Before dropping an unused index:** Confirm `idx_scan = 0` on primary **and all read replicas**, check periodic batch jobs, confirm no FK, unique constraint, or `REPLICA IDENTITY` depends on it, and check child partitions.
