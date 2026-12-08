# Partitioning decisions and fast-path lock limits

Declarative partitioning (`PARTITION BY RANGE / LIST / HASH`) solves table lifecycle and retention problems at scale. Partitioning small tables too early or too finely slows planning and causes severe `LWLock:LockManager` contention.

## When to partition (and when not to)

Tie partitioning to concrete operational drivers rather than a fixed size cutoff:
- **Time-based bulk retention:** You drop old data on a schedule. `ALTER TABLE ... DETACH PARTITION ... CONCURRENTLY` followed by `DROP TABLE` reclaims space without bulk `DELETE` bloat or long `VACUUM` cycles.
- **Hot working-set isolation:** Almost all active queries touch the latest 1-2 time windows, and keeping hot indexes inside `shared_buffers` improves hit ratios while older partitions stay cold on disk.
- **Maintenance windows:** `VACUUM`, `ANALYZE`, `REINDEX`, or freeze cycles on one large heap take too long or generate excessive I/O compared to maintaining smaller partition units.

Do **not** partition a table by default at an arbitrary size threshold, and do not split a small table (for example, 15 GB) into 365 daily partitions:
- A 15 GB table with well-chosen B-tree indexes serves point lookups in 3-4 page reads without partitioning.
- Even a multi-hundred-GB table can stay unpartitioned if there is no rolling retention requirement, index working sets fit in memory, and autovacuum keeps up cleanly.
- If a query omits the partition key (or uses a non-prunable predicate), PostgreSQL opens and acquires `AccessShareLock` on **every partition and every index on every partition** during planning and execution.
- With 365 partitions and 4 indexes each, a single unpruned query takes ~1,825 relation locks.

## Fast-path lock overflow across PG 17, 18, and 19

PostgreSQL uses a per-backend fast-path lock array for weak relation locks (`AccessShareLock`, `RowShareLock`, `RowExclusiveLock`) so backends avoid hammering the global shared lock hash table. Once a transaction overflows its fast-path capacity, extra locks hit the shared lock table and compete for `LWLock:LockManager`.

Version behavior:
- **PG 17:** Fixed at **16** fast-path lock slots per backend. Even a single table with 16 indexes or a query touching 5 partitions with 3 indexes each overflows the fast-path array and spikes `LWLock:LockManager` waits under high concurrency.
- **PG 18:** Fast-path slots scale with `max_locks_per_transaction` (default **64** slots per backend, with an internal fast-path implementation cap of **16,384** slots per backend, not the maximum GUC value). Slots are partitioned into hash groups by relation OID, so one hash group can fill and spill to `LWLock:LockManager` while other groups still have free slots.
- **PG 19:** Raises the default `max_locks_per_transaction` from 64 to **128** (same hash-grouped fast-path mechanism) and adds `pg_stat_lock.fastpath_exceeded` so you can monitor fast-path lock overflows directly. Because PG 19 changed lock space sizing when raising that default, double any custom PG 18 `max_locks_per_transaction` value carried over in `postgresql.conf` on upgrade to maintain equivalent lock capacity.

Keep active partition counts modest (for example, monthly instead of daily when daily partitions are only a few hundred MB each) and ensure hot OLTP queries include the partition key so partition pruning runs at plan time (`enable_partition_pruning = on`). For call-6 prepared-statement partition lock storms (`LWLock:LockManager` when a generic plan locks every partition), see `postgres-query-tuning` (`references/prepared-statements-and-generic-plans.md`).

## Partition key and DDL rules

1. **Include the partition key in every `PRIMARY KEY` and `UNIQUE` constraint.** PostgreSQL enforces global uniqueness across partitions only when the partition key is part of the unique key:

```sql
create table audit_events (
  created_at timestamptz not null,
  id bigint generated always as identity,
  tenant_id bigint not null,
  action text not null,
  primary key (created_at, id)
) partition by range (created_at);

create table audit_events_2026_01
  partition of audit_events
  for values from ('2026-01-01 00:00:00+00') to ('2026-02-01 00:00:00+00');
```

2. **Pre-create future partitions and avoid a `DEFAULT` partition on tables that need concurrent detach.** Inserting into a `DEFAULT` partition forces future `ATTACH PARTITION` commands to scan the entire `DEFAULT` partition under `ACCESS EXCLUSIVE`. Worse, the mere presence of a `DEFAULT` partition (even an empty one) causes `DETACH PARTITION ... CONCURRENTLY` to fail.
3. **Know `DETACH PARTITION ... CONCURRENTLY` preconditions and recovery.**
   - Fails if the parent has a `DEFAULT` partition (even empty).
   - Cannot run inside a transaction block (must run in autocommit mode).
   - Avoids `ACCESS EXCLUSIVE` on the parent, but still takes `ACCESS EXCLUSIVE` on the **child** in its final phase before finishing, then you can run `DROP TABLE child;`.
   - If interrupted or canceled mid-way, the child stays marked `pg_inherits.inhdetachpending = true` and is excluded from new queries; complete the detach with `ALTER TABLE parent DETACH PARTITION child FINALIZE;` (cannot be reverted without re-attaching).
4. **Build and drop indexes safely on partitioned tables.** `CREATE INDEX CONCURRENTLY` cannot run directly on the parent, and `DROP INDEX CONCURRENTLY` cannot drop a partitioned parent index or a constraint-owned index. Build matching indexes with `CREATE INDEX CONCURRENTLY` on every child partition first, then run `CREATE INDEX` on the parent (or `CREATE INDEX ... ON ONLY parent` followed by `ALTER INDEX parent_idx ATTACH PARTITION child_idx`).

## PG 17 and PG 18 partitioning changes

- **PG 17:** Partitioned tables support `GENERATED ... AS IDENTITY` columns, exclusion constraints (when the partition key is compared with equality), and `ALTER TABLE ... SET ACCESS METHOD`.
- **PG 18:** Partitioned tables support `NOT VALID` foreign keys, and `CREATE UNLOGGED TABLE ... PARTITION BY` is **forbidden** (raises an error; previously `UNLOGGED` was silently ignored on the parent).

## Audit partition counts and estimated unpruned lock budgets

Run this read-only catalog query to traverse each root partition tree (including multi-level subpartitions) and count relations plus indexes across both parent and child levels. Treat the lock total as an **upper-bound estimate**: actual locks taken depend on partition pruning, index usage, and cached generic plans:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  p.relname as root_table,
  count(distinct tree.relid) as tree_relations,
  count(distinct tree.relid) filter (where tree.isleaf) as leaf_partitions,
  count(distinct idx.indexrelid) as total_indexes,
  count(distinct tree.relid) + count(distinct idx.indexrelid) as estimated_max_relation_locks
from pg_partitioned_table pt
join pg_class p on p.oid = pt.partrelid
join pg_namespace n on n.oid = p.relnamespace
cross join lateral pg_partition_tree(pt.partrelid) as tree
left join pg_index idx on idx.indrelid = tree.relid
where not p.relispartition
  and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
group by n.nspname, p.relname
order by estimated_max_relation_locks desc, n.nspname, p.relname;
```

To measure actual fast-path vs shared-table relation locks for a specific backend, query `pg_locks` filtered by target PID (`where pid = <target_pid> and locktype = 'relation'`, grouped by `fastpath`). On **PG 19+**, also inspect `pg_stat_lock` directly for fast-path overflow counts:

```sql
-- verify: pg19+ (catalog)
select *
from pg_stat_lock;
```
