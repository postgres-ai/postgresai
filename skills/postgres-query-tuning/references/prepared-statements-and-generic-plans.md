# Prepared statements, generic plans, and partition lock storms

Prepared statements save planning CPU on high-QPS queries, but their transition from custom to generic plans can trigger `LWLock:LockManager` storms on partitioned tables and poor plans on skewed data.

## Exact `plancache.c` transition (calls 1-5 vs call 6 vs reuse)

Under the default `plan_cache_mode = auto`, PostgreSQL manages each prepared statement per backend inside `GetCachedPlan()` (`src/backend/utils/cache/plancache.c`):

1. **Calls 1 to 5 (`num_custom_plans < 5`):** `choose_custom_plan()` builds a **custom plan** using the actual bound parameter values (`$1`, `$2`) and tracks average custom cost.
2. **Call 6:** `generic_cost` is still `-1` (uninitialized), so PostgreSQL builds and caches `plansource->gplan` with unbound parameters (`boundParams = NULL`) **before** deciding whether to execute it. It then compares the cached generic cost against average custom cost (factoring in planning cost) to choose either `gplan` or a custom plan for that call.
3. **Subsequent calls (call 7+):** even if call 6 chooses a custom plan, `plansource->gplan` remains cached. PostgreSQL reuses `gplan` when average custom cost exceeds cached generic cost, and keeps building custom plans while custom plans stay cheaper, switching to the cached `gplan` later if custom cost rises above it. The generic-plan build does **not** repeat every 6th execution unless the cached plan is invalidated by DDL or stats changes, or a new backend prepares the statement.

## Partitioned table lock behavior across plan phases

Consider a partitioned table queried with `WHERE event_time = $1`:

- **Calls 1 to 5 (custom plans):** planning-time partition pruning knows the value of `$1` and takes `AccessShareLock` on the parent, its indexes, and the matching partition plus its indexes.
- **Call 6 (building the generic candidate):** because `boundParams` is `NULL`, `$1` stays an unbound `PARAM_EXTERN` `Param` instead of folding to a `Const`. Planning-time pruning (`PARTTARGET_PLANNER`) cannot match a non-`Const`, so PostgreSQL opens and takes `AccessShareLock` on the parent, **all** partitions, and **all** their indexes (held until transaction end).
- **Reuse of a cached generic plan:** executor startup pruning still **locks pruned partitions at plan-acquisition time** (before executor initialization eliminates non-matching partitions). Total locks on reuse are often lower than during the call-6 build because indexes on pruned partitions are skipped, not because partition table locks disappear. Measure heap vs index locks separately per backend rather than assuming fixed counts.

Even a modest table with 20 partitions and 4 indexes per partition requires 100+ relation locks on call 6 (parent + 4 parent indexes + 20 partitions + 80 partition indexes = 105 locks), overflowing both PG 17's 16 fast-path slots and PG 18's default 64 (at 100 partitions, that exceeds 500 locks). Frequent reconnects or connection-pool recycling repeatedly re-trigger call 6 across backends, spilling into the main lock table and stalling on `LWLock:LockManager`.

## Fast-path lock limits across PG 17, 18, and 19

Weak relation locks (`AccessShareLock`, `RowShareLock`, `RowExclusiveLock`) avoid shared lock-table contention while they fit in a backend's fast-path slots:

- **PG 17 and earlier:** fixed **16** fast-path slots per backend (`FP_LOCK_SLOTS_PER_BACKEND`). Queries locking more than 16 relations (for example, a table with 16+ indexes or a call-6 partitioned build) overflow into the main lock table.
- **PG 18:** fast-path slots scale with `max_locks_per_transaction` (default **64**; requires restart). Slots are organized into 16-way set-associative groups indexed by relation OID hash (`16` slots per group, up to `1,024` groups = **16,384** implementation slot cap; `16,384` is the fast-path capacity ceiling, not the maximum `max_locks_per_transaction` GUC value). Because slots are hash-grouped, one bucket can overflow while other buckets still hold free slots.
- **PG 19:** default `max_locks_per_transaction` increases to **128** (same hash-grouped architecture and 16,384 slot cap), plus two direct observability additions:
  - `pg_stat_lock.fastpath_exceeded` counts fast-path lock overflows directly.
  - `pg_stat_statements.generic_plan_calls` and `custom_plan_calls` expose prepared-statement plan modes per query group (run `ALTER EXTENSION pg_stat_statements UPDATE;` to version 1.13 on PG 19).

## Diagnostics

Inspect the generic plan without running a query 6 times using `EXPLAIN (GENERIC_PLAN)`:

```sql
explain (generic_plan)
select id, payload
from events
where event_time = $1
  and account_id = $2;
```

Estimate worst-case call-6 relation lock exposure across the entire partition tree (parent + partitions + all attached indexes):

```sql
-- verify: pg17+ (catalog)
-- Estimate worst-case call-6 relation lock exposure per partitioned root table.
-- Actual locks depend on indexes, subpartitions, and pruning phase.
with roots as (
  select pt.partrelid as root_oid
  from pg_partitioned_table pt
  join pg_class c on c.oid = pt.partrelid
  where not c.relispartition
),
tree as (
  select r.root_oid, t.relid
  from roots r
  cross join lateral pg_partition_tree(r.root_oid) t
)
select
  t.root_oid::regclass as root_table,
  count(distinct t.relid) as table_and_partition_locks,
  count(i.indexrelid) as index_locks,
  count(distinct t.relid) + count(i.indexrelid) as total_worst_case_locks
from tree t
left join pg_index i on i.indrelid = t.relid
group by t.root_oid
order by total_worst_case_locks desc
limit 20;
```

Measure observed heap vs index locks for a specific backend (`pid`), separating fast-path and main lock-table entries:

```sql
-- verify: pg17+ (catalog)
select
  case
    when c.relkind in ('r', 'p') then 'table_or_partition'
    when c.relkind in ('i', 'I') then 'index'
    else c.relkind::text
  end as relation_kind,
  l.mode,
  l.fastpath,
  count(*) as lock_count
from pg_locks l
join pg_class c on c.oid = l.relation
where l.pid = pg_backend_pid()
  and l.database = (select oid from pg_database where datname = current_database())
group by 1, l.mode, l.fastpath
order by l.fastpath asc, lock_count desc;
```

Inspect session prepared statements and PG19+ cluster-wide fast-path overflows:

```sql
-- verify: pg17+ (catalog)
select name, prepare_time, from_sql, generic_plans, custom_plans
from pg_prepared_statements
order by generic_plans desc
limit 20;
```

```sql
-- verify: pg19+ (catalog)
select *
from pg_stat_lock
where fastpath_exceeded > 0;
```

## Controlling `plan_cache_mode` and mitigations

1. **Primary immediate mitigation: set `plan_cache_mode = force_custom_plan` selectively:**
   - Immediately avoids both the call-6 full-tree lock build and poor generic plans on skewed columns (such as `WHERE tenant_id = $1` where one tenant owns 90% of rows) without requiring a server restart.
   - Tradeoff: pays full planning CPU and locks **all** indexes of the matched partition on every execution. Scope it per session (`SET plan_cache_mode = force_custom_plan;`), per role (`ALTER ROLE app_user SET plan_cache_mode = force_custom_plan;`), or inside an explicit transaction block (`SET LOCAL plan_cache_mode = force_custom_plan;`) rather than server-wide. Do not use `SET LOCAL` on autocommit prepared statements outside `BEGIN ... COMMIT`: PostgreSQL emits a warning and ignores it.
2. **Upgrade to PG 18+ and size `max_locks_per_transaction`:** moving past the PG 17 16-slot ceiling removes most `LWLock:LockManager` storms. Allow headroom above estimated lock count because hash-grouped buckets can fill unevenly.
3. **Keep partition and index counts lean:** prefer coarser partitions (monthly over daily where retention permits) and drop unused indexes so each partition locks fewer relations.
4. **Watch PgBouncer prepared-statement caching:** PgBouncer 1.21+ supports protocol-level prepared statements in `pool_mode = transaction` (`max_prepared_statements > 0`). Long-lived server connections pass call 6 once, whereas frequent backend recycling re-triggers call 6 across the pool.
