# Over-indexing, LockManager contention, and index audits

Adding indexes blindly slows writes and reads alike. Audit unused and redundant indexes regularly, and verify cluster-wide usage before dropping any index.

## Three hidden costs of over-indexing

1. **HOT update loss:** PG 17-19 allow HOT updates when heap page space exists and changed columns appear only in summarizing indexes (BRIN). Indexing an updated column in any non-summarizing index (including `INCLUDE` and partial B-tree `WHERE` columns, even for rows outside the predicate) disables HOT across **all** indexes on that table, multiplying write I/O, WAL, and bloat.
2. **Planning-time tax:** every index adds access paths to evaluate. On PK lookups against a table with 20-30 indexes, planning time can exceed execution time by 4x without prepared statements.
3. **`LWLock:LockManager` fast-path cliff:** planning (even plain `EXPLAIN`) takes `AccessShareLock` on the table and **all** its indexes:
   - **PG 17 and earlier:** fixed **16** fast-path slots per backend (`FP_LOCK_SLOTS_PER_BACKEND`). A table with 16+ indexes (17+ locks) overflows into the main lock table on uncached queries, causing `LWLock:LockManager` stalls under high QPS.
   - **PG 18:** slots scale with `max_locks_per_transaction` (default **64**; restart required), in 16-way hash groups up to a **16,384** slot cap (one bucket can overflow while others have free slots).
   - **PG 19:** default `max_locks_per_transaction` raised to **128**, and `pg_stat_lock.fastpath_exceeded` counts overflows directly.
   - On partitioned or over-indexed tables using prepared statements, call-6 generic plans lock every partition and index; see [prepared-statements-and-generic-plans.md](prepared-statements-and-generic-plans.md) for partition lock math, diagnostics, and `plan_cache_mode` fixes.

Check fast-path lock overflows on PG 19+:

```sql
-- verify: pg19+ (catalog)
select *
from pg_stat_lock
where fastpath_exceeded > 0;
```

## Audit query 1: check stats age and unused indexes

Check stats age first. `pg_stat_database.stats_reset` does **not** prove an index existed for the whole interval (new indexes start at `idx_scan = 0`). On **PG 19+**, also check `pg_stat_all_indexes.stats_reset`.

```sql
-- verify: pg17+ (catalog)
select
  datname,
  stats_reset,
  now() - stats_reset as stats_age
from pg_stat_database
where datname = current_database();
```

Find non-unique, non-PK valid standalone indexes with `idx_scan = 0` (excluding leaf partitions, which cannot be dropped independently via `DROP INDEX CONCURRENTLY`), flagging B-tree FK-support candidates on child tables (confirm RI plans and collation/opfamily before dropping):

```sql
-- verify: pg17+ (catalog)
with fk_cols as (
  select
    conrelid as relid,
    conkey
  from pg_constraint
  where contype = 'f'
    and conkey is not null
),
idx_keys as (
  select
    i.indexrelid,
    i.indrelid,
    i.indnkeyatts,
    i.indpred,
    am.amname,
    (string_to_array(i.indkey::text, ' ')::smallint[])[1:i.indnkeyatts] as key_attnums
  from pg_index i
  join pg_class c on c.oid = i.indexrelid
  join pg_am am on am.oid = c.relam
  where c.relkind = 'i'
    and not c.relispartition
    and not i.indisunique
    and not i.indisprimary
    and not i.indisexclusion
    and not i.indisreplident
    and i.indisvalid
)
select
  s.schemaname,
  s.relname as table_name,
  s.indexrelname as index_name,
  pg_size_pretty(pg_relation_size(s.indexrelid)) as index_size,
  s.idx_scan,
  exists (
    select 1
    from fk_cols f
    where f.relid = i.indrelid
      and i.amname = 'btree'
      and i.indpred is null
      and i.indnkeyatts >= cardinality(f.conkey)
      and i.key_attnums[1:cardinality(f.conkey)] @> f.conkey
      and i.key_attnums[1:cardinality(f.conkey)] <@ f.conkey
  ) as fk_support_candidate,
  pg_get_indexdef(s.indexrelid) as index_def
from pg_stat_user_indexes s
join idx_keys i on i.indexrelid = s.indexrelid
where s.idx_scan = 0
order by pg_relation_size(s.indexrelid) desc
limit 30;
```

## Audit query 2: find redundant index candidates

Redundant prefix detection is structural (independent of `stats_reset`) and **B-tree** only (not GIN, GiST, BRIN, or Hash): `(a)` is a prefix of `(a, b)`, `(b)` is **not**. Treat matches as **candidates** only (a narrow `(a)` index can stay cached while wide `(a, b, c, d)` spills) and verify with `EXPLAIN (ANALYZE, BUFFERS)`.

```sql
-- verify: pg17+ (catalog)
with idx as (
  select
    i.indrelid,
    i.indexrelid,
    i.indisprimary,
    i.indisunique,
    i.indisexclusion,
    i.indisreplident,
    i.indnatts,
    i.indnkeyatts,
    c.relam,
    (string_to_array(i.indkey::text, ' '))[1:i.indnkeyatts] as key_cols,
    (string_to_array(i.indcollation::text, ' '))[1:i.indnkeyatts] as key_colls,
    (string_to_array(i.indclass::text, ' '))[1:i.indnkeyatts] as key_ops,
    (string_to_array(i.indoption::text, ' '))[1:i.indnkeyatts] as key_opts,
    pg_get_expr(i.indexprs, i.indrelid) as exprs,
    pg_get_expr(i.indpred, i.indrelid) as pred
  from pg_index i
  join pg_class c on c.oid = i.indexrelid
  join pg_am am on am.oid = c.relam
  join pg_namespace n on n.oid = c.relnamespace
  where i.indisvalid
    -- Exclude partitioned parents ('I') and child leaf partitions (avoid N+1 duplicates):
    and c.relkind = 'i'
    and not c.relispartition
    -- Prefix redundancy applies to B-tree only (not GIN/GiST/BRIN/Hash):
    and am.amname = 'btree'
    and n.nspname not in ('pg_catalog', 'information_schema')
)
select
  i2.indrelid::regclass as table_name,
  i2.indexrelid::regclass as candidate_index,
  pg_size_pretty(pg_relation_size(i2.indexrelid)) as candidate_size,
  i1.indexrelid::regclass as covering_index,
  pg_get_indexdef(i2.indexrelid) as candidate_def,
  pg_get_indexdef(i1.indexrelid) as covering_def
from idx i1
join idx i2
  on i1.indrelid = i2.indrelid
 and i1.indexrelid <> i2.indexrelid
 and i1.relam = i2.relam
 and not i2.indisprimary
 and not i2.indisunique
 and not i2.indisexclusion
 and not i2.indisreplident
 and not exists (select 1 from pg_constraint con where con.conindid = i2.indexrelid)
 and i2.indnatts = i2.indnkeyatts
 and array_length(i1.key_cols, 1) >= array_length(i2.key_cols, 1)
 and i1.key_cols[1:array_length(i2.key_cols, 1)] = i2.key_cols
 and i1.key_colls[1:array_length(i2.key_colls, 1)] = i2.key_colls
 and i1.key_ops[1:array_length(i2.key_ops, 1)] = i2.key_ops
 and i1.key_opts[1:array_length(i2.key_opts, 1)] = i2.key_opts
 and i1.exprs is not distinct from i2.exprs
 and i1.pred is not distinct from i2.pred
 and (
   array_length(i1.key_cols, 1) > array_length(i2.key_cols, 1)
   or i1.indnatts > i2.indnatts
   or i1.indisunique
   or i1.indexrelid < i2.indexrelid
 )
order by pg_relation_size(i2.indexrelid) desc
limit 30;
```

## Safety checklist before dropping any index

Never drop an index from a primary-only snapshot. Verify **all** six checks first:

1. **Check all read replicas:** an index with `idx_scan = 0` on the primary may serve reporting replicas. Run the unused-index and stats-age queries on every replica.
2. **Verify a full business cycle (periodic/cron/monthly reporting jobs):** wait >= 30 days (longer for quarterly/annual jobs) so periodic, cron, and monthly reporting queries have run, and confirm the index existed that long (check PG 19 `pg_stat_all_indexes.stats_reset`).
3. **Keep `PRIMARY KEY`, `UNIQUE`, exclusion, and replica-identity indexes:** `idx_scan = 0` still enforces integrity or logical replication identity.
4. **Check FK support (`fk_support_candidate = true`):** dropping a child FK index turns parent `DELETE` or key `UPDATE` into child `Seq Scan`s.
5. **Check `INCLUDE` covering indexes (`indnkeyatts` vs `indnatts`):** when `indnatts > indnkeyatts`, the index holds non-key `INCLUDE` columns for index-only scans; do not drop it as redundant with a key-only index unless the replacement covers those `INCLUDE` columns too.
6. **Drop concurrently one at a time with rollback DDL:** `pg_get_indexdef()` emits plain `CREATE INDEX` (`SHARE` lock). Save DDL with **`CONCURRENTLY` inserted**, run `DROP INDEX CONCURRENTLY`, and monitor latency before the next drop.
