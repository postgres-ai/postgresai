# DDL Lock Matrix and Lock-Queue Cascades

Fast metadata DDL causes production outages as often as slow table rewrites. The danger is lock acquisition wait time, not execution time.

## PostgreSQL DDL Lock Matrix (By Object and Phase)

| Operation (Object / Phase) | Lock Mode | Blocks `SELECT` | Blocks Writes | Notes |
|---|---|---|---|---|
| `SELECT` | `ACCESS SHARE` | No | No | Conflicts only with `ACCESS EXCLUSIVE`. |
| `SELECT ... FOR UPDATE/SHARE`, `VALIDATE CONSTRAINT` (parent table) | `ROW SHARE` | No | No | Conflicts with `EXCLUSIVE` and `ACCESS EXCLUSIVE`. |
| `INSERT`, `UPDATE`, `DELETE` | `ROW EXCLUSIVE` | No | No | Conflicts with `SHARE` and higher. |
| `VACUUM` (main scan/cleanup), `ANALYZE`, `CREATE/DROP INDEX CONCURRENTLY`, `VALIDATE CONSTRAINT` (child table), `REINDEX CONCURRENTLY`, `ALTER TABLE ... SET STATISTICS`, `ATTACH PARTITION` (parent), `DETACH PARTITION CONCURRENTLY` (parent) | `SHARE UPDATE EXCLUSIVE` | No | No | Conflicts with itself and `SHARE` or higher. |
| `CREATE INDEX` (non-concurrent), `REINDEX` (non-concurrent, **heap table**) | `SHARE` | See index row | **Yes** | Blocks all DML on the table. `CREATE INDEX` allows `SELECT`; see below for `REINDEX` index-lock read impact. |
| `CREATE TRIGGER`, `ADD CONSTRAINT ... FOREIGN KEY ... NOT VALID` | `SHARE ROW EXCLUSIVE` | No | **Yes** | Taken on **both** child and parent tables for FKs. |
| `REINDEX` (non-concurrent, **target index only**) | `ACCESS EXCLUSIVE` (on index) | **Yes** (fresh planning and index scans) | **Yes** | Fresh `SELECT` planning opens and locks every index on the table, so fresh `SELECT`s can wait even if the plan picks a Seq Scan; only already-cached plans that avoid the rebuilt index continue unimpeded. |
| `VACUUM` (tail-page truncation phase, if `vacuum_truncate = on`) | `ACCESS EXCLUSIVE` (brief) | **Yes** (brief) | **Yes** (brief) | Attempts a brief non-blocking/timed lock to truncate empty trailing heap pages. |
| `ALTER TABLE` (`ADD/DROP COLUMN`, `SET NOT NULL`, `ADD CONSTRAINT ... CHECK/NOT NULL [NOT VALID]`, `DROP CONSTRAINT`, `RENAME`, `SET DEFAULT`, `ATTACH PARTITION` on child and `DEFAULT` partition, `DETACH PARTITION` on parent and child, `DETACH PARTITION CONCURRENTLY` on child in final phase), `DROP TABLE`, `TRUNCATE`, `VACUUM FULL`, `CLUSTER` | `ACCESS EXCLUSIVE` | **Yes** | **Yes** | Conflicts with every lock mode, including `SELECT`. `NOT VALID` avoids the table scan; `ATTACH PARTITION` skips scanning the child only when an existing validated `CHECK` constraint implies the partition bound. |

## Why Metadata-Only DDL Still Causes Outages

Even when an `ALTER TABLE` finishes in 1ms, it must acquire `ACCESS EXCLUSIVE` first. PostgreSQL lock grants consider conflicts against both existing holders and earlier queued waiters (the queue is not strictly FIFO: a request that does not conflict with an earlier waiter can proceed, whereas any request that conflicts with a waiting lock queues behind it).

Because `ACCESS EXCLUSIVE` conflicts with every lock mode, once `ALTER TABLE` waits behind a long-running query or an `idle in transaction` session holding `ACCESS SHARE`, every new `SELECT`, `INSERT`, `UPDATE`, and `DELETE` conflicts with that waiting `ACCESS EXCLUSIVE` request and queues behind it:

```text
Time ->
[tx1: long SELECT (ACCESS SHARE)] ----------------------------------------> (running)
             [tx2: ALTER TABLE (waiting for ACCESS EXCLUSIVE)] -----------> (blocked by tx1)
                         [tx3: SELECT (waiting for ACCESS SHARE)] --------> (blocked by tx2)
                         [tx4: UPDATE (waiting for ROW EXCLUSIVE)] -------> (blocked by tx2)
                         [tx5..tx500: app pool exhausted!] ---------------> (outage)
```

Regular autovacuum does **not** yield immediately to DDL. PostgreSQL cancels a regular autovacuum worker only from `ProcSleep()` after `deadlock_timeout` (default `1s`) fires (`CheckDeadLock()` returns `DS_BLOCKED_BY_AUTOVACUUM`), and anti-wraparound autovacuum (`autovacuum: VACUUM ... (to prevent wraparound)`) never yields at all. With a `100ms`-`500ms` `lock_timeout` and the default `1s` `deadlock_timeout`, every DDL attempt times out before PostgreSQL ever cancels autovacuum. Check `pg_stat_progress_vacuum` before retrying DDL, or lower `deadlock_timeout` below `lock_timeout` in the migration session (requires superuser or `GRANT SET ON PARAMETER deadlock_timeout` on PG 15+). For `VALIDATE CONSTRAINT`, which takes `SHARE UPDATE EXCLUSIVE` and does not block DML, use a longer `lock_timeout` (such as `2s`-`5s`) so `deadlock_timeout` can fire and cancel regular autovacuum.

## Check State to Avoid No-Op DDL

PostgreSQL acquires `ACCESS EXCLUSIVE` before checking whether an `ALTER TABLE` needs to change anything. Running `ALTER TABLE t ALTER COLUMN c DROP DEFAULT` when no default exists, or `SET NOT NULL` on an already `NOT NULL` column, still creates a lock queue.

Check `pg_attribute`, `pg_attrdef`, and `pg_constraint` before running conditional DDL:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  a.attname as column_name,
  a.attnotnull as is_not_null,
  pg_get_expr(d.adbin, d.adrelid) as column_default
from pg_attribute a
join pg_class c on c.oid = a.attrelid
join pg_namespace n on n.oid = c.relnamespace
left join pg_attrdef d on d.adrelid = a.attrelid and d.adnum = a.attnum
where n.nspname = 'public'
  and c.relkind in ('r', 'p')
  and a.attnum > 0
  and not a.attisdropped
order by c.relname, a.attnum;
```

On PG 18+, `pg_attribute.attnotnull` is `true` even for an unvalidated `NOT NULL ... NOT VALID` constraint (`convalidated = false`). To confirm a `NOT NULL` constraint is validated on PG 18+, also check `pg_constraint` where `contype = 'n'` (see [not-null-constraints.md](not-null-constraints.md)).

## Rules for Safe Lock Acquisition

- Pair every `ACCESS EXCLUSIVE` or `SHARE ROW EXCLUSIVE` DDL statement with a short `lock_timeout` and a client-side retry loop (see [lock-timeout-and-retries.md](lock-timeout-and-retries.md)).
- Do not bundle multiple tables or slow data changes into the same transaction as an `ACCESS EXCLUSIVE` DDL statement; every lock is held until `COMMIT`.
- Separate additive DDL (pre-deploy migrations) from destructive or slow DDL (post-deploy migrations) so rolling deployments do not block on locks held by incompatible queries.
