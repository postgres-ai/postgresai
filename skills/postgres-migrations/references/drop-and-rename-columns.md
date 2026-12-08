# Dropping columns, changing defaults, and renaming tables

Removing or renaming schema objects breaks running application nodes during rolling deployments unless you separate code changes from DDL across releases.

## 3-release expand-contract column drop

1. **Release 1 (Stop reading and writing):** Remove all application references to the column. Configure your ORM to exclude it from generated `SELECT` lists (for example, `self.ignored_columns += ["legacy_col"]` in Rails ActiveRecord, or explicit column lists without `SELECT *`). Deploy and wait until all old app instances exit.
2. **Release 2 (Post-deployment migration):**
   - Inspect dependent views, triggers, indexes, constraints, and RLS policies.
   - Recreate any dependent views without the column first.
   - Drop indexes on the column using `DROP INDEX CONCURRENTLY IF EXISTS`.
   - Drop the column inside a `lock_timeout` retry loop:
     ```sql
     alter table orders drop column if exists legacy_col;
     ```
   - **Never run `DROP COLUMN ... CASCADE`.** Even without `CASCADE`, `DROP COLUMN` automatically drops local indexes and table constraints on that column; `CASCADE` additionally drops external dependents like views and foreign keys silently.
3. **Release 3 (Cleanup):** Remove the ORM column-ignore rule.

### Check dependent views and objects before dropping

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  a.attname as column_name,
  d.classid::regclass as dependent_catalog,
  pg_describe_object(d.classid, d.objid, d.objsubid) as dependent_object,
  d.deptype
from pg_depend d
join pg_attribute a on a.attrelid = d.refobjid and a.attnum = d.refobjsubid
join pg_class c on c.oid = a.attrelid
join pg_namespace n on n.oid = c.relnamespace
where d.refclassid = 'pg_class'::regclass
  and n.nspname = 'public'
  and a.attnum > 0
  and not a.attisdropped
  and d.deptype in ('n', 'a')
order by c.relname, a.attname;
```

## Dropped columns still occupy disk space

`ALTER TABLE ... DROP COLUMN` is metadata-only because PostgreSQL marks `pg_attribute.attisdropped = true` and leaves the column bytes (including plaintext PII) inside existing heap tuples until rewritten by tuple updates, `VACUUM`, or online repack. Dropped columns also continue counting toward PostgreSQL's 1,600-column per-table limit.

To reclaim physical space online without holding `ACCESS EXCLUSIVE` for a full rewrite:
- **PG 17 and PG 18:** Use `pg_repack` (or wait for natural tuple updates + `VACUUM` if rows churn quickly).
- **PG 19:** Use native `REPACK (CONCURRENTLY) tbl;` outside a transaction block. Ordinary permanent heap tables and eligible leaf partitions qualify, provided the table has a usable non-deferrable primary key or unique `REPLICA IDENTITY` index (a PK alone is insufficient if `REPLICA IDENTITY` is `FULL` or `NOTHING`, or if the only candidate key is deferrable) and no `INVALID` indexes. Unlogged tables, temporary tables, and tables with `user_catalog_table = on` are unsupported. Plan for extra disk space and WAL (spiking streaming standby replay lag), a final `ACCESS EXCLUSIVE` swap lock (avoid a short `lock_timeout`, which aborts after doing all copy work, and watch for standby `40001` query cancellations), and a ~104M cap on concurrent `UPDATE`/`DELETE` tuple changes. `REPACK (CONCURRENTLY)` is **not MVCC-safe** for snapshots taken before `REPACK` started: a pre-`REPACK` transaction that first accesses the relation after the swap can see an empty table.

## Changing or dropping column defaults under partial inserts

Many ORMs omit columns from `INSERT` statements when the in-memory value matches the schema default. If you change or drop a column's `DEFAULT` while older app nodes are still running, those omitted columns insert the wrong value or fail with a `NOT NULL` violation.

Use a 3-step rollout:
1. **Release M:** Change app code to write the column value explicitly on every `INSERT` (bypassing ORM partial-insert skipping).
2. **Release M (post-deploy):** Run `ALTER TABLE t ALTER COLUMN c SET DEFAULT ...` or `DROP DEFAULT` inside a `lock_timeout` retry loop (check `pg_attrdef` first to skip no-op DDL).
3. **Release M+1:** Remove the explicit-write guard if the new default now matches the app.

## Renaming columns and tables safely

- **Renaming a column:** Treat a rename as expand-contract (add new column -> dual-write or sync trigger -> backfill -> switch reads -> drop old column). Renaming directly breaks running app instances that cache the old name.
- **Renaming a table:** Avoid `ALTER TABLE old_name RENAME TO new_name` while active queries, trigger functions, or logical subscribers still expect `old_name`:
  - **OID vs name behavior:** Local triggers and publication membership follow the table's relation OID, so they stay attached after a rename. Separate break risks come from textual table names inside trigger function bodies (`pg_proc.prosrc`) and logical replication subscribers, which map tables by schema + relation name. Audit both before renaming.
  - **Compatibility `VIEW` transition:** When you need read/write compatibility across a deploy, rename or swap inside a `lock_timeout` retry transaction and expose a compatibility `VIEW` (`CREATE VIEW old_name WITH (security_invoker = true) AS SELECT ... FROM new_name;` on PG 15+ so views over RLS tables do not bypass caller RLS policies via the view owner) during the transition release. Test the view against your **actual ORM write paths**, including `INSERT ... ON CONFLICT`, generated keys, and returning clauses, before deploying.
