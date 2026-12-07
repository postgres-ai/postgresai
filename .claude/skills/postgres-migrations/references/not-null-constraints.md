# Adding and Dropping `NOT NULL` Constraints Safely

Running `ALTER TABLE t ALTER COLUMN c SET NOT NULL` directly on an existing large table acquires `ACCESS EXCLUSIVE` and holds it while PostgreSQL scans the entire table to prove no `NULL` values exist. On a multi-hundred-gigabyte table, that blocks all reads and writes for minutes.

## New Columns vs Existing Columns

- **New column with non-volatile `DEFAULT` (PG 11+):** `ALTER TABLE t ADD COLUMN c text NOT NULL DEFAULT 'unknown'` is metadata-only and does not scan the table. Wrap it in a `lock_timeout` retry loop and skip the multi-step flow below.
- **Existing column:** Validate non-nullability with a `NOT VALID` constraint first so the table scan runs under `SHARE UPDATE EXCLUSIVE`, allowing reads and writes to continue.

## PG 18+ Native `NOT NULL ... NOT VALID`

PostgreSQL 18 stores `NOT NULL` constraints in `pg_constraint` (`contype = 'n'`) and supports adding them as `NOT VALID` directly, removing the temporary `CHECK` constraint step. Adding `NOT NULL ... NOT VALID` **leaves existing `NULL` rows in place** until `VALIDATE CONSTRAINT` runs, while immediately setting `pg_attribute.attnotnull = true` (`convalidated = false`) and enforcing non-null on all new `INSERT`s and any `UPDATE` touching an existing `NULL` row (even updating an unrelated column).

**Rollout order matters:** deploy compatible application writers that stop writing `NULL` **and** repair existing `NULL` rows in batches before running `VALIDATE CONSTRAINT`.

```sql
-- 1. Deploy non-null writers and backfill existing NULLs in batches first.

-- 2. Brief ACCESS EXCLUSIVE with lock_timeout retry (no table scan)
alter table orders
  add constraint chk_orders_customer_id_nn not null customer_id not valid;

-- 3. Full scan under SHARE UPDATE EXCLUSIVE (reads and writes continue;
--    2s-5s lock_timeout lets deadlock_timeout cancel regular autovacuum)
begin;
set local lock_timeout = '2s';
set local statement_timeout = 0;
alter table orders
  validate constraint chk_orders_customer_id_nn;
commit;
```

Because `pg_attribute.attnotnull` is already `true` while `convalidated = false`, checking `attnotnull` alone cannot prove the column is validated or free of existing `NULL` rows; query `pg_constraint` where `contype = 'n'` as well:

```sql
-- verify: pg18+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  con.conname as constraint_name,
  con.convalidated as is_validated
from pg_constraint con
join pg_class c on c.oid = con.conrelid
join pg_namespace n on n.oid = c.relnamespace
where con.contype = 'n'
  and not con.convalidated
order by c.relname, con.conname;
```

## PG 12-17 Four-Step `CHECK` Constraint Pattern

On PG 17 (and any deployment targeting PG 12-17), use a `CHECK (col IS NOT NULL) NOT VALID` constraint:

1. **Enforce in app and backfill.** Deploy application changes that prevent new `NULL` writes, then backfill existing `NULL` rows in batches (see [batched-backfills.md](batched-backfills.md)).
2. **Add `NOT VALID` check** (inside a `lock_timeout` retry loop):
   ```sql
   alter table orders
     add constraint chk_orders_customer_id_nn check (customer_id is not null) not valid;
   ```
   This takes a brief `ACCESS EXCLUSIVE` lock, enforces the check for all new and updated rows right away, and skips scanning existing rows.
3. **Validate concurrently** (in a separate transaction with `SET LOCAL statement_timeout = 0` and a `2s`-`5s` `lock_timeout`):
   ```sql
   begin;
   set local lock_timeout = '2s';
   set local statement_timeout = 0;
   alter table orders validate constraint chk_orders_customer_id_nn;
   commit;
   ```
   `VALIDATE CONSTRAINT` takes `SHARE UPDATE EXCLUSIVE`, so reads and writes continue while PostgreSQL scans the table. A `2s`-`5s` `lock_timeout` exceeds the default `1s` `deadlock_timeout` so PostgreSQL can cancel regular autovacuum instead of timing out on every attempt.
4. **Promote to `SET NOT NULL` and drop the check** (optional; inside one `lock_timeout`-retried transaction):
   ```sql
   begin;
   set local lock_timeout = '100ms';
   alter table orders alter column customer_id set not null;
   alter table orders drop constraint chk_orders_customer_id_nn;
   commit;
   ```
   Keep both statements in **one transaction** so `DROP CONSTRAINT` reuses the already-held `ACCESS EXCLUSIVE` lock instead of acquiring a second lock. Do **not** merge them into one comma-separated `ALTER TABLE ... ALTER COLUMN ... SET NOT NULL, DROP CONSTRAINT ...` statement: PostgreSQL executes `DROP CONSTRAINT` (`AT_PASS_DROP`) before `SET NOT NULL` (`AT_PASS_COL_ATTRS`), which removes the validated check before `SET NOT NULL` inspects it and forces a full table scan. Since PG 12, running `SET NOT NULL` first sees the validated `CHECK (customer_id IS NOT NULL)` constraint and skips the table scan. On partitioned tables, confirm every partition has the validated check before promoting the parent.

## Multi-Column and Polymorphic `NOT NULL`

When a table requires exactly one (or at least one) non-null column across sharding keys or polymorphic foreign keys, use `num_nonnulls()` inside a `NOT VALID` check constraint:

```sql
-- brief ACCESS EXCLUSIVE with lock_timeout retry
alter table audit_events
  add constraint chk_audit_owner_nn check (num_nonnulls(user_id, org_id) = 1) not valid;

-- separate transaction with statement_timeout = 0 and 2s-5s lock_timeout
begin;
set local lock_timeout = '2s';
set local statement_timeout = 0;
alter table audit_events validate constraint chk_audit_owner_nn;
commit;
```

## Dropping `NOT NULL` Safely

- **Order of rollout:** Run `ALTER TABLE t ALTER COLUMN c DROP NOT NULL` in a pre-deploy migration **before** deploying application code that writes `NULL`.
- **Separate DDL from DML:** Do not combine `DROP NOT NULL` with data updates in the same transaction; wrap it in its own `lock_timeout` retry transaction.
- **Avoid no-op locks:** Check `pg_attribute.attnotnull` first so re-runs do not take `ACCESS EXCLUSIVE` unnecessarily (to confirm a column is *validated* `NOT NULL` on PG 18+, also check `pg_constraint` where `contype = 'n'` and `convalidated = true`).
- **Partitioned tables:** Run `DROP NOT NULL` on the parent table. PostgreSQL rejects dropping `NOT NULL` on a child partition while the parent still enforces it.
