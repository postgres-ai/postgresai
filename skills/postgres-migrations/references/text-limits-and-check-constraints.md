# Text length limits and `CHECK` constraints

Avoid `varchar(N)` for string length limits on live tables. Use `text` combined with a named `CHECK` constraint so you can raise, lower, or drop limits without table rewrites.

## Choosing `text` + `CHECK` over `varchar(N)`

In PostgreSQL, `text`, `varchar`, and `varchar(N)` share the same physical storage and runtime performance. The difference shows up during schema changes:

- **Lowering `varchar(255)` to `varchar(100)`** via `ALTER TABLE ... ALTER COLUMN ... TYPE varchar(100)` rewrites the entire table under `ACCESS EXCLUSIVE`.
- **Changing a `CHECK (char_length(col) <= N)` constraint** does not rewrite the table. You add the new constraint with `NOT VALID`, run `VALIDATE CONSTRAINT` under `SHARE UPDATE EXCLUSIVE`, and drop the old constraint under a brief metadata lock.

```sql
-- 1. Add new length limit without scanning existing rows (lock_timeout retry loop)
alter table users
  add constraint chk_users_bio_len_500 check (char_length(bio) <= 500) not valid;

-- 2. Validate existing rows without blocking reads or writes
--    (2s-5s lock_timeout lets deadlock_timeout cancel regular autovacuum)
begin;
set local lock_timeout = '2s';
set local statement_timeout = 0;
alter table users validate constraint chk_users_bio_len_500;
commit;

-- 3. Drop the previous length limit (lock_timeout retry loop)
alter table users drop constraint if exists chk_users_bio_len_1000;
```

## General `CHECK` constraints without blocking

Apply the same two-step `NOT VALID` + `VALIDATE CONSTRAINT` pattern to every `CHECK` constraint added to an existing table:

1. `ALTER TABLE t ADD CONSTRAINT chk_name CHECK (predicate) NOT VALID;` inside a `lock_timeout` retry loop. New inserts and updates are checked right away; existing rows are not scanned. Note three-valued logic: `CHECK` treats `NULL` as `UNKNOWN` and passes, so pair with `NOT NULL` when `NULL` must be rejected.
2. `ALTER TABLE t VALIDATE CONSTRAINT chk_name;` in a separate transaction with `SET LOCAL statement_timeout = 0` and a `2s`-`5s` `lock_timeout`. It holds only `SHARE UPDATE EXCLUSIVE`, so reads and writes continue during the scan, and exceeding the default `1s` `deadlock_timeout` lets PostgreSQL cancel regular autovacuum instead of timing out repeatedly.

Inspect unvalidated `CHECK` constraints across the database:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  con.conname as constraint_name,
  pg_get_constraintdef(con.oid) as constraint_def
from pg_constraint con
join pg_class c on c.oid = con.conrelid
join pg_namespace n on n.oid = c.relnamespace
where con.contype = 'c'
  and not con.convalidated
order by c.relname, con.conname;
```

## PG 18 and PG 19 `NOT ENFORCED` constraints

- **PG 18+:** Supports `NOT ENFORCED` on `CHECK` and `FOREIGN KEY` constraints (`ALTER TABLE t ADD CONSTRAINT chk_name CHECK (...) NOT ENFORCED;`) and `ALTER CONSTRAINT ... [NOT] ENFORCED` on foreign keys. A `NOT ENFORCED` constraint is stored in metadata for documentation or staged rollouts, does not validate writes, and is **not** trusted by the query planner for constraint exclusion or optimizations.
- **PG 19+:** Extends `ALTER TABLE t ALTER CONSTRAINT chk_name [NOT] ENFORCED` to `CHECK` constraints as well. **Locking warning:** switching from `NOT ENFORCED` to `ENFORCED` via `ALTER CONSTRAINT ... ENFORCED` on **either** a foreign key (PG 18+) or a `CHECK` constraint (PG 19+) holds `ACCESS EXCLUSIVE` for a **full table scan**. On live large tables, do **not** run `ALTER CONSTRAINT ... ENFORCED`; instead, add a new `NOT VALID` constraint, run `VALIDATE CONSTRAINT` under `SHARE UPDATE EXCLUSIVE`, and drop the old `NOT ENFORCED` constraint.
