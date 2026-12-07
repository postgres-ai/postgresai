# Foreign keys without deadlocks or downtime

Foreign keys lock **two tables at once**: the referencing (child) table and the referenced (parent) table. Adding or dropping a foreign key without `NOT VALID` and aligned lock ordering causes table-scan stalls or AB-BA deadlocks with normal application traffic.

## Foreign key lock modes (child and parent)

Exact locks on both tables: `ADD CONSTRAINT ... FOREIGN KEY (...) NOT VALID` acquires `SHARE ROW EXCLUSIVE` on **both** the referencing child and referenced parent; `VALIDATE CONSTRAINT` takes `SHARE UPDATE EXCLUSIVE` on the child and `ROW SHARE` on the parent; `DROP CONSTRAINT` takes `ACCESS EXCLUSIVE` on **both** child and parent.

| Statement | Lock on Child (Referencing) | Lock on Parent (Referenced) | Safe Live? |
|---|---|---|---|
| `ADD CONSTRAINT fk FOREIGN KEY ...` (without `NOT VALID`) | `SHARE ROW EXCLUSIVE` (full scan!) | `SHARE ROW EXCLUSIVE` | **No** (blocks writes during scan) |
| `ADD CONSTRAINT fk FOREIGN KEY ... NOT VALID` | `SHARE ROW EXCLUSIVE` (brief) | `SHARE ROW EXCLUSIVE` (brief) | Yes (with `lock_timeout` + workload lock order) |
| `VALIDATE CONSTRAINT fk` | `SHARE UPDATE EXCLUSIVE` | `ROW SHARE` | Yes (`statement_timeout = 0`, `2s`-`5s` `lock_timeout`) |
| `DROP CONSTRAINT fk` | `ACCESS EXCLUSIVE` (brief) | `ACCESS EXCLUSIVE` (brief) | Yes (with `lock_timeout` + workload lock order) |

Watch out for `DROP CONSTRAINT`: dropping a foreign key acquires `ACCESS EXCLUSIVE` on **both** child and parent, blocking even `SELECT` queries on the parent table if it queues.

## Reducing AB-BA deadlocks (`reverse_lock_order`)

Many application transactions lock the parent row first and then modify the child row. When you run `ALTER TABLE child ADD CONSTRAINT ...` or `ALTER TABLE child DROP CONSTRAINT ...`, PostgreSQL locks the **child** table first and the **parent** table second. Opposite lock acquisition order triggers AB-BA deadlocks under concurrent load.

Locking the **parent (referenced)** table first inside your `lock_timeout`-retried transaction prevents AB-BA deadlocks when your application workload follows parent -> child lock order. Verify the actual transaction lock order in your workload first (if key transactions lock child -> parent, parent-first locking does not eliminate every deadlock, and if a migration touches multiple child tables, lock them in a consistent order):

```sql
-- Adding a foreign key safely (run inside client lock_timeout retry loop):
begin;
-- optional: requires superuser or GRANT SET ON PARAMETER deadlock_timeout (PG 15+)
-- set local deadlock_timeout = '50ms';
set local lock_timeout = '100ms';
lock table accounts in share row exclusive mode;
alter table orders
  add constraint fk_orders_account_id
  foreign key (account_id) references accounts (id)
  not valid;
commit;

-- Validate in a separate transaction (no write blocking;
-- 2s-5s lock_timeout lets deadlock_timeout cancel regular autovacuum):
begin;
set local lock_timeout = '2s';
set local statement_timeout = 0;
alter table orders validate constraint fk_orders_account_id;
commit;
```

Use a `2s`-`5s` `lock_timeout` for `VALIDATE CONSTRAINT`: `SHARE UPDATE EXCLUSIVE` does not block DML, and a timeout above the default `1s` `deadlock_timeout` lets PostgreSQL cancel conflicting regular autovacuum instead of timing out on every retry.

Add `ON DELETE RESTRICT` / `SET NULL` / `CASCADE` only when explicitly required by the domain. Avoid defaulting to `ON DELETE CASCADE`, which can trigger large, unexpected child deletes and lock amplification.

Use `ACCESS EXCLUSIVE` on the parent when dropping a foreign key:

```sql
-- Dropping a foreign key safely (run inside client lock_timeout retry loop):
begin;
-- optional: requires superuser or GRANT SET ON PARAMETER deadlock_timeout (PG 15+)
-- set local deadlock_timeout = '50ms';
set local lock_timeout = '100ms';
lock table accounts in access exclusive mode;
alter table orders drop constraint if exists fk_orders_account_id;
commit;
```

For `deadlock_timeout` / `log_lock_waits` privilege grants (`PGC_SUSET`), why `log_lock_failures` does not log DDL timeouts, and how to observe blockers while a DDL attempt is actively waiting, see [lock-timeout-and-retries.md](lock-timeout-and-retries.md).

## Index ordering and table drops

- **Index before FK (workload check):** Run `CREATE INDEX CONCURRENTLY` on the child referencing column(s) **before** adding the foreign key when parent rows are deleted or have key updates, or when queries filter or join the child by the FK. Match the FK's column order, operator class, and collation so PostgreSQL uses the index instead of scanning the child table.
- **Drop FK before index:** Do not drop a foreign key's supporting index while the foreign key still exists.
- **Drop FKs before `DROP TABLE`:** Before dropping a parent table, drop every incoming foreign key one-by-one in separate `lock_timeout`-retried transactions. Do not use `DROP TABLE parent CASCADE`, which silently grabs `ACCESS EXCLUSIVE` across every referencing table in unpredictable order.

## Partitioned tables (PG 18+ improvement)

PostgreSQL 18 adds support for `ADD CONSTRAINT ... FOREIGN KEY ... NOT VALID` on a **referencing** partitioned table. On PG 17, `NOT VALID` foreign keys are rejected when the **referencing** (child) table is partitioned, so you must validate child rows beforehand or add constraints per child partition before attaching.

## Inspect unvalidated and incoming foreign keys

Check for unvalidated foreign keys or all incoming references before dropping a table or index:

```sql
-- verify: pg17+ (catalog)
select
  ns_child.nspname || '.' || child.relname as child_table,
  con.conname as fk_name,
  ns_parent.nspname || '.' || parent.relname as parent_table,
  con.convalidated as is_validated,
  pg_get_constraintdef(con.oid) as fk_definition
from pg_constraint con
join pg_class child on child.oid = con.conrelid
join pg_namespace ns_child on ns_child.oid = child.relnamespace
join pg_class parent on parent.oid = con.confrelid
join pg_namespace ns_parent on ns_parent.oid = parent.relnamespace
where con.contype = 'f'
order by con.convalidated, parent_table, child_table;
```
