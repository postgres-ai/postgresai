# Foreign keys and constraints

Constraints belong in the database so broken data cannot enter from background jobs, scripts, or secondary services. Pair every constraint with the right index and locking pattern.

## Index referencing foreign keys

PostgreSQL requires a `UNIQUE` or `PRIMARY KEY` index on the **referenced** (parent) columns, but it does **not** automatically index the **referencing** (child) columns.

Without an index on the child foreign-key column:
- Every `DELETE` or primary-key `UPDATE` on the parent triggers a full sequential scan of the child table.
- Those scans hold row locks longer and cause lock timeouts or deadlocks under concurrency.
- Joins from parent to child miss index lookups.

```sql
create table invoices (
  id bigint generated always as identity primary key,
  customer_id bigint not null references customers (id),
  created_at timestamptz not null default now()
);

create index invoices_customer_id_idx on invoices (customer_id);
```

If queries filter by `(customer_id, created_at)`, a composite index starting with `customer_id` covers both the foreign key check and the query. Do not rely on a partial index (`WHERE ...`) to back a foreign key unless its predicate covers every non-null referencing row (for example, `WHERE customer_id IS NOT NULL` on a nullable FK column).

### Find structural candidates for unindexed foreign keys

Run this read-only catalog query to find foreign keys lacking a valid, non-partial B-tree index whose leading columns cover the referencing columns. Treat the output as **structural candidates**, not an automatic index-creation list:

```sql
-- verify: pg17+ (catalog)
with fk_cols as (
  select
    con.oid as con_oid,
    con.conname,
    n.nspname as schema_name,
    c.relname as table_name,
    con.conrelid,
    con.conkey,
    pg_relation_size(c.oid) as table_bytes
  from pg_constraint con
  join pg_class c on c.oid = con.conrelid
  join pg_namespace n on n.oid = c.relnamespace
  where con.contype = 'f'
    and con.conparentid = 0
    and c.relkind = 'r'
    and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
)
select
  f.schema_name,
  f.table_name,
  f.conname as fk_name,
  pg_size_pretty(f.table_bytes) as table_size,
  (
    select string_agg(a.attname, ', ' order by u.ord)
    from unnest(f.conkey) with ordinality as u(attnum, ord)
    join pg_attribute a on a.attrelid = f.conrelid and a.attnum = u.attnum
  ) as fk_columns
from fk_cols f
where not exists (
  select 1
  from pg_index i
  join pg_class ic on ic.oid = i.indexrelid
  join pg_am am on am.oid = ic.relam
  where i.indrelid = f.conrelid
    and i.indisvalid
    and am.amname = 'btree'
    and i.indpred is null
    and i.indnkeyatts >= cardinality(f.conkey)
    and (
      select array_agg(k order by ord)
      from unnest(i.indkey::smallint[]) with ordinality as ik(k, ord)
      where ord <= i.indnkeyatts
        and ord <= cardinality(f.conkey)
    ) @> f.conkey
    and (
      select array_agg(k order by ord)
      from unnest(i.indkey::smallint[]) with ordinality as ik(k, ord)
      where ord <= i.indnkeyatts
        and ord <= cardinality(f.conkey)
    ) <@ f.conkey
)
order by f.table_bytes desc, f.schema_name, f.table_name;
```

Before adding an index for a candidate:
- **Check catalog caveats:** This query restricts to non-inherited foreign keys on regular heap tables (`conparentid = 0` and `relkind = 'r'`) so partitioned tables do not duplicate parent and child FKs with `0 bytes` for `'p'`; audit partitioned tables across their leaf partitions separately. It also matches leading column numbers and `amname = 'btree'`, not whether the index collation and operator family match the referential-integrity equality lookup, and it ignores partial indexes (including a usable `WHERE fk_col IS NOT NULL` index on a nullable column).
- **Evaluate workload need:** Check whether parent rows are actually deleted or have primary keys updated, how large the child table is, whether an existing composite index can be extended instead, and what plan the actual RI check uses.

## `UNIQUE NULLS NOT DISTINCT` (PG 15+)

Standard SQL treats two `NULL` values as distinct in a `UNIQUE` index, allowing multiple rows with `(tenant_id, NULL)`. On PG 15+, enforce at-most-one `NULL` row with `NULLS NOT DISTINCT` instead of maintaining two partial unique indexes:

```sql
create unique index memberships_tenant_external_uidx
  on memberships (tenant_id, external_key)
  nulls not distinct;
```

## Temporal constraints (PG 18+)

PostgreSQL 18 adds native temporal primary keys, unique constraints, and foreign keys using range types (`tstzrange`, `daterange`) with `WITHOUT OVERLAPS` and `PERIOD`:

```sql
-- Requires btree_gist when combining scalar equality (=) with range overlap (&&)
create extension if not exists btree_gist;

create table room_prices (
  room_id bigint not null,
  valid_during daterange not null,
  price_cents bigint not null,
  primary key (room_id, valid_during without overlaps)
);

create table room_bookings (
  booking_id bigint generated always as identity primary key,
  room_id bigint not null,
  stay_during daterange not null,
  foreign key (room_id, period stay_during)
    references room_prices (room_id, period valid_during)
);
```

This replaces custom triggers for preventing overlapping validity windows and enforcing temporal coverage. A temporal foreign key does not require the child range to sit inside a single parent row: it is satisfied by the **combined coverage of multiple adjacent parent periods**:

```sql
-- Two adjacent parent price periods cover [2026-06-01, 2026-06-10) continuously:
insert into room_prices (room_id, valid_during, price_cents) values
  (101, '[2026-06-01, 2026-06-05)', 15000),
  (101, '[2026-06-05, 2026-06-10)', 18000);

-- Succeeds because the two contiguous parent periods jointly cover [2026-06-03, 2026-06-08):
insert into room_bookings (room_id, stay_during)
values (101, '[2026-06-03, 2026-06-08)');
```

If there were any uncovered gap (for example, `2026-06-05` missing between the two parent rows), PostgreSQL rejects the booking insert.

## Exclusive / polymorphic ownership with `num_nonnulls()`

When a row must belong to exactly one parent (for example, either a `user_id` or an `org_id`, never both and never neither), enforce it with `num_nonnulls()`:

```sql
alter table api_tokens
  add constraint api_tokens_owner_check
  check (num_nonnulls(user_id, org_id) = 1);
```

`num_nonnulls()` scales cleanly to 3+ parent columns without verbose `CASE` or boolean algebra. On live tables, add the constraint with `NOT VALID` and then run `VALIDATE CONSTRAINT`.

## `CHECK` constraints vs `ENUM` types

- **Prefer `text` + `CHECK (status IN (...))` or a small lookup table** for statuses that evolve over time. Changing a `CHECK` constraint online uses `NOT VALID` -> `VALIDATE CONSTRAINT` -> `DROP CONSTRAINT` with brief metadata locks.
- **Treat `ENUM` types carefully.** PostgreSQL lets you append new labels with `ALTER TYPE ... ADD VALUE`, and PG 17 allows using a new value in the same transaction only when the enum type was **created in that same transaction** (adding a value to an **existing** enum still fails with `SQLSTATE 55P04` if used in the same transaction). You also cannot drop or rename-merge enum values cleanly without recreating the type and rewriting dependent columns.
- **PG 18+ additions:** Foreign keys on partitioned tables support `NOT VALID`, and `CHECK` / `FOREIGN KEY` constraints support `NOT ENFORCED` for catalog-documented integrity during staged migrations.
