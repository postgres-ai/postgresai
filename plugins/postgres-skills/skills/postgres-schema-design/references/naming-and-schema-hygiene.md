# Naming conventions and schema hygiene

Consistent identifiers prevent quoting bugs, broken ORM migrations, and fragile monitoring dashboards. Clean collation hygiene prevents `pg_upgrade` surprises.

## Lowercase `snake_case` instead of quoted mixed case

PostgreSQL folds every unquoted identifier to lowercase (`OrderItems` becomes `orderitems`), while double-quoted identifiers preserve exact case (`"OrderItems"`).

- Use unquoted lowercase `snake_case` for schemas, tables, columns, indexes, constraints, and functions (`order_items`, `created_at`, `tenant_id`).
- Avoid mixed-case, space-containing, or punctuation-heavy names (`"UserId"`, `"first name"`). Once created, every SQL query, migration tool, and BI report must quote them.
- Keep identifiers well under PostgreSQL's 63-byte `NAMEDATALEN - 1` limit so auto-generated sequence and constraint suffixes do not truncate and collide.

## Avoid reserved SQL keywords

Do not name tables or columns after reserved SQL keywords. They force quoting in ad-hoc queries and break simple code generators:

| Avoid (Reserved) | Use Instead |
|---|---|
| `user` | `users` or `app_users` |
| `order` | `orders` or `sort_order` |
| `group` | `groups` or `user_groups` |
| `table`, `column` | `table_name`, `column_name` |
| `check`, `constraint` | `check_name`, `health_check` |
| `limit`, `offset`, `select`, `default` | `rate_limit`, `page_offset`, `selection`, `is_default` |

(`VALUES` is a column-name keyword rather than a fully reserved keyword in PostgreSQL, though avoiding ambiguous SQL clause names still keeps queries readable.) Pick plural or singular table names consistently across the whole schema; plural names like `orders`, `customers`, and `invoices` avoid most singular reserved-word collisions (`user`, `order`, `group`).

## Explicit constraint and index naming

PostgreSQL auto-generates names for inline constraints and unnamed indexes, which makes later `DROP CONSTRAINT`, `VALIDATE CONSTRAINT`, and error parsing unpredictable across environments. Name every constraint and index explicitly using one convention:

| Object | Pattern | Example |
|---|---|---|
| Primary key | `<table>_pkey` | `orders_pkey` |
| Foreign key | `<table>_<col>_fkey` | `orders_customer_id_fkey` |
| Unique constraint | `<table>_<cols>_key` | `customers_email_key` |
| Check constraint | `<table>_<desc>_check` | `customers_email_len_check` |
| B-tree / GIN index | `<table>_<cols>_idx` | `orders_customer_id_created_at_idx` |
| Unique index | `<table>_<cols>_uidx` | `memberships_tenant_external_uidx` |

Provide an explicit index name when using `WHERE` (partial indexes), expressions, operator classes, or `USING gin / gist / brin`.

```sql
create table order_items (
  id bigint generated always as identity,
  order_id bigint not null,
  sku_code text not null,
  quantity integer not null,
  constraint order_items_pkey primary key (id),
  constraint order_items_order_id_fkey foreign key (order_id) references orders (id),
  constraint order_items_quantity_check check (quantity > 0)
);

create index order_items_order_id_idx on order_items (order_id);
```

## Collation determinism, PG 18 foreign keys, and version drift

Non-deterministic collations (such as case-insensitive ICU collations) treat distinct byte strings as equal, which complicates indexing, uniqueness, and upgrades.

### PG 18 foreign key collation rule

In **PG 18+**, PostgreSQL accepts a `FOREIGN KEY` when **both sides use deterministic collations (even with different collation names)** OR when **both sides use the exact same non-deterministic collation**. A `FOREIGN KEY` fails only when at least one side is non-deterministic and the two collations differ.

Follow these rules for text keys:
- **Prefer deterministic collations on `PRIMARY KEY`, `UNIQUE`, and `FOREIGN KEY` text columns** (`C`, `C.UTF-8` on PG 17+, or `PG_UNICODE_FAST` on PG 18+).
- **Avoid mixing a non-deterministic collation with a different collation across a `FOREIGN KEY`** (keep matching collations across joins too so equality predicates use indexes without explicit `COLLATE` casts).
- **Normalize case-insensitive values explicitly** (for example, store `lower(email)` enforced by `CHECK (email = lower(email))`, or create a functional unique index on `(lower(email))`) instead of attaching non-deterministic collations to primary keys.

### Separate issue: collation-version drift

Collation-version drift occurs when OS (`glibc`) or ICU libraries change sort order under an existing collation name. Before refreshing recorded versions, **rebuild every affected index, check constraint, and partitioned table** (`REINDEX` / re-validate), then run `ALTER DATABASE <db> REFRESH COLLATION VERSION;` (for database default collation drift) and `ALTER COLLATION <schema>.<collname> REFRESH VERSION;` (for explicit `pg_collation` drift). Refreshing the recorded version without rebuilding hides corrupted B-trees instead of fixing them.

## Audit identifier hygiene, FK collations, and version drift

Run this read-only catalog query to find quoted uppercase/space identifiers and non-deterministic collations on user columns:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  a.attname as column_name,
  coll.collname as collation_name,
  coll.collprovider as provider,
  coll.collisdeterministic as is_deterministic
from pg_attribute a
join pg_class c on c.oid = a.attrelid
join pg_namespace n on n.oid = c.relnamespace
left join pg_collation coll on coll.oid = a.attcollation
where c.relkind in ('r', 'p')
  and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
  and a.attnum > 0
  and not a.attisdropped
  and (
    c.relname ~ '[A-Z ]'
    or a.attname ~ '[A-Z ]'
    or (coll.oid is not null and not coll.collisdeterministic)
  )
order by n.nspname, c.relname, a.attnum;
```

Check for PG 18-incompatible `FOREIGN KEY` collations (flags only pairs where at least one side is non-deterministic and the collations differ; deterministic pairs with different names are valid):

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as child_table,
  con.conname as fk_name,
  ca.attname as child_col,
  ccoll.collname as child_collation,
  pa.attname as parent_col,
  pcoll.collname as parent_collation
from pg_constraint con
join pg_class c on c.oid = con.conrelid
join pg_namespace n on n.oid = c.relnamespace
join lateral unnest(con.conkey, con.confkey) as k(child_attnum, parent_attnum) on true
join pg_attribute ca on ca.attrelid = con.conrelid and ca.attnum = k.child_attnum
join pg_attribute pa on pa.attrelid = con.confrelid and pa.attnum = k.parent_attnum
left join pg_collation ccoll on ccoll.oid = ca.attcollation
left join pg_collation pcoll on pcoll.oid = pa.attcollation
where con.contype = 'f'
  and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
  and ca.attcollation <> pa.attcollation
  and (
    (ccoll.oid is not null and not ccoll.collisdeterministic)
    or (pcoll.oid is not null and not pcoll.collisdeterministic)
  )
order by n.nspname, c.relname, con.conname;
```

Check separately for collation-version drift. On PG 15+, the database default collation version lives in `pg_database.datcollversion` (whereas `pg_collation.collversion` is `NULL` for `default`), so audit both `pg_database` and `pg_collation`:

```sql
-- verify: pg17+ (catalog)
select
  d.datname as database_name,
  d.datcollversion as recorded_version,
  pg_database_collation_actual_version(d.oid) as actual_version
from pg_database d
where d.datcollversion is not null
  and d.datcollversion is distinct from pg_database_collation_actual_version(d.oid)
order by d.datname;
```

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.collname as collation_name,
  c.collversion as recorded_version,
  pg_collation_actual_version(c.oid) as actual_version
from pg_collation c
join pg_namespace n on n.oid = c.collnamespace
where c.collversion is not null
  and c.collversion is distinct from pg_collation_actual_version(c.oid)
order by n.nspname, c.collname;
```

After rebuilding every affected index, check constraint, and partitioned table, run `ALTER DATABASE <db> REFRESH COLLATION VERSION;` for drifted databases and `ALTER COLLATION <schema>.<collname> REFRESH VERSION;` for drifted collations.
