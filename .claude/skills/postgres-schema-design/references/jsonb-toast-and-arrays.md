# JSONB, TOAST compression, and arrays

Use `jsonb` and arrays for flexible or multi-valued attributes while keeping relational keys in typed columns. Misplaced semi-structured data bloats TOAST tables and forces expensive `GIN` maintenance.

## When to use `jsonb` vs relational columns

- **Keep hot filter, join, sort, and foreign-key fields as normal typed columns.** B-tree indexes on typed columns are compact, maintain accurate planner statistics (`MCV`, histograms), and support range queries and foreign keys.
- **Use `jsonb` for sparse, dynamic, or payload-shaped attributes** (webhook bodies, user preferences, feature flags, third-party metadata).
- **Avoid `json` (plain text JSON).** `json` reparses the text on every access and cannot use `GIN` indexes. Use `json` only when you must preserve exact whitespace, key ordering, or duplicate keys.

## Indexing `jsonb`

Choose the smallest index that matches your query operators:
- **Single hot extracted key:** Create a B-tree expression index instead of a full `GIN` index:

```sql
create index events_source_idx
  on events ((payload ->> 'source'));
```

- **Containment queries (`@>`):** Use `GIN` with `jsonb_path_ops`. It hashes each path-value pair, producing a much smaller and faster index than the default `jsonb_ops` operator class:

```sql
create index events_payload_path_gin_idx
  on events using gin (payload jsonb_path_ops);

-- Uses the jsonb_path_ops GIN index:
-- select id from events where payload @> '{"env": "prod", "tier": "gold"}';
```

Use the default `jsonb_ops` only when queries require key-existence operators (`?`, `?|`, `?&`).

## TOAST storage, `fillfactor`, and PG 19 `lz4` default

When a row exceeds `TOAST_TUPLE_THRESHOLD` (~2 KiB on an 8 KiB page), PostgreSQL compresses large varlena values (`text`, `jsonb`, `bytea`, arrays) and, if still too large, stores them out-of-line in the table's `pg_toast` table.

Practical implications for schema design:
- **Updating small relational columns leaves unchanged TOAST values alone.** PostgreSQL copies the 18-byte TOAST pointer to the new tuple version without rewriting the compressed document.
- **Updating a large `jsonb` column rewrites the entire value.** Modifying one key inside a 50 KiB `jsonb` blob writes a new 50 KiB TOAST entry on every `UPDATE`, multiplying WAL and TOAST bloat. Split frequently mutated counters or status fields into dedicated columns.
- **Lower `fillfactor` on update-heavy tables** (for example, `WITH (fillfactor = 70)` or `80`) so Heap-Only Tuple (`HOT`) updates stay on the same heap page when non-indexed columns change.
- **Prefer `lz4` TOAST compression.** On **PG 19+**, `default_toast_compression` defaults to `lz4` when PostgreSQL is built with `--with-lz4` (falling back to `pglz` otherwise). On **PG 17-18**, the default is `pglz`, which is slower to compress and decompress; set `default_toast_compression = 'lz4'` or specify `COMPRESSION lz4` per column:

```sql
create table documents (
  id bigint generated always as identity primary key,
  tenant_id bigint not null,
  body jsonb compression lz4 not null
) with (fillfactor = 80);
```

## Querying nested JSON with `JSON_TABLE()` (PG 17+)

PostgreSQL 17 adds SQL-standard `JSON_TABLE()` to project nested `jsonb` arrays into typed relational columns in one pass:

```sql
select jt.sku, jt.qty
from orders as o,
lateral json_table(
  o.payload,
  '$.items[*]'
  columns (
    sku text path '$.sku',
    qty integer path '$.qty' default 0 on empty
  )
) as jt;
```

## Array pitfalls and indexing

Arrays work well for compact, bounded value lists (tags, permission codes, small numeric vectors), with four details to keep in mind:
- **PostgreSQL arrays default to lower bound `1`, but can carry any integer lower bound.** An array value can start at `0` or a negative index (for example, `'[0:2]={a,b,c}'::text[]`). Subscripts outside `[array_lower(arr, 1) .. array_upper(arr, 1)]` return `NULL` instead of raising an error. On arbitrary array inputs, use `array_lower(arr, 1)` / `array_upper(arr, 1)`, `generate_subscripts(arr, 1)`, or `unnest(arr) WITH ORDINALITY` instead of assuming lower bound `1`.
- **Use `@>` / `<@` with a `GIN` index** for membership searches (`WHERE tags @> array['postgres']` or `WHERE array[123]::bigint[] <@ member_ids`).
- **Avoid arrays for foreign-key relationships.** PostgreSQL has no native foreign-key constraint on array elements. Use a join table when referential integrity or per-element metadata matters.
- **Unpack arrays cleanly with `unnest(arr)`** (add `WITH ORDINALITY` when element order matters).

## Inspect TOAST compression and largest TOAST tables

Run this read-only catalog query to check `default_toast_compression` and find tables where TOAST dominates disk usage:

```sql
-- verify: pg17+ (catalog)
select
  current_setting('default_toast_compression') as toast_compression,
  n.nspname as schema_name,
  c.relname as table_name,
  pg_size_pretty(pg_relation_size(c.oid)) as heap_size,
  pg_size_pretty(pg_relation_size(c.reltoastrelid)) as toast_size
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
where c.relkind = 'r'
  and c.reltoastrelid <> 0
  and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
order by pg_relation_size(c.reltoastrelid) desc, c.relname
limit 20;
```
