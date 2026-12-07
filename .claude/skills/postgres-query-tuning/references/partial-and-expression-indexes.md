# Partial and Expression Indexes

Full-table B-tree indexes waste disk space, buffer pool memory, and write bandwidth when queries target only a narrow slice of rows or filter on transformed values.

## Partial Indexes for Skewed Predicates

Create a partial index with a `WHERE` clause when queries routinely inspect a small subset of a table (for example, active jobs, open orders, or non-deleted rows):

```sql
-- Only 2% of orders are open; index just those rows:
create index concurrently orders_open_account_created_idx
  on orders (account_id, created_at desc)
  where status = 'open';

-- Soft-delete pattern when most rows are archived:
create index concurrently users_active_email_idx
  on users (email)
  where deleted_at is null;
```

Benefits and HOT tradeoffs of partial indexes:

- **Smaller footprint:** an index on 2% of rows stays hot in `shared_buffers` instead of competing with the table.
- **Lower index write work:** `INSERT` and `UPDATE` operations on rows that stay outside the predicate skip writing into the partial index.
- **HOT update reality:** PG 17-19 permit HOT updates only when page free space exists and changed columns are referenced only by summarizing indexes (such as BRIN). A partial B-tree index still contributes **all** of its key, expression, and `WHERE` predicate columns to the table-wide HOT check, so changing any of those columns disables HOT updates **even for rows outside the predicate**. A partial index reduces index maintenance cost, but it does **not** restore HOT eligibility for updates to those columns.

### Planner Matching Rules for Partial Indexes

PostgreSQL only uses a partial index when the query's `WHERE` clause mathematically implies the index predicate at planning time:

- **Works:** `WHERE status = 'open' AND account_id = $1` matches `WHERE status = 'open'`.
- **Fails:** `WHERE status = $1 AND account_id = $2` (even when `$1 = 'open'`) will **not** use a generic plan on the partial index because the planner cannot prove `$1 = 'open'` for every execution. Keep the literal predicate in the SQL (`WHERE status = 'open'`) when targeting a partial index.
- **Unique partial indexes** enforce conditional uniqueness (for example, one active session per user):

```sql
create unique index concurrently sessions_one_active_per_user_uidx
  on sessions (user_id)
  where revoked_at is null;
```

## Expression Indexes

When queries filter or sort on an expression, a plain column index cannot be used unless the expression is rewritten or indexed directly:

```sql
-- Case-insensitive email lookup:
create index concurrently users_lower_email_idx
  on users (lower(email));

-- JSONB field lookup (preferred over GIN when querying one specific key).
-- Pair with a query containing `payload ? 'order_ref'`, or omit the WHERE predicate
-- if the real lookup cannot imply it:
create index concurrently events_order_ref_idx
  on events ((payload ->> 'order_ref'))
  where payload ? 'order_ref';

-- Matching query that implies the partial predicate (verify with EXPLAIN ANALYZE):
select id, created_at
from events
where payload ? 'order_ref'
  and (payload ->> 'order_ref') = $1;
```

### Mandatory Post-Creation `ANALYZE`

PostgreSQL collects column statistics for table columns, **not** automatically when you create an expression index. Without statistics on the indexed expression, the planner uses generic fallback selectivity estimates and often chooses a `Seq Scan`.

Run `ANALYZE` right after `CREATE INDEX CONCURRENTLY` on any expression index:

```sql
-- Disable statement_timeout for long concurrent builds on large tables, then reset:
set statement_timeout = 0;
create index concurrently users_lower_email_idx on users (lower(email));
reset statement_timeout;
analyze users;
```

Check `pg_stats` on the index name (rather than the table name) to verify expression statistics exist:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as index_name,
  s.attname,
  s.n_distinct,
  s.null_frac
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
join pg_index i on i.indexrelid = c.oid
left join pg_stats s
  on s.schemaname = n.nspname
 and s.tablename = c.relname
where i.indexprs is not null
order by n.nspname, c.relname
limit 20;
```

### Exact Expression and Immutability Rules

- **Exact match required:** the query must repeat the exact expression (`WHERE lower(email) = lower($1)` matches `(lower(email))`; `WHERE lower(trim(email)) = ...` does not).
- **Function must be `IMMUTABLE`:** timezone-sensitive expressions like `created_at::date` on `timestamptz` are `STABLE`, not `IMMUTABLE`, and fail `CREATE INDEX`. Pin the timezone explicitly: `((created_at at time zone 'UTC')::date)`.
- **Virtual generated columns (PG 18+):** PG 18 defaults generated columns to `VIRTUAL` (`GENERATED ALWAYS AS (...) VIRTUAL`), though indexing a virtual generated column still requires either an expression index or switching to a `STORED` generated column depending on workload needs.

## PG 17+ Safe `search_path` Requirement

Starting in PostgreSQL 17, maintenance commands (`CREATE INDEX`, `REINDEX`, `ANALYZE`, `VACUUM`, `CLUSTER`) execute index functions under a restricted `search_path` (`pg_catalog, pg_temp`) to prevent object-spoofing attacks.

If you reference a custom SQL or PL/pgSQL function inside an expression index or partial index predicate:

1. Attach `SET search_path = pg_catalog, pg_temp` to the function definition and **schema-qualify** every trusted table, function, type, and operator inside the function body (for example, `app.normalize_sku(val)`).
2. Do **not** add `public` (or another schema) to `search_path` without first verifying its ACLs so untrusted roles lack `CREATE` privilege on that schema.

Unqualified custom functions that worked on PG 16 can fail during `CREATE INDEX`, `REINDEX`, or `ANALYZE` after upgrading to PG 17+.
