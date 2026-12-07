# Composite B-Tree Index Column Order

B-tree indexes sort entries lexicographically by the leading column, then the second column, and so on. Column order decides whether PostgreSQL reads one tight range of leaf pages or scans millions of entries.

## Rule 1: Equality Columns First, Range or Sort Columns Last

Place columns tested with `=` ahead of columns tested with `<`, `<=`, `>`, `>=`, `BETWEEN`, or used in `ORDER BY`:

```sql
-- Target query:
select id, total_cents, created_at
from orders
where account_id = $1
  and status = 'open'
  and created_at >= $2
order by created_at desc
limit 50;

-- Good composite index (equality first, range/sort last):
create index concurrently orders_account_status_created_idx
  on orders (account_id, status, created_at desc);
```

Why this works:

- `(account_id, status)` narrows the B-tree to one exact prefix.
- Within that prefix, `created_at` is already sorted, so PostgreSQL satisfies both the range predicate and `ORDER BY created_at DESC LIMIT 50` in a single index range scan with no `Sort` node.
- Putting `created_at` first (`(created_at DESC, account_id, status)`) with `LIMIT 50` can terminate early once 50 rows match. That can look fast for a very active account with recent rows, but it forces the scan to read and discard arbitrarily many other accounts' rows whenever the target account has few or no recent matches. Putting `(account_id, status, created_at DESC)` keeps cost predictable for both active and quiet accounts.

Among multiple equality columns, place the column reused by the widest set of queries first so one index covers both `(account_id)` lookups and `(account_id, status, created_at)` queries. Selectivity order between two equality columns matters mainly when one column is omitted by other queries or when relying on skip scans.

## Rule 2: Match `ORDER BY` Direction and `NULLS` Order

PostgreSQL can walk a single-column B-tree backward as easily as forward, and it can walk a multi-column B-tree backward if **all** columns reverse together. It cannot use an index to avoid a `Sort` when directions disagree.

```sql
-- Query needs mixed directions:
select id, priority, created_at
from jobs
where queue = 'default'
order by priority asc, created_at desc
limit 20;

-- Index must match the mixed sort directions (and NULLS ordering if specified):
create index concurrently jobs_queue_prio_created_idx
  on jobs (queue, priority asc, created_at desc);
```

Default B-tree ordering is `ASC NULLS LAST`; `DESC` defaults to `NULLS FIRST`. If a query specifies `ORDER BY created_at DESC NULLS LAST`, define the index column with `created_at DESC NULLS LAST` as well.

## PG 17: B-Tree SAOP (`IN` / `ANY`) Primitive Scan Optimization

Before PG 17, `WHERE status IN ('open', 'pending') ORDER BY created_at DESC` on `(status, created_at)` triggered repeated independent index descents and often required an extra sort or heavy leaf-page re-pinning.

In PG 17+, B-tree `ScalarArrayOpExpr` (SAOP) execution navigates across matching array keys inside fewer primitive index scans, keeping leaf pages pinned and avoiding redundant root-to-leaf traversals. Even with PG 17 SAOP:

- Keep `IN` / `= ANY(...)` columns after strict `=` columns when the array list is large.
- Verify with `EXPLAIN (ANALYZE, BUFFERS)` that PostgreSQL avoids an explicit `Sort` when `LIMIT` is present; if `IN` spans multiple values and you need strict global ordering by `created_at`, an `ORDER BY` sort (or `UNION ALL` top-N rewrite) is still needed because rows are grouped per `IN` value first.

## PG 18: B-Tree Skip Scan (`Index Searches`)

PostgreSQL 18 adds B-tree Skip Scan: a composite index on `(a, b)` can satisfy `WHERE b = $1` without a predicate on `a` by stepping through distinct values of `a` and probing `(a_i, b)` for each one.

```sql
-- Existing index: (tenant_tier, user_id)
-- On PG 18+, this query can use Skip Scan if tenant_tier has few distinct values:
explain (analyze, buffers)
select id from accounts where user_id = 9912;
```

Check `Index Searches: N` in the PG 18 `EXPLAIN ANALYZE` output:

- **Skip Scan works well** when the skipped leading column has very low cardinality (for example, `boolean`, 3-10 status values, or 5 tiers). `Index Searches` stays small (4-10) and buffers remain low.
- **Create a dedicated index anyway** when the leading column has high cardinality (thousands of `account_id` or `created_at` values). Skip Scan either degrades into thousands of `Index Searches` or the planner rejects it and falls back to a `Seq Scan`.

## Build Safely and Verify

Build production indexes online outside transaction blocks and confirm usage with `EXPLAIN (ANALYZE, BUFFERS)`:

```sql
-- Run outside any transaction block; disable statement_timeout for long builds, then reset:
set statement_timeout = 0;
create index concurrently orders_account_status_created_idx
  on orders (account_id, status, created_at desc);
reset statement_timeout;
```

If `CREATE INDEX CONCURRENTLY` fails or is canceled, it leaves an `INVALID` index that still incurs write overhead. Drop it with `DROP INDEX CONCURRENTLY` (or rebuild with `REINDEX INDEX CONCURRENTLY`) before retrying.
