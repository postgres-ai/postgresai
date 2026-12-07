# OR and LIMIT query plan traps

Combining `OR` across different columns with `LIMIT` is a common cause of sudden full-table `Seq Scan`s in PostgreSQL, even when every filtered column has a healthy B-tree index.

## Why `WHERE a = $1 OR b = $2 LIMIT N` picks a `Seq Scan`

PostgreSQL compares two plans for cross-column `OR` + `LIMIT`:

1. **`BitmapOr` + `Bitmap Heap Scan`:** scans both indexes, builds two bitmaps in memory, merges them, and only then returns the first row. Startup cost is high.
2. **`Seq Scan` with `LIMIT`:** startup cost is zero. If the planner estimates 1,000 matching rows scattered evenly across the table, it expects to find `LIMIT 1` in the first 0.1% of heap pages and stop early.

When the planner **overestimates** matching rows (for example, actual matches are 0 rows or clustered at the end of the table), the zero-startup `Seq Scan` wins on estimated cost and then reads the entire table at runtime.

### The missing-statistics `ADD COLUMN` trap

Right after `ALTER TABLE events ADD COLUMN new_col text;` and `CREATE INDEX CONCURRENTLY ...`, `pg_statistic` has no entry for `new_col`. PostgreSQL falls back to a default selectivity estimate, which can flip `WHERE new_col = $1 OR old_col = $2 LIMIT 1` to a full `Seq Scan` until `ANALYZE` runs:

```sql
-- Run ANALYZE right after adding and indexing a column used in OR + LIMIT:
analyze events (new_col);
```

See the `postgres-migrations` skill (reference `add-column-and-analyze-trap.md`) for the full missing-statistics mechanism, `StoreAttrMissingVal()` behavior, and migration checklist.

## Fix: rewrite cross-column `OR` + `LIMIT` to `UNION ALL` top-N

Even with fresh statistics, skewed or rare values can still push the planner into a `Seq Scan` or a large `BitmapOr`. Rewrite the query into per-branch top-N index scans combined with `UNION ALL`, using a deterministic unique tie-breaker (`id DESC`) in **all three** `ORDER BY` clauses when stable top-N ordering matters:

```sql
-- Slow pattern (risks Seq Scan or large BitmapOr before LIMIT):
select id, created_at, sender_id, recipient_id
from messages
where sender_id = $1
   or recipient_id = $1
order by created_at desc, id desc
limit 20;

-- Fast rewrite: each branch returns up to 20 rows in index order
select id, created_at, sender_id, recipient_id
from (
  (
    select id, created_at, sender_id, recipient_id
    from messages
    where sender_id = $1
    order by created_at desc, id desc
    limit 20
  )
  union all
  (
    select id, created_at, sender_id, recipient_id
    from messages
    where recipient_id = $1
      and sender_id is distinct from $1
    order by created_at desc, id desc
    limit 20
  )
) combined
order by created_at desc, id desc
limit 20;
```

Back each branch with a composite index matching the filter, sort order, and tie-breaker:

```sql
create index concurrently messages_sender_created_id_idx
  on messages (sender_id, created_at desc, id desc);

create index concurrently messages_recipient_created_id_idx
  on messages (recipient_id, created_at desc, id desc);
```

Operational details for this rewrite:

- Each branch **returns** up to 20 rows in exact `ORDER BY` order, and the outer `ORDER BY ... LIMIT 20` sorts at most 40 rows in memory.
- `AND sender_id IS DISTINCT FROM $1` prevents duplicate rows when `$1` matches both columns, without requiring `UNION` deduplication over large inputs.
- **Check `Rows Removed by Filter` on the second branch:** the recipient branch can still scan many newer self-addressed messages (`sender_id = $1 AND recipient_id = $1`) before 20 non-duplicate rows survive its filter. Measure that branch in `EXPLAIN (ANALYZE, BUFFERS)` if self-addressed rows are common.

## PG 18 `OR` to `= ANY(array)`: eligible same-column predicates

PostgreSQL 18 added a planner optimization that can fold eligible **same-column** `OR` equality chains into `= ANY(array)`:

```sql
-- PG 18+ can convert eligible same-column OR chains into status = ANY(ARRAY[...]):
select id, created_at
from orders
where status = 'open'
   or status = 'pending'
   or status = 'retry';
```

Combined with PG 17 B-tree SAOP primitive scans, eligible same-column `OR` lists can use a single B-tree scan instead of a `BitmapOr`. This transformation is not guaranteed for every plan or operator, so verify with `EXPLAIN (ANALYZE, BUFFERS)`.

**Cross-column boundary:** PG 18 does **not** fold cross-column `OR` predicates (`WHERE a = $1 OR b = $2`) into `= ANY(array)`. PostgreSQL still handles cross-column `OR` via `BitmapOr` (or `Seq Scan`), so cross-column `OR` + `LIMIT` still needs fresh `ANALYZE` statistics and often the `UNION ALL` top-N rewrite on PG 18 and PG 19.

## Secondary trap: `ORDER BY ... LIMIT 1` scanning the wrong index

A related early-termination trap happens without `OR`:

```sql
-- Table has indexes on (created_at) and (account_id), but not (account_id, created_at):
select id from orders where account_id = $1 order by created_at desc limit 1;
```

If `account_id = $1` has very few rows (or none), PostgreSQL may walk the `(created_at DESC)` index backward expecting an early match, scanning millions of pages belonging to other accounts. Fix it with a composite index `(account_id, created_at DESC)` (or if an index cannot be added, wrap `ORDER BY created_at + interval '0'` only as a temporary fallback after verifying with `EXPLAIN (ANALYZE, BUFFERS)`).
