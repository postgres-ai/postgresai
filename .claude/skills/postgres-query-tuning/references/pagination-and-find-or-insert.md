# Keyset Pagination, N+1 Elimination, and Find-or-Insert

Application query patterns often hurt PostgreSQL more than missing indexes. Fix pagination depth, chatty loops, and bloated upsert patterns directly in SQL.

## Keyset (Cursor) Pagination vs `OFFSET`

`OFFSET N LIMIT 20` forces PostgreSQL to scan, sort, and discard `N` rows on every page request. Page 5,000 (`OFFSET 100000`) touches 100,020 rows and shifts items across pages whenever concurrent inserts arrive.

Replace `OFFSET` with keyset pagination using a row-value tuple comparison and a unique tie-breaker column (`id`):

```sql
-- Composite index matching filter + exact tuple sort direction:
create index concurrently orders_account_created_id_idx
  on orders (account_id, created_at desc, id desc);

-- First page:
select id, created_at, total_cents
from orders
where account_id = $1
order by created_at desc, id desc
limit 20;

-- Next page (pass last row's created_at as $2 and id as $3):
select id, created_at, total_cents
from orders
where account_id = $1
  and (created_at, id) < ($2, $3)
order by created_at desc, id desc
limit 20;
```

Preconditions and rules for reliable keyset pagination:

- **Non-null sort keys required:** with PostgreSQL's default `DESC NULLS FIRST`, a `NULL` `created_at` makes `(created_at, id) < (NULL, $3)` evaluate to `UNKNOWN`, stranding the cursor on that page. Enforce `NOT NULL` on sort-key columns (recommended) or implement a null-aware cursor with explicit `NULLS LAST` and `IS NULL` branches.
- **Include a unique tie-breaker (`id`):** without `id`, rows sharing the same `created_at` are skipped or duplicated across page boundaries.
- **Require immutable ordering keys (or a single `REPEATABLE READ` snapshot):** keyset cursors assume sort-key values stay stable across page requests. If an `UPDATE` changes a row's ordering column across the cursor boundary between requests, that row can be skipped or returned twice. Paginate on immutable keys (such as `(created_at, id)`), or run multi-page reads inside one `REPEATABLE READ` transaction snapshot.
- **Match sort direction and comparator:** descending pagination (`ORDER BY created_at DESC, id DESC`) uses `<`; **forward ascending pagination** (`ORDER BY created_at ASC, id ASC`) uses `>` (`(created_at, id) > ($2, $3)`). Both columns in a row-value tuple must sort in the same direction for `Index Cond` pushdown. For mixed directions (`created_at DESC, id ASC`), expand to `(created_at < $2) OR (created_at = $2 AND id > $3)` and verify `Index Cond` in `EXPLAIN (ANALYZE, BUFFERS)`.
- **Constant cost:** buffers stay O(log N) on page 10,000 just like page 1.

## Eliminating N+1 Query Loops

Running `SELECT ... FROM items WHERE order_id = $1` 500 times inside an application loop multiplies network round trips, `pg_stat_statements` QPS, and `LWLock:LockManager` overhead.

Batch lookups into one query with `= ANY($1::bigint[])`:

```sql
-- Single round trip, stable query shape, works with prepared statements:
select order_id, sku, qty
from order_items
where order_id = any($1::bigint[]);
```

Prefer `= ANY($1::bigint[])` over dynamically generating `IN ($1, $2, ..., $500)`: a single array parameter reuses one prepared plan and keeps parser overhead low (PG 18 squashes inline literal lists like `IN (1, 2, 3)` under one `queryid` in `pg_stat_statements`, and PG 19 extends squashing to `PARAM_EXTERN` parameter lists like `IN ($1, $2)`, but dynamic `IN` lists still create separate plans and extra parsing work).

For multi-column batch lookups or bulk `UPDATE`s, pass parallel arrays into `unnest()`. Validate **equal array lengths** and **unique IDs** before updating: mismatched array lengths cause `unnest()` to pad the shorter array with `NULL`s (silently nulling columns), and duplicate IDs make `UPDATE ... FROM` apply an arbitrary matching row.

```sql
-- Precondition: caller enforces cardinality($1) = cardinality($2) and unique item_ids.
with payload as (
  select u.item_id, u.new_qty
  from unnest($1::bigint[], $2::int[]) as u(item_id, new_qty)
  where cardinality($1::bigint[]) = cardinality($2::int[])
)
update inventory i
set stock_qty = p.new_qty
from payload p
where i.item_id = p.item_id;
```

## Find-or-Insert Without Dead-Tuple Bloat

Consider reading a row by unique key and inserting it only if missing, returning the row in one statement.

Bare `ON CONFLICT DO UPDATE` hurts on conflict-heavy keys because PostgreSQL evaluates `nextval()` **before** probing the unique index (burning a sequence value on every hit) and then runs a real MVCC `UPDATE` even for a no-op `SET name = EXCLUDED.name` (writing a dead tuple and emitting update WAL on every conflict):

```sql
-- Avoid ON CONFLICT DO NOTHING alone (returns 0 rows when the row already exists).
-- Avoid bare ON CONFLICT DO UPDATE (writes a dead tuple, generates update WAL,
-- updates indexes, and advances the sequence on every hit even when nothing changed):
insert into tags (name)
values ($1)
on conflict (name) do update set name = excluded.name
returning id, name;
```

### PG 17 and PG 18: Select-First CTE with Race-Safe Fallback

Try `SELECT` first so existing-row hits do zero writes and burn zero sequence values. Keep `ON CONFLICT DO UPDATE` only as the fallback for the rare concurrent race window between `SELECT` and `INSERT`, so the statement still returns a row under contention:

```sql
with input_val(name) as (
  values ($1::text)
),
existing as (
  select t.id, t.name
  from tags t
  join input_val v using (name)
),
inserted as (
  insert into tags (name)
  select name from input_val
  except
  select name from existing
  on conflict (name) do update set name = excluded.name
  returning id, name
)
select id, name from existing
union all
select id, name from inserted;
```

### PG 19+: Native `INSERT ... ON CONFLICT DO SELECT`

PostgreSQL 19 adds native `ON CONFLICT DO SELECT [FOR UPDATE | SHARE]`, returning existing rows directly with **zero dead tuples** and **zero dummy-update WAL bloat** on conflict hits:

```sql
-- PG 19+ native find-or-insert (no dead tuples, no dummy-update WAL):
insert into tags (name)
values ($1)
on conflict (name) do select
returning id, name;
```

Two important nuances on PG 19+:

- **Row locking:** use `DO SELECT FOR UPDATE` (or `FOR SHARE`) when the same transaction will immediately lock or update the returned row.
- **Sequence consumption:** if `id` uses a `GENERATED` identity or `SERIAL` sequence and most calls conflict, `nextval()` still runs **before** conflict detection on a plain `INSERT ... ON CONFLICT DO SELECT`. Use plain `DO SELECT` when there is no sequence or gaps are acceptable; keep the select-first CTE above (replacing `DO UPDATE` with `DO SELECT`) when avoiding sequence burn at high QPS is also required.
