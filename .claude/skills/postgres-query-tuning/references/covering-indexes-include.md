# Covering Indexes (`INCLUDE`) and Index-Only Scans

An `Index Scan` traverses the B-tree and then fetches each matching heap page to read columns outside the index and check tuple visibility. When rows are scattered across pages, heap fetches dominate buffer counts. A covering index enables an `Index Only Scan`.

## How `INCLUDE` Works

Use `INCLUDE (col1, col2)` to store non-key payload columns only in B-tree leaf pages, leaving upper branch pages small and unchanged:

```sql
-- Target query:
select id, total_cents, status
from orders
where account_id = $1
  and created_at >= $2
order by created_at desc
limit 20;

-- Key columns filter and sort; INCLUDE columns avoid heap fetches.
-- Disable statement_timeout for long concurrent builds on large tables, then reset:
set statement_timeout = 0;
create index concurrently orders_account_created_cov_idx
  on orders (account_id, created_at desc)
  include (id, total_cents, status);
reset statement_timeout;
```

Why `INCLUDE` works better than appending payload columns to the key list:

- **Compact B-tree branches:** internal nodes store only key columns, keeping tree depth low and branch pages in cache.
- **Preserves `UNIQUE` semantics:** `CREATE UNIQUE INDEX ... ON accounts (email) INCLUDE (id, status)` enforces uniqueness on `email` alone while covering `id` and `status`.
- **No B-tree operator class needed:** `INCLUDE` accepts data types that lack B-tree ordering operators (such as core `point`, `box`, `polygon`, or `circle`).

### Size, Error, and Deduplication Tradeoffs

- **Index-tuple size errors:** wide `INCLUDE` values (such as long `text` or large `jsonb`) do not merely inflate leaf pages and accelerate splits. If an included value exceeds B-tree's maximum index tuple size (~2,704 bytes on 8 KiB pages, after compression), future `INSERT` or `UPDATE` statements fail with `index row size ... exceeds btree version 4 maximum`. Test with realistic maximum payloads before deploying.
- **B-tree deduplication disabled:** PostgreSQL disables B-tree key deduplication on any index with `INCLUDE` columns. On tables with many duplicate keys, an `INCLUDE` index can grow significantly larger than an ordinary B-tree.

## Visibility Map Dependency and `Heap Fetches`

PostgreSQL does not store MVCC visibility metadata (`xmin`/`xmax`) inside index tuples. To skip the heap during an `Index Only Scan`, PostgreSQL checks the table's **visibility map (VM)**:

- If the heap page bit is marked **all-visible**, PostgreSQL returns the tuple straight from the index (`Heap Fetches: 0`).
- If the bit is unset (because the page received an `INSERT`, `UPDATE`, or `DELETE` since the last `VACUUM`), PostgreSQL fetches the heap page anyway.

Inspect `Heap Fetches` in `EXPLAIN (ANALYZE, BUFFERS)`:

```text
Index Only Scan using orders_account_created_cov_idx on orders
  Index Cond: ((account_id = 42) AND (created_at >= '2026-01-01'))
  Heap Fetches: 0
  Buffers: shared hit=4
```

If `Heap Fetches` is high relative to `actual rows`:

1. Check autovacuum lag on the table (especially insert-only tables, where `autovacuum_vacuum_insert_scale_factor` controls VM maintenance).
2. Lower per-table `autovacuum_vacuum_scale_factor` (for example, `0.02` or `0.01`) and `autovacuum_vacuum_insert_scale_factor` so `VACUUM` refreshes the visibility map more frequently.
3. On **PG19+**, normal query scans can opportunistically set visibility map all-visible bits during page pruning, reducing `Heap Fetches` between autovacuum runs on tables that receive steady reads after writes.

## Write Amplification and the HOT Update Trap

Covering indexes carry a steep write cost on mutable tables:

- Every column listed in `INCLUDE (...)` belongs to a non-summarizing B-tree index and **disables HOT (Heap-Only Tuple) updates** whenever an `UPDATE` modifies that column.
- Once HOT is disabled for an `UPDATE`, PostgreSQL inserts a new tuple pointer into **every** index on the table, not just the covering index.
- Adding `INCLUDE (status, updated_at)` to speed up one `SELECT` can double or triple write I/O, WAL volume, and index bloat on an `UPDATE`-heavy table.

Guidelines for `INCLUDE` columns:

- **Good `INCLUDE` columns:** immutable or rarely changed narrow columns (`id`, `created_at`, `currency_code`, `user_id`).
- **Bad `INCLUDE` columns:** frequently updated fields (`updated_at`, `last_seen_at`, `retry_count`, mutable `status`) and wide payload columns (`payload`, `body`).
- Benchmark both the target `SELECT` (buffer and latency reduction) and the table's hot `UPDATE` paths (HOT update ratio in `pg_stat_user_tables`: `n_tup_hot_upd / nullif(n_tup_upd, 0)`) before keeping a covering index.

Inspect the current HOT ratio on candidate tables before adding `INCLUDE` columns:

```sql
-- verify: pg17+ (catalog)
select
  schemaname,
  relname,
  n_tup_upd,
  n_tup_hot_upd,
  round((100.0 * n_tup_hot_upd / nullif(n_tup_upd, 0))::numeric, 1) as hot_upd_pct
from pg_stat_user_tables
where n_tup_upd > 0
order by n_tup_upd desc
limit 20;
```
