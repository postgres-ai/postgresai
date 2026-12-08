# Choosing index types and inspecting tuple sparseness

Start with B-tree for standard OLTP predicates. Switch to GIN, GiST, BRIN, or Hash only when the data type, operator, or storage pattern requires it.

## Index type selection matrix

| Type | Best For | Key Caveats and PG 17-19 Notes |
|---|---|---|
| **B-tree** | `=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `ORDER BY`, `IS NULL`, prefix `LIKE 'abc%'`, `UNIQUE`, `INCLUDE` | Default choice. Use `text_pattern_ops` for prefix `LIKE` on non-`C` collations. |
| **GIN** | `jsonb` containment (`@>`), full-text search (`tsvector @@ tsquery`), arrays (`@>`, `&&`), `pg_trgm` substring `ILIKE '%foo%'` | High write overhead; `fastupdate` pending list flushes cause latency spikes. PG 18 adds parallel GIN `CREATE INDEX` and `amcheck` `gin_index_check()`. |
| **GiST** | PostGIS geometry, range types (`tstzrange`, `int4range`), exclusion constraints (`btree_gist`), KNN `<->` distance ordering | Lossy on some types (requires heap recheck). Required for PG 18 `WITHOUT OVERLAPS` temporal constraints. |
| **BRIN** | Huge (tens/hundreds of GB) append-only tables with strong value locality per block range (`created_at`, monotonic `id`) | Tiny size (KB vs GB), summarizing index that allows HOT updates when changed columns appear only in summarizing indexes, PG 17 adds parallel BRIN build. Weak on scattered rows. |
| **Hash** | Equality-only (`=`) on wide keys (long text/URLs) where B-tree key size is excessive | WAL-logged since PG 10, but no sorting, no ranges, no `UNIQUE`, no `INCLUDE`, no multi-column support. Rarely needed over B-tree. |

## Practical notes on GIN and BRIN

### GIN operator classes for `jsonb`

Default `jsonb_ops` indexes every key and value separately, supporting `@>`, `?`, `?|`, and `?&`. If your queries only use `@>` containment (or `@?` / `@@` jsonpath), use `jsonb_path_ops`:

```sql
-- Disable statement_timeout for long GIN builds on large tables, then reset:
set statement_timeout = 0;
create index concurrently events_payload_path_gin_idx
  on events using gin (payload jsonb_path_ops);
reset statement_timeout;
```

`jsonb_path_ops` produces a much smaller index (often 2-5x smaller) with faster searches and lower write cost. If write latency spikes on a busy GIN table, inspect `gin_pending_list_limit` (default 4 MB) or test `WITH (fastupdate = off)` to trade steady write cost for predictable latency.

### BRIN summaries and block locality

BRIN effectiveness depends on how tightly values cluster within each block range (`pages_per_range`, default 128 pages = 1 MiB) and on the chosen operator class (`minmax`, `minmax_multi`, `inclusion`, or `bloom`):

- Global `abs(correlation)` near `1.0` in `pg_stats` is a practical **heuristic** for default `minmax` BRIN, **not** a universal requirement for every BRIN index. However, even ~1% out-of-order rows (`correlation = +0.99`) can span many block ranges and defeat default `minmax` pruning (~8-9x more buffers). Prefer `minmax_multi` (which stores multiple value ranges per block group) when outliers exist, or `bloom` for unordered equality with bounded distinctness.
- Inspect `pg_stats.correlation` as a first check for `minmax` candidates, then verify actual range pruning with `EXPLAIN (ANALYZE, BUFFERS)` on representative queries:

```sql
-- verify: pg17+ (catalog)
select
  schemaname,
  tablename,
  attname,
  round(correlation::numeric, 3) as correlation
from pg_stats
where schemaname = 'public'
  and correlation is not null
order by abs(correlation) desc
limit 20;
```

Use `pages_per_range = 32` or `16` for tighter pruning on time-series tables. Summarize trailing ranges via autovacuum (`autosummarize = on`) or `brin_summarize_new_values()`.

## Inspecting tuple sparseness via `ctid`

Even with a healthy B-tree `Index Scan`, a query returning 10 rows can touch 13+ buffers (104+ KiB) if those 10 tuples live on 10 different 8 KiB heap pages. Inspect physical locations with the hidden `ctid` system column (`(block_number, tuple_offset)`):

```sql
-- Quick check: are matching rows packed into 1 page or scattered across dozens?
select ctid, id, user_id
from orders
where user_id = 101469
limit 20;
```

To count distinct heap pages per key or inspect rows inside one page:

- **PG 17-18:** extract block number with `(ctid::text::point)[0]::bigint`.
- **PG 19+:** use native `tid_block(ctid)` and `tid_offset(ctid)` (no text/point casting):

```sql
-- PG 19+: measure how many heap pages store rows for one user
select
  count(*) as row_count,
  count(distinct tid_block(ctid)) as heap_pages_touched
from orders
where user_id = 101469;
```

Do not run `WHERE tid_block(ctid) = 1274` on a huge table in production without expecting a `Seq Scan` (`ctid` cannot be indexed; only direct `WHERE ctid = '(1274,12)'` or `ctid >= '(1274,0)' AND ctid < '(1275,0)'` uses a fast `Tid Scan` / `Tid Range Scan`).

### Fixing severe tuple sparseness

1. **Covering index (`INCLUDE`):** switch from `Index Scan` to `Index Only Scan` to avoid heap pages altogether (best when `INCLUDE` columns are narrow and immutable).
2. **Table maintenance and partitioning:** remove bloat (`pg_repack` or PG 19 `REPACK (CONCURRENTLY)`) and partition by time or tenant to tighten locality.
3. **Physical ordering (`pg_repack --order-by` or `CLUSTER`):** packs rows along **one** chosen index. Avoid `CLUSTER` online because it takes an `ACCESS EXCLUSIVE` lock; note that future `UPDATE`s scatter tuples again over time.
