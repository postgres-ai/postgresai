# Three-State Migration Testing

Adding a column and an index looks harmless, yet it creates three distinct planner states before, during, and after backfill. Testing only the final backfilled state misses the intermediate windows that trigger production regressions.

## Why Postgres Leaves New Columns Without Statistics

Two PostgreSQL behaviors combine to trap deployments:

1. **`ALTER TABLE ... ADD COLUMN` is metadata-only** only when there is no volatile default, `IDENTITY`, `STORED` generated column, or constrained domain (for example, even a nullable column with `DEFAULT random()` rewrites the heap; PG 18+ `VIRTUAL` generated columns and non-volatile defaults skip the rewrite). When metadata-only, it does not touch heap rows, writes nothing to `pg_statistic`, and leaves `n_mod_since_analyze` unchanged, so autovacuum will not schedule `ANALYZE`.
2. **`CREATE INDEX` and `CREATE INDEX CONCURRENTLY` do not collect column stats.** They update `pg_class` counters (`relpages`, `reltuples`, `relallvisible`, and `relallfrozen` on PG 18+) and do not write to `pg_statistic`.

Running `ANALYZE` inside `ALTER TABLE` would hold `ACCESS EXCLUSIVE` while sampling up to 30,000 heap blocks (`300 * default_statistics_target` at the default target of 100). Standalone `ANALYZE` takes `SHARE UPDATE EXCLUSIVE`, so it runs online without blocking reads or writes. See [why-small-tables-lie.md](why-small-tables-lie.md) for the `DEFAULT_NUM_DISTINCT = 200` fallback math when a column has no row in `pg_statistic`.

## The Three States to Test

Whenever a migration adds a column that application queries will filter, join, or sort on, capture `EXPLAIN (ANALYZE, BUFFERS)` immediately after each state transition:

1. **State 1: Post-DDL, missing stats.** Right after `ADD COLUMN` and `CREATE INDEX` (before `ANALYZE`). The new column has no row in `pg_statistic`, so equality predicates fall back to `1.0 / DEFAULT_NUM_DISTINCT` (`0.005`, or 0.5% of the table). Watch `OR` + `LIMIT` queries: `Seq Scan` has `startup_cost = 0` and wins on paper over `BitmapOr` + `Bitmap Heap Scan`, then scans the whole table when no rows match early.
2. **State 2: Post-`ANALYZE`, pre-backfill (all-`NULL` or single-default).** Run standalone `ANALYZE` outside the DDL transaction.
   - For an **all-`NULL` column**, `ANALYZE` writes `stanullfrac = 1.0`. Equality selectivity on the new column drops near `0.0`, and the planner switches to the index plan.
   - For a **single-default column** (for example `DEFAULT 'pending'`), `ANALYZE` writes a single 100% MCV. Equality selectivity is near **1.0** for queries matching the default value (`WHERE col = 'pending'`) and near **0.0** for non-matching values (`WHERE col = 'active'`). Test **both** matching and non-matching predicates separately.
   - Column-scoped `ANALYZE tbl (new_col)` preserves existing stats on other columns, though it still samples up to `300 * statistics_target` heap blocks and **skips expression indexes** whenever a column list is given. Run table-level `ANALYZE tbl` if the migration adds an expression index.
3. **State 3: Post-partial and full backfill + `ANALYZE`.** Staleness cuts both ways. Once early writes or a small backfill batch populate non-`NULL` values (below `autovacuum_analyze_scale_factor`), stale `stanullfrac = 1.0` underestimates row counts and can trigger bad nested loops. Capture plans **before** `ANALYZE` (stale stats), **immediately after** partial-backfill `ANALYZE`, and again after full backfill + `ANALYZE`.

## Runnable PG 17-19 Reproducer (`OR` + `LIMIT 1` Trap)

Disable autovacuum on the fixture table (`autovacuum_enabled = false`) so background autoanalyze does not skew State 1 or State 3a. Use a **late key** (`'tok_199950'`) and an **absent key** (`'tok_missing'`), because searching for an early row like `'tok_42'` lets a forward `Seq Scan` stop after 42 rows and hides the full-table scan:

```sql
drop table if exists test_orders;
create table test_orders (
  id bigint generated always as identity primary key,
  old_token text,
  payload text
) with (autovacuum_enabled = false);

insert into test_orders (old_token, payload)
select 'tok_' || g, repeat('x', 80)
from generate_series(1, 200000) g;

create index test_orders_old_token_idx on test_orders (old_token);
analyze test_orders;

-- Migration step: metadata-only ADD COLUMN + index (no ANALYZE yet)
alter table test_orders add column new_token text;
create index test_orders_new_token_idx on test_orders (new_token);

-- STATE 1: Missing stats -> planner estimates ~1,000 rows (0.5%) for new_token
-- Late key and absent key force Seq Scan to read ~200,000 rows
explain (analyze, buffers)
select id from test_orders
where new_token = 'tok_199950' or old_token = 'tok_199950'
limit 1;

explain (analyze, buffers)
select id from test_orders
where new_token = 'tok_missing' or old_token = 'tok_missing'
limit 1;

-- STATE 2: Post-ANALYZE, all-NULL -> null_frac = 1.0
-- Expect BitmapOr / Index Scan instead of full-table Seq Scan
analyze test_orders (new_token);

explain (analyze, buffers)
select id from test_orders
where new_token = 'tok_199950' or old_token = 'tok_199950'
limit 1;

-- STATE 3a: Partial backfill (1% of rows, below 10% analyze scale factor)
update test_orders set new_token = old_token where id > 198000;

-- Measure with stale stanullfrac = 1.0 first
explain (analyze, buffers)
select id from test_orders
where new_token = 'tok_199950' or old_token = 'tok_199950'
limit 1;

-- Run ANALYZE and measure the intermediate partial-backfill plan immediately
analyze test_orders (new_token);

explain (analyze, buffers)
select id from test_orders
where new_token = 'tok_199950' or old_token = 'tok_199950'
limit 1;

-- STATE 3b: Full backfill + ANALYZE
update test_orders set new_token = old_token where new_token is null;
analyze test_orders (new_token);

explain (analyze, buffers)
select id from test_orders
where new_token = 'tok_199950' or old_token = 'tok_199950'
limit 1;

drop table test_orders;
```

For a column with a constant default (for example `ADD COLUMN status text DEFAULT 'pending'`), repeat State 2 with both `WHERE status = 'pending'` (selectivity ~1.0) and `WHERE status = 'active'` (selectivity ~0.0).

## Inspect Column Statistics Between States

Run this catalog query after each state to verify `null_frac`, `n_distinct`, and pending modifications since the last `ANALYZE`:

```sql
-- verify: pg17+ (catalog)
select
  s.schemaname,
  s.tablename,
  s.attname,
  s.null_frac,
  s.n_distinct,
  s.most_common_vals::text as mcv_sample,
  t.n_mod_since_analyze,
  t.last_analyze,
  t.last_autoanalyze
from pg_stats s
join pg_stat_user_tables t
  on t.schemaname = s.schemaname
  and t.relname = s.tablename
where s.schemaname not in ('pg_catalog', 'information_schema')
order by s.schemaname, s.tablename, s.attname
limit 40;
```

To confirm State 1 (`DEFAULT_NUM_DISTINCT = 200`), filter directly by target `schemaname`, `tablename`, and `attname` instead of relying on a `LIMIT 40` list, and run as a role with `SELECT` privilege that is not restricted by RLS (`pg_stats` hides columns the calling role cannot read).
