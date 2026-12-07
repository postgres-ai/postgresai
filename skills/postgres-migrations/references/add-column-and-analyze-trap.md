# Adding columns and the `ANALYZE` planner trap

Adding a column is usually fast on modern PostgreSQL, but queries that filter, join, or sort on the new column can switch from index scans to full sequential scans until standalone `ANALYZE` runs.

## Fast defaults vs table rewrites

Nullability alone does **not** guarantee a metadata-only `ADD COLUMN`:

- **Metadata-only (no heap rewrite):** Nullable column with no default and no constrained domain; non-volatile `DEFAULT` (PG 11+, nullable or `NOT NULL`, stored in `pg_attribute.attmissingval`); PG 18+ `VIRTUAL` generated columns (`GENERATED ALWAYS AS (expr)` defaults to `VIRTUAL` in PG 18+, and PG 18 `VIRTUAL` generated columns cannot be indexed). Wrap `ADD COLUMN` in a `lock_timeout` retry loop.
- **Full table rewrite (or scan) under `ACCESS EXCLUSIVE`:** Volatile `DEFAULT` (`random()`, `clock_timestamp()`, `gen_random_uuid()`, PG 18+ `uuidv7()`), `IDENTITY` columns, `STORED` generated columns, and constrained domains (`CHECK` or `NOT NULL`). For volatile defaults, add nullable, set the default for new rows, and backfill in batches.

```sql
-- pg18+: metadata-only virtual generated column (no table rewrite; cannot be indexed in pg18)
alter table events add column event_day date generated always as ((created_at at time zone 'utc')::date);
```

## The `ADD COLUMN` + `OR` + `LIMIT 1` sequential scan incident

After adding nullable `new_column` and an index to a 500M-row table (PG 18, `REL_18_STABLE`) without a backfill, this query picked a **Sequential Scan** across hundreds of millions of rows until standalone `ANALYZE` ran:

```sql
select id, payload
from events
where new_column = $1
   or old_column = $1
limit 1;
```

### Why missing stats cause this plan (PG 18 source)

Source references below match PostgreSQL `REL_18_STABLE` commit [`72ab0515`](https://github.com/postgres/postgres/tree/72ab0515ef7bf08fb47487cb8589b5fd7fd8c0f1):

1. **Missing `pg_statistic` fallback:** `var_eq_const()` in `src/backend/utils/adt/selfuncs.c` (for a bound constant, or `var_eq_non_const()` for generic `$1`) finds no stats row and no unique index, calls `get_variable_numdistinct()`, and gets `DEFAULT_NUM_DISTINCT = 200` (`selfuncs.h`). Selectivity becomes `1 / 200 = 0.005` (~2.5M estimated rows on 500M rows).
2. **`OR` keeps the overestimate:** `clauselist_selectivity_or()` (`src/backend/optimizer/path/clausesel.c`) computes `s1 + s2 - s1 * s2`, so the whole `WHERE` clause stays near ~2.5M rows regardless of `old_column = $1`.
3. **`LIMIT 1` favors zero startup cost:** `get_cheapest_fractional_path()` (`src/backend/optimizer/plan/planner.c`) interpolates linearly between `startup_cost` and `total_cost` (`costsize.c`). `cost_seqscan()` has `startup_cost = 0`, so the planner expects a hit in ~200 rows.
4. **`BitmapOr` loses on startup cost:** `cost_bitmap_heap_scan()` (`costsize.c`) puts the index scan into `startup_cost`. Seq Scan wins on paper, then scans up to 500M rows because `new_column` is all `NULL`.

### Why auto-`ANALYZE` does not run after `ADD COLUMN` / `CREATE INDEX`

- `ADD COLUMN` is metadata-only (`ATExecAddColumn()` in `tablecmds.c` calls `StoreAttrMissingVal()` in `heap.c`) and does not bump `mod_since_analyze` (`relation_needs_vacanalyze()` in `autovacuum.c`).
- `CREATE INDEX` updates `pg_class` counters (`index_update_stats()` in `index.c`), not `pg_statistic`.
- Running `ANALYZE` inside `ADD COLUMN` would hold `AccessExclusiveLock` (`AlterTableGetLockLevel()` in `tablecmds.c`) while reading up to `300 * attstattarget` blocks (commonly 30,000 at default `100`, `analyze.c`). Standalone `ANALYZE` takes `ShareUpdateExclusiveLock` (`analyze_rel()` in `analyze.c`).

### Standalone `ANALYZE` fix and two subtleties

Standalone `ANALYZE` runs `compute_scalar_stats()` (`analyze.c`) and writes `stanullfrac = 1.0`, so `var_eq_const()` (`selfuncs.c`) computes `0.0` selectivity for `new_column = $1`.

1. **Re-`ANALYZE` after backfill or early writes.** Once non-`NULL` rows arrive, `stanullfrac = 1.0` goes stale and skews plans in the opposite direction until `ANALYZE` runs again (do not wait for `autovacuum_analyze_scale_factor`).
2. **`ANALYZE tbl (col)` limits.** Column-scoped `ANALYZE` preserves other columns' stats (`update_attstats()` in `analyze.c`), still samples up to `300 * attstattarget` heap blocks, and **skips expression indexes** (`analyze.c`). Run table-level `ANALYZE tbl` when adding an expression index.

## Safe `ADD COLUMN` sequence

1. Run `ALTER TABLE ... ADD COLUMN` inside a short `lock_timeout` client-side retry loop (outside any outer transaction).
2. Create indexes with `CREATE INDEX CONCURRENTLY` (outside any transaction, with an explicit name).
3. Run standalone `ANALYZE tbl` (or `ANALYZE tbl (col)` if no expression indexes were added) **after** `ADD COLUMN` and **before** deploying queries that filter, join, or sort on the new column.
4. Re-run `ANALYZE tbl` after backfilling or after initial production writes.

## Find columns missing planner statistics

`pg_stats` hides columns the calling role lacks `SELECT` privilege on and tables with Row Level Security (RLS) enabled unless the role bypasses RLS (`BYPASSRLS` or superuser). Run with full read and RLS visibility, or inspect `pg_statistic` as a superuser. This query uses `IS DISTINCT FROM 0` (because PG 17+ stores default `attstattarget` as `NULL`) to skip only disabled stats (`attstattarget = 0`) and PG 18+ virtual generated columns (`attgenerated = 'v'`; PG 19 supports explicit extended stats on virtual columns), and uses `(c.relkind = 'p' OR c.reltuples > 1000)` so unanalyzed partitioned parents (`reltuples` stays `0` or `-1` because autovacuum skips `'p'`) are not silently skipped:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  a.attname as column_name,
  c.reltuples::bigint as est_rows
from pg_attribute a
join pg_class c on c.oid = a.attrelid
join pg_namespace n on n.oid = c.relnamespace
left join pg_stats s
  on s.schemaname = n.nspname
 and s.tablename = c.relname
 and s.attname = a.attname
where n.nspname not in ('pg_catalog', 'information_schema')
  and c.relkind in ('r', 'p')
  and (c.relkind = 'p' or c.reltuples > 1000)
  and a.attnum > 0
  and not a.attisdropped
  and a.attstattarget is distinct from 0
  and a.attgenerated != 'v'
  and s.attname is null
order by c.reltuples desc;
```
