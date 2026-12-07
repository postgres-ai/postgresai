# When fixture size changes the query plan

A migration or query that passes CI on a 50-row test database can still cause a production outage on a 100M-row table. PostgreSQL's planner uses different fallback math, cost crossovers, and I/O assumptions at small scale.

## Five ways small CI tables hide production failures

### 1. `DEFAULT_NUM_DISTINCT = 200` caps at `ntuples` on tiny tables

When a column has no entry in `pg_statistic` (for example right after `ALTER TABLE ... ADD COLUMN`), `var_eq_const()` estimates equality selectivity as `1.0 / get_variable_numdistinct()`.

In PostgreSQL 17-19 (`src/backend/utils/adt/selfuncs.c`), `get_variable_numdistinct()` returns `DEFAULT_NUM_DISTINCT` (`200`) when no statistics exist, except when the table has fewer than 200 tuples, in which case it caps the fallback at `ntuples`:

- On a **50-row CI table**: `1.0 / 50 = 0.02`, estimating **1 row**. Every scan finishes in sub-millisecond time and passes CI.
- On a **500M-row production table**: `1.0 / 200 = 0.005`, estimating **2.5M rows**. Combine that with `OR` and `LIMIT 1`, and the planner picks a zero-startup `Seq Scan` that reads all 500M rows when the new column is all `NULL`.

### 2. Single-page heaps fit in one buffer

PostgreSQL reads data in 8 KiB pages. When a test table holds 100 narrow rows, the entire heap fits in 1-2 pages (`relpages <= 2`).

- A `Seq Scan` reads 1 buffer.
- An `Index Scan` reads 1 index root page plus 1 heap page (2 buffers).
- Because reading 1 heap page costs less than touching an index, the planner often picks `Seq Scan` on small tables even when a valid index exists, or it picks an index path that fails to scale once `relpages` reaches millions.

### 3. Hot RAM, visibility map, and physical layout differ from production

A small test database usually fits completely inside `shared_buffers` and OS page cache and has zero dead-tuple bloat. However, do not assume a freshly loaded fixture is automatically all-visible or ordered by primary key:

- **Visibility map:** `INSERT` does **not** mark heap pages all-visible; `VACUUM` sets the visibility map (`relallvisible`). An unvacuumed fixture can trigger unexpected `Heap Fetches` on `Index Only Scan`, while a freshly vacuumed single-stream load hides bloat and dead-tuple churn.
- **Physical tuple order:** Concurrent inserts, updates, and deletes scatter matching rows across thousands of pages in production. Check actual `relallvisible` coverage, physical heap size (`pg_relation_size()`), and `pg_stats.correlation` instead of assuming layout.

### 4. Synthetic fixtures miss skew and correlation

Small seed scripts usually insert uniform values (`status = 'active'`, 10 users, 5 rows each). They miss real production shapes:

- Columns that are 99.9% `NULL` or dominated by one value (skewed MCV lists).
- Multi-tenant hot spots where one `tenant_id` owns 40% of the table.
- Correlated columns (such as `country` and `currency`, or `status` and `archived_at`) where single-column estimates multiply selectivities and underestimate rows by 100x, causing bad nested-loop joins.

### 5. Zero concurrent lock contention

CI runs migrations in an empty cluster with one connection. It does not reproduce:

- A brief `ACCESS EXCLUSIVE` lock queuing behind a 30-second reporting `SELECT` and blocking incoming queries behind it.
- `CREATE INDEX CONCURRENTLY` waiting on a long transaction or failing with a leftover `INVALID` index.
- Autovacuum holding `SHARE UPDATE EXCLUSIVE` while DDL waits for a conflicting lock.

## Audit fixture size, visibility map, and missing stats

Run this query before trusting `EXPLAIN` output on a test database. It flags tables with fewer than 1,000 pages, fewer than 10,000 estimated rows, or columns missing planner statistics, sorted with the worst gaps first:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  c.relpages,
  c.relallvisible,
  round(100.0 * c.relallvisible / nullif(c.relpages, 0), 1) as vm_pct_est,
  greatest(c.reltuples, 0)::bigint as est_rows,
  pg_size_pretty(pg_relation_size(c.oid)) as heap_size,
  count(a.attnum) filter (where s.attname is null) as cols_missing_stats
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
left join pg_attribute a
  on a.attrelid = c.oid
  and a.attnum > 0
  and not a.attisdropped
  and a.attstattarget is distinct from 0
  and a.attgenerated != 'v'
left join pg_stats s
  on s.schemaname = n.nspname
  and s.tablename = c.relname
  and s.attname = a.attname
where c.relkind = 'r'
  and n.nspname not in ('pg_catalog', 'information_schema')
group by n.nspname, c.relname, c.relpages, c.relallvisible, c.reltuples, c.oid
having c.relpages < 1000
    or greatest(c.reltuples, 0) < 10000
    or count(a.attnum) filter (where s.attname is null) > 0
order by cols_missing_stats desc, c.relpages asc, n.nspname, c.relname
limit 30;
```

The filter `c.relkind = 'r'` audits ordinary heaps and leaf partitions with real physical pages, excluding partitioned parents (`relkind = 'p'`) whose `relpages` is always `0` even at multi-terabyte scale. `vm_pct_est` is an estimate from cached `pg_class.relallvisible / relpages` (updated by `VACUUM` and `ANALYZE`); use `pg_visibility_map_summary()` from `pg_visibility` for exact physical coverage. `cols_missing_stats` excludes columns with disabled stats (`attstattarget = 0`) and PG 18+ virtual generated columns (`attgenerated = 'v'`).

## Fixture sizing rules

A universal row floor (such as 100,000 rows) does not prove plan parity on a 500M-row production table with skewed tenants or correlated columns. Size fixtures against observed production properties instead:

1. **Match cardinality, skew, and plan crossover:** Seed enough rows and heap pages to pass the planner's actual cost crossovers (`Seq Scan` vs `Index Scan` vs `Bitmap Heap Scan` vs parallel workers) and match observed `NULL` fractions, tenant skew, and column correlations (using `random_normal()` on PG 16+ or observed production histograms).
2. **Verify physical layout:** Run `VACUUM ANALYZE` if production tables have high visibility-map coverage, or test unvacuumed/updated heaps when measuring `Heap Fetches` and bloat sensitivity.
3. **Match production planner GUCs:** Copy non-default planner GUCs (`effective_cache_size`, `random_page_cost`, `work_mem`) from production so planner cost ratios align.
4. **Use production-sized copies when available:** On PG 18+, combine restored production statistics (`pg_dump --statistics-only`) with representative physical heap and index sizes for column-distribution checks (see [imitate-prod-planner-stats.md](imitate-prod-planner-stats.md)). For full `EXPLAIN (ANALYZE, BUFFERS)` parity including real bloat and visibility-map state, run against an isolated physical backup restore (`pg_basebackup`, `pgBackRest`, `WAL-G`) or a copy-on-write clone/branch (ZFS/LVM thin snapshots, PostgresAI DBLab Engine, Neon branching, AWS Aurora cloning, or Supabase branching).
