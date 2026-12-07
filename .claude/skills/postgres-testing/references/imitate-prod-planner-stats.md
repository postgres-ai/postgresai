# Imitate production planner statistics

You can reproduce production column selectivities and tune planner cost settings on a small non-production PostgreSQL instance. The planner does not inspect physical CPU cores, host RAM, or disk hardware. It relies on planner GUCs, relation and attribute statistics, **and actual physical heap and index block counts**.

## Step 1: copy planner-affecting GUCs from production

Run this query on production to extract every non-default setting that changes planner cost math:

```sql
-- verify: pg17+ (catalog)
select
  format('%s = %s', name, quote_literal(current_setting(name))) as config_line,
  unit,
  context
from pg_settings
where source <> 'default'
  and (
    name ~ '(work_mem$|^enable_|_cost$|scan_size$|effective_cache_size|^jit)'
    or name ~ '(^geqo|default_statistics_target|constraint_exclusion|cursor_tuple_fraction)'
    or name ~ '(collapse_limit$|parallel|plan_cache_mode)'
  )
order by name;
```

Three rules for GUC parity:

- **`shared_buffers` vs `effective_cache_size`:** `shared_buffers` does **not** affect the planner (it changes executor buffer hit/read ratios). `effective_cache_size` **does** affect the planner. You can set `effective_cache_size = '750GB'` on an 8 GiB test machine to match a 1 TiB production host.
- **Match `random_page_cost` and `seq_page_cost`.** If production runs fast NVMe with `random_page_cost = 1.1`, set `random_page_cost = 1.1` on the test box even if the test disk is slow. Execution time will be slower, while planner cost ratios stay aligned.
- **Check the PG 19 `jit` default:** `jit` defaults to `off` in PG 19 (it defaulted to `on` in PG 17 and 18). Include `jit` explicitly when comparing across major versions.

## Step 2 (PG 18+): native statistics dump and restore

PostgreSQL 18 adds native planner statistics export and import (`pg_restore_relation_stats()` and `pg_restore_attribute_stats()`).

### Critical empty-heap limit (`tableam.c`)

Restoring `relpages = 850000` and `reltuples = 100000000` onto an **empty 0-block heap** does **not** make PostgreSQL plan as a 100M-row table. In `table_relation_estimate_size()` (`src/backend/access/table/tableam.c`), PostgreSQL reads the actual physical block count via `RelationGetNumberOfBlocks()` and scales stored tuple density (`reltuples / relpages`) by the current physical page count. On a 0-page heap, that calculation yields 0 estimated tuples before clamping, and sequential scan I/O cost uses the real physical block count.

What this means in practice:

- **Use `pg_restore_attribute_stats()` and `pg_restore_relation_stats()` for column distribution and selectivity experiments** (testing MCV skew, `null_frac`, and histograms without synthesizing complex value distributions).
- **True plan parity requires representative physical heap and index sizes.** Seed realistic physical pages (or restore a physical copy/clone) before relying on plan choices, and treat `EXPLAIN` estimated rows and `pg_relation_size()` as a **checked precondition** before interpreting any plan.
- **For full physical and stats parity without manual seeding**, use a production-sized physical restore (`pg_basebackup`, `pgBackRest`, `WAL-G`) or a copy-on-write clone/branch (ZFS/LVM thin snapshots, PostgresAI DBLab Engine, Neon branching, AWS Aurora cloning, or Supabase branching).
- **Empty-table `ANALYZE` behavior:** Running `ANALYZE` on a 0-row table resets `pg_class.relpages` and `reltuples` to `0`, while attribute statistic updates are guarded by `numrows > 0`, so existing attribute rows in `pg_statistic` are skipped rather than overwritten with zeroes. Avoid running `ANALYZE` on a seeded test table if you want to keep manually imported attribute statistics intact.

### Dump stats from production with `pg_dump`

```bash
# Schema + statistics (no table rows; PG 18/19 reject --schema-only --statistics)
pg_dump --no-data --statistics -d prod_db -f schema_and_stats.sql

# Statistics only (into an existing matching schema)
pg_dump --statistics-only -d prod_db -f stats_only.sql
```

**PG 18+ variadic argument names:** `pg_restore_relation_stats()` and `pg_restore_attribute_stats()` use `'schemaname'`, `'relname'`, and (for attributes) `'attname'`, **not** `'relation'`.

**Data sensitivity warning:** Exported planner statistics (`pg_dump --statistics-only`, `most_common_vals`, and `histogram_bounds`) can contain real customer values or PII even though no heap rows are exported. Restrict access to exported stats files and scrub or mask sensitive values before sharing them outside trusted environments.

### Inject column distributions via SQL (PG 18+)

Populate a physically sized fixture first so heap and index block counts are non-zero, then use `pg_restore_attribute_stats()` (and `pg_restore_relation_stats()` matching physical scale) to test skewed distributions. Verify `EXPLAIN` estimated rows as a precondition:

```sql
-- verify: pg18+
drop table if exists stats_demo;
create table stats_demo (id bigint primary key, status text, tenant_id int)
  with (autovacuum_enabled = false);
insert into stats_demo (id, status, tenant_id)
select g, 'placeholder', g % 100
from generate_series(1, 50000) g;
create index stats_demo_status_idx on stats_demo (status);

-- Inject skewed column stats (99% NULL, 0.8% 'active', 0.2% 'pending')
select pg_restore_attribute_stats(
  'schemaname', 'public',
  'relname', 'stats_demo',
  'attname', 'status',
  'inherited', false,
  'null_frac', 0.99::real,
  'avg_width', 8::int,
  'n_distinct', 5::real,
  'most_common_vals', '{active,pending}'::text,
  'most_common_freqs', '{0.008,0.002}'::real[]
);

-- Precondition check: confirm physical pages > 0 and estimated rows (~400 for 0.8% of 50k)
select relpages, reltuples::bigint, pg_size_pretty(pg_relation_size(oid)) as heap_size
from pg_class where relname = 'stats_demo';

explain select id from stats_demo where status = 'active';
drop table stats_demo;
```

Remember that restored statistics affect **`EXPLAIN` plan choice only**. Running `EXPLAIN (ANALYZE, BUFFERS)` executes against the actual stored rows and physical pages on disk, not the injected MCVs.

## Step 2b (PG 19+): extended statistics support

PostgreSQL 19 adds `pg_restore_extended_stats()` and exports extended-statistics data (functional dependencies, multi-column `ndistinct`, and multi-column `mcv` lists) in `pg_dump --statistics-only`. Restoring `--statistics-only` output requires matching `CREATE STATISTICS` object definitions in the target schema first. On PG 18, extended statistics data is omitted by `--statistics-only` and must be regenerated with `ANALYZE` on real data or accounted for manually.

## Step 2c (PG 17 fallback): clones or realistic seeding

PG 17 lacks `pg_restore_*_stats()`. Choose one of three options:

1. **Physical copy or copy-on-write clone (closest parity):** `pg_basebackup`, backup restore (`pgBackRest`, `WAL-G`), or a copy-on-write clone/branch (ZFS/LVM thin snapshots, PostgresAI DBLab Engine, Neon branching, AWS Aurora cloning, or Supabase branching). Preserves exact `relpages`, index sizes, dead-tuple bloat, visibility map, and physical tuple order, so both `EXPLAIN` and `EXPLAIN (ANALYZE, BUFFERS)` match production.
2. **Logical copy (`pg_dump` / `pg_restore`):** Preserves row counts and column distributions, while losing heap bloat and changing physical tuple order. Run `vacuumdb --analyze -j 4` right after `pg_restore`, because restore does not populate `pg_statistic`.
3. **Seeded synthetic data:** When production data cannot leave prod, seed enough rows and pages to match production cardinality, skew, and plan crossovers using `generate_series()`, `setseed()` for determinism, and `random_normal()` (PG 16+), then run `ANALYZE`.
