# Benchmark hygiene and thin clones

Choose the testing method that matches the change. Full isolated benchmarks verify system-level deltas, while production-sized restores or thin clones verify schema changes, DDL locks, and SQL rewrites quickly.

## Benchmark vs clone-based `EXPLAIN`

- **Run a dedicated benchmark** when the delta is system-wide: PostgreSQL major/minor upgrades, GUCs (`work_mem`, `io_method`, `wal_compression`), OS or filesystem changes, hardware sizing, or concurrency scaling.
- **Use a production-sized clone or restore + `EXPLAIN (ANALYZE, BUFFERS)`** when the delta is a migration, index, or SQL rewrite. Compare buffer visits (`hit + read`), execution time, temp I/O, and worker counts across arms.

## Reproducible benchmark checklist

Every reliable benchmark splits into **Input** (fixed environment + single delta) and **Output** (artifacts + error check):

1. **Use an isolated host.** Run latency and throughput benchmarks on a dedicated host rather than a shared CI runner or laptop. Short-lived dedicated VMs keep costs low. Verify disk and CPU baselines with `fio` or `sysbench` before running Postgres.
2. **Change one variable at a time.** Hold Postgres version, extensions (avoid extra observer-effect extensions), schema, dataset, and workload constant across baseline and candidate runs.
3. **Choose the right workload mode.**
   - By default, `pgbench` runs uncapped stress testing (pushing CPU or disk to 100%). Pass `-R <tps>` (rate limiting) to model steady-state OLTP load, and `-P 10` to log 10-second time-series progress.
   - Seed synthetic datasets deterministically with `setseed()`, `generate_series()`, and `random_normal()` (PG 16+) so skewed distributions reproduce across runs:
     ```sql
     -- Deterministic skewed sample (PG 16+)
     select setseed(0.1234);
     select
       width_bucket(r, -3, 3, 5) as bucket,
       count(*) as freq
     from (select random_normal() as r from generate_series(1, 100000)) s
     group by bucket
     order by bucket;
     ```
4. **Run standardized pre-steps and 4-5 iterations.** On a positively identified disposable benchmark host, flush caches (or prewarm consistently) and reset cumulative stats (`pg_stat_reset()`, `pg_stat_reset_shared(null)`, `pg_stat_statements_reset()`) before each iteration. Run each iteration long enough to cover warmup and checkpoint cycles.
5. **Save full post-run artifacts.** Capture `pg_settings` (full and non-default), every `pg_stat_*` view (`pg_class.relkind = 'v'`), `pg_stat_statements`, and PostgreSQL logs.
6. **Check errors before reading TPS or latency.** A fast run full of rollbacks or serialization errors is invalid. Inspect logs and `pg_stat_database` first:

```sql
-- verify: pg17+ (catalog)
select
  datname,
  xact_commit,
  xact_rollback,
  deadlocks,
  conflicts,
  temp_files,
  pg_size_pretty(temp_bytes) as temp_size
from pg_stat_database
where datname = current_database();
```

Also record every non-default setting active during the run:

```sql
-- verify: pg17+ (catalog)
select name, setting, unit, boot_val, source, context
from pg_settings
where source <> 'default'
order by name;
```

## Production-sized testing: standalone restore vs DBLab thin clones

When restored statistics alone are not enough (because you need real heap bloat, physical `relpages` and index sizes, exact visibility-map coverage, and full `EXPLAIN (ANALYZE, BUFFERS)` execution), pick whichever workflow is available in your environment.

### Option A: standalone isolated restore + `psql` (no DBLab required)

1. **Restore one pinned physical backup point** (`pgBackRest`, `WAL-G`, or `pg_basebackup`) onto an isolated test instance with production planner GUCs copied.
2. **Pin the starting state across arms** using a local filesystem snapshot (ZFS, LVM, or cloud volume snapshot) or by restoring the same backup point between baseline and candidate runs.
3. **Run repeatable `psql` scripts** capturing `EXPLAIN (ANALYZE, BUFFERS, SETTINGS, WAL)`, DDL lock checks, and `pg_stat_statements` two-snapshot diffs.

### Option B: thin clones via PostgresAI DBLab (when installed)

Where the optional PostgresAI `pgai dblab` CLI is installed, use copy-on-write clones to test against production-sized data without copying terabytes (use Option A above if DBLab is not configured).

**Pin one snapshot ID across both A/B arms.** Running `pgai dblab clone reset <clone_id> --project <project>` **without `--snapshot`** defaults to `{ latest: true }`, which can silently advance the clone to a newer snapshot and invalidate your comparison:

```bash
# 1. List snapshots and pick one snapshot ID to pin for both arms
pgai dblab snapshot list --project <project>

# 2. Create a clone pinned to that exact snapshot (pass --db-user and PGAI_CLONE_DB_PASSWORD)
#    Record the returned <clone_id> and connection URI
PGAI_CLONE_DB_PASSWORD='<secret>' pgai dblab clone create \
  --project <project> --snapshot <snapshot_id> --db-user <user>

# 3. Run baseline EXPLAIN / DDL checks with psql directly against that clone's connection URI
psql "$CLONE_CONNINFO" -c "explain (analyze, buffers, settings, wal) select id from orders where status = 'active' limit 20;"

# 4. Reset the same clone back to the SAME pinned snapshot, then run the candidate arm via psql
pgai dblab clone reset <clone_id> --project <project> --snapshot <snapshot_id>
psql "$CLONE_CONNINFO" -f candidate_migration_and_explain.sql

# 5. Destroy the clone when finished so copy-on-write blocks do not hold storage
pgai dblab clone destroy <clone_id> --project <project>
```

Run both arms with `psql` against the returned clone connection URI rather than assuming `pgai joe explain --project <project> "<sql>"` or `pgai joe exec --project <project> "<sql>"` targets your `pgai dblab clone create` clone; `pgai joe` manages its own ephemeral session clone (`pgai joe reset --project <project>` resets that session clone).
