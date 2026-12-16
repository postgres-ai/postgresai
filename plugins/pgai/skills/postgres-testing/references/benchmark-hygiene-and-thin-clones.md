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

## Production-sized testing: isolated restores and copy-on-write clones

When restored statistics alone are not enough (because you need real heap bloat, physical `relpages` and index sizes, exact visibility-map coverage, and full `EXPLAIN (ANALYZE, BUFFERS)` execution), choose either an isolated physical restore or a copy-on-write (CoW) thin clone/branch.

### Option A: isolated physical restore + `psql`

1. **Restore one pinned physical backup point** (`pg_basebackup`, `pgBackRest`, or `WAL-G`) onto an isolated test instance with production planner GUCs copied.
2. **Pin the starting state across arms** by restoring the same backup point (or reverting a local volume snapshot) between baseline and candidate runs.
3. **Run repeatable `psql` scripts** capturing `EXPLAIN (ANALYZE, BUFFERS, SETTINGS, WAL)`, DDL lock checks, and `pg_stat_statements` two-snapshot diffs.

### Option B: copy-on-write thin clones and database branching

Copy-on-write storage lets you branch a multi-terabyte database in seconds without duplicating data blocks. Common options include local ZFS or LVM thin snapshots, PostgresAI DBLab Engine, Neon branching, AWS Aurora cloning, and Supabase branching. Whichever tool you use, follow this A/B checklist:

1. **Pin one snapshot ID or LSN across both arms.** Do not let a clone reset or branch command default to `latest`, or background snapshot refreshes will silently shift the baseline between runs.
2. **Verify the connection target before running SQL.** Confirm host, port, database, and `pg_is_in_recovery()` in `psql` so both baseline and candidate scripts hit the intended clone rather than a shared session or staging host:
   ```sql
   -- verify: pg17+ (catalog)
   select
     current_database() as db,
     inet_server_addr() as host,
     inet_server_port() as port,
     pg_is_in_recovery() as in_recovery,
     case
       when pg_is_in_recovery() then pg_last_wal_replay_lsn()
       else pg_current_wal_lsn()
     end as current_lsn;
   ```
3. **Reset to the exact same pinned snapshot between arms.** Run the baseline `EXPLAIN (ANALYZE, BUFFERS, SETTINGS, WAL)` or migration check, reset the clone (or create a sibling branch from the same snapshot/LSN), and run the candidate arm with identical planner GUCs.
4. **Destroy temporary clones and branches when finished.** Long-lived CoW branches pin old storage blocks and accumulate copy-on-write divergence over time.

### What even a prod-sized clone misses

- **Hardware & shared-cache cliffs:** thin clones share host OS/ZFS caches that hide cold IOPS, and low clone concurrency misses `LockManager` fast-path lock cliffs.
- **Standby conflicts & replay lag:** single-node clones skip streaming replica recovery conflicts (`SQLSTATE 40001`), single-threaded WAL redo lag, and `hot_standby_feedback` bloat.
- **Pooler transaction-mode semantics:** direct `psql` runs miss `42P05` prepared-statement collisions, autocommit `SET LOCAL` drops, and PgBouncer core saturation.
- **Long-horizon drift:** short clone tests do not reproduce days of autovacuum lag, `pg_attribute` temp-table bloat, or XID/MultiXact wraparound.
