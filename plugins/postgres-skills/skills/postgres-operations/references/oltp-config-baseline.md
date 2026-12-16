# OLTP configuration baseline

Tune OLTP clusters in this order: set a clean PostgreSQL and OS memory baseline first, enable logging and observability, tune autovacuum and checkpoints, then focus engineering time on query and schema optimization. Micro-tuning GUCs rarely outweighs fixing one missing index.

## Core memory and planner baseline

Size all memory parameters against the **effective memory limit** (container cgroup limit in Kubernetes/Docker, or host RAM on bare metal/VM), leaving headroom for OS page cache, autovacuum workers, and per-backend overhead:

- **`shared_buffers` = 25% of effective RAM** (with `huge_pages = try`, or `on` once Linux huge pages are sized). Predictable baseline for most OLTP workloads.
- **`effective_cache_size` = 70-75% of effective RAM.** Advises the planner on combined PostgreSQL plus OS page cache; does not allocate memory.
- **`work_mem` = 4MB to 16MB globally (conservative start).** Allocated per sort, hash, or materialization node (not per connection) and multiplied by `hash_mem_multiplier` (default `2.0`), parallel worker count, and active concurrency. Size globally using measured active concurrency, plan shapes, autovacuum memory, and cgroup headroom, then raise locally per session (`SET LOCAL work_mem = '64MB'`) for measured temp-file spills.
- **`maintenance_work_mem` = 512MB to 2GB** (and `autovacuum_work_mem` sized for `autovacuum_max_workers` within headroom; PG 17 `TidStore` removes the old 1 GB vacuum cap).
- **`random_page_cost = 1.1`** (default `4.0` assumes spinning disks and causes unnecessary sequential scans on NVMe/SSD; keep `seq_page_cost = 1.0`).
- **`effective_io_concurrency = 16`** (PG 18 default; raise to `100-200` on high-IOPS local NVMe). On PG 18, check `io_method` (`worker` default, or `io_uring` on modern Linux) and `io_workers`. **PG 19 removed `io_workers`** and replaced it with dynamic AIO scaling (`io_min_workers` default `2`, `io_max_workers` default `8`, `io_worker_idle_timeout`); leaving `io_workers` from PG 18 in `postgresql.conf` causes a fatal startup error on upgrade.
- **`jit = off` on PG 17 and PG 18 OLTP clusters.** JIT compilation adds CPU and latency overhead to short OLTP queries. PG 19 changes the default to `jit = off`.
- **`max_connections` = 100 to 300** behind PgBouncer (avoid thousands of direct idle backends).
- **Parallelism:** Set `max_worker_processes` near vCPU count, raise `max_parallel_workers` (default `8`, which caps parallel query workers even when `max_worker_processes` is higher), and set `max_parallel_workers_per_gather = 2` to `4` and `max_parallel_maintenance_workers = 4`.

## Safety timeouts

Set timeouts globally or per application role so runaway queries cannot lock tables or pin `xmin`, then override them explicitly inside batch jobs, `pg_dump`, or reports:

```sql
-- Example role-level OLTP guardrails (PG 17+)
alter role app_user set statement_timeout = '15s';
alter role app_user set idle_in_transaction_session_timeout = '15s';
alter role app_user set transaction_timeout = '2min';
```

- **`statement_timeout`:** `15s` to `30s` for web/mobile OLTP traffic.
- **`idle_in_transaction_session_timeout`:** `15s` to `30s` to end abandoned open transactions.
- **`transaction_timeout` (PG 17+):** `1min` to `5min` for app roles so chatty transactions with many short queries cannot stay open indefinitely.
- **`lock_timeout`:** Do **not** set a tiny `lock_timeout` globally for all OLTP queries; set it explicitly (`2s` to `5s`, exceeding the `1s` `deadlock_timeout` so regular autovacuum can yield) inside schema migrations with a retry loop.

## Observability and logging baseline

Inspect `SHOW shared_preload_libraries;` before editing and **append** `pg_stat_statements` to the existing list. Overwriting `shared_preload_libraries` silently disables previously loaded extensions (such as `auto_explain`, `pgaudit`, or provider modules) on the next restart.

PG 17+ baseline (`postgresql.conf`):

```ini
# Append pg_stat_statements to any existing preload list (requires restart)
shared_preload_libraries = '<existing_libs>,pg_stat_statements'
pg_stat_statements.track = all
track_io_timing = on
track_activity_query_size = 8192
log_checkpoints = on
log_lock_waits = on              # default in PG 19
log_autovacuum_min_duration = 0  # PG 19 splits autoanalyze into log_autoanalyze_min_duration
log_temp_files = '10MB'          # lower to 0 only briefly when spill volume is low
log_min_duration_statement = '500ms'
log_statement = 'ddl'
log_recovery_conflict_waits = on
log_line_prefix = '%m [%p] user=%u,db=%d,app=%a,client=%h,qid=%Q '
```

PG 18+ addition (do **not** paste into PG 17, because PG 17 rejects unknown GUCs at startup/reload):

```ini
# PG 18+ only (logs SELECT ... NOWAIT row-lock failures; does not log DDL lock_timeout)
log_lock_failures = on
```

On PG 19+, set `log_autoanalyze_min_duration` separately as well, because PG 19 split autoanalyze logging out of `log_autovacuum_min_duration` (do not add `log_autoanalyze_min_duration` to PG 17 or PG 18 configs).

Review `log_min_duration_statement` and `log_temp_files` after launch so logs do not saturate disk I/O or fill the log volume.

## Linux kernel baseline for OLTP

Apply in `/etc/sysctl.d/99-postgres.conf` (`sysctl --system`) on dedicated Linux hosts:

- **`vm.swappiness = 1`:** Avoids paging out PostgreSQL memory while keeping emergency swap available.
- **`vm.overcommit_memory = 2`:** Changes host-level Linux allocation admission (size `vm.overcommit_ratio` or `vm.overcommit_kbytes` carefully) so allocations fail cleanly with `ENOMEM` rather than overcommitting RAM. It does **not** guarantee immunity from OOM termination, especially inside containers where **cgroup** memory limits trigger the cgroup OOM killer independently of host overcommit settings.
- **Explicit HugePages + disable Transparent Huge Pages (THP):** Pre-allocate `vm.nr_hugepages` to cover `shared_buffers` (check `postgres -D "$PGDATA" -C shared_memory_size_in_huge_pages`; `-D` is required) and set `transparent_hugepage/enabled=never` and `transparent_hugepage/defrag=never` to prevent compaction latency spikes.
- **`vm.dirty_background_bytes = 67108864` (64 MB)** and **`vm.dirty_bytes = 536870912` (512 MB):** Bounds dirty kernel page cache so background flushes stay smooth instead of stalling I/O.
- **`vm.zone_reclaim_mode = 0`** and **`kernel.numa_balancing = 0`:** Avoids NUMA cross-node thrashing on multi-socket servers.
- **`net.core.somaxconn = 65535`** and **`fs.file-max`:** Handles high connection churn cleanly. Check current `sysctl fs.file-max` first (modern Linux 5.x/6.x kernels default much higher than `262144`) and raise it to at least `262144` only if the current value is lower.

## Live config audit and reload verification

After every configuration reload, verify `pg_file_settings` has no rejected lines, then inspect active OLTP settings, `sourcefile` (both `postgresql.conf` and `postgresql.auto.conf` report `source = 'configuration file'`, so stale `ALTER SYSTEM` entries silently mask `postgresql.conf` reloads unless cleared with `ALTER SYSTEM RESET`), and pending restarts:

```sql
-- verify: pg17+ (catalog)
select sourcefile, sourceline, name, setting, applied, error
from pg_file_settings
where error is not null;

select
  name,
  setting,
  unit,
  source,
  sourcefile,
  pending_restart
from pg_settings
where name in (
  'shared_buffers', 'effective_cache_size', 'work_mem', 'maintenance_work_mem',
  'random_page_cost', 'effective_io_concurrency', 'jit', 'max_connections',
  'max_wal_size', 'checkpoint_timeout', 'checkpoint_completion_target', 'wal_compression',
  'statement_timeout', 'idle_in_transaction_session_timeout', 'transaction_timeout',
  'track_io_timing', 'log_lock_waits', 'max_slot_wal_keep_size', 'data_checksums'
)
order by name;
```
