---
name: postgres-operations
description: >-
  Operate, troubleshoot, and tune PostgreSQL 17, 18, and 19 in production. Use
  for symptoms like disk full, could not extend file, oldest xmin, connections
  exhausted, standby stopped replaying, or restore to yesterday. Covers VACUUM
  and autovacuum tuning, table and index bloat, pg_repack and PG19 REPACK
  CONCURRENTLY, XID/MultiXact wraparound and xmin horizon blockers, blocking
  lock trees, wait events, pg_stat_io, PgBouncer connection pooling, WAL growth
  and checkpoint tuning, streaming and logical replication lag, replication
  slots, pgBackRest, PITR, backup/restore, data checksums, ad-hoc psql
  diagnostics, and OLTP memory/kernel baselines.
license: Apache-2.0
---

# PostgreSQL production operations

Practical day-2 runbooks, live diagnostic SQL, and configuration baselines for PostgreSQL 17, 18, and 19.

## Never generate

- **`VACUUM FULL` on live production tables.** Takes `ACCESS EXCLUSIVE` for the full rewrite and needs up to 2x disk. Use `REINDEX CONCURRENTLY`, `pg_repack`/`pg_squeeze`, or PG 19 `REPACK (CONCURRENTLY)`.
- **`VACUUM FREEZE` during wraparound emergencies.** Freezing recent tuples adds I/O and WAL. Clear the horizon blocker and run ordinary `VACUUM (VERBOSE)`.
- **Rolling `pg_checksums` conversions mixing checksum states** (or `pg_rewind` across mismatched states). Convert cleanly offline with fenced HA, rebuild standbys, and take a fresh full base backup.
- **`pg_restore --no-owner` as superuser.** Reassigns all objects and `SECURITY DEFINER` functions to superuser. Restore globals first to preserve owners.
- **`pg_blocking_pids()` in monitoring loops or across unfiltered `pg_stat_activity`.** Briefly locks the lock manager's shared state. Run ad hoc with a short `statement_timeout` and filter `wait_event_type = 'Lock'`.
- **`REINDEX CONCURRENTLY` with a short `lock_timeout`.** Waiting for open writers aborts the swap and leaves an invalid `_ccnew` index. Use `lock_timeout = 0` for the reindex session.
- **Blind `fs.file-max = 262144`.** Modern Linux 5.x/6.x kernels default much higher; check `sysctl fs.file-max` first and raise only if lower.

## Hard rules

- **Do not disable `autovacuum` globally.** Tune per-table scale factors and cost limits; anti-wraparound vacuums still trigger and hit harder later.
- **Check all four `xmin` horizon blockers:** long/`idle in transaction` sessions (`backend_xmin` and `backend_xid`), replication slots, 2PC prepared transactions, and standbys with `hot_standby_feedback = on`.
- **Cancel before terminating blocking sessions.** Run `pg_cancel_backend(pid)` before `pg_terminate_backend(pid)`. Cancel a waiting `ACCESS EXCLUSIVE` DDL first when it queues traffic.
- **Bound replication slot WAL retention.** Set `max_slot_wal_keep_size` and PG 18+ `idle_replication_slot_timeout` so a broken subscriber cannot fill primary disk.
- **Enforce OLTP timeouts:** set `statement_timeout`, `idle_in_transaction_session_timeout`, and (PG 17+) `transaction_timeout` on app roles; override inside maintenance or batch sessions.
- **Protect DDL with `lock_timeout` (> `1s` `deadlock_timeout`, e.g. `2s`-`5s`) and retries** (anti-wraparound never yields).
- **Set `jit = off` on PG 17 and PG 18 OLTP clusters** (default in PG 19).
- **Keep data checksums on and drill PITR restores** on an isolated host with `standby.signal` removed and `archive_mode = off`.

## Reference guide

Load only the reference file that matches your current symptom or decision:

| Decision or Symptom | Reference |
|---|---|
| Dead tuples piling up, autovacuum falling behind, PG 17 `TidStore`, PG 18 insert/`max_threshold` triggers, PG 19 parallel index vacuum or `pg_stat_autovacuum_scores` | [references/vacuum-and-autovacuum.md](references/vacuum-and-autovacuum.md) |
| Disk bloated after deletes/updates, bloated indexes, `REINDEX CONCURRENTLY`, `pg_repack`/`pg_squeeze`, PG 19 `REPACK (CONCURRENTLY)`, or `amcheck` | [references/bloat-and-online-repack.md](references/bloat-and-online-repack.md) |
| `VACUUM` leaves dead tuples unremovable, oldest `xmin` pinned, XID/MultiXact wraparound risk, `transaction_timeout`, or PG 19 `pg_get_multixact_stats()` | [references/xmin-horizon-and-wraparound.md](references/xmin-horizon-and-wraparound.md) |
| Queries hung on locks, live lock trees (`pg_blocking_pids`), wait-event triage, PG 16-19 monitoring view migrations, safe unblocking, PG 18/19 fast-path locks | [references/locks-and-wait-events.md](references/locks-and-wait-events.md) |
| Connections exhausted, high backend count, PgBouncer transaction vs session pooling, 1.21+ `max_prepared_statements`, `(database, user)` sizing, switchovers | [references/connection-pooling-pgbouncer.md](references/connection-pooling-pgbouncer.md) |
| `pg_wal` growing or disk full, checkpoint I/O spikes, tuning `max_wal_size`/`checkpoint_timeout`/`wal_compression`, FPI reduction, `pg_stat_checkpointer` and `pg_stat_io` | [references/wal-and-checkpoints.md](references/wal-and-checkpoints.md) |
| Standby stopped replaying, streaming or logical replication lag by stage, slot WAL caps, PG 19 `pg_stat_recovery` and bounded `WAIT FOR LSN` | [references/replication-lag-and-slots.md](references/replication-lag-and-slots.md) |
| Unknown incident triage via read-only `psql` (connections, waits, I/O, wraparound, invalid indexes, slots) or safe `tmux` CSV sampling | [references/ad-hoc-health-diagnostics.md](references/ad-hoc-health-diagnostics.md) |
| New cluster or OLTP tuning baseline across PG 17, 18, and 19 (cgroup memory, Linux kernel/HugePages, logging, `pg_file_settings` audit) | [references/oltp-config-baseline.md](references/oltp-config-baseline.md) |
| Restore to yesterday (PITR drill), parallel `pg_dump`/`pg_restore`, PG 18/19 stats export, PG 17 incremental `pg_basebackup`, `pgBackRest`, or offline data checksums | [references/backup-restore-and-checksums.md](references/backup-restore-and-checksums.md) |

## Cross-skill handoffs

- **`LWLock:SubtransSLRU` stalls / 64-subxid overflow:** `postgres-schema-design` (`references/subtransactions-and-multixact.md`).
- **`LWLock:LockManager` storms on prepared statements over partitions:** `postgres-query-tuning` (`references/prepared-statements-and-generic-plans.md`).
- **Live DDL lock queues or safe migrations:** `postgres-migrations` (`references/blocking-ddl-triage.md`).
