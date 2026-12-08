# Backup, restore, and data checksums

A backup is reliable only after you restore it on an isolated host and verify data integrity and recovery time. Use physical backups plus WAL archiving for Point-in-Time Recovery (PITR) in production, and logical dumps for selective exports, schema snapshots, or cross-version migrations.

## Fast logical backups (`pg_dump` / `pg_restore`)

Use directory format (`-Fd`) with parallel workers (`-j`) instead of plain SQL (`pg_dump > dump.sql`) for large databases. Export cluster globals (`pg_dumpall --globals-only`) for roles and tablespaces:

```bash
# 1. Cluster-wide roles and tablespaces (restore first into a fresh cluster)
pg_dumpall --globals-only > /backups/globals.sql

# 2a. Parallel dump (4-8 workers; runs inside one synchronized snapshot)
pg_dump -Fd -j 4 --compress=zstd -f /backups/prod.dump appdb

# 2b. Alternative on PG 18+: include optimizer statistics (not exported by default)
pg_dump -Fd -j 4 --compress=zstd --statistics -f /backups/prod_with_stats.dump appdb

# 3. Restore globals first (skip the already-existing bootstrap superuser role), then restore the database preserving owners
grep -Ev '^CREATE ROLE postgres;' /backups/globals.sql | psql -v ON_ERROR_STOP=1 -d postgres
pg_restore --exit-on-error -j 4 -d appdb_restored /backups/prod.dump
```

`pg_dumpall --globals-only` emits `CREATE ROLE <bootstrap_superuser>;`, which raises `42710` under `ON_ERROR_STOP=1` on a fresh cluster; filter the bootstrap role first before restoring `/backups/prod.dump` (or `/backups/prod_with_stats.dump` on PG 18+). Do **not** pass `--no-owner` as superuser: it reassigns every object to superuser, turning least-privileged `SECURITY DEFINER` functions into superuser-owned functions. Restore globals first to preserve owners, or remap and verify owners in scratch.

Version features:

- **PG 18+ planner stats:** `pg_dump` omits optimizer stats by default. Pass `--statistics` (or `--statistics-only`) to include them; `pg_restore` restores them by default when present (`--no-statistics` opts out), and `pg_upgrade` includes them automatically, skipping full post-restore `ANALYZE`.
- **PG 19+ extended stats:** `--statistics` also exports `CREATE STATISTICS` data (restored via `pg_restore_extended_stats()`).

Logical dump caveats:

- **`UNLOGGED` data on standbys:** `pg_dump` on a physical standby exports `UNLOGGED` schemas but omits their data. Inventory them first (`SELECT relnamespace::regnamespace, relname, relkind FROM pg_class WHERE relpersistence = 'u';`) and dump needed data from the primary.
- **Snapshot `xmin` pinning:** `pg_dump` holds a long repeatable-read snapshot, pinning primary `xmin`. If offloading to a dedicated standby (`hot_standby_feedback = off`, high `max_standby_streaming_delay`), confirm no needed data is `UNLOGGED`.
- **Verification:** Run `pg_restore --exit-on-error` and verify row counts, objects, and invariants before trusting the dump.

## Physical backups and complete PITR restore drills

- **PG 17+ native incremental backups:** Enable `summarize_wal = on`, take a full `pg_basebackup`, take incrementals referencing the prior manifest, verify every backup, then combine before restoring:

```bash
# Full base backup
pg_basebackup -D /backups/base_full --checkpoint=fast --manifest-checksums=SHA256

# Incremental backup on PG 17+
pg_basebackup -D /backups/inc_1 --incremental=/backups/base_full/backup_manifest

# Verify the full backup and every incremental against its original manifest first
pg_verifybackup /backups/base_full
pg_verifybackup /backups/inc_1

# Reassemble standalone data directory (writes a fresh manifest; not yet a completed restore)
pg_combinebackup /backups/base_full /backups/inc_1 -o /backups/restored_pgdata

# Verify the combined output directory before starting recovery
pg_verifybackup /backups/restored_pgdata
```

- **Production fleets (`pgBackRest` / `WAL-G`):** Above a few hundred GiB, use `pgBackRest` (parallel backup/restore, async WAL archiving, incremental retention, object stores, checksum verification) or `WAL-G`.
- **PITR recovery drill checklist (isolated host):**
  1. Confirm backups (full + incremental chain), archived WAL, and timeline `.history` files are accessible.
  2. Verify the original full backup and every incremental against its own manifest (`pg_verifybackup` or `pgBackRest verify`) before `pg_combinebackup` (which writes a new manifest), then verify the combined directory.
  3. Isolate before touching signal files: remove any `standby.signal` (`rm -f /backups/restored_pgdata/standby.signal`), clear `primary_conninfo` and `primary_slot_name` (from `pg_basebackup -R`) in `postgresql.auto.conf`, and set `archive_mode = off` so the drill host cannot attach to production or write to prod archives. A leftover `standby.signal` overrides `recovery.signal` and attaches the drill host to the prod primary.
  4. In `postgresql.auto.conf`, set `restore_command`, `recovery_target_timeline = 'latest'`, `recovery_target_time`, and `recovery_target_action = 'promote'`, then run `touch /backups/restored_pgdata/recovery.signal`.
  5. Start PostgreSQL, verify recovery hits the target timestamp/LSN in logs, check application invariants (known committed transaction and row counts), and record RPO and RTO against SLA.
- **Synchronous standby caveat:** Before stopping a synchronous standby, check `synchronous_standby_names` and `synchronous_commit`. Stopping the last required standby stalls primary commits until quorum returns or `synchronous_standby_names` changes.

## Data checksums

WAL carries its own CRC checksums, while data page checksums verify table and index pages against silent disk or controller corruption. CPU overhead is small (~2% in OLTP benchmarks) and catches storage corruption early.

- **PG 18+ default:** `initdb` enables data checksums by default (`--no-data-checksums` is required to opt out).
- **Pre-PG 18 clusters:** Checksums were disabled by default unless `initdb --data-checksums` was passed.

Verify whether data checksums are enabled online:

```sql
-- verify: pg17+ (catalog)
show data_checksums;
```

Check offline with `pg_controldata -D "$PGDATA" | grep checksum` (`Data page checksum version: 1` means enabled; `0` means disabled) or `pg_checksums -D "$PGDATA" --check --progress` (PostgreSQL must be stopped).

## Enabling data checksums safely (pre-PG 18)

`pg_checksums --enable` requires the target node to be cleanly shut down and rewrites every data file sequentially (~1 GiB/s on NVMe, ~17 minutes per TiB).

Do **not** attempt a rolling per-node conversion that mixes checksum-enabled and checksum-disabled nodes in the same cluster or rejoins a former primary with `pg_rewind`: direct page copying across mismatched checksum states can introduce invalid checksums. Likewise, do **not** rename `$PGDATA/pg_twophase` as a hack to prevent restarts; fence the service manager properly.

Safe consistent offline conversion procedure:

1. **Measure on a clone first:** Run `pg_checksums --enable --progress` on a recent clone to measure exact maintenance window duration.
2. **Fence the service manager and HA controller:** Pause Patroni (`patronictl pause`) and stop/mask the systemd unit so automation cannot restart PostgreSQL mid-conversion.
3. **Cleanly stop the primary** (`pg_ctl -D "$PGDATA" stop -m fast`) and confirm no `postgres` processes remain.
4. **Enable checksums and verify:**

```bash
pg_checksums -D "$PGDATA" --enable --progress
pg_controldata -D "$PGDATA" | grep checksum   # confirm version: 1
```

5. **Start the converted primary and rebuild all standbys** from it (`pg_basebackup` or `pgBackRest` restore) so every node shares identical checksum state.
6. **Take a new full base backup** before starting another incremental backup chain (incremental backups cannot span a checksum state change). If the offline window is unacceptable, migrate via logical replication onto a fresh cluster initialized with `--data-checksums`.
