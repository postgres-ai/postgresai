# WAL and checkpoints

Every data change writes to `$PGDATA/pg_wal` before commit. Misconfigured checkpoints or stalled WAL consumers create two operational failures: `pg_wal` fills the disk and crashes PostgreSQL, or frequent checkpoints flood disks with full-page writes and stall OLTP latency.

## Diagnosing a growing `pg_wal` directory

Inspect filesystem headroom, WAL generation rate, and consumer state (`pg_replication_slots`, `pg_stat_archiver`) before acting. Check these four causes in order:

1. **Inactive or lagging replication slots (most common):** A disconnected subscriber keeps `restart_lsn` pinned and prevents segment recycling. Check `pg_replication_slots` for `active = false` or high retained bytes, then drop dead slots or fix the consumer. Configure `max_slot_wal_keep_size` (and PG 18+ `idle_replication_slot_timeout`) to cap blast radius; note that slot size and idle invalidation are evaluated at **checkpoints**, not continuously.
2. **Failing or slow `archive_command`:** If `archive_mode = on` and the archiver returns non-zero exit codes or lags behind WAL generation, segments accumulate with `.ready` files in `pg_wal/archive_status/`. Inspect `pg_stat_archiver` and server logs, fix the archiver, and switch to faster compression (`lz4` or `zstd`) or parallel archiving (`pgBackRest`).
3. **Excessive `wal_keep_size`:** Legacy setting left high from pre-slot setups. Lower it when physical replicas use replication slots or WAL archiving.
4. **High `max_wal_size` and `checkpoint_timeout`:** `max_wal_size` is a **soft target**, not a hard ceiling; WAL volume can temporarily exceed it during write spikes or slow checkpoints. A manual `CHECKPOINT;` recycles old segments only when no archiver backlog, replication slot, or `wal_keep_size` pins them; it cannot free WAL still required by an archive queue or slot.

## Live checkpointer, archiver, and WAL diagnostics

Inspect checkpointer counters and archiver health on PG 17+ (`pg_stat_checkpointer` was split out from `pg_stat_bgwriter` in PG 17):

```sql
-- verify: pg17+ (catalog)
select
  num_timed,
  num_requested,
  round(100.0 * num_requested / nullif(num_timed + num_requested, 0), 1) as requested_pct,
  round(write_time::numeric / 1000, 1) as write_sec,
  round(sync_time::numeric / 1000, 1) as sync_sec,
  buffers_written,
  stats_reset
from pg_stat_checkpointer;

select
  archived_count,
  last_archived_wal,
  last_archived_time,
  failed_count,
  last_failed_wal,
  last_failed_time
from pg_stat_archiver;
```

Compare checkpoint deltas over a measurement interval rather than lifetime totals since `stats_reset`. `num_requested` includes non-WAL triggers (such as manual `CHECKPOINT`, `pg_basebackup --checkpoint=fast`, `CREATE DATABASE`, and shutdown/promotion) in addition to hitting `max_wal_size`. Correlate high `num_requested` deltas with `log_checkpoints = on` output (look for `checkpoint starting: wal` vs `time` or `immediate`) and verify disk headroom before raising `max_wal_size`.

On PG 18+, inspect WAL I/O bytes and timings directly in `pg_stat_io` (non-zero `write_time` and `fsync_time` require `track_wal_io_timing = on`):

```sql
-- verify: pg18+ (catalog)
select
  backend_type,
  context,
  writes,
  pg_size_pretty(write_bytes) as wal_written,
  round(write_time::numeric, 1) as write_ms,
  fsyncs,
  round(fsync_time::numeric, 1) as fsync_ms
from pg_stat_io
where object = 'wal'
  and (writes > 0 or fsyncs > 0)
order by write_bytes desc nulls last;
```

Find the top WAL-generating queries in `pg_stat_statements`:

```sql
-- verify: pg17+ (catalog)
with span as (
  select nullif(extract(epoch from now() - stats_reset), 0) as sec
  from pg_stat_statements_info
)
select
  s.queryid,
  s.calls,
  pg_size_pretty(s.wal_bytes) as total_wal,
  pg_size_pretty((s.wal_bytes / span.sec)::bigint) as wal_per_sec,
  s.wal_fpi,
  round(s.mean_exec_time::numeric, 2) as mean_ms,
  left(s.query, 120) as query
from pg_stat_statements s, span
where s.wal_bytes > 0
order by s.wal_bytes desc
limit 15;
```

## Checkpoint and WAL tuning

Start with these settings for write-heavy OLTP (all reloadable without restart except `wal_buffers`, which requires a restart):

- **`checkpoint_timeout = '15min'` to `'30min'`** (default `5min`). Longer intervals reduce full-page writes and repeated dirty-buffer flushes. Trade-off: crash recovery and new-replica startup replay more WAL.
- **`max_wal_size = '16GB'` to `'64GB'`** (default `1GB`). Size it above peak WAL generated during one `checkpoint_timeout` window (at least 2x-3x) so checkpoints trigger by timer rather than WAL volume. Remember it is a soft limit; ensure the `pg_wal` filesystem holds at least 2x `max_wal_size` plus slot/archive headroom.
- **`checkpoint_completion_target = 0.9`** (default in PG 14+). Spreads dirty-buffer writes across 90% of the checkpoint interval to smooth I/O.
- **`wal_compression = 'lz4'`** (preferred OLTP default) or **`'zstd'`**. Compresses full-page images (FPIs) in WAL, cutting WAL volume 30-60%. Prefer `'lz4'`: `'zstd'` slows WAL redo (~+41% vs `'lz4'` on PG 19.0), hurting crash recovery and single-threaded standby replay. Note that PG 19 `wal_compression = on` picks `'zstd'` first when compiled in (PG 18 `on` picks `'pglz'`).
- **`wal_buffers = '64MB'`** (requires restart; `-1` auto-tunes up to 16 MB; explicit 64 MB helps high-concurrency write bursts; watch `pg_stat_statements.wal_buffers_full` on PG 18+).

## Reducing full-page writes (FPI)

With `full_page_writes = on` (do not disable this in production, because it protects against torn 8 KiB pages after a crash), the first modification to any page after each checkpoint logs the entire 8 KiB page to WAL. To cut FPI volume:

1. Lengthen checkpoint spacing (`checkpoint_timeout` and `max_wal_size`) and enable `wal_compression`.
2. Avoid random `UUIDv4` primary keys on large write-heavy tables, because random inserts touch scattered leaf pages after every checkpoint. Use `bigint` identity or time-ordered `uuidv7()` (native in PG 18+).
3. Drop unused and redundant indexes; every non-HOT `UPDATE` and `INSERT` emits WAL for every index on the table.
4. Keep `UPDATE`s HOT (avoid indexing frequently updated columns; use `fillfactor = 80-85` on hot tables) and partition time-series or append-heavy tables when working-set locality measurably reduces modified pages per checkpoint.
