# Replication lag and replication slots

Streaming replication moves WAL through four stages: primary `walsender` sends bytes, standby `walreceiver` writes them to OS cache, standby flushes them to disk, and the startup process replays them into data files. Measure lag per stage so you troubleshoot the right host and subsystem.

## Measuring streaming replication lag

Run this query on the origin primary to measure end-to-end lag per stage in bytes and time. On a cascading standby, `pg_stat_replication` reports **downstream hop lag only** (relative to WAL already on that intermediate standby, not the origin primary); because a cascading standby's `walsender` can forward **received** WAL ahead of local replay, recovery nodes compare against `greatest(pg_last_wal_receive_lsn(), pg_last_wal_replay_lsn())`:

```sql
-- verify: pg17+ (catalog)
with cur as (
  select case
    when pg_is_in_recovery() then greatest(pg_last_wal_receive_lsn(), pg_last_wal_replay_lsn())
    else pg_current_wal_lsn()
  end as lsn
)
select
  r.pid,
  r.application_name,
  r.client_addr,
  r.state,
  r.sync_state,
  pg_size_pretty(pg_wal_lsn_diff(cur.lsn, r.sent_lsn)) as sent_lag,
  pg_size_pretty(pg_wal_lsn_diff(r.sent_lsn, r.write_lsn)) as write_lag_b,
  pg_size_pretty(pg_wal_lsn_diff(r.write_lsn, r.flush_lsn)) as flush_lag_b,
  pg_size_pretty(pg_wal_lsn_diff(r.flush_lsn, r.replay_lsn)) as replay_lag_b,
  pg_size_pretty(pg_wal_lsn_diff(cur.lsn, r.replay_lsn)) as total_lag, -- downstream hop lag only on cascading standby
  r.write_lag,
  r.flush_lag,
  r.replay_lag
from pg_stat_replication r, cur
order by pg_wal_lsn_diff(cur.lsn, r.replay_lsn) desc nulls last;
```

When connected directly to a physical standby, distinguish three separate signals: **local apply backlog**, **receiver freshness**, and **end-to-end lag**.

```sql
-- verify: pg17+ (catalog)
select
  pg_is_in_recovery() as in_recovery,
  wr.status as receiver_status,
  age(now(), wr.last_msg_receipt_time)::interval(0) as since_last_msg,
  pg_last_wal_receive_lsn() as receive_lsn,
  pg_last_wal_replay_lsn() as replay_lsn,
  case
    when pg_last_wal_receive_lsn() is not null
      then pg_size_pretty(greatest(0, pg_wal_lsn_diff(pg_last_wal_receive_lsn(), pg_last_wal_replay_lsn())))
  end as local_apply_backlog,
  pg_last_xact_replay_timestamp() as last_replay_ts
from (select 1) x
left join pg_stat_wal_receiver wr on true;
```

Do **not** treat `pg_last_wal_receive_lsn() = pg_last_wal_replay_lsn()` as zero replication lag. Equal receive and replay LSNs prove only that the standby has applied what it has **received**; both stay equal indefinitely while the standby is disconnected as the primary continues advancing. Check `pg_stat_wal_receiver` (`status = 'streaming'` and recent `last_msg_receipt_time`) for receiver freshness. Measure true end-to-end lag from `pg_stat_replication` on the origin primary (on a cascading standby, `pg_stat_replication` shows **downstream hop lag only**), by comparing the origin primary's `pg_current_wal_lsn()` against the leaf standby's `pg_last_wal_replay_lsn()`, or via an applied heartbeat timestamp written on the origin primary and read on the leaf standby (which also avoids stale `pg_last_xact_replay_timestamp()` values during quiet periods).

## Inspecting replication slots and logical lag

Check physical and logical slots on the primary for WAL retention and invalidation status:

```sql
-- verify: pg17+ (catalog)
with cur as (
  select case
    when pg_is_in_recovery() then greatest(pg_last_wal_receive_lsn(), pg_last_wal_replay_lsn())
    else pg_current_wal_lsn()
  end as lsn
)
select
  s.slot_name,
  s.slot_type,
  s.active,
  s.wal_status,
  s.xmin,
  s.catalog_xmin,
  pg_size_pretty(pg_wal_lsn_diff(cur.lsn, s.restart_lsn)) as retained_wal,
  pg_size_pretty(pg_wal_lsn_diff(cur.lsn, s.confirmed_flush_lsn)) as unconfirmed_wal,
  pg_size_pretty(s.safe_wal_size) as safe_wal_left
from pg_replication_slots s, cur
order by pg_wal_lsn_diff(cur.lsn, s.restart_lsn) desc nulls last;
```

## Pinpointing common lag causes

Match the lagging stage to the bottleneck:

- **`sent_lag` grows:** Primary `walsender` is CPU-bound, network bandwidth between primary and standby is saturated, or standby stopped acknowledging packets.
- **`write_lag_b` / `flush_lag_b` grows:** Standby `walreceiver` cannot flush WAL fast enough; check standby disk write latency and IOPS.
- **`replay_lag_b` grows (most common):**
  - **Single-threaded WAL replay:** PostgreSQL replays WAL in a single startup process. Heavy parallel primary writes (bulk `UPDATE`/`DELETE`, parallel `CREATE INDEX`, `VACUUM` full-page writes) outpace single-threaded replay. Batch bulk writes and reduce WAL rate (`wal_compression`, tuned `max_wal_size`).
  - **Standby I/O saturation:** Heavy read queries on the standby compete with the startup process for disk IOPS and shared buffers. Set `recovery_prefetch = try` (default) and verify `maintenance_io_concurrency`.
  - **Recovery conflicts:** Long-running read queries on the standby pause WAL replay up to `max_standby_streaming_delay` (default `30s`; avoid `-1`, which stalls replay indefinitely behind a slow query) before cancelling the query. Enable `log_recovery_conflict_waits = on` and check `pg_stat_database_conflicts` to spot stalled replay. Use `hot_standby_feedback = on` cautiously (it can pin primary `xmin` and bloat the primary, and does **not** stop `VACUUM` trailing-page truncation under default `vacuum_truncate = on` from cancelling standby queries via `confl_lock` / `40001`; set `vacuum_truncate = off` per table on PG 17+ or globally on PG 18+).

## Protecting the primary disk

Configure hard guardrails on every production replication slot, sized against filesystem headroom, WAL generation rate, and consumer state:

- **`max_slot_wal_keep_size` (PG 17-19):** Set a finite cap (for example, `50GB` to `200GB`, well below free disk headroom). If a slot falls behind, PostgreSQL invalidates it (`wal_status = 'lost'`) instead of crashing the primary with a full disk.
- **`idle_replication_slot_timeout` (PG 18+):** Invalidates slots that stay inactive past the threshold (for example, `'1d'`), cleaning up abandoned logical subscribers or decommissioned standbys.
- **Checkpoint evaluation timing:** Both slot size and idle invalidation are evaluated at **checkpoints** (not instantaneously), so leave extra disk headroom for WAL written between checkpoints.

## PG 19 replication features

- **`pg_stat_recovery`:** System view exposing standby recovery progress and state.
- **`pg_stat_replication_slots.mem_exceeded_count`:** Counts how often logical decoding exceeded `logical_decoding_work_mem` and spilled or streamed transactions.
- **On-demand logical decoding and sequence sync:** `wal_level = replica` activates logical decoding automatically when a logical slot is created (no restart to switch to `logical`). Sequence synchronization is **on-demand** (`ALTER SUBSCRIPTION <name> REFRESH SEQUENCES`, not continuous streaming of `nextval()`) and requires a **PG 19+ publisher**.
- **Bounded standby `WAIT FOR LSN`:** For read-your-writes on a standby, capture the LSN token **after commit** on a compatible replication timeline, wait on the standby with a bounded `TIMEOUT` (an unbounded `WAIT FOR LSN` can hang indefinitely), then execute the read using a fresh snapshot:

```sql
-- On standby after obtaining commit LSN on primary:
wait for lsn '0/1A2B3C4D' with (mode 'standby_replay', timeout '2s');
```

Handle timeout and standby promotion explicitly in application code (for example, fall back to a primary read or return a retryable error).

Inspect PG 19 recovery and logical slot spill stats:

```sql
-- verify: pg19+ (catalog)
select * from pg_stat_recovery;

select slot_name, spill_txns, spill_bytes, mem_exceeded_count
from pg_stat_replication_slots;
```
