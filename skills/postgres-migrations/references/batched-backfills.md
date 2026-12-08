# Batched backfills without bloat or replication lag

Updating millions of rows in one `UPDATE` transaction holds row locks for minutes, generates WAL spikes, drives replication lag, and prevents `VACUUM` from reclaiming dead tuples. Backfill in small, throttled primary-key batches.

## Core backfill rules

1. **Iterate by primary key range, not `OFFSET`.** `OFFSET N` scans and discards `N` rows on every page (`O(N^2)` work). Fetch the next boundary key and filter with `WHERE id >= $start AND id < $stop` (or `id > $last_id` with `ORDER BY id LIMIT $batch_size`).
2. **Target ~100ms per sub-batch.** Start with 200-1,000 rows per transaction, commit, pause ~100ms, and scale batch size up or down to stay near ~100ms execution time.
3. **Skip already-backfilled rows.** Add a guard predicate (such as `AND new_col IS NULL` or `AND new_col IS DISTINCT FROM expected_val`) so retries are idempotent and generate no unnecessary WAL or dead tuples.
4. **Separate DDL from DML.** Run the backfill in a background worker or standalone script after the additive migration commits, not inside the DDL migration transaction.

## Safe keyset / PK-range sub-batch pattern

```sql
-- Each sub-batch runs in its own short transaction with conservative timeouts:
begin;
set local statement_timeout = '5s';
set local lock_timeout = '100ms';

with batch as (
  select id
  from events
  where id >= 100000
    and id < 101000
    and id_bigint is distinct from id
  order by id
  for no key update skip locked
)
update events e
set id_bigint = e.id
from batch b
where e.id = b.id;

commit;
```

`FOR NO KEY UPDATE SKIP LOCKED` avoids blocking concurrent child foreign-key `INSERT`s (`FOR KEY SHARE`) as well as live row-lock holders (use `FOR UPDATE SKIP LOCKED` only when modifying key columns). Because locked rows are skipped during the first pass, **run a required final sweep** (or replay recorded skipped ranges) for all remaining rows matching `WHERE id_bigint IS DISTINCT FROM id` and confirm zero mismatched rows remain before moving to index creation or constraint validation.

## Throttling health checks

Before each sub-batch (or every few seconds), check database health and sleep if any threshold trips:

- **Autovacuum on the target table:** Pause while `autovacuum` is vacuuming the target table (especially anti-wraparound vacuums) so dead tuples are cleaned up instead of building bloat.
- **Replication lag and expected replicas:** A simple `count(*)` plus `max(replay_lsn diff)` check can still pass if an expected replica disconnects while another consumer remains connected or reports `replay_lsn IS NULL`. Verify each expected replica by identity (`application_name` or slot name) and confirm every expected replica has non-NULL, fresh replay progress within your lag threshold (for example, <= 100 MB or <= 5s).
- **WAL archive backlog:** Pause if archiving is currently failing (`last_failed_time > last_archived_time`), if archive-rate deltas fall behind WAL generation, or if pending `.ready` files accumulate in `pg_wal/archive_status`.
- **Primary latency and connection load:** Back off if primary query latency or active backend count spikes.

Check target-table vacuums, expected replicas by identity, and current archive status with one read-only query (replace `'public.events'` and the expected `application_name` values with your own; join `pg_replication_slots` by `slot_name` when tracking named slots). Check `target_table_exists = true` so typos never silently return `0`, and combine `to_regclass()` with `pg_partition_tree()` to cover both regular tables and leaf partitions of partitioned parents:

```sql
-- verify: pg17+ (catalog)
with expected_replicas(app_name) as (
  values ('replica_1'), ('replica_2')
),
target as (
  select to_regclass('public.events') as relid
)
select
  (select relid is not null from target) as target_table_exists,
  (select count(*)
   from pg_stat_progress_vacuum p, target t
   where p.datname = current_database()
     and t.relid is not null
     and (
       p.relid = t.relid
       or p.relid in (select relid from pg_partition_tree(t.relid))
     )) as target_table_vacuums,
  (select count(*)
   from expected_replicas e
   left join pg_stat_replication r on r.application_name = e.app_name
   where r.replay_lsn is null) as missing_or_stalled_replicas,
  (select max(
     case
       when not pg_is_in_recovery()
         then pg_wal_lsn_diff(pg_current_wal_lsn(), r.replay_lsn)
     end
   )
   from expected_replicas e
   join pg_stat_replication r on r.application_name = e.app_name) as max_replay_lag_bytes,
  (select coalesce(
     last_failed_time > coalesce(last_archived_time, '-infinity'::timestamptz),
     false
   )
   from pg_stat_archiver) as archive_failing;
```

Pause if `missing_or_stalled_replicas > 0` or if `max_replay_lag_bytes` is `NULL` or exceeds your threshold, and confirm `replay_lsn` advances across polls (or inspect `replay_lag`) for fresh replay progress. Do not coalesce `max_replay_lag_bytes` to `0`, because a disconnected replica removes its row from `pg_stat_replication` and treating `NULL` as `0` would keep throttling disabled during a replication outage.

## `ANALYZE` timing around backfills

- **Before backfill:** Run standalone `ANALYZE tbl` right after adding a new column (or expression index) if queries already filter, join, or sort on it, so the planner does not fall back to default `0.005` selectivity (see [add-column-and-analyze-trap.md](add-column-and-analyze-trap.md)).
- **During and after backfill:** Once rows populate non-`NULL` values, the pre-backfill `stanullfrac = 1.0` statistic goes stale. Run standalone `ANALYZE tbl` after the backfill finishes (and periodically during multi-hour backfills) rather than waiting for `autovacuum_analyze_scale_factor`.
