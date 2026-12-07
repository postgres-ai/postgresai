# Locks and Wait Events

Heavyweight locks stay held until `COMMIT` or `ROLLBACK`. Even `SELECT` takes `AccessShareLock` on the table and every index. When DDL (`ALTER TABLE`, `DROP INDEX`) waits for `AccessExclusiveLock` behind a long `SELECT`, new `SELECT`s queue behind the DDL and stall the table.

## Live Lock-Tree Query

Run from a separate session with a short `statement_timeout`. Never poll `pg_blocking_pids()` in monitoring loops, because it briefly locks lock-manager shared state.

This query emits blocker-to-waiter edges once, uses path-local cycle detection (falling back to the lowest PID in `roots` for a pure deadlock cycle), includes PID `0` (2PC) via `LEFT JOIN`, and resolves relation names only in the current DB or shared catalogs:

```sql
-- verify: pg17+ (catalog)
set statement_timeout = '2s';

with recursive
cur_db as (
  select oid as db_oid from pg_database where datname = current_database()
),
activity as (
  select
    a.pid,
    a.datname,
    a.usename,
    a.state,
    a.wait_event_type,
    a.wait_event,
    age(clock_timestamp(), a.xact_start)::interval(0) as tx_age,
    age(
      clock_timestamp(),
      (select min(l.waitstart) from pg_locks l where l.pid = a.pid and not l.granted)
    )::interval(0) as lock_wait_age,
    (
      select string_agg(
        distinct case
          when l.relation is null then l.locktype
          when l.database in (0::oid, cur_db.db_oid) then l.relation::regclass::text
          else format('db_oid=%s rel_oid=%s', l.database, l.relation)
        end, ', '
      )
      from pg_locks l, cur_db
      where l.pid = a.pid and not l.granted
    ) as waiting_on,
    case
      when a.wait_event_type = 'Lock' then pg_blocking_pids(a.pid)
      else '{}'::int[]
    end as blocked_by,
    left(a.query, 160) as query
  from pg_stat_activity a
  where a.pid <> pg_backend_pid()
),
edges as (
  select distinct b.blocker_pid, a.pid as waiter_pid
  from activity a
  cross join lateral unnest(a.blocked_by) as b(blocker_pid)
),
roots as (
  select distinct e.blocker_pid as pid
  from edges e
  where not exists (select 1 from edges e2 where e2.waiter_pid = e.blocker_pid)
  union
  select min(e.blocker_pid) as pid
  from edges e
  where not exists (
    select 1 from edges e1
    where not exists (select 1 from edges e2 where e2.waiter_pid = e1.blocker_pid)
  )
  having count(*) > 0
),
tree as (
  select r.pid, r.pid as root_pid, 0 as depth, array[r.pid] as path
  from roots r
  union all
  select e.waiter_pid, t.root_pid, t.depth + 1, t.path || e.waiter_pid
  from tree t
  join edges e on e.blocker_pid = t.pid
  where not (e.waiter_pid = any(t.path))
)
select
  t.root_pid,
  t.depth,
  t.pid,
  coalesce(a.blocked_by, '{}'::int[]) as blocked_by,
  case
    when t.pid = 0 then 'prepared_xact'
    when a.wait_event_type = 'Lock' then 'waiting'
    else coalesce(a.state, 'unknown')
  end as status,
  case
    when t.pid = 0 then '2PC (see pg_prepared_xacts)'
    when a.wait_event_type is null then 'no reported wait'
    else a.wait_event_type || ':' || a.wait_event
  end as wait_event,
  a.lock_wait_age,
  a.tx_age,
  a.waiting_on,
  repeat('..', t.depth) || '[' || t.pid || '] ' || case
    when t.pid = 0 then '<prepared transaction>'
    else coalesce(a.query, '<unavailable>')
  end as chain
from tree t
left join activity a on a.pid = t.pid
order by t.root_pid, t.depth, t.pid;

reset statement_timeout;
```

## Wait-Event Triage

When queries slow down without heavyweight lock chains, inspect `pg_stat_activity` joined with `pg_wait_events` (PG 17+):

```sql
-- verify: pg17+ (catalog)
select
  coalesce(a.wait_event_type, 'no reported wait') as wait_type,
  coalesce(a.wait_event, 'no reported wait') as wait_event,
  count(*) as backends,
  max(age(clock_timestamp(), a.state_change))::interval(0) as max_active_age,
  min(w.description) as description
from pg_stat_activity a
left join pg_wait_events w
  on w.type = a.wait_event_type and w.name = a.wait_event
where a.state = 'active'
  and a.pid <> pg_backend_pid()
group by 1, 2
order by backends desc;
```

Wait duration rules:

- `state_change` tracks time in the backend state (`active`, `idle in transaction`) and `query_start` tracks query age; neither measures time in the current wait event. Use `pg_locks.waitstart` for heavyweight locks and timestamped samples for other waits.
- Label `wait_event IS NULL` as `'no reported wait'`, not `'CPU'`; null does not prove CPU execution.

Common signatures:

- **`Lock:*`:** Heavyweight relation, transactionid, or tuple locks; run the lock-tree query above.
- **`LWLock:LockManager`:** Lock table contention from many indexes/partitions or high QPS exceeding fast-path slots. For prepared-statement call-6 partition lock storms, see `postgres-query-tuning` (`references/prepared-statements-and-generic-plans.md`).
- **`LWLock:BufferContent` / `BufferPin:BufferPin` (PG 17-18) vs `Buffer:*` (PG 19+):** Hot page contention (B-tree leaf, hot row, vacuum pin). PG 19 moved these to `Buffer:BufferShared`/`BufferShareExclusive`/`BufferExclusive` and `Buffer:BufferCleanup`, so `wait_event_type = 'LWLock'` misses them.
- **`LWLock:SubtransSLRU` or `MultiXact*`:** Subtransactions (`SAVEPOINT`, PL/pgSQL `EXCEPTION`; >64 write `subxid`s overflow `PGPROC` into `pg_subtrans`, stalling writes and standbys) or heavy `SELECT FOR SHARE`/`UPDATE` concurrency. PG 17 exposes `subtransaction_buffers`; see `postgres-schema-design` (`references/subtransactions-and-multixact.md`).
- **`IO:*` (`DataFileRead`, `WALWrite`, `WALSync`):** Disk latency or cache pressure; check `pg_stat_io` and checkpoints.

## PG 16 to 19 Monitoring View Migration

| Upgrade | Breaking or major monitoring change |
|---|---|
| PG 16 -> 17 | Checkpointer columns move from `pg_stat_bgwriter` to `pg_stat_checkpointer`; `buffers_backend`/`buffers_backend_fsync` removed (use `pg_stat_io`); `pg_wait_events` added |
| PG 17 -> 18 | `pg_stat_io` removes `op_bytes` and adds `read_bytes`, `write_bytes`, `extend_bytes`, `object = 'wal'`; `pg_stat_wal` removes `wal_write`, `wal_sync`, `wal_write_time`, `wal_sync_time` (moved to `pg_stat_io` with `object = 'wal'`); `pg_stat_all_tables` adds `total_*_time` for vacuum/analyze |
| PG 18 -> 19 | `LWLock:BufferContent` splits into `Buffer:BufferShared`, `Buffer:BufferShareExclusive`, `Buffer:BufferExclusive`; `BufferPin:BufferPin` becomes `Buffer:BufferCleanup`; `pg_stat_lock`, `pg_stat_recovery`, `pg_stat_autovacuum_scores` added |

## Safe Unblocking Protocol

1. **Clear DDL sandwiches first.** If an `ALTER TABLE` or `REINDEX` waits for `AccessExclusiveLock` and queues `SELECT`s behind it, cancel the waiting DDL first to restore traffic without aborting the root transaction.
2. **Cancel before terminating.** Run `SELECT pg_cancel_backend(<pid>);` (`SIGINT`) while keeping the connection open.
3. **Terminate when cancel cannot act.** An `idle in transaction` session waits on `Client:ClientRead`, so cancel has no effect; run `SELECT pg_terminate_backend(<pid>);`. For PID `0` (2PC), resolve via the transaction coordinator (`COMMIT PREPARED` or `ROLLBACK PREPARED`).
4. **Verify clearance.** Re-run the lock tree after 2-3 seconds; rolling back large writes can briefly hold locks.

## PG 18 and PG 19 Lock Improvements

- **PG 18 fast-path scaling:** Per-backend fast-path slots scale with `max_locks_per_transaction` (default `64`, hash-grouped up to 16,384; one group can still fill while others have space) instead of PG 17's fixed 16 slots.
- **PG 19 defaults and `pg_stat_lock`:** `log_lock_waits = on` by default; `max_locks_per_transaction` default doubled from `64` to `128` with changed lock-space sizing (double custom PG 18 values in `postgresql.conf` on upgrade to keep the same lock capacity); `pg_stat_lock` exposes `fastpath_exceeded`:

```sql
-- verify: pg19+ (catalog)
select *
from pg_stat_lock;
```

For continuous wait-event history (Active Session History), use `pgai mon sql` or the `postgresai` skill where available, or sample periodically with `psql`.
