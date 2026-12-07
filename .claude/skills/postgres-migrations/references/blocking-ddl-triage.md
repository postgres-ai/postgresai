# Live Blocking DDL Triage

When a migration stalls on a lock, application requests pile up behind the waiting DDL in seconds. Diagnose the lock chain and cancel the waiting DDL **first** before touching production queries.

## Find Blocking Chains (`pg_blocking_pids`)

Run this query right away to inspect every blocked session and its immediate blockers. Using `LEFT JOIN` preserves PID `0` (a prepared 2PC transaction in `pg_prepared_xacts` that has no backend PID in `pg_stat_activity`). Check `is_root_blocker` before assuming an immediate blocker is the root of a multi-hop chain:

```sql
-- verify: pg17+ (catalog)
select
  blocked.pid as blocked_pid,
  blocked.usename as blocked_user,
  now() - blocked.query_start as query_age,
  blocked.wait_event_type || ':' || blocked.wait_event as wait_event,
  left(blocked.query, 120) as blocked_query,
  b.pid as blocker_pid,
  case
    when b.pid = 0 then true
    else cardinality(pg_blocking_pids(b.pid)) = 0
  end as is_root_blocker,
  case
    when b.pid = 0 then 'prepared_xact (2PC)'
    else blocker.state
  end as blocker_state,
  now() - blocker.xact_start as blocker_xact_age,
  left(blocker.query, 120) as blocker_query
from pg_stat_activity blocked
cross join lateral unnest(pg_blocking_pids(blocked.pid)) as b(pid)
left join pg_stat_activity blocker on blocker.pid = b.pid
where blocked.wait_event_type = 'Lock'
order by blocked.query_start;
```

Inspect held vs waiting locks and actual lock wait duration (`waitstart`). Restrict `pg_class` joins to the current database so relation OIDs from other databases do not resolve to unrelated local tables. Do **not** filter out `AccessShareLock` (such as `mode != 'AccessShareLock'` or restricting granted locks to strong modes) when inspecting PIDs from `pg_blocking_pids()`, because that hides the granted weak lock held by an `idle in transaction` root blocker; the query below keeps every lock held or waited on by PIDs in an active blocking chain:

```sql
-- verify: pg17+ (catalog)
with blocked_rows as (
  select blocked.pid, pg_blocking_pids(blocked.pid) as blockers
  from pg_stat_activity blocked
  where blocked.wait_event_type = 'Lock'
),
chain_pids as (
  select pid from blocked_rows where cardinality(blockers) > 0
  union
  select unnest(blockers) from blocked_rows
)
select
  coalesce(l.pid, 0) as pid,
  case when l.pid is null then 'prepared_xact (2PC)' else a.state end as state,
  coalesce(c.relname, l.locktype) as target,
  l.mode,
  l.granted,
  now() - l.waitstart as lock_wait_age,
  now() - a.query_start as query_age,
  left(a.query, 100) as query
from pg_locks l
left join pg_stat_activity a on a.pid = l.pid
left join pg_class c
  on c.oid = l.relation
 and l.database = (select oid from pg_database where datname = current_database())
where coalesce(l.pid, 0) != pg_backend_pid()
  and (
    not l.granted
    or coalesce(l.pid, 0) in (select pid from chain_pids)
  )
order by l.granted, l.waitstart nulls last, a.query_start;
```

## Safe Triage Order

1. **Cancel the waiting DDL first.** Run `SELECT pg_cancel_backend(ddl_pid);`. Dropping the waiting `ACCESS EXCLUSIVE` or `SHARE ROW EXCLUSIVE` request clears every queued `SELECT`, `INSERT`, and `UPDATE` behind it without disrupting live application traffic.
2. **Inspect the root blocker (`is_root_blocker = true`):**
   - **`idle in transaction`:** `pg_cancel_backend()` does **not** end an `idle in transaction` session because no query is active. Assess uncommitted rollback cost and confirm no critical batch job expects the session, then run `SELECT pg_terminate_backend(blocker_pid);`. Set `idle_in_transaction_session_timeout` globally to prevent recurrence.
   - **Prepared 2PC transaction (`blocker_pid = 0`):** Inspect `pg_prepared_xacts` and resolve (`COMMIT PREPARED` or `ROLLBACK PREPARED`) with the transaction coordinator.
   - **Long reporting `SELECT`:** Cancel it (`SELECT pg_cancel_backend(blocker_pid);`) and move reporting workloads to a read replica.
   - **Anti-wraparound autovacuum (`(to prevent wraparound)`):** Do **not** terminate it unless you understand XID wraparound headroom; PostgreSQL restarts it right away. Reschedule the DDL after the vacuum finishes.
3. **Never use `kill -9` on a PostgreSQL backend.** `SIGKILL` crashes the PostgreSQL instance and triggers crash recovery. Try `pg_cancel_backend()` first on active queries, then `pg_terminate_backend()` if needed.

## Prevent Silent Lock Timeouts Next Time

To capture DDL `lock_timeout` blockers in PostgreSQL logs, enable `log_lock_waits = on` and set `deadlock_timeout` below `lock_timeout` in the migration session (or observe `pg_blocking_pids()` from a separate session **while the DDL is actively waiting**, not after `55P03` fires). See [lock-timeout-and-retries.md](lock-timeout-and-retries.md) for the full setup, `PGC_SUSET` parameter grants, and why PG 18/19 `log_lock_failures` does not log DDL timeouts.
