# Lock Timeouts, Retries, and Logging Blockers

Every DDL statement that takes `ACCESS EXCLUSIVE` or `SHARE ROW EXCLUSIVE` on a busy table needs a short `lock_timeout` and a client-side retry loop. If the lock is not granted within `lock_timeout`, PostgreSQL aborts the statement with SQLSTATE `55P03` (`lock_not_available`), clears the waiter so application traffic flows again, and lets the migration retry after a pause.

## Logging DDL Lock Blockers (`log_lock_waits` and `deadlock_timeout`)

When a migration times out on `lock_timeout`, default logs often give zero information about which query blocked it. PostgreSQL logs lock waits via `log_lock_waits` only after `deadlock_timeout` (default `1s`) has elapsed. If `lock_timeout` is `100ms`, the statement cancels 900ms before the lock wait logger fires.

- **PG 18 and PG 19 `log_lock_failures = on` does NOT log DDL `lock_timeout` blockers.** It logs only row-lock acquisition failures caused by `SELECT ... NOWAIT`. Do not rely on `log_lock_failures` to diagnose DDL lock timeouts.
- **PG 17, 18, and 19 fix for DDL lock timeouts:** Enable `log_lock_waits = on` globally in `postgresql.conf` (default `on` in PG 19; default `off` in PG 17 and PG 18) and lower `deadlock_timeout` below `lock_timeout` in the migration session:

```sql
-- set per migration attempt (pg19 defaults log_lock_waits = on; pg17/18 default off)
-- requires superuser or GRANT SET ON PARAMETER (PG 15+)
set local deadlock_timeout = '50ms';
set local lock_timeout = '100ms';
set local log_lock_waits = on;
```

With `deadlock_timeout = '50ms'` and `lock_timeout = '100ms'`, any wait longer than 50ms writes the blocking PIDs and lock modes to the PostgreSQL server log before the 100ms timeout aborts the attempt. Both `deadlock_timeout` and `log_lock_waits` are `PGC_SUSET` parameters: changing them in a session requires superuser or `GRANT SET ON PARAMETER deadlock_timeout, log_lock_waits TO <migrator_role>;` (PG 15+). `pg_read_all_settings` is read-only and does not permit `SET`.

If the migration role lacks that grant, omit `SET LOCAL deadlock_timeout` (so it does not fail with `permission denied to set parameter`). Do not wait until SQLSTATE `55P03` fires to sample `pg_blocking_pids()`, because the aborted wait edge has already vanished; instead, sample `pg_blocking_pids()` / `pg_locks` from a separate observer session **while the DDL is actively waiting**, or rely on the `deadlock_timeout < lock_timeout` server log when the grant is available (see [blocking-ddl-triage.md](blocking-ddl-triage.md)).

## Client-Side Retry Loop (Progressive Backoff)

Run retries in application or migration-runner code, outside any database transaction. The schedule below implements 50 attempts over ~35 minutes, starting with `lock_timeout = '100ms'` and escalating jittered sleeps up to 60s:

```python
import random
import time
import psycopg

RETRY_SCHEDULE = (
    [(100, 0.05), (100, 0.05), (100, 0.1), (100, 0.2), (100, 0.5)]
    + [(200, 1.0), (200, 2.0), (300, 3.0), (500, 5.0), (500, 10.0)]
    + [(500, 30.0)] * 15
    + [(1000, 60.0)] * 25
)  # 50 attempts total (~33 min of sleep)

def run_ddl_with_lock_retries(
    conninfo: str, ddl_sql: str, set_deadlock_timeout: bool = False
) -> None:
    with psycopg.connect(conninfo, autocommit=False) as conn:
        for attempt, (lock_ms, sleep_s) in enumerate(RETRY_SCHEDULE, 1):
            try:
                with conn.cursor() as cur:
                    if set_deadlock_timeout:
                        # only if role is superuser or has GRANT SET ON PARAMETER deadlock_timeout
                        deadlock_ms = max(10, lock_ms // 2)
                        cur.execute(f"set local deadlock_timeout = '{deadlock_ms}ms'")
                    cur.execute(f"set local lock_timeout = '{lock_ms}ms'")
                    cur.execute(ddl_sql)
                conn.commit()
                return
            except (
                psycopg.errors.LockNotAvailable,  # SQLSTATE 55P03
                psycopg.errors.DeadlockDetected,  # SQLSTATE 40P01 (retry whole tx if idempotent)
            ):
                conn.rollback()
                if attempt == len(RETRY_SCHEDULE):
                    raise
                time.sleep(sleep_s * random.uniform(0.8, 1.2))
```

Key properties of this loop:
- Each attempt runs as its own transaction and rolls back immediately on SQLSTATE `55P03` (`lock_not_available`) or `40P01` (`deadlock_detected`) at the whole-transaction boundary when the DDL transaction is safe to retry.
- `SET LOCAL` resets `lock_timeout` and `deadlock_timeout` automatically at `COMMIT` or `ROLLBACK`, preventing timeout settings from leaking into connection pools.
- Keep `lock_timeout` at `100ms`-`500ms` on high-TPS tables. Escalate to `1000ms` in later attempts only if brief stalls are acceptable; otherwise cap `lock_timeout` at `500ms` and extend the retry window.
- **Autovacuum and `deadlock_timeout`:** PostgreSQL cancels regular autovacuum only from `ProcSleep()` after `deadlock_timeout` (default `1s`) fires (`CheckDeadLock()` returns `DS_BLOCKED_BY_AUTOVACUUM`), and anti-wraparound autovacuum never yields. If `lock_timeout` is `100ms`-`500ms` while `deadlock_timeout` stays at `1s`, every retry times out before PostgreSQL cancels autovacuum. Check `pg_stat_progress_vacuum` before retrying, or set `set_deadlock_timeout=True` when the role has `GRANT SET ON PARAMETER deadlock_timeout`.

## Do Not Retry Inside an Outer Transaction or PL/pgSQL `EXCEPTION` Block

Do **not** wrap retries in an outer `BEGIN ... COMMIT` block (in Rails, call `disable_ddl_transaction!`) and do **not** implement retries with a PL/pgSQL `BEGIN ... EXCEPTION WHEN lock_not_available THEN ... END` loop:

- Every PL/pgSQL `EXCEPTION` block creates an implicit `SAVEPOINT` subtransaction. Under write concurrency, subtransactions allocate XIDs and can overflow the 64-slot per-backend cache into `SubtransSLRU` contention, causing cluster-wide latency spikes.
- Retrying inside an outer transaction retains every lock acquired by earlier statements while sleeping, which turns a retry into a prolonged outage or AB-BA deadlock.
- `CREATE INDEX CONCURRENTLY` and `DROP INDEX CONCURRENTLY` cannot run inside any transaction block at all.

## Scoping `statement_timeout` and Pooling Safety

Long non-blocking operations (`CREATE INDEX CONCURRENTLY`, `VALIDATE CONSTRAINT`, `ANALYZE`) often exceed the default `statement_timeout` (for example, `15s` or `30s`). Disable `statement_timeout` only for those statements, and restore it right away:

```sql
-- transactional non-blocking DDL (VALIDATE CONSTRAINT takes SHARE UPDATE EXCLUSIVE,
-- does not block DML; use 2s-5s lock_timeout so deadlock_timeout can cancel regular autovacuum):
begin;
set local lock_timeout = '2s';
set local statement_timeout = 0;
alter table orders validate constraint chk_orders_total_nn;
commit;
```

```sql
-- non-transactional DDL: use a dedicated direct or session-pooled connection
-- (never transaction pooling, where SET, DDL, and RESET can hit different backends)
set statement_timeout = 0;
create index concurrently idx_orders_created_at on orders (created_at);
reset statement_timeout;
```

For concurrent index DDL, connect directly to PostgreSQL or through session pooling (not PgBouncer `pool_mode = transaction`), because separate `SET`, DDL, and `RESET` statements can route to different server connections under transaction pooling. Run `RESET statement_timeout` inside a `try ... finally` block so a failed command does not leave `statement_timeout = 0` on a reused session. If a concurrent index build fails or cancels, clean up any leftover `INVALID` index using the active-progress check in [indexes-concurrently.md](indexes-concurrently.md) before retrying (do not rely on `IF NOT EXISTS` alone).

## Inspecting Current Timeout Settings

Verify session defaults before running a migration batch:

```sql
-- verify: pg17+ (catalog)
select name, setting, unit, source
from pg_settings
where name in ('lock_timeout', 'statement_timeout', 'deadlock_timeout', 'log_lock_waits')
order by name;
```
