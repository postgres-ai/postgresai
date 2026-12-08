# xmin horizon and XID wraparound

When autovacuum runs repeatedly yet logs `N are dead but not yet removable` and `removable cutoff: ... which was X XIDs old`, something is pinning the `xmin` horizon in the past. A stalled horizon causes two failures at once: dead tuples cannot be reclaimed (causing rapid bloat), and old tuples cannot be frozen (driving XID and MultiXact ID wraparound).

## The four horizon blockers

Checking only `pg_stat_activity.backend_xmin` misses idle writers and three cluster-level sources. Inspect all four:

1. **Long-running or `idle in transaction` sessions on the primary:** Check **both** `backend_xmin` and `backend_xid` in `pg_stat_activity`.
   - Under `READ COMMITTED`, an idle read-only transaction (`BEGIN; SELECT ...`) does not ordinarily retain its completed statement's snapshot (`backend_xmin` clears after the statement finishes). Under `REPEATABLE READ` or `SERIALIZABLE`, an idle transaction keeps its snapshot (`backend_xmin`) until commit or rollback.
   - An idle **writer** transaction (`BEGIN; INSERT/UPDATE ...` left open in `READ COMMITTED`) holds an old `backend_xid` even when `backend_xmin IS NULL`, pinning both the data horizon and XID age.
2. **Inactive or lagging replication slots:** Check `pg_replication_slots.xmin` (data horizon from physical slots with feedback) and `pg_replication_slots.catalog_xmin` (catalog horizon from logical slots, which pins system catalogs and user catalog tables rather than ordinary user heap rows). Monitoring `pg_stat_replication` alone misses disconnected slots.
3. **Orphaned two-phase commit (2PC) prepared transactions:** Check `pg_prepared_xacts.transaction`. A prepared transaction survives client disconnect and server restart until resolved with its transaction coordinator (`COMMIT PREPARED` or `ROLLBACK PREPARED`).
4. **Standbys with `hot_standby_feedback = on`:** Check `pg_stat_replication.backend_xmin` on the primary (standbys without slots still report feedback here, including cascaded standbys).

## Live horizon diagnostic query

Run this read-only query to find the oldest data and catalog horizon blockers across all four sources, capturing both `backend_xmin` and `backend_xid`:

```sql
-- verify: pg17+ (catalog)
with horizons as (
  select
    'pg_stat_activity' as source,
    'data' as scope,
    pid::text as ref,
    datname as db,
    backend_xmin as xmin_val,
    age(backend_xmin) as xmin_age,
    backend_xid as xid_val,
    age(backend_xid) as xid_age,
    greatest(coalesce(age(backend_xmin), 0), coalesce(age(backend_xid), 0)) as max_age,
    coalesce(state, 'background') || ' (' || coalesce(application_name, '') || ')' as detail
  from pg_stat_activity
  where backend_xmin is not null
     or backend_xid is not null
  union all
  select
    'pg_replication_slots (xmin)',
    'data',
    slot_name,
    database,
    xmin,
    age(xmin),
    null::xid,
    null::int,
    age(xmin),
    slot_type || ' active=' || active::text
  from pg_replication_slots
  where xmin is not null
  union all
  select
    'pg_replication_slots (catalog_xmin)',
    'catalog',
    slot_name,
    database,
    catalog_xmin,
    age(catalog_xmin),
    null::xid,
    null::int,
    age(catalog_xmin),
    slot_type || ' active=' || active::text
  from pg_replication_slots
  where catalog_xmin is not null
  union all
  select
    'pg_stat_replication',
    'data',
    coalesce(nullif(application_name, ''), pid::text),
    null::name,
    backend_xmin,
    age(backend_xmin),
    null::xid,
    null::int,
    age(backend_xmin),
    state || ' client=' || coalesce(client_addr::text, 'local')
  from pg_stat_replication
  where backend_xmin is not null
  union all
  select
    'pg_prepared_xacts',
    'data',
    gid,
    database,
    null::xid,
    null::int,
    transaction,
    age(transaction),
    age(transaction),
    'prepared=' || prepared::text
  from pg_prepared_xacts
)
select source, scope, ref, db, xmin_val, xmin_age, xid_val, xid_age, max_age, detail
from horizons
order by max_age desc
limit 20;
```

## Monitoring XID and MultiXact wraparound risk

PostgreSQL uses 32-bit XIDs and MultiXact IDs (~2.14B usable IDs before refusing new XIDs). On PG 17-18 (before PG 19's 64-bit member offsets), `mxid_age(datminmxid)` alone misses MultiXact **member-space** exhaustion (~8x faster under heavy overlapping parent FK/row locks); also monitor `pg_control_checkpoint().next_multi_offset` and `pg_multixact/members` size alongside database and table (plus TOAST) ages.

Cluster-wide database ages:

```sql
-- verify: pg17+ (catalog)
select
  datname,
  age(datfrozenxid) as xid_age,
  mxid_age(datminmxid) as mxid_age,
  round(100.0 * age(datfrozenxid) / 2147483647, 2) as xid_pct,
  pg_size_pretty(pg_database_size(datname)) as db_size
from pg_database
order by greatest(age(datfrozenxid), mxid_age(datminmxid)) desc;
```

Top 25 tables in the current database by XID or MultiXact age (accounting for TOAST relations):

```sql
-- verify: pg17+ (catalog)
select
  format('%I.%I', n.nspname, c.relname) as table_name,
  greatest(age(c.relfrozenxid), coalesce(age(t.relfrozenxid), 0)) as xid_age,
  greatest(mxid_age(c.relminmxid), coalesce(mxid_age(t.relminmxid), 0)) as mxid_age,
  pg_size_pretty(pg_relation_size(c.oid)) as heap_size,
  pg_size_pretty(coalesce(pg_table_size(t.oid), 0)) as toast_size
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
left join pg_class t on c.reltoastrelid = t.oid
where c.relkind in ('r', 'm')
order by greatest(
  greatest(age(c.relfrozenxid), coalesce(age(t.relfrozenxid), 0)),
  greatest(mxid_age(c.relminmxid), coalesce(mxid_age(t.relminmxid), 0))
) desc
limit 25;
```

Alert thresholds and emergency response:

- **Warning (300M-500M):** Age climbed past `autovacuum_freeze_max_age` (default 200M). Check autovacuum logs and the four horizon blockers.
- **Critical (> 1B or approaching exhaustion):** Clear the horizon blocker first, then run targeted ordinary **`VACUUM (VERBOSE) <table_name>;`** on the highest-age tables. Do **not** use `VACUUM FREEZE` during wraparound recovery: freezing recent tuples adds unnecessary I/O and WAL work when the goal is advancing `relfrozenxid` past the danger zone quickly. Verify that both `relfrozenxid` (including TOAST) and `datfrozenxid` advance after vacuum completes. Do not wait for `vacuum_failsafe_age` (1.6B).

## Version safeguards (PG 17, 18, and 19)

- **PG 17 (`transaction_timeout`):** A transaction running many 5-second queries with 5-second pauses bypasses both `statement_timeout = 30s` and `idle_in_transaction_session_timeout = 30s` and can stay open for hours. Set `transaction_timeout` (for example, `1min` to `5min` on OLTP application roles) to cap total transaction lifetime. Override it to `0` inside `pg_dump`, migrations, or batch jobs.
- **PG 18 (`idle_replication_slot_timeout`):** Invalidates replication slots that stay inactive longer than the configured duration, preventing abandoned slots from pinning horizons or filling `pg_wal`.
- **PG 19 MultiXact and wraparound improvements:**
  - Server wraparound warnings start earlier at **100M** remaining XIDs (previously ~40M).
  - MultiXact member offsets are 64-bit, eliminating member-space wraparound incidents.
  - `pg_get_multixact_stats()` reports live MultiXact usage directly (primary only; errors during recovery and on standbys):

```sql
-- verify: pg19+ (catalog)
select *
from pg_get_multixact_stats();
```

## Remediation checklist

1. Clear the root horizon blocker first: terminate offending sessions, fix or drop inactive slots, coordinate with the 2PC transaction manager before running `COMMIT PREPARED` or `ROLLBACK PREPARED`, or cancel blocking standby queries.
2. Confirm `max_age` in the four-source query drops back near zero.
3. Run targeted ordinary `VACUUM (VERBOSE)` on the highest-age tables and confirm `relfrozenxid` and `datfrozenxid` advance.
