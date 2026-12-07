# Ad-Hoc Health Diagnostics

When an incident starts or monitoring is missing details, run this read-only `psql` triage pack first. Every query below is read-only and works on PostgreSQL 17, 18, and 19.

## Safe Ad-Hoc Sampling Rules

When sampling metrics repeatedly from a shell during an incident:

- Run inside `tmux` or `screen` so a dropped SSH session does not abort capture.
- Pass `psql -X` to ignore unexpected `~/.psqlrc` settings (such as `\timing on`).
- Keep diagnostic stderr out of the CSV stream: write data to the CSV file and redirect stderr to a separate error log (`2>>err.log`) so connection errors do not corrupt CSV parsing.
- Protect captured query text: `pg_stat_activity.query` can contain sensitive literals (customer data or secrets) and can also retain `$1` bind placeholders (so it does not reliably capture bind values). Restrict file permissions (`chmod 600`) and delete ad-hoc captures after the incident.
- Point-in-time `psql` snapshots miss brief spikes. Where continuous wait-event history (Active Session History) or a periodic health audit is available, pair ad-hoc `psql` with `pgai checkup` or the `postgresai` skill (a checkup is a point-in-time audit, distinct from ongoing wait-event collection).

Example 1-second CSV sampler for transactions older than 1 minute:

```bash
umask 077
while sleep 1; do
  psql -XAtc "
    copy (
      select clock_timestamp(), age(clock_timestamp(), xact_start) as xact_age,
             pid, usename, state, wait_event_type, wait_event, left(query, 200)
      from pg_stat_activity
      where clock_timestamp() - xact_start > interval '1 minute'
      order by xact_age desc
    ) to stdout with (format csv)
  " >> long_tx_$(date +%Y%m%d).csv 2>> long_tx_$(date +%Y%m%d)_err.log
done
```

## 1. Connection States and Long / Idle-in-Tx Counts

```sql
-- verify: pg17+ (catalog)
select
  coalesce(state, 'background') as state,
  count(*) as total,
  count(*) filter (where clock_timestamp() - xact_start > interval '1 minute') as xact_gt_1m,
  max(age(clock_timestamp(), xact_start))::interval(0) as oldest_xact,
  max(age(clock_timestamp(), query_start))::interval(0) as oldest_query
from pg_stat_activity
where backend_type = 'client backend'
group by 1
order by total desc;
```

## 2. Active Wait Events

```sql
-- verify: pg17+ (catalog)
select
  coalesce(wait_event_type, 'no reported wait') as wait_type,
  coalesce(wait_event, 'no reported wait') as wait_event,
  count(*) as active_backends,
  max(age(clock_timestamp(), state_change))::interval(0) as max_active_age
from pg_stat_activity
where state = 'active'
  and pid <> pg_backend_pid()
group by 1, 2
order by active_backends desc;
```

`max_active_age` (`state_change`) measures time in the `active` state, not duration in the current wait event (and `query_start` measures query age). Use `pg_locks.waitstart` for heavyweight lock wait times and repeated timestamped samples for other wait events. A null wait event is labeled `'no reported wait'` because it does not prove CPU execution.

## 3. Database Size, Cache Hit Ratio, Temp Files, and I/O

```sql
-- verify: pg17+ (catalog)
select
  datname,
  pg_size_pretty(pg_database_size(datname)) as db_size,
  numbackends as conns,
  round(100.0 * blks_hit / nullif(blks_hit + blks_read, 0), 2) as hit_pct,
  temp_files,
  pg_size_pretty(temp_bytes) as temp_size,
  deadlocks
from pg_stat_database
where datname not like 'template%'
order by pg_database_size(datname) desc;

select
  backend_type,
  object,
  context,
  reads,
  round(read_time::numeric, 1) as read_ms,
  writes,
  round(write_time::numeric, 1) as write_ms,
  hits,
  evictions,
  fsyncs
from pg_stat_io
where reads > 0 or writes > 0 or fsyncs > 0
order by coalesce(reads, 0) + coalesce(writes, 0) desc
limit 15;
```

## 4. Top Wraparound-Risk Tables

```sql
-- verify: pg17+ (catalog)
select
  format('%I.%I', n.nspname, c.relname) as relation,
  greatest(age(c.relfrozenxid), coalesce(age(t.relfrozenxid), 0)) as xid_age,
  greatest(mxid_age(c.relminmxid), coalesce(mxid_age(t.relminmxid), 0)) as mxid_age,
  pg_size_pretty(pg_total_relation_size(c.oid)) as total_size
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
left join pg_class t on c.reltoastrelid = t.oid
where c.relkind in ('r', 'm')
order by greatest(
  greatest(age(c.relfrozenxid), coalesce(age(t.relfrozenxid), 0)),
  greatest(mxid_age(c.relminmxid), coalesce(mxid_age(t.relminmxid), 0))
) desc
limit 10;
```

## 5. Invalid Indexes

Failed `CREATE INDEX CONCURRENTLY` or `REINDEX CONCURRENTLY` runs leave invalid indexes (`_ccnew` or `_ccold`) that still slow writes without serving reads. Exclude indexes currently being built in the same database:

```sql
-- verify: pg17+ (catalog)
select
  format('%I.%I', n.nspname, c.relname) as invalid_index,
  i.indrelid::regclass as on_table,
  pg_size_pretty(pg_relation_size(c.oid)) as index_size
from pg_index i
join pg_class c on c.oid = i.indexrelid
join pg_namespace n on n.oid = c.relnamespace
where not i.indisvalid
  and c.relkind = 'i'
  and not exists (
    select 1
    from pg_stat_progress_create_index p
    where p.datid = (select oid from pg_database where datname = current_database())
      and (p.relid = i.indrelid or p.index_relid = i.indexrelid or (p.relid is null and p.index_relid is null))
  )
order by pg_relation_size(c.oid) desc;
```

Run as superuser or `pg_read_all_stats` so progress OIDs are not masked to `NULL`; verify `indisready`, `pg_locks`, constraints, and `pg_get_indexdef()` before dropping abandoned `_ccnew` / `_ccold` indexes.

## 6. Replication Slot Retention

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
  pg_size_pretty(pg_wal_lsn_diff(cur.lsn, s.restart_lsn)) as retained_wal,
  age(s.xmin) as xmin_age,
  age(s.catalog_xmin) as catalog_xmin_age
from pg_replication_slots s, cur
order by pg_wal_lsn_diff(cur.lsn, s.restart_lsn) desc nulls last;
```
