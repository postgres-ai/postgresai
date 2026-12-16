# Workload diffs with `pg_stat_statements`

Optimizing one `SELECT` in isolation can regress the rest of the workload. Adding an index can cut one read from 200 ms to 1 ms while doubling WAL volume and breaking Heap-Only Tuple (HOT) updates on every `UPDATE`. Capture before and after workload diffs on schema or index changes.

## Check server and extension version first

A PG 17, 18, or 19 cluster upgraded via `pg_upgrade` can still run an older `pg_stat_statements` schema until `ALTER EXTENSION pg_stat_statements UPDATE` runs. Check both versions and `track_planning` first:

```sql
-- verify: pg17+ (catalog)
select
  current_setting('server_version') as server_version,
  e.extversion as pgss_extversion,
  current_setting('pg_stat_statements.track_planning') as track_planning
from pg_extension e
where e.extname = 'pg_stat_statements';
```

- **PG 17+ (extversion 1.11+):** `shared_blk_read_time`, `shared_blk_write_time` (renamed from `blk_*_time`; need `track_io_timing = on`), `wal_bytes`, `toplevel`, `plans`, `total_plan_time`.
- **PG 18+ (extversion 1.12+):** `parallel_workers_to_launch`, `parallel_workers_launched`, `wal_buffers_full`.
- **PG 19+ (extversion 1.13+):** `generic_plan_calls`, `custom_plan_calls`.

## Two-snapshot before/after diff (no reset required)

Diff two timestamped snapshots keyed by `(dbid, userid, queryid, toplevel)` without calling `pg_stat_statements_reset()` on shared instances. `LEFT JOIN` from the **ending** snapshot (`s2 left join s1`) so brand-new statements (`new_entry = true`) are included rather than dropped. Compare `s2.stats_since` vs `s1.stats_since` (PG 17+) so per-entry resets or evictions (`entry_reset = true`) count full `s2` values instead of subtracting across resets, and check `reset_occurred` (`pg_stat_statements_info.stats_reset` changed -> diff invalid) and `dealloc_delta` (evictions may skew totals). Filter `toplevel = true` for workload share; `d_plan_ms / nullif(d_plans, 0)` is mean planning-event duration (`track_planning = on`), while `d_plan_ms / nullif(d_calls, 0)` is amortized planning cost per call:

```sql
-- verify: pg17+ (catalog)
drop table if exists pg_temp.pgss_snaps;
create or replace temp view pgss_now as
select
  clock_timestamp() as captured_at, i.stats_reset, i.dealloc,
  s.dbid, s.userid, s.queryid, s.toplevel, s.stats_since,
  s.plans, s.total_plan_time, s.calls, s.total_exec_time,
  s.shared_blks_hit, s.shared_blks_read, s.shared_blk_read_time, s.wal_bytes, s.query
from pg_stat_statements s
cross join pg_stat_statements_info i
where s.dbid = (select oid from pg_database where datname = current_database());

create temp table pgss_snaps as select 'before'::text as label, * from pgss_now;
-- Run the workload, then capture 'after':
insert into pgss_snaps select 'after', * from pgss_now;

with bounds as (
  select
    max(captured_at) filter (where label = 'after')
      - min(captured_at) filter (where label = 'before') as elapsed,
    (max(stats_reset) filter (where label = 'after')
      is distinct from max(stats_reset) filter (where label = 'before')) as reset_occurred,
    max(dealloc) filter (where label = 'after')
      - min(dealloc) filter (where label = 'before') as dealloc_delta,
    (
      select count(*)
      from pgss_snaps s1
      where s1.label = 'before'
        and not exists (
          select 1 from pgss_snaps s2
          where s2.label = 'after'
            and (s2.dbid, s2.userid, s2.queryid, s2.toplevel)
              = (s1.dbid, s1.userid, s1.queryid, s1.toplevel)
        )
    ) as lost_from_before
  from pgss_snaps
),
deltas as (
  select
    s2.dbid, s2.userid, s2.queryid, s2.toplevel, s2.query,
    (s1.queryid is null) as new_entry,
    (s1.queryid is not null and s2.stats_since is distinct from s1.stats_since) as entry_reset,
    s2.calls - coalesce(s1.calls, 0) * k.same as d_calls,
    s2.plans - coalesce(s1.plans, 0) * k.same as d_plans,
    s2.total_exec_time - coalesce(s1.total_exec_time, 0) * k.same as d_exec_ms,
    s2.total_plan_time - coalesce(s1.total_plan_time, 0) * k.same as d_plan_ms,
    (s2.shared_blks_hit + s2.shared_blks_read)
      - coalesce(s1.shared_blks_hit + s1.shared_blks_read, 0) * k.same as d_shared_blks,
    s2.shared_blk_read_time - coalesce(s1.shared_blk_read_time, 0) * k.same as d_read_io_ms,
    s2.wal_bytes - coalesce(s1.wal_bytes, 0) * k.same as d_wal_bytes
  from pgss_snaps s2
  left join pgss_snaps s1
    on s1.label = 'before'
   and (s1.dbid, s1.userid, s1.queryid, s1.toplevel)
     = (s2.dbid, s2.userid, s2.queryid, s2.toplevel)
  cross join lateral (
    select (s1.queryid is not null and s2.stats_since is not distinct from s1.stats_since)::int as same
  ) k
  where s2.label = 'after'
)
select
  d.dbid, d.userid, d.queryid, b.elapsed, b.reset_occurred, b.dealloc_delta, b.lost_from_before,
  d.new_entry, d.entry_reset, d.d_calls,
  round(d.d_exec_ms::numeric, 2) as d_exec_ms,
  round(100.0 * d.d_exec_ms::numeric
    / nullif(sum(d.d_exec_ms) over (), 0)::numeric, 2) as toplevel_exec_pct,
  round((d.d_exec_ms / nullif(d.d_calls, 0))::numeric, 3) as mean_exec_ms,
  round((d.d_plan_ms / nullif(d.d_plans, 0))::numeric, 3) as mean_plan_event_ms,
  round((d.d_plan_ms / nullif(d.d_calls, 0))::numeric, 3) as plan_ms_per_call,
  d.d_shared_blks,
  round(d.d_read_io_ms::numeric, 2) as d_read_io_ms,
  pg_size_pretty(d.d_wal_bytes::bigint) as d_wal_size,
  left(regexp_replace(d.query, '\s+', ' ', 'g'), 90) as query_snippet
from deltas d
cross join bounds b
where d.toplevel and d.d_calls > 0
order by d.d_exec_ms desc
limit 25;
```

### Check generic vs custom plan shifts (PG 19+)

```sql
-- verify: pg19+ (catalog)
select
  queryid, calls, generic_plan_calls, custom_plan_calls,
  round(mean_exec_time::numeric, 3) as mean_ms,
  left(regexp_replace(query, '\s+', ' ', 'g'), 100) as query_snippet
from pg_stat_statements
where toplevel and (generic_plan_calls > 0 or custom_plan_calls > 0)
order by total_exec_time desc
limit 25;
```

## Measure write and HOT update overhead

PostgreSQL 17-19 allow HOT updates when the new tuple fits on the same page and changed columns are not referenced by non-summarizing indexes:

- **Summarizing indexes (such as BRIN) do not block HOT.**
- **Partial B-tree indexes still block HOT** when any key, `INCLUDE`, expression, or `WHERE`-predicate column changes, even for rows outside the predicate.

Compare `n_tup_hot_upd` deltas before and after adding an index:

```sql
-- verify: pg17+ (catalog)
select
  schemaname, relname, n_tup_ins, n_tup_upd, n_tup_hot_upd,
  round(100.0 * n_tup_hot_upd / greatest(n_tup_upd, 1), 1) as hot_upd_pct,
  n_tup_del, n_live_tup, n_dead_tup
from pg_stat_user_tables
order by n_tup_upd desc
limit 25;
```

If `hot_upd_pct` drops sharply on a write-heavy table, weigh the read gain against write/bloat cost, keep frequently updated columns out of index keys and predicates, evaluate BRIN where range summaries fit, or lower `fillfactor` (for example `80-90`) when HOT fails from full pages.

## Bridge `queryid` to concrete query examples

One normalized `pg_stat_statements` row (`SELECT * FROM t1 WHERE c1 = $1`) can run with completely different plans depending on bind selectivity. Pull real examples tied to `queryid` (`compute_query_id = auto` or `on`):

1. **PostgreSQL logs (`%Q` + bind logging):** `%Q` in `log_line_prefix` logs `queryid` only (not bind values). Pair with `log_min_duration_statement` (or `log_min_duration_sample` + `log_statement_sample_rate`) and `log_parameter_max_length`.
2. **Sample `pg_stat_activity`:** Join `query_id` to `pg_stat_statements.queryid` (prepared/extended queries keep `$1` placeholders; raise `track_activity_query_size` if truncated).
3. **`auto_explain`:** `sample_rate` alone logs nothing because `auto_explain.log_min_duration` defaults to `-1`. Set both; test `log_analyze = on` + `log_timing = on` overhead first or disable `log_timing`.
4. **PG 16+ `EXPLAIN (GENERIC_PLAN)`:** Inspect the generic plan first when bind values are unavailable.

**Data sensitivity warning:** Logged SQL text, bind values, and `pg_stat_activity` samples can contain customer PII. Restrict access and redact values before sharing.
