# VACUUM and autovacuum tuning

Default autovacuum settings lag far behind write-heavy OLTP workloads. When autovacuum falls behind, dead tuples pile up and turn into heap bloat once vacuum runs.

## Trigger formulas and per-table overrides

Autovacuum considers a table eligible when dead or inserted tuples exceed these thresholds:

- **Vacuum (updates/deletes):** `autovacuum_vacuum_threshold + autovacuum_vacuum_scale_factor * reltuples` (defaults: `50 + 0.20 * reltuples`; capped by `autovacuum_vacuum_max_threshold` on PG 18+, default `100000000`).
- **Insert vacuum (visibility map / freeze):**
  - **PG 17:** `autovacuum_vacuum_insert_threshold + autovacuum_vacuum_insert_scale_factor * reltuples` (defaults: `1000 + 0.20 * reltuples`).
  - **PG 18 and PG 19:** `autovacuum_vacuum_insert_threshold + autovacuum_vacuum_insert_scale_factor * reltuples * pcnt_unfrozen`, where `pcnt_unfrozen = 1 - relallfrozen / relpages`. Multiplying by the unfrozen page fraction makes insert-heavy tables with mostly frozen history trigger freezing sooner.
- **Analyze:** `autovacuum_analyze_threshold + autovacuum_analyze_scale_factor * reltuples` (defaults: `50 + 0.10 * reltuples`).

Default `0.20` waits for 20M dead rows on a 100M-row table. Lower global defaults for OLTP (`scale_factor = 0.01`, `analyze_scale_factor = 0.01`, `insert_scale_factor = 0.02`, `autovacuum_naptime = 1s`, `autovacuum_vacuum_cost_delay = 2ms`) and set per-table overrides on hot tables (target leaf partitions: `ALTER TABLE ... SET (autovacuum_...)` fails on partitioned parents with `42809`):

```sql
alter table public.hot_orders set (
  autovacuum_vacuum_scale_factor = 0.005,
  autovacuum_vacuum_threshold = 5000,
  autovacuum_vacuum_insert_scale_factor = 0.01,
  autovacuum_analyze_scale_factor = 0.005,
  autovacuum_vacuum_cost_delay = 1,
  autovacuum_vacuum_cost_limit = 1500
);
```

Key throttling rules:

- **Shared cost budget:** All autovacuum workers share `autovacuum_vacuum_cost_limit` (or `vacuum_cost_limit` when `-1`). Raising `autovacuum_max_workers` without raising `autovacuum_vacuum_cost_limit` divides the same I/O budget across more workers.
- **Per-table cost override and `cost_delay = 0`:** Setting `autovacuum_vacuum_cost_limit` on a table (1000-2000 on NVMe) gives it a separate budget when `autovacuum_vacuum_cost_delay > 0`. Setting `autovacuum_vacuum_cost_delay = 0` disables cost sleeping completely, so `autovacuum_vacuum_cost_limit` has no effect; use `0` only when unthrottled vacuum I/O is intentional.
- **Emergency failsafe:** `vacuum_failsafe_age` (default 1.6B XIDs) disables cost-based throttling and skips index cleanup when wraparound nears. Keep it enabled and do not raise it blindly.

## Version highlights (PG 17, 18, and 19)

- **PG 17 (`TidStore`):** Radix-tree `TidStore` replaces the 1 GB flat dead-tuple array, so `autovacuum_work_mem` / `maintenance_work_mem` above `1GB` avoids extra index passes. `pg_stat_progress_vacuum` adds `max_dead_tuple_bytes`, `dead_tuple_bytes`, `num_dead_item_ids`, `indexes_total`, and `indexes_processed`.
- **PG 18:** `autovacuum_vacuum_max_threshold` (default `100000000`) caps dead-tuple triggers; insert triggers scale by `1 - relallfrozen / relpages`; `vacuum_max_eager_freeze_failure_rate` (default `0.03`) freezes older all-visible pages incrementally; `autovacuum_worker_slots` allows raising `autovacuum_max_workers` via reload; `vacuum_truncate` toggles trailing empty-page truncation globally; `pg_stat_all_tables` adds `total_*_time` columns for vacuum and analyze.
- **PG 19:** Parallel index autovacuum via `autovacuum_max_parallel_workers` (shares the table's `vacuum_cost_limit`); `pg_stat_autovacuum_scores` computes live eligibility and priority on demand; `log_autoanalyze_min_duration` logs slow autoanalyze runs; normal scans can set visibility-map all-visible bits.

## Live progress and eligibility diagnostics

Check active vacuum workers and progress on PG 17+:

```sql
-- verify: pg17+ (catalog)
select
  p.pid,
  p.datname,
  case
    when p.datid = (select oid from pg_database where datname = current_database())
      then coalesce(p.relid::regclass::text, p.relid::text)
    else format('db_oid=%s rel_oid=%s', p.datid, p.relid)
  end as relation,
  p.phase,
  round(100.0 * p.heap_blks_scanned / nullif(p.heap_blks_total, 0), 1) as scanned_pct,
  round(100.0 * p.heap_blks_vacuumed / nullif(p.heap_blks_total, 0), 1) as vacuumed_pct,
  p.index_vacuum_count,
  p.indexes_processed || '/' || p.indexes_total as indexes,
  pg_size_pretty(p.dead_tuple_bytes) as dead_mem,
  pg_size_pretty(p.max_dead_tuple_bytes) as max_mem,
  p.num_dead_item_ids,
  age(clock_timestamp(), a.xact_start)::interval(0) as duration,
  coalesce(a.wait_event_type || ':' || a.wait_event, 'no reported wait') as wait
from pg_stat_progress_vacuum p
left join pg_stat_activity a on a.pid = p.pid
order by a.xact_start;
```

Estimate non-temp tables above dead-tuple thresholds or forced wraparound freeze age (eligibility estimate, not a worker queue; omits insert-only triggers; forced anti-wraparound runs even when autovacuum is off globally or disabled per table):

```sql
-- verify: pg17+ (catalog)
with opts as (
  select
    c.oid,
    n.nspname,
    c.relname,
    greatest(c.reltuples, 0) as reltuples,
    age(c.relfrozenxid) as xid_age,
    current_setting('autovacuum_freeze_max_age')::bigint as freeze_max_age,
    coalesce(
      (select (split_part(o, '=', 2))::bigint from unnest(c.reloptions) o where o like 'autovacuum_vacuum_threshold=%'),
      current_setting('autovacuum_vacuum_threshold')::bigint
    ) as v_thresh,
    coalesce(
      (select (split_part(o, '=', 2))::numeric from unnest(c.reloptions) o where o like 'autovacuum_vacuum_scale_factor=%'),
      current_setting('autovacuum_vacuum_scale_factor')::numeric
    ) as v_scale,
    nullif(coalesce(
      (select (split_part(o, '=', 2))::bigint from unnest(c.reloptions) o where o like 'autovacuum_vacuum_max_threshold=%'),
      current_setting('autovacuum_vacuum_max_threshold', true)::bigint
    ), -1) as v_max,
    (current_setting('autovacuum') = 'on')
    and (current_setting('track_counts') = 'on')
    and coalesce(
      (select (split_part(o, '=', 2))::boolean from unnest(c.reloptions) o where o like 'autovacuum_enabled=%'),
      true
    ) as av_enabled
  from pg_class c
  join pg_namespace n on n.oid = c.relnamespace
  where c.relkind in ('r', 'm')
    and c.relpersistence <> 't'
)
select
  format('%I.%I', o.nspname, o.relname) as relation,
  s.n_dead_tup,
  least(round(o.v_thresh + o.v_scale * o.reltuples)::bigint, o.v_max) as trigger_at_est,
  round((100.0 * s.n_dead_tup / nullif(s.n_live_tup + s.n_dead_tup, 0))::numeric, 2) as dead_pct,
  o.xid_age,
  o.av_enabled,
  s.last_autovacuum,
  case
    when p.phase is not null then p.phase
    when o.xid_age >= o.freeze_max_age then 'forced_wraparound_eligible'
    when not o.av_enabled then 'autovacuum_disabled'
    else 'eligible_estimate'
  end as status
from opts o
join pg_stat_all_tables s on s.relid = o.oid
left join pg_stat_progress_vacuum p
  on p.relid = o.oid
 and p.datid = (select oid from pg_database where datname = current_database())
where p.phase is not null
   or o.xid_age >= o.freeze_max_age
   or s.n_dead_tup > least(round(o.v_thresh + o.v_scale * o.reltuples)::bigint, o.v_max)
order by p.phase is null, o.xid_age < o.freeze_max_age, o.av_enabled desc, s.n_dead_tup desc
limit 25;
```

Check cumulative autovacuum time by table on PG 18+:

```sql
-- verify: pg18+ (catalog)
select
  format('%I.%I', schemaname, relname) as relation,
  autovacuum_count,
  round(total_autovacuum_time::numeric, 1) as total_av_ms,
  autoanalyze_count,
  round(total_autoanalyze_time::numeric, 1) as total_aa_ms
from pg_stat_all_tables
where total_autovacuum_time > 0 or total_autoanalyze_time > 0
order by total_autovacuum_time desc
limit 20;
```

Inspect PG 19+ eligibility and priority scores (computed on demand, not an internal worker queue; filter eligible tables explicitly):

```sql
-- verify: pg19+ (catalog)
select *
from pg_stat_autovacuum_scores
where do_vacuum or do_analyze
order by score desc
limit 20;
```

If active autovacuum workers stay pinned at `autovacuum_max_workers` for long periods, raise `autovacuum_vacuum_cost_limit` first, then raise `autovacuum_max_workers` (and on PG 18+, pre-allocate `autovacuum_worker_slots`).
