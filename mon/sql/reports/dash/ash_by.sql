-- Active session history grouped by `by` (Dashboard_4 panels 2/3, Dashboard_3 panel 19):
-- sum by (<by>) (
--   (sum by (<by>, instance) (sum_over_time(pgwatch_wait_events_total{sel}[$__interval])) default 0)
--   / on (instance) group_left() (sum by (instance) (sum_over_time(up{job="pgwatch-prometheus"}[$__interval])) > 0))
-- sel = cluster, node_name, datname=~db_re plus, by `filter`:
--   'wet'    wait_event_type=~wet_re                         (D4 panel 2)
--   'wet_we' wait_event_type=~wet_re, wait_event=~we_re      (D4 panel 3)
--   'query'  query_id="<query_id>", query_id!=""             (D3 panel 19)
-- Same `default 0` and `up` division as ../d2/ash.sql (which is this with by = [wait_event_type]).
-- Params: by (label list), filter, cluster, node, db_re, wet_re, we_re, query_id, max_groups,
-- start_ms, end_ms, step_ms, interval_ms.
-- range-wide: `default 0` picks its series from the whole range; the oracle must not chunk this (diff.chunk_safe).
-- Not in the PromQL: only the max_groups groups with the largest total over the range are kept
-- (with one exporter instance and no time coarsening, the legend's Mean order). The rest are
-- summed per wait_event_type into one group whose other labels are '$other$', as the collector's
-- own top-N aggregates are (mon/metrics.yml); a type with a single cut group keeps that group as
-- it is. The stack keeps its height and its type colors. `w` is that reduced set, before the zero
-- fill: the fill then costs at most (max_groups + types) x steps rows per instance, not groups x
-- steps (#545).
WITH sampled AS (
  SELECT list_transform(getvariable('by'), lambda k: coalesce(labels[k], '')) AS k,
         coalesce(labels['instance'], '') AS instance, t, sum(value) AS v
  FROM prom_sum_over_time('pgwatch_wait_events_total',
         [['cluster','=',getvariable('cluster')],['node_name','=',getvariable('node')],['datname','=~',getvariable('db_re')]]
         || CASE getvariable('filter')
              WHEN 'wet' THEN [['wait_event_type','=~',getvariable('wet_re')]]
              WHEN 'wet_we' THEN [['wait_event_type','=~',getvariable('wet_re')],['wait_event','=~',getvariable('we_re')]]
              WHEN 'query' THEN [['query_id','=',getvariable('query_id')],['query_id','!=','']]
              ELSE CAST([] AS VARCHAR[][]) END,
         getvariable('start_ms'), getvariable('end_ms'), getvariable('step_ms'), getvariable('interval_ms'))
  GROUP BY ALL
), up AS (
  SELECT coalesce(labels['instance'], '') AS instance, t, sum(value) AS n
  FROM prom_sum_over_time('up', [['job','=','pgwatch-prometheus']],
         getvariable('start_ms'), getvariable('end_ms'), getvariable('step_ms'), getvariable('interval_ms'))
  GROUP BY ALL HAVING sum(value) > 0
), group_rank AS (   -- not "ranked": compile.wrap appends a CTE of that name
  -- A zero-filled step adds nothing to a group's sum, so the sparse points give the chart's total.
  -- Ties go to the smaller key, so the kept set is the same on every refresh.
  SELECT k, row_number() OVER (ORDER BY coalesce(sum(s.v / up.n), 0) DESC, k) AS rn
  FROM sampled s LEFT JOIN up USING (instance, t)
  GROUP BY k
), group_keep AS (
  SELECT k, rn <= getvariable('max_groups')
            OR count(*) FILTER (WHERE rn > getvariable('max_groups'))
                 OVER (PARTITION BY k[list_position(getvariable('by'), 'wait_event_type')]) = 1 AS keep
  FROM group_rank
), w AS (
  SELECT CASE WHEN r.keep THEN s.k
              ELSE list_transform(range(1, len(s.k) + 1), lambda i:
                     CASE WHEN getvariable('by')[i] = 'wait_event_type' THEN s.k[i] ELSE '$other$' END) END AS k,
         s.instance, s.t, sum(s.v) AS v
  FROM sampled s JOIN group_keep r USING (k)
  GROUP BY ALL
), filled AS (       -- default 0
  SELECT d.k, d.instance, g.t, coalesce(w.v, 0) AS v
  FROM (SELECT DISTINCT k, instance FROM w) d
  CROSS JOIN (SELECT unnest(range(getvariable('start_ms'), getvariable('end_ms') + 1, getvariable('step_ms'))) AS t) g
  LEFT JOIN w ON w.k = d.k AND w.instance = d.instance AND w.t = g.t
), fine AS (
  SELECT k, t, sum(v / n) AS value FROM filled JOIN up USING (instance, t) GROUP BY ALL
), names AS MATERIALIZED (
  -- A group's labels do not change at each time step.
  SELECT k, map_from_entries(list_filter(
           list_transform(range(1, len(k) + 1), lambda i: {'k': getvariable('by')[i], 'v': k[i]}),
           lambda e: e.v <> '')) AS labels
  FROM (SELECT DISTINCT k FROM w)
), sizing AS (
  -- Leave CSV space for long event names and the repeated query_id link label.
  SELECT count(*) AS groups,
         (getvariable('end_ms') - getvariable('start_ms')) // getvariable('step_ms') + 1 AS steps,
         32000::BIGINT AS budget
  FROM names
), coarsening AS (
  -- Whole buckets must fit too: ceil(groups * steps / budget) can leave an extra bucket.
  SELECT greatest(1, ceil(steps::DOUBLE / greatest(1, budget // greatest(groups, 1)))::BIGINT) AS factor
  FROM sizing
), r AS (
  -- Keep fine values untouched below the budget, including their floating-point representation.
  SELECT k, t, value FROM fine CROSS JOIN coarsening WHERE factor = 1
  UNION ALL
  SELECT k,
         getvariable('start_ms') + ((t - getvariable('start_ms')) // getvariable('step_ms') // factor)
           * factor * getvariable('step_ms') AS t,
         avg(value) AS value
  FROM fine CROSS JOIN coarsening WHERE factor > 1
  GROUP BY ALL
)
SELECT labels, t, value FROM r JOIN names USING (k);
