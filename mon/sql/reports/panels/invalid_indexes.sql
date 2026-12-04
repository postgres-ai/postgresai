-- Dashboard_10 "Invalid indexes" (#566; no PromQL original): the indexes pg_invalid_indexes
-- (mon/metrics.yml) reported in the 3 hours before the range end. The metric runs every 2 hours,
-- so this is its newest run; an index dropped since stays listed until the window passes its
-- last report (at most 3 hours). The H001 report reads the same series over the same window.
-- One row per index, largest first; the metric's `$other$` row (the indexes past its top 100 by
-- size, summed) is kept, as the other aggregate tables keep theirs, with no valid duplicate,
-- constraint or definition (the metric fills those with the sentinel too). Flags are yes / no; no valid duplicate or constraint is NULL (the panel shows "-").
-- Params: cluster, node, db_re, end_ms.
WITH v AS (
  SELECT 'index_size' AS m, labels, value
  FROM prom_last_over_time('pgwatch_pg_invalid_indexes_index_size_bytes',
         [['cluster','=',getvariable('cluster')],['node_name','=',getvariable('node')],['datname','=~',getvariable('db_re')]],
         getvariable('end_ms'), getvariable('end_ms'), 60000, 10800000)
  UNION ALL
  SELECT 'table_rows' AS m, labels, value
  FROM prom_last_over_time('pgwatch_pg_invalid_indexes_table_row_estimate',
         [['cluster','=',getvariable('cluster')],['node_name','=',getvariable('node')],['datname','=~',getvariable('db_re')]],
         getvariable('end_ms'), getvariable('end_ms'), 60000, 10800000)
  UNION ALL
  SELECT 'supports_fk' AS m, labels, value
  FROM prom_last_over_time('pgwatch_pg_invalid_indexes_supports_fk',
         [['cluster','=',getvariable('cluster')],['node_name','=',getvariable('node')],['datname','=~',getvariable('db_re')]],
         getvariable('end_ms'), getvariable('end_ms'), 60000, 10800000)
  UNION ALL
  SELECT 'ready' AS m, labels, value
  FROM prom_last_over_time('pgwatch_pg_invalid_indexes_is_ready',
         [['cluster','=',getvariable('cluster')],['node_name','=',getvariable('node')],['datname','=~',getvariable('db_re')]],
         getvariable('end_ms'), getvariable('end_ms'), 60000, 10800000)
  UNION ALL
  SELECT 'build_in_progress' AS m, labels, value
  FROM prom_last_over_time('pgwatch_pg_invalid_indexes_build_in_progress',
         [['cluster','=',getvariable('cluster')],['node_name','=',getvariable('node')],['datname','=~',getvariable('db_re')]],
         getvariable('end_ms'), getvariable('end_ms'), 60000, 10800000)
), k AS (
  SELECT m, value, coalesce(labels['datname'], '') AS database,
         coalesce(labels['schema_name'], '') AS schema,
         coalesce(labels['table_name'], '') AS table_name,
         coalesce(labels['index_name'], '') AS index_name,
         nullif(labels['valid_index_name'], '') AS valid_duplicate,
         nullif(labels['constraint_name'], '') AS constraint_name,
         nullif(labels['index_definition'], '') AS definition
  FROM v
)
SELECT database, schema, table_name, index_name,
       max(value) FILTER (WHERE m = 'index_size') AS index_size,
       max(value) FILTER (WHERE m = 'table_rows') AS table_rows,
       -- the `$other$` row's text labels are the sentinel: nothing to act on there
       CASE WHEN index_name = '$other$' THEN NULL ELSE max(valid_duplicate) END AS valid_duplicate,
       CASE WHEN index_name = '$other$' THEN NULL ELSE max(constraint_name) END AS constraint_name,
       CASE max(value) FILTER (WHERE m = 'supports_fk') WHEN 1 THEN 'yes' WHEN 0 THEN 'no' END AS supports_fk,
       CASE max(value) FILTER (WHERE m = 'ready') WHEN 1 THEN 'yes' WHEN 0 THEN 'no' END AS ready,
       CASE max(value) FILTER (WHERE m = 'build_in_progress') WHEN 1 THEN 'yes' WHEN 0 THEN 'no' END
         AS build_in_progress,
       CASE WHEN index_name = '$other$' THEN NULL ELSE max(definition) END AS definition
FROM k
-- never a system schema (#345), as H001 (is_system_schema): the metric skips them, but an
-- older collector's series still carry them
WHERE schema NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
  AND NOT regexp_matches(schema, '^pg_(toast_)?temp_')
GROUP BY database, schema, table_name, index_name
ORDER BY index_size DESC NULLS LAST, database, schema, table_name, index_name
