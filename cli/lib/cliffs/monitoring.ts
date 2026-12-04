/**
 * Monitoring collector for Cliffs & Walls v2 (`npx pgai cliffs --project <id>`).
 *
 * Automatically speaks BOTH:
 *   - Monitoring v4 (`pgai-mon` DuckDB SQL via `kind: "sql"`)
 *   - Monitoring v3 (VictoriaMetrics PromQL via `kind: "promql_instant" | "promql_range"`)
 *
 * Pulls live snapshots + daily historical series (default 30d, configurable up to 365d)
 * to feed the regime-aware forecasting engine.
 */

import {
  detectMonitoringDialect,
  extractPromScalar,
  extractPromSeries,
  resolveMonitoringInstanceId,
  runMonitoringQuery,
  type MonitoringDialect,
  type PromQLPayload,
} from "./monitoring-query";
import { evaluateCliffsAndWalls, type CliffsEvaluationInput } from "./evaluator";
import type { CliffsReport, CloudPlatform, TimeSeriesPoint } from "./types";

export interface MonitoringCliffsOptions {
  apiKey: string;
  apiBaseUrl: string;
  project?: string;
  instanceId?: string;
  orgId?: number;
  historyDays?: number;
  platform?: CloudPlatform;
  storageLimitOverrideBytes?: number | null;
  includeConePoints?: boolean;
  timeoutMs?: number;
}

const MS_PER_DAY = 86_400_000;

/**
 * Build a minimal v4 DuckDB SQL query for one metric's instant scalar or daily range,
 * using the same `prom_last` macro contract as `platform-all/liveSql.ts`.
 */
function v4MetricSql(
  metric: string,
  agg: "max" | "sum",
  startMs: number,
  endMs: number,
  stepMs: number,
  extraMatcherSql = "CAST([] AS VARCHAR[][])",
): string {
  const m = `'${metric.replace(/'/g, "''")}'`;
  return (
    `WITH c1 AS MATERIALIZED (\n` +
    `  SELECT series_id AS k, t, value FROM prom_last(${m}, ${extraMatcherSql}, ${startMs}, ${endMs}, ${stepMs})\n` +
    `  WHERE NOT isnan(value)\n` +
    `)\n` +
    `SELECT t, ${agg}(value) AS value FROM c1 GROUP BY t ORDER BY t`
  );
}

function parseV4Series(result: unknown): TimeSeriesPoint[] {
  if (!result || typeof result !== "object") return [];
  const obj = result as { columns?: string[]; rows?: unknown[][] };
  if (!Array.isArray(obj.rows)) return [];
  const pts: TimeSeriesPoint[] = [];
  for (const row of obj.rows) {
    if (!Array.isArray(row) || row.length < 2) continue;
    const ts = Number(row[0]);
    const value = Number(row[1]);
    if (Number.isFinite(ts) && Number.isFinite(value)) {
      pts.push({ ts, value });
    }
  }
  return pts.sort((a, b) => a.ts - b.ts);
}

function lastValue(pts: TimeSeriesPoint[]): number | null {
  return pts.length > 0 ? pts[pts.length - 1].value : null;
}

export async function collectMonitoringCliffsReport(
  opts: MonitoringCliffsOptions,
): Promise<CliffsReport> {
  const instanceId =
    opts.instanceId ??
    (await resolveMonitoringInstanceId({
      apiKey: opts.apiKey,
      apiBaseUrl: opts.apiBaseUrl,
      project: opts.project ?? "",
      orgId: opts.orgId,
    }));

  const dialect: MonitoringDialect = await detectMonitoringDialect(
    opts.apiKey,
    instanceId,
    { apiBaseUrl: opts.apiBaseUrl, timeoutMs: opts.timeoutMs },
  );

  const historyDays = Math.max(1, Math.min(365, opts.historyDays ?? 30));
  const nowMs = Date.now();
  const startMs = nowMs - historyDays * MS_PER_DAY;
  const startIso = new Date(startMs).toISOString();
  const endIso = new Date(nowMs).toISOString();
  const stepS = 86_400; // daily grid for fast forecasting

  const queryOpts = { apiBaseUrl: opts.apiBaseUrl, timeoutMs: opts.timeoutMs ?? 45_000 };

  const fetchScalar = async (
    promql: string,
    v4Metric: string,
    agg: "max" | "sum" = "max",
    v4MatcherSql = "CAST([] AS VARCHAR[][])",
  ): Promise<number | null> => {
    try {
      if (dialect === "v4_sql") {
        const sql = v4MetricSql(v4Metric, agg, nowMs, nowMs, 300_000, v4MatcherSql);
        const res = await runMonitoringQuery(
          opts.apiKey,
          { instanceId, kind: "sql", query: sql },
          queryOpts,
        );
        return lastValue(parseV4Series(res.result));
      }
      const res = await runMonitoringQuery(
        opts.apiKey,
        { instanceId, kind: "promql_instant", query: promql },
        queryOpts,
      );
      return extractPromScalar(res.result as PromQLPayload | null, agg);
    } catch {
      return null;
    }
  };

  const fetchDailySeries = async (
    promql: string,
    v4Metric: string,
    agg: "max" | "sum" = "max",
  ): Promise<TimeSeriesPoint[]> => {
    try {
      if (dialect === "v4_sql") {
        const sql = v4MetricSql(v4Metric, agg, startMs, nowMs, MS_PER_DAY);
        const res = await runMonitoringQuery(
          opts.apiKey,
          { instanceId, kind: "sql", query: sql },
          queryOpts,
        );
        return parseV4Series(res.result);
      }
      const res = await runMonitoringQuery(
        opts.apiKey,
        {
          instanceId,
          kind: "promql_range",
          query: promql,
          start: startIso,
          end: endIso,
          stepS,
        },
        queryOpts,
      );
      return extractPromSeries(res.result as PromQLPayload | null, agg);
    } catch {
      return [];
    }
  };

  // Run sequentially in small batches (boxes serialize jobs per instance anyway)
  const dbSizeSeries = await fetchDailySeries("sum(pgwatch_db_size_size_b)", "pgwatch_db_size_size_b", "sum");
  const maxRelSeries = await fetchDailySeries("max(pgwatch_table_size_detailed_total_relation_size_b)", "pgwatch_table_size_detailed_total_relation_size_b", "max");
  const xidSeries = await fetchDailySeries("max(pgwatch_pg_database_wraparound_age_datfrozenxid)", "pgwatch_pg_database_wraparound_age_datfrozenxid", "max");
  const mxMembersSeries = await fetchDailySeries("max(pgwatch_multixact_size_members_bytes)", "pgwatch_multixact_size_members_bytes", "max");
  const int4Series = await fetchDailySeries("max(pgwatch_pg_int4_headroom_used_pct)", "pgwatch_pg_int4_headroom_used_pct", "max");
  const connSeries = await fetchDailySeries("sum(pgwatch_db_stats_numbackends)", "pgwatch_db_stats_numbackends", "sum");
  const walSeries = await fetchDailySeries("max(pgwatch_pg_wal_size_bytes)", "pgwatch_pg_wal_size_bytes", "max");

  // Instant snapshots for settings, host limits, bloat, and cliffs
  const pgVersionNum = await fetchScalar(
    'max(pgwatch_settings_numeric_value{name="server_version_num"})',
    "pgwatch_settings_numeric_value",
    "max",
    `[['name', '=', 'server_version_num']]`,
  );
  const maxConnections = await fetchScalar(
    'max(pgwatch_settings_numeric_value{name="max_connections"})',
    "pgwatch_settings_numeric_value",
    "max",
    `[['name', '=', 'max_connections']]`,
  );
  const maxLocksPerTx = await fetchScalar(
    'max(pgwatch_settings_numeric_value{name="max_locks_per_transaction"})',
    "pgwatch_settings_numeric_value",
    "max",
    `[['name', '=', 'max_locks_per_transaction']]`,
  );
  const hostDiskSize = await fetchScalar("max(host_disk_size_bytes)", "host_disk_size_bytes", "max");
  const hostDiskFree = await fetchScalar("min(host_disk_free_bytes)", "host_disk_free_bytes", "max");
  const hostMemTotal = await fetchScalar("max(host_os_memory_total_bytes)", "host_os_memory_total_bytes", "max");
  const hostSwapUsed = await fetchScalar("max(host_os_swap_used_bytes)", "host_os_swap_used_bytes", "max");

  const tableBloat = await fetchScalar("sum(pgwatch_pg_table_bloat_extra_size)", "pgwatch_pg_table_bloat_extra_size", "sum");
  const indexBloat = await fetchScalar("sum(pgwatch_pg_btree_bloat_extra_size)", "pgwatch_pg_btree_bloat_extra_size", "sum");
  const unusedIdx = await fetchScalar("sum(pgwatch_unused_indexes_index_size_bytes)", "pgwatch_unused_indexes_index_size_bytes", "sum");
  const redundantIdx = await fetchScalar("sum(pgwatch_redundant_indexes_index_size_bytes)", "pgwatch_redundant_indexes_index_size_bytes", "sum");
  const invalidIdxCount = await fetchScalar("count(pgwatch_pg_invalid_indexes_index_size_bytes)", "pgwatch_pg_invalid_indexes_index_size_bytes", "sum");

  const maxIdxPerTable = await fetchScalar("max(pgwatch_pg_fastpath_pressure_max_indexes_per_table)", "pgwatch_pg_fastpath_pressure_max_indexes_per_table", "max");
  const nonFpLocks = await fetchScalar("max(pgwatch_pg_fastpath_pressure_non_fastpath_rel_locks)", "pgwatch_pg_fastpath_pressure_non_fastpath_rel_locks", "max");
  const subxOverflow = await fetchScalar("max(pgwatch_pg_subtrans_overflow_overflowed_backends)", "pgwatch_pg_subtrans_overflow_overflowed_backends", "max");
  const subxMax = await fetchScalar("max(pgwatch_pg_subtrans_overflow_max_subxact_count)", "pgwatch_pg_subtrans_overflow_max_subxact_count", "max");
  const notifyUsage = await fetchScalar("max(pgwatch_pg_notify_queue_queue_usage_ratio)", "pgwatch_pg_notify_queue_queue_usage_ratio", "max");
  const maxAttnum = await fetchScalar("max(pgwatch_pg_schema_limits_max_table_attnum)", "pgwatch_pg_schema_limits_max_table_attnum", "max");
  const catDead = await fetchScalar("max(pgwatch_pg_schema_limits_catalog_dead_tuples)", "pgwatch_pg_schema_limits_catalog_dead_tuples", "max");
  const bigTables = await fetchScalar("max(pgwatch_pg_schema_limits_tables_gte_500gib)", "pgwatch_pg_schema_limits_tables_gte_500gib", "max");

  const avActive = await fetchScalar("max(pgwatch_pg_autovacuum_workers_active_workers)", "pgwatch_pg_autovacuum_workers_active_workers", "max");
  const avMax = await fetchScalar("max(pgwatch_pg_autovacuum_workers_max_workers)", "pgwatch_pg_autovacuum_workers_max_workers", "max");
  const replayLagBytes = await fetchScalar("max(pgwatch_pg_stat_replication_replay_lag_b)", "pgwatch_pg_stat_replication_replay_lag_b", "max");
  const inactiveSlots = await fetchScalar("sum(pgwatch_replication_slots_non_active_int)", "pgwatch_replication_slots_non_active_int", "sum");

  const pgVersion =
    pgVersionNum && pgVersionNum >= 100_000
      ? `${Math.floor(pgVersionNum / 10_000)}.${pgVersionNum % 100}`
      : "16.0";

  const topInt4Pct = lastValue(int4Series);

  const evalInput: CliffsEvaluationInput = {
    source: dialect === "v4_sql" ? "monitoring_v4" : "monitoring_v3",
    project: opts.project,
    instance_id: instanceId,
    pg_version: pgVersion,
    platform: opts.platform ?? "self_hosted",
    storage_limit_override_bytes: opts.storageLimitOverrideBytes,
    include_cone_points: opts.includeConePoints,
    settings: {
      max_connections: maxConnections ?? undefined,
      max_locks_per_transaction: maxLocksPerTx ?? undefined,
    },
    snapshots: {
      total_db_bytes: lastValue(dbSizeSeries),
      host_disk_size_bytes: hostDiskSize,
      host_disk_free_bytes: hostDiskFree,
      host_memory_total_bytes: hostMemTotal,
      host_swap_used_bytes: hostSwapUsed,
      table_bloat_bytes: tableBloat,
      index_bloat_bytes: indexBloat,
      unused_indexes_bytes: unusedIdx,
      redundant_indexes_bytes: redundantIdx,
      invalid_indexes_count: invalidIdxCount,

      largest_relation_bytes: lastValue(maxRelSeries),
      top_int4_headroom:
        topInt4Pct !== null
          ? [
              {
                schema: "monitoring",
                sequence: "max_sequence",
                table: "",
                column: "",
                col_type: "int4",
                last_value: Math.round((topInt4Pct / 100) * 2_147_483_647),
                max_value: 2_147_483_647,
                used_pct: topInt4Pct,
              },
            ]
          : undefined,

      max_xid_age: lastValue(xidSeries),
      multixact_members_bytes: lastValue(mxMembersSeries),
      total_connections: lastValue(connSeries),
      pg_wal_bytes: lastValue(walSeries),
      inactive_replication_slots: inactiveSlots,

      max_indexes_per_table: maxIdxPerTable,
      non_fastpath_rel_locks: nonFpLocks,
      subtrans_overflowed_backends: subxOverflow,
      subtrans_max_count: subxMax,
      notify_queue_usage_ratio: notifyUsage,
      max_table_attnum: maxAttnum,
      catalog_dead_tuples: catDead,
      tables_gte_500gib: bigTables,

      autovacuum_active_workers: avActive,
      autovacuum_max_workers: avMax,
      max_replay_lag_bytes: replayLagBytes,
    },
    series: {
      total_db_bytes: dbSizeSeries,
      largest_relation_bytes: maxRelSeries,
      top_int4_used_pct: int4Series,
      max_xid_age: xidSeries,
      multixact_members_bytes: mxMembersSeries,
      total_connections_daily_max: connSeries,
      pg_wal_bytes: walSeries,
    },
  };

  return evaluateCliffsAndWalls(evalInput);
}
