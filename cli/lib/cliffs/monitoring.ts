/**
 * Monitoring collector for Cliffs & Walls (`npx pgai cliffs --project <id>`).
 *
 * Speaks BOTH:
 *   - Monitoring v4 (`pgai-mon` DuckDB SQL via `kind: "sql"`, packing up to 3 leaves
 *     per statement to match `platform-all/liveSql.ts` and stay under the 96 MB reader cap)
 *   - Monitoring v3 (VictoriaMetrics PromQL via `kind: "promql_instant" | "promql_range"`)
 *
 * Pulls:
 *   - Daily `last_over_time` series for Class A monotonic walls
 *   - Daily `max_over_time` series for Class B peak-driven cliffs (never missing daytime peaks)
 *   - Live snapshots covering all 11 Walls (W1-W11) and all 14 Performance Cliffs (C1-C14)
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
import { detectCloudPlatformFromSignals } from "./catalog";
import { evaluateCliffsAndWalls, type CliffsEvaluationInput, type Int4HeadroomEntry } from "./evaluator";
import { getActiveOrgScope, orgScopeHeaders, type OrgScope } from "../org-scope";
import { resolveBaseUrls } from "../util";
import type { CliffsReport, CloudPlatform, TimeSeriesPoint } from "./types";

export interface MonitoringCliffsOptions {
  apiKey: string;
  apiBaseUrl: string;
  project?: string;
  instanceId?: string;
  orgId?: number;
  orgScope?: OrgScope;
  historyDays?: number;
  sinceTs?: number | null;
  /** Optional anchor timestamp (Unix ms) for historical/frozen snapshots; defaults to auto-anchor on frozen v4 boxes or now. */
  asOf?: number | null;
  platform?: CloudPlatform;
  storageLimitOverrideBytes?: number | null;
  includeConePoints?: boolean;
  timeoutMs?: number;
}

export interface MonitoringCliffsReport extends CliffsReport {
  /** Effective query anchor timestamp (Unix ms); equals latest recorded scrape on frozen snapshots or explicit asOf. */
  data_as_of_ms?: number;
  /** True when live scraping stopped >15m ago (auto-anchored) or explicit asOf is >15m before now. */
  is_historical_snapshot?: boolean;
  /** Human-readable note when anchored to a historical snapshot (e.g. "Historical snapshot · last scrape YYYY-MM-DD HH:MM UTC"). */
  snapshot_note?: string;
  /** Non-fatal query failure warnings when a subset of monitoring queries failed. */
  warnings?: string[];
}

const MS_PER_DAY = 86_400_000;
const MS_15M = 15 * 60_000;
const MS_1H = 3_600_000;
const MS_3H = 3 * 3_600_000;
const HISTORICAL_SNAPSHOT_THRESHOLD_MS = 15 * 60_000;
const MAX_V4_PARTS_PER_JOB = 3;
const LABEL_SEP = "||";

export function formatUtcTimestamp(ms: number): string {
  const iso = new Date(ms).toISOString();
  return `${iso.slice(0, 10)} ${iso.slice(11, 16)} UTC`;
}

/**
 * Parse an `--as-of` timestamp into Unix ms: ISO-8601 `YYYY-MM-DD[( |T)HH:MM[:SS[.fff]][Z|±HH[:]MM]]`
 * (no offset = UTC) or Unix epoch seconds/milliseconds.
 * Returns null for any other text and for a time more than 60 s in the future.
 */
export function parseAsOfTimestamp(raw: string | number): number | null {
  const MAX_DATE_MS = 8.64e15;
  const fromEpoch = (n: number): number | null => {
    if (!Number.isFinite(n) || n <= 0 || n > MAX_DATE_MS) return null;
    if (n >= 1e12) return Math.round(n);
    if (n >= 1e8) return Math.round(n * 1000);
    return null;
  };
  let ms: number | null;
  const trimmed = String(raw).trim();
  if (typeof raw === "number") {
    ms = fromEpoch(raw);
  } else if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
    ms = fromEpoch(Number(trimmed));
  } else {
    const m = /^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(Z|[+-]\d{2}:?\d{2})?)?$/i.exec(trimmed);
    if (!m) return null;
    const [, date, time = "00:00", offset = "Z"] = m;
    const parsed = Date.parse(`${date}T${time}${offset.toUpperCase().replace(/^([+-]\d{2})(\d{2})$/, "$1:$2")}`);
    ms = Number.isFinite(parsed) && parsed > 0 ? parsed : null;
  }
  return ms !== null && ms <= Date.now() + 60_000 ? ms : null;
}

async function fetchInstanceVcpus(
  apiKey: string,
  instanceId: string,
  opts?: { apiBaseUrl?: string; timeoutMs?: number; orgScope?: OrgScope },
): Promise<number | null> {
  try {
    const { apiBaseUrl } = resolveBaseUrls(opts);
    const res = await fetch(
      `${apiBaseUrl}/monitoring_instances?id=eq.${encodeURIComponent(instanceId)}&select=state`,
      {
        method: "GET",
        headers: {
          "access-token": apiKey,
          ...orgScopeHeaders(opts?.orgScope ?? getActiveOrgScope()),
        },
        signal: AbortSignal.timeout(Math.min(opts?.timeoutMs ?? 15_000, 10_000)),
      },
    );
    if (!res.ok) return null;
    const rows = (await res.json()) as Array<{ state?: { vcpus?: unknown } }>;
    const raw = Number(rows?.[0]?.state?.vcpus);
    return Number.isFinite(raw) && raw > 0 ? Math.round(raw) : null;
  } catch {
    return null;
  }
}

interface V4PartSpec {
  id: string;
  metric: string;
  fn: "last_over_time" | "max_over_time" | "sum_over_time" | "increase";
  agg: "max" | "sum" | "min";
  startMs: number;
  endMs: number;
  stepMs: number;
  windowMs: number;
  matcherSql?: string;
  /** Optional label keys to group by inside a single Parquet scan (`id||val1||val2`). */
  groupByLabels?: string[];
  /**
   * Average active sessions per bucket, as the ASH dashboards compute it: per `instance`, `fn`
   * (sum_over_time) summed over all matched series (datname, query_id, ...) and divided by the
   * `up` scrapes of that instance in the bucket; then `agg` across instances.
   */
  perScrapeAas?: boolean;
}

function sqlLit(s: string): string {
  return `'${s.replace(/'/g, "''")}'`;
}

function buildV4Leaf(spec: V4PartSpec): string {
  const m = sqlLit(spec.metric);
  const ms = spec.matcherSql ?? "CAST([] AS VARCHAR[][])";
  const macro = `prom_${spec.fn}`;
  const labelExpr = (spec.groupByLabels ?? [])
    .map((k) => `coalesce(labels[${sqlLit(k)}], '')`)
    .join(` || '||' || `);
  if (spec.perScrapeAas) {
    const args = `${spec.startMs}, ${spec.endMs}, ${spec.stepMs}, ${spec.windowMs}`;
    return (
      `SELECT ${sqlLit(spec.id + "||")} || k AS id, t, ${spec.agg}(v / n) AS value FROM (\n` +
      `  SELECT ${labelExpr} AS k, coalesce(labels['instance'], '') AS instance, t, sum(value) AS v\n` +
      `  FROM ${macro}(${m}, ${ms}, ${args})\n` +
      `  WHERE NOT isnan(value) GROUP BY ALL\n` +
      `) JOIN (\n` +
      `  SELECT coalesce(labels['instance'], '') AS instance, t, sum(value) AS n\n` +
      `  FROM ${macro}('up', [['job', '=', 'pgwatch-prometheus']], ${args})\n` +
      `  WHERE NOT isnan(value) GROUP BY ALL HAVING sum(value) > 0\n` +
      `) USING (instance, t) GROUP BY 1, t`
    );
  }
  if (labelExpr) {
    return (
      `SELECT ${sqlLit(spec.id + "||")} || ${labelExpr} AS id, t, ${spec.agg}(value) AS value FROM (\n` +
      `  SELECT labels, t, value FROM ${macro}(${m}, ${ms}, ${spec.startMs}, ${spec.endMs}, ${spec.stepMs}, ${spec.windowMs})\n` +
      `  WHERE NOT isnan(value)\n` +
      `) GROUP BY 1, t`
    );
  }
  return (
    `SELECT ${sqlLit(spec.id)} AS id, t, ${spec.agg}(value) AS value FROM (\n` +
    `  SELECT t, value FROM ${macro}(${m}, ${ms}, ${spec.startMs}, ${spec.endMs}, ${spec.stepMs}, ${spec.windowMs})\n` +
    `  WHERE NOT isnan(value)\n` +
    `) GROUP BY t`
  );
}

function parseV4TaggedResult(result: unknown): Map<string, TimeSeriesPoint[]> {
  const out = new Map<string, TimeSeriesPoint[]>();
  if (!result || typeof result !== "object") return out;
  const obj = result as { rows?: unknown[][] };
  if (!Array.isArray(obj.rows)) return out;
  for (const row of obj.rows) {
    if (!Array.isArray(row) || row.length < 3) continue;
    const id = String(row[0]);
    const ts = Number(row[1]);
    const value = Number(row[2]);
    if (!Number.isFinite(ts) || !Number.isFinite(value)) continue;
    const arr = out.get(id);
    if (arr) arr.push({ ts, value });
    else out.set(id, [{ ts, value }]);
  }
  for (const arr of out.values()) {
    arr.sort((a, b) => a.ts - b.ts);
  }
  return out;
}

function lastVal(pts: TimeSeriesPoint[] | undefined): number | null {
  return pts && pts.length > 0 ? pts[pts.length - 1].value : null;
}

function safeRatioPct(num: number | null, den: number | null): number | null {
  if (num === null || den === null || den <= 0) return null;
  return Number(((num / den) * 100).toFixed(2));
}

export async function collectMonitoringCliffsReport(
  opts: MonitoringCliffsOptions,
): Promise<MonitoringCliffsReport> {
  const instanceId =
    opts.instanceId ??
    (await resolveMonitoringInstanceId({
      apiKey: opts.apiKey,
      apiBaseUrl: opts.apiBaseUrl,
      project: opts.project ?? "",
      orgId: opts.orgId,
      orgScope: opts.orgScope,
    }));

  const dialect: MonitoringDialect = await detectMonitoringDialect(
    opts.apiKey,
    instanceId,
    { apiBaseUrl: opts.apiBaseUrl, timeoutMs: opts.timeoutMs, orgScope: opts.orgScope },
  );

  const historyDays = Math.max(1, Math.min(365, opts.historyDays ?? 30));
  const nowMs = Date.now();
  const explicitAsOfMs =
    typeof opts.asOf === "number" && Number.isFinite(opts.asOf) && opts.asOf > 0
      ? Math.round(opts.asOf)
      : null;
  let endMs = explicitAsOfMs ?? nowMs;
  let isHistoricalSnapshot =
    explicitAsOfMs !== null && nowMs - explicitAsOfMs > HISTORICAL_SNAPSHOT_THRESHOLD_MS;
  let autoAnchored = false;
  const queryOpts = { apiBaseUrl: opts.apiBaseUrl, timeoutMs: opts.timeoutMs ?? 45_000, orgScope: opts.orgScope };

  const seriesMap = new Map<string, TimeSeriesPoint[]>();
  const scalarMap = new Map<string, number | null>();
  let detectedPlatform: CloudPlatform = "self_hosted";
  let largestRelName: string | undefined;
  let maxXidDb: string | undefined;
  let topInt4Entries: Int4HeadroomEntry[] | undefined;
  let invalidIndexNames: string[] | undefined;

  let succeededQueries = 0;
  let failedQueries = 0;
  let lastQueryError: string | null = null;
  const recordSuccess = () => {
    succeededQueries += 1;
  };
  const recordFailure = (err: unknown) => {
    failedQueries += 1;
    const msg = err instanceof Error ? err.message : String(err);
    if (msg) lastQueryError = msg;
  };

  const instanceVcpusPromise = fetchInstanceVcpus(opts.apiKey, instanceId, {
    apiBaseUrl: opts.apiBaseUrl,
    timeoutMs: opts.timeoutMs,
    orgScope: opts.orgScope,
  });

  if (dialect === "v4_sql") {
    // -------------------------------------------------------------------------
    // Monitoring v4 (pgai-mon DuckDB): pack 3 leaves per SQL job!
    // -------------------------------------------------------------------------
    if (explicitAsOfMs === null) {
      // Auto-anchor frozen/historical snapshots so 15m/3h instant queries never go blank when live scraping paused.
      const lookbackMs = Math.max(historyDays, 90) * MS_PER_DAY;
      const latestScrapeSql =
        `SELECT 'latest_scrape' AS id, CAST(0 AS BIGINT) AS t, CAST(max(value) AS DOUBLE) AS value\n` +
        `FROM prom_tlast_over_time('pgwatch_db_size_size_b', CAST([] AS VARCHAR[][]), ${nowMs}, ${nowMs}, 300000, ${lookbackMs})\n` +
        `WHERE NOT isnan(value)\n` +
        `HAVING count(*) > 0`;
      try {
        const probeRes = await runMonitoringQuery(
          opts.apiKey,
          { instanceId, kind: "sql", query: latestScrapeSql },
          queryOpts,
        );
        if (probeRes.status === "done" && !probeRes.error) {
          const parsed = parseV4TaggedResult(probeRes.result);
          const rawTs = lastVal(parsed.get("latest_scrape"));
          const latestScrapeMs =
            rawTs !== null && rawTs > 0
              ? rawTs > 1e12
                ? Math.round(rawTs)
                : Math.round(rawTs * 1000)
              : null;
          if (
            latestScrapeMs !== null &&
            latestScrapeMs > 0 &&
            nowMs - latestScrapeMs > HISTORICAL_SNAPSHOT_THRESHOLD_MS
          ) {
            endMs = latestScrapeMs;
            isHistoricalSnapshot = true;
            autoAnchored = true;
          }
        }
      } catch {
        // Best-effort anchor probe; fall back to nowMs if prom_tlast_over_time is unavailable.
      }
    }

    const startMs = endMs - historyDays * MS_PER_DAY;
    const subDayBucketMs = historyDays <= 35 ? MS_1H : MS_3H;

    const rangeSpecs: V4PartSpec[] = [
      // Class A: daily last_over_time
      { id: "db_size", metric: "pgwatch_db_size_size_b", fn: "last_over_time", agg: "sum", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY },
      { id: "max_rel", metric: "pgwatch_table_size_detailed_table_main_size_b", fn: "last_over_time", agg: "max", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY, matcherSql: `[['table_name', '!=', '$other$']]` },
      { id: "xid_age_by_db", metric: "pgwatch_pg_database_wraparound_age_datfrozenxid", fn: "last_over_time", agg: "max", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY, matcherSql: `[['datname', '!=', 'server_process']]`, groupByLabels: ["datname"] },
      { id: "mx_members", metric: "pgwatch_multixact_size_members_bytes", fn: "last_over_time", agg: "max", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY },
      { id: "int4_pct", metric: "pgwatch_pg_int4_headroom_used_pct", fn: "last_over_time", agg: "max", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY },
      { id: "uuid_idx_bytes", metric: "pgwatch_pg_schema_limits_largest_uuid_index_bytes", fn: "last_over_time", agg: "max", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY },
      { id: "max_toast_tuples", metric: "pgwatch_pg_schema_limits_max_toast_reltuples", fn: "last_over_time", agg: "max", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY },
      // Class B: daily peak (max_over_time) so daytime spikes are never averaged away.
      // Connections take per-DB max_over_time per 1h (3h above 35d) bucket, sum across DBs per
      // bucket, and fold to daily peak in TS (capturing intra-bucket spikes without adding
      // cross-hour peaks across DBs). Start 1d earlier so the oldest day covers a full 24h window.
      { id: "conn_max", metric: "pgwatch_db_stats_numbackends", fn: "max_over_time", agg: "sum", startMs: startMs - MS_PER_DAY + subDayBucketMs, endMs, stepMs: subDayBucketMs, windowMs: subDayBucketMs },
      { id: "wal_max", metric: "pgwatch_pg_wal_size_bytes", fn: "max_over_time", agg: "max", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY },
      { id: "replay_lag_max", metric: "pgwatch_replication_replay_lag_b", fn: "max_over_time", agg: "max", startMs, endMs, stepMs: MS_PER_DAY, windowMs: MS_PER_DAY },
      // Wait-event AAS per 1h (3h above 35 days) bucket, folded below into a daily peak per cliff family.
      { id: "waits_peak_by_ev", metric: "pgwatch_wait_events_total", fn: "sum_over_time", agg: "max", perScrapeAas: true, startMs, endMs, stepMs: subDayBucketMs, windowMs: subDayBucketMs, matcherSql: `[['datname', '!=', 'server_process'], ['wait_event', '=~', 'LockManager|Subtrans.*|SInval.*|MultiXact.*|WALInsert|WALWrite|WALBufMapping']]`, groupByLabels: ["wait_event_type", "wait_event"] },
      // Wait-event AAS per 15m bucket over the last 3h; its peak per cliff family is the current value.
      // All events: every live scrape has a sample (the sampler's own CPU* row), so no rows = no data.
      { id: "waits", metric: "pgwatch_wait_events_total", fn: "sum_over_time", agg: "max", perScrapeAas: true, startMs: endMs - MS_3H + MS_15M, endMs, stepMs: MS_15M, windowMs: MS_15M, matcherSql: `[['datname', '!=', 'server_process']]`, groupByLabels: ["wait_event_type", "wait_event"] },
    ];

    const instantSpecs: V4PartSpec[] = [
      // Settings + cloud platform detection consolidated into 4 Parquet scans
      { id: "set_num", metric: "pgwatch_settings_numeric_value", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, matcherSql: `[['setting_name', '=~', 'server_version_num|max_connections|max_locks_per_transaction']]`, groupByLabels: ["setting_name", "node_name"] },
      { id: "set_norm", metric: "pgwatch_settings_setting_normalized", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, matcherSql: `[['setting_name', '=~', 'shared_buffers|work_mem|lock_timeout|deadlock_timeout']]`, groupByLabels: ["setting_name"] },
      { id: "cloud_info", metric: "host_instance_info", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, groupByLabels: ["engine"] },
      { id: "cloud_gucs", metric: "pgwatch_settings_configured", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, matcherSql: `[['setting_name', '=~', '(aurora_|apg_|rds[.]|cloudsql[.]|azure[.]).*']]`, groupByLabels: ["setting_name"] },
      // Real object labels for W2 (largest table) & W3 (top int4 sequences)
      { id: "top_rel_lbl", metric: "pgwatch_table_size_detailed_table_main_size_b", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, matcherSql: `[['table_name', '!=', '$other$']]`, groupByLabels: ["schema", "table_name"] },
      { id: "top_int4_lbl", metric: "pgwatch_pg_int4_headroom_used_pct", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, groupByLabels: ["schema", "sequence", "table", "column", "col_type"] },
      // Host resources (disk, IOPS, throughput, memory, vCPUs)
      { id: "host_disk_size", metric: "host_disk_size_bytes", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "host_disk_free", metric: "host_disk_free_bytes", fn: "last_over_time", agg: "min", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "host_mem_total", metric: "host_os_memory_total_bytes", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "host_cpu_count", metric: "host_cpu_cores", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "host_swap_used", metric: "host_os_swap_used_bytes", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "disk_read_iops", metric: "host_disk_read_iops", fn: "max_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "disk_write_iops", metric: "host_disk_write_iops", fn: "max_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "disk_prov_iops", metric: "host_disk_provisioned_iops", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "disk_read_bps", metric: "host_disk_read_bytes_per_second", fn: "max_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "disk_write_bps", metric: "host_disk_write_bytes_per_second", fn: "max_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "disk_prov_bps", metric: "host_disk_provisioned_throughput_bytes_per_second", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      // Bloat & indexes (Buy Runway + C14 exact invalid-index count & names)
      { id: "table_bloat", metric: "pgwatch_pg_table_bloat_extra_size", fn: "last_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "index_bloat", metric: "pgwatch_pg_btree_bloat_extra_size", fn: "last_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "unused_idx", metric: "pgwatch_unused_indexes_index_size_bytes", fn: "last_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "redundant_idx", metric: "pgwatch_redundant_indexes_index_size_bytes", fn: "last_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "invalid_idx_cnt", metric: "pgwatch_db_stats_invalid_indexes", fn: "last_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "invalid_idx_lbl", metric: "pgwatch_pg_invalid_indexes_index_size_bytes", fn: "last_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, groupByLabels: ["schema_name", "table_name", "index_name"] },
      // Cliffs & structural signals (+ W7 locks_mode fallback)
      { id: "max_idx_per_table", metric: "pgwatch_pg_fastpath_pressure_max_indexes_per_table", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "non_fp_locks", metric: "pgwatch_pg_fastpath_pressure_non_fastpath_rel_locks", fn: "max_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "total_locks", metric: "pgwatch_pg_fastpath_pressure_total_locks", fn: "max_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "locks_mode_total", metric: "pgwatch_locks_mode_count", fn: "last_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "subx_overflow", metric: "pgwatch_pg_subtrans_overflow_overflowed_backends", fn: "max_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "subx_max", metric: "pgwatch_pg_subtrans_overflow_max_subxact_count", fn: "max_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "notify_usage", metric: "pgwatch_pg_notify_queue_queue_usage_ratio", fn: "max_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "notify_waiters", metric: "pgwatch_pg_notify_queue_notify_waiters", fn: "max_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "max_attnum", metric: "pgwatch_pg_schema_limits_max_table_attnum", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "cat_dead", metric: "pgwatch_pg_schema_limits_catalog_dead_tuples", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "big_tables", metric: "pgwatch_pg_schema_limits_tables_gte_500gib", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "uuid_idx_count", metric: "pgwatch_pg_schema_limits_uuid_index_count", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      // Autovacuum, xmin, long TX, slots, temp bytes, checkpoints
      { id: "av_active", metric: "pgwatch_pg_autovacuum_workers_active_workers", fn: "max_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "av_max", metric: "pgwatch_pg_autovacuum_workers_max_workers", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "inactive_slots", metric: "pgwatch_replication_slots_non_active_int", fn: "last_over_time", agg: "sum", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "max_slot_lag", metric: "pgwatch_replication_slots_restart_lsn_lag_b", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "longest_tx_s", metric: "pgwatch_pg_stat_activity_max_tx_duration", fn: "max_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "xmin_horizon_age", metric: "pgwatch_xmin_horizon_data_horizon_age_tx", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "mxid_age", metric: "pgwatch_pg_database_wraparound_age_datminmxid", fn: "last_over_time", agg: "max", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, matcherSql: `[['datname', '!=', 'server_process']]` },
      { id: "temp_bytes_inc", metric: "pgwatch_db_stats_temp_bytes", fn: "increase", agg: "sum", startMs: endMs, endMs, stepMs: MS_15M, windowMs: MS_15M },
      { id: "ckpt_timed_inc", metric: "pgwatch_checkpointer_num_timed", fn: "increase", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      { id: "ckpt_req_inc", metric: "pgwatch_checkpointer_num_requested", fn: "increase", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
      // SLRU counters
      { id: "slru_hit", metric: "pgwatch_pg_stat_slru_blks_hit", fn: "increase", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, matcherSql: `[['name', '=~', '.*([Ss]ubtrans|[Mm]ulti[Xx]act).*']]`, groupByLabels: ["name"] },
      { id: "slru_read", metric: "pgwatch_pg_stat_slru_blks_read", fn: "increase", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H, matcherSql: `[['name', '=~', '.*([Ss]ubtrans|[Mm]ulti[Xx]act).*']]`, groupByLabels: ["name"] },
    ];

    const runChunked = async (specs: V4PartSpec[], intoSeries: boolean, minReplaceLen = 0) => {
      for (let i = 0; i < specs.length; i += MAX_V4_PARTS_PER_JOB) {
        const chunk = specs.slice(i, i + MAX_V4_PARTS_PER_JOB);
        const sql = chunk.map(buildV4Leaf).join("\nUNION ALL\n");
        try {
          const res = await runMonitoringQuery(
            opts.apiKey,
            { instanceId, kind: "sql", query: sql },
            queryOpts,
          );
          if (res.status !== "done" || res.error) {
            recordFailure(res.error ?? `Query failed (${res.status})`);
            continue;
          }
          recordSuccess();
          const parsed = parseV4TaggedResult(res.result);
          for (const spec of chunk) {
            if (spec.groupByLabels && spec.groupByLabels.length > 0) {
              const prefix = `${spec.id}${LABEL_SEP}`;
              for (const [key, pts] of parsed.entries()) {
                if (!key.startsWith(prefix)) continue;
                if (intoSeries) {
                  if (pts.length >= minReplaceLen) seriesMap.set(key, pts);
                } else {
                  scalarMap.set(key, lastVal(pts));
                }
              }
            } else {
              const pts = parsed.get(spec.id) ?? [];
              if (intoSeries) {
                if (pts.length >= minReplaceLen) seriesMap.set(spec.id, pts);
              } else {
                scalarMap.set(spec.id, lastVal(pts));
              }
            }
          }
        } catch (err) {
          recordFailure(err);
        }
      }
    };

    await runChunked(rangeSpecs, true);
    await runChunked(instantSpecs, false);

    if (succeededQueries === 0 && failedQueries > 0) {
      throw new Error(
        `Failed to query monitoring box (${failedQueries} queries failed; last error: ${lastQueryError ?? "unknown error"})`,
      );
    }

    // PG14-16 report checkpoint counters via pg_stat_bgwriter (checkpoints_timed / checkpoints_req)
    // instead of PG17+ pg_stat_checkpointer (num_timed / num_requested).
    if (
      (scalarMap.get("ckpt_timed_inc") ?? null) === null &&
      (scalarMap.get("ckpt_req_inc") ?? null) === null
    ) {
      await runChunked(
        [
          { id: "bgwriter_ckpt_timed_inc", metric: "pgwatch_bgwriter_checkpoints_timed", fn: "increase", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
          { id: "bgwriter_ckpt_req_inc", metric: "pgwatch_bgwriter_checkpoints_req", fn: "increase", agg: "sum", startMs: endMs, endMs, stepMs: MS_3H, windowMs: MS_3H },
        ],
        false,
      );
    }

    // Fold per-bucket (1h / 3h) summed per-DB connection peaks into daily peaks aligned to endMs.
    {
      const connBuckets = seriesMap.get("conn_max") ?? [];
      if (connBuckets.length > 0) {
        const byDay = new Map<number, number>();
        for (const p of connBuckets) {
          const dayTs = endMs - Math.floor((endMs - p.ts) / MS_PER_DAY) * MS_PER_DAY;
          const prev = byDay.get(dayTs);
          if (prev === undefined || p.value > prev) byDay.set(dayTs, p.value);
        }
        seriesMap.set(
          "conn_max",
          [...byDay.entries()].sort((a, b) => a[0] - b[0]).map(([ts, value]) => ({ ts, value })),
        );
      }
    }

    // Aggregate xid_age_by_db into max-per-ts series + identify real max_xid_db
    {
      const prefix = `xid_age_by_db${LABEL_SEP}`;
      const byTs = new Map<number, number>();
      let bestVal = -1;
      for (const [k, pts] of seriesMap.entries()) {
        if (!k.startsWith(prefix)) continue;
        const db = k.slice(prefix.length);
        for (const p of pts) {
          const prev = byTs.get(p.ts);
          if (prev === undefined || p.value > prev) byTs.set(p.ts, p.value);
        }
        const lv = lastVal(pts);
        if (lv !== null && lv > bestVal && db) {
          bestVal = lv;
          maxXidDb = db;
        }
      }
      if (byTs.size > 0) {
        seriesMap.set(
          "xid_age",
          [...byTs.entries()].sort((a, b) => a[0] - b[0]).map(([ts, value]) => ({ ts, value })),
        );
      }
    }

    // Fold wait-event AAS by cliff family (C1, C3, C6, C7, C13, OidGen, Lock:relation). Events of one
    // family add up per bucket. Daily series = peak bucket per day (days aligned to endMs).
    // Current value (`w_*`) = peak 15m bucket in the last 3h.
    {
      // Lock:relation, or one of these LWLock events. Names are case-sensitive, as in the SQL matcher:
      // IPC:MultixactCreation (PG17+) and IO:WALWrite are not LWLock waits.
      const family = (tp: string, ev: string): string | null => {
        if (tp === "Lock") return ev === "relation" ? "lock_rel" : null;
        if (tp !== "LWLock") return null;
        if (ev === "LockManager") return "lm";
        if (ev === "OidGen" || ev === "OidGenLock") return "oid_gen";
        if (ev.startsWith("Subtrans")) return "subtrans";
        if (ev.startsWith("SInval")) return "sinval";
        if (ev.startsWith("MultiXact")) return "mx";
        if (ev === "WALInsert" || ev === "WALWrite" || ev === "WALBufMapping") return "wal";
        return null;
      };
      const dailyKeys: Record<string, string> = { lm: "wait_lm_peak", subtrans: "wait_subtrans_peak", sinval: "wait_sinval_peak", mx: "wait_mx_peak", wal: "wait_wal_peak" };
      const currentKeys: Record<string, string> = { lm: "w_lockmanager", oid_gen: "w_oid_gen", subtrans: "w_subtrans", sinval: "w_sinval", mx: "w_multixact", wal: "w_wal_insert", lock_rel: "w_lock_rel" };
      const sums = new Map<string, Map<number, number>>(); // "<spec id>||<family>" -> bucket ts -> AAS
      for (const [k, pts] of seriesMap.entries()) {
        const [id, tp = "", ev = ""] = k.split(LABEL_SEP);
        if (id !== "waits" && id !== "waits_peak_by_ev") continue;
        const fam = family(tp, ev);
        if (!fam) continue;
        const byTs = sums.get(`${id}${LABEL_SEP}${fam}`) ?? new Map<number, number>();
        for (const p of pts) byTs.set(p.ts, (byTs.get(p.ts) ?? 0) + p.value);
        sums.set(`${id}${LABEL_SEP}${fam}`, byTs);
      }
      for (const [key, byTs] of sums.entries()) {
        const [id, fam] = key.split(LABEL_SEP);
        if (id === "waits") {
          scalarMap.set(currentKeys[fam], Number(Math.max(...byTs.values()).toFixed(3)));
        } else if (dailyKeys[fam]) {
          const byDay = new Map<number, number>();
          for (const [ts, v] of byTs.entries()) {
            const dayTs = endMs - Math.floor((endMs - ts) / MS_PER_DAY) * MS_PER_DAY;
            byDay.set(dayTs, Math.max(byDay.get(dayTs) ?? 0, v));
          }
          seriesMap.set(
            dailyKeys[fam],
            [...byDay.entries()].sort((x, y) => x[0] - y[0]).map(([ts, v]) => ({ ts, value: Number(v.toFixed(3)) })),
          );
        }
      }
    }

    // Unpack consolidated label-grouped scans into canonical scalarMap keys
    const unpackPrefixSum = (prefix: string, matchFn: (parts: string[]) => boolean): number | null => {
      let sum = 0;
      let found = false;
      for (const [k, v] of scalarMap.entries()) {
        if (!k.startsWith(prefix) || v === null) continue;
        const parts = k.slice(prefix.length).split(LABEL_SEP);
        if (matchFn(parts)) {
          sum += v;
          found = true;
        }
      }
      return found ? sum : null;
    };
    const unpackPrefixMax = (prefix: string, matchFn: (parts: string[]) => boolean): number | null => {
      let best: number | null = null;
      for (const [k, v] of scalarMap.entries()) {
        if (!k.startsWith(prefix) || v === null) continue;
        const parts = k.slice(prefix.length).split(LABEL_SEP);
        if (matchFn(parts)) {
          best = best === null ? v : Math.max(best, v);
        }
      }
      return best;
    };

    const setNumPrefix = `set_num${LABEL_SEP}`;
    const setNormPrefix = `set_norm${LABEL_SEP}`;
    const nodeHints: string[] = [];
    for (const [k] of scalarMap.entries()) {
      if (k.startsWith(setNumPrefix)) {
        const [, nodeName] = k.slice(setNumPrefix.length).split(LABEL_SEP);
        if (nodeName) nodeHints.push(nodeName);
      }
    }
    scalarMap.set("pg_version_num", unpackPrefixMax(setNumPrefix, ([s]) => s === "server_version_num"));
    scalarMap.set("max_connections", unpackPrefixMax(setNumPrefix, ([s]) => s === "max_connections"));
    scalarMap.set("max_locks_per_tx", unpackPrefixMax(setNumPrefix, ([s]) => s === "max_locks_per_transaction"));
    scalarMap.set("shared_buffers", unpackPrefixMax(setNormPrefix, ([s]) => s === "shared_buffers"));
    scalarMap.set("work_mem", unpackPrefixMax(setNormPrefix, ([s]) => s === "work_mem"));
    scalarMap.set("lock_timeout_s", unpackPrefixMax(setNormPrefix, ([s]) => s === "lock_timeout"));
    scalarMap.set("deadlock_timeout_s", unpackPrefixMax(setNormPrefix, ([s]) => s === "deadlock_timeout"));

    // Auto-detect cloud platform from host_instance_info + provider GUCs + node_name hints
    const instanceEngines: string[] = [];
    const cloudSettingNames: string[] = [];
    for (const [k] of scalarMap.entries()) {
      if (k.startsWith(`cloud_info${LABEL_SEP}`)) {
        const eng = k.slice(`cloud_info${LABEL_SEP}`.length);
        if (eng) instanceEngines.push(eng);
      } else if (k.startsWith(`cloud_gucs${LABEL_SEP}`)) {
        const name = k.slice(`cloud_gucs${LABEL_SEP}`.length);
        if (name) cloudSettingNames.push(name);
      }
    }
    detectedPlatform = detectCloudPlatformFromSignals({
      instanceEngines,
      settingNames: cloudSettingNames,
      hostHints: [opts.project, ...nodeHints],
    });

    // Real W2 largest relation name (schema.table_name)
    {
      const prefix = `top_rel_lbl${LABEL_SEP}`;
      let bestBytes = -1;
      for (const [k, v] of scalarMap.entries()) {
        if (!k.startsWith(prefix) || v === null) continue;
        const [schema, tbl] = k.slice(prefix.length).split(LABEL_SEP);
        if (!tbl || tbl === "$other$") continue;
        if (v > bestBytes) {
          bestBytes = v;
          largestRelName = schema ? `${schema}.${tbl}` : tbl;
        }
      }
    }

    // Real W3 top int4 sequence/table entries
    {
      const prefix = `top_int4_lbl${LABEL_SEP}`;
      const rows: Int4HeadroomEntry[] = [];
      for (const [k, v] of scalarMap.entries()) {
        if (!k.startsWith(prefix) || v === null) continue;
        const [schema, sequence, table, column, colType] = k.slice(prefix.length).split(LABEL_SEP);
        if (!sequence) continue;
        const maxVal = colType === "int2" || colType === "smallint" ? 32_767 : 2_147_483_647;
        rows.push({
          schema: schema || "public",
          sequence,
          table: table || "",
          column: column || "",
          col_type: colType || "int4",
          last_value: Math.round((v / 100) * maxVal),
          max_value: maxVal,
          used_pct: Number(v.toFixed(2)),
        });
      }
      if (rows.length > 0) {
        rows.sort((a, b) => b.used_pct - a.used_pct);
        topInt4Entries = rows.slice(0, 5);
      }
    }

    // Real C14 invalid index total bytes & names (excluding '$other$' sentinel)
    {
      const prefix = `invalid_idx_lbl${LABEL_SEP}`;
      let totalInvBytes = 0;
      let foundInv = false;
      const named: Array<{ name: string; bytes: number }> = [];
      for (const [k, v] of scalarMap.entries()) {
        if (!k.startsWith(prefix) || v === null) continue;
        totalInvBytes += v;
        foundInv = true;
        const [schema, , idx] = k.slice(prefix.length).split(LABEL_SEP);
        if (idx && idx !== "$other$" && schema !== "$other$") {
          named.push({ name: schema ? `${schema}.${idx}` : idx, bytes: v });
        }
      }
      if (foundInv) scalarMap.set("invalid_idx_bytes", totalInvBytes);
      if (named.length > 0) {
        named.sort((a, b) => b.bytes - a.bytes);
        invalidIndexNames = named.slice(0, 10).map((n) => n.name);
      }
    }

    scalarMap.set("subtrans_hit", unpackPrefixSum(`slru_hit${LABEL_SEP}`, ([n]) => /subtrans/i.test(n ?? "")));
    scalarMap.set("subtrans_read", unpackPrefixSum(`slru_read${LABEL_SEP}`, ([n]) => /subtrans/i.test(n ?? "")));
    scalarMap.set("mx_slru_hit", unpackPrefixSum(`slru_hit${LABEL_SEP}`, ([n]) => /multixact/i.test(n ?? "")));
    scalarMap.set("mx_slru_read", unpackPrefixSum(`slru_read${LABEL_SEP}`, ([n]) => /multixact/i.test(n ?? "")));


    // Fast-burn hourly fallback on newly monitored clusters (<3d WAL or <7d XID/MultiXact).
    // Uses minReplaceLen = 4 so a sparse/failed hourly query never wipes an existing daily series.
    const fastStartMs = endMs - 48 * MS_1H;
    const fastSpecs: V4PartSpec[] = [];
    const walDaily = seriesMap.get("wal_max") ?? [];
    if (walDaily.length > 0 && walDaily.length < 4) {
      fastSpecs.push({ id: "wal_max", metric: "pgwatch_pg_wal_size_bytes", fn: "max_over_time", agg: "max", startMs: fastStartMs, endMs, stepMs: MS_1H, windowMs: MS_1H });
    }
    const xidDaily = seriesMap.get("xid_age") ?? [];
    if (xidDaily.length > 0 && xidDaily.length < 8) {
      fastSpecs.push({ id: "xid_age", metric: "pgwatch_pg_database_wraparound_age_datfrozenxid", fn: "last_over_time", agg: "max", startMs: fastStartMs, endMs, stepMs: MS_1H, windowMs: MS_1H });
    }
    const mxDaily = seriesMap.get("mx_members") ?? [];
    if (mxDaily.length > 0 && mxDaily.length < 8) {
      fastSpecs.push({ id: "mx_members", metric: "pgwatch_multixact_size_members_bytes", fn: "last_over_time", agg: "max", startMs: fastStartMs, endMs, stepMs: MS_1H, windowMs: MS_1H });
    }
    if (fastSpecs.length > 0) {
      await runChunked(fastSpecs, true, 4);
    }
  } else {
    // -------------------------------------------------------------------------
    // Legacy Monitoring v3 (VictoriaMetrics PromQL)
    // -------------------------------------------------------------------------
    const startMs = endMs - historyDays * MS_PER_DAY;
    const startIso = new Date(startMs).toISOString();
    const endIso = new Date(endMs).toISOString();

    const fetchPromRange = async (id: string, promql: string, agg: "max" | "sum" = "max") => {
      try {
        const res = await runMonitoringQuery(
          opts.apiKey,
          { instanceId, kind: "promql_range", query: promql, start: startIso, end: endIso, stepS: 86_400 },
          queryOpts,
        );
        if (res.status !== "done" || res.error) {
          recordFailure(res.error ?? `Query failed (${res.status})`);
          seriesMap.set(id, []);
          return;
        }
        recordSuccess();
        seriesMap.set(id, extractPromSeries(res.result as PromQLPayload | null, agg));
      } catch (err) {
        recordFailure(err);
        seriesMap.set(id, []);
      }
    };
    const fetchPromScalar = async (id: string, promql: string, agg: "max" | "sum" = "max") => {
      try {
        const res = await runMonitoringQuery(
          opts.apiKey,
          {
            instanceId,
            kind: "promql_instant",
            query: promql,
            ...(explicitAsOfMs !== null ? { at: endIso } : {}),
          },
          queryOpts,
        );
        if (res.status !== "done" || res.error) {
          recordFailure(res.error ?? `Query failed (${res.status})`);
          scalarMap.set(id, null);
          return;
        }
        recordSuccess();
        scalarMap.set(id, extractPromScalar(res.result as PromQLPayload | null, agg));
      } catch (err) {
        recordFailure(err);
        scalarMap.set(id, null);
      }
    };

    await fetchPromRange("db_size", "sum(last_over_time(pgwatch_db_size_size_b[1d]))", "sum");
    await fetchPromRange("max_rel", 'max(last_over_time(pgwatch_table_size_detailed_table_main_size_b{table_name!="$other$"}[1d]))', "max");
    await fetchPromRange("xid_age", "max(last_over_time(pgwatch_pg_database_wraparound_age_datfrozenxid[1d]))", "max");
    await fetchPromRange("mx_members", "max(last_over_time(pgwatch_multixact_size_members_bytes[1d]))", "max");
    await fetchPromRange("int4_pct", "max(last_over_time(pgwatch_pg_int4_headroom_used_pct[1d]))", "max");
    await fetchPromRange("uuid_idx_bytes", "max(last_over_time(pgwatch_pg_schema_limits_largest_uuid_index_bytes[1d]))", "max");
    await fetchPromRange("max_toast_tuples", "max(last_over_time(pgwatch_pg_schema_limits_max_toast_reltuples[1d]))", "max");
    await fetchPromRange("conn_max", "max_over_time((sum(max_over_time(pgwatch_db_stats_numbackends[1h])))[1d:1h])", "max");
    await fetchPromRange("wal_max", "max(max_over_time(pgwatch_pg_wal_size_bytes[1d]))", "max");
    await fetchPromRange("replay_lag_max", "max(max_over_time(pgwatch_replication_replay_lag_b[1d]))", "max");

    await fetchPromScalar("pg_version_num", 'max(pgwatch_settings_numeric_value{setting_name="server_version_num"})');
    await fetchPromScalar("max_connections", 'max(pgwatch_settings_numeric_value{setting_name="max_connections"})');
    await fetchPromScalar("max_locks_per_tx", 'max(pgwatch_settings_numeric_value{setting_name="max_locks_per_transaction"})');
    await fetchPromScalar("shared_buffers", 'max(pgwatch_settings_setting_normalized{setting_name="shared_buffers"})');
    await fetchPromScalar("work_mem", 'max(pgwatch_settings_setting_normalized{setting_name="work_mem"})');
    await fetchPromScalar("lock_timeout_s", 'max(pgwatch_settings_setting_normalized{setting_name="lock_timeout"})');
    await fetchPromScalar("deadlock_timeout_s", 'max(pgwatch_settings_setting_normalized{setting_name="deadlock_timeout"})');
    await fetchPromScalar("host_disk_size", "max(host_disk_size_bytes)");
    await fetchPromScalar("host_disk_free", "min(host_disk_free_bytes)");
    await fetchPromScalar("host_mem_total", "max(host_os_memory_total_bytes)");
    await fetchPromScalar("host_cpu_count", "max(host_cpu_cores)");
    await fetchPromScalar("table_bloat", "sum(pgwatch_pg_table_bloat_extra_size)", "sum");
    await fetchPromScalar("index_bloat", "sum(pgwatch_pg_btree_bloat_extra_size)", "sum");
    await fetchPromScalar("unused_idx", "sum(pgwatch_unused_indexes_index_size_bytes)", "sum");
    await fetchPromScalar("redundant_idx", "sum(pgwatch_redundant_indexes_index_size_bytes)", "sum");
    await fetchPromScalar("av_active", "max(pgwatch_pg_autovacuum_workers_active_workers)");
    await fetchPromScalar("av_max", "max(pgwatch_pg_autovacuum_workers_max_workers)");
    await fetchPromScalar("inactive_slots", "sum(pgwatch_replication_slots_non_active_int)", "sum");
    await fetchPromScalar("invalid_idx_cnt", "sum(pgwatch_db_stats_invalid_indexes)", "sum");
    await fetchPromScalar("locks_mode_total", "sum(pgwatch_locks_mode_count)", "sum");
    await fetchPromScalar("mxid_age", 'max(last_over_time(pgwatch_pg_database_wraparound_age_datminmxid{datname!="server_process"}[3h]))');
    await fetchPromScalar("ckpt_timed_inc", "sum(increase(pgwatch_checkpointer_num_timed[3h]))", "sum");
    await fetchPromScalar("ckpt_req_inc", "sum(increase(pgwatch_checkpointer_num_requested[3h]))", "sum");
    if (
      succeededQueries > 0 &&
      (scalarMap.get("ckpt_timed_inc") ?? null) === null &&
      (scalarMap.get("ckpt_req_inc") ?? null) === null
    ) {
      await fetchPromScalar("bgwriter_ckpt_timed_inc", "sum(increase(pgwatch_bgwriter_checkpoints_timed[3h]))", "sum");
      await fetchPromScalar("bgwriter_ckpt_req_inc", "sum(increase(pgwatch_bgwriter_checkpoints_req[3h]))", "sum");
    }
  }

  if (succeededQueries === 0 && failedQueries > 0) {
    throw new Error(
      `Failed to query monitoring box (${failedQueries} queries failed; last error: ${lastQueryError ?? "unknown error"})`,
    );
  }

  const warnings: string[] = [];
  if (failedQueries > 0) {
    warnings.push(
      `Partial monitoring query failure: ${failedQueries} of ${succeededQueries + failedQueries} queries failed (last error: ${lastQueryError ?? "unknown error"}). Some items may show UNKNOWN.`,
    );
  }

  const g = (id: string): number | null => scalarMap.get(id) ?? null;
  const s = (id: string): TimeSeriesPoint[] => seriesMap.get(id) ?? [];

  const pgVersionNum = g("pg_version_num");
  const pgVersion =
    pgVersionNum && pgVersionNum >= 100_000
      ? `${Math.floor(pgVersionNum / 10_000)}.${pgVersionNum % 100}`
      : "16.0";

  // Derived ratios
  const totalIops =
    g("disk_read_iops") !== null || g("disk_write_iops") !== null
      ? (g("disk_read_iops") ?? 0) + (g("disk_write_iops") ?? 0)
      : null;
  const totalBps =
    g("disk_read_bps") !== null || g("disk_write_bps") !== null
      ? (g("disk_read_bps") ?? 0) + (g("disk_write_bps") ?? 0)
      : null;

  const slruRatio = (hit: number | null, read: number | null): number | null => {
    if (hit === null && read === null) return null;
    const h = hit ?? 0;
    const r = read ?? 0;
    if (r < 100) return 100;
    return h + r > 0 ? (100 * h) / (h + r) : 100;
  };

  // The 3h wait-event query returned samples: it succeeded and pgwatch scraped this node (v4 only).
  const hasRecentWaitSamples = [...seriesMap.keys()].some((k) => k.startsWith(`waits${LABEL_SEP}`));
  // Peak 15m wait-event AAS in the last 3h; 0 when the 3h samples have no such waits;
  // the latest daily peak within 2d when scraping paused.
  const waitAas = (peak: number | null, fallbackSeries?: TimeSeriesPoint[]): number | null => {
    if (peak !== null) return peak;
    if (hasRecentWaitSamples) return 0;
    if (fallbackSeries && fallbackSeries.length > 0) {
      const latest = fallbackSeries[fallbackSeries.length - 1];
      if (endMs - latest.ts <= 2 * MS_PER_DAY) return latest.value;
    }
    return null;
  };

  const hasCheckpointer = g("ckpt_timed_inc") !== null || g("ckpt_req_inc") !== null;
  const ckptTimed = hasCheckpointer ? g("ckpt_timed_inc") : g("bgwriter_ckpt_timed_inc");
  const ckptReq = hasCheckpointer ? g("ckpt_req_inc") : g("bgwriter_ckpt_req_inc");
  const ckptReqRatio =
    ckptTimed !== null || ckptReq !== null
      ? (ckptTimed ?? 0) + (ckptReq ?? 0) > 0
        ? (ckptReq ?? 0) / ((ckptTimed ?? 0) + (ckptReq ?? 0))
        : 0
      : null;

  const topInt4Pct = lastVal(s("int4_pct"));
  const invBytes = g("invalid_idx_bytes");
  const invCount = g("invalid_idx_cnt");
  const totalLocks = g("total_locks") ?? g("locks_mode_total");

  const instanceVcpus = await instanceVcpusPromise;
  const resolvedVcpus =
    g("host_cpu_count") !== null && g("host_cpu_count")! > 0
      ? Math.round(g("host_cpu_count")!)
      : instanceVcpus ?? undefined;

  const evalInput: CliffsEvaluationInput = {
    source: dialect === "v4_sql" ? "monitoring_v4" : "monitoring_v3",
    project: opts.project,
    instance_id: instanceId,
    pg_version: pgVersion,
    platform: opts.platform ?? detectedPlatform,
    storage_limit_override_bytes: opts.storageLimitOverrideBytes,
    since_ts: opts.sinceTs ?? null,
    include_cone_points: opts.includeConePoints,
    settings: {
      max_connections: g("max_connections") ?? undefined,
      max_locks_per_transaction: g("max_locks_per_tx") ?? undefined,
      shared_buffers_bytes: g("shared_buffers") ?? undefined,
      work_mem_bytes: g("work_mem") ?? undefined,
      lock_timeout_ms: g("lock_timeout_s") !== null ? Math.round(g("lock_timeout_s")! * 1000) : undefined,
      deadlock_timeout_ms: g("deadlock_timeout_s") !== null ? Math.round(g("deadlock_timeout_s")! * 1000) : undefined,
      vcpus: resolvedVcpus,
    },
    snapshots: {
      total_db_bytes: lastVal(s("db_size")),
      host_disk_size_bytes: g("host_disk_size"),
      host_disk_free_bytes: g("host_disk_free"),
      host_memory_total_bytes: g("host_mem_total"),
      host_swap_used_bytes: g("host_swap_used"),
      table_bloat_bytes: g("table_bloat"),
      index_bloat_bytes: g("index_bloat"),
      unused_indexes_bytes: g("unused_idx"),
      redundant_indexes_bytes: g("redundant_idx"),
      invalid_indexes_count: invCount !== null ? Math.round(invCount) : invBytes !== null ? (invBytes > 0 ? 1 : 0) : null,
      invalid_indexes_bytes: invBytes,
      invalid_index_names: invalidIndexNames,

      largest_relation_bytes: lastVal(s("max_rel")),
      largest_relation_name: largestRelName,
      uuid_index_count: g("uuid_idx_count"),
      largest_uuid_index_bytes: lastVal(s("uuid_idx_bytes")),

      top_int4_headroom:
        topInt4Entries ??
        (topInt4Pct !== null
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
          : undefined),

      max_xid_age: lastVal(s("xid_age")),
      max_xid_db: maxXidDb,
      max_mxid_age: g("mxid_age"),
      multixact_members_bytes: lastVal(s("mx_members")),
      xmin_horizon_age_tx: g("xmin_horizon_age"),

      total_connections: lastVal(s("conn_max")),
      longest_tx_seconds: g("longest_tx_s"),
      total_locks: totalLocks,
      non_fastpath_rel_locks: g("non_fp_locks"),
      max_indexes_per_table: g("max_idx_per_table"),

      pg_wal_bytes: lastVal(s("wal_max")),
      inactive_replication_slots: g("inactive_slots"),
      max_slot_wal_lag_bytes: g("max_slot_lag"),

      max_table_attnum: g("max_attnum"),
      catalog_dead_tuples: g("cat_dead"),
      max_toast_reltuples: lastVal(s("max_toast_tuples")),
      wait_oid_gen_aas: waitAas(g("w_oid_gen")),
      tables_gte_500gib: g("big_tables"),

      wait_lockmanager_aas: waitAas(g("w_lockmanager"), s("wait_lm_peak")),
      wait_subtrans_aas: waitAas(g("w_subtrans"), s("wait_subtrans_peak")),
      wait_sinval_aas: waitAas(g("w_sinval"), s("wait_sinval_peak")),
      wait_multixact_slru_aas: waitAas(g("w_multixact"), s("wait_mx_peak")),
      wait_wal_insert_aas: waitAas(g("w_wal_insert"), s("wait_wal_peak")),
      wait_lock_relation_aas: waitAas(g("w_lock_rel")),

      subtrans_overflowed_backends: g("subx_overflow"),
      subtrans_max_count: g("subx_max"),
      subtrans_slru_hit_ratio: slruRatio(g("subtrans_hit"), g("subtrans_read")),
      multixact_slru_hit_ratio: slruRatio(g("mx_slru_hit"), g("mx_slru_read")),

      notify_queue_usage_ratio: g("notify_usage"),
      notify_waiters: g("notify_waiters"),

      temp_bytes_per_sec: g("temp_bytes_inc") !== null ? g("temp_bytes_inc")! / 900 : null,
      disk_iops_utilization_pct: safeRatioPct(totalIops, g("disk_prov_iops")),
      disk_throughput_utilization_pct: safeRatioPct(totalBps, g("disk_prov_bps")),

      max_replay_lag_bytes: lastVal(s("replay_lag_max")),
      autovacuum_active_workers: g("av_active"),
      autovacuum_max_workers: g("av_max"),
      checkpoint_requested_ratio: ckptReqRatio,
    },
    series: {
      total_db_bytes: s("db_size"),
      largest_relation_bytes: s("max_rel"),
      top_int4_used_pct: s("int4_pct"),
      max_xid_age: s("xid_age"),
      multixact_members_bytes: s("mx_members"),
      max_toast_reltuples: s("max_toast_tuples"),
      total_connections_daily_max: s("conn_max"),
      pg_wal_bytes: s("wal_max"),
      largest_uuid_index_bytes: s("uuid_idx_bytes"),
      max_replay_lag_bytes_daily_max: s("replay_lag_max"),
      wait_lockmanager_aas_daily_peak: s("wait_lm_peak"),
      wait_subtrans_aas_daily_peak: s("wait_subtrans_peak"),
      wait_sinval_aas_daily_peak: s("wait_sinval_peak"),
      wait_multixact_slru_aas_daily_peak: s("wait_mx_peak"),
      wait_wal_insert_aas_daily_peak: s("wait_wal_peak"),
    },
  };

  const report: MonitoringCliffsReport = evaluateCliffsAndWalls(evalInput);
  report.data_as_of_ms = endMs;
  if (isHistoricalSnapshot) {
    report.is_historical_snapshot = true;
    report.snapshot_note = autoAnchored
      ? `Historical snapshot · last scrape ${formatUtcTimestamp(endMs)}`
      : `Historical snapshot · as of ${formatUtcTimestamp(endMs)}`;
  }
  if (warnings.length > 0) {
    report.warnings = warnings;
  }
  return report;
}
