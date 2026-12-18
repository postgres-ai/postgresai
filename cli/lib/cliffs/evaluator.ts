/**
 * Pure, deterministic evaluator for PostgresAI Cliffs & Walls v2.
 *
 * Accepts normalized metric snapshots + optional time-series from any collector
 * (monitoring v4 DuckDB, monitoring v3 VictoriaMetrics, or direct Postgres)
 * and emits the canonical CliffsReport.
 */

import {
  CATALOG,
  GIB,
  MAX_COLUMNS_PER_TABLE,
  MULTIXACT_MEMBERS_MAX_BYTES,
  RELATION_MAX_BYTES,
  SUBTRANS_CACHE_LIMIT,
  TOAST_OID_MAX,
  XID_STOP_LIMIT,
  getFastPathSlots,
  getPlatformStorageLimitBytes,
  getXidWarnRemaining,
  parsePgMajor,
} from "./catalog";
import { forecastTimeToLimit, isCalendarCapped, simulateReclaimRunwayDays } from "./forecast";
import type {
  CliffAssessmentItem,
  CliffsReport,
  CloudPlatform,
  ForecastResult,
  ItemStatus,
  PrecursorSignal,
  ReclaimOption,
  ReclaimSimulation,
  TimeSeriesPoint,
} from "./types";

export interface Int4HeadroomEntry {
  schema: string;
  sequence: string;
  table: string;
  column: string;
  col_type: string;
  last_value: number;
  max_value: number;
  used_pct: number;
}

export interface CliffsEvaluationInput {
  source: "monitoring_v4" | "monitoring_v3" | "direct_postgres";
  project?: string;
  instance_id?: string;
  database?: string;
  pg_version: string;
  platform: CloudPlatform;
  /** Optional explicit storage ceiling override in bytes */
  storage_limit_override_bytes?: number | null;
  /** Optional manual baseline override (Unix ms) — ignores samples before this timestamp */
  since_ts?: number | null;
  include_cone_points?: boolean;

  // Settings (bytes / counts / ms)
  settings: {
    max_connections?: number;
    reserved_connections?: number;
    superuser_reserved_connections?: number;
    max_locks_per_transaction?: number;
    max_prepared_transactions?: number;
    shared_buffers_bytes?: number;
    work_mem_bytes?: number;
    autovacuum_freeze_max_age?: number;
    autovacuum_multixact_freeze_max_age?: number;
    vacuum_failsafe_age?: number;
    vacuum_multixact_failsafe_age?: number;
    lock_timeout_ms?: number;
    deadlock_timeout_ms?: number;
    /** Bytes cap for replication-slot WAL retention (`-1` = unlimited, `0` = immediate invalidation, omitted = unknown). */
    max_slot_wal_keep_size_bytes?: number;
    /** Instance vCPU count — used as AAS saturation boundary for wait-event cliffs */
    vcpus?: number;
  };

  // Current snapshots
  snapshots: {
    total_db_bytes?: number | null;
    host_disk_size_bytes?: number | null;
    host_disk_free_bytes?: number | null;
    host_memory_total_bytes?: number | null;
    host_memory_available_bytes?: number | null;
    host_swap_used_bytes?: number | null;
    table_bloat_bytes?: number | null;
    index_bloat_bytes?: number | null;
    unused_indexes_bytes?: number | null;
    redundant_indexes_bytes?: number | null;
    invalid_indexes_count?: number | null;
    invalid_indexes_bytes?: number | null;
    invalid_index_names?: string[] | null;

    largest_relation_bytes?: number | null;
    largest_relation_name?: string | null;
    uuid_index_count?: number | null;
    largest_uuid_index_bytes?: number | null;
    largest_uuid_index_name?: string | null;

    top_int4_headroom?: Int4HeadroomEntry[];

    max_xid_age?: number | null;
    max_xid_db?: string | null;
    max_mxid_age?: number | null;
    multixact_members_bytes?: number | null;
    multixact_offsets_bytes?: number | null;
    xmin_horizon_age_tx?: number | null;
    xmin_blocker_summary?: string | null;

    active_connections?: number | null;
    total_connections?: number | null;
    idle_in_tx_connections?: number | null;
    longest_tx_seconds?: number | null;

    total_locks?: number | null;
    non_fastpath_rel_locks?: number | null;
    max_indexes_per_table?: number | null;
    tables_gte_14_indexes?: number | null;
    tables_gte_50_indexes?: number | null;
    max_partitions_per_table?: number | null;

    pg_wal_bytes?: number | null;
    inactive_replication_slots?: number | null;
    max_slot_wal_lag_bytes?: number | null;
    archive_wal_files_behind?: number | null;

    max_table_attnum?: number | null;
    tables_gte_800_cols?: number | null;
    catalog_dead_tuples?: number | null;
    max_toast_size_bytes?: number | null;
    max_toast_reltuples?: number | null;
    wait_oid_gen_aas?: number | null;
    tables_gte_500gib?: number | null;

    // Wait events / SLRU / I/O / Replication / Autovacuum
    wait_lockmanager_aas?: number | null;
    wait_subtrans_aas?: number | null;
    wait_sinval_aas?: number | null;
    wait_multixact_slru_aas?: number | null;
    wait_notify_aas?: number | null;
    wait_wal_insert_aas?: number | null;
    wait_lock_relation_aas?: number | null;

    subtrans_overflowed_backends?: number | null;
    subtrans_max_count?: number | null;
    subtrans_slru_hit_ratio?: number | null;
    multixact_slru_hit_ratio?: number | null;

    notify_queue_usage_ratio?: number | null;
    notify_waiters?: number | null;

    temp_bytes_per_sec?: number | null;
    disk_iops_utilization_pct?: number | null;
    disk_throughput_utilization_pct?: number | null;
    disk_read_latency_ms?: number | null;
    disk_write_latency_ms?: number | null;

    max_replay_lag_bytes?: number | null;
    max_replay_lag_seconds?: number | null;

    autovacuum_active_workers?: number | null;
    autovacuum_max_workers?: number | null;
    autovacuum_blocked_count?: number | null;
    autovacuum_blocked_max_wait_sec?: number | null;
    autovacuum_max_overdue_factor?: number | null;
    aggressive_autovacuum_7d_hours?: number | null;
    aggressive_autovacuum_max_run_hours?: number | null;
    aggressive_autovacuum_phase3_share?: number | null;
    aggressive_autovacuum_active_hours?: number | null;

    autovacuum_ddl_blocked_active_ms?: number | null;
    autovacuum_ddl_blocked_active_mode?: string | null;
    autovacuum_ddl_blocked_max_7d_ms?: number | null;

    client_backend_evictions_rate?: number | null;
    bgwriter_maxwritten_clean_rate?: number | null;
    checkpoint_requested_ratio?: number | null;
  };

  // Optional time-series (for Class A/B forecasting when running against v4/v3 monitoring)
  series?: {
    total_db_bytes?: TimeSeriesPoint[];
    largest_relation_bytes?: TimeSeriesPoint[];
    top_int4_used_pct?: TimeSeriesPoint[];
    max_xid_age?: TimeSeriesPoint[];
    multixact_members_bytes?: TimeSeriesPoint[];
    max_toast_reltuples?: TimeSeriesPoint[];
    total_connections_daily_max?: TimeSeriesPoint[];
    pg_wal_bytes?: TimeSeriesPoint[];
    largest_uuid_index_bytes?: TimeSeriesPoint[];
    temp_bytes_per_sec_daily_max?: TimeSeriesPoint[];
    disk_iops_utilization_pct_daily_max?: TimeSeriesPoint[];
    max_replay_lag_bytes_daily_max?: TimeSeriesPoint[];
    autovacuum_workers_pct_daily_max?: TimeSeriesPoint[];
    wait_lockmanager_aas_daily_peak?: TimeSeriesPoint[];
    wait_subtrans_aas_daily_peak?: TimeSeriesPoint[];
    wait_sinval_aas_daily_peak?: TimeSeriesPoint[];
    wait_multixact_slru_aas_daily_peak?: TimeSeriesPoint[];
    wait_wal_insert_aas_daily_peak?: TimeSeriesPoint[];
  };
}

const STATUS_RANK: Record<ItemStatus, number> = {
  firing: 0,
  critical: 1,
  armed: 2,
  warning: 3,
  watch: 4,
  safe: 5,
  unknown: 6,
};

function pct(current: number | null | undefined, limit: number | null | undefined): number | null {
  if (current === null || current === undefined || limit === null || limit === undefined || limit <= 0) {
    return null;
  }
  return Number(((current / limit) * 100).toFixed(2));
}

export const SHARE_UPDATE_EXCLUSIVE_CONFLICTS = new Set([
  "AccessExclusiveLock",
  "ShareUpdateExclusiveLock",
  "ShareLock",
  "ShareRowExclusiveLock",
  "ExclusiveLock",
]);

function formatWaitDurationMs(ms: number): string {
  const mins = ms / 60_000;
  if (mins >= 120) {
    return `${(ms / 3_600_000).toFixed(1)}h`;
  }
  return `${Math.round(mins)}m`;
}

export function isRunwaySuppressedByCap(forecast: ForecastResult | null | undefined): boolean {
  if (!forecast?.calendar_capped) return false;
  if (forecast.days_to_limit_p50 === null || forecast.days_to_limit_p50 === undefined) return true;
  if (forecast.horizon_cap_days === null || forecast.horizon_cap_days === undefined) return true;
  return isCalendarCapped(forecast.days_to_limit_p50, forecast.horizon_cap_days);
}

function statusFromRunwayAndPct(
  utilPct: number | null,
  forecast: ForecastResult | null,
  warnPct = 70,
  critPct = 85,
): ItemStatus {
  if (utilPct === null) return "unknown";
  // Block runway status escalation when calendar_capped exceeds both H_cap and the 120d imminent window.
  // Imminent breaches (p50 <= 120d, e.g. rapid W9 WAL burn) always keep status escalation.
  // Likewise ignore p10 early alarms when p10_suppressed is true, on provisional ("early") windows,
  // or when median runway reaches the 10-year cap (3650d).
  const suppressedByCap = isRunwaySuppressedByCap(forecast);
  const p50 = !suppressedByCap ? (forecast?.days_to_limit_p50 ?? null) : null;
  const p50Bounded = p50 !== null && p50 < 3650;
  const trustP10 =
    !suppressedByCap &&
    !forecast?.p10_suppressed &&
    p50Bounded &&
    (forecast?.data_quality === "medium" || forecast?.data_quality === "high");
  const p10 = trustP10 ? (forecast?.days_to_limit_p10 ?? null) : null;
  if (utilPct >= 98 || (p50 !== null && p50 <= 7)) return "firing";
  if (utilPct >= critPct || (p10 !== null && p10 <= 30) || (p50 !== null && p50 <= 45)) return "critical";
  if (utilPct >= warnPct || (p10 !== null && p10 <= 90) || (p50 !== null && p50 <= 120)) return "warning";
  if (utilPct >= warnPct * 0.7 || (p50 !== null && p50 <= 240)) return "watch";
  return "safe";
}

function formatGiB(bytes: number): string {
  if (bytes >= 1024 ** 4) return `${(bytes / 1024 ** 4).toFixed(2)} TiB`;
  if (bytes >= GIB) return `${(bytes / GIB).toFixed(1)} GiB`;
  return `${(bytes / (1024 ** 2)).toFixed(1)} MiB`;
}

export function evaluateCliffsAndWalls(input: CliffsEvaluationInput): CliffsReport {
  const pgMajor = parsePgMajor(input.pg_version);
  const s = input.snapshots;
  const cfg = input.settings;
  const ts = input.series ?? {};
  const includeCone = Boolean(input.include_cone_points);
  const sinceTs = input.since_ts ?? null;
  const rawItems: Array<Omit<CliffAssessmentItem, "soft_limit_value"> & { soft_limit_value?: number | null }> = [];
  const items = rawItems as CliffAssessmentItem[];

  const maxLocksPerTx = cfg.max_locks_per_transaction ?? 64;
  const fastPathSlots = getFastPathSlots(pgMajor, maxLocksPerTx);

  // Track max history days across any supplied series
  let maxHistoryDays = 0;
  for (const arr of Object.values(ts)) {
    if (arr && arr.length >= 2) {
      const span = Math.round((arr[arr.length - 1].ts - arr[0].ts) / 86_400_000);
      if (span > maxHistoryDays) maxHistoryDays = span;
    }
  }

  const vcpus = typeof cfg.vcpus === "number" && Number.isFinite(cfg.vcpus) && cfg.vcpus > 0 ? cfg.vcpus : null;

  const buildWaitAasForecast = (
    series: TimeSeriesPoint[] | undefined,
    currentAas: number | null,
  ): Pick<CliffAssessmentItem, "forecast" | "forecast_unit" | "forecast_current_value" | "forecast_limit_value" | "forecast_soft_limit_value"> => {
    if (!series || series.length === 0) return { forecast: null };
    const latest = series[series.length - 1]?.value ?? currentAas;
    if (!vcpus) {
      const sorted = [...series]
        .filter((p) => Number.isFinite(p.ts) && Number.isFinite(p.value))
        .sort((a, b) => a.ts - b.ts);
      if (sorted.length === 0) return { forecast: null };
      const spanDays = Math.max(
        0,
        Math.round((sorted[sorted.length - 1].ts - sorted[0].ts) / 86_400_000),
      );
      return {
        forecast: {
          history_days: spanDays,
          regime_days: spanDays,
          sample_count: sorted.length,
          min_days_required: 21,
          granularity: "daily",
          changepoint_detected: false,
          changepoint_date: null,
          seasonal_adjusted: false,
          data_quality: "insufficient",
          slope_per_day: null,
          days_to_limit_p10: null,
          days_to_limit_p50: null,
          days_to_limit_p90: null,
          breach_date_p10: null,
          breach_date_p50: null,
          breach_date_p90: null,
          days_to_soft_limit_p50: null,
          soft_breach_date_p50: null,
          confidence_note:
            "Observed daily peak AAS (vCPU count unavailable — add host metrics or instance vCPU metadata to project saturation)",
          observed_points: includeCone
            ? sorted.map((p) => ({
                date: new Date(p.ts).toISOString().slice(0, 10),
                ts: p.ts,
                value: Number(p.value.toFixed(3)),
              }))
            : undefined,
          projected_points: includeCone ? [] : undefined,
        },
        forecast_unit: "AAS",
        forecast_current_value: latest,
        forecast_limit_value: null,
        forecast_soft_limit_value: null,
      };
    }
    const softLimit = Math.max(0.5, Number((vcpus * 0.5).toFixed(2)));
    const forecast = forecastTimeToLimit(series, {
      limit: vcpus,
      softLimit,
      sinceTs,
      aggregation: "max",
      minDaysForForecast: 21,
      includeConePoints: includeCone,
    });
    return {
      forecast,
      forecast_unit: "AAS",
      forecast_current_value: latest,
      forecast_limit_value: vcpus,
      forecast_soft_limit_value: softLimit,
    };
  };

  // =========================================================================
  // W1: Total Storage Ceiling (+ Buy Runway Reclaim Simulation)
  // =========================================================================
  {
    const meta = CATALOG.W1_total_storage;
    const platLimit = getPlatformStorageLimitBytes(input.platform, s.host_disk_size_bytes, input.pg_version);
    const limitBytes = input.storage_limit_override_bytes ?? platLimit.limitBytes;
    const currentBytes =
      s.total_db_bytes !== undefined && s.total_db_bytes !== null
        ? s.total_db_bytes + (s.pg_wal_bytes ?? 0)
        : s.host_disk_size_bytes && s.host_disk_free_bytes !== undefined && s.host_disk_free_bytes !== null
          ? Math.max(0, s.host_disk_size_bytes - s.host_disk_free_bytes)
          : null;

    const util = pct(currentBytes, limitBytes);
    // Multi-TiB hard cloud ceilings (>= 32 TiB) take months to shard/migrate:
    // Action SLO starts at 60% and >= 75% (e.g. 48 TiB of 64 TiB) is already CRITICAL.
    const isHardCloudScale = Boolean(limitBytes && limitBytes >= 32 * 1024 ** 4);
    const softLimitBytes = limitBytes
      ? Math.round(limitBytes * (isHardCloudScale ? 0.60 : 0.75))
      : null;
    // Shift DB-only series by current pg_wal_bytes against the full storage ceilings so Today and
    // crossing dots align vertically with current_value (db + wal) vs limit_value without adding WAL jitter to slope.
    const walOffsetBytes = Math.max(0, s.pg_wal_bytes ?? 0);
    const alignedStorageSeries = ts.total_db_bytes?.length
      ? walOffsetBytes > 0
        ? ts.total_db_bytes.map((p) => ({ ts: p.ts, value: p.value + walOffsetBytes }))
        : ts.total_db_bytes
      : null;
    const forecast =
      limitBytes && alignedStorageSeries
        ? forecastTimeToLimit(alignedStorageSeries, {
            limit: limitBytes,
            softLimit: softLimitBytes,
            sinceTs,
            aggregation: "last",
            metricClass: "cumulative_storage",
            checkId: "W1",
            minDaysForForecast: 14,
            includeConePoints: includeCone,
          })
        : null;

    // Build "Buy Runway" reclaim simulation from bloat + unused/redundant/invalid indexes
    const reclaimOptions: ReclaimOption[] = [];
    const slope = forecast?.slope_per_day ?? null;
    if (s.table_bloat_bytes && s.table_bloat_bytes > 100 * 1024 ** 2) {
      reclaimOptions.push({
        id: "repack_table_bloat",
        label: `Repack bloated tables (~${formatGiB(s.table_bloat_bytes)})`,
        reclaimable_bytes: s.table_bloat_bytes,
        extra_runway_days_p50: simulateReclaimRunwayDays(s.table_bloat_bytes, slope),
      });
    }
    if (s.index_bloat_bytes && s.index_bloat_bytes > 100 * 1024 ** 2) {
      reclaimOptions.push({
        id: "reindex_bloat",
        label: `REINDEX CONCURRENTLY bloated indexes (~${formatGiB(s.index_bloat_bytes)})`,
        reclaimable_bytes: s.index_bloat_bytes,
        extra_runway_days_p50: simulateReclaimRunwayDays(s.index_bloat_bytes, slope),
      });
    }
    if (s.unused_indexes_bytes && s.unused_indexes_bytes > 50 * 1024 ** 2) {
      reclaimOptions.push({
        id: "drop_unused_indexes",
        label: `Drop unused indexes (~${formatGiB(s.unused_indexes_bytes)})`,
        reclaimable_bytes: s.unused_indexes_bytes,
        extra_runway_days_p50: simulateReclaimRunwayDays(s.unused_indexes_bytes, slope),
      });
    }
    if (s.redundant_indexes_bytes && s.redundant_indexes_bytes > 50 * 1024 ** 2) {
      reclaimOptions.push({
        id: "drop_redundant_indexes",
        label: `Drop redundant indexes (~${formatGiB(s.redundant_indexes_bytes)})`,
        reclaimable_bytes: s.redundant_indexes_bytes,
        extra_runway_days_p50: simulateReclaimRunwayDays(s.redundant_indexes_bytes, slope),
      });
    }
    if (s.invalid_indexes_bytes && s.invalid_indexes_bytes > 10 * 1024 ** 2) {
      reclaimOptions.push({
        id: "drop_invalid_indexes",
        label: `Drop invalid indexes (~${formatGiB(s.invalid_indexes_bytes)})`,
        reclaimable_bytes: s.invalid_indexes_bytes,
        extra_runway_days_p50: simulateReclaimRunwayDays(s.invalid_indexes_bytes, slope),
      });
    }
    const totalReclaim = reclaimOptions.reduce((sum, o) => sum + o.reclaimable_bytes, 0);
    const reclaimSim: ReclaimSimulation | null =
      totalReclaim > 0
        ? {
            total_reclaimable_bytes: totalReclaim,
            extra_runway_days_p50: simulateReclaimRunwayDays(totalReclaim, slope),
            options: reclaimOptions,
          }
        : null;

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status: statusFromRunwayAndPct(
        util,
        forecast,
        isHardCloudScale ? 60 : 65,
        isHardCloudScale ? 75 : 80,
      ),
      unit: meta.unit,
      current_value: currentBytes,
      soft_limit_value: softLimitBytes,
      limit_value: limitBytes,
      utilization_pct: util,
      summary:
        currentBytes !== null && limitBytes
          ? `${formatGiB(currentBytes)} of ${formatGiB(limitBytes)} (${util}%) against ${platLimit.label}.`
          : currentBytes !== null
            ? `Database + WAL uses ${formatGiB(currentBytes)}; host disk ceiling unknown — enable host metrics or pass --storage-limit-gib to forecast breach date.`
            : "Storage ceiling or current database size not available.",
      forecast,
      precursors: [],
      evidence: {
        platform_limit_label: platLimit.label,
        total_db_bytes: s.total_db_bytes ?? null,
        pg_wal_bytes: s.pg_wal_bytes ?? null,
        host_disk_free_bytes: s.host_disk_free_bytes ?? null,
      },
      reclaim_simulation: reclaimSim,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Delete unneeded data first: purge expired logs, stale event queues, soft-deleted rows, and temporary tables before resizing.",
        pgMajor >= 19
          ? "Drop unused, redundant, and invalid indexes, then reclaim table bloat with native REPACK (CONCURRENTLY) and REINDEX CONCURRENTLY."
          : "Drop unused, redundant, and invalid indexes, then reclaim table bloat with pg_repack / pg_squeeze (ensure >=2x largest-table free headroom) or pgcompacttable.",
        util !== null && util >= 75
          ? "Time-partition fast-growing append tables now so old chunks drop via instant DROP TABLE / DETACH PARTITION instead of heavy DELETE + vacuum bloat."
          : "Time-partition fast-growing append tables before crossing 75% of the ceiling so old chunks drop cleanly without vacuum bloat.",
        "Define a data retention strategy with explicit TTLs per table class (raw events, audit logs, probes) and automated scheduled partition drops.",
        "Offload older, infrequently accessed partitions to low-cost object storage (S3 / Parquet / Iceberg) so Postgres only stores hot operational data.",
      ],
    });
  }

  // =========================================================================
  // W2: Single Relation 32 TiB Wall
  // =========================================================================
  {
    const meta = CATALOG.W2_table_size_32tb;
    const current = s.largest_relation_bytes ?? null;
    const util = pct(current, RELATION_MAX_BYTES);
      const softLimit = Math.round(RELATION_MAX_BYTES * 0.65);
      const forecast = ts.largest_relation_bytes?.length
      ? forecastTimeToLimit(ts.largest_relation_bytes, {
          limit: RELATION_MAX_BYTES,
          softLimit,
          sinceTs,
          aggregation: "last",
          metricClass: "cumulative_storage",
          checkId: "W2",
          minDaysForForecast: 14,
          includeConePoints: includeCone,
        })
      : null;

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status: statusFromRunwayAndPct(util, forecast, 40, 65),
      unit: meta.unit,
      current_value: current,
      limit_value: RELATION_MAX_BYTES,
      soft_limit_value: Math.round(RELATION_MAX_BYTES * 0.65),
      utilization_pct: util,
      summary:
        current !== null
          ? `Largest relation${s.largest_relation_name ? ` (${s.largest_relation_name})` : ""} is ${formatGiB(current)} (${util}% of 32 TiB hard wall).`
          : "Largest relation size metric not collected.",
      forecast,
      precursors: [],
      evidence: { largest_relation_name: s.largest_relation_name ?? null },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Migrate tables approaching 10+ TiB to declarative time/range partitioning well before 32 TiB.",
        "Check table bloat ratio — repacking a 50%-bloated table halves relation size immediately.",
      ],
    });
  }

  // =========================================================================
  // W3: 4-Byte Integer (int4) PK & Sequence Exhaustion
  // =========================================================================
  {
    const meta = CATALOG.W3_int4_pk_sequence;
    const top = [...(s.top_int4_headroom ?? [])].sort((a, b) => b.used_pct - a.used_pct);
    const worst = top[0] ?? null;
    const util = worst ? Number(worst.used_pct.toFixed(2)) : null;
    const forecast = ts.top_int4_used_pct?.length
      ? forecastTimeToLimit(ts.top_int4_used_pct, {
          limit: 100,
          softLimit: 75,
          sinceTs,
          aggregation: "last",
          metricClass: "cumulative_wall",
          checkId: "W3",
          minDaysForForecast: 14,
          includeConePoints: includeCone,
        })
      : null;

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status: worst
        ? statusFromRunwayAndPct(util, forecast, 50, 75)
        : s.top_int4_headroom !== undefined
          ? "safe"
          : "unknown",
      unit: meta.unit,
      current_value: util,
      limit_value: 100,
      utilization_pct: util,
      summary: worst
        ? `Highest 4-byte sequence/column is ${worst.table || `${worst.schema}.${worst.sequence}`}${worst.column ? `.${worst.column}` : ""} at ${worst.used_pct.toFixed(2)}% of ${worst.max_value.toLocaleString()}.`
        : s.top_int4_headroom !== undefined
          ? "No 4-byte integer sequences or columns approaching overflow."
          : "pg_int4_headroom metric not yet collected.",
      forecast,
      precursors: [],
      evidence: { top_sequences: top.slice(0, 5) },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Plan zero-downtime int4 -> int8 migration (add bigint shadow column, sync via trigger + batched backfill, build CONCURRENTLY index, swap columns).",
        "Check for int8 sequences feeding int4 columns — those fail at 2,147,483,647 even when the sequence itself is bigint.",
      ],
    });
  }

  // =========================================================================
  // W4: XID Wraparound Wall
  // =========================================================================
  {
    const meta = CATALOG.W4_xid_wraparound;
    const current = s.max_xid_age ?? null;
    const freezeMax = cfg.autovacuum_freeze_max_age ?? 200_000_000;
    const failsafe = cfg.vacuum_failsafe_age ?? 1_600_000_000;
    const warnRem = getXidWarnRemaining(pgMajor);
    const util = pct(current, XID_STOP_LIMIT);
    const forecast = ts.max_xid_age?.length
      ? forecastTimeToLimit(ts.max_xid_age, {
          limit: XID_STOP_LIMIT,
          softLimit: failsafe,
          sinceTs,
          aggregation: "last",
          granularity: "auto",
          metricClass: "acute_burn",
          checkId: "W4",
          minHoursForForecast: 24,
          minDaysForForecast: 7,
          includeConePoints: includeCone,
        })
      : null;

    let status = statusFromRunwayAndPct(util, forecast, 50, 75);
    if (current !== null && current >= XID_STOP_LIMIT - warnRem) status = "firing";
    else if (current !== null && current >= failsafe) status = "critical";

    const precursors: PrecursorSignal[] = [];
    if (s.xmin_horizon_age_tx !== undefined && s.xmin_horizon_age_tx !== null) {
      precursors.push({
        name: "Pinned xmin horizon age",
        current: s.xmin_horizon_age_tx,
        threshold: 50_000_000,
        triggered: s.xmin_horizon_age_tx >= 50_000_000,
        detail: s.xmin_blocker_summary ?? undefined,
      });
    }
    if (forecast?.freeze_gap_days != null && forecast.freeze_gap_days < 7) {
      const burnM =
        forecast.xid_burn_per_day != null
          ? Number((forecast.xid_burn_per_day / 1e6).toFixed(1))
          : null;
      precursors.push({
        name: "Aggressive freeze cadence",
        current: `${forecast.freeze_gap_days}d`,
        threshold: "<7d",
        triggered: true,
        detail: burnM !== null ? `${burnM}M/d XID burn` : undefined,
      });
      if (status === "safe") status = "watch";
    }

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: current,
      limit_value: XID_STOP_LIMIT,
      soft_limit_value: failsafe,
      utilization_pct: util,
      summary:
        current !== null
          ? `Max XID age is ${(current / 1e6).toFixed(1)}M${s.max_xid_db ? ` (${s.max_xid_db})` : ""} (${util}% of 2.14B stop limit; freeze_max_age=${(freezeMax / 1e6).toFixed(0)}M).`
          : "XID wraparound age metric not available.",
      forecast,
      precursors,
      evidence: {
        max_xid_db: s.max_xid_db ?? null,
        autovacuum_freeze_max_age: freezeMax,
        vacuum_failsafe_age: failsafe,
        xid_warn_remaining: warnRem,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Clear any xmin horizon blocker first (long-running transaction, prepared xact, inactive slot, or hot_standby_feedback).",
        "Run manual VACUUM (FREEZE) on the oldest tables if autovacuum cannot keep pace.",
      ],
    });
  }

  // =========================================================================
  // W5: MultiXact Members & Offset Exhaustion Wall (PG19-aware!)
  // =========================================================================
  {
    const meta = CATALOG.W5_multixact_members;
    const membersBytes = s.multixact_members_bytes ?? null;
    const mxidAge = s.max_mxid_age ?? null;

    if (pgMajor >= 19) {
      const unmeasured = membersBytes === null && mxidAge === null;
      const mxidWrapRisk = mxidAge !== null && mxidAge >= 1_000_000_000;
      const mxidStatus: ItemStatus = unmeasured
        ? "unknown"
        : mxidAge !== null && mxidAge >= 1_600_000_000
          ? "critical"
          : mxidWrapRisk
            ? "warning"
            : "safe";
      items.push({
        id: meta.id,
        title: meta.title,
        kind: meta.kind,
        category: meta.category,
        predictability_class: meta.predictability_class,
        status: mxidStatus,
        unit: meta.unit,
        current_value: membersBytes,
        limit_value: null,
        utilization_pct: null,
        summary: unmeasured
          ? "MultiXact metrics not available on current monitoring stack (20 GiB member wall is eliminated in PG19; 32-bit MXID wrap remains)."
          : mxidWrapRisk
            ? `PG19 64-bit MultiXactOffset eliminates member-space exhaustion, but 32-bit MultiXactId age is ${(mxidAge! / 1e6).toFixed(0)}M (requires vacuum freezing).`
            : "PG19 64-bit MultiXactOffset eliminates the 4B member-space exhaustion wall (32-bit MultiXactId wraparound still requires normal vacuum freezing).",
        forecast: null,
        precursors: [],
        evidence: { members_bytes: membersBytes, max_mxid_age: mxidAge },
        reclaim_simulation: null,
        version_insight: meta.buildVersionInsight(pgMajor),
        remediation: [
          "Member-space exhaustion is eliminated in PG19; keep autovacuum freezing healthy for 32-bit MultiXactId age and monitor MultiXact SLRU hit ratio (C7).",
        ],
      });
    } else {
      const util = pct(membersBytes, MULTIXACT_MEMBERS_MAX_BYTES);
      const softLimitBytes = 2 * GIB; // 10% (2 GiB) Action threshold
      const forecast = ts.multixact_members_bytes?.length
        ? forecastTimeToLimit(ts.multixact_members_bytes, {
            limit: MULTIXACT_MEMBERS_MAX_BYTES,
            softLimit: softLimitBytes,
            sinceTs,
            aggregation: "last",
            granularity: "auto",
            metricClass: "acute_burn",
            checkId: "W5",
            minHoursForForecast: 24,
            minDaysForForecast: 7,
            includeConePoints: includeCone,
          })
        : null;

      let status = statusFromRunwayAndPct(util, forecast, 20, 40); // 4 GiB (20%) warn, 8 GiB (40%) crit
      if (membersBytes !== null && membersBytes >= 1 * GIB && status === "safe") {
        status = "watch";
      }

      const failsafeBlindSpot =
        membersBytes !== null &&
        membersBytes >= 1 * GIB &&
        mxidAge !== null &&
        mxidAge < (cfg.autovacuum_multixact_freeze_max_age ?? 400_000_000);

      items.push({
        id: meta.id,
        title: meta.title,
        kind: meta.kind,
        category: meta.category,
        predictability_class: meta.predictability_class,
        status,
        unit: meta.unit,
        current_value: membersBytes,
        limit_value: MULTIXACT_MEMBERS_MAX_BYTES,
        soft_limit_value: softLimitBytes,
        utilization_pct: util,
        summary:
          membersBytes !== null
            ? `pg_multixact/members is ${formatGiB(membersBytes)} (${util}% of ~20 GiB 4B-member hard wall).${failsafeBlindSpot ? " Failsafe blind spot: MXID age looks low while member space grows." : ""}`
            : "multixact_size metric not available.",
        forecast,
        precursors: failsafeBlindSpot
          ? [
              {
                name: "MultiXact failsafe blind spot",
                current: formatGiB(membersBytes!),
                threshold: "1 GiB with low MXID age",
                triggered: true,
                detail: "vacuum_multixact_failsafe_age checks offset age only, not member space.",
              },
            ]
          : [],
        evidence: {
          members_bytes: membersBytes,
          offsets_bytes: s.multixact_offsets_bytes ?? null,
          max_mxid_age: mxidAge,
        },
        reclaim_simulation: null,
        version_insight: meta.buildVersionInsight(pgMajor),
        remediation: [
          "Identify tables with heavy concurrent FK FOR KEY SHARE or SELECT ... FOR SHARE locks.",
          "Run targeted VACUUM (FREEZE) on oldest-relminmxid tables to advance member truncation.",
          "Plan upgrade to PG19 to permanently eliminate the 32-bit MultiXact member wall.",
        ],
      });
    }
  }

  // =========================================================================
  // W6: Connection Ceiling (max_connections)
  // =========================================================================
  {
    const meta = CATALOG.W6_max_connections;
    const maxConn = cfg.max_connections ?? null;
    const reserved =
      (pgMajor >= 16 ? (cfg.reserved_connections ?? 0) : 0) + (cfg.superuser_reserved_connections ?? 3);
    const ceiling = maxConn !== null ? Math.max(1, maxConn - reserved) : null;
    const current = s.total_connections ?? null;
    const util = pct(current, ceiling);
    const forecast =
      ceiling && ts.total_connections_daily_max?.length
        ? forecastTimeToLimit(ts.total_connections_daily_max, {
            limit: ceiling,
            softLimit: Math.round(ceiling * 0.8),
            sinceTs,
            aggregation: "max",
            metricClass: "periodic_load",
            checkId: "W6",
            minDaysForForecast: 28,
            includeConePoints: includeCone,
          })
        : null;

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status: statusFromRunwayAndPct(util, forecast, 75, 90),
      unit: meta.unit,
      current_value: current,
      limit_value: ceiling,
      soft_limit_value: ceiling ? Math.round(ceiling * 0.8) : null,
      utilization_pct: util,
      summary:
        current !== null && ceiling !== null
          ? `${current} of ${ceiling} ordinary-role connection slots used (${util}%; max_connections=${maxConn}, reserved=${reserved}).`
          : "Connection count or max_connections not available.",
      forecast,
      precursors:
        s.idle_in_tx_connections && s.idle_in_tx_connections > 5
          ? [
              {
                name: "Idle-in-transaction sessions",
                current: s.idle_in_tx_connections,
                threshold: 5,
                triggered: true,
              },
            ]
          : [],
      evidence: {
        max_connections: maxConn,
        reserved_total: reserved,
        active_connections: s.active_connections ?? null,
        idle_in_tx_connections: s.idle_in_tx_connections ?? null,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Place PgBouncer (transaction pooling) in front of app fleets instead of blindly raising max_connections.",
        "Set idle_in_transaction_session_timeout to reclaim leaked connections.",
      ],
    });
  }

  // =========================================================================
  // W7: Heavyweight Lock Table Exhaustion
  // =========================================================================
  {
    const meta = CATALOG.W7_lock_table_capacity;
    const maxConn = cfg.max_connections ?? 100;
    const maxPrep = cfg.max_prepared_transactions ?? 0;
    const lockTableLimit = maxLocksPerTx * (maxConn + maxPrep);
    const current = s.total_locks ?? null;
    const util = pct(current, lockTableLimit);

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status: statusFromRunwayAndPct(util, null, 50, 75),
      unit: meta.unit,
      current_value: current,
      limit_value: lockTableLimit,
      utilization_pct: util,
      summary:
        current !== null
          ? `${current} locks held vs ~${lockTableLimit.toLocaleString()} shared lock-table slots (${util}%).`
          : "Lock count metric not available.",
      forecast: null,
      precursors: [],
      evidence: { max_locks_per_transaction: maxLocksPerTx, max_connections: maxConn, max_prepared_transactions: maxPrep },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor, maxLocksPerTx),
      remediation: [
        "Ensure partition pruning is active so queries do not lock hundreds of partitions.",
        "Raise max_locks_per_transaction if legitimate wide-partition or pg_dump workloads exceed 50% of lock table.",
      ],
    });
  }

  // =========================================================================
  // W8: Global OID & System Catalog Churn Wall
  // =========================================================================
  {
    const meta = CATALOG.W8_oid_catalog_churn;
    const dead = s.catalog_dead_tuples ?? null;
    let status: ItemStatus = "unknown";
    if (dead !== null) {
      if (dead >= 5_000_000) status = "critical";
      else if (dead >= 1_000_000) status = "armed";
      else if (dead >= 200_000) status = "watch";
      else status = "safe";
    }

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: dead,
      limit_value: 1_000_000,
      utilization_pct: dead !== null ? pct(dead, 1_000_000) : null,
      summary:
        dead !== null
          ? `${dead.toLocaleString()} dead tuples across pg_class/pg_attribute/pg_type/pg_depend (temp-table & OID churn canary).`
          : "pg_schema_limits catalog dead-tuple metric not collected.",
      forecast: null,
      precursors:
        dead !== null
          ? [{ name: "System catalog dead tuples", current: dead, threshold: 1_000_000, triggered: dead >= 1_000_000 }]
          : [],
      evidence: { catalog_dead_tuples: dead },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Eliminate high-frequency CREATE TEMP TABLE loops (use CTEs or reusable UNLOGGED tables).",
        "Tune autovacuum aggressively on pg_catalog tables if catalog bloat accumulates.",
      ],
    });
  }

  // =========================================================================
  // W9: WAL & Replication Slot Disk Exhaustion
  // =========================================================================
  {
    const meta = CATALOG.W9_wal_slot_disk;
    const walBytes = s.pg_wal_bytes ?? null;
    const freeBytes = s.host_disk_free_bytes ?? null;
    const slotLag = s.max_slot_wal_lag_bytes ?? 0;
    const inactiveSlots = s.inactive_replication_slots ?? 0;
    // Missing setting stays null ("unknown") and never triggers the unlimited (-1) guard; 0 invalidates slots immediately.
    const maxKeep = cfg.max_slot_wal_keep_size_bytes ?? null;

    const effectiveLimit = freeBytes !== null && walBytes !== null ? freeBytes + walBytes : null;
    const util = pct(walBytes, effectiveLimit);
    // Opt in to changepoint slicing (dropRatioThreshold: 0.45) for W9: clearing an inactive
    // replication slot drops pg_wal >=45% for 3+ days. forecast.ts enforces
    // minPostResetSamples: 3 and reboundLookahead: 2 on the daily max series, so 2-day
    // Sat-Sun weekend dips never slice the regime.
    const forecast =
      effectiveLimit && ts.pg_wal_bytes?.length
        ? forecastTimeToLimit(ts.pg_wal_bytes, {
            limit: effectiveLimit,
            sinceTs,
            aggregation: "max",
            detectChangepoint: true,
            dropRatioThreshold: 0.45,
            granularity: "auto",
            metricClass: "acute_burn",
            checkId: "W9",
            minHoursForForecast: 6,
            minDaysForForecast: 3,
            includeConePoints: includeCone,
          })
        : null;

    const precursors: PrecursorSignal[] = [
      {
        name: "Inactive replication slots",
        current: inactiveSlots,
        threshold: 1,
        triggered: inactiveSlots > 0,
      },
      {
        name: "max_slot_wal_keep_size guard",
        current: maxKeep === null ? "unknown" : maxKeep < 0 ? "unlimited (-1)" : formatGiB(maxKeep),
        threshold: "configured",
        triggered: maxKeep !== null && maxKeep < 0 && (inactiveSlots > 0 || slotLag > 10 * GIB),
      },
    ];

    let status: ItemStatus =
      util !== null ? statusFromRunwayAndPct(util, forecast, 30, 50) : walBytes !== null ? "safe" : "unknown";
    if (inactiveSlots > 0 && slotLag > 10 * GIB && status !== "firing") status = "critical";
    else if (inactiveSlots > 0 && (status === "safe" || status === "watch")) status = "warning";
    else if ((s.archive_wal_files_behind ?? 0) > 100 && (status === "safe" || status === "watch")) status = "warning";

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: walBytes,
      limit_value: effectiveLimit,
      utilization_pct: util,
      summary:
        walBytes !== null
          ? inactiveSlots > 0 && slotLag > 10 * GIB
            ? `${inactiveSlots} inactive replication slot(s) pinning ${formatGiB(slotLag)} of WAL (pg_wal is ${formatGiB(walBytes)}).`
            : `pg_wal is ${formatGiB(walBytes)}; ${inactiveSlots} inactive slot(s); max slot lag ${formatGiB(slotLag)}.`
          : "pg_wal_size metric not available.",
      forecast,
      precursors,
      evidence: {
        pg_wal_bytes: walBytes,
        inactive_replication_slots: inactiveSlots,
        max_slot_wal_lag_bytes: slotLag,
        archive_wal_files_behind: s.archive_wal_files_behind ?? null,
        max_slot_wal_keep_size_bytes: maxKeep,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Drop abandoned inactive replication slots (pg_drop_replication_slot).",
        "Set max_slot_wal_keep_size to cap WAL retention before disk fills.",
        "Verify archive_command health if archive_wal_files_behind is growing.",
      ],
    });
  }

  // =========================================================================
  // W10: Table Column Count (1,600) & TOAST Pressure
  // =========================================================================
  {
    const meta = CATALOG.W10_schema_columns_toast;
    const maxAtt = s.max_table_attnum ?? null;
    const util = pct(maxAtt, MAX_COLUMNS_PER_TABLE);

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status: statusFromRunwayAndPct(util, null, 60, 80),
      unit: meta.unit,
      current_value: maxAtt,
      limit_value: MAX_COLUMNS_PER_TABLE,
      utilization_pct: util,
      summary:
        maxAtt !== null
          ? `Widest table has max attnum ${maxAtt} / ${MAX_COLUMNS_PER_TABLE} (${util}%, includes dropped columns); ${s.tables_gte_800_cols ?? 0} table(s) >= 800.`
          : "pg_schema_limits metric not collected.",
      forecast: null,
      precursors: [],
      evidence: {
        max_table_attnum: maxAtt,
        tables_gte_800_cols: s.tables_gte_800_cols ?? null,
        max_toast_size_bytes: s.max_toast_size_bytes ?? null,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Rewrite wide tables with many dropped columns (pg_repack / PG19 REPACK) to reset attnum count.",
        "Normalize sparse columns into JSONB or child tables well before 1,200 attnums.",
      ],
    });
  }

  // =========================================================================
  // W11: TOAST OID Exhaustion per Relation (2^32 chunk_ids + OidGenLock cliff)
  // =========================================================================
  {
    const meta = CATALOG.W11_toast_oid_exhaustion;
    const toastTuples = s.max_toast_reltuples ?? null;
    const oidGenAas = s.wait_oid_gen_aas ?? null;
    const util = pct(toastTuples, TOAST_OID_MAX);
    const softLimit = 1_000_000_000; // 1B TOAST values = Action SLO
    const forecast = ts.max_toast_reltuples?.length
      ? forecastTimeToLimit(ts.max_toast_reltuples, {
          limit: TOAST_OID_MAX,
          softLimit,
          sinceTs,
          aggregation: "last",
          metricClass: "cumulative_wall",
          checkId: "W11",
          minDaysForForecast: 14,
          includeConePoints: includeCone,
        })
      : null;

    const warnPct = (1_000_000_000 / TOAST_OID_MAX) * 100;
    const critPct = (3_000_000_000 / TOAST_OID_MAX) * 100;
    let status: ItemStatus = statusFromRunwayAndPct(util, forecast, warnPct, critPct);
    const elevate = (candidate: ItemStatus) => {
      if (status === "unknown" || STATUS_RANK[candidate] < STATUS_RANK[status]) {
        status = candidate;
      }
    };
    if ((oidGenAas ?? 0) >= 0.5 || (toastTuples !== null && toastTuples >= 3_000_000_000)) {
      elevate("critical");
    } else if (toastTuples !== null) {
      if (toastTuples >= 1_000_000_000) elevate("warning");
      else if (toastTuples >= 100_000_000) elevate("watch");
    }

    const precursors: PrecursorSignal[] = [];
    if (oidGenAas !== null) {
      precursors.push({
        name: "LWLock:OidGen AAS (TOAST OID collision search)",
        current: Number(oidGenAas.toFixed(2)),
        threshold: 0.5,
        triggered: oidGenAas >= 0.5,
      });
    }

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: toastTuples,
      soft_limit_value: softLimit,
      limit_value: TOAST_OID_MAX,
      utilization_pct: util,
      summary:
        toastTuples !== null
          ? `Largest TOAST table has ~${(toastTuples / 1e6).toFixed(1)}M estimated ~2 KiB chunks (${util}% upper-bound proxy vs 4.29B distinct chunk_id OIDs; multi-chunk values use fewer OIDs; size ${s.max_toast_size_bytes ? formatGiB(s.max_toast_size_bytes) : "n/a"}).`
          : "pg_schema_limits max_toast_reltuples metric not collected.",
      forecast,
      precursors,
      evidence: {
        max_toast_reltuples: toastTuples,
        max_toast_size_bytes: s.max_toast_size_bytes ?? null,
        wait_oid_gen_aas: oidGenAas,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Vacuum the affected TOAST table to reclaim dead chunk_id OIDs.",
        "Partition TOAST-heavy tables (large jsonb/text/bytea) so each partition gets its own 2^32 TOAST OID namespace.",
        "Watch logs for 'still searching for an unused OID in relation pg_toast_*' and LWLock:OidGen waits.",
      ],
    });
  }

  // =========================================================================
  // C1: LWLock:LockManager Fast-Path Overflow Cliff (Version-Aware!)
  // =========================================================================
  {
    const meta = CATALOG.C1_lockmanager_fastpath;
    const maxIdx = s.max_indexes_per_table ?? null;
    const maxPart = s.max_partitions_per_table ?? null;
    const nonFp = s.non_fastpath_rel_locks ?? null;
    const lmAas = s.wait_lockmanager_aas ?? null;

    // Effective exposure: table itself (1) + indexes, or partitions
    const maxLocksOneTable = maxIdx !== null ? maxIdx + 1 : null;
    const util = pct(maxLocksOneTable, fastPathSlots);

    const precursors: PrecursorSignal[] = [];
    if (maxLocksOneTable !== null) {
      precursors.push({
        name: `Max table+index locks vs PG${pgMajor} fast-path slots`,
        current: maxLocksOneTable,
        threshold: fastPathSlots,
        triggered: maxLocksOneTable > fastPathSlots,
      });
    }
    if (maxPart !== null && maxPart > fastPathSlots) {
      precursors.push({
        name: "Partitioned table exceeding fast-path slots (generic plan #6 hazard)",
        current: maxPart,
        threshold: fastPathSlots,
        triggered: true,
      });
    }
    if (nonFp !== null) {
      precursors.push({
        name: "Non-fastpath relation locks in pg_locks",
        current: nonFp,
        threshold: 20,
        triggered: nonFp >= 20,
      });
    }
    if (lmAas !== null) {
      precursors.push({
        name: "LWLock:LockManager AAS",
        current: Number(lmAas.toFixed(2)),
        threshold: 0.5,
        triggered: lmAas >= 0.5,
      });
    }

    let status: ItemStatus = "unknown";
    if (lmAas !== null && lmAas >= 2) status = "firing";
    else if (lmAas !== null && lmAas >= 0.5) status = "critical";
    else if (maxLocksOneTable !== null || nonFp !== null) {
      if ((maxLocksOneTable ?? 0) > fastPathSlots) status = "armed";
      else if ((maxPart ?? 0) > fastPathSlots || (nonFp ?? 0) >= 20) status = "watch";
      else status = "safe";
    } else if (lmAas !== null) {
      status = "safe";
    }

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: maxLocksOneTable,
      limit_value: fastPathSlots,
      utilization_pct: util,
      summary:
        maxLocksOneTable !== null
          ? `Widest table needs ${maxLocksOneTable} relation+index locks vs ${fastPathSlots} PG${pgMajor} fast-path slots (${s.tables_gte_14_indexes ?? 0} tables >=14 idx; max partitions=${maxPart ?? 0}).`
          : lmAas !== null
            ? `LWLock:LockManager contention is ${lmAas.toFixed(2)} AAS (structural table-index fast-path tracking requires updated monitoring metrics).`
            : "pg_fastpath_pressure metric not collected.",
      ...buildWaitAasForecast(ts.wait_lockmanager_aas_daily_peak, lmAas),
      precursors,
      evidence: {
        fast_path_slots: fastPathSlots,
        max_indexes_per_table: maxIdx,
        tables_gte_14_indexes: s.tables_gte_14_indexes ?? null,
        tables_gte_50_indexes: s.tables_gte_50_indexes ?? null,
        max_partitions_per_table: maxPart,
        non_fastpath_rel_locks: nonFp,
        wait_lockmanager_aas: lmAas,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor, maxLocksPerTx),
      remediation: [
        "Drop unused and redundant indexes on high-QPS tables so relation+index count stays under fast-path slots.",
        "For partitioned tables with prepared statements, verify plan_cache_mode avoids execution-#6 generic-plan lock explosions.",
        pgMajor < 18
          ? "Upgrade to PG18+ to expand fast-path slots from 16 to 64 (default) or higher via max_locks_per_transaction."
          : "Tune max_locks_per_transaction cautiously if needed (very high values like 1024 carry measurable per-query overhead).",
      ],
    });
  }

  // =========================================================================
  // C2: Temp File Spilling Cliff
  // =========================================================================
  {
    const meta = CATALOG.C2_temp_file_spilling;
    const rate = s.temp_bytes_per_sec ?? null;
    const warnThreshold = 50 * 1024 ** 2; // 50 MiB/s sustained spill
    const util = pct(rate, warnThreshold);
    // Bursty spill rate is a queueing/workload cliff, not a multi-year linear trend.
    const forecast: ForecastResult | null = null;

    let status: ItemStatus = "unknown";
    if (rate !== null) {
      if (rate >= 200 * 1024 ** 2) status = "firing";
      else if (rate >= warnThreshold) status = "warning";
      else if (rate >= 5 * 1024 ** 2) status = "watch";
      else status = "safe";
    }

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: rate,
      limit_value: warnThreshold,
      utilization_pct: util,
      summary:
        rate !== null
          ? `Temp file spill rate is ${formatGiB(rate)}/s (work_mem=${cfg.work_mem_bytes ? formatGiB(cfg.work_mem_bytes) : "unknown"}).`
          : "Temp file spill rate metric not available.",
      forecast,
      precursors: [],
      evidence: { work_mem_bytes: cfg.work_mem_bytes ?? null },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Inspect top spilling query_ids in pg_stat_statements (temp_blks_written).",
        "Add composite indexes to avoid disk sorts, or raise work_mem per role/session (checking C12 OOM headroom).",
      ],
    });
  }

  // =========================================================================
  // C3: LWLock:SubtransSLRU & >64 Subtransaction Overflow
  // =========================================================================
  {
    const meta = CATALOG.C3_subtrans_slru;
    const overflowed = s.subtrans_overflowed_backends ?? null;
    const maxSubx = s.subtrans_max_count ?? null;
    const hitRatio = s.subtrans_slru_hit_ratio ?? null;
    const waitAas = s.wait_subtrans_aas ?? null;
    const longTx = s.longest_tx_seconds ?? null;

    const precursors: PrecursorSignal[] = [];
    if (overflowed !== null) {
      precursors.push({
        name: "Backends with >64 subxids overflowed",
        current: overflowed,
        threshold: 1,
        triggered: overflowed > 0,
      });
    }
    if (longTx !== null) {
      precursors.push({
        name: "Longest active transaction (pins horizon)",
        current: `${Math.round(longTx)}s`,
        threshold: "300s",
        triggered: longTx >= 300,
      });
    }
    if (hitRatio !== null) {
      precursors.push({
        name: "Subtrans SLRU hit ratio",
        current: `${hitRatio.toFixed(1)}%`,
        threshold: ">= 95%",
        triggered: hitRatio < 95,
      });
    }

    let status: ItemStatus = "unknown";
    if ((waitAas ?? 0) >= 1.0) status = "firing";
    else if ((overflowed ?? 0) > 0 && (longTx ?? 0) >= 300) status = "armed";
    else if ((overflowed ?? 0) > 0 || (hitRatio !== null && hitRatio < 95)) status = "warning";
    else if ((maxSubx ?? 0) >= 32) status = "watch";
    else if (overflowed !== null || hitRatio !== null || waitAas !== null) status = "safe";

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: maxSubx,
      limit_value: SUBTRANS_CACHE_LIMIT,
      utilization_pct: pct(maxSubx, SUBTRANS_CACHE_LIMIT),
      summary:
        status === "unknown"
          ? pgMajor < 16
            ? "Subtransaction overflow / SLRU metrics not available (pg_subtrans_overflow requires PG16+)."
            : "Subtransaction overflow / SLRU metrics not collected yet (enable pg_subtrans_overflow collector)."
          : `Overflowed backends: ${overflowed ?? "n/a"}, max subxids: ${maxSubx ?? "n/a"}/64, SLRU hit ratio: ${hitRatio !== null ? `${hitRatio.toFixed(1)}%` : "n/a"}, longest TX: ${longTx !== null ? `${Math.round(longTx)}s` : "n/a"}.`,
      ...buildWaitAasForecast(ts.wait_subtrans_aas_daily_peak, waitAas),
      precursors,
      evidence: { overflowed, max_subxact_count: maxSubx, subtrans_slru_hit_ratio: hitRatio, wait_subtrans_aas: waitAas, longest_tx_seconds: longTx },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Remove nested SAVEPOINTs and PL/pgSQL EXCEPTION blocks inside hot-path loops.",
        "Keep transaction durations short (compound trigger requires >64 subxids + long-running TX or hot_standby_feedback).",
        pgMajor >= 18
          ? "Tune subtransaction_buffers in PG18 if SLRU hit ratio stays below 95%."
          : "Upgrade to PG17+ (SLRU banks) / PG18+ (configurable subtransaction_buffers) to soften contention.",
      ],
    });
  }

  // =========================================================================
  // C4: Random-Key (UUIDv4) Index Outgrowing RAM Cliff
  // =========================================================================
  {
    const meta = CATALOG.C4_uuidv4_ram_cliff;
    const uuidCount = s.uuid_index_count ?? null;
    const idxBytes = s.largest_uuid_index_bytes ?? null;
    const ramLimit = s.host_memory_total_bytes ?? cfg.shared_buffers_bytes ?? null;
    const sharedBuf = cfg.shared_buffers_bytes ?? null;

    if (uuidCount === 0) {
      items.push({
        id: meta.id,
        title: meta.title,
        kind: meta.kind,
        category: meta.category,
        predictability_class: meta.predictability_class,
        status: "safe",
        unit: meta.unit,
        current_value: 0,
        limit_value: ramLimit,
        soft_limit_value: ramLimit ? (sharedBuf ?? Math.round(ramLimit * 0.75)) : null,
        utilization_pct: 0,
        summary: "No UUID-keyed B-tree indexes found (sequential integer keys are not exposed to the UUIDv4 random-leaf eviction cliff).",
        forecast: null,
        precursors: [],
        evidence: { uuid_index_count: 0 },
        reclaim_simulation: null,
        version_insight: meta.buildVersionInsight(pgMajor),
        remediation: [
          pgMajor >= 18
            ? "If adding UUID primary keys later, use PG18 native uuidv7() to avoid random-leaf B-tree eviction cliffs."
            : "If adding UUID primary keys later, use time-ordered UUIDv7 rather than random UUIDv4.",
        ],
      });
    } else {
      const util = pct(idxBytes, ramLimit);
      const forecast =
        ramLimit && ts.largest_uuid_index_bytes?.length
          ? forecastTimeToLimit(ts.largest_uuid_index_bytes, {
              limit: ramLimit,
              softLimit: sharedBuf ?? Math.round(ramLimit * 0.75),
              sinceTs,
              aggregation: "last",
              metricClass: "cumulative_wall",
              checkId: "C4",
              minDaysForForecast: 14,
              includeConePoints: includeCone,
            })
          : null;

      const precursors: PrecursorSignal[] = [];
      if (idxBytes !== null && sharedBuf !== null) {
        precursors.push({
          name: "Largest UUID index vs shared_buffers (first cliff)",
          current: formatGiB(idxBytes),
          threshold: formatGiB(sharedBuf),
          triggered: idxBytes >= sharedBuf,
        });
      }
      if (s.client_backend_evictions_rate !== undefined && s.client_backend_evictions_rate !== null) {
        precursors.push({
          name: "Client backend buffer evictions/sec (pg_stat_io)",
          current: Number(s.client_backend_evictions_rate.toFixed(1)),
          threshold: 500,
          triggered: s.client_backend_evictions_rate >= 500,
        });
      }

      items.push({
        id: meta.id,
        title: meta.title,
        kind: meta.kind,
        category: meta.category,
        predictability_class: meta.predictability_class,
        status: statusFromRunwayAndPct(util, forecast, 60, 90),
        unit: meta.unit,
        current_value: idxBytes,
        limit_value: ramLimit,
        soft_limit_value: ramLimit ? (sharedBuf ?? Math.round(ramLimit * 0.75)) : null,
        utilization_pct: util,
        summary:
          idxBytes !== null && ramLimit !== null
            ? `Largest UUID B-tree index${s.largest_uuid_index_name ? ` (${s.largest_uuid_index_name})` : ""} is ${formatGiB(idxBytes)} vs ${formatGiB(ramLimit)} ${s.host_memory_total_bytes ? "RAM" : "shared_buffers"} budget (${util}%; ${uuidCount ?? "≥1"} UUID index(es); sequential UUIDv7 keys are not exposed to random-leaf eviction).`
            : "UUID index size or RAM/shared_buffers budget not available.",
        forecast,
        precursors,
        evidence: {
          uuid_index_count: uuidCount,
          largest_uuid_index_name: s.largest_uuid_index_name ?? null,
          shared_buffers_bytes: sharedBuf,
          host_memory_total_bytes: s.host_memory_total_bytes ?? null,
          client_backend_evictions_rate: s.client_backend_evictions_rate ?? null,
        },
        reclaim_simulation: null,
        version_insight: meta.buildVersionInsight(pgMajor),
        remediation: [
          pgMajor >= 18
            ? "Use PG18 native uuidv7() or bigint for high-write PKs so active B-tree leaf pages stay in RAM."
            : "Use time-ordered UUIDv7 (app/extension) or bigint for high-write PKs; avoid random UUIDv4 on multi-GiB write-heavy tables.",
          "Partition large UUIDv4 tables by time so only the hot partition's index must fit in RAM.",
        ],
      });
    }
  }

  // =========================================================================
  // C5: LISTEN/NOTIFY Global Commit-Lock & Queue Cliff
  // =========================================================================
  {
    const meta = CATALOG.C5_notify_global_lock;
    const qRatio = s.notify_queue_usage_ratio ?? null;
    const waiters = s.notify_waiters ?? null;
    const waitAas = s.wait_notify_aas ?? null;

    let status: ItemStatus = "unknown";
    if ((waitAas ?? 0) >= 0.5 || (waiters ?? 0) >= 5 || (qRatio ?? 0) >= 0.5) status = "firing";
    else if ((qRatio ?? 0) >= 0.1 || (waiters ?? 0) > 0) status = "armed";
    else if (qRatio !== null || waiters !== null) status = "safe";

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: qRatio,
      limit_value: 1,
      utilization_pct: qRatio !== null ? Number((qRatio * 100).toFixed(2)) : null,
      summary:
        qRatio !== null
          ? `NOTIFY queue usage ${(qRatio * 100).toFixed(2)}%, active notify waiters: ${waiters ?? 0}.`
          : "pg_notify_queue metric not collected.",
      forecast: null,
      precursors:
        qRatio !== null
          ? [{ name: "NOTIFY queue fullness", current: `${(qRatio * 100).toFixed(1)}%`, threshold: "10%", triggered: qRatio >= 0.1 }]
          : [],
      evidence: { notify_queue_usage_ratio: qRatio, notify_waiters: waiters, wait_notify_aas: waitAas },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Keep NOTIFY out of high-concurrency transactional write paths (global commit-order serialization lock).",
        "Use UNLOGGED queue tables with FOR UPDATE SKIP LOCKED or an external broker (NATS/Redis/Kafka) for high-volume pub/sub.",
      ],
    });
  }

  // =========================================================================
  // C6: LWLock:SInvalWrite/Read Queue Wrap Cliff
  // =========================================================================
  {
    const meta = CATALOG.C6_sinval_queue_wrap;
    const sinvalAas = s.wait_sinval_aas ?? null;
    const catDead = s.catalog_dead_tuples ?? null;
    const longTx = s.longest_tx_seconds ?? null;

    let status: ItemStatus = "unknown";
    if ((sinvalAas ?? 0) >= 1.0) status = "firing";
    else if ((sinvalAas ?? 0) >= 0.2) status = "critical";
    else if ((catDead ?? 0) >= 500_000 && (longTx ?? 0) >= 300) status = "armed";
    else if (sinvalAas !== null || catDead !== null) status = "safe";

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: sinvalAas,
      limit_value: 1.0,
      utilization_pct: pct(sinvalAas, 1.0),
      summary:
        status === "unknown"
          ? "SInval wait events / catalog churn metrics not available."
          : `LWLock:SInval AAS=${sinvalAas?.toFixed(2) ?? "n/a"}, catalog dead tuples=${catDead?.toLocaleString() ?? "n/a"}, longest TX=${longTx !== null ? `${Math.round(longTx)}s` : "n/a"}.`,
      ...buildWaitAasForecast(ts.wait_sinval_aas_daily_peak, sinvalAas),
      precursors: [
        ...(catDead !== null
          ? [{ name: "DDL / temp-table catalog churn", current: catDead, threshold: 500_000, triggered: catDead >= 500_000 }]
          : []),
        ...(longTx !== null
          ? [{ name: "Long-running TX pinning SInval buffer", current: `${Math.round(longTx)}s`, threshold: "300s", triggered: longTx >= 300 }]
          : []),
      ],
      evidence: { wait_sinval_aas: sinvalAas, catalog_dead_tuples: catDead, longest_tx_seconds: longTx },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Stop high-rate CREATE TEMP TABLE and DDL/ANALYZE bursts while long transactions are open.",
        "Watch for episodic %sys CPU spikes caused by InvalidateSystemCaches() thundering herds.",
      ],
    });
  }

  // =========================================================================
  // C7: MultiXact SLRU Contention Cliff
  // =========================================================================
  {
    const meta = CATALOG.C7_multixact_slru;
    const hitRatio = s.multixact_slru_hit_ratio ?? null;
    const waitAas = s.wait_multixact_slru_aas ?? null;

    let status: ItemStatus = "unknown";
    if ((waitAas ?? 0) >= 1.0) status = "firing";
    else if ((waitAas ?? 0) >= 0.3 || (hitRatio !== null && hitRatio < 90)) status = "critical";
    else if (hitRatio !== null && hitRatio < 97) status = "warning";
    else if (hitRatio !== null || waitAas !== null) status = "safe";

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: hitRatio,
      limit_value: 100,
      utilization_pct: hitRatio !== null ? Number((100 - hitRatio).toFixed(2)) : null,
      summary:
        status === "unknown"
          ? "MultiXact SLRU hit ratio and wait events not available."
          : `MultiXact SLRU hit ratio=${hitRatio !== null ? `${hitRatio.toFixed(2)}%` : "n/a"}, MultiXact SLRU wait AAS=${waitAas?.toFixed(2) ?? "n/a"}.`,
      ...buildWaitAasForecast(ts.wait_multixact_slru_aas_daily_peak, waitAas),
      precursors:
        hitRatio !== null
          ? [{ name: "MultiXact SLRU hit ratio", current: `${hitRatio.toFixed(1)}%`, threshold: ">= 97%", triggered: hitRatio < 97 }]
          : [],
      evidence: { multixact_slru_hit_ratio: hitRatio, wait_multixact_slru_aas: waitAas },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Throttle concurrent FK backfills targeting hot parent rows.",
        pgMajor >= 18
          ? "Increase multixact_offset_buffers and multixact_member_buffers."
          : "Upgrade to PG17+ (SLRU banks) / PG18+ (configurable MultiXact SLRU buffers).",
      ],
    });
  }

  // =========================================================================
  // C8: Disk I/O Saturation Cliff
  // =========================================================================
  {
    const meta = CATALOG.C8_disk_io_saturation;
    const iopsPct = s.disk_iops_utilization_pct ?? null;
    const tpPct = s.disk_throughput_utilization_pct ?? null;
    const maxIoPct =
      iopsPct !== null && tpPct !== null
        ? Math.max(iopsPct, tpPct)
        : iopsPct ?? tpPct;
    const forecast = ts.disk_iops_utilization_pct_daily_max?.length
      ? forecastTimeToLimit(ts.disk_iops_utilization_pct_daily_max, {
          limit: 85,
          sinceTs,
          aggregation: "max",
          metricClass: "periodic_load",
          checkId: "C8",
          minDaysForForecast: 28,
          includeConePoints: includeCone,
        })
      : null;

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status: statusFromRunwayAndPct(maxIoPct, forecast, 65, 80),
      unit: meta.unit,
      current_value: maxIoPct,
      limit_value: 100,
      utilization_pct: maxIoPct,
      summary:
        maxIoPct !== null
          ? `Peak disk I/O utilization is ${maxIoPct.toFixed(1)}% (IOPS=${iopsPct?.toFixed(1) ?? "n/a"}%, throughput=${tpPct?.toFixed(1) ?? "n/a"}%).`
          : "Host disk IOPS / provisioned throughput metrics not available (requires host-stats).",
      forecast,
      precursors: [],
      evidence: {
        disk_iops_utilization_pct: iopsPct,
        disk_throughput_utilization_pct: tpPct,
        disk_read_latency_ms: s.disk_read_latency_ms ?? null,
        disk_write_latency_ms: s.disk_write_latency_ms ?? null,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Attribute top physical reads/writes via pg_stat_statements (shared_blks_read, temp_blks_written) and checkpointer metrics.",
        "Raise provisioned IOPS/throughput before sustained peak crosses 75-80%.",
      ],
    });
  }

  // =========================================================================
  // C9: Single-Threaded Replica WAL Apply & Large DROP Stall
  // =========================================================================
  {
    const meta = CATALOG.C9_replica_apply_saturation;
    const lagBytes = s.max_replay_lag_bytes ?? null;
    const lagSec = s.max_replay_lag_seconds ?? null;
    const bigTables = s.tables_gte_500gib ?? 0;

    let status: ItemStatus = "unknown";
    if ((lagSec ?? 0) >= 60 || (lagBytes ?? 0) >= 5 * GIB) status = "critical";
    else if ((lagSec ?? 0) >= 10 || (lagBytes ?? 0) >= GIB) status = "warning";
    else if (bigTables > 0) status = "watch";
    else if (lagBytes !== null || lagSec !== null) status = "safe";

    const precursors: PrecursorSignal[] = [];
    if (bigTables > 0) {
      precursors.push({
        name: "Tables >= 500 GiB (large DROP TABLE standby stall hazard)",
        current: bigTables,
        threshold: 1,
        triggered: true,
        detail: "Dropping multi-TiB tables unlinks millions of extents synchronously on single-threaded standby replay.",
      });
    }

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: lagBytes,
      limit_value: 5 * GIB,
      utilization_pct: pct(lagBytes, 5 * GIB),
      summary:
        lagBytes !== null || bigTables > 0
          ? `Max standby replay lag: ${lagBytes !== null ? formatGiB(lagBytes) : "n/a"} (${lagSec !== null ? `${lagSec.toFixed(1)}s` : "n/a"}); ${bigTables} table(s) >= 500 GiB.`
          : "No active streaming standbys or replay lag metrics available.",
      // Replay lag is a queueing/incident cliff (single-threaded apply stall), not linear multi-year drift.
      forecast: null,
      precursors,
      evidence: { max_replay_lag_bytes: lagBytes, max_replay_lag_seconds: lagSec, tables_gte_500gib: bigTables },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Throttle bulk writes/backfills so primary WAL rate stays below single-threaded standby replay speed.",
        "For tables >= 500 GiB, avoid raw DROP TABLE on busy replicas — use incremental lazy-drop (delete from physical end + VACUUM) to prevent multi-minute replay stalls.",
      ],
    });
  }

  // =========================================================================
  // C10: Autovacuum Worker & Throughput Saturation
  // =========================================================================
  {
    const meta = CATALOG.C10_autovacuum_saturation;
    const active = s.autovacuum_active_workers ?? null;
    const maxW = s.autovacuum_max_workers ?? null;
    const blocked = s.autovacuum_blocked_count ?? 0;
    const blockedMaxWaitSec = s.autovacuum_blocked_max_wait_sec ?? null;
    const overdue = s.autovacuum_max_overdue_factor ?? null;
    const aggr7dHours = s.aggressive_autovacuum_7d_hours ?? null;
    const aggrMaxRunHours = s.aggressive_autovacuum_max_run_hours ?? null;
    const aggrPhase3Share = s.aggressive_autovacuum_phase3_share ?? null;
    const aggrActiveHours = s.aggressive_autovacuum_active_hours ?? null;
    const xidAge = s.max_xid_age ?? null;
    const util = pct(active, maxW);

    const hasAnySignal =
      util !== null ||
      s.autovacuum_blocked_count != null ||
      blockedMaxWaitSec !== null ||
      overdue !== null ||
      aggr7dHours !== null ||
      aggrMaxRunHours !== null ||
      aggrActiveHours !== null;

    let status: ItemStatus = "unknown";
    if (hasAnySignal) {
      const isFiring =
        (util !== null && util >= 98) ||
        (active !== null && maxW !== null && maxW > 0 && active >= maxW && (overdue ?? 0) >= 5) ||
        (blockedMaxWaitSec ?? 0) >= 300;
      const isCritical =
        (util !== null && util >= 95) ||
        ((aggrMaxRunHours ?? 0) >= 12 &&
          ((util ?? 0) >= 50 ||
            (overdue ?? 0) >= 3 ||
            (xidAge ?? 0) >= 500_000_000 ||
            blocked > 0 ||
            ((aggr7dHours ?? 0) >= 48 && (aggrPhase3Share ?? 0) >= 0.65))) ||
        ((aggrActiveHours ?? 0) >= 6 &&
          (aggrPhase3Share ?? 0) >= 0.8 &&
          (aggr7dHours ?? 0) >= 24);
      const isWarning =
        (util !== null && util >= 75) ||
        blocked > 0 ||
        (overdue ?? 0) >= 5 ||
        (aggr7dHours ?? 0) >= 24 ||
        ((aggrMaxRunHours ?? 0) >= 4 && (aggrPhase3Share ?? 0) >= 0.7);
      const isWatch =
        (util !== null && util >= 75 * 0.7) ||
        (aggr7dHours ?? 0) >= 6 ||
        ((aggrPhase3Share ?? 0) >= 0.7 && (aggr7dHours ?? 0) >= 2);

      if (isFiring) status = "firing";
      else if (isCritical) status = "critical";
      else if (isWarning) status = "warning";
      else if (isWatch) status = "watch";
      else status = "safe";
    }

    const precursors: PrecursorSignal[] = [];
    if (blocked > 0 || (blockedMaxWaitSec !== null && blockedMaxWaitSec > 0)) {
      precursors.push({
        name: "Blocked autovacuum workers",
        current:
          blockedMaxWaitSec !== null && blockedMaxWaitSec > 0
            ? `${blocked} (max ${Math.round(blockedMaxWaitSec)}s)`
            : blocked,
        threshold: blockedMaxWaitSec !== null && blockedMaxWaitSec >= 300 ? ">= 1 (firing >= 300s)" : 1,
        triggered: blocked > 0 || (blockedMaxWaitSec ?? 0) >= 300,
      });
    }
    if (overdue !== null) {
      precursors.push({
        name: "Max autovacuum overdue factor",
        current: Number(overdue.toFixed(1)),
        threshold: 5,
        triggered: overdue >= 5,
      });
    }
    if (aggr7dHours !== null && aggr7dHours > 0) {
      precursors.push({
        name: "Aggressive autovacuum (7d)",
        current: `${Number(aggr7dHours.toFixed(1))}h`,
        threshold: "6h (watch) / 24h (warning)",
        triggered: aggr7dHours >= 6,
      });
    }
    if (aggrMaxRunHours !== null && aggrMaxRunHours > 0) {
      precursors.push({
        name: "Longest aggressive autovacuum run",
        current: `${Number(aggrMaxRunHours.toFixed(1))}h`,
        threshold: "4h (with Phase 3) / 12h",
        triggered:
          aggrMaxRunHours >= 12 || (aggrMaxRunHours >= 4 && (aggrPhase3Share ?? 0) >= 0.7),
      });
    }
    if (aggrPhase3Share !== null && (aggr7dHours ?? 0) > 0) {
      precursors.push({
        name: "Phase 3 index-vacuum share",
        current: `${Math.round(aggrPhase3Share * 100)}%`,
        threshold: "70%",
        triggered: aggrPhase3Share >= 0.7 && (aggr7dHours ?? 0) >= 2,
      });
    }

    const aggrSummarySuffix =
      aggr7dHours !== null && aggr7dHours > 0
        ? ` Aggressive autovacuum ran ${aggr7dHours.toFixed(1)}h over 7d (max run ${aggrMaxRunHours !== null ? `${aggrMaxRunHours.toFixed(1)}h` : "n/a"}${aggrPhase3Share !== null ? `, Phase 3 ${Math.round(aggrPhase3Share * 100)}%` : ""}).`
        : "";

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: util,
      limit_value: 100,
      utilization_pct: util,
      summary:
        active !== null && maxW !== null
          ? `${active}/${maxW} autovacuum workers active (${util}%), ${blocked} blocked${blockedMaxWaitSec ? ` (max ${Math.round(blockedMaxWaitSec)}s)` : ""}, max overdue factor=${overdue?.toFixed(1) ?? "n/a"}.${aggrSummarySuffix}`
          : hasAnySignal
            ? status === "safe"
              ? `Autovacuum telemetry snapshot: ${blocked} blocked${blockedMaxWaitSec ? ` (max ${Math.round(blockedMaxWaitSec)}s)` : ""}, max overdue factor=${overdue?.toFixed(1) ?? "n/a"}.${aggrSummarySuffix}`
              : `Autovacuum pressure detected: ${blocked} blocked${blockedMaxWaitSec ? ` (max ${Math.round(blockedMaxWaitSec)}s)` : ""}, max overdue factor=${overdue?.toFixed(1) ?? "n/a"}.${aggrSummarySuffix}`
            : "Autovacuum worker metrics not available.",
      // Autovacuum saturation is a worker-pool queueing cliff, not linear multi-year drift.
      forecast: null,
      precursors,
      evidence: {
        active_workers: active,
        max_workers: maxW,
        blocked_count: blocked,
        blocked_max_wait_sec: blockedMaxWaitSec,
        max_overdue_factor: overdue,
        aggressive_autovacuum_7d_hours: aggr7dHours,
        aggressive_autovacuum_max_run_hours: aggrMaxRunHours,
        aggressive_autovacuum_phase3_share: aggrPhase3Share,
        aggressive_autovacuum_active_hours: aggrActiveHours,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Drop unused and duplicate indexes on large tables to shorten Phase 3 index-vacuum scans during aggressive autovacuum.",
        pgMajor >= 16
          ? "Raise autovacuum_vacuum_cost_limit and vacuum_buffer_usage_limit (e.g. 64 MiB to 256 MiB on large-index tables) before adding more workers."
          : "Raise autovacuum_vacuum_cost_limit before adding more workers.",
        pgMajor >= 17
          ? "Increase autovacuum_work_mem (Postgres 17+ TidStore radix tree removes the 1 GiB dead-TID cap) to reduce repeated index-vacuum passes."
          : "Increase autovacuum_work_mem (capped at 1 GiB per worker on Postgres 16 and earlier; falls back to maintenance_work_mem when -1) to reduce repeated index-vacuum passes.",
        pgMajor >= 18
          ? "Set autovacuum_worker_slots (restart-time ceiling) so autovacuum_max_workers can be adjusted online via reload up to autovacuum_worker_slots."
          : "Increase autovacuum_max_workers on large multi-table databases once I/O headroom allows.",
      ],
    });
  }

  // =========================================================================
  // C11: lock_timeout / deadlock_timeout & ACCESS EXCLUSIVE Pileup
  // =========================================================================
  {
    const meta = CATALOG.C11_lock_timeout_pileup;
    const lockT = cfg.lock_timeout_ms ?? null;
    const deadT = cfg.deadlock_timeout_ms ?? null;
    const blocksAutovacCancel = lockT !== null && deadT !== null && lockT > 0 && lockT <= deadT;
    const isExactTie = lockT !== null && deadT !== null && lockT > 0 && lockT === deadT;
    const lockRelAas = s.wait_lock_relation_aas ?? null;
    const ddlBlockedActiveMs = s.autovacuum_ddl_blocked_active_ms ?? null;
    const ddlBlockedActiveMode = s.autovacuum_ddl_blocked_active_mode ?? null;
    const ddlBlockedMax7dMs = s.autovacuum_ddl_blocked_max_7d_ms ?? null;

    const activeBlockingDdl =
      ddlBlockedActiveMs !== null &&
      ddlBlockedActiveMs >= 600_000 &&
      (ddlBlockedActiveMode === null ||
        SHARE_UPDATE_EXCLUSIVE_CONFLICTS.has(ddlBlockedActiveMode));
    const recentBlockingDdl7d = ddlBlockedMax7dMs !== null && ddlBlockedMax7dMs >= 600_000;

    let status: ItemStatus = "unknown";
    if ((lockRelAas ?? 0) >= 2.0 || activeBlockingDdl) status = "firing";
    else if (blocksAutovacCancel) status = "armed";
    else if (lockT === 0 || recentBlockingDdl7d) status = "watch";
    else if (lockT !== null && deadT !== null) status = "safe";
    else if (ddlBlockedActiveMs !== null || ddlBlockedMax7dMs !== null) status = "safe";

    const precursors: PrecursorSignal[] = [];
    if (blocksAutovacCancel) {
      precursors.push({
        name: "lock_timeout <= deadlock_timeout (autovacuum cancel blocked)",
        current: `${lockT}ms ${isExactTie ? "==" : "<"} ${deadT}ms`,
        threshold: "lock_timeout > deadlock_timeout",
        triggered: true,
      });
    }
    if (activeBlockingDdl || recentBlockingDdl7d) {
      const peakMs = Math.max(activeBlockingDdl ? ddlBlockedActiveMs! : 0, ddlBlockedMax7dMs ?? 0);
      precursors.push({
        name: "Autovacuum-blocked DDL/REINDEX wait",
        current: formatWaitDurationMs(peakMs),
        threshold: "10m",
        triggered: true,
        detail: activeBlockingDdl
          ? `Active ${ddlBlockedActiveMode ?? "DDL"} wait (${Math.round(ddlBlockedActiveMs! / 1000)}s) behind autovacuum ShareUpdateExclusiveLock`
          : `Max 7d wait (${Math.round(ddlBlockedMax7dMs! / 1000)}s) behind autovacuum ShareUpdateExclusiveLock`,
      });
    }

    const fmtTimeoutMs = (v: number | null): string => (v !== null ? `${v}ms` : "n/a");

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: lockT,
      limit_value: deadT,
      utilization_pct: null,
      summary: activeBlockingDdl
        ? `Active DDL/REINDEX (${ddlBlockedActiveMode ?? "exclusive lock"}) blocked ${formatWaitDurationMs(ddlBlockedActiveMs!)} behind autovacuum ShareUpdateExclusiveLock.`
        : blocksAutovacCancel
          ? `Hazard: lock_timeout (${lockT}ms) ${isExactTie ? "==" : "<"} deadlock_timeout (${deadT}ms) -- DDL aborts BEFORE canceling regular autovacuum!`
          : recentBlockingDdl7d
            ? `DDL/REINDEX waited ${formatWaitDurationMs(ddlBlockedMax7dMs!)} behind autovacuum in the last 7d (lock_timeout=${fmtTimeoutMs(lockT)}, deadlock_timeout=${fmtTimeoutMs(deadT)}).`
            : lockT === 0
              ? `lock_timeout is 0 (disabled) while deadlock_timeout=${fmtTimeoutMs(deadT)} -- blocked ACCESS EXCLUSIVE DDL can cause O(T^2) OLTP pileup.`
              : lockT !== null
                ? `lock_timeout=${fmtTimeoutMs(lockT)}, deadlock_timeout=${fmtTimeoutMs(deadT)}.`
                : "lock_timeout / deadlock_timeout settings not available.",
      forecast: null,
      precursors,
      evidence: {
        lock_timeout_ms: lockT,
        deadlock_timeout_ms: deadT,
        wait_lock_relation_aas: lockRelAas,
        autovacuum_ddl_blocked_active_ms: ddlBlockedActiveMs,
        autovacuum_ddl_blocked_active_mode: ddlBlockedActiveMode,
        autovacuum_ddl_blocked_max_7d_ms: ddlBlockedMax7dMs,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Never set lock_timeout <= deadlock_timeout; use e.g. lock_timeout = 2s-3s with deadlock_timeout = 1s (with retry loop) so regular autovacuum gets canceled cleanly.",
        "Avoid running DDL or REINDEX during anti-wraparound autovacuum, because Postgres does not auto-cancel wraparound vacuum.",
        "Never run DDL without a low lock_timeout on busy tables.",
      ],
    });
  }

  // =========================================================================
  // C12: Buffer Eviction & work_mem OOM Cliff
  // =========================================================================
  {
    const meta = CATALOG.C12_memory_buffer_eviction;
    const totalRam = s.host_memory_total_bytes ?? null;
    const sharedBuf = cfg.shared_buffers_bytes ?? null;
    const workMem = cfg.work_mem_bytes ?? null;
    const maxConn = cfg.max_connections ?? null;
    const swapUsed = s.host_swap_used_bytes ?? null;

    // Conservative peak work_mem envelope (assume 2 sort/hash nodes per active backend at 50% max_connections)
    const worstCaseRam =
      sharedBuf !== null && workMem !== null && maxConn !== null
        ? sharedBuf + workMem * maxConn * 1.5
        : null;
    const util = pct(worstCaseRam, totalRam);

    let status = statusFromRunwayAndPct(util, null, 75, 95);
    if ((swapUsed ?? 0) > 256 * 1024 ** 2 && (status === "safe" || status === "watch" || status === "unknown")) status = "warning";

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: util,
      limit_value: 100,
      utilization_pct: util,
      summary:
        util !== null
          ? `Estimated shared_buffers + peak work_mem envelope is ${util}% of host RAM (${formatGiB(worstCaseRam!)} / ${formatGiB(totalRam!)}).`
          : "Host total RAM or memory settings not available.",
      forecast: null,
      precursors: [
        ...(swapUsed !== null && swapUsed > 256 * 1024 ** 2
          ? [{ name: "OS swap in use", current: formatGiB(swapUsed), threshold: "256 MiB", triggered: true }]
          : []),
      ],
      evidence: {
        shared_buffers_bytes: sharedBuf,
        work_mem_bytes: workMem,
        max_connections: maxConn,
        host_memory_total_bytes: totalRam,
        host_swap_used_bytes: swapUsed,
        client_backend_evictions_rate: s.client_backend_evictions_rate ?? null,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Cap active concurrency via PgBouncer so active_backends × work_mem cannot trigger Linux OOM killer.",
        "Inspect pg_stat_io client backend evictions vs bgwriter.maxwritten_clean to detect working-set eviction storms.",
      ],
    });
  }

  // =========================================================================
  // C13: WALInsert Lock & Checkpoint Storm Cliff
  // =========================================================================
  {
    const meta = CATALOG.C13_wal_insert_checkpoint;
    const walAas = s.wait_wal_insert_aas ?? null;
    const reqRatio = s.checkpoint_requested_ratio ?? null;
    const waitForecast = buildWaitAasForecast(ts.wait_wal_insert_aas_daily_peak, walAas);
    const validDailyPeaks = (ts.wait_wal_insert_aas_daily_peak ?? [])
      .filter((p) => Number.isFinite(p.ts) && Number.isFinite(p.value) && (sinceTs === null || p.ts >= sinceTs))
      .sort((a, b) => a.ts - b.ts);
    const observedPts = waitForecast.forecast?.observed_points;
    const latestPeakAas: number | null =
      observedPts && observedPts.length > 0
        ? observedPts[observedPts.length - 1].value
        : validDailyPeaks.length > 0
          ? validDailyPeaks[validDailyPeaks.length - 1].value
          : null;
    const maxPeakAas: number | null =
      validDailyPeaks.length > 0
        ? validDailyPeaks.reduce((m, p) => (p.value > m ? p.value : m), validDailyPeaks[0].value)
        : observedPts && observedPts.length > 0
          ? observedPts.reduce((m, p) => (p.value > m ? p.value : m), observedPts[0].value)
          : null;
    const effectivePeakAas: number | null =
      walAas !== null || latestPeakAas !== null
        ? Math.max(walAas ?? 0, latestPeakAas ?? 0)
        : null;

    let status: ItemStatus = "unknown";
    if (effectivePeakAas !== null && effectivePeakAas >= 2.0) status = "firing";
    else if ((effectivePeakAas ?? 0) >= 0.5 || (reqRatio ?? 0) >= 0.5) status = "warning";
    else if ((reqRatio ?? 0) >= 0.2) status = "watch";
    else if (effectivePeakAas !== null || reqRatio !== null) status = "safe";

    const utilizationPct =
      vcpus && effectivePeakAas !== null && effectivePeakAas >= 0.5
        ? pct(effectivePeakAas, vcpus)
        : reqRatio !== null
          ? Number((reqRatio * 100).toFixed(1))
          : null;

    let summary: string;
    if (status === "unknown") {
      summary = "WALInsert/WALWrite/WALBufMapping wait events / checkpointer requested ratio not available.";
    } else if (effectivePeakAas !== null && (walAas === null || effectivePeakAas > walAas + 1e-6)) {
      const detailParts: string[] = [];
      if (walAas !== null) detailParts.push(`last 3h=${walAas.toFixed(2)}`);
      if (maxPeakAas !== null && maxPeakAas > effectivePeakAas) {
        const spanDays =
          waitForecast.forecast && waitForecast.forecast.history_days >= 1
            ? Math.round(waitForecast.forecast.history_days)
            : null;
        detailParts.push(`${spanDays ? `${spanDays}d` : "window"} max=${maxPeakAas.toFixed(1)}`);
      }
      const detailCore = detailParts.join(", ");
      const detailSuffix = vcpus ? `${detailCore ? " " : ""}vs ${vcpus} vCPUs` : "";
      const detailParen = detailCore || detailSuffix ? ` (${detailCore}${detailSuffix})` : "";
      summary = `LWLock:WALInsert/WALWrite/WALBufMapping peak AAS=${effectivePeakAas.toFixed(2)}${detailParen}; requested checkpoint share=${reqRatio !== null ? `${(reqRatio * 100).toFixed(1)}%` : "n/a"}.`;
    } else {
      summary = `Requested checkpoint share=${reqRatio !== null ? `${(reqRatio * 100).toFixed(1)}%` : "n/a"}, LWLock:WALInsert/WALWrite/WALBufMapping peak AAS=${effectivePeakAas !== null ? `${effectivePeakAas.toFixed(2)}${vcpus ? ` vs ${vcpus} vCPUs` : ""}` : "n/a"}.`;
    }

    const precursors: PrecursorSignal[] =
      status === "unknown"
        ? []
        : [
            {
              name: "LWLock:WALInsert/WALWrite/WALBufMapping peak AAS",
              current: effectivePeakAas !== null ? Number(effectivePeakAas.toFixed(2)) : "n/a",
              threshold: 0.5,
              triggered: (effectivePeakAas ?? 0) >= 0.5,
            },
            {
              name: "Requested checkpoint share",
              current: reqRatio !== null ? `${(reqRatio * 100).toFixed(1)}%` : "n/a",
              threshold: "50%",
              triggered: (reqRatio ?? 0) >= 0.5,
            },
          ];

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: reqRatio,
      limit_value: 1,
      utilization_pct: utilizationPct,
      summary,
      ...waitForecast,
      precursors,
      evidence: {
        wait_wal_insert_aas: walAas,
        wait_wal_insert_aas_latest_daily_peak: latestPeakAas,
        wait_wal_insert_aas_max_daily_peak: maxPeakAas,
        checkpoint_requested_ratio: reqRatio,
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Increase max_wal_size and set checkpoint_completion_target = 0.9 so checkpoints are timed, not WAL-forced.",
        "Enable wal_compression (lz4 or zstd on PG15+) to shrink full-page image volume.",
      ],
    });
  }

  // =========================================================================
  // C14: Invalid Indexes Blocking HOT Updates
  // =========================================================================
  {
    const meta = CATALOG.C14_invalid_indexes_hot;
    const count = s.invalid_indexes_count ?? null;
    const bytes = s.invalid_indexes_bytes ?? 0;

    let status: ItemStatus = "unknown";
    if (count !== null) {
      status = count > 0 ? "warning" : "safe";
    }

    items.push({
      id: meta.id,
      title: meta.title,
      kind: meta.kind,
      category: meta.category,
      predictability_class: meta.predictability_class,
      status,
      unit: meta.unit,
      current_value: count,
      limit_value: 0,
      utilization_pct: null,
      summary:
        count !== null
          ? count > 0
            ? `${count} invalid index(es) (${formatGiB(bytes)})${s.invalid_index_names && s.invalid_index_names.length > 0 ? ` — e.g. ${s.invalid_index_names.slice(0, 3).join(", ")}` : ""} actively maintained on every write and blocking HOT updates.`
            : "No invalid indexes found."
          : "pg_invalid_indexes metric not available.",
      forecast: null,
      precursors: [],
      evidence: {
        invalid_indexes_count: count,
        invalid_indexes_bytes: bytes,
        ...(s.invalid_index_names && s.invalid_index_names.length > 0
          ? { invalid_index_names: s.invalid_index_names.slice(0, 10) }
          : {}),
      },
      reclaim_simulation: null,
      version_insight: meta.buildVersionInsight(pgMajor),
      remediation: [
        "Drop every invalid index immediately with DROP INDEX CONCURRENTLY and recreate cleanly if needed.",
      ],
    });
  }

  // Ensure every item has an explicit soft_limit_value (default 75% of limit for Class A/B)
  for (const item of items) {
    if (item.soft_limit_value === undefined) {
      item.soft_limit_value =
        (item.predictability_class === "A" || item.predictability_class === "B") &&
        item.limit_value !== null &&
        item.limit_value > 0
          ? Number((item.limit_value * 0.75).toPrecision(4))
          : null;
    }
  }

  // Sort by urgency rank, then soonest active breach p50, then highest utilization
  items.sort((a, b) => {
    const rDiff = STATUS_RANK[a.status] - STATUS_RANK[b.status];
    if (rDiff !== 0) return rDiff;
    const aDays =
      a.forecast && !isRunwaySuppressedByCap(a.forecast)
        ? (a.forecast.days_to_limit_p50 ?? Number.POSITIVE_INFINITY)
        : Number.POSITIVE_INFINITY;
    const bDays =
      b.forecast && !isRunwaySuppressedByCap(b.forecast)
        ? (b.forecast.days_to_limit_p50 ?? Number.POSITIVE_INFINITY)
        : Number.POSITIVE_INFINITY;
    if (aDays !== bDays) return aDays - bDays;
    return (b.utilization_pct ?? -1) - (a.utilization_pct ?? -1);
  });

  // Compute summary (exclude non-imminent calendar_capped checks from soonest_breach_id)
  let soonestId: string | null = null;
  let soonestDays: number | null = null;
  const counts: Record<ItemStatus, number> = {
    firing: 0,
    critical: 0,
    armed: 0,
    warning: 0,
    watch: 0,
    safe: 0,
    unknown: 0,
  };
  for (const item of items) {
    counts[item.status]++;
    const f = item.forecast;
    const d = f && !isRunwaySuppressedByCap(f) ? (f.days_to_limit_p50 ?? null) : null;
    if (d !== null && d < 3650 && (soonestDays === null || d < soonestDays)) {
      soonestDays = d;
      soonestId = item.id;
    }
  }

  return {
    schema_version: "cliffs-and-walls/v1",
    generated_at: new Date().toISOString(),
    source: input.source,
    target: {
      project: input.project,
      instance_id: input.instance_id,
      database: input.database,
      pg_version: input.pg_version,
      pg_major: pgMajor,
      platform: input.platform,
      history_days: maxHistoryDays,
    },
    summary: {
      total: items.length,
      firing: counts.firing,
      critical: counts.critical,
      armed: counts.armed,
      warning: counts.warning,
      watch: counts.watch,
      safe: counts.safe,
      unknown: counts.unknown,
      soonest_breach_id: soonestId,
      soonest_breach_days_p50: soonestDays,
    },
    items,
  };
}
