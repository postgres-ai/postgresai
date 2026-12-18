/**
 * Shared types and canonical JSON contract for PostgresAI Cliffs & Walls v2.
 *
 * Used identically by:
 *   - `npx pgai cliffs` (CLI)
 *   - `pgai mcp start` (MCP tools)
 *   - Console UI v2 (platform-all)
 */

export type WallOrCliffKind = "wall" | "cliff";

/**
 * Honest predictability classification:
 *   A - Monotonic runway (smooth fill toward hard ceiling; forecastable calendar ETA)
 *   B - Threshold proximity (p95/p99 metric approaching a performance cliff)
 *   C - Compound / triggered cliff (precursor readiness score, never a fake calendar date)
 *   D - Structural / config hazard (deterministic instant audit, 0d history needed)
 */
export type PredictabilityClass = "A" | "B" | "C" | "D";

export type ItemStatus =
  | "firing"
  | "critical"
  | "armed"
  | "warning"
  | "watch"
  | "safe"
  | "unknown";

export type DataQuality = "instant" | "insufficient" | "early" | "medium" | "high";

export type ForecastMetricClass = "acute_burn" | "cumulative_wall" | "periodic_load";

export type CloudPlatform =
  | "aws_rds"
  | "aws_aurora"
  | "gcp_cloudsql"
  | "supabase"
  | "azure_flex"
  | "self_hosted";

export type ItemCategory =
  | "storage"
  | "counters"
  | "locks"
  | "slru"
  | "io"
  | "replication"
  | "memory"
  | "schema"
  | "maintenance";

export interface TimeSeriesPoint {
  /** Unix timestamp in milliseconds */
  ts: number;
  value: number;
}

export interface ObservedSeriesPoint {
  /** ISO date (YYYY-MM-DD) */
  date: string;
  ts: number;
  value: number;
  /** Model fitted trend (or weekly peak envelope) value at this historical timestamp */
  fitted?: number;
}

export interface ForecastConePoint {
  /** ISO date (YYYY-MM-DD) */
  date: string;
  ts: number;
  p10: number;
  p50: number;
  p90: number;
}

export interface CompoundGrowthEstimate {
  /** Daily compound growth percentage (e.g. 0.34 for +0.34%/day) */
  daily_growth_pct: number;
  /** Estimated days for usage to double at the observed compound rate */
  doubling_days: number;
  /** Days until hard limit if compound growth continues */
  days_to_limit: number | null;
  /** Projected ISO date (YYYY-MM-DD, UTC) when compound trajectory hits the hard limit */
  breach_date: string | null;
}

export interface ForecastResult {
  history_days: number;
  regime_days: number;
  sample_count: number;
  /** Minimum history days required by this check's timescale profile before emitting an ETA */
  min_days_required?: number;
  /** Sampling granularity actually used by the forecaster */
  granularity?: "hourly" | "daily";
  /** Statistical model used for point forecast and 80% prediction interval */
  model_name?:
    | "drift_rw"
    | "ar1_trend"
    | "hourly_burn"
    | "rate_ensemble"
    | "retention_envelope"
    | "weekly_peak_envelope"
    | "sawtooth_cycle"
    | "creeping_retention";
  /** Metric class governing history gates, horizon cap, and model dispatch */
  metric_class?: ForecastMetricClass;
  /** Maximum trustworthy calendar projection horizon (days) based on observed history */
  horizon_cap_days?: number | null;
  /** True when median ETA exceeds horizon_cap_days (breach dates suppressed; raw days_to_limit_p50 kept) */
  calendar_capped?: boolean;
  /** True when 80% prediction cone width >= limit at evaluation horizon d = min(90, p50 ?? 90) */
  wide_cone_suppressed?: boolean;
  /** True when conservative p10 breach date and p10 runway status escalation are suppressed */
  p10_suppressed?: boolean;
  /** Detected autovacuum freeze cycle gap in days (W4 sawtooth_cycle) */
  freeze_gap_days?: number | null;
  /** Observed positive-increment XID burn rate per day (W4 sawtooth_cycle) */
  xid_burn_per_day?: number | null;
  /** Short plain-English badge describing the active forecast regime (no DS jargon) */
  model_badge?: string | null;
  /** Plain-English explanation of how the forecast was built (no DS jargon) */
  model_explanation?: string | null;
  changepoint_detected: boolean;
  changepoint_date: string | null;
  seasonal_adjusted: boolean;
  data_quality: DataQuality;
  slope_per_day: number | null;
  /** Conservative (earliest) days to hard limit at 80% upper bound */
  days_to_limit_p10: number | null;
  /** Expected (median) days to hard limit */
  days_to_limit_p50: number | null;
  /** Optimistic (latest) days to hard limit at 80% lower bound */
  days_to_limit_p90: number | null;
  breach_date_p10: string | null;
  breach_date_p50: string | null;
  breach_date_p90: string | null;
  /** Days to soft / action SLO threshold (when engineering work should start) */
  days_to_soft_limit_p50: number | null;
  soft_breach_date_p50: string | null;
  /** Optional compound (accelerating) growth estimate for multi-month growing series */
  compound_growth?: CompoundGrowthEstimate | null;
  confidence_note: string;
  observed_points?: ObservedSeriesPoint[];
  projected_points?: ForecastConePoint[];
}

export interface PrecursorSignal {
  name: string;
  current: number | string;
  threshold: number | string;
  triggered: boolean;
  detail?: string;
}

export interface ReclaimOption {
  id: string;
  label: string;
  reclaimable_bytes: number;
  extra_runway_days_p50: number | null;
}

export interface ReclaimSimulation {
  total_reclaimable_bytes: number;
  extra_runway_days_p50: number | null;
  options: ReclaimOption[];
}

export interface VersionInsight {
  pg_major: number;
  current_behavior: string;
  resolved_in_pg: number | null;
  upgrade_diffs: Record<number, string>;
}

export interface CliffAssessmentItem {
  id: string;
  title: string;
  kind: WallOrCliffKind;
  category: ItemCategory;
  predictability_class: PredictabilityClass;
  status: ItemStatus;
  unit: string;
  current_value: number | null;
  /** Soft / action SLO threshold (start mitigation before hitting hard wall) */
  soft_limit_value?: number | null;
  limit_value: number | null;
  utilization_pct: number | null;
  summary: string;
  forecast: ForecastResult | null;
  /** Optional unit/current/limit/soft-limit specific to forecast (e.g. wait-event AAS vs vCPUs) */
  forecast_unit?: string;
  forecast_current_value?: number | null;
  forecast_limit_value?: number | null;
  forecast_soft_limit_value?: number | null;
  precursors: PrecursorSignal[];
  evidence: Record<string, unknown>;
  reclaim_simulation: ReclaimSimulation | null;
  version_insight: VersionInsight;
  remediation: string[];
}

export interface CliffsReport {
  schema_version: "cliffs-and-walls/v1";
  generated_at: string;
  source: "monitoring_v4" | "monitoring_v3" | "direct_postgres";
  target: {
    project?: string;
    instance_id?: string;
    database?: string;
    pg_version: string;
    pg_major: number;
    platform: CloudPlatform;
    history_days: number;
  };
  summary: {
    total: number;
    firing: number;
    critical: number;
    armed: number;
    warning: number;
    watch: number;
    safe: number;
    unknown: number;
    soonest_breach_id: string | null;
    soonest_breach_days_p50: number | null;
  };
  items: CliffAssessmentItem[];
}

export interface UpgradeSimulationDiff {
  id: string;
  title: string;
  kind: WallOrCliffKind;
  current_status: ItemStatus;
  impact: "eliminated" | "improved" | "unchanged";
  explanation: string;
}

export interface UpgradeSimulationReport {
  from_pg_major: number;
  to_pg_major: number;
  eliminated_count: number;
  improved_count: number;
  diffs: UpgradeSimulationDiff[];
}
