/**
 * Regime-aware, zero-dependency time-series forecasting engine for Cliffs & Walls v2.
 *
 * Design goals:
 *   1. Deterministic and fast (<1 ms per series) in Node/Bun/Browser.
 *   2. Honest uncertainty: 80% prediction intervals (p10 / p50 / p90), never fake dates
 *      when history is too short (<7 days) or trend is flat/declining.
 *   3. Regime-aware: automatically detects step-downs (vacuum freeze resets, DROP TABLE,
 *      pg_repack) and fits only the active post-changepoint regime.
 *   4. Outlier-resistant: uses Theil-Sen median slope + weekly day-of-week seasonal
 *      adjustment when >=28 days of history exist.
 */

import type {
  DataQuality,
  ForecastConePoint,
  ForecastResult,
  ObservedSeriesPoint,
  TimeSeriesPoint,
} from "./types";

const MS_PER_DAY = 86_400_000;

/** One-sided 90% (80% two-sided) Student-t critical values by df */
function tCritical80(df: number): number {
  if (df <= 1) return 3.078;
  if (df === 2) return 1.886;
  if (df === 3) return 1.638;
  if (df === 4) return 1.533;
  if (df === 5) return 1.476;
  if (df <= 7) return 1.415;
  if (df <= 10) return 1.372;
  if (df <= 15) return 1.341;
  if (df <= 25) return 1.316;
  if (df <= 50) return 1.299;
  return 1.282;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function addDaysIso(baseMs: number, days: number): string {
  const clampedDays = Math.min(Math.max(0, Math.round(days)), 365 * 20);
  return new Date(baseMs + clampedDays * MS_PER_DAY).toISOString().slice(0, 10);
}

/**
 * Downsample raw points to at most one point per UTC day (using max or last).
 */
export function aggregateDaily(
  points: TimeSeriesPoint[],
  mode: "max" | "last" = "max",
): TimeSeriesPoint[] {
  const sorted = points
    .filter((p) => Number.isFinite(p.ts) && Number.isFinite(p.value))
    .sort((a, b) => a.ts - b.ts);
  if (sorted.length === 0) return [];

  const buckets = new Map<number, TimeSeriesPoint>();
  for (const p of sorted) {
    const dayKey = Math.floor(p.ts / MS_PER_DAY) * MS_PER_DAY;
    const prev = buckets.get(dayKey);
    if (!prev) {
      buckets.set(dayKey, { ts: p.ts, value: p.value });
    } else if (mode === "last") {
      buckets.set(dayKey, { ts: p.ts, value: p.value });
    } else if (p.value > prev.value) {
      buckets.set(dayKey, { ts: p.ts, value: p.value });
    }
  }
  return [...buckets.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, pt]) => pt);
}

/**
 * Detect the latest major downward step-change (e.g., vacuum freeze reset,
 * DROP TABLE, pg_repack) and return only the active post-changepoint regime.
 */
export function sliceLatestRegime(
  points: TimeSeriesPoint[],
  dropRatioThreshold = 0.15,
): { regime: TimeSeriesPoint[]; changepointDetected: boolean; changepointDate: string | null } {
  if (points.length < 3) {
    return { regime: points, changepointDetected: false, changepointDate: null };
  }

  let cutIndex = 0;
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1].value;
    const curr = points[i].value;
    if (prev > 0 && curr < prev * (1 - dropRatioThreshold)) {
      // Ignore single-point downward glitches that immediately rebound on the next day
      const next = i + 1 < points.length ? points[i + 1].value : null;
      if (next !== null && next >= prev * (1 - dropRatioThreshold)) {
        continue;
      }
      cutIndex = i;
    }
  }

  if (cutIndex > 0 && points.length - cutIndex >= 3) {
    const regime = points.slice(cutIndex);
    return {
      regime,
      changepointDetected: true,
      changepointDate: new Date(regime[0].ts).toISOString().slice(0, 10),
    };
  }
  return { regime: points, changepointDetected: false, changepointDate: null };
}

/**
 * Remove additive day-of-week seasonality when >= 28 daily points exist.
 */
function deseasonalizeWeekly(points: TimeSeriesPoint[]): {
  adjusted: TimeSeriesPoint[];
  applied: boolean;
} {
  if (points.length < 28) {
    return { adjusted: points, applied: false };
  }

  // First estimate rough linear trend via endpoints to center residuals
  const first = points[0];
  const last = points[points.length - 1];
  const spanDays = Math.max(1, (last.ts - first.ts) / MS_PER_DAY);
  const roughSlope = (last.value - first.value) / spanDays;

  const dowResiduals: number[][] = Array.from({ length: 7 }, () => []);
  for (const p of points) {
    const d = (p.ts - first.ts) / MS_PER_DAY;
    const resid = p.value - (first.value + roughSlope * d);
    const dow = new Date(p.ts).getUTCDay();
    dowResiduals[dow].push(resid);
  }

  const dowMedians = dowResiduals.map((arr) => (arr.length >= 2 ? median(arr) : 0));
  const meanEffect = dowMedians.reduce((a, b) => a + b, 0) / 7;
  const seasonal = dowMedians.map((m) => m - meanEffect);

  const adjusted = points.map((p) => {
    const dow = new Date(p.ts).getUTCDay();
    return { ts: p.ts, value: p.value - seasonal[dow] };
  });

  return { adjusted, applied: true };
}

/**
 * Compute Theil-Sen median slope (units per day) and median intercept.
 * Uses pairwise slopes; caps O(N^2) work cleanly for series > 120 points by striding.
 */
function theilSenSlope(points: TimeSeriesPoint[], t0Ms: number): {
  slopePerDay: number;
  intercept: number;
  slopeSe: number;
} {
  const n = points.length;
  const xs = points.map((p) => (p.ts - t0Ms) / MS_PER_DAY);
  const ys = points.map((p) => p.value);

  const slopes: number[] = [];
  const stride = n > 120 ? Math.ceil(n / 120) : 1;
  for (let i = 0; i < n; i += stride) {
    for (let j = i + stride; j < n; j += stride) {
      const dx = xs[j] - xs[i];
      if (dx > 1e-6) {
        slopes.push((ys[j] - ys[i]) / dx);
      }
    }
  }

  const slopePerDay = slopes.length > 0 ? median(slopes) : 0;
  const intercepts = xs.map((x, idx) => ys[idx] - slopePerDay * x);
  const intercept = median(intercepts);

  // Estimate slope standard error from residual variance around the robust line
  const xMean = xs.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  let rss = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - xMean;
    sxx += dx * dx;
    const err = ys[i] - (intercept + slopePerDay * xs[i]);
    rss += err * err;
  }

  const df = Math.max(1, n - 2);
  const sigma2 = rss / df;
  const slopeSe = sxx > 1e-9 ? Math.sqrt(sigma2 / sxx) : 0;

  return { slopePerDay, intercept, slopeSe };
}

export interface ForecastOptions {
  /** Hard threshold / wall value to forecast crossing against */
  limit: number;
  /** Optional soft / action SLO threshold (start engineering work before hitting wall) */
  softLimit?: number | null;
  /** Optional manual baseline override (Unix ms) — ignores samples before this timestamp */
  sinceTs?: number | null;
  /** Daily aggregation mode ("max" for peak/saturation, "last" for monotonic counters) */
  aggregation?: "max" | "last";
  /** Whether to detect step-down changepoints (default: true for "last", false for "max" weekly-cyclic peaks) */
  detectChangepoint?: boolean;
  /** Minimum regime days before emitting a calendar ETA (default: 7) */
  minDaysForForecast?: number;
  /** Whether to include projected cone points for charting */
  includeConePoints?: boolean;
  /** Horizon in days for projected cone points (default: 180) */
  coneHorizonDays?: number;
}

/**
 * Forecast when a time series will cross `limit` (and optional `softLimit`).
 */
export function forecastTimeToLimit(
  rawPoints: TimeSeriesPoint[],
  opts: ForecastOptions,
): ForecastResult {
  const filteredRaw = opts.sinceTs
    ? rawPoints.filter((p) => p.ts >= opts.sinceTs!)
    : rawPoints;
  const daily = aggregateDaily(filteredRaw, opts.aggregation ?? "max");
  const minDays = opts.minDaysForForecast ?? 7;

  if (daily.length === 0) {
    return {
      history_days: 0,
      regime_days: 0,
      sample_count: 0,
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
      confidence_note: "No historical time-series samples available.",
    };
  }

  const historyDays = Math.max(
    0,
    Math.round((daily[daily.length - 1].ts - daily[0].ts) / MS_PER_DAY),
  );
  const detectCp = opts.detectChangepoint ?? (opts.aggregation ?? "max") === "last";
  const { regime, changepointDetected, changepointDate } = detectCp
    ? sliceLatestRegime(daily)
    : { regime: daily, changepointDetected: false, changepointDate: null };
  const regimeDays = Math.max(
    0,
    Math.round((regime[regime.length - 1].ts - regime[0].ts) / MS_PER_DAY),
  );

  const lastPt = regime[regime.length - 1];
  const currentValue = lastPt.value;

  let dataQuality: DataQuality = "insufficient";
  if (regimeDays >= 30 && regime.length >= 20) {
    dataQuality = "high";
  } else if (regimeDays >= 14 && regime.length >= 10) {
    dataQuality = "medium";
  } else if (regimeDays >= minDays && regime.length >= 4) {
    dataQuality = "early";
  }

  if (currentValue >= opts.limit) {
    let slopeAtLimit: number | null = null;
    if (dataQuality !== "insufficient") {
      const ts = theilSenSlope(regime, regime[0].ts);
      if (Number.isFinite(ts.slopePerDay)) slopeAtLimit = ts.slopePerDay;
    }
    return {
      history_days: historyDays,
      regime_days: regimeDays,
      sample_count: regime.length,
      changepoint_detected: changepointDetected,
      changepoint_date: changepointDate,
      seasonal_adjusted: false,
      data_quality: dataQuality === "insufficient" ? "instant" : dataQuality,
      slope_per_day: slopeAtLimit,
      days_to_limit_p10: 0,
      days_to_limit_p50: 0,
      days_to_limit_p90: 0,
      breach_date_p10: addDaysIso(lastPt.ts, 0),
      breach_date_p50: addDaysIso(lastPt.ts, 0),
      breach_date_p90: addDaysIso(lastPt.ts, 0),
      days_to_soft_limit_p50: opts.softLimit ? 0 : null,
      soft_breach_date_p50: opts.softLimit ? addDaysIso(lastPt.ts, 0) : null,
      confidence_note: "Current value has already reached or exceeded the limit.",
    };
  }

  if (dataQuality === "insufficient") {
    const roughSlope =
      regimeDays > 0
        ? (lastPt.value - regime[0].value) / Math.max(1, regimeDays)
        : null;
    return {
      history_days: historyDays,
      regime_days: regimeDays,
      sample_count: regime.length,
      changepoint_detected: changepointDetected,
      changepoint_date: changepointDate,
      seasonal_adjusted: false,
      data_quality: "insufficient",
      slope_per_day: roughSlope !== null ? Number(roughSlope.toPrecision(4)) : null,
      days_to_limit_p10: null,
      days_to_limit_p50: null,
      days_to_limit_p90: null,
      breach_date_p10: null,
      breach_date_p50: null,
      breach_date_p90: null,
      days_to_soft_limit_p50: null,
      soft_breach_date_p50: null,
      confidence_note: `Need at least ${minDays} days of continuous post-reset history (have ${regimeDays}d, ${regime.length} daily samples).`,
    };
  }

  const { adjusted, applied: seasonalAdjusted } = deseasonalizeWeekly(regime);
  const t0 = adjusted[0].ts;
  const { slopePerDay, slopeSe } = theilSenSlope(adjusted, t0);

  const df = Math.max(1, adjusted.length - 2);
  const t80 = tCritical80(df);
  // Combine empirical slope SE with Prophet-style future trend-drift uncertainty:
  // even a smooth historical trend has future growth-rate uncertainty that narrows
  // as sqrt(regime_days) increases and widens with forecast horizon.
  const futureDriftSe = Math.abs(slopePerDay) * 0.22 * Math.sqrt(30 / Math.max(7, regimeDays));
  const totalSlopeSpread = Math.hypot(t80 * slopeSe, futureDriftSe);
  const slopeHigh = slopePerDay + totalSlopeSpread; // faster burn -> earlier p10 breach
  const slopeLow = slopePerDay - totalSlopeSpread; // slower burn -> later p90 breach

  const remaining = Math.max(0, opts.limit - currentValue);
  const MAX_DAYS = 365 * 10;

  const daysP50 =
    slopePerDay > 0 ? Math.min(MAX_DAYS, Math.round(remaining / slopePerDay)) : null;
  const daysP10 =
    slopeHigh > 0 ? Math.min(MAX_DAYS, Math.round(remaining / slopeHigh)) : null;
  const daysP90 =
    slopeLow > 0 ? Math.min(MAX_DAYS, Math.round(remaining / slopeLow)) : null;

  let daysSoftP50: number | null = null;
  if (opts.softLimit && opts.softLimit > 0) {
    if (currentValue >= opts.softLimit) daysSoftP50 = 0;
    else if (slopePerDay > 0) daysSoftP50 = Math.min(MAX_DAYS, Math.round((opts.softLimit - currentValue) / slopePerDay));
  }

  let observedPoints: ObservedSeriesPoint[] | undefined;
  let projectedPoints: ForecastConePoint[] | undefined;
  if (opts.includeConePoints) {
    observedPoints = regime.slice(-45).map((p) => ({
      date: new Date(p.ts).toISOString().slice(0, 10),
      ts: p.ts,
      value: p.value,
    }));
    const horizon = opts.coneHorizonDays ?? 180;
    const stepDays = Math.max(1, Math.round(horizon / 18));
    projectedPoints = [];
    for (let d = stepDays; d <= horizon; d += stepDays) {
      const ts = lastPt.ts + d * MS_PER_DAY;
      const p50Val = Math.max(0, currentValue + slopePerDay * d);
      // Prophet-style widening fan: future changepoint uncertainty grows super-linearly with horizon
      const fanSpread = totalSlopeSpread * d * (1 + 0.35 * Math.sqrt(d / 90));
      projectedPoints.push({
        date: addDaysIso(lastPt.ts, d),
        ts,
        p10: Math.max(0, p50Val - fanSpread),
        p50: p50Val,
        p90: Math.max(0, p50Val + fanSpread),
      });
    }
  }

  const parts: string[] = [];
  if (opts.sinceTs) parts.push(`baseline pinned from ${new Date(opts.sinceTs).toISOString().slice(0, 10)}`);
  if (changepointDetected) parts.push(`post-reset regime since ${changepointDate} (${regimeDays}d)`);
  else parts.push(`${regimeDays}d history`);
  if (seasonalAdjusted) parts.push("weekly seasonality adjusted");
  if (slopePerDay <= 0) parts.push("flat or declining trend — no crossing projected");
  else if (daysP50 !== null && daysP50 >= MAX_DAYS) parts.push(">10 years at current growth rate");

  return {
    history_days: historyDays,
    regime_days: regimeDays,
    sample_count: regime.length,
    changepoint_detected: changepointDetected,
    changepoint_date: changepointDate,
    seasonal_adjusted: seasonalAdjusted,
    data_quality: dataQuality,
    slope_per_day: Number(slopePerDay.toPrecision(4)),
    days_to_limit_p10: daysP10,
    days_to_limit_p50: daysP50,
    days_to_limit_p90: daysP90,
    breach_date_p10: daysP10 !== null ? addDaysIso(lastPt.ts, daysP10) : null,
    breach_date_p50: daysP50 !== null ? addDaysIso(lastPt.ts, daysP50) : null,
    breach_date_p90: daysP90 !== null ? addDaysIso(lastPt.ts, daysP90) : null,
    days_to_soft_limit_p50: daysSoftP50,
    soft_breach_date_p50: daysSoftP50 !== null ? addDaysIso(lastPt.ts, daysSoftP50) : null,
    confidence_note: parts.join("; "),
    ...(observedPoints ? { observed_points: observedPoints } : {}),
    ...(projectedPoints ? { projected_points: projectedPoints } : {}),
  };
}

/**
 * Compute how many extra days of runway reclaiming `reclaimBytes` buys at the
 * current daily growth rate.
 */
export function simulateReclaimRunwayDays(
  reclaimBytes: number,
  slopePerDay: number | null,
): number | null {
  if (reclaimBytes <= 0 || slopePerDay === null || slopePerDay <= 0) return null;
  return Math.round(reclaimBytes / slopePerDay);
}
