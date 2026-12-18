/**
 * Regime-aware, zero-dependency, calibrated time-series forecasting engine
 * for PostgresAI Cliffs & Walls (v1).
 *
 * Statistical foundations (no hand-tuned visual constants):
 *   1. Multi-timescale windows: supports hourly fast-burn forecasting (e.g. 6h WAL
 *      or 24h XID surge) and per-check daily minimums (14d monotonic walls, 21d
 *      weekly-cyclic peaks, 28d+ seasonal peak envelope).
 *   2. Two-sided changepoint detection: downward step-resets (VACUUM FREEZE,
 *      DROP TABLE, pg_repack) AND BIC-gated piecewise-linear slope shifts
 *      (sudden traffic/growth accelerations or decelerations).
 *   3. Robust weekly seasonality: Theil-Sen preliminary detrending (outlier-safe)
 *      with 4+ full weekly cycles (>=28d); restores the weekly peak lift when
 *      forecasting Class B peak envelopes so weekday spikes are never under-predicted.
 *   4. Calibrated autocorrelation-aware 80% prediction intervals:
 *      - Monotonic / cumulative series ("last"): Random-Walk-with-Drift analytical
 *        variance σ_Δ² · h · (1 + h / m) (Hyndman & Athanasopoulos §5.5).
 *      - Trend-stationary peak series ("max"): linear trend prediction variance
 *        with Bartlett AR(1) effective-sample-size inflation (1 + ρ₁) / (1 - ρ₁).
 *   5. Exact cone ↔ ETA identity: p10 / p50 / p90 breach dates are solved by
 *      inverting the exact same trajectory functions emitted in projected_points.
 */

import type {
  CompoundGrowthEstimate,
  DataQuality,
  ForecastConePoint,
  ForecastMetricClass,
  ForecastResult,
  ObservedSeriesPoint,
  TimeSeriesPoint,
} from "./types";

const MS_PER_HOUR = 3_600_000;
const MS_PER_DAY = 86_400_000;
const MAX_FORECAST_DAYS = 365 * 10;
const MAX_OBSERVED_CHART_POINTS = 366;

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
  const clampedDays = Math.min(Math.max(0, days), 365 * 20);
  return new Date(baseMs + Math.round(clampedDays * MS_PER_DAY)).toISOString().slice(0, 10);
}

function roundDays(days: number): number {
  if (days < 2) return Number(Math.max(0, days).toFixed(1));
  return Math.round(days);
}

/**
 * Downsample raw points to at most one point per bucket (UTC day or hour).
 */
function aggregateByBucket(
  points: TimeSeriesPoint[],
  bucketMs: number,
  mode: "max" | "last" = "max",
): TimeSeriesPoint[] {
  const sorted = points
    .filter((p) => Number.isFinite(p.ts) && Number.isFinite(p.value))
    .sort((a, b) => a.ts - b.ts);
  if (sorted.length === 0) return [];

  const buckets = new Map<number, TimeSeriesPoint>();
  for (const p of sorted) {
    const key = Math.floor(p.ts / bucketMs) * bucketMs;
    const prev = buckets.get(key);
    if (!prev) {
      buckets.set(key, { ts: p.ts, value: p.value });
    } else if (mode === "last") {
      buckets.set(key, { ts: p.ts, value: p.value });
    } else if (p.value > prev.value) {
      buckets.set(key, { ts: p.ts, value: p.value });
    }
  }
  return [...buckets.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, pt]) => pt);
}

/**
 * Downsample raw points to at most one point per UTC day (using max or last).
 */
export function aggregateDaily(
  points: TimeSeriesPoint[],
  mode: "max" | "last" = "max",
): TimeSeriesPoint[] {
  return aggregateByBucket(points, MS_PER_DAY, mode);
}

/**
 * Downsample raw points to at most one point per UTC hour (using max or last).
 */
export function aggregateHourly(
  points: TimeSeriesPoint[],
  mode: "max" | "last" = "max",
): TimeSeriesPoint[] {
  return aggregateByBucket(points, MS_PER_HOUR, mode);
}

/**
 * Robust scale estimator: max of 1.4826 * MAD and Winsorized RMS (clipped at 3 * MAD
 * when MAD > 0) so a single outlier cannot blow up intervals, while quantized/stepped
 * series with MAD = 0 still report real dispersion.
 */
function robustScale(residuals: number[], df: number): number {
  const n = residuals.length;
  if (n === 0) return 0;
  const med = median(residuals);
  const absDevs = residuals.map((r) => Math.abs(r - med));
  const madSigma = 1.4826 * median(absDevs);

  const clip = madSigma > 1e-12 ? 3 * madSigma : Number.POSITIVE_INFINITY;
  let ss = 0;
  for (const r of residuals) {
    const dev = r - med;
    const w = Math.max(-clip, Math.min(clip, dev));
    ss += w * w;
  }
  const winSigma = Math.sqrt(ss / Math.max(1, df));
  return Math.max(madSigma, winSigma);
}

/**
 * Compute Theil-Sen median slope (units per day) and median intercept.
 * Uses pairwise slopes; caps O(N^2) work cleanly for series > 120 points by striding.
 */
function theilSenCore(points: TimeSeriesPoint[], t0Ms: number): {
  slopePerDay: number;
  intercept: number;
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
  return { slopePerDay, intercept };
}

/**
 * Solve 3x3 linear system A * x = b via Gaussian elimination with partial pivoting.
 */
function solve3x3(A: number[][], b: number[]): number[] | null {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let row = col + 1; row < 3; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[pivot][col])) pivot = row;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    if (pivot !== col) [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let j = col; j < 4; j++) M[col][j] /= div;
    for (let row = 0; row < 3; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      for (let j = col; j < 4; j++) M[row][j] -= factor * M[col][j];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}

/**
 * BIC-gated continuous piecewise-linear (hinge) slope-shift detector.
 * Detects BOTH upward accelerations (e.g. new backfill / traffic jump) and
 * downward decelerations without breaking on noise or single outliers.
 */
function detectSlopeShiftBic(
  points: TimeSeriesPoint[],
  minSegmentLen = 5,
): { cutIndex: number; direction: "acceleration" | "deceleration" } | null {
  const n = points.length;
  if (n < minSegmentLen * 2 + 1) return null;

  const t0 = points[0].ts;
  const xs = points.map((p) => (p.ts - t0) / MS_PER_DAY);
  const ys = points.map((p) => p.value);

  // Single-line OLS RSS
  const xMean = xs.reduce((a, b) => a + b, 0) / n;
  const yMean = ys.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - xMean;
    sxx += dx * dx;
    sxy += dx * (ys[i] - yMean);
  }
  if (sxx <= 1e-9) return null;
  const b0 = sxy / sxx;
  const a0 = yMean - b0 * xMean;
  let rss1 = 0;
  for (let i = 0; i < n; i++) {
    const err = ys[i] - (a0 + b0 * xs[i]);
    rss1 += err * err;
  }
  const yScale = Math.max(1e-9, Math.abs(yMean), Math.sqrt(rss1 / n));
  const rssFloor = (yScale * 1e-6) ** 2 * n;
  if (rss1 <= rssFloor * 4) return null;

  // Penalty for adding 1 knot + 1 slope change (2 extra parameters): 2 * ln(n)
  const bicPenalty = 2 * Math.log(n);
  // Strong Bayesian evidence threshold (Kass & Raftery: >6 strong, >10 very strong)
  const MIN_DELTA_BIC = 8;

  let bestDeltaBic = MIN_DELTA_BIC;
  let bestCut = -1;
  let bestDir: "acceleration" | "deceleration" = "acceleration";

  for (let k = minSegmentLen; k <= n - minSegmentLen; k++) {
    const xk = xs[k];
    // Design columns: [1, x - xk, max(0, x - xk)]
    let s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
    let t0y = 0, t1y = 0, t2y = 0;
    for (let i = 0; i < n; i++) {
      const u = xs[i] - xk;
      const v = u > 0 ? u : 0;
      const y = ys[i];
      s00 += 1;
      s01 += u;
      s02 += v;
      s11 += u * u;
      s12 += u * v;
      s22 += v * v;
      t0y += y;
      t1y += u * y;
      t2y += v * y;
    }
    const beta = solve3x3(
      [
        [s00, s01, s02],
        [s01, s11, s12],
        [s02, s12, s22],
      ],
      [t0y, t1y, t2y],
    );
    if (!beta) continue;
    const [a, bBefore, bDelta] = beta;
    const bAfter = bBefore + bDelta;

    let rss2 = 0;
    for (let i = 0; i < n; i++) {
      const u = xs[i] - xk;
      const pred = a + bBefore * u + (u > 0 ? bDelta * u : 0);
      const err = ys[i] - pred;
      rss2 += err * err;
    }
    const deltaBic = n * Math.log(Math.max(rss1, rssFloor) / Math.max(rss2, rssFloor)) - bicPenalty;
    if (deltaBic <= bestDeltaBic) continue;

    // Require a material slope shift (at least 50% change or sign flip into growth)
    const refSlope = Math.max(Math.abs(bBefore), (yScale * 0.001) / Math.max(1, xs[n - 1] - xs[0]));
    const materialChange =
      Math.abs(bDelta) >= 0.5 * refSlope || (bBefore <= 0 && bAfter > refSlope);
    if (!materialChange) continue;

    bestDeltaBic = deltaBic;
    bestCut = k;
    bestDir = bDelta > 0 ? "acceleration" : "deceleration";
  }

  return bestCut > 0 ? { cutIndex: bestCut, direction: bestDir } : null;
}

/**
 * Detect the latest major regime change:
 *   1. Downward step-reset (e.g., VACUUM FREEZE, DROP TABLE, pg_repack) for monotonic series.
 *   2. Two-sided BIC piecewise-linear slope shift (upward acceleration or deceleration).
 */
export function sliceLatestRegime(
  points: TimeSeriesPoint[],
  dropRatioThreshold = 0.15,
  opts?: {
    detectStepDrops?: boolean;
    detectSlopeShifts?: boolean;
    /** Minimum consecutive post-drop samples required to confirm a reset (default: 2; 3 for cyclic max series to ignore 2-day weekend troughs) */
    minPostResetSamples?: number;
    /** How many following samples to check for a rebound back above the drop threshold (default: 1; 2 for cyclic max series) */
    reboundLookahead?: number;
  },
): {
  regime: TimeSeriesPoint[];
  changepointDetected: boolean;
  changepointDate: string | null;
  changepointKind?: "reset" | "acceleration" | "deceleration";
} {
  if (points.length < 3) {
    return { regime: points, changepointDetected: false, changepointDate: null };
  }

  const detectStepDrops = opts?.detectStepDrops ?? true;
  const detectSlopeShifts = opts?.detectSlopeShifts ?? true;
  const minPostResetSamples = Math.max(2, opts?.minPostResetSamples ?? 2);
  const reboundLookahead = Math.max(1, opts?.reboundLookahead ?? 1);

  let regime = points;
  let changepointDetected = false;
  let changepointDate: string | null = null;
  let changepointKind: "reset" | "acceleration" | "deceleration" | undefined;

  if (detectStepDrops) {
    let cutIndex = 0;
    // Only consider indices with >= minPostResetSamples remaining so an unconfirmed
    // 1-sample tail dip never overwrites an earlier confirmed reset.
    const maxCutIndex = points.length - minPostResetSamples;
    for (let i = 1; i <= maxCutIndex; i++) {
      const prev = points[i - 1].value;
      const curr = points[i].value;
      // Must drop meaningfully from BOTH the immediate previous point AND the
      // 3-point local pre-drop median (prevents isolated upward spikes or
      // post-reset step-up points from advancing cutIndex).
      const preRef =
        i >= 3
          ? median([points[i - 3].value, points[i - 2].value, prev])
          : prev;
      if (prev > 0 && curr < prev * (1 - dropRatioThreshold) && preRef > 0 && curr < preRef * (1 - dropRatioThreshold)) {
        // Ignore transient downward glitches (or 2-day weekend troughs on cyclic max series)
        // that rebound within `reboundLookahead` samples.
        let rebounded = false;
        for (let offset = 1; offset <= reboundLookahead && i + offset < points.length; offset++) {
          if (points[i + offset].value >= preRef * (1 - dropRatioThreshold)) {
            rebounded = true;
            break;
          }
        }
        if (rebounded) {
          continue;
        }
        cutIndex = i;
      }
    }
    const hasConfirmedReset =
      cutIndex > 0 && points.length - cutIndex >= minPostResetSamples;
    if (hasConfirmedReset) {
      regime = points.slice(cutIndex);
      changepointDetected = true;
      changepointDate = new Date(regime[0].ts).toISOString().slice(0, 10);
      changepointKind = "reset";
    }
  }

  if (detectSlopeShifts && regime.length >= 11) {
    // Allow up to 2 BIC slope-shift peels so a multi-month series with a mid-window
    // cleanup dip followed by renewed growth isolates the post-trough recovery regime
    // instead of averaging the dip and recovery together.
    for (let pass = 0; pass < 2; pass++) {
      const minLenForPass = pass === 0 ? 11 : 20;
      if (regime.length < minLenForPass) break;
      const shift = detectSlopeShiftBic(regime, 5);
      if (!shift || regime.length - shift.cutIndex < 5) break;
      regime = regime.slice(shift.cutIndex);
      changepointDetected = true;
      changepointDate = new Date(regime[0].ts).toISOString().slice(0, 10);
      changepointKind = shift.direction;
    }
  }

  return {
    regime,
    changepointDetected,
    changepointDate,
    ...(changepointKind ? { changepointKind } : {}),
  };
}

/**
 * Remove additive day-of-week seasonality when >= 28 daily points (4 full weeks) exist.
 * Uses Theil-Sen median slope for outlier-resistant preliminary detrending, and
 * returns `peakSeasonalLift` so Class B peak forecasts never under-predict weekday peaks.
 */
function deseasonalizeWeekly(points: TimeSeriesPoint[]): {
  adjusted: TimeSeriesPoint[];
  applied: boolean;
  peakSeasonalLift: number;
} {
  if (points.length < 28) {
    return { adjusted: points, applied: false, peakSeasonalLift: 0 };
  }

  const t0 = points[0].ts;
  const { slopePerDay, intercept } = theilSenCore(points, t0);

  const dowResiduals: number[][] = Array.from({ length: 7 }, () => []);
  for (const p of points) {
    const d = (p.ts - t0) / MS_PER_DAY;
    const resid = p.value - (intercept + slopePerDay * d);
    const dow = new Date(p.ts).getUTCDay();
    dowResiduals[dow].push(resid);
  }

  const dowMedians = dowResiduals.map((arr) => (arr.length >= 2 ? median(arr) : 0));
  const meanEffect = dowMedians.reduce((a, b) => a + b, 0) / 7;
  const seasonal = dowMedians.map((m) => m - meanEffect);
  const peakSeasonalLift = Math.max(0, ...seasonal);

  const adjusted = points.map((p) => {
    const dow = new Date(p.ts).getUTCDay();
    return { ts: p.ts, value: p.value - seasonal[dow] };
  });

  return { adjusted, applied: true, peakSeasonalLift };
}

/**
 * Solve `fn(d) = target` on `[lo, hi]` using bisection (strictly/weakly increasing fn).
 */
function bisectCrossing(
  fn: (days: number) => number,
  target: number,
  lo: number,
  hi: number,
): number | null {
  if (fn(lo) >= target) return lo;
  if (fn(hi) < target) return null;
  let a = lo;
  let b = hi;
  for (let iter = 0; iter < 48; iter++) {
    const mid = 0.5 * (a + b);
    if (fn(mid) >= target) b = mid;
    else a = mid;
  }
  return b;
}

export interface ForecastOptions {
  /** Hard threshold / wall value to forecast crossing against */
  limit: number;
  /** Optional soft / action SLO threshold (start engineering work before hitting wall) */
  softLimit?: number | null;
  /** Optional manual baseline override (Unix ms) — ignores samples before this timestamp */
  sinceTs?: number | null;
  /** Bucket aggregation mode ("max" for peak/saturation, "last" for monotonic counters) */
  aggregation?: "max" | "last";
  /** Sampling granularity: "daily" (default), "hourly", or "auto" (uses hourly for sub-day fast-burn) */
  granularity?: "auto" | "daily" | "hourly";
  /** Whether to detect step-down changepoints (default: true for "last", false for "max" weekly-cyclic peaks) */
  detectChangepoint?: boolean;
  /** Relative drop fraction required to declare a downward step-reset changepoint (default: 0.15) */
  dropRatioThreshold?: number;
  /** Minimum daily regime span before emitting a calendar ETA (default: 7; overridden per check in evaluator) */
  minDaysForForecast?: number;
  /** Minimum hourly span when running in hourly fast-burn mode (default: 6h) */
  minHoursForForecast?: number;
  /** Whether to include projected cone points for charting */
  includeConePoints?: boolean;
  /** Horizon in days for projected cone points (default: 180) */
  coneHorizonDays?: number;
  /**
   * Metric class governing model dispatch, history gates, and horizon caps:
   *   - "cumulative_storage" (legacy alias for W1/W2 cumulative_wall with Smart Forecast v2)
   *   - "cumulative_wall" (W1, W2, W3, W11, C4)
   *   - "acute_burn" (W9, W4, W5)
   *   - "periodic_load" (W6, C8)
   *   - "default" (generic / wait-AAS series)
   */
  metricClass?: "cumulative_storage" | "cumulative_wall" | "acute_burn" | "periodic_load" | "default";
  /** Optional check identifier (e.g. "W1", "W2", "W4", "W9") for per-check horizon caps and sawtooth dispatch */
  checkId?: string;
}

function normalizeMetricClass(
  optClass: ForecastOptions["metricClass"],
): ForecastMetricClass | undefined {
  if (optClass === "cumulative_storage" || optClass === "cumulative_wall") return "cumulative_wall";
  if (optClass === "acute_burn" || optClass === "periodic_load") return optClass;
  return undefined;
}

function isW1OrW2Check(opts: ForecastOptions): boolean {
  return (
    opts.metricClass === "cumulative_storage" ||
    opts.checkId === "W1" ||
    opts.checkId === "W2" ||
    opts.checkId === "W1_total_storage" ||
    opts.checkId === "W2_table_size_32tb"
  );
}

function isW4Check(opts: ForecastOptions): boolean {
  return opts.checkId === "W4" || opts.checkId === "W4_xid_wraparound";
}

function isW9Check(opts: ForecastOptions): boolean {
  return opts.checkId === "W9" || opts.checkId === "W9_wal_slot_disk";
}

export const MIN_UNCAPPED_ESCALATION_DAYS = 120;

export function isCalendarCapped(
  daysP50: number | null | undefined,
  horizonCapDays: number | null | undefined,
): boolean {
  return (
    daysP50 !== null &&
    daysP50 !== undefined &&
    horizonCapDays !== null &&
    horizonCapDays !== undefined &&
    daysP50 > Math.max(horizonCapDays, MIN_UNCAPPED_ESCALATION_DAYS)
  );
}

function computeHorizonCapDays(
  metricClass: ForecastMetricClass | undefined,
  opts: ForecastOptions,
  effectiveDays: number,
  useHourly: boolean,
  regimeHours: number,
): number | null {
  if (!metricClass) return null;
  const D = Math.max(0, effectiveDays);
  if (metricClass === "acute_burn") {
    if (useHourly) {
      const H = Math.max(0, regimeHours);
      return Number(Math.min(14, Math.max(3, (6 * H) / 24)).toFixed(2));
    }
    if (isW9Check(opts)) {
      return Math.min(90, Math.round(4 * D));
    }
    return Math.min(180, Math.round(4 * D));
  }
  if (metricClass === "cumulative_wall") {
    if (isW1OrW2Check(opts)) {
      return Math.min(900, Math.round(3.5 * D));
    }
    return Math.min(365, Math.round(3 * D));
  }
  // periodic_load (W6, C8): up to 6 months (180d) when >= 72d history exists (70d at 28d)
  return Math.min(180, Math.floor(2.5 * D));
}

/**
 * Weekly Peak Envelope forecaster for periodic_load checks (W6, C8 ONLY).
 * - Bins daily maxima backwards from lastPt.ts into fixed 7-day calendar buckets.
 * - Drops an incomplete oldest bucket if it has < 5 samples; requires >= 4 full buckets.
 * - Fits Theil-Sen slope b_w across uniform weekly maxima (midpoint timestamps).
 * - Computes sigmaE, Sxx, rho1, df = N - 2 from deseasonalized daily points so W = 4..5
 *   never blows up the 80% prediction cone.
 */
function forecastWeeklyPeakEnvelope(
  series: TimeSeriesPoint[],
  opts: ForecastOptions,
  historyDays: number,
  minDays: number,
): ForecastResult {
  const n = series.length;
  const lastPt = series[n - 1];
  const currentValue = lastPt.value;
  const emitCone = Boolean(opts.includeConePoints);
  const horizonCapDays = computeHorizonCapDays("periodic_load", opts, historyDays, false, 0);

  let dataQuality: DataQuality = "insufficient";
  if ((historyDays >= 30 || n >= 30) && n >= 28) dataQuality = "high";
  else if (n >= 28 && historyDays >= 27) dataQuality = "medium";

  const buildPlainObserved = (): ObservedSeriesPoint[] | undefined =>
    emitCone
      ? series.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => ({
          date: new Date(p.ts).toISOString().slice(0, 10),
          ts: p.ts,
          value: p.value,
        }))
      : undefined;

  // Already breached
  if (currentValue >= opts.limit) {
    let slopeAtLimit: number | null = null;
    if (dataQuality !== "insufficient") {
      const tsCore = theilSenCore(series, series[0].ts);
      if (Number.isFinite(tsCore.slopePerDay)) slopeAtLimit = Number(tsCore.slopePerDay.toPrecision(4));
    }
    const observedPoints = buildPlainObserved();
    return {
      history_days: historyDays,
      regime_days: historyDays,
      sample_count: n,
      min_days_required: minDays,
      granularity: "daily",
      model_name: "weekly_peak_envelope",
      model_badge: "Limit reached",
      model_explanation: "Current peak usage has already reached or exceeded the limit",
      metric_class: "periodic_load",
      horizon_cap_days: horizonCapDays,
      calendar_capped: false,
      wide_cone_suppressed: false,
      p10_suppressed: false,
      changepoint_detected: false,
      changepoint_date: null,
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
      ...(observedPoints ? { observed_points: observedPoints } : {}),
    };
  }

  if (dataQuality === "insufficient") {
    const roughSpan = Math.max(1, (lastPt.ts - series[0].ts) / MS_PER_DAY);
    const roughSlope = n >= 2 ? (lastPt.value - series[0].value) / roughSpan : null;
    const observedPoints = buildPlainObserved();
    return {
      history_days: historyDays,
      regime_days: historyDays,
      sample_count: n,
      min_days_required: minDays,
      granularity: "daily",
      model_name: "weekly_peak_envelope",
      model_badge: "Insufficient history",
      model_explanation: "Need at least 4 full weeks (28 daily samples) to model weekly peak trends",
      metric_class: "periodic_load",
      horizon_cap_days: horizonCapDays,
      calendar_capped: false,
      wide_cone_suppressed: false,
      p10_suppressed: true,
      changepoint_detected: false,
      changepoint_date: null,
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
      confidence_note: `Need at least 4 full weeks (28 daily samples, 27d span; have ${historyDays}d, ${n} daily samples).`,
      ...(observedPoints ? { observed_points: observedPoints } : {}),
    };
  }

  // Fixed 7-day calendar buckets backwards from lastPt.ts
  const buckets = new Map<number, TimeSeriesPoint[]>();
  for (const p of series) {
    const k = Math.floor((lastPt.ts - p.ts) / (7 * MS_PER_DAY));
    const arr = buckets.get(k);
    if (arr) arr.push(p);
    else buckets.set(k, [p]);
  }
  const maxK = Math.max(...buckets.keys());
  const weeklyPeaks: TimeSeriesPoint[] = [];
  for (let k = maxK; k >= 0; k--) {
    const arr = buckets.get(k);
    if (!arr || arr.length === 0) continue;
    // Drop incomplete oldest bucket (< 5 samples) so partial weekend slivers never distort slope
    if (k === maxK && arr.length < 5) continue;
    let mx = -Infinity;
    for (const p of arr) if (p.value > mx) mx = p.value;
    const midTs = lastPt.ts - (k * 7 + 3) * MS_PER_DAY;
    weeklyPeaks.push({ ts: midTs, value: mx });
  }

  if (weeklyPeaks.length < 4) {
    const observedPoints = buildPlainObserved();
    return {
      history_days: historyDays,
      regime_days: historyDays,
      sample_count: n,
      min_days_required: minDays,
      granularity: "daily",
      model_name: "weekly_peak_envelope",
      model_badge: "Insufficient weekly cycles",
      model_explanation: "Need at least 4 complete 7-day weeks to project weekly peak highs",
      metric_class: "periodic_load",
      horizon_cap_days: horizonCapDays,
      calendar_capped: false,
      wide_cone_suppressed: false,
      p10_suppressed: true,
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
      confidence_note: `Need at least 4 complete weekly cycles (have ${weeklyPeaks.length}).`,
      ...(observedPoints ? { observed_points: observedPoints } : {}),
    };
  }

  const t0w = weeklyPeaks[0].ts;
  const { slopePerDay: bw, intercept: aw } = theilSenCore(weeklyPeaks, t0w);
  const ywFitLast = aw + bw * ((lastPt.ts - t0w) / MS_PER_DAY);
  const baseLevel = Math.max(currentValue, ywFitLast);

  // Deseasonalized daily points for sigmaE, Sxx, rho1, df = N - 2
  const t0d = series[0].ts;
  const xs = series.map((p) => (p.ts - t0d) / MS_PER_DAY);
  const dailyTs = theilSenCore(series, t0d);
  const dowResids: number[][] = Array.from({ length: 7 }, () => []);
  for (let i = 0; i < n; i++) {
    const dow = new Date(series[i].ts).getUTCDay();
    dowResids[dow].push(series[i].value - (dailyTs.intercept + dailyTs.slopePerDay * xs[i]));
  }
  const dowMedians = dowResids.map((arr) => (arr.length >= 2 ? median(arr) : 0));
  const meanEff = dowMedians.reduce((a, b) => a + b, 0) / 7;
  const seasonal = dowMedians.map((m) => m - meanEff);
  const adjustedVals = series.map((p) => p.value - seasonal[new Date(p.ts).getUTCDay()]);

  const adjIntercept = median(adjustedVals.map((y, i) => y - bw * xs[i]));
  const xMean = xs.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  const resids: number[] = [];
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - xMean;
    sxx += dx * dx;
    resids.push(adjustedVals[i] - (adjIntercept + bw * xs[i]));
  }
  const df = Math.max(1, n - 2);
  const sigmaDaily = robustScale(resids, df);
  const weeklyResids = weeklyPeaks.map(
    (p) => p.value - (aw + bw * ((p.ts - t0w) / MS_PER_DAY)),
  );
  const sigmaWeeklyDaily =
    robustScale(weeklyResids, Math.max(1, weeklyPeaks.length - 2)) / Math.sqrt(7);
  const sigmaE = Math.max(sigmaDaily, sigmaWeeklyDaily);
  // Modest physical drift-uncertainty floor prevents razor-thin 1px cones on clean periodic waves
  const sigmaDriftFloor = (0.015 * Math.max(baseLevel, 1)) / Math.sqrt(7);

  let num = 0;
  let den = resids.length > 0 ? resids[0] * resids[0] : 0;
  for (let i = 1; i < n; i++) {
    num += resids[i] * resids[i - 1];
    den += resids[i] * resids[i];
  }
  const rho1 = den > 1e-12 ? Math.max(0, Math.min(0.85, num / den)) : 0;
  const ar1Inflation = (1 + rho1) / (1 - rho1);
  const xLast = xs[n - 1];
  const driftDenomDays = Math.max(1, historyDays);

  const seAtDays = (d: number) => {
    if (d <= 0) return 0;
    const xH = xLast + d;
    const lev = sxx > 1e-9 ? ((xH - xMean) * (xH - xMean)) / sxx : 0;
    const seTrend = sigmaE > 0 ? sigmaE * Math.sqrt(1 + ar1Inflation * (1 / n + lev)) : 0;
    const seDrift = sigmaDriftFloor * Math.sqrt(d * (1 + d / driftDenomDays));
    return Math.hypot(seTrend, seDrift);
  };

  const t80 = tCritical80(df);
  const evalP50 = (d: number) => Math.max(0, baseLevel + bw * d);
  const evalUpper90 = (d: number) => Math.max(0, baseLevel + bw * d + t80 * seAtDays(d));
  const evalLower10 = (d: number) => Math.max(0, baseLevel + bw * d - t80 * seAtDays(d));

  let daysP50: number | null = null;
  let daysP10: number | null = null;
  let daysP90: number | null = null;
  const peakAlreadyAtLimit = baseLevel >= opts.limit;

  if (peakAlreadyAtLimit) {
    daysP50 = 0;
    daysP10 = 0;
    daysP90 = 0;
  } else if (bw > 0) {
    const rawP50 = Math.max(0, (opts.limit - baseLevel) / bw);
    daysP50 = Math.min(MAX_FORECAST_DAYS, roundDays(rawP50));
    const rawP10 = bisectCrossing(evalUpper90, opts.limit, 0, Math.min(MAX_FORECAST_DAYS, Math.max(rawP50, 1)));
    daysP10 = rawP10 !== null ? Math.min(daysP50, roundDays(rawP10)) : daysP50;
    const rawP90 = bisectCrossing(evalLower10, opts.limit, Math.min(MAX_FORECAST_DAYS, rawP50), MAX_FORECAST_DAYS);
    daysP90 = rawP90 !== null ? Math.max(daysP50, Math.min(MAX_FORECAST_DAYS, roundDays(rawP90))) : null;
  }

  let daysSoftP50: number | null = null;
  if (opts.softLimit && opts.softLimit > 0) {
    if (baseLevel >= opts.softLimit) daysSoftP50 = 0;
    else if (bw > 0) {
      daysSoftP50 = Math.min(MAX_FORECAST_DAYS, roundDays((opts.softLimit - baseLevel) / bw));
    }
  }

  const dEval = Math.min(90, daysP50 ?? 90);
  const coneWidthAtEval = evalUpper90(dEval) - evalLower10(dEval);
  const wideConeSuppressed = !peakAlreadyAtLimit && opts.limit > 0 && coneWidthAtEval >= opts.limit;
  const p10Suppressed =
    !peakAlreadyAtLimit &&
    Boolean(wideConeSuppressed || daysP50 === null || daysP50 > 365);
  const calendarCapped = isCalendarCapped(daysP50, horizonCapDays);

  let observedPoints: ObservedSeriesPoint[] | undefined;
  let projectedPoints: ForecastConePoint[] | undefined;
  if (emitCone) {
    // Align observed_points[].fitted smoothly to baseLevel at lastPt.ts (zero jump at Today)
    observedPoints = series.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => {
      const daysFromLast = (p.ts - lastPt.ts) / MS_PER_DAY;
      return {
        date: new Date(p.ts).toISOString().slice(0, 10),
        ts: p.ts,
        value: p.value,
        fitted: Math.max(0, baseLevel + bw * daysFromLast),
      };
    });
    const defaultHorizon = opts.coneHorizonDays ?? 180;
    const step = Math.max(1, defaultHorizon / 18);
    projectedPoints = [];
    for (let i = 1; i <= 18; i++) {
      const d = Number((i * step).toFixed(2));
      projectedPoints.push({
        date: addDaysIso(lastPt.ts, d),
        ts: lastPt.ts + Math.round(d * MS_PER_DAY),
        p10: evalLower10(d),
        p50: evalP50(d),
        p90: evalUpper90(d),
      });
    }
  }

  const parts: string[] = [
    `weekly peak envelope across ${weeklyPeaks.length} full weeks (${historyDays}d history)`,
  ];
  if (opts.sinceTs) parts.push(`baseline pinned from ${new Date(opts.sinceTs).toISOString().slice(0, 10)}`);
  if (peakAlreadyAtLimit) parts.push("weekly peak envelope already reaches or exceeds limit");
  else if (bw <= 0) parts.push("flat or declining weekly peaks — no crossing projected");
  else if (calendarCapped && horizonCapDays !== null) {
    parts.push(`projected crossing exceeds ${horizonCapDays}d trustworthy horizon cap`);
  }

  return {
    history_days: historyDays,
    regime_days: historyDays,
    sample_count: n,
    min_days_required: minDays,
    granularity: "daily",
    model_name: "weekly_peak_envelope",
    model_badge: bw <= 0 ? "Steady peak load" : "Weekly peak trend",
    model_explanation:
      bw <= 0
        ? "Weekly peak usage is flat across the selected window"
        : "Forecast tracks weekly peak highs across full 7-day cycles",
    metric_class: "periodic_load",
    horizon_cap_days: horizonCapDays,
    calendar_capped: calendarCapped,
    wide_cone_suppressed: wideConeSuppressed,
    p10_suppressed: p10Suppressed,
    changepoint_detected: false,
    changepoint_date: null,
    seasonal_adjusted: true,
    data_quality: dataQuality,
    slope_per_day: Number(bw.toPrecision(4)),
    days_to_limit_p10: daysP10,
    days_to_limit_p50: daysP50,
    days_to_limit_p90: daysP90,
    breach_date_p10:
      daysP10 !== null && !calendarCapped && !p10Suppressed ? addDaysIso(lastPt.ts, daysP10) : null,
    breach_date_p50: daysP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP50) : null,
    breach_date_p90: daysP90 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP90) : null,
    days_to_soft_limit_p50: daysSoftP50,
    soft_breach_date_p50:
      daysSoftP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysSoftP50) : null,
    compound_growth: null,
    confidence_note: parts.join("; "),
    ...(observedPoints ? { observed_points: observedPoints } : {}),
    ...(projectedPoints ? { projected_points: projectedPoints } : {}),
  };
}

/**
 * W4 XID wraparound sawtooth cycle detector with runaway escape.
 * Runs BEFORE sliceLatestRegime so normal anti-wraparound freeze cycles do not emit
 * false wraparound ETAs, while stalled/escaped autovacuum falls straight through to
 * post-reset linear forecasting.
 */
function detectSawtoothW4(
  series: TimeSeriesPoint[],
  opts: ForecastOptions,
  historyDays: number,
  minDays: number,
): ForecastResult | null {
  const n = series.length;
  if (n < 10) return null;
  const lastPt = series[n - 1];
  const yNow = lastPt.value;
  if (yNow >= opts.limit) return null;

  interface FreezeDrop {
    peakIdx: number;
    troughIdx: number;
    peakTs: number;
    peakVal: number;
    troughVal: number;
    dropMag: number;
  }

  const drops: FreezeDrop[] = [];
  let i = 0;
  while (i < n - 1) {
    const prev = series[i].value;
    const curr = series[i + 1].value;
    const minDropMag = Math.max(0.15 * prev, 20_000_000);
    if (prev > 0 && curr - prev < -minDropMag) {
      // Ignore 1-sample scrape glitch that rebounds immediately next day
      if (i + 2 < n && series[i + 2].value >= prev - minDropMag) {
        i++;
        continue;
      }
      const peakIdx = i;
      let j = i + 1;
      while (j + 1 < n && series[j + 1].value < series[j].value) j++;
      const troughIdx = j;
      drops.push({
        peakIdx,
        troughIdx,
        peakTs: series[peakIdx].ts,
        peakVal: series[peakIdx].value,
        troughVal: series[troughIdx].value,
        dropMag: series[peakIdx].value - series[troughIdx].value,
      });
      i = troughIdx;
    } else {
      i++;
    }
  }

  if (drops.length < 2) return null;

  const gaps: number[] = [];
  for (let g = 1; g < drops.length; g++) {
    gaps.push((drops[g].peakTs - drops[g - 1].peakTs) / MS_PER_DAY);
  }
  const medianGap = median(gaps);
  if (!(medianGap > 0 && medianGap < 21 && gaps[gaps.length - 1] < 21)) return null;

  const peakVals = drops.map((d) => d.peakVal);
  const maxPreDropPeak = Math.max(...peakVals);
  const minPreDropPeak = Math.min(...peakVals);
  const medPeak = median(peakVals);
  const peakSpreadRatio = medPeak > 0 ? (maxPreDropPeak - minPreDropPeak) / medPeak : 0;

  if (drops.length === 2 && peakSpreadRatio > 0.5) return null;

  const avgDrop = drops.reduce((a, d) => a + d.dropMag, 0) / drops.length;
  const lastDrop = drops[drops.length - 1];
  const daysSinceLastDrop = (lastPt.ts - lastDrop.peakTs) / MS_PER_DAY;

  // Runaway escape gate: if freeze is overdue OR current XID age breaks out above cycle crest,
  // bypass sawtooth so sliceLatestRegime forecasts the post-reset runaway linearly.
  const sawtoothActive =
    daysSinceLastDrop <= Math.max(2 * medianGap, medianGap + 7) &&
    yNow <= maxPreDropPeak + 0.5 * avgDrop;
  if (!sawtoothActive) return null;

  // Positive-dy XID burn rate R_burn
  const posRates: number[] = [];
  for (let idx = 0; idx < n - 1; idx++) {
    const dtDays = Math.max(1e-3, (series[idx + 1].ts - series[idx].ts) / MS_PER_DAY);
    const dy = series[idx + 1].value - series[idx].value;
    if (dy > 0) posRates.push(dy / dtDays);
  }
  const rBurn = posRates.length > 0 ? median(posRates) : 0;
  const freezeGapDays = Number(medianGap.toFixed(1));

  // Fit Theil-Sen crest slope b_crest on cycle peaks
  const peakPts: TimeSeriesPoint[] = drops.map((d) => ({ ts: d.peakTs, value: d.peakVal }));
  const t0p = peakPts[0].ts;
  const crestFit =
    peakPts.length === 2
      ? {
          slopePerDay:
            (peakPts[1].value - peakPts[0].value) /
            Math.max(1, (peakPts[1].ts - peakPts[0].ts) / MS_PER_DAY),
          intercept: peakPts[0].value,
        }
      : theilSenCore(peakPts, t0p);
  const bCrest = crestFit.slopePerDay;
  const aCrest = crestFit.intercept;

  const horizonCapDays = computeHorizonCapDays("acute_burn", opts, historyDays, false, 0);
  const dataQuality: DataQuality =
    historyDays >= 30 && n >= 20
      ? "high"
      : historyDays >= 14 && n >= 10
        ? "medium"
        : historyDays >= minDays && n >= 4
          ? "early"
          : "insufficient";
  if (dataQuality === "insufficient") return null;

  const emitCone = Boolean(opts.includeConePoints);
  const fittedLastCrest = aCrest + bCrest * ((lastPt.ts - t0p) / MS_PER_DAY);
  const crestBase = Math.max(yNow, fittedLastCrest);

  // Rising crest -> solve crest p10/p50/p90 via t80(k - 2) and let calendarCapped gate dates
  if (bCrest > 0) {
    const rawCrestP50 = Math.max(0, (opts.limit - crestBase) / bCrest);
    const k = peakPts.length;
    const dfCrest = Math.max(1, k - 2);
    const xsP = peakPts.map((p) => (p.ts - t0p) / MS_PER_DAY);
    const xMeanP = xsP.reduce((a, b) => a + b, 0) / k;
    let sxxP = 0;
    const residsP: number[] = [];
    for (let j = 0; j < k; j++) {
      sxxP += (xsP[j] - xMeanP) * (xsP[j] - xMeanP);
      residsP.push(peakPts[j].value - (aCrest + bCrest * xsP[j]));
    }
    const sigmaCrest = Math.max(robustScale(residsP, dfCrest), 0.05 * avgDrop);
    const xLastP = (lastPt.ts - t0p) / MS_PER_DAY;
    const seAtDays = (d: number) => {
      if (d <= 0) return 0;
      const xH = xLastP + d;
      const lev = sxxP > 1e-9 ? ((xH - xMeanP) * (xH - xMeanP)) / sxxP : 0;
      return sigmaCrest * Math.sqrt(1 + 1 / k + lev);
    };
    const t80 = tCritical80(dfCrest);
    const evalP50 = (d: number) => Math.max(0, crestBase + bCrest * d);
    const evalUpper90 = (d: number) => Math.max(0, crestBase + bCrest * d + t80 * seAtDays(d));
    const evalLower10 = (d: number) => Math.max(0, crestBase + bCrest * d - t80 * seAtDays(d));

    const daysP50 = Math.min(MAX_FORECAST_DAYS, roundDays(rawCrestP50));
    const rawP10 = bisectCrossing(
      evalUpper90,
      opts.limit,
      0,
      Math.min(MAX_FORECAST_DAYS, Math.max(rawCrestP50, 1)),
    );
    const daysP10 = rawP10 !== null ? Math.min(daysP50, roundDays(rawP10)) : daysP50;
    const rawP90 = bisectCrossing(
      evalLower10,
      opts.limit,
      Math.min(MAX_FORECAST_DAYS, rawCrestP50),
      MAX_FORECAST_DAYS,
    );
    const daysP90 =
      rawP90 !== null ? Math.max(daysP50, Math.min(MAX_FORECAST_DAYS, roundDays(rawP90))) : null;

    let daysSoftP50: number | null = null;
    if (opts.softLimit && opts.softLimit > 0) {
      daysSoftP50 =
        crestBase >= opts.softLimit
          ? 0
          : Math.min(MAX_FORECAST_DAYS, roundDays((opts.softLimit - crestBase) / bCrest));
    }

    const dEval = Math.min(90, daysP50);
    const coneWidth = evalUpper90(dEval) - evalLower10(dEval);
    const wideConeSuppressed = opts.limit > 0 && coneWidth >= opts.limit;
    const p10Suppressed = Boolean(wideConeSuppressed || daysP50 > 365 || dataQuality === "early");
    const calendarCapped = isCalendarCapped(daysP50, horizonCapDays);

    let observedPoints: ObservedSeriesPoint[] | undefined;
    let projectedPoints: ForecastConePoint[] | undefined;
    if (emitCone) {
      observedPoints = series.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => {
        const daysFromLast = (p.ts - lastPt.ts) / MS_PER_DAY;
        return {
          date: new Date(p.ts).toISOString().slice(0, 10),
          ts: p.ts,
          value: p.value,
          fitted: Math.max(0, crestBase + bCrest * daysFromLast),
        };
      });
      const horizon = opts.coneHorizonDays ?? 180;
      const step = Math.max(1, horizon / 18);
      projectedPoints = [];
      for (let s = 1; s <= 18; s++) {
        const d = Number((s * step).toFixed(2));
        projectedPoints.push({
          date: addDaysIso(lastPt.ts, d),
          ts: lastPt.ts + Math.round(d * MS_PER_DAY),
          p10: evalLower10(d),
          p50: evalP50(d),
          p90: evalUpper90(d),
        });
      }
    }

    return {
      history_days: historyDays,
      regime_days: historyDays,
      sample_count: n,
      min_days_required: minDays,
      granularity: "daily",
      model_name: "sawtooth_cycle",
      model_badge: "Rising freeze cycle",
      model_explanation:
        "Autovacuum freezes periodically, but each cycle peaks higher than the last",
      metric_class: "acute_burn",
      horizon_cap_days: horizonCapDays,
      calendar_capped: calendarCapped,
      wide_cone_suppressed: wideConeSuppressed,
      p10_suppressed: p10Suppressed,
      freeze_gap_days: freezeGapDays,
      xid_burn_per_day: Math.round(rBurn),
      changepoint_detected: false,
      changepoint_date: null,
      seasonal_adjusted: false,
      data_quality: dataQuality,
      slope_per_day: Number(bCrest.toPrecision(4)),
      days_to_limit_p10: daysP10,
      days_to_limit_p50: daysP50,
      days_to_limit_p90: daysP90,
      breach_date_p10:
        !calendarCapped && !p10Suppressed ? addDaysIso(lastPt.ts, daysP10) : null,
      breach_date_p50: !calendarCapped ? addDaysIso(lastPt.ts, daysP50) : null,
      breach_date_p90:
        daysP90 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP90) : null,
      days_to_soft_limit_p50: daysSoftP50,
      soft_breach_date_p50:
        daysSoftP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysSoftP50) : null,
      compound_growth: null,
      confidence_note: `Rising freeze-cycle peaks every ~${freezeGapDays}d (${(rBurn / 1e6).toFixed(1)}M/d XID burn).`,
      ...(observedPoints ? { observed_points: observedPoints } : {}),
      ...(projectedPoints ? { projected_points: projectedPoints } : {}),
    };
  }

  // Bounded sawtooth cycle (flat crest or rising crest beyond H_cap)
  const peakLevel = Math.max(yNow, medPeak);
  const troughLevel = Math.max(0, Math.min(yNow, peakLevel - avgDrop));
  const upperBand = peakLevel + Math.max(0, maxPreDropPeak - peakLevel, 0.1 * avgDrop);

  let observedPoints: ObservedSeriesPoint[] | undefined;
  let projectedPoints: ForecastConePoint[] | undefined;
  if (emitCone) {
    observedPoints = series.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => ({
      date: new Date(p.ts).toISOString().slice(0, 10),
      ts: p.ts,
      value: p.value,
      fitted: peakLevel,
    }));
    const horizon = opts.coneHorizonDays ?? 180;
    const step = Math.max(1, Math.round(horizon / 12));
    projectedPoints = [
      {
        date: addDaysIso(lastPt.ts, 0),
        ts: lastPt.ts,
        p10: yNow,
        p50: yNow,
        p90: yNow,
      },
    ];
    for (let d = step; d < horizon; d += step) {
      projectedPoints.push({
        date: addDaysIso(lastPt.ts, d),
        ts: lastPt.ts + Math.round(d * MS_PER_DAY),
        p10: troughLevel,
        p50: peakLevel,
        p90: upperBand,
      });
    }
    projectedPoints.push({
      date: addDaysIso(lastPt.ts, horizon),
      ts: lastPt.ts + Math.round(horizon * MS_PER_DAY),
      p10: troughLevel,
      p50: peakLevel,
      p90: upperBand,
    });
  }

  return {
    history_days: historyDays,
    regime_days: historyDays,
    sample_count: n,
    min_days_required: minDays,
    granularity: "daily",
    model_name: "sawtooth_cycle",
    model_badge: "Autovacuum freeze cycle",
    model_explanation:
      "Regular anti-wraparound freezes keep XID age bounded within a repeating cycle",
    metric_class: "acute_burn",
    horizon_cap_days: horizonCapDays,
    calendar_capped: false,
    wide_cone_suppressed: false,
    p10_suppressed: true,
    freeze_gap_days: freezeGapDays,
    xid_burn_per_day: Math.round(rBurn),
    changepoint_detected: false,
    changepoint_date: null,
    seasonal_adjusted: false,
    data_quality: dataQuality,
    slope_per_day: 0,
    days_to_limit_p10: null,
    days_to_limit_p50: null,
    days_to_limit_p90: null,
    breach_date_p10: null,
    breach_date_p50: null,
    breach_date_p90: null,
    days_to_soft_limit_p50: null,
    soft_breach_date_p50: null,
    compound_growth: null,
    confidence_note: `Bounded autovacuum freeze cycle (every ~${freezeGapDays}d, ${(rBurn / 1e6).toFixed(1)}M/d XID burn — no wraparound crossing projected).`,
    ...(observedPoints ? { observed_points: observedPoints } : {}),
    ...(projectedPoints ? { projected_points: projectedPoints } : {}),
  };
}

// =============================================================================
// Smart Forecast v2 for cumulative storage (W1_total_storage, W2_table_size_32tb)
// =============================================================================

const MC_PATHS = 1000;
const MC_SEED = 42;
const DAMPED_PHI = 0.96;
const SES_ALPHAS = [0.03, 0.06, 0.12, 0.22, 0.35] as const;

/** Deterministic 32-bit PRNG (Mulberry32). */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal draw via Box-Muller transform. */
function nextNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Linear-interpolated quantile on a sorted array of finite numbers. */
function quantileSorted(sorted: number[], p: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const idx = Math.max(0, Math.min(n - 1, p * (n - 1)));
  const lo = Math.floor(idx);
  const hi = Math.min(n - 1, lo + 1);
  const frac = idx - lo;
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

/** Order-statistic quantile on sorted crossing times (may contain Infinity). */
function crossingQuantile(sortedTimes: number[], p: number): number | null {
  const n = sortedTimes.length;
  if (n === 0) return null;
  const idx = Math.min(n - 1, Math.max(0, Math.floor(p * (n - 1))));
  const v = sortedTimes[idx];
  return Number.isFinite(v) ? v : null;
}

/** Robust Huber M-estimator (IRLS, k = 1.345) with MAD / IQR scale. */
function huberMean(values: number[], k = 1.345, maxIter = 20): { mu: number; scale: number } {
  const n = values.length;
  if (n === 0) return { mu: 0, scale: 0 };
  if (n === 1) return { mu: values[0], scale: 0 };

  let mu = median(values);
  const absDevs = values.map((v) => Math.abs(v - mu));
  let scale = 1.4826 * median(absDevs);
  if (scale <= 1e-12) {
    const sorted = [...values].sort((a, b) => a - b);
    const q1 = sorted[Math.floor(0.25 * (n - 1))];
    const q3 = sorted[Math.floor(0.75 * (n - 1))];
    scale = (q3 - q1) / 1.349;
    if (scale <= 1e-12) {
      return { mu, scale: 0 };
    }
  }

  const c = k * scale;
  for (let iter = 0; iter < maxIter; iter++) {
    let wSum = 0;
    let wySum = 0;
    for (let i = 0; i < n; i++) {
      const r = Math.abs(values[i] - mu);
      const w = r <= c ? 1 : c / r;
      wSum += w;
      wySum += w * values[i];
    }
    const nextMu = wSum > 0 ? wySum / wSum : mu;
    if (Math.abs(nextMu - mu) <= 1e-9 * Math.max(1, scale)) {
      mu = nextMu;
      break;
    }
    mu = nextMu;
  }
  return { mu, scale };
}

/**
 * Winsorize isolated 1-2 day spikes (e.g. +2 TiB bulk backfill) relative to a
 * 7-point local neighborhood without clipping sustained multi-week regime shifts.
 */
function winsorizeLocalSpikes(values: number[]): number[] {
  const n = values.length;
  if (n < 5) return [...values];
  const globalMed = median(values);
  const globalMad = 1.4826 * median(values.map((v) => Math.abs(v - globalMed)));

  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - 3);
    const hi = Math.min(n, i + 4);
    const win = values.slice(lo, hi);
    const locMed = median(win);
    const locMad = 1.4826 * median(win.map((v) => Math.abs(v - locMed)));
    const refScale = Math.max(locMad, globalMad, 1e-9 * Math.max(1, Math.abs(locMed)));
    const dev = values[i] - locMed;
    if (Math.abs(dev) > 4 * refScale) {
      out[i] = locMed + (dev >= 0 ? 1 : -1) * 3.5 * refScale;
    } else {
      out[i] = values[i];
    }
  }
  return out;
}

interface PeltResult {
  breaks: number[];
  regimeMeans: number[];
  lastBreak: number;
  rPelt: number;
  winsorized: number[];
}

/**
 * Exact DP optimal partitioning (PELT cost) on locally winsorized daily rates
 * with MBIC penalty 3.5 * ln(n) and adaptive minimum segment length.
 */
function peltSegmentRates(cleanRates: number[]): PeltResult {
  const n = cleanRates.length;
  const winsorized = winsorizeLocalSpikes(cleanRates);
  if (n === 0) {
    return { breaks: [], regimeMeans: [0], lastBreak: 0, rPelt: 0, winsorized };
  }
  const minSeg = n >= 60 ? 14 : Math.max(7, Math.floor(n / 4));
  if (n < 2 * minSeg) {
    const mu = Math.max(0, huberMean(cleanRates).mu);
    return { breaks: [], regimeMeans: [mu], lastBreak: 0, rPelt: mu, winsorized };
  }

  // Shifted prefix sums for O(1) numerically stable segment SSE
  let sumZ = 0;
  for (let i = 0; i < n; i++) sumZ += winsorized[i];
  const meanZ = sumZ / n;

  const pref = new Array<number>(n + 1);
  const prefSq = new Array<number>(n + 1);
  pref[0] = 0;
  prefSq[0] = 0;
  for (let i = 0; i < n; i++) {
    const u = winsorized[i] - meanZ;
    pref[i + 1] = pref[i] + u;
    prefSq[i + 1] = prefSq[i] + u * u;
  }

  const segSse = (s: number, e: number): number => {
    const len = e - s;
    const sum = pref[e] - pref[s];
    const sq = prefSq[e] - prefSq[s];
    return Math.max(0, sq - (sum * sum) / len);
  };

  const totalSse = segSse(0, n);
  if (totalSse <= 1e-18) {
    const mu = Math.max(0, huberMean(cleanRates).mu);
    return { breaks: [], regimeMeans: [mu], lastBreak: 0, rPelt: mu, winsorized };
  }

  // First-difference robust noise estimator (uncontaminated by step changes)
  const diffs = new Array<number>(n - 1);
  for (let i = 1; i < n; i++) {
    diffs[i - 1] = (winsorized[i] - winsorized[i - 1]) / Math.SQRT2;
  }
  const medDiff = median(diffs);
  const sigmaDiff = 1.4826 * median(diffs.map((d) => Math.abs(d - medDiff)));
  const scaleRef = Math.max(Math.abs(median(winsorized)), Math.sqrt(totalSse / n), 1e-9);
  const sigma = Math.max(sigmaDiff, 0.05 * scaleRef);
  const sigma2 = sigma * sigma;
  const penalty = 3.5 * Math.log(n);

  const dp = new Array<number>(n + 1).fill(Number.POSITIVE_INFINITY);
  const prev = new Array<number>(n + 1).fill(-1);
  dp[0] = -penalty;

  for (let t = minSeg; t <= n; t++) {
    let bestCost = dp[0] + segSse(0, t) / sigma2 + penalty;
    let bestS = 0;
    for (let s = minSeg; s <= t - minSeg; s++) {
      const c = dp[s] + segSse(s, t) / sigma2 + penalty;
      if (c < bestCost) {
        bestCost = c;
        bestS = s;
      }
    }
    dp[t] = bestCost;
    prev[t] = bestS;
  }

  const boundaries: number[] = [];
  let cur = n;
  while (cur > 0 && prev[cur] >= 0) {
    boundaries.push(cur);
    cur = prev[cur];
  }
  boundaries.push(0);
  boundaries.reverse();

  const breaks = boundaries.slice(1, -1);
  const regimeMeans: number[] = [];
  for (let b = 0; b < boundaries.length - 1; b++) {
    const seg = cleanRates.slice(boundaries[b], boundaries[b + 1]);
    regimeMeans.push(Math.max(0, huberMean(seg).mu));
  }
  const lastBreak = breaks.length > 0 ? breaks[breaks.length - 1] : 0;
  const rPelt = regimeMeans.length > 0 ? regimeMeans[regimeMeans.length - 1] : 0;

  return { breaks, regimeMeans, lastBreak, rPelt, winsorized };
}

/** Huber-clipped Simple Exponential Smoothing on daily rates. */
function fitHuberSes(rates: number[], baseScale: number): { rSes: number; bestAlpha: number } {
  const n = rates.length;
  if (n === 0) return { rSes: 0, bestAlpha: 0.12 };
  if (n === 1) return { rSes: Math.max(0, rates[0]), bestAlpha: 0.12 };

  const initLevel = huberMean(rates.slice(0, Math.min(7, n))).mu;
  const warmup = Math.min(7, Math.floor(n / 3));

  let bestAlpha: number = SES_ALPHAS[2];
  let bestLevel = initLevel;
  let bestLoss = Number.POSITIVE_INFINITY;

  for (let a = 0; a < SES_ALPHAS.length; a++) {
    const alpha = SES_ALPHAS[a];
    let level = initLevel;
    let loss = 0;
    for (let t = 0; t < n; t++) {
      const err = rates[t] - level;
      const absErr = Math.abs(err);
      const clip = Math.max(2.5 * baseScale, 0.5 * Math.max(Math.abs(level), baseScale, 1e-9));
      if (t >= warmup) {
        loss += absErr <= clip ? 0.5 * err * err : clip * (absErr - 0.5 * clip);
      }
      const clippedErr = Math.max(-clip, Math.min(clip, err));
      level += alpha * clippedErr;
    }
    if (loss < bestLoss) {
      bestLoss = loss;
      bestAlpha = alpha;
      bestLevel = level;
    }
  }

  return { rSes: Math.max(0, bestLevel), bestAlpha };
}

interface FourModelFit {
  rGlobal: number;
  rPelt: number;
  rSes: number;
  rRecent: number;
  bestAlpha: number;
  recentWin: number;
  globalScale: number;
  pelt: PeltResult;
}

function fitFourModels(cleanRates: number[]): FourModelFit {
  const n = cleanRates.length;
  const globalHuber = huberMean(cleanRates);
  const rGlobal = Math.max(0, globalHuber.mu);
  const pelt = peltSegmentRates(cleanRates);
  const { rSes, bestAlpha } = fitHuberSes(cleanRates, globalHuber.scale);
  const recentWin = Math.min(14, Math.max(7, Math.floor(0.1 * n)));
  const rRecent = Math.max(0, huberMean(cleanRates.slice(-recentWin)).mu);
  return {
    rGlobal,
    rPelt: pelt.rPelt,
    rSes,
    rRecent,
    bestAlpha,
    recentWin,
    globalScale: globalHuber.scale,
    pelt,
  };
}

function capAndNormalizeWeights(raw: number[], cap = 0.55): number[] {
  const w = [...raw];
  for (let iter = 0; iter < 6; iter++) {
    let sum = 0;
    for (let i = 0; i < w.length; i++) sum += w[i];
    if (sum <= 0) return w.map(() => 1 / w.length);
    for (let i = 0; i < w.length; i++) w[i] /= sum;

    let excess = 0;
    let freeSum = 0;
    for (let i = 0; i < w.length; i++) {
      if (w[i] > cap) {
        excess += w[i] - cap;
        w[i] = cap;
      } else {
        freeSum += w[i];
      }
    }
    if (excess <= 1e-12 || freeSum <= 1e-12) break;
    for (let i = 0; i < w.length; i++) {
      if (w[i] < cap) w[i] += excess * (w[i] / freeSum);
    }
  }
  let finalSum = 0;
  for (let i = 0; i < w.length; i++) finalSum += w[i];
  return finalSum > 0 ? w.map((v) => v / finalSum) : w.map(() => 1 / w.length);
}

/**
 * Compute ensemble weights [wGlobal, wPelt, wSes, wDamped]:
 * - m < 30: 50/50 global + ses
 * - 30 <= m < 75: equal 0.25
 * - m >= 75: 30d-ahead rolling-origin CV inverse-RMSE weights, shrunk 25% toward
 *   uniform 0.25, capped <= 0.55, normalized.
 */
function computeEnsembleWeights(cleanRates: number[], globalMu: number, globalScale: number): number[] {
  const m = cleanRates.length;
  if (m < 30) return [0.5, 0, 0.5, 0];
  if (m < 75) return [0.25, 0.25, 0.25, 0.25];

  const H = 30;
  const minCut = Math.max(40, Math.floor(m * 0.45));
  const maxCut = m - H;
  if (maxCut < minCut) return [0.25, 0.25, 0.25, 0.25];

  const origins: number[] = [];
  const step = Math.max(1, Math.floor((maxCut - minCut) / 6));
  for (let cut = minCut; cut < maxCut; cut += step) {
    origins.push(cut);
  }
  origins.push(maxCut);

  const sqErr = [0, 0, 0, 0];
  const dampedSumH = (DAMPED_PHI * (1 - Math.pow(DAMPED_PHI, H))) / (1 - DAMPED_PHI);

  for (let o = 0; o < origins.length; o++) {
    const cut = origins[o];
    const train = cleanRates.slice(0, cut);
    const fit = fitFourModels(train);

    let actual30 = 0;
    for (let j = cut; j < cut + H; j++) actual30 += cleanRates[j];

    const preds = [
      fit.rGlobal * H,
      fit.rPelt * H,
      fit.rSes * H,
      fit.rPelt * H + (fit.rRecent - fit.rPelt) * dampedSumH,
    ];
    for (let k = 0; k < 4; k++) {
      const e = preds[k] - actual30;
      sqErr[k] += e * e;
    }
  }

  const nOrigins = origins.length;
  const scaleFloor = Math.max(1e-6, 0.05 * H * Math.max(Math.abs(globalMu), globalScale, 1));
  const inv = [0, 0, 0, 0];
  let invSum = 0;
  for (let k = 0; k < 4; k++) {
    const rmse = Math.sqrt(sqErr[k] / nOrigins);
    inv[k] = 1 / (rmse + scaleFloor);
    invSum += inv[k];
  }
  const shrunk = inv.map((v) => 0.75 * (v / invSum) + 0.25 * 0.25);
  return capAndNormalizeWeights(shrunk, 0.55);
}

interface DropEvent {
  startIdx: number;
  endIdx: number;
  peakTs: number;
  peakVal: number;
  troughVal: number;
  dropMag: number;
  dropFrac: number;
  postIdx: number;
}

/**
 * Smart Forecast v2 for cumulative storage series (>= 28 daily points):
 *  (a) Pre-fit drop classifier: transient +S/-S pairing, scheduled retention
 *      envelope detection, and manual cleanup masking.
 *  (b) 4-model rolling-origin CV ensemble on clean daily rates.
 *  (c) Deterministic 1,000-path Monte Carlo (mulberry32 seed 42) for cone & ETAs.
 */
function forecastCumulativeStorageV2(
  series: TimeSeriesPoint[],
  opts: ForecastOptions,
  historyDays: number,
  minDays: number,
): ForecastResult {
  const nPts = series.length;
  const lastPt = series[nPts - 1];
  const yNow = lastPt.value;
  const emitCone = Boolean(opts.includeConePoints);

  const highDays = Math.max(30, minDays);
  const medDays = Math.max(28, minDays);
  const computeQuality = (days: number, samples: number): DataQuality => {
    if (days >= highDays && samples >= 20) return "high";
    if (days >= medDays && samples >= Math.min(10, medDays)) return "medium";
    if (days >= minDays && samples >= 4) return "early";
    return "insufficient";
  };

  // Already breached
  if (yNow >= opts.limit) {
    const tsCore = theilSenCore(series, series[0].ts);
    const slopeAtLimit = Number.isFinite(tsCore.slopePerDay)
      ? Number(tsCore.slopePerDay.toPrecision(4))
      : null;
    const observedPoints: ObservedSeriesPoint[] | undefined = emitCone
      ? series.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => ({
          date: new Date(p.ts).toISOString().slice(0, 10),
          ts: p.ts,
          value: p.value,
        }))
      : undefined;
    return {
      history_days: historyDays,
      regime_days: historyDays,
      sample_count: nPts,
      min_days_required: minDays,
      granularity: "daily",
      model_name: "rate_ensemble",
      model_badge: "Limit reached",
      model_explanation: "Current usage has already reached or passed the limit",
      metric_class: "cumulative_wall",
      horizon_cap_days: computeHorizonCapDays("cumulative_wall", opts, historyDays, false, 0),
      calendar_capped: false,
      wide_cone_suppressed: false,
      p10_suppressed: false,
      changepoint_detected: false,
      changepoint_date: null,
      seasonal_adjusted: false,
      data_quality: computeQuality(historyDays, nPts) === "insufficient" ? "instant" : computeQuality(historyDays, nPts),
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
      ...(observedPoints ? { observed_points: observedPoints } : {}),
    };
  }

  // ---------------------------------------------------------------------------
  // (a) Pre-fit drop classifier on d_t = ΔY / Δt
  // ---------------------------------------------------------------------------
  const L = nPts - 1;
  const dt = new Array<number>(L);
  const dy = new Array<number>(L);
  const rates = new Array<number>(L);
  const posDys: number[] = [];

  for (let i = 0; i < L; i++) {
    dt[i] = Math.max(1e-3, (series[i + 1].ts - series[i].ts) / MS_PER_DAY);
    dy[i] = series[i + 1].value - series[i].value;
    rates[i] = dy[i] / dt[i];
    if (dy[i] > 0) posDys.push(dy[i]);
  }

  const sPlus = posDys.length > 0 ? median(posDys) : 0;
  const medDy = median(dy);
  const sigD = 1.4826 * median(dy.map((v) => Math.abs(v - medDy)));

  const sustainedDrop = new Array<boolean>(L).fill(false);
  const masked = new Array<boolean>(L).fill(false);
  let transientCount = 0;

  // Identify raw drop candidates and check if they form a regular retention cadence (meanGap >= 1, cvGap < 0.35).
  // For fast 1-4d retention cadences (where single-day drops are ~1-3x sPlus and sigD is inflated by the cycle),
  // also check a periodic candidate set gated by consistent drop magnitudes (cvDropMag < 0.35).
  const rawDrop = new Array<boolean>(L).fill(false);
  for (let i = 0; i < L; i++) {
    const prevY = Math.max(0, series[i].value);
    const dropThresh = Math.max(0.015 * prevY, 3 * Math.max(sPlus, sigD));
    if (dy[i] < -dropThresh) rawDrop[i] = true;
  }

  const checkRegularCadence = (flags: boolean[], requireConsistentMag: boolean): boolean => {
    const evPeakTs: number[] = [];
    const evMags: number[] = [];
    let cIdx = 0;
    while (cIdx < L) {
      if (!flags[cIdx]) {
        cIdx++;
        continue;
      }
      const start = cIdx;
      let mag = 0;
      while (cIdx < L && flags[cIdx]) {
        mag += Math.abs(dy[cIdx]);
        cIdx++;
      }
      if (start === L - 1) continue;
      evPeakTs.push(series[start].ts);
      evMags.push(mag);
    }
    if (evPeakTs.length < 3) return false;
    const cGaps: number[] = [];
    for (let g = 1; g < evPeakTs.length; g++) {
      cGaps.push((evPeakTs[g] - evPeakTs[g - 1]) / MS_PER_DAY);
    }
    const cMeanGap = cGaps.reduce((a, b) => a + b, 0) / cGaps.length;
    if (cMeanGap < 1) return false;
    const cVarGap =
      cGaps.reduce((acc, g) => acc + (g - cMeanGap) * (g - cMeanGap), 0) / cGaps.length;
    const cCvGap = cMeanGap > 0 ? Math.sqrt(cVarGap) / cMeanGap : Number.POSITIVE_INFINITY;
    if (cCvGap >= 0.35) return false;
    if (requireConsistentMag) {
      if (cMeanGap >= 5) return false;
      const meanMag = evMags.reduce((a, b) => a + b, 0) / evMags.length;
      const varMag =
        evMags.reduce((acc, mVal) => acc + (mVal - meanMag) * (mVal - meanMag), 0) / evMags.length;
      const cvMag = meanMag > 0 ? Math.sqrt(varMag) / meanMag : Number.POSITIVE_INFINITY;
      if (cvMag >= 0.35) return false;
    }
    return true;
  };

  let isRegularCadence = checkRegularCadence(rawDrop, false);
  if (!isRegularCadence && sPlus > 0) {
    const fastDrop = new Array<boolean>(L).fill(false);
    for (let i = 0; i < L; i++) {
      const prevY = Math.max(0, series[i].value);
      const fastThresh = Math.max(0.015 * prevY, 0.8 * sPlus);
      if (dy[i] < -fastThresh) fastDrop[i] = true;
    }
    if (checkRegularCadence(fastDrop, true)) {
      isRegularCadence = true;
      for (let i = 0; i < L; i++) {
        if (fastDrop[i]) rawDrop[i] = true;
      }
    }
  }

  for (let i = 0; i < L; i++) {
    if (!rawDrop[i]) continue;
    const prevY = Math.max(0, series[i].value);
    const isFinal = i === L - 1;
    // Exempt regular-cadence drops from the 2-day isSustained check so 1-2d retention cycles are preserved
    const isSustained =
      isRegularCadence ||
      isFinal ||
      series[i + 2].value < prevY - 0.5 * Math.abs(dy[i]);
    if (isSustained) {
      sustainedDrop[i] = true;
    } else {
      // 1-day transient dip + next-day rebound: mask both without counting as cleanup
      masked[i] = true;
      if (i + 1 < L) masked[i + 1] = true;
      transientCount++;
    }
  }

  // Pair transient +S / -S bumps (pg_repack / weekend ETL) within +-7 daily steps.
  // Exempt regular-cadence drops unless dy[j] > 2.5 * sPlus AND the drop returns to the pre-jump baseline.
  const usedJump = new Set<number>();
  for (let i = 0; i < L; i++) {
    if (!sustainedDrop[i]) continue;
    const dropMag = Math.abs(dy[i]);
    let bestJ = -1;
    let bestDist = 999;
    const lo = Math.max(0, i - 7);
    const hi = Math.min(L - 1, i + 7);
    for (let j = lo; j <= hi; j++) {
      if (j === i || sustainedDrop[j] || masked[j] || usedJump.has(j)) continue;
      if (dy[j] >= 0.6 * dropMag && dy[j] <= 1.7 * dropMag) {
        if (isRegularCadence) {
          const isLargeSpike = dy[j] > 2.5 * Math.max(sPlus, 1e-9);
          const expectedBaseline = series[j].value + sPlus * Math.max(0, i + 1 - j);
          const returnsToBaseline =
            j < i && Math.abs(series[i + 1].value - expectedBaseline) <= 0.4 * dropMag;
          if (!isLargeSpike || !returnsToBaseline) continue;
        }
        const dist = Math.abs(j - i);
        // Prefer closest jump; tie-break jump before drop (j < i)
        if (dist < bestDist || (dist === bestDist && j < i && bestJ > i)) {
          bestDist = dist;
          bestJ = j;
        }
      }
    }
    if (bestJ >= 0) {
      usedJump.add(bestJ);
      masked[i] = true;
      masked[bestJ] = true;
      sustainedDrop[i] = false;
      transientCount++;
    }
  }

  // Merge consecutive unpaired sustained drop days into single cleanup/retention events
  const dropEvents: DropEvent[] = [];
  let idx = 0;
  while (idx < L) {
    if (!sustainedDrop[idx]) {
      idx++;
      continue;
    }
    const startIdx = idx;
    let dropSum = 0;
    while (idx < L && sustainedDrop[idx]) {
      masked[idx] = true;
      dropSum += Math.abs(dy[idx]);
      idx++;
    }
    const endIdx = idx - 1;
    // Do not count an isolated, unconfirmed 1-sample drop on the final day as a cleanup or reset
    if (startIdx === L - 1) {
      continue;
    }
    const peakVal = series[startIdx].value;
    dropEvents.push({
      startIdx,
      endIdx,
      peakTs: series[startIdx].ts,
      peakVal,
      troughVal: series[endIdx + 1].value,
      dropMag: dropSum,
      dropFrac: peakVal > 0 ? dropSum / peakVal : 0,
      postIdx: endIdx + 1,
    });
  }

  // Scheduled retention (pg_partman) & creeping retention check — strictly requires >= 3 drops
  if (dropEvents.length >= 3) {
    const gaps: number[] = [];
    for (let g = 1; g < dropEvents.length; g++) {
      gaps.push((dropEvents[g].peakTs - dropEvents[g - 1].peakTs) / MS_PER_DAY);
    }
    const meanGap = gaps.reduce((a, b) => a + b, 0) / gaps.length;
    const varGap =
      gaps.length >= 2
        ? gaps.reduce((acc, g) => acc + (g - meanGap) * (g - meanGap), 0) / gaps.length
        : 0;
    const cvGap = meanGap > 0 ? Math.sqrt(varGap) / meanGap : Number.POSITIVE_INFINITY;
    const avgDrop = dropEvents.reduce((a, ev) => a + ev.dropMag, 0) / dropEvents.length;

    const peakPts: TimeSeriesPoint[] = dropEvents.map((ev) => ({ ts: ev.peakTs, value: ev.peakVal }));
    const peakFit = theilSenCore(peakPts, peakPts[0].ts);
    const peakSlope = peakFit.slopePerDay;

    const lastEv = dropEvents[dropEvents.length - 1];
    const daysSinceLastDrop = (lastPt.ts - lastEv.peakTs) / MS_PER_DAY;
    const maxPreDropPeak = Math.max(...dropEvents.map((ev) => ev.peakVal));
    let maxAfterLastDrop = yNow;
    for (let p = lastEv.postIdx; p < nPts; p++) {
      if (series[p].value > maxAfterLastDrop) maxAfterLastDrop = series[p].value;
    }

    const retentionActive =
      daysSinceLastDrop <= Math.max(meanGap * 1.75, meanGap + 7) &&
      maxAfterLastDrop <= maxPreDropPeak + Math.max(0, peakSlope * meanGap) + 0.5 * avgDrop;

    const retentionHCap = computeHorizonCapDays("cumulative_wall", opts, historyDays, false, 0);
    const retentionQuality = computeQuality(historyDays, nPts);

    // Flat peaks -> retention_envelope (slope = 0, no breach projected)
    if (
      meanGap >= 1 &&
      cvGap < 0.35 &&
      peakSlope * meanGap < 0.15 * avgDrop &&
      peakSlope <= 0.1 * Math.max(sPlus, 1e-9) &&
      retentionActive
    ) {
      const medianPeak = median(dropEvents.map((ev) => ev.peakVal));
      const peakLevel = Math.max(yNow, medianPeak);
      const troughLevel = Math.max(0, Math.min(yNow, peakLevel - avgDrop));
      const upperBand = peakLevel + Math.max(0, maxPreDropPeak - peakLevel, 0.1 * avgDrop);

      let observedPoints: ObservedSeriesPoint[] | undefined;
      let projectedPoints: ForecastConePoint[] | undefined;
      if (emitCone) {
        observedPoints = series.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => ({
          date: new Date(p.ts).toISOString().slice(0, 10),
          ts: p.ts,
          value: p.value,
          fitted: peakLevel,
        }));
        const retHorizon = Math.max(opts.coneHorizonDays ?? 180, 365);
        const step = retHorizon <= 450 ? 15 : 30;
        projectedPoints = [
          {
            date: addDaysIso(lastPt.ts, 0),
            ts: lastPt.ts,
            p10: yNow,
            p50: yNow,
            p90: yNow,
          },
        ];
        for (let d = step; d < retHorizon; d += step) {
          projectedPoints.push({
            date: addDaysIso(lastPt.ts, d),
            ts: lastPt.ts + Math.round(d * MS_PER_DAY),
            p10: troughLevel,
            p50: peakLevel,
            p90: upperBand,
          });
        }
        projectedPoints.push({
          date: addDaysIso(lastPt.ts, retHorizon),
          ts: lastPt.ts + Math.round(retHorizon * MS_PER_DAY),
          p10: troughLevel,
          p50: peakLevel,
          p90: upperBand,
        });
      }

      return {
        history_days: historyDays,
        regime_days: historyDays,
        sample_count: nPts,
        min_days_required: minDays,
        granularity: "daily",
        model_name: "retention_envelope",
        model_badge: "Scheduled retention",
        model_explanation: "Regular drops with flat peaks — steady usage, no runaway growth",
        metric_class: "cumulative_wall",
        horizon_cap_days: retentionHCap,
        calendar_capped: false,
        wide_cone_suppressed: false,
        p10_suppressed: true,
        changepoint_detected: false,
        changepoint_date: null,
        seasonal_adjusted: false,
        data_quality: retentionQuality,
        slope_per_day: 0,
        days_to_limit_p10: null,
        days_to_limit_p50: null,
        days_to_limit_p90: null,
        breach_date_p10: null,
        breach_date_p50: null,
        breach_date_p90: null,
        days_to_soft_limit_p50: null,
        soft_breach_date_p50: null,
        compound_growth: null,
        confidence_note: "Scheduled retention detected (regular drops with flat peak envelope — no crossing projected).",
        ...(observedPoints ? { observed_points: observedPoints } : {}),
        ...(projectedPoints ? { projected_points: projectedPoints } : {}),
      };
    }

    // Creeping peaks (0 < peakSlope < 0.95 * sPlus) -> creeping_retention with peak-residual RW cone
    if (
      meanGap >= 1 &&
      cvGap < 0.35 &&
      peakSlope > 0 &&
      peakSlope < 0.95 * Math.max(sPlus, 1e-9) &&
      retentionActive
    ) {
      const peakFitAtNow =
        peakFit.intercept + peakSlope * ((lastPt.ts - peakPts[0].ts) / MS_PER_DAY);
      const baseLevel = Math.max(yNow, peakFitAtNow);

      // Peak-residual Random Walk with Drift prediction interval
      const normPeakResids: number[] = [];
      for (let j = 1; j < peakPts.length; j++) {
        const dtPeak = Math.max(1e-3, (peakPts[j].ts - peakPts[j - 1].ts) / MS_PER_DAY);
        const dyPeak = peakPts[j].value - peakPts[j - 1].value;
        normPeakResids.push((dyPeak - peakSlope * dtPeak) / Math.sqrt(dtPeak));
      }
      const mPeak = Math.max(1, normPeakResids.length);
      const dfPeak = Math.max(1, mPeak - 1);
      const sigmaPeakDaily = Math.max(
        robustScale(normPeakResids, dfPeak),
        (0.05 * avgDrop) / Math.sqrt(Math.max(1, meanGap)),
      );
      const peakSpanDays = Math.max(1, mPeak * meanGap);
      const seAtDays = (d: number) => {
        if (d <= 0) return 0;
        return sigmaPeakDaily * Math.sqrt(d * (1 + d / peakSpanDays));
      };
      const t80 = tCritical80(dfPeak);
      const evalP50 = (d: number) => Math.max(0, baseLevel + peakSlope * d);
      const evalUpper90 = (d: number) => Math.max(0, baseLevel + peakSlope * d + t80 * seAtDays(d));
      const evalLower10 = (d: number) => Math.max(0, baseLevel + peakSlope * d - t80 * seAtDays(d));

      let daysP50: number | null = null;
      let daysP10: number | null = null;
      let daysP90: number | null = null;
      if (baseLevel >= opts.limit) {
        daysP50 = 0;
        daysP10 = 0;
        daysP90 = 0;
      } else {
        const rawP50 = Math.max(0, (opts.limit - baseLevel) / peakSlope);
        daysP50 = Math.min(MAX_FORECAST_DAYS, roundDays(rawP50));
        const rawP10 = bisectCrossing(
          evalUpper90,
          opts.limit,
          0,
          Math.min(MAX_FORECAST_DAYS, Math.max(rawP50, 1)),
        );
        daysP10 = rawP10 !== null ? Math.min(daysP50, roundDays(rawP10)) : daysP50;
        const rawP90 = bisectCrossing(
          evalLower10,
          opts.limit,
          Math.min(MAX_FORECAST_DAYS, rawP50),
          MAX_FORECAST_DAYS,
        );
        daysP90 =
          rawP90 !== null ? Math.max(daysP50, Math.min(MAX_FORECAST_DAYS, roundDays(rawP90))) : null;
      }

      let daysSoftP50: number | null = null;
      if (opts.softLimit && opts.softLimit > 0) {
        daysSoftP50 =
          baseLevel >= opts.softLimit
            ? 0
            : Math.min(MAX_FORECAST_DAYS, roundDays((opts.softLimit - baseLevel) / peakSlope));
      }

      const dEval = Math.min(90, daysP50 ?? 90);
      const coneWidth = evalUpper90(dEval) - evalLower10(dEval);
      const wideConeSuppressed = daysP50 !== 0 && opts.limit > 0 && coneWidth >= opts.limit;
      const p10Suppressed =
        daysP50 !== 0 &&
        Boolean(
          wideConeSuppressed || daysP50 === null || daysP50 > 365 || retentionQuality === "early",
        );
      const calendarCapped = isCalendarCapped(daysP50, retentionHCap);

      let observedPoints: ObservedSeriesPoint[] | undefined;
      let projectedPoints: ForecastConePoint[] | undefined;
      if (emitCone) {
        observedPoints = series.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => {
          const daysFromLast = (p.ts - lastPt.ts) / MS_PER_DAY;
          return {
            date: new Date(p.ts).toISOString().slice(0, 10),
            ts: p.ts,
            value: p.value,
            fitted: Math.max(0, baseLevel + peakSlope * daysFromLast),
          };
        });
        const coneHorizon = Math.max(
          opts.coneHorizonDays ?? 180,
          Math.min(1825, Math.max(365, (daysP50 ?? 730) + 180)),
        );
        const step = coneHorizon <= 450 ? 15 : coneHorizon <= 900 ? 20 : 30;
        projectedPoints = [
          {
            date: addDaysIso(lastPt.ts, 0),
            ts: lastPt.ts,
            p10: baseLevel,
            p50: baseLevel,
            p90: baseLevel,
          },
        ];
        for (let d = step; d < coneHorizon; d += step) {
          projectedPoints.push({
            date: addDaysIso(lastPt.ts, d),
            ts: lastPt.ts + Math.round(d * MS_PER_DAY),
            p10: evalLower10(d),
            p50: evalP50(d),
            p90: evalUpper90(d),
          });
        }
        projectedPoints.push({
          date: addDaysIso(lastPt.ts, coneHorizon),
          ts: lastPt.ts + Math.round(coneHorizon * MS_PER_DAY),
          p10: evalLower10(coneHorizon),
          p50: evalP50(coneHorizon),
          p90: evalUpper90(coneHorizon),
        });
      }

      return {
        history_days: historyDays,
        regime_days: historyDays,
        sample_count: nPts,
        min_days_required: minDays,
        granularity: "daily",
        model_name: "creeping_retention",
        model_badge: "Creeping retention",
        model_explanation:
          "Periodic drops remove part of growth, but peaks are still creeping higher",
        metric_class: "cumulative_wall",
        horizon_cap_days: retentionHCap,
        calendar_capped: calendarCapped,
        wide_cone_suppressed: wideConeSuppressed,
        p10_suppressed: p10Suppressed,
        changepoint_detected: false,
        changepoint_date: null,
        seasonal_adjusted: false,
        data_quality: retentionQuality,
        slope_per_day: Number(peakSlope.toPrecision(4)),
        days_to_limit_p10: daysP10,
        days_to_limit_p50: daysP50,
        days_to_limit_p90: daysP90,
        breach_date_p10:
          daysP10 !== null && !calendarCapped && !p10Suppressed ? addDaysIso(lastPt.ts, daysP10) : null,
        breach_date_p50: daysP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP50) : null,
        breach_date_p90: daysP90 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP90) : null,
        days_to_soft_limit_p50: daysSoftP50,
        soft_breach_date_p50:
          daysSoftP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysSoftP50) : null,
        compound_growth: null,
        confidence_note: `Creeping retention detected (${dropEvents.length} periodic drops every ~${Math.round(meanGap)}d with net rising peaks).`,
        ...(observedPoints ? { observed_points: observedPoints } : {}),
        ...(projectedPoints ? { projected_points: projectedPoints } : {}),
      };
    }
  }

  // Guard: massive recent structural reset (>= 50% of total DB/relation dropped < minDays ago,
  // confirmed with >= 2 post-reset samples) -> wait for post-reset history honestly.
  for (let e = dropEvents.length - 1; e >= 0; e--) {
    const ev = dropEvents[e];
    const postSamples = nPts - ev.postIdx;
    const postDays = Math.round((lastPt.ts - series[ev.postIdx].ts) / MS_PER_DAY);
    if (ev.dropFrac >= 0.5 && postSamples >= 2 && postDays < minDays) {
      const postRegime = series.slice(ev.postIdx);
      const roughSpan = Math.max(1, (lastPt.ts - postRegime[0].ts) / MS_PER_DAY);
      const roughSlope = (lastPt.value - postRegime[0].value) / roughSpan;
      const observedPoints: ObservedSeriesPoint[] | undefined = emitCone
        ? postRegime.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => ({
            date: new Date(p.ts).toISOString().slice(0, 10),
            ts: p.ts,
            value: p.value,
          }))
        : undefined;
      return {
        history_days: historyDays,
        regime_days: postDays,
        sample_count: postSamples,
        min_days_required: minDays,
        granularity: "daily",
        model_name: "rate_ensemble",
        model_badge: "Waiting for post-drop data",
        model_explanation: "Large storage drop detected recently — waiting for enough post-drop history",
        metric_class: "cumulative_wall",
        horizon_cap_days: computeHorizonCapDays("cumulative_wall", opts, postDays, false, 0),
        calendar_capped: false,
        wide_cone_suppressed: false,
        p10_suppressed: true,
        changepoint_detected: true,
        changepoint_date: new Date(series[ev.postIdx].ts).toISOString().slice(0, 10),
        seasonal_adjusted: false,
        data_quality: "insufficient",
        slope_per_day: Number.isFinite(roughSlope) ? Number(roughSlope.toPrecision(4)) : null,
        days_to_limit_p10: null,
        days_to_limit_p50: null,
        days_to_limit_p90: null,
        breach_date_p10: null,
        breach_date_p50: null,
        breach_date_p90: null,
        days_to_soft_limit_p50: null,
        soft_breach_date_p50: null,
        confidence_note: `Need at least ${minDays} days of continuous post-reset history (have ${postDays}d, ${postSamples} daily samples).`,
        ...(observedPoints ? { observed_points: observedPoints } : {}),
      };
    }
  }

  // Build clean I(0) daily rate sequence
  const cleanupCount = dropEvents.length;
  const dropRatioThresh = opts.dropRatioThreshold ?? 0.15;
  let latestMajorDropSeriesIdx = -1;
  for (let e = 0; e < dropEvents.length; e++) {
    if (dropEvents[e].dropFrac >= dropRatioThresh) {
      latestMajorDropSeriesIdx = dropEvents[e].postIdx;
    }
  }

  const cleanRates: number[] = [];
  const cleanIndices: number[] = [];
  for (let i = 0; i < L; i++) {
    if (!masked[i]) {
      cleanRates.push(rates[i]);
      cleanIndices.push(i);
    }
  }
  // Fallback if nearly every day was masked
  if (cleanRates.length < 5) {
    cleanRates.length = 0;
    cleanIndices.length = 0;
    for (let i = 0; i < L; i++) {
      cleanRates.push(rates[i]);
      cleanIndices.push(i);
    }
  }

  const m = cleanRates.length;

  // ---------------------------------------------------------------------------
  // (b) 4-model rolling-origin CV ensemble on clean d_t
  // ---------------------------------------------------------------------------
  const fit = fitFourModels(cleanRates);
  let { rGlobal, rPelt, rSes, rRecent } = fit;
  const { bestAlpha, recentWin, globalScale, pelt } = fit;
  const weights = computeEnsembleWeights(cleanRates, rGlobal, globalScale);

  // Within-regime residuals on locally winsorized clean rates (outlier-safe scale)
  const regimeBoundaries = [0, ...pelt.breaks, m];
  const resids = new Array<number>(m);
  for (let seg = 0; seg < regimeBoundaries.length - 1; seg++) {
    const segStart = regimeBoundaries[seg];
    const segEnd = regimeBoundaries[seg + 1];
    const segMean = pelt.regimeMeans[seg] ?? rPelt;
    for (let i = segStart; i < segEnd; i++) {
      resids[i] = pelt.winsorized[i] - segMean;
    }
  }
  const medResid = median(resids);
  let sigmaInnov = 1.4826 * median(resids.map((r) => Math.abs(r - medResid)));
  if (sigmaInnov <= 1e-12) {
    const sortedRes = [...resids].sort((a, b) => a - b);
    const q1 = sortedRes[Math.floor(0.25 * (m - 1))];
    const q3 = sortedRes[Math.floor(0.75 * (m - 1))];
    sigmaInnov = (q3 - q1) / 1.349;
  }

  // Newey & West (1987) Bartlett multi-lag long-run variance estimator over lags k = 1..L:
  // captures both lag-1 observation jitter and multi-day mean-reverting cycles (e.g. 4-day
  // spikes/drops with lag-2..6 negative autocorrelation) without blowing up the cone.
  const nRes = resids.length;
  let meanRes = 0;
  for (let i = 0; i < nRes; i++) meanRes += resids[i];
  if (nRes > 0) meanRes /= nRes;
  let gamma0 = 0;
  for (let i = 0; i < nRes; i++) {
    const d = resids[i] - meanRes;
    gamma0 += d * d;
  }
  let rho1Clean = 0;
  let lrvRatio = 1;
  if (gamma0 > 1e-12 && nRes >= 2) {
    let gamma1 = 0;
    for (let i = 1; i < nRes; i++) {
      gamma1 += (resids[i] - meanRes) * (resids[i - 1] - meanRes);
    }
    rho1Clean = Math.max(-0.48, Math.min(0.6, gamma1 / gamma0));
    const maxLag = Math.min(7, Math.floor(nRes / 4));
    for (let k = 1; k <= maxLag; k++) {
      let gammak = 0;
      for (let i = k; i < nRes; i++) {
        gammak += (resids[i] - meanRes) * (resids[i - k] - meanRes);
      }
      const weight = 1 - k / (maxLag + 1);
      lrvRatio += 2 * weight * (gammak / gamma0);
    }
  }
  const longRunFactor = Math.sqrt(Math.max(0.06, Math.min(2.5, lrvRatio)));
  const sigmaStep = sigmaInnov * longRunFactor;

  // When strong lag-1 or multi-lag negative autocorrelation indicates observation jitter or
  // short-cycle mean reversion around a level (rho1 < -0.30 or Bartlett LRV ratio < 0.40),
  // test whether cleanup-adjusted level Theil-Sen shows a statistically significant upward trend.
  let isStationaryFlat = false;
  let stationaryLevelScale = 0;
  if (rho1Clean < -0.3 || lrvRatio < 0.4) {
    let cumAdd = 0;
    const levelAdj: TimeSeriesPoint[] = [{ ts: series[0].ts, value: series[0].value }];
    for (let i = 0; i < L; i++) {
      if (masked[i]) cumAdd -= dy[i];
      levelAdj.push({ ts: series[i + 1].ts, value: series[i + 1].value + cumAdd });
    }
    const t0L = levelAdj[0].ts;
    const levelFit = theilSenCore(levelAdj, t0L);
    const levelSlope = Math.max(0, levelFit.slopePerDay);
    const xsL = levelAdj.map((p) => (p.ts - t0L) / MS_PER_DAY);
    const xMeanL = xsL.reduce((a, b) => a + b, 0) / xsL.length;
    let sxxL = 0;
    const detrendRes: number[] = [];
    for (let i = 0; i < levelAdj.length; i++) {
      const dx = xsL[i] - xMeanL;
      sxxL += dx * dx;
      detrendRes.push(levelAdj[i].value - (levelFit.intercept + levelFit.slopePerDay * xsL[i]));
    }
    const detrendScale = robustScale(detrendRes, Math.max(1, levelAdj.length - 2));
    // Use the tighter of I(1) RW slope SE and I(0) stationary 2-sigma trend SE so genuinely
    // growing noisy series (e.g. doubling over 45d) are never falsely crushed to zero.
    const rwLevelSe = sigmaStep / Math.sqrt(Math.max(1, m));
    const statSlopeSe2 = sxxL > 1e-9 ? (2 * detrendScale) / Math.sqrt(sxxL) : rwLevelSe;
    const levelThreshold = Math.min(rwLevelSe, statSlopeSe2);
    if (levelSlope < levelThreshold) {
      isStationaryFlat = true;
      const rawMed = median(series.map((p) => p.value));
      const rawResids = series.map((p) => p.value - rawMed);
      stationaryLevelScale = robustScale(rawResids, Math.max(1, series.length - 1));
      rGlobal = 0;
      rPelt = 0;
      rSes = 0;
      rRecent = 0;
    }
  }

  // Changepoint & surge diagnostics
  const numBreaks = pelt.breaks.length;
  const prevRegimeRate =
    pelt.regimeMeans.length >= 2 ? pelt.regimeMeans[pelt.regimeMeans.length - 2] : rPelt;
  let changepointDetected = false;
  let changepointDate: string | null = null;
  let changepointKind: "reset" | "acceleration" | "deceleration" | undefined;
  let regimeStartTs = series[0].ts;
  let regimeDays = historyDays;

  if (numBreaks > 0) {
    const lastBreakCleanIdx = pelt.breaks[numBreaks - 1];
    const breakSeriesIdx = Math.min(nPts - 1, cleanIndices[lastBreakCleanIdx] + 1);
    changepointDetected = true;
    changepointDate = new Date(series[breakSeriesIdx].ts).toISOString().slice(0, 10);
    regimeStartTs = series[breakSeriesIdx].ts;
    regimeDays = Math.max(1, Math.round((lastPt.ts - regimeStartTs) / MS_PER_DAY));
    if (rPelt > prevRegimeRate * 1.15) changepointKind = "acceleration";
    else if (rPelt < prevRegimeRate * 0.85) changepointKind = "deceleration";
  } else {
    // Check recent BIC slope shift (e.g. acceleration starting < minSeg days ago)
    let cumReclaimed = 0;
    const adjForBic: TimeSeriesPoint[] = [{ ts: series[0].ts, value: series[0].value }];
    for (let i = 0; i < L; i++) {
      if (masked[i]) cumReclaimed -= dy[i];
      adjForBic.push({ ts: series[i + 1].ts, value: series[i + 1].value + cumReclaimed });
    }
    const bicShift = detectSlopeShiftBic(adjForBic, 5);
    if (bicShift && series.length - bicShift.cutIndex >= 5) {
      // Confirm the BIC hinge reflects a real rate shift (not a single step-up backfill spike)
      const preRates = cleanRates.filter((_, idxC) => cleanIndices[idxC] < bicShift.cutIndex);
      const postRates = cleanRates.filter((_, idxC) => cleanIndices[idxC] >= bicShift.cutIndex);
      const preMu = preRates.length >= 4 ? Math.max(0, huberMean(preRates).mu) : rPelt;
      const postMu = postRates.length >= 4 ? Math.max(0, huberMean(postRates).mu) : rRecent;
      const rateRef = Math.max(preMu, sigmaStep, 1e-9);
      const confirmedShift =
        (bicShift.direction === "acceleration" && postMu >= preMu + 0.4 * rateRef) ||
        (bicShift.direction === "deceleration" && postMu <= preMu - 0.35 * rateRef);
      if (confirmedShift) {
        changepointDetected = true;
        changepointDate = new Date(series[bicShift.cutIndex].ts).toISOString().slice(0, 10);
        changepointKind = bicShift.direction;
        regimeStartTs = series[bicShift.cutIndex].ts;
        regimeDays = Math.max(1, Math.round((lastPt.ts - regimeStartTs) / MS_PER_DAY));
      } else if (latestMajorDropSeriesIdx >= 0) {
        changepointDetected = true;
        changepointDate = new Date(series[latestMajorDropSeriesIdx].ts).toISOString().slice(0, 10);
        changepointKind = "reset";
        regimeStartTs = series[latestMajorDropSeriesIdx].ts;
        regimeDays = Math.max(1, Math.round((lastPt.ts - regimeStartTs) / MS_PER_DAY));
      }
    } else if (latestMajorDropSeriesIdx >= 0) {
      changepointDetected = true;
      changepointDate = new Date(series[latestMajorDropSeriesIdx].ts).toISOString().slice(0, 10);
      changepointKind = "reset";
      regimeStartTs = series[latestMajorDropSeriesIdx].ts;
      regimeDays = Math.max(1, Math.round((lastPt.ts - regimeStartTs) / MS_PER_DAY));
    }
  }

  // Empirical regime jump scale + unconfirmed tail surge check
  const regimeJumps: number[] = [];
  for (let b = 1; b < pelt.regimeMeans.length; b++) {
    regimeJumps.push(Math.abs(pelt.regimeMeans[b] - pelt.regimeMeans[b - 1]));
  }
  const empJumpScale = regimeJumps.length > 0 ? median(regimeJumps) : 0;
  const tailExcess = Math.max(0, rRecent - rPelt);
  const recentSe = sigmaStep / Math.sqrt(Math.max(1, recentWin));
  const unconfirmedSurge =
    tailExcess > Math.max(2 * recentSe, 0.25 * Math.max(rPelt, sigmaStep, 1e-9)) &&
    (numBreaks === 0 || m - pelt.lastBreak > recentWin * 2);

  const lambdaPerDay =
    numBreaks > 0
      ? Math.min(1 / 30, numBreaks / Math.max(60, historyDays))
      : unconfirmedSurge
        ? 1 / 120
        : 0;
  const shiftScale = Math.sqrt(
    empJumpScale * empJumpScale + (unconfirmedSurge ? (0.5 * tailExcess) ** 2 : 0),
  );

  // Effective daily slope (weighted blend aligned with p50 early-to-medium pace)
  const dampedFactor30 = (DAMPED_PHI * (1 - Math.pow(DAMPED_PHI, 30))) / (1 - DAMPED_PHI) / 30;
  const rDamped30 = rPelt + (rRecent - rPelt) * dampedFactor30;
  const effectiveSlope =
    weights[0] * rGlobal +
    weights[1] * rPelt +
    weights[2] * rSes +
    weights[3] * rDamped30;

  // ---------------------------------------------------------------------------
  // (c) Deterministic 1,000-path Monte Carlo (mulberry32 seed 42)
  // ---------------------------------------------------------------------------
  const latestRegimeLen = Math.max(1, m - pelt.lastBreak);
  const sesEffN = Math.min(m, Math.max(7, Math.round((2 - bestAlpha) / Math.max(0.03, bestAlpha))));
  const slopeSe = [
    sigmaStep / Math.sqrt(Math.max(1, m)),
    sigmaStep / Math.sqrt(latestRegimeLen),
    sigmaStep / Math.sqrt(sesEffN),
    sigmaStep / Math.sqrt(latestRegimeLen),
  ];

  // Build unified simulation day grid out to MAX_FORECAST_DAYS (and requested coneHorizonDays)
  const minConeHorizon = Math.max(opts.coneHorizonDays ?? 180, 365);
  const maxConeCap = Math.max(minConeHorizon, 1825);
  const simMaxDay = Math.max(MAX_FORECAST_DAYS, maxConeCap);

  // Coarse+fine grid (~180 steps up to 3650d, with 5d resolution up to 180d, 15d to 730d, 30d to 3650d)
  const simDaySet = new Set<number>([0]);
  for (let d = 5; d <= Math.min(180, simMaxDay); d += 5) simDaySet.add(d);
  for (let d = 195; d <= Math.min(730, simMaxDay); d += 15) simDaySet.add(d);
  for (let d = 760; d <= simMaxDay; d += 30) simDaySet.add(d);
  // Pre-add candidate cone horizon stops (15d up to 450, 20d up to 900, 30d up to 1825)
  for (let d = 15; d <= Math.min(450, simMaxDay); d += 15) simDaySet.add(d);
  for (let d = 460; d <= Math.min(900, simMaxDay); d += 20) simDaySet.add(d);
  for (let d = 930; d <= Math.min(1825, simMaxDay); d += 30) simDaySet.add(d);
  simDaySet.add(minConeHorizon);
  simDaySet.add(1825);
  simDaySet.add(maxConeCap);
  simDaySet.add(simMaxDay);
  const simDays = Array.from(simDaySet).sort((a, b) => a - b);
  const nSteps = simDays.length;

  // Always store MC values through at least day 90 so wide_cone_suppressed is evaluated
  // identically even when includeConePoints === false (zero change to PRNG sequence).
  const maxStoredDay = emitCone ? maxConeCap : 90;
  const storedDayIndices: number[] = [];
  const dayToStorageSlot = new Map<number, number>();
  for (let s = 0; s < nSteps; s++) {
    if (simDays[s] <= maxStoredDay) {
      dayToStorageSlot.set(s, storedDayIndices.length);
      storedDayIndices.push(s);
    }
  }
  const storedVals: Float64Array[] = storedDayIndices.map(() => new Float64Array(MC_PATHS));

  const cdf = [
    weights[0],
    weights[0] + weights[1],
    weights[0] + weights[1] + weights[2],
    1.0,
  ];
  const rng = mulberry32(MC_SEED);
  const limitCrossTimes = new Array<number>(MC_PATHS).fill(Number.POSITIVE_INFINITY);
  const softLimitVal = opts.softLimit && opts.softLimit > 0 ? opts.softLimit : null;
  const softCrossTimes =
    softLimitVal !== null ? new Array<number>(MC_PATHS).fill(Number.POSITIVE_INFINITY) : null;
  const softAlreadyReached = softLimitVal !== null && yNow >= softLimitVal;

  for (let p = 0; p < MC_PATHS; p++) {
    const uModel = rng();
    let modelIdx = 3;
    if (uModel < cdf[0]) modelIdx = 0;
    else if (uModel < cdf[1]) modelIdx = 1;
    else if (uModel < cdf[2]) modelIdx = 2;

    const baseRate =
      modelIdx === 0 ? rGlobal : modelIdx === 1 ? rPelt : modelIdx === 2 ? rSes : rPelt;
    // Draw initial rate symmetrically (no zero-floor clamping, which would create half-normal upward bias)
    let curRate =
      effectiveSlope <= 0 ? 0 : baseRate + slopeSe[modelIdx] * nextNormal(rng);
    const excessDraw =
      effectiveSlope > 0 && modelIdx === 3
        ? rRecent + recentSe * nextNormal(rng) - curRate
        : 0;

    let y = yNow;
    let crossedLimit = false;
    let crossedSoft = softAlreadyReached;
    if (softCrossTimes && softAlreadyReached) softCrossTimes[p] = 0;

    const slot0 = dayToStorageSlot.get(0);
    if (slot0 !== undefined) storedVals[slot0][p] = y;

    for (let s = 1; s < nSteps; s++) {
      const prevD = simDays[s - 1];
      const curD = simDays[s];
      const stepDt = curD - prevD;
      const yPrev = y;

      // Poisson future rate shift (symmetric — no zero-floor reflection bias)
      if (effectiveSlope > 0 && lambdaPerDay > 0 && shiftScale > 0) {
        const pShift = 1 - Math.exp(-lambdaPerDay * stepDt);
        if (rng() < pShift) {
          const zShift = nextNormal(rng);
          const deltaRate =
            unconfirmedSurge && numBreaks === 0
              ? shiftScale * (0.5 * Math.abs(zShift) + 0.5 * zShift)
              : shiftScale * zShift;
          curRate = curRate + deltaRate;
        }
      }

      // Deterministic drift over [prevD, curD]
      let drift = curRate * stepDt;
      if (modelIdx === 3 && excessDraw !== 0) {
        const phiPow = Math.pow(DAMPED_PHI, prevD + 1);
        const geom = (phiPow * (1 - Math.pow(DAMPED_PHI, stepDt))) / (1 - DAMPED_PHI);
        drift += excessDraw * geom;
      }

      // Random-walk innovation noise over stepDt (evolve unclamped; clamp displayed quantiles only)
      const innov = sigmaStep > 0 ? sigmaStep * Math.sqrt(stepDt) * nextNormal(rng) : 0;
      y = yPrev + drift + innov;

      if (!crossedLimit && y >= opts.limit) {
        const frac = y > yPrev ? (opts.limit - yPrev) / (y - yPrev) : 0;
        limitCrossTimes[p] = prevD + stepDt * Math.max(0, Math.min(1, frac));
        crossedLimit = true;
      }
      if (softCrossTimes && softLimitVal !== null && !crossedSoft && y >= softLimitVal) {
        const frac = y > yPrev ? (softLimitVal - yPrev) / (y - yPrev) : 0;
        softCrossTimes[p] = prevD + stepDt * Math.max(0, Math.min(1, frac));
        crossedSoft = true;
      }

      const slot = dayToStorageSlot.get(s);
      if (slot !== undefined) storedVals[slot][p] = y;
    }
  }

  limitCrossTimes.sort((a, b) => a - b);
  const rawT10 = crossingQuantile(limitCrossTimes, 0.1);
  const rawT50 = crossingQuantile(limitCrossTimes, 0.5);
  const rawT90 = crossingQuantile(limitCrossTimes, 0.9);

  let daysP50: number | null = null;
  let daysP10: number | null = null;
  let daysP90: number | null = null;
  if (effectiveSlope > 0 && rawT50 !== null && rawT50 <= MAX_FORECAST_DAYS) {
    daysP50 = Math.min(MAX_FORECAST_DAYS, roundDays(rawT50));
    daysP10 =
      rawT10 !== null && rawT10 <= MAX_FORECAST_DAYS
        ? Math.min(daysP50, roundDays(rawT10))
        : daysP50;
    daysP90 =
      rawT90 !== null && rawT90 <= MAX_FORECAST_DAYS
        ? Math.max(daysP50, Math.min(MAX_FORECAST_DAYS, roundDays(rawT90)))
        : null;
  }

  let daysSoftP50: number | null = null;
  if (softAlreadyReached) {
    daysSoftP50 = 0;
  } else if (effectiveSlope > 0 && softCrossTimes) {
    softCrossTimes.sort((a, b) => a - b);
    const rawSoft = crossingQuantile(softCrossTimes, 0.5);
    if (rawSoft !== null && rawSoft <= MAX_FORECAST_DAYS) {
      daysSoftP50 = Math.min(MAX_FORECAST_DAYS, roundDays(rawSoft));
    }
  }

  // Map any horizon day d <= maxStoredDay to exact or linearly interpolated stored MC quantiles.
  // For stationary mean-reverting flat series (zero drift + negative multi-lag LRV), use an
  // empirical level band rather than an I(1) random-walk cone so p50 stays flat at yNow and
  // p10/p90 widen gently around the observed range instead of exploding at sqrt(h).
  const stationaryT80 = tCritical80(Math.max(1, nPts - 1));
  const getQuantilesAtDay = (d: number): { p10: number; p50: number; p90: number } => {
    if (d <= 0) return { p10: yNow, p50: yNow, p90: yNow };
    if (isStationaryFlat) {
      const se =
        stationaryLevelScale * Math.sqrt(d / (d + 7) + d / Math.max(30, historyDays));
      const half = stationaryT80 * se;
      return {
        p10: Math.max(0, yNow - half),
        p50: yNow,
        p90: yNow + half,
      };
    }
    if (storedDayIndices.length === 0) return { p10: yNow, p50: yNow, p90: yNow };
    let loIdx = 0;
    let hiIdx = storedDayIndices.length - 1;
    for (let k = 0; k < storedDayIndices.length; k++) {
      const sd = simDays[storedDayIndices[k]];
      if (sd <= d) loIdx = k;
      if (sd >= d) {
        hiIdx = k;
        break;
      }
    }
    const evalSlot = (slot: number) => {
      const arr = Array.from(storedVals[slot]).sort((a, b) => a - b);
      return {
        p10: quantileSorted(arr, 0.1),
        p50: quantileSorted(arr, 0.5),
        p90: quantileSorted(arr, 0.9),
      };
    };
    if (loIdx === hiIdx) return evalSlot(loIdx);
    const dLo = simDays[storedDayIndices[loIdx]];
    const dHi = simDays[storedDayIndices[hiIdx]];
    const frac = dHi > dLo ? (d - dLo) / (dHi - dLo) : 0;
    const qLo = evalSlot(loIdx);
    const qHi = evalSlot(hiIdx);
    return {
      p10: qLo.p10 + frac * (qHi.p10 - qLo.p10),
      p50: qLo.p50 + frac * (qHi.p50 - qLo.p50),
      p90: qLo.p90 + frac * (qHi.p90 - qLo.p90),
    };
  };

  // Evaluate wide_cone_suppressed at d = min(90, p50 ?? 90) even when includeConePoints === false
  const dEval = Math.min(90, daysP50 ?? 90);
  const qEval = getQuantilesAtDay(dEval);
  const coneWidthAtEval = Math.max(0, qEval.p90) - Math.max(0, qEval.p10);
  const wideConeSuppressed = opts.limit > 0 && coneWidthAtEval >= opts.limit;
  const dataQuality = computeQuality(historyDays, m);
  const p10Suppressed = Boolean(
    wideConeSuppressed || daysP50 === null || daysP50 > 365 || dataQuality === "early",
  );
  // D = (changepointKind === 'reset' ? regime_days : history_days) for rate_ensemble
  const effectiveDays = changepointKind === "reset" ? regimeDays : historyDays;
  const horizonCapDays = computeHorizonCapDays("cumulative_wall", opts, effectiveDays, false, 0);
  const calendarCapped = isCalendarCapped(daysP50, horizonCapDays);

  // Build observed_points and projected_points
  let observedPoints: ObservedSeriesPoint[] | undefined;
  let projectedPoints: ForecastConePoint[] | undefined;
  if (emitCone) {
    observedPoints = series.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => {
      const daysFromLast = (p.ts - lastPt.ts) / MS_PER_DAY;
      return {
        date: new Date(p.ts).toISOString().slice(0, 10),
        ts: p.ts,
        value: p.value,
        ...(p.ts >= regimeStartTs
          ? { fitted: Math.max(0, yNow + effectiveSlope * daysFromLast) }
          : {}),
      };
    });

    const coneHorizon = Math.max(
      opts.coneHorizonDays ?? 180,
      Math.min(1825, Math.max(365, (daysP50 ?? 730) + 180)),
    );
    const coneStep = coneHorizon <= 450 ? 15 : coneHorizon <= 900 ? 20 : 30;
    const targetDaySet = new Set<number>([0]);
    // Include fine early knots (already exact in simDays) so the sqrt(d) cone opens smoothly from Today
    for (const earlyD of [5, 10, 15, 20]) {
      if (earlyD < coneHorizon) targetDaySet.add(earlyD);
    }
    for (let d = coneStep; d < coneHorizon; d += coneStep) {
      targetDaySet.add(d);
    }
    const targetDays = Array.from(targetDaySet).sort((a, b) => a - b);
    if (targetDays[targetDays.length - 1] !== coneHorizon) {
      if (coneHorizon - targetDays[targetDays.length - 1] < coneStep * 0.4 && targetDays.length > 1) {
        targetDays[targetDays.length - 1] = coneHorizon;
      } else {
        targetDays.push(coneHorizon);
      }
    }

    projectedPoints = targetDays.map((d) => {
      const q = getQuantilesAtDay(d);
      const p10 = Math.max(0, q.p10);
      const p50 = Math.max(p10, q.p50);
      const p90 = Math.max(p50, q.p90);
      return {
        date: addDaysIso(lastPt.ts, d),
        ts: lastPt.ts + Math.round(d * MS_PER_DAY),
        p10,
        p50,
        p90,
      };
    });
  }

  // Compound growth estimate for multi-month growing series
  let compoundGrowth: CompoundGrowthEstimate | null = null;
  if (
    effectiveSlope > 0 &&
    changepointKind !== "reset" &&
    historyDays >= 30 &&
    nPts >= 3 &&
    opts.limit > yNow
  ) {
    const startVal = median([series[0].value, series[1].value, series[2].value]);
    const spanD = Math.max(1, (lastPt.ts - series[0].ts) / MS_PER_DAY);
    if (startVal > 0 && startVal >= 0.01 * opts.limit && yNow > startVal) {
      const dailyRatio = Math.pow(yNow / startVal, 1 / spanD);
      if (Number.isFinite(dailyRatio) && dailyRatio > 1.0001) {
        const doublingDays = Math.max(1, Math.round(Math.log(2) / Math.log(dailyRatio)));
        const rawCompoundDays = Math.log(opts.limit / yNow) / Math.log(dailyRatio);
        const daysToLimit =
          Number.isFinite(rawCompoundDays) && rawCompoundDays > 0
            ? Math.min(MAX_FORECAST_DAYS, Math.max(1, Math.round(rawCompoundDays)))
            : null;
        compoundGrowth = {
          daily_growth_pct: Number(((dailyRatio - 1) * 100).toFixed(3)),
          doubling_days: doublingDays,
          days_to_limit: daysToLimit,
          breach_date: daysToLimit !== null ? addDaysIso(lastPt.ts, daysToLimit) : null,
        };
      }
    }
  }

  // Plain-English model_badge and model_explanation (zero DS jargon, unit-agnostic)
  const cleanupSuffix =
    cleanupCount === 1
      ? "; 1 past cleanup excluded from pace"
      : cleanupCount > 1
        ? `; ${cleanupCount} past cleanups excluded from pace`
        : "";
  const transientSuffix =
    transientCount > 0 && cleanupCount === 0 ? "; temporary spikes ignored" : "";

  let modelBadge: string;
  let modelExplanation: string;
  if (effectiveSlope <= 0) {
    modelBadge = "Steady usage";
    modelExplanation = `Flat trend across ${historyDays} days of history${cleanupSuffix}${transientSuffix}`;
  } else if (unconfirmedSurge) {
    modelBadge = "Recent speed-up";
    modelExplanation = `Recent speed-up widens the early range${cleanupSuffix}`;
  } else if (changepointKind === "acceleration") {
    modelBadge = "Recent speed-up";
    modelExplanation = `Based on faster recent pace${cleanupSuffix}`;
  } else if (changepointKind === "deceleration") {
    modelBadge = "Slower growth";
    modelExplanation = `Based on slower recent pace${cleanupSuffix}`;
  } else if (cleanupCount > 0) {
    modelBadge = "Cleanup-adjusted pace";
    modelExplanation = `Based on underlying growth pace${cleanupSuffix}`;
  } else {
    modelBadge = "Steady pace";
    modelExplanation = `Steady pace across ${historyDays} days of history${transientSuffix}`;
  }

  const noteParts: string[] = [modelExplanation];
  if (opts.sinceTs) {
    noteParts.push(`baseline pinned from ${new Date(opts.sinceTs).toISOString().slice(0, 10)}`);
  }
  if (changepointDetected && changepointDate) {
    const kindLabel =
      changepointKind === "acceleration"
        ? "growth acceleration"
        : changepointKind === "deceleration"
          ? "growth slowdown"
          : "post-reset regime";
    noteParts.push(`${kindLabel} since ${changepointDate} (${regimeDays}d)`);
  }
  if (effectiveSlope <= 0) {
    noteParts.push("flat or declining trend — no crossing projected");
  } else if (daysP50 === null) {
    noteParts.push(">10 years at current growth rate");
  } else if (daysP90 === null) {
    noteParts.push("80% lower bound does not cross within 10y");
  }

  const cappedCompoundGrowth =
    compoundGrowth &&
    (calendarCapped || isCalendarCapped(compoundGrowth.days_to_limit, horizonCapDays))
      ? { ...compoundGrowth, days_to_limit: null, breach_date: null }
      : compoundGrowth;

  return {
    history_days: historyDays,
    regime_days: regimeDays,
    sample_count: nPts,
    min_days_required: minDays,
    granularity: "daily",
    model_name: "rate_ensemble",
    model_badge: modelBadge,
    model_explanation: modelExplanation,
    metric_class: "cumulative_wall",
    horizon_cap_days: horizonCapDays,
    calendar_capped: calendarCapped,
    wide_cone_suppressed: wideConeSuppressed,
    p10_suppressed: p10Suppressed,
    changepoint_detected: changepointDetected,
    changepoint_date: changepointDate,
    seasonal_adjusted: false,
    data_quality: dataQuality,
    slope_per_day: Number(effectiveSlope.toPrecision(4)),
    days_to_limit_p10: daysP10,
    days_to_limit_p50: daysP50,
    days_to_limit_p90: daysP90,
    breach_date_p10:
      daysP10 !== null && !calendarCapped && !p10Suppressed ? addDaysIso(lastPt.ts, daysP10) : null,
    breach_date_p50: daysP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP50) : null,
    breach_date_p90: daysP90 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP90) : null,
    days_to_soft_limit_p50: daysSoftP50,
    soft_breach_date_p50:
      daysSoftP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysSoftP50) : null,
    compound_growth: cappedCompoundGrowth,
    confidence_note: noteParts.join("; "),
    ...(observedPoints ? { observed_points: observedPoints } : {}),
    ...(projectedPoints ? { projected_points: projectedPoints } : {}),
  };
}

/**
 * Forecast when a time series will cross `limit` (and optional `softLimit`).
 */
export function forecastTimeToLimit(
  rawPoints: TimeSeriesPoint[],
  opts: ForecastOptions,
): ForecastResult {
  const filteredRaw = (opts.sinceTs
    ? rawPoints.filter((p) => p.ts >= opts.sinceTs!)
    : rawPoints
  )
    .filter((p) => Number.isFinite(p.ts) && Number.isFinite(p.value))
    .sort((a, b) => a.ts - b.ts);

  const aggMode = opts.aggregation ?? "max";
  const normalizedClass = normalizeMetricClass(opts.metricClass);
  const defaultMinDays =
    normalizedClass === "periodic_load"
      ? 28
      : normalizedClass === "cumulative_wall"
        ? 14
        : 7;
  const minDays = opts.minDaysForForecast ?? defaultMinDays;
  const minHours = opts.minHoursForForecast ?? 6;
  const requestedGran = opts.granularity ?? "daily";

  if (filteredRaw.length === 0) {
    return {
      history_days: 0,
      regime_days: 0,
      sample_count: 0,
      min_days_required: minDays,
      granularity: requestedGran === "hourly" ? "hourly" : "daily",
      ...(normalizedClass ? { metric_class: normalizedClass } : {}),
      horizon_cap_days: computeHorizonCapDays(normalizedClass, opts, 0, requestedGran === "hourly", 0),
      calendar_capped: false,
      wide_cone_suppressed: false,
      p10_suppressed: true,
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

  // Decide hourly vs daily granularity
  let useHourly = requestedGran === "hourly";
  if (requestedGran === "auto") {
    const rawSpanHours = (filteredRaw[filteredRaw.length - 1].ts - filteredRaw[0].ts) / MS_PER_HOUR;
    const hourlyCandidate = aggregateHourly(filteredRaw, aggMode);
    if (rawSpanHours < minDays * 24 && hourlyCandidate.length >= 4) {
      const gaps: number[] = [];
      for (let i = 1; i < hourlyCandidate.length; i++) {
        gaps.push((hourlyCandidate[i].ts - hourlyCandidate[i - 1].ts) / MS_PER_HOUR);
      }
      if (median(gaps) <= 6) {
        useHourly = true;
      }
    }
  }

  const series = useHourly
    ? aggregateHourly(filteredRaw, aggMode)
    : aggregateDaily(filteredRaw, aggMode);
  const stepMs = useHourly ? MS_PER_HOUR : MS_PER_DAY;
  const stepDays = stepMs / MS_PER_DAY;

  const historyDays = Math.max(
    0,
    useHourly
      ? Number(((series[series.length - 1].ts - series[0].ts) / MS_PER_DAY).toFixed(2))
      : Math.round((series[series.length - 1].ts - series[0].ts) / MS_PER_DAY),
  );

  // Weekly Peak Envelope for periodic_load (W6, C8 ONLY — never Class C/D wait-AAS)
  if (normalizedClass === "periodic_load" && !useHourly) {
    return forecastWeeklyPeakEnvelope(series, opts, historyDays, minDays);
  }

  // W4 sawtooth cycle detector runs BEFORE sliceLatestRegime (with runaway escape)
  if (isW4Check(opts) && !useHourly) {
    const sawtooth = detectSawtoothW4(series, opts, historyDays, minDays);
    if (sawtooth) return sawtooth;
  }

  // Smart Forecast v2 for cumulative storage series (W1 / W2) with >= 28 daily points
  if (
    isW1OrW2Check(opts) &&
    !useHourly &&
    series.length >= 28
  ) {
    return forecastCumulativeStorageV2(series, opts, historyDays, minDays);
  }

  // Regime / changepoint slicing:
  // - Monotonic ("last") runs step-drop resets (2+ samples) AND BIC slope-shift detection.
  // - Weekly-cyclic ("max") skips step-drop resets by default; when a caller opts in
  //   (e.g. W9 WAL disk after dropping an inactive replication slot), require >=3 sustained
  //   post-drop samples and a 2-step rebound lookahead so 2-day Sat-Sun weekend troughs
  //   never slice the regime.
  const detectStepDrops = opts.detectChangepoint ?? aggMode === "last";
  const detectSlopeShifts = opts.detectChangepoint === false ? false : aggMode === "last";
  const isCyclicMax = aggMode === "max" && !useHourly;
  const { regime, changepointDetected, changepointDate, changepointKind } =
    sliceLatestRegime(series, opts.dropRatioThreshold ?? 0.15, {
      detectStepDrops,
      detectSlopeShifts,
      minPostResetSamples: isCyclicMax ? 3 : 2,
      reboundLookahead: isCyclicMax ? 2 : 1,
    });

  const regimeSpanMs = Math.max(0, regime[regime.length - 1].ts - regime[0].ts);
  const regimeHours = regimeSpanMs / MS_PER_HOUR;
  const regimeDays = useHourly
    ? Number((regimeSpanMs / MS_PER_DAY).toFixed(2))
    : Math.round(regimeSpanMs / MS_PER_DAY);

  const lastPt = regime[regime.length - 1];
  const currentValue = lastPt.value;

  // Data quality gating aligned to the check's timescale
  const isSlopeShift = changepointKind === "acceleration" || changepointKind === "deceleration";
  let dataQuality: DataQuality = "insufficient";
  if (useHourly) {
    if (regimeHours >= minHours && regime.length >= 4) {
      dataQuality = "early";
    }
  } else {
    // cumulative_wall uses medDays = 28 so 14-27d emits "early" instead of skipping straight to "medium"
    const medDays =
      normalizedClass === "cumulative_wall" ? Math.max(28, minDays) : Math.max(14, minDays);
    const highDays = Math.max(30, minDays);
    if (regimeDays >= highDays && regime.length >= 20) {
      dataQuality = "high";
    } else if (regimeDays >= medDays && regime.length >= Math.min(10, medDays)) {
      dataQuality = "medium";
    } else if (regimeDays >= minDays && regime.length >= 4) {
      dataQuality = "early";
    } else if (isSlopeShift && historyDays >= minDays && regime.length >= 5) {
      dataQuality = "early";
    }
  }

  // Match V2 rate_ensemble: use full historyDays after slope-shift accelerations; reset D only on step-resets
  const effectiveDays = changepointKind === "reset" ? regimeDays : historyDays;
  const horizonCapDays = computeHorizonCapDays(
    normalizedClass,
    opts,
    effectiveDays,
    useHourly,
    regimeHours,
  );

  const buildObservedPoints = (): ObservedSeriesPoint[] | undefined => {
    if (!opts.includeConePoints) return undefined;
    const obsSource = isSlopeShift || regime.length < 2 ? series : regime;
    return obsSource.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => ({
      date: new Date(p.ts).toISOString().slice(0, 10),
      ts: p.ts,
      value: p.value,
    }));
  };

  // Already breached
  if (currentValue >= opts.limit) {
    let slopeAtLimit: number | null = null;
    if (dataQuality !== "insufficient") {
      const ts = theilSenCore(regime, regime[0].ts);
      if (Number.isFinite(ts.slopePerDay)) slopeAtLimit = Number(ts.slopePerDay.toPrecision(4));
    }
    const observedPoints = buildObservedPoints();
    return {
      history_days: historyDays,
      regime_days: regimeDays,
      sample_count: regime.length,
      min_days_required: useHourly ? Number((minHours / 24).toFixed(2)) : minDays,
      granularity: useHourly ? "hourly" : "daily",
      ...(normalizedClass ? { metric_class: normalizedClass } : {}),
      horizon_cap_days: horizonCapDays,
      calendar_capped: false,
      wide_cone_suppressed: false,
      p10_suppressed: false,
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
      ...(observedPoints ? { observed_points: observedPoints } : {}),
    };
  }

  // Insufficient history -> honest refusal, never a fake crossing date
  if (dataQuality === "insufficient") {
    const roughSlope =
      regimeSpanMs > 0
        ? (lastPt.value - regime[0].value) / Math.max(stepDays, regimeSpanMs / MS_PER_DAY)
        : null;
    const reqText = useHourly
      ? `at least ${minHours} hours of hourly history (have ${Math.round(regimeHours)}h, ${regime.length} samples)`
      : `at least ${minDays} days of continuous post-reset history (have ${regimeDays}d, ${regime.length} daily samples)`;
    const observedPoints = buildObservedPoints();
    return {
      history_days: historyDays,
      regime_days: regimeDays,
      sample_count: regime.length,
      min_days_required: useHourly ? Number((minHours / 24).toFixed(2)) : minDays,
      granularity: useHourly ? "hourly" : "daily",
      ...(normalizedClass ? { metric_class: normalizedClass } : {}),
      horizon_cap_days: horizonCapDays,
      calendar_capped: false,
      wide_cone_suppressed: false,
      p10_suppressed: true,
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
      confidence_note: `Need ${reqText}.`,
      ...(observedPoints ? { observed_points: observedPoints } : {}),
    };
  }

  // Weekly deseasonalization (>=28 daily samples)
  const { adjusted, applied: seasonalAdjusted, peakSeasonalLift } = useHourly
    ? { adjusted: regime, applied: false, peakSeasonalLift: 0 }
    : deseasonalizeWeekly(regime);

  const t0 = adjusted[0].ts;
  const { slopePerDay, intercept } = theilSenCore(adjusted, t0);

  // Baseline level:
  // - For Class B weekly-cyclic peaks ("max") with seasonal adjustment, project the
  //   weekly peak envelope (deseasonalized level + peak weekday lift) so weekday
  //   breaches are never under-predicted on a quiet weekend day.
  // - For monotonic ("last") or hourly fast-burn, start at exact currentValue.
  const baseLevel =
    aggMode === "max" && seasonalAdjusted
      ? Math.max(currentValue, adjusted[adjusted.length - 1].value + peakSeasonalLift)
      : currentValue;

  // Calibrated prediction standard error SE(d) at horizon d days ahead
  const n = adjusted.length;
  let seAtDays: (d: number) => number;
  let df: number;
  let modelName: "drift_rw" | "ar1_trend" | "hourly_burn";

  if (aggMode === "last" || useHourly) {
    // Random-Walk-with-Drift analytical prediction interval (Hyndman & Athanasopoulos §5.5):
    //   Var(Y_{T+h} - Yhat_{T+h}) = sigma_delta^2 * h * (1 + h / m)
    // where h = d / stepDays is horizon in steps and m = number of observed increments.
    modelName = useHourly ? "hourly_burn" : "drift_rw";
    const slopePerStep = slopePerDay * stepDays;
    const normResids: number[] = [];
    for (let i = 1; i < n; i++) {
      const dtSteps = Math.max(1e-3, (adjusted[i].ts - adjusted[i - 1].ts) / stepMs);
      const dy = adjusted[i].value - adjusted[i - 1].value;
      // Variance-stabilized increment residual: E[(dy - mu*dt)^2 / dt] = sigma_delta^2
      normResids.push((dy - slopePerStep * dtSteps) / Math.sqrt(dtSteps));
    }
    const m = Math.max(1, normResids.length);
    df = Math.max(1, m - 1);
    const sigmaDelta = robustScale(normResids, df);
    seAtDays = (d: number) => {
      if (d <= 0 || sigmaDelta <= 0) return 0;
      const h = d / stepDays;
      return sigmaDelta * Math.sqrt(h * (1 + h / m));
    };
  } else {
    // Trend-stationary peak series ("max"): linear trend + Bartlett AR(1) effective sample size
    //   Var(Y_{T+h} - Yhat_{T+h}) = sigma_e^2 * (1 + ((1 + rho1) / (1 - rho1)) * (1/n + (x_h - xbar)^2 / Sxx))
    modelName = "ar1_trend";
    const xs = adjusted.map((p) => (p.ts - t0) / MS_PER_DAY);
    const xMean = xs.reduce((a, b) => a + b, 0) / n;
    let sxx = 0;
    const resids: number[] = [];
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - xMean;
      sxx += dx * dx;
      resids.push(adjusted[i].value - (intercept + slopePerDay * xs[i]));
    }
    df = Math.max(1, n - 2);
    const sigmaE = robustScale(resids, df);

    // Lag-1 residual autocorrelation (clamped to [0, 0.85] to avoid runaway inflation on tiny n)
    let num = 0;
    let den = resids.length > 0 ? resids[0] * resids[0] : 0;
    for (let i = 1; i < n; i++) {
      num += resids[i] * resids[i - 1];
      den += resids[i] * resids[i];
    }
    const rho1 = den > 1e-12 ? Math.max(0, Math.min(0.85, num / den)) : 0;
    const ar1Inflation = (1 + rho1) / (1 - rho1);
    const xLast = xs[n - 1];

    // Prediction variance: future observation variance (1) + AR(1)-inflated estimation variance (1/n + lev)
    seAtDays = (d: number) => {
      if (d <= 0 || sigmaE <= 0) return 0;
      const xH = xLast + d;
      const lev = sxx > 1e-9 ? ((xH - xMean) * (xH - xMean)) / sxx : 0;
      return sigmaE * Math.sqrt(1 + ar1Inflation * (1 / n + lev));
    };
  }

  const t80 = tCritical80(df);
  const evalP50 = (d: number) => Math.max(0, baseLevel + slopePerDay * d);
  const evalUpper90 = (d: number) => Math.max(0, baseLevel + slopePerDay * d + t80 * seAtDays(d));
  const evalLower10 = (d: number) => Math.max(0, baseLevel + slopePerDay * d - t80 * seAtDays(d));

  // Solve crossing times from the EXACT SAME trajectory functions drawn in the cone!
  let daysP50: number | null = null;
  let daysP10: number | null = null;
  let daysP90: number | null = null;
  const peakAlreadyAtLimit = baseLevel >= opts.limit;

  if (peakAlreadyAtLimit) {
    daysP50 = 0;
    daysP10 = 0;
    daysP90 = 0;
  } else if (slopePerDay > 0) {
    const rawP50 = Math.max(0, (opts.limit - baseLevel) / slopePerDay);
    daysP50 = Math.min(MAX_FORECAST_DAYS, roundDays(rawP50));

    const rawP10 = bisectCrossing(evalUpper90, opts.limit, 0, Math.min(MAX_FORECAST_DAYS, Math.max(rawP50, 1)));
    daysP10 = rawP10 !== null ? Math.min(daysP50, roundDays(rawP10)) : daysP50;

    // Lower 10th-percentile curve starts <= limit at rawP50. For both drift_rw and
    // ar1_trend, when asymptotic SE rate >= slope, evalLower10(d) stays < baseLevel < limit
    // for all d > 0; when slope > asymptotic SE rate, evalLower10(d) is strictly increasing,
    // so bisection over [loStart, MAX_FORECAST_DAYS] is exact.
    const loStart = Math.min(MAX_FORECAST_DAYS, rawP50);
    const rawP90 = bisectCrossing(evalLower10, opts.limit, loStart, MAX_FORECAST_DAYS);
    daysP90 = rawP90 !== null ? Math.max(daysP50, Math.min(MAX_FORECAST_DAYS, roundDays(rawP90))) : null;
  }

  let daysSoftP50: number | null = null;
  if (opts.softLimit && opts.softLimit > 0) {
    if (baseLevel >= opts.softLimit) daysSoftP50 = 0;
    else if (slopePerDay > 0) {
      daysSoftP50 = Math.min(MAX_FORECAST_DAYS, roundDays((opts.softLimit - baseLevel) / slopePerDay));
    }
  }

  let compoundGrowth: CompoundGrowthEstimate | null = null;
  if (
    !useHourly &&
    aggMode === "last" &&
    normalizedClass !== "acute_burn" &&
    slopePerDay > 0 &&
    changepointKind !== "reset" &&
    historyDays >= 30 &&
    series.length >= 2 &&
    opts.limit > baseLevel
  ) {
    const startVal =
      series.length >= 3
        ? median([series[0].value, series[1].value, series[2].value])
        : series[0].value;
    const spanD = Math.max(1, (lastPt.ts - series[0].ts) / MS_PER_DAY);
    if (startVal > 0 && startVal >= 0.01 * opts.limit && baseLevel > startVal) {
      const dailyRatio = Math.pow(baseLevel / startVal, 1 / spanD);
      if (Number.isFinite(dailyRatio) && dailyRatio > 1.0001) {
        const doublingDays = Math.max(1, Math.round(Math.log(2) / Math.log(dailyRatio)));
        const rawCompoundDays = Math.log(opts.limit / baseLevel) / Math.log(dailyRatio);
        const daysToLimit =
          Number.isFinite(rawCompoundDays) && rawCompoundDays > 0
            ? Math.min(MAX_FORECAST_DAYS, Math.max(1, Math.round(rawCompoundDays)))
            : null;
        compoundGrowth = {
          daily_growth_pct: Number(((dailyRatio - 1) * 100).toFixed(3)),
          doubling_days: doublingDays,
          days_to_limit: daysToLimit,
          breach_date: daysToLimit !== null ? addDaysIso(lastPt.ts, daysToLimit) : null,
        };
      }
    }
  }

  let observedPoints: ObservedSeriesPoint[] | undefined;
  let projectedPoints: ForecastConePoint[] | undefined;
  if (opts.includeConePoints) {
    const obsSource = changepointDetected ? series : regime;
    const regimeStartTs = regime[0].ts;
    observedPoints = obsSource.slice(-MAX_OBSERVED_CHART_POINTS).map((p) => {
      const daysFromLast = (p.ts - lastPt.ts) / MS_PER_DAY;
      return {
        date: new Date(p.ts).toISOString().slice(0, 10),
        ts: p.ts,
        value: p.value,
        ...(p.ts >= regimeStartTs
          ? { fitted: Math.max(0, baseLevel + slopePerDay * daysFromLast) }
          : {}),
      };
    });
    const defaultHorizon = useHourly
      ? Math.max(3, Math.min(opts.coneHorizonDays ?? 180, Math.ceil((daysP50 ?? 7) * 2)))
      : (opts.coneHorizonDays ?? 180);
    const step = Math.max(useHourly ? 0.25 : 1, defaultHorizon / 18);
    projectedPoints = [];
    for (let i = 1; i <= 18; i++) {
      const d = Number((i * step).toFixed(2));
      const ts = lastPt.ts + Math.round(d * MS_PER_DAY);
      projectedPoints.push({
        date: addDaysIso(lastPt.ts, d),
        ts,
        p10: evalLower10(d),
        p50: evalP50(d),
        p90: evalUpper90(d),
      });
    }
  }

  const parts: string[] = [];
  if (modelName === "hourly_burn") parts.push(`hourly fast-burn (${Math.round(regimeHours)}h)`);
  else if (modelName === "drift_rw") parts.push("drift random-walk 80% interval");
  else parts.push("AR(1)-adjusted peak trend 80% interval");

  if (opts.sinceTs) parts.push(`baseline pinned from ${new Date(opts.sinceTs).toISOString().slice(0, 10)}`);
  if (changepointDetected) {
    const kindLabel =
      changepointKind === "acceleration"
        ? "growth acceleration"
        : changepointKind === "deceleration"
          ? "growth slowdown"
          : "post-reset regime";
    parts.push(`${kindLabel} since ${changepointDate} (${regimeDays}d)`);
  } else if (!useHourly) {
    parts.push(`${regimeDays}d history`);
  }
  if (seasonalAdjusted) {
    parts.push(aggMode === "max" ? "weekly peak envelope adjusted" : "weekly seasonality adjusted");
  }
  if (peakAlreadyAtLimit) parts.push("weekly peak envelope already reaches or exceeds limit");
  else if (slopePerDay <= 0) parts.push("flat or declining trend — no crossing projected");
  else if (daysP50 !== null && daysP50 >= MAX_FORECAST_DAYS) parts.push(">10 years at current growth rate");
  else if (daysP50 !== null && daysP90 === null) parts.push("80% lower bound does not cross within 10y");

  const dEval = Math.min(90, daysP50 ?? 90);
  const coneWidthAtEval = evalUpper90(dEval) - evalLower10(dEval);
  const wideConeSuppressed = !peakAlreadyAtLimit && opts.limit > 0 && coneWidthAtEval >= opts.limit;
  const p10Suppressed =
    !peakAlreadyAtLimit &&
    Boolean(wideConeSuppressed || daysP50 === null || daysP50 > 365 || dataQuality === "early");
  const calendarCapped = isCalendarCapped(daysP50, horizonCapDays);
  const cappedCompoundGrowth =
    compoundGrowth &&
    (calendarCapped || isCalendarCapped(compoundGrowth.days_to_limit, horizonCapDays))
      ? { ...compoundGrowth, days_to_limit: null, breach_date: null }
      : compoundGrowth;

  return {
    history_days: historyDays,
    regime_days: regimeDays,
    sample_count: regime.length,
    min_days_required: useHourly ? Number((minHours / 24).toFixed(2)) : minDays,
    granularity: useHourly ? "hourly" : "daily",
    model_name: modelName,
    ...(normalizedClass ? { metric_class: normalizedClass } : {}),
    horizon_cap_days: horizonCapDays,
    calendar_capped: calendarCapped,
    wide_cone_suppressed: wideConeSuppressed,
    p10_suppressed: p10Suppressed,
    changepoint_detected: changepointDetected,
    changepoint_date: changepointDate,
    seasonal_adjusted: seasonalAdjusted,
    data_quality: dataQuality,
    slope_per_day: Number(slopePerDay.toPrecision(4)),
    days_to_limit_p10: daysP10,
    days_to_limit_p50: daysP50,
    days_to_limit_p90: daysP90,
    breach_date_p10:
      daysP10 !== null && !calendarCapped && !p10Suppressed ? addDaysIso(lastPt.ts, daysP10) : null,
    breach_date_p50: daysP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP50) : null,
    breach_date_p90: daysP90 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysP90) : null,
    days_to_soft_limit_p50: daysSoftP50,
    soft_breach_date_p50:
      daysSoftP50 !== null && !calendarCapped ? addDaysIso(lastPt.ts, daysSoftP50) : null,
    compound_growth: cappedCompoundGrowth,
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
