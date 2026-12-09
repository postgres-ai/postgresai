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
  DataQuality,
  ForecastConePoint,
  ForecastResult,
  ObservedSeriesPoint,
  TimeSeriesPoint,
} from "./types";

const MS_PER_HOUR = 3_600_000;
const MS_PER_DAY = 86_400_000;
const MAX_FORECAST_DAYS = 365 * 10;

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
  opts?: { detectStepDrops?: boolean; detectSlopeShifts?: boolean },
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

  let regime = points;
  let changepointDetected = false;
  let changepointDate: string | null = null;
  let changepointKind: "reset" | "acceleration" | "deceleration" | undefined;

  if (detectStepDrops) {
    let cutIndex = 0;
    for (let i = 1; i < points.length; i++) {
      const prev = points[i - 1].value;
      const curr = points[i].value;
      if (prev > 0 && curr < prev * (1 - dropRatioThreshold)) {
        // Ignore single-point downward glitches that immediately rebound on the next sample
        const next = i + 1 < points.length ? points[i + 1].value : null;
        if (next !== null && next >= prev * (1 - dropRatioThreshold)) {
          continue;
        }
        cutIndex = i;
      }
    }
    if (cutIndex > 0 && points.length - cutIndex >= 3) {
      regime = points.slice(cutIndex);
      changepointDetected = true;
      changepointDate = new Date(regime[0].ts).toISOString().slice(0, 10);
      changepointKind = "reset";
    }
  }

  if (detectSlopeShifts && regime.length >= 11) {
    const shift = detectSlopeShiftBic(regime, 5);
    if (shift && regime.length - shift.cutIndex >= 5) {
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
  /** Minimum daily regime span before emitting a calendar ETA (default: 7; overridden per check in evaluator) */
  minDaysForForecast?: number;
  /** Minimum hourly span when running in hourly fast-burn mode (default: 6h) */
  minHoursForForecast?: number;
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
  const filteredRaw = (opts.sinceTs
    ? rawPoints.filter((p) => p.ts >= opts.sinceTs!)
    : rawPoints
  )
    .filter((p) => Number.isFinite(p.ts) && Number.isFinite(p.value))
    .sort((a, b) => a.ts - b.ts);

  const aggMode = opts.aggregation ?? "max";
  const minDays = opts.minDaysForForecast ?? 7;
  const minHours = opts.minHoursForForecast ?? 6;
  const requestedGran = opts.granularity ?? "daily";

  if (filteredRaw.length === 0) {
    return {
      history_days: 0,
      regime_days: 0,
      sample_count: 0,
      min_days_required: minDays,
      granularity: requestedGran === "hourly" ? "hourly" : "daily",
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

  // Regime / changepoint slicing:
  // - Monotonic ("last") runs both step-drop resets AND BIC slope-shift detection.
  // - Weekly-cyclic ("max") skips step-drop resets & BIC splits so weekend dips never reset the regime.
  const detectStepDrops = opts.detectChangepoint ?? aggMode === "last";
  const detectSlopeShifts = aggMode === "last";
  const { regime, changepointDetected, changepointDate, changepointKind } =
    sliceLatestRegime(series, 0.15, { detectStepDrops, detectSlopeShifts });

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
    const medDays = Math.max(14, minDays);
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

  // Already breached
  if (currentValue >= opts.limit) {
    let slopeAtLimit: number | null = null;
    if (dataQuality !== "insufficient") {
      const ts = theilSenCore(regime, regime[0].ts);
      if (Number.isFinite(ts.slopePerDay)) slopeAtLimit = Number(ts.slopePerDay.toPrecision(4));
    }
    return {
      history_days: historyDays,
      regime_days: regimeDays,
      sample_count: regime.length,
      min_days_required: useHourly ? Number((minHours / 24).toFixed(2)) : minDays,
      granularity: useHourly ? "hourly" : "daily",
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

  // Insufficient history -> honest refusal, never a fake crossing date
  if (dataQuality === "insufficient") {
    const roughSlope =
      regimeSpanMs > 0
        ? (lastPt.value - regime[0].value) / Math.max(stepDays, regimeSpanMs / MS_PER_DAY)
        : null;
    const reqText = useHourly
      ? `at least ${minHours} hours of hourly history (have ${Math.round(regimeHours)}h, ${regime.length} samples)`
      : `at least ${minDays} days of continuous post-reset history (have ${regimeDays}d, ${regime.length} daily samples)`;
    return {
      history_days: historyDays,
      regime_days: regimeDays,
      sample_count: regime.length,
      min_days_required: useHourly ? Number((minHours / 24).toFixed(2)) : minDays,
      granularity: useHourly ? "hourly" : "daily",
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

    // Lower 10th-percentile curve starts <= limit at rawP50 and crosses at most once on [rawP50, MAX_FORECAST_DAYS]
    // whenever slope exceeds the asymptotic spread rate.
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

  let observedPoints: ObservedSeriesPoint[] | undefined;
  let projectedPoints: ForecastConePoint[] | undefined;
  if (opts.includeConePoints) {
    const obsSource = isSlopeShift ? series : regime;
    const regimeStartTs = regime[0].ts;
    observedPoints = obsSource.slice(-45).map((p) => {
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

  return {
    history_days: historyDays,
    regime_days: regimeDays,
    sample_count: regime.length,
    min_days_required: useHourly ? Number((minHours / 24).toFixed(2)) : minDays,
    granularity: useHourly ? "hourly" : "daily",
    model_name: modelName,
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
