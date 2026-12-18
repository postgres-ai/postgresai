/**
 * Unified monitoring query transport for both:
 *   - Monitoring v4 (`pgai-mon` DuckDB): `kind: "sql"` (primary)
 *   - Monitoring v3 (VictoriaMetrics): `kind: "promql_instant" | "promql_range"` (legacy fallback)
 *
 * Builds directly on `cli/lib/instance-query.ts` (`v1.instance_query_enqueue` /
 * `v1.instance_query_result`).
 */

import {
  awaitQueryResult,
  isTerminal,
  resolveMonitoringInstanceId,
  type SqlPayload,
} from "../instance-query";
import { resolveBaseUrls } from "../util";
import { orgScopeHeaders, getActiveOrgScope, type OrgScope } from "../org-scope";
import type { TimeSeriesPoint } from "./types";

export type MonitoringDialect = "v4_sql" | "v3_promql";
export type MonitoringQueryKind = "sql" | "promql_instant" | "promql_range";

export type PromQLSample = [number, string];

export interface PromQLSeries {
  metric: Record<string, string>;
  value?: PromQLSample;
  values?: PromQLSample[];
}

export interface PromQLPayload {
  resultType: "vector" | "matrix" | string;
  result: PromQLSeries[];
  stats?: { truncated: boolean };
}

export interface MonitoringQueryArgs {
  instanceId: string;
  kind: MonitoringQueryKind;
  query: string;
  at?: string;
  start?: string;
  end?: string;
  stepS?: number;
}

export interface MonitoringQueryOutput {
  dialect: MonitoringDialect;
  kind: MonitoringQueryKind;
  status: string;
  result: SqlPayload | PromQLPayload | unknown;
  error: string | null;
}

export interface RetryBudget {
  /** Maximum cumulative retry wait milliseconds across all queries in a single run. */
  maxWaitMs: number;
  /** Cumulative milliseconds spent waiting/retrying across all queries in this run. */
  spentMs: number;
  /** True once the shared budget is depleted or a query exhausts retries on persistent PT409. */
  exhausted: boolean;
}

export function createRetryBudget(maxWaitMs = ENQUEUE_INFLIGHT_MAX_TOTAL_MS): RetryBudget {
  return { maxWaitMs: Math.max(0, maxWaitMs), spentMs: 0, exhausted: false };
}

export class InFlightConflictError extends Error {
  readonly status = 409;
  readonly retryableConflict = true;
  constructor(message: string) {
    super(message);
    this.name = "InFlightConflictError";
  }
}

export interface MonitoringQueryOptions {
  apiBaseUrl?: string;
  timeoutMs?: number;
  orgScope?: OrgScope;
  signal?: AbortSignal;
  /** Shared per-run retry budget / circuit-breaker across multi-query collections. */
  retryBudget?: RetryBudget;
  /** Optional sleep hook for deterministic unit tests of PT409 retry backoff. */
  retrySleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  /** Optional jitter multiplier hook (clamped to [0.8, 1.2]) for deterministic unit tests. */
  jitter?: () => number;
}

const ENQUEUE_INFLIGHT_MAX_ATTEMPTS = 5;
const ENQUEUE_INFLIGHT_BASE_DELAY_MS = 1_000;
const ENQUEUE_INFLIGHT_MAX_TOTAL_MS = 18_000;

function createAbortError(signal?: AbortSignal): Error {
  const reason = signal?.reason;
  if (reason instanceof Error) return reason;
  const err = new Error(typeof reason === "string" && reason ? reason : "The operation was aborted.");
  err.name = "AbortError";
  return err;
}

function defaultAbortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(createAbortError(signal));
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(createAbortError(signal));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function isRetryableInFlightConflict(status: number, bodyText: string): boolean {
  if (status !== 409) return false;
  if (/not active/i.test(bodyText)) return false;
  return /in[\s-]?flight|already running/i.test(bodyText);
}

export class CliSignalAbortError extends Error {
  readonly exitCode: number;
  readonly signalName: "SIGINT" | "SIGTERM";
  constructor(signalName: "SIGINT" | "SIGTERM") {
    super(signalName === "SIGINT" ? "Interrupted (SIGINT)" : "Terminated (SIGTERM)");
    this.name = "AbortError";
    this.signalName = signalName;
    this.exitCode = signalName === "SIGINT" ? 130 : 143;
  }
}

/**
 * Run an async CLI action with an AbortSignal wired to SIGINT/SIGTERM,
 * always removing signal listeners in `finally`.
 */
export async function withCliAbortSignal<T>(
  fn: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const controller = new AbortController();
  const onSigInt = () => controller.abort(new CliSignalAbortError("SIGINT"));
  const onSigTerm = () => controller.abort(new CliSignalAbortError("SIGTERM"));
  process.once("SIGINT", onSigInt);
  process.once("SIGTERM", onSigTerm);
  try {
    return await fn(controller.signal);
  } finally {
    process.removeListener("SIGINT", onSigInt);
    process.removeListener("SIGTERM", onSigTerm);
  }
}

export function cliffsErrorExitCode(err: unknown): number {
  if (
    err &&
    typeof err === "object" &&
    "exitCode" in err &&
    typeof (err as { exitCode?: unknown }).exitCode === "number"
  ) {
    return (err as { exitCode: number }).exitCode;
  }
  return 1;
}

export function combineAbortSignals(
  signal: AbortSignal | undefined,
  timeoutMs: number,
): { signal: AbortSignal; timeoutSignal: AbortSignal; cleanup: () => void } {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  if (!signal) {
    return { signal: timeoutSignal, timeoutSignal, cleanup: () => {} };
  }
  const anyFn = (AbortSignal as unknown as { any?: (signals: AbortSignal[]) => AbortSignal }).any;
  if (typeof anyFn === "function") {
    return { signal: anyFn([signal, timeoutSignal]), timeoutSignal, cleanup: () => {} };
  }
  // Fallback for Node < 18.17 and 19.0–20.2
  const controller = new AbortController();
  if (signal.aborted) {
    controller.abort(signal.reason);
    return { signal: controller.signal, timeoutSignal, cleanup: () => {} };
  }
  if (timeoutSignal.aborted) {
    controller.abort(timeoutSignal.reason);
    return { signal: controller.signal, timeoutSignal, cleanup: () => {} };
  }
  const onSignalAbort = () => controller.abort(signal.reason);
  const onTimeoutAbort = () => controller.abort(timeoutSignal.reason);
  signal.addEventListener("abort", onSignalAbort, { once: true });
  timeoutSignal.addEventListener("abort", onTimeoutAbort, { once: true });
  return {
    signal: controller.signal,
    timeoutSignal,
    cleanup: () => {
      signal.removeEventListener("abort", onSignalAbort);
      timeoutSignal.removeEventListener("abort", onTimeoutAbort);
    },
  };
}

async function callInstanceQueryEnqueue(
  apiKey: string,
  body: Record<string, unknown>,
  opts?: MonitoringQueryOptions,
): Promise<{ jobId: string; firstAnswerEstimateS: number | null }> {
  const { apiBaseUrl } = resolveBaseUrls(opts);
  const perRequestTimeoutMs = opts?.timeoutMs ?? 30_000;
  const maxLocalBudgetMs = Math.min(ENQUEUE_INFLIGHT_MAX_TOTAL_MS, perRequestTimeoutMs);
  const sleep = opts?.retrySleep ?? defaultAbortableSleep;
  const budget = opts?.retryBudget;
  const startedAt = Date.now();
  let waitedMs = 0;
  let sawInFlightConflict = false;
  let lastConflictMsg = "";

  for (let attempt = 1; attempt <= ENQUEUE_INFLIGHT_MAX_ATTEMPTS; attempt++) {
    if (opts?.signal?.aborted) {
      throw createAbortError(opts.signal);
    }

    const elapsedBeforeReq = Date.now() - startedAt;
    const reqTimeoutMs = Math.max(1, perRequestTimeoutMs - elapsedBeforeReq);
    const reqAbort = combineAbortSignals(opts?.signal, reqTimeoutMs);

    let res: Response;
    let text: string;
    try {
      res = await fetch(`${apiBaseUrl}/rpc/instance_query_enqueue`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "access-token": apiKey,
          ...orgScopeHeaders(opts?.orgScope ?? getActiveOrgScope()),
        },
        body: JSON.stringify(body),
        signal: reqAbort.signal,
      });
      text = await res.text().catch(() => "");
    } catch (err) {
      const isTimeout =
        (err instanceof Error && err.name === "TimeoutError") || reqAbort.timeoutSignal.aborted;
      if (!opts?.signal?.aborted && sawInFlightConflict && isTimeout) {
        if (budget) budget.exhausted = true;
        throw new InFlightConflictError(
          lastConflictMsg || "instance_query_enqueue timed out after PT409 in-flight conflict",
        );
      }
      throw err;
    } finally {
      reqAbort.cleanup();
    }
    if (!res.ok) {
      const errMsg = text.trim() || `HTTP ${res.status}`;
      if (!isRetryableInFlightConflict(res.status, text)) {
        throw new Error(errMsg);
      }
      sawInFlightConflict = true;
      lastConflictMsg = errMsg;
      if (budget?.exhausted) {
        throw new InFlightConflictError(errMsg);
      }
      const wallElapsedMs = Date.now() - startedAt;
      const localRemainingMs = Math.min(
        maxLocalBudgetMs - waitedMs,
        perRequestTimeoutMs - wallElapsedMs,
      );
      const sharedRemainingMs = budget
        ? budget.maxWaitMs - budget.spentMs
        : Number.POSITIVE_INFINITY;
      const remainingMs = Math.min(localRemainingMs, sharedRemainingMs);

      if (attempt >= ENQUEUE_INFLIGHT_MAX_ATTEMPTS || remainingMs <= 0) {
        if (budget) budget.exhausted = true;
        throw new InFlightConflictError(errMsg);
      }

      const rawJitter = opts?.jitter ? opts.jitter() : 0.8 + Math.random() * 0.4;
      const clampedJitter = Number.isFinite(rawJitter)
        ? Math.min(1.2, Math.max(0.8, rawJitter))
        : 1.0;
      const baseDelayMs = ENQUEUE_INFLIGHT_BASE_DELAY_MS * 2 ** (attempt - 1);
      const delayMs = Math.max(
        1,
        Math.min(Math.round(baseDelayMs * clampedJitter), Math.floor(remainingMs)),
      );
      const sleepStart = Date.now();
      await sleep(delayMs, opts?.signal);
      const actualWaitMs = Math.max(delayMs, Date.now() - sleepStart);
      waitedMs += actualWaitMs;
      if (budget) {
        budget.spentMs += actualWaitMs;
        if (budget.spentMs >= budget.maxWaitMs) {
          budget.exhausted = true;
        }
      }
      continue;
    }
    const parsed = JSON.parse(text) as { job_id?: string; first_answer_estimate_s?: unknown };
    if (!parsed?.job_id) {
      throw new Error("instance_query_enqueue returned no job_id");
    }
    const est =
      typeof parsed.first_answer_estimate_s === "number" &&
      Number.isFinite(parsed.first_answer_estimate_s) &&
      parsed.first_answer_estimate_s > 0
        ? parsed.first_answer_estimate_s
        : null;
    return { jobId: parsed.job_id, firstAnswerEstimateS: est };
  }

  if (budget) budget.exhausted = true;
  throw new InFlightConflictError("instance_query_enqueue failed after maximum retry attempts");
}

/**
 * Execute one monitoring query (v4 DuckDB SQL or legacy v3 PromQL)
 * and wait for its result.
 */
export async function runMonitoringQuery(
  apiKey: string,
  args: MonitoringQueryArgs,
  opts?: MonitoringQueryOptions,
): Promise<MonitoringQueryOutput> {
  const startedAt = Date.now();
  const totalTimeoutMs = opts?.timeoutMs ?? 45_000;
  const body: Record<string, unknown> = {
    p_instance_id: args.instanceId,
    p_kind: args.kind,
    p_query: args.query,
  };
  if (args.kind === "promql_range") {
    body.p_start = args.start;
    body.p_end = args.end;
    body.p_step_s = args.stepS;
  } else if (args.kind === "promql_instant" && args.at) {
    body.p_at = args.at;
  }

  const { jobId } = await callInstanceQueryEnqueue(apiKey, body, opts);
  if (opts?.signal?.aborted) {
    throw createAbortError(opts.signal);
  }
  const minPollMs = Math.min(totalTimeoutMs, 5_000);
  const remainingPollMs = Math.max(minPollMs, totalTimeoutMs - (Date.now() - startedAt));
  const jobRes = await awaitQueryResult(apiKey, jobId, {
    apiBaseUrl: opts?.apiBaseUrl,
    timeoutMs: remainingPollMs,
    orgScope: opts?.orgScope,
    ...(opts?.signal ? { sleep: (ms) => defaultAbortableSleep(ms, opts.signal) } : {}),
  });

  const dialect: MonitoringDialect = args.kind === "sql" ? "v4_sql" : "v3_promql";
  if (!isTerminal(jobRes.status)) {
    return {
      dialect,
      kind: args.kind,
      status: jobRes.status,
      result: null,
      error: `Timed out while job was '${jobRes.status}'`,
    };
  }
  if (jobRes.status !== "done") {
    return {
      dialect,
      kind: args.kind,
      status: jobRes.status,
      result: null,
      error: jobRes.error ?? `Query failed (${jobRes.status})`,
    };
  }
  return {
    dialect,
    kind: args.kind,
    status: "done",
    result: jobRes.result,
    error: null,
  };
}

/**
 * Detect whether a monitoring instance runs v4 (`pgai-mon` DuckDB SQL) or
 * legacy v3 (VictoriaMetrics PromQL).
 */
export async function detectMonitoringDialect(
  apiKey: string,
  instanceId: string,
  opts?: MonitoringQueryOptions,
): Promise<MonitoringDialect> {
  try {
    const probe = await runMonitoringQuery(
      apiKey,
      { instanceId, kind: "sql", query: "SELECT 1 AS ok" },
      {
        apiBaseUrl: opts?.apiBaseUrl,
        timeoutMs: opts?.timeoutMs ?? 20_000,
        orgScope: opts?.orgScope,
        signal: opts?.signal,
        retryBudget: opts?.retryBudget,
        retrySleep: opts?.retrySleep,
        jitter: opts?.jitter,
      },
    );
    if (probe.status === "done" && !probe.error) {
      return "v4_sql";
    }
  } catch (err) {
    if (opts?.signal?.aborted) throw err;
    // Never silently misclassify a busy v4 box (PT409 in-flight conflict) as legacy v3 PromQL.
    if (err instanceof InFlightConflictError) throw err;
    // Fall back to legacy v3 PromQL
  }
  return "v3_promql";
}

/**
 * Parse a PromQL instant vector payload into a single numeric value.
 */
export function extractPromScalar(
  payload: PromQLPayload | null | undefined,
  mode: "max" | "sum" | "first" = "max",
): number | null {
  const series = payload?.result ?? [];
  const nums: number[] = [];
  for (const s of series) {
    const v = s.value ? Number(s.value[1]) : Number.NaN;
    if (Number.isFinite(v)) nums.push(v);
  }
  if (nums.length === 0) return null;
  if (mode === "sum") return nums.reduce((a, b) => a + b, 0);
  if (mode === "first") return nums[0];
  return Math.max(...nums);
}

/**
 * Parse a PromQL range matrix payload into an aggregated TimeSeriesPoint[].
 */
export function extractPromSeries(
  payload: PromQLPayload | null | undefined,
  mode: "max" | "sum" = "max",
): TimeSeriesPoint[] {
  const series: PromQLSeries[] = payload?.result ?? [];
  const byTs = new Map<number, number[]>();
  for (const s of series) {
    for (const [sec, raw] of s.values ?? []) {
      const v = Number(raw);
      if (!Number.isFinite(v)) continue;
      const ms = Math.round(sec * 1000);
      const arr = byTs.get(ms);
      if (arr) arr.push(v);
      else byTs.set(ms, [v]);
    }
  }
  return [...byTs.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([ts, vals]) => ({
      ts,
      value: mode === "sum" ? vals.reduce((a, b) => a + b, 0) : Math.max(...vals),
    }));
}

export { resolveMonitoringInstanceId };
