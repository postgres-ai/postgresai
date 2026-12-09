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

async function callInstanceQueryEnqueue(
  apiKey: string,
  body: Record<string, unknown>,
  opts?: { apiBaseUrl?: string; timeoutMs?: number; orgScope?: OrgScope },
): Promise<{ jobId: string; firstAnswerEstimateS: number | null }> {
  const { apiBaseUrl } = resolveBaseUrls(opts);
  const res = await fetch(`${apiBaseUrl}/rpc/instance_query_enqueue`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "access-token": apiKey,
      ...orgScopeHeaders(opts?.orgScope ?? getActiveOrgScope()),
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(opts?.timeoutMs ?? 30_000),
  });
  const text = await res.text().catch(() => "");
  if (!res.ok) {
    throw new Error(text.trim() || `HTTP ${res.status}`);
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

/**
 * Execute one monitoring query (v4 DuckDB SQL or legacy v3 PromQL)
 * and wait for its result.
 */
export async function runMonitoringQuery(
  apiKey: string,
  args: MonitoringQueryArgs,
  opts?: { apiBaseUrl?: string; timeoutMs?: number; orgScope?: OrgScope },
): Promise<MonitoringQueryOutput> {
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
  const jobRes = await awaitQueryResult(apiKey, jobId, {
    apiBaseUrl: opts?.apiBaseUrl,
    timeoutMs: opts?.timeoutMs ?? 45_000,
    orgScope: opts?.orgScope,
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
  opts?: { apiBaseUrl?: string; timeoutMs?: number; orgScope?: OrgScope },
): Promise<MonitoringDialect> {
  try {
    const probe = await runMonitoringQuery(
      apiKey,
      { instanceId, kind: "sql", query: "SELECT 1 AS ok" },
      { apiBaseUrl: opts?.apiBaseUrl, timeoutMs: opts?.timeoutMs ?? 20_000, orgScope: opts?.orgScope },
    );
    if (probe.status === "done" && !probe.error) {
      return "v4_sql";
    }
  } catch {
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
