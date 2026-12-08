/**
 * `pgai mon dashboard` & MCP `mon_dashboard` — fetch cached Monitoring v4
 * dashboard/panel time-series and their server-filled DuckDB SQL (#1412).
 *
 * Accepts a Console dashboard URL directly (encoding org, instance UUID,
 * dashboard UID, UTC `from`/`to`, `var-*` filters, and optional `panel=<id>`)
 * or explicit flags. Hits the platform result cache (`#1377`) when the Console
 * recently viewed the same window, and returns the unwrapped DuckDB SQL via
 * `v1.monitoring_dashboard_sql` so agents can follow up with `pgai mon sql`
 * without guessing metric names or schemas.
 */

import { asyncPollDelayMs, resolveBaseUrls, redactSecretsForLog } from "./util";
import { orgScopeHeaders, getActiveOrgScope, type OrgScope } from "./org-scope";

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const HEADER_SAFE_ORG_RE = /^[\x21-\x7e]+$/;
const BLOCKED_VAR_KEYS = new Set(["__proto__", "constructor", "prototype", "toString", "valueOf"]);
const REL_TIME_RE = /^now(?:-(\d+)([smhdw]))?$/;
const UNIT_MS: Record<string, number> = {
  s: 1_000,
  m: 60_000,
  h: 3_600_000,
  d: 86_400_000,
  w: 604_800_000,
};
const MAX_KEYS_PER_BATCH = 16;
const DEFAULT_MAX_POINTS = 800;
const DEFAULT_PANEL_CAP = 12;
const DOWNSAMPLE_BUCKETS = 12;

export interface ParsedDashboardUrl {
  org: string;
  instanceId: string;
  uid?: string;
  from?: string;
  to?: string;
  panelId?: number;
  vars: Record<string, string[]>;
}

/**
 * Parse a PostgresAI Console monitoring dashboard URL:
 *   https://console.postgres.ai/<org>/monitoring/instances/<uuid>/dashboards[/<uid>]?from=...&to=...&var-<k>=<v>&panel=<id>
 * Returns null if the string is not a Console dashboard URL.
 */
export function parseDashboardUrl(raw: string): ParsedDashboardUrl | null {
  const trimmed = raw.trim();
  if (!/^https?:\/\//i.test(trimmed)) return null;
  let parsed: URL;
  let parts: string[];
  try {
    parsed = new URL(trimmed);
    parts = parsed.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  } catch {
    return null;
  }
  // Expect: [org, "monitoring", "instances", uuid, "dashboards", uid?]
  if (parts.length < 5 || parts[1] !== "monitoring" || parts[2] !== "instances" || parts[4] !== "dashboards") {
    return null;
  }
  const org = parts[0];
  const instanceId = parts[3];
  if (!org || !HEADER_SAFE_ORG_RE.test(org) || !UUID_RE.test(instanceId)) return null;
  const uid = parts[5] || undefined;

  const vars: Record<string, string[]> = Object.create(null);
  parsed.searchParams.forEach((value, key) => {
    if (key.startsWith("var-")) {
      const name = key.slice(4);
      if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(name) && !BLOCKED_VAR_KEYS.has(name) && value !== "") {
        if (!Object.prototype.hasOwnProperty.call(vars, name)) vars[name] = [];
        vars[name]!.push(value);
      }
    }
  });

  const panelRaw = parsed.searchParams.get("panel") ?? parsed.hash.match(/panel=(\d+)/)?.[1];
  const panelNum = panelRaw !== undefined && panelRaw !== null && /^\d+$/.test(panelRaw) ? Number(panelRaw) : undefined;

  return {
    org,
    instanceId,
    uid,
    from: parsed.searchParams.get("from")?.trim() || undefined,
    to: parsed.searchParams.get("to")?.trim() || undefined,
    panelId: panelNum,
    vars: { ...vars },
  };
}

/** Resolve epoch ms, ISO-8601 timestamp, or Grafana relative time (`now-6h`, `now`). */
export function resolveDashboardTime(value: string | undefined, fallback: string, anchorMs: number): number {
  const raw = (value ?? fallback).trim();
  const rel = REL_TIME_RE.exec(raw);
  if (rel) {
    const minuteAnchor = Math.floor(anchorMs / 60_000) * 60_000;
    return rel[1] ? minuteAnchor - Number(rel[1]) * UNIT_MS[rel[2]!] : minuteAnchor;
  }
  if (/^\d{10,14}$/.test(raw)) {
    const n = Number(raw);
    return raw.length <= 10 ? n * 1000 : n;
  }
  const isoMs = Date.parse(raw);
  if (Number.isFinite(isoMs)) return isoMs;
  throw new Error(`Invalid timestamp "${raw}": expected epoch ms, ISO-8601 UTC, or relative time like now-6h.`);
}

interface RawPanelTarget {
  refId: string;
  hide?: boolean;
  format?: string;
}

interface RawPanel {
  id: number;
  type: string;
  title?: string;
  description?: string;
  targets?: RawPanelTarget[];
  panels?: RawPanel[];
  fieldConfig?: { defaults?: { unit?: string } };
}

interface DashboardGetReply {
  available: boolean;
  reason?: string | null;
  version?: string;
  box?: { version?: string; online?: boolean; last_poll_at?: string };
  frozen?: { data_through?: string | null; since?: string | null } | null;
  defaults?: { cluster_name?: string | null; node_name?: string | null };
  dashboards?: { uid: string; title: string }[];
  dashboard?: {
    uid: string;
    title: string;
    layout: { panels?: RawPanel[] };
    variables?: { name: string; multi?: boolean; includeAll?: boolean }[];
  } | null;
}

interface KeyResult {
  outcome: "ok" | "error" | "deferred";
  columns?: string[];
  types?: string[];
  rows?: unknown[][];
  truncated?: boolean;
  error_class?: string;
  message?: string;
}

interface EnqueueReply {
  job_id: string | null;
  kind: string | null;
  keys: string[];
  cached?: Record<string, KeyResult>;
  expires_in_s?: number;
}

interface ResultReply {
  job_id: string;
  status: string;
  keys: string[];
  results: Record<string, KeyResult>;
}

interface SqlReply {
  uid: string;
  version: string;
  sql: Record<string, string>;
}

export interface SeriesDigest {
  name: string;
  points: number;
  p50: number | null;
  min: number | null;
  peak: number | null;
  peak_ts: string | null;
  last: number | null;
  samples: { ts: string; value: number }[];
  raw_points?: [number, number][];
}

export interface PanelDigest {
  id: number;
  title: string;
  type: string;
  unit?: string;
  keys: string[];
  series: SeriesDigest[];
  table?: { columns: string[]; rows: unknown[][]; truncated?: boolean };
  errors?: { key: string; message: string }[];
  sql?: Record<string, string>;
}

export interface DashboardFetchResult {
  org?: string;
  instance_id: string;
  dashboard: { uid: string; title: string; version?: string };
  from: string;
  to: string;
  vars: Record<string, string | string[]>;
  cache_hits: number;
  live_queries: number;
  panels: PanelDigest[];
  siblings: { id: number; title: string }[];
  dashboards: { uid: string; title: string }[];
}

function describeRpcError(status: number, body: string): string {
  try {
    const parsed = JSON.parse(body) as { message?: string; details?: string; hint?: string };
    const parts = [parsed.message, parsed.details, parsed.hint].filter(Boolean);
    if (parts.length) return redactSecretsForLog(parts.join(" — ")).slice(0, 500);
  } catch {
    // not JSON
  }
  return redactSecretsForLog(body.trim()).slice(0, 500) || `HTTP ${status}`;
}

async function callDashboardRpc<T>(
  name: string,
  apiKey: string,
  body: Record<string, unknown>,
  opts: { apiBaseUrl?: string; timeoutMs?: number; orgScope?: OrgScope },
): Promise<T> {
  const { apiBaseUrl } = resolveBaseUrls(opts);
  const res = await fetch(`${apiBaseUrl}/rpc/${name}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "access-token": apiKey,
      // Opt into staff recognition (`public.user_is_staff`) for token callers so
      // staff can read dashboards while `monitoring_dashboards_staff_only` is on.
      "x-pgai-include-hidden": "true",
      ...orgScopeHeaders(opts.orgScope ?? getActiveOrgScope()),
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(opts.timeoutMs ?? 30_000),
  });
  const text = await res.text().catch(() => "");
  if (!res.ok) {
    throw new Error(describeRpcError(res.status, text));
  }
  try {
    return (text ? JSON.parse(text) : null) as T;
  } catch {
    throw new Error(`${name} returned invalid JSON`);
  }
}

function flattenPanels(panels: RawPanel[] | undefined): RawPanel[] {
  const out: RawPanel[] = [];
  for (const p of panels ?? []) {
    if (p.type === "row") {
      out.push(...flattenPanels(p.panels));
    } else if (p.type !== "text") {
      out.push(p);
    }
  }
  return out;
}

function panelKeys(p: RawPanel): string[] {
  return (p.targets ?? []).filter((t) => !t.hide).map((t) => `p${p.id}.${t.refId}`);
}

function toMs(t: unknown): number | null {
  if (typeof t === "number" && Number.isFinite(t)) {
    return t < 1e12 ? t * 1000 : t;
  }
  if (typeof t === "string") {
    if (/^\d+(\.\d+)?$/.test(t)) {
      const n = Number(t);
      return n < 1e12 ? n * 1000 : n;
    }
    const ms = Date.parse(t);
    return Number.isFinite(ms) ? ms : null;
  }
  return null;
}

function summarizePoints(name: string, pts: [number, number][], includeRaw: boolean): SeriesDigest {
  const valid = pts.filter(([, v]) => Number.isFinite(v));
  if (!valid.length) {
    return { name, points: 0, p50: null, min: null, peak: null, peak_ts: null, last: null, samples: [] };
  }
  const vals = valid.map(([, v]) => v);
  const sorted = [...vals].sort((a, b) => a - b);
  const p50 = sorted[Math.floor(sorted.length / 2)]!;
  let min = valid[0]![1];
  let peak = valid[0]![1];
  let peakMs = valid[0]![0];
  for (const [ts, v] of valid) {
    if (v < min) min = v;
    if (v > peak) {
      peak = v;
      peakMs = ts;
    }
  }
  const last = valid[valid.length - 1]![1];

  // Downsample to <= 12 representative buckets, always preserving peak point.
  const samples: { ts: string; value: number }[] = [];
  if (valid.length <= DOWNSAMPLE_BUCKETS) {
    for (const [ts, v] of valid) {
      samples.push({ ts: new Date(ts).toISOString(), value: v });
    }
  } else {
    const step = (valid.length - 1) / (DOWNSAMPLE_BUCKETS - 1);
    const idxs = new Set<number>();
    for (let i = 0; i < DOWNSAMPLE_BUCKETS; i++) idxs.add(Math.round(i * step));
    const peakIdx = valid.findIndex(([ts, v]) => ts === peakMs && v === peak);
    if (peakIdx >= 0) idxs.add(peakIdx);
    for (const i of [...idxs].sort((a, b) => a - b)) {
      const [ts, v] = valid[i]!;
      samples.push({ ts: new Date(ts).toISOString(), value: v });
    }
  }

  return {
    name,
    points: valid.length,
    p50,
    min,
    peak,
    peak_ts: new Date(peakMs).toISOString(),
    last,
    samples,
    ...(includeRaw ? { raw_points: valid } : {}),
  };
}

function toFiniteNumber(v: unknown): number | null {
  if (v === null || v === undefined || typeof v === "boolean") return null;
  if (typeof v === "string" && v.trim() === "") return null;
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : null;
}

function formatSeriesName(
  cols: string[],
  row: unknown[],
  skipIdxs: Set<number>,
  fallback: string,
): string {
  const seriesIdx = cols.indexOf("__series");
  if (seriesIdx >= 0) {
    const val = row[seriesIdx];
    if (val !== null && val !== undefined && String(val).trim() !== "") {
      return String(val).trim();
    }
  }
  const labels = cols
    .map((c, i) => ({ c, i }))
    .filter(({ c, i }) => !skipIdxs.has(i) && c !== "__series" && c !== "__sid")
    .map(({ c, i }) => (row[i] !== null && row[i] !== undefined && String(row[i]) !== "" ? `${c}=${String(row[i])}` : ""))
    .filter(Boolean);
  return labels.length ? labels.join(", ") : fallback;
}

function decodeSeriesFromKeyResult(refId: string, r: KeyResult, includeRaw: boolean): SeriesDigest[] {
  const cols = r.columns ?? [];
  const rows = r.rows ?? [];
  const tIdx = cols.indexOf("__t");
  const vIdx = cols.indexOf("__v");
  if (tIdx >= 0 && vIdx >= 0) {
    const skip = new Set([tIdx, vIdx]);
    const out: SeriesDigest[] = [];
    for (const row of rows) {
      const tsArr = Array.isArray(row[tIdx]) ? (row[tIdx] as unknown[]) : [];
      const valArr = Array.isArray(row[vIdx]) ? (row[vIdx] as unknown[]) : [];
      const name = formatSeriesName(cols, row, skip, refId);
      const pts: [number, number][] = [];
      const len = Math.min(tsArr.length, valArr.length);
      for (let i = 0; i < len; i++) {
        const ms = toMs(tsArr[i]);
        const val = toFiniteNumber(valArr[i]);
        if (ms !== null && val !== null) pts.push([ms, val]);
      }
      out.push(summarizePoints(name, pts, includeRaw));
    }
    return out;
  }

  // Fallback for unwrapped long-format timeseries: (time, value, ...labels)
  const timeIdx = cols.indexOf("time");
  const valueIdx = cols.indexOf("value");
  if (timeIdx >= 0 && valueIdx >= 0) {
    const skip = new Set([timeIdx, valueIdx]);
    const grouped = new Map<string, [number, number][]>();
    for (const row of rows) {
      const ms = toMs(row[timeIdx]);
      const val = toFiniteNumber(row[valueIdx]);
      if (ms === null || val === null) continue;
      const name = formatSeriesName(cols, row, skip, refId);
      const arr = grouped.get(name) ?? [];
      arr.push([ms, val]);
      grouped.set(name, arr);
    }
    return [...grouped.entries()].map(([name, pts]) => summarizePoints(name, pts, includeRaw));
  }

  return [];
}

export interface FetchDashboardParams {
  apiKey: string;
  apiBaseUrl?: string;
  orgScope?: OrgScope;
  org?: string;
  instanceId: string;
  uid?: string;
  panelId?: number;
  from?: string;
  to?: string;
  vars?: Record<string, string | string[]>;
  includeSql?: boolean;
  raw?: boolean;
  timeoutMs?: number;
}

export async function fetchMonitoringDashboard(params: FetchDashboardParams): Promise<DashboardFetchResult> {
  const rpcOpts = { apiBaseUrl: params.apiBaseUrl, orgScope: params.orgScope };

  // 1. Fetch dashboard list + requested dashboard layout.
  const firstGet = await callDashboardRpc<DashboardGetReply>(
    "monitoring_dashboard_get",
    params.apiKey,
    { p_instance_id: params.instanceId, p_uid: params.uid ?? null },
    rpcOpts,
  );
  if (!firstGet?.available) {
    const reason = firstGet?.reason || "unavailable";
    throw new Error(`Dashboards unavailable for instance ${params.instanceId} (${reason}).`);
  }
  const dashboards = firstGet.dashboards ?? [];
  let dash = firstGet.dashboard ?? null;
  if (!dash) {
    const targetUid = params.uid ?? dashboards[0]?.uid;
    if (!targetUid) throw new Error(`No dashboards found for instance ${params.instanceId}.`);
    const secondGet = await callDashboardRpc<DashboardGetReply>(
      "monitoring_dashboard_get",
      params.apiKey,
      { p_instance_id: params.instanceId, p_uid: targetUid },
      rpcOpts,
    );
    dash = secondGet.dashboard ?? null;
    if (!dash) throw new Error(`Dashboard "${targetUid}" not found.`);
  }

  // 2. Resolve window (anchoring relative `now` to frozen data_through if frozen).
  const nowMs = Date.now();
  const frozenThrough = firstGet.frozen?.data_through ? Date.parse(firstGet.frozen.data_through) : NaN;
  const anchorMs = Number.isFinite(frozenThrough) && frozenThrough < nowMs ? frozenThrough : nowMs;
  const fromMs = resolveDashboardTime(params.from, "now-6h", anchorMs);
  const toMsVal = resolveDashboardTime(params.to, "now", anchorMs);
  if (toMsVal <= fromMs) {
    throw new Error(`Invalid time range: "to" (${new Date(toMsVal).toISOString()}) must be after "from" (${new Date(fromMs).toISOString()}).`);
  }
  const fromIso = new Date(fromMs).toISOString();
  const toIso = new Date(toMsVal).toISOString();

  // 3. Merge defaults with explicit URL/flag vars.
  const effectiveVars: Record<string, string | string[]> = {};
  if (firstGet.defaults?.cluster_name) effectiveVars.cluster_name = firstGet.defaults.cluster_name;
  if (firstGet.defaults?.node_name) effectiveVars.node_name = firstGet.defaults.node_name;
  for (const [k, v] of Object.entries(params.vars ?? {})) {
    if (Array.isArray(v)) {
      effectiveVars[k] = v.length === 1 ? v[0]! : v;
    } else if (v !== "") {
      effectiveVars[k] = v;
    }
  }

  // 4. Pick panels & keys.
  const allPanels = flattenPanels(dash.layout?.panels);
  const siblings = allPanels.map((p) => ({ id: p.id, title: p.title || `Panel ${p.id}` }));
  let selectedPanels: RawPanel[];
  if (params.panelId !== undefined) {
    const match = allPanels.find((p) => p.id === params.panelId);
    if (!match) {
      const avail = siblings.slice(0, 12).map((s) => `${s.id} (${s.title})`).join(", ");
      throw new Error(`Panel ${params.panelId} not found on dashboard "${dash.uid}". Available: ${avail}`);
    }
    selectedPanels = [match];
  } else {
    selectedPanels = allPanels.filter((p) => panelKeys(p).length > 0).slice(0, DEFAULT_PANEL_CAP);
  }

  const allKeys = [...new Set(selectedPanels.flatMap(panelKeys))];
  const results = new Map<string, KeyResult>();
  const sqlMap: Record<string, string> = {};
  let cacheHits = 0;
  let liveQueries = 0;

  // 5. Enqueue keys in batches of 16, hitting the platform result cache first.
  const deadline = Date.now() + (params.timeoutMs ?? 90_000);
  for (let i = 0; i < allKeys.length; i += MAX_KEYS_PER_BATCH) {
    const chunk = allKeys.slice(i, i + MAX_KEYS_PER_BATCH);
    const pending = new Set(chunk);
    let safety = 0;
    while (pending.size > 0 && safety < 20 && Date.now() < deadline) {
      safety++;
      const beforeSize = pending.size;
      const batchKeys = [...pending];
      const enq = await callDashboardRpc<EnqueueReply>(
        "monitoring_dashboard_enqueue",
        params.apiKey,
        {
          p_instance_id: params.instanceId,
          p_uid: dash.uid,
          p_keys: batchKeys,
          p_vars: effectiveVars,
          p_from: fromIso,
          p_to: toIso,
          p_max_points: DEFAULT_MAX_POINTS,
        },
        rpcOpts,
      );
      for (const [k, v] of Object.entries(enq.cached ?? {})) {
        results.set(k, v);
        pending.delete(k);
        cacheHits++;
      }
      if (!enq.job_id) break;
      liveQueries++;
      let attempt = 0;
      let finalRes: ResultReply | null = null;
      while (Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, asyncPollDelayMs(attempt++)));
        const polled = await callDashboardRpc<ResultReply>(
          "monitoring_dashboard_result",
          params.apiKey,
          { p_job_id: enq.job_id },
          rpcOpts,
        );
        if (polled.status === "done" || polled.status === "failed" || polled.status === "expired") {
          finalRes = polled;
          break;
        }
      }
      if (!finalRes) {
        throw new Error(`Timed out waiting for dashboard job ${enq.job_id}.`);
      }
      for (const [k, v] of Object.entries(finalRes.results ?? {})) {
        if (v.outcome !== "deferred") {
          results.set(k, v);
          pending.delete(k);
        }
      }
      if (finalRes.status !== "done") {
        // Record terminal job failure for any key not already reported, and stop retrying.
        for (const k of enq.keys ?? []) {
          if (!results.has(k)) {
            results.set(k, { outcome: "error", error_class: finalRes.status, message: `Dashboard job ${finalRes.status}` });
          }
          pending.delete(k);
        }
        break;
      }
      if (!enq.keys?.length || pending.size === beforeSize) break;
    }

    // 6. Fetch unwrapped filled DuckDB SQL (optional; ignore if older platform lacks RPC).
    if (params.includeSql !== false && chunk.length > 0) {
      try {
        const sqlReply = await callDashboardRpc<SqlReply>(
          "monitoring_dashboard_sql",
          params.apiKey,
          {
            p_instance_id: params.instanceId,
            p_uid: dash.uid,
            p_keys: chunk,
            p_vars: effectiveVars,
            p_from: fromIso,
            p_to: toIso,
            p_max_points: DEFAULT_MAX_POINTS,
          },
          rpcOpts,
        );
        Object.assign(sqlMap, sqlReply?.sql ?? {});
      } catch {
        // Older platform before v1.monitoring_dashboard_sql — omit SQL gracefully.
      }
    }
  }

  // 7. Build compact panel digests.
  const panels: PanelDigest[] = selectedPanels.map((p) => {
    const keys = panelKeys(p);
    const series: SeriesDigest[] = [];
    const errors: { key: string; message: string }[] = [];
    let table: PanelDigest["table"];
    const panelSql: Record<string, string> = {};

    for (const t of (p.targets ?? []).filter((x) => !x.hide)) {
      const key = `p${p.id}.${t.refId}`;
      if (sqlMap[key]) panelSql[key] = sqlMap[key]!;
      const r = results.get(key);
      if (!r) continue;
      if (r.outcome === "error") {
        errors.push({ key, message: r.message || r.error_class || "Query failed" });
        continue;
      }
      if (p.type === "table") {
        if (!table) {
          const rows = r.rows ?? [];
          table = {
            columns: r.columns ?? [],
            rows: params.raw ? rows : rows.slice(0, 20),
            truncated: r.truncated || (!params.raw && rows.length > 20),
          };
        }
      } else {
        // Keep raw points temporarily on single-panel fetches so top series can
        // align their downsampled timeline on a shared timestamp grid.
        const keepRaw = !!params.raw || selectedPanels.length === 1;
        series.push(...decodeSeriesFromKeyResult(t.refId, r, keepRaw));
      }
    }

    // Sort series by peak descending, keeping top 8 unless raw.
    series.sort((a, b) => (b.peak ?? -Infinity) - (a.peak ?? -Infinity));
    const shownSeries = params.raw ? series : series.slice(0, 8);

    // Align single-panel timeline across the top series on a shared timestamp
    // grid (preserving each top series's peak timestamp with sibling values).
    if (selectedPanels.length === 1 && shownSeries.length > 1) {
      const top = shownSeries.slice(0, 3);
      const rawMaps = top.map((s) => new Map((s.raw_points ?? []).map(([ms, v]) => [ms, v])));
      const unionMs = [...new Set(top.flatMap((s) => (s.raw_points ?? []).map(([ms]) => ms)))].sort((a, b) => a - b);
      if (unionMs.length > 0) {
        const pickedMs = new Set<number>();
        if (unionMs.length <= DOWNSAMPLE_BUCKETS) {
          for (const ms of unionMs) pickedMs.add(ms);
        } else {
          const step = (unionMs.length - 1) / (DOWNSAMPLE_BUCKETS - 1);
          for (let idx = 0; idx < DOWNSAMPLE_BUCKETS; idx++) pickedMs.add(unionMs[Math.round(idx * step)]!);
          for (const s of top) {
            if (s.peak_ts) {
              const pms = Date.parse(s.peak_ts);
              if (Number.isFinite(pms)) pickedMs.add(pms);
            }
          }
        }
        const grid = [...pickedMs].sort((a, b) => a - b);
        top.forEach((s, idx) => {
          const m = rawMaps[idx]!;
          s.samples = grid
            .filter((ms) => m.has(ms))
            .map((ms) => ({ ts: new Date(ms).toISOString(), value: m.get(ms)! }));
        });
      }
    }
    if (!params.raw) {
      for (const s of shownSeries) delete s.raw_points;
    }

    return {
      id: p.id,
      title: p.title || `Panel ${p.id}`,
      type: p.type,
      unit: p.fieldConfig?.defaults?.unit,
      keys,
      series: shownSeries,
      ...(table ? { table } : {}),
      ...(errors.length ? { errors } : {}),
      ...(Object.keys(panelSql).length ? { sql: panelSql } : {}),
    };
  });

  return {
    ...(params.org ? { org: params.org } : {}),
    instance_id: params.instanceId,
    dashboard: {
      uid: dash.uid,
      title: dash.title.replace(/^\d+\.\s*/, ""),
      version: firstGet.version,
    },
    from: fromIso,
    to: toIso,
    vars: effectiveVars,
    cache_hits: cacheHits,
    live_queries: liveQueries,
    panels,
    siblings,
    dashboards: dashboards.map((d) => ({ uid: d.uid, title: d.title.replace(/^\d+\.\s*/, "") })),
  };
}

function fmtNum(n: number | null): string {
  if (n === null || !Number.isFinite(n)) return "—";
  if (Math.abs(n) >= 100) return n.toFixed(1);
  if (Math.abs(n) >= 1) return n.toFixed(2);
  return n.toPrecision(3);
}

/** Render a compact, agent-friendly Markdown digest (<1.5 KB for a single panel). */
export function formatDashboardMarkdown(res: DashboardFetchResult): string {
  const lines: string[] = [];
  const varStr = Object.entries(res.vars)
    .map(([k, v]) => `${k}=${Array.isArray(v) ? v.join(",") : v}`)
    .join(", ");

  lines.push(`# ${res.dashboard.title} (${res.dashboard.uid})`);
  lines.push(
    `- Instance: \`${res.instance_id}\`${res.org ? ` · Org: \`${res.org}\`` : ""} · Window: \`${res.from}\` to \`${res.to}\``,
  );
  if (varStr) lines.push(`- Filters: ${varStr}`);
  lines.push(`- Source: ${res.cache_hits} cached, ${res.live_queries} live`);

  for (const p of res.panels) {
    lines.push("");
    lines.push(`## Panel ${p.id}: ${p.title}${p.unit ? ` (${p.unit})` : ""}`);
    if (p.errors?.length) {
      for (const e of p.errors) lines.push(`- Error (${e.key}): ${e.message}`);
    }
    if (p.series.length) {
      lines.push("");
      lines.push("| Series | Baseline (p50) | Peak | Peak Time (UTC) | Last |");
      lines.push("|---|---:|---:|---|---:|");
      for (const s of p.series) {
        lines.push(`| ${s.name} | ${fmtNum(s.p50)} | ${fmtNum(s.peak)} | ${s.peak_ts ?? "—"} | ${fmtNum(s.last)} |`);
      }
      // Show compact timeline aligned by timestamp across the top series.
      if (res.panels.length === 1 && p.series[0]?.samples.length) {
        const top = p.series.slice(0, 3);
        const bySeries = top.map((s) => new Map(s.samples.map((pt) => [pt.ts, pt.value])));
        const allTs = [...new Set(top.flatMap((s) => s.samples.map((pt) => pt.ts)))].sort();
        const shownTs = allTs.length <= DOWNSAMPLE_BUCKETS
          ? allTs
          : (() => {
              const step = (allTs.length - 1) / (DOWNSAMPLE_BUCKETS - 1);
              const picks = new Set<number>();
              for (let i = 0; i < DOWNSAMPLE_BUCKETS; i++) picks.add(Math.round(i * step));
              const peakTs = top[0]!.peak_ts;
              if (peakTs) {
                const idx = allTs.indexOf(peakTs);
                if (idx >= 0) picks.add(idx);
              }
              return [...picks].sort((a, b) => a - b).map((i) => allTs[i]!);
            })();
        lines.push("");
        lines.push(`Timeline (downsampled, UTC):`);
        lines.push(`| Time (UTC) | ${top.map((s) => s.name).join(" | ")} |`);
        lines.push(`|---|${top.map(() => "---:").join("|")}|`);
        for (const fullTs of shownTs) {
          const ts = fullTs.slice(11, 19);
          const vals = bySeries.map((m) => fmtNum(m.get(fullTs) ?? null));
          lines.push(`| ${ts} | ${vals.join(" | ")} |`);
        }
      }
    } else if (p.table) {
      lines.push("");
      lines.push(`| ${p.table.columns.join(" | ")} |`);
      lines.push(`|${p.table.columns.map(() => "---").join("|")}|`);
      for (const row of p.table.rows.slice(0, 15)) {
        lines.push(`| ${row.map((c) => (c === null || c === undefined ? "" : String(c).replace(/\|/g, "\\|"))).join(" | ")} |`);
      }
    } else if (!p.errors?.length) {
      lines.push("_No data in this window._");
    }

    if (p.sql && Object.keys(p.sql).length) {
      lines.push("");
      lines.push("DuckDB SQL (editable for `npx pgai mon sql`):");
      for (const [k, q] of Object.entries(p.sql)) {
        lines.push(`\`\`\`sql`);
        lines.push(`-- ${k}`);
        lines.push(q.trim());
        lines.push(`\`\`\``);
      }
    }
  }

  if (res.panels.length === 1 && res.siblings.length > 1) {
    const others = res.siblings
      .filter((s) => s.id !== res.panels[0]!.id)
      .slice(0, 12)
      .map((s) => `${s.id}: ${s.title}`)
      .join(", ");
    if (others) {
      lines.push("");
      lines.push(`Other panels on \`${res.dashboard.uid}\`: ${others}`);
    }
  }

  return lines.join("\n");
}
