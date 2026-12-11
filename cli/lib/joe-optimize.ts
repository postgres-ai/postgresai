/**
 * Joe optimization loop + evidence bundle (DBLab 5 · E7).
 *
 * One slow query in, one reproducible evidence bundle out:
 *
 *   checkpoint base
 *   baseline: cold passes (rewind → restart → cold shared_buffers) + warm passes
 *   for each candidate (index or rewrite):
 *     rewind base → apply candidate (timed, lock mode noted) → checkpoint
 *     cold passes (rewind to the candidate checkpoint) + warm passes
 *   rewind base (the clone is left as it was found)
 *   pick the best candidate by warm median execution time
 *
 * The loop talks to the database through an injected {@link OptimizeDriver}, so
 * the same code runs on a DBLab clone (checkpoints = ZFS snapshots, rewind =
 * clone reset to a snapshot, same DSN) and in unit tests.
 *
 * "Cold" here means: right after a rewind, which restarts Postgres on the clone,
 * so shared_buffers is empty. The OS page cache of the host may still be warm;
 * the bundle says so in `notes`.
 */

import { createHash } from "crypto";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface PlanMetrics {
  execution_ms: number | null;
  planning_ms: number | null;
  shared_hit: number;
  shared_read: number;
  /** shared_hit + shared_read: the buffers the query touched. */
  shared_total: number;
  top_node: string | null;
}

export interface PassResult extends PlanMetrics {
  pass: "cold" | "warm";
  permalink?: string | null;
}

export interface ExplainReply {
  /** EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) output, as Postgres returns it. */
  plan: unknown;
  /** Console permalink for this run, when the driver has one (Joe does). */
  permalink?: string | null;
}

export interface OptimizeEnv {
  snapshot_id: string | null;
  pg_version: string | null;
  glibc_version: string | null;
  shared_buffers: string | null;
  work_mem: string | null;
}

export interface OptimizeDriver {
  env(): Promise<OptimizeEnv>;
  /** Make a checkpoint; returns its id. */
  checkpoint(label: string): Promise<string>;
  /** Rewind the clone to a checkpoint. Same DSN after. Restarts Postgres. */
  rewind(checkpointId: string): Promise<void>;
  explain(query: string): Promise<ExplainReply>;
  /** Run DDL / a rewrite setup. */
  exec(sql: string): Promise<void>;
  /** Size of a relation in bytes, null when it does not exist. */
  relationSize(name: string): Promise<number | null>;
  /** Optional: drop a candidate checkpoint after the loop (the base one is kept). */
  dropCheckpoint?(checkpointId: string): Promise<void>;
  /** Optional clock, for tests. */
  now?: () => number;
}

export interface Candidate {
  /** Short label: "idx_orders_customer_created". */
  name: string;
  /** For an index: the create index statement. */
  sql?: string;
  /** For a rewrite: the rewritten query (sql then is optional setup). */
  query?: string;
}

export interface LockImpact {
  statement: string;
  lock_mode: string;
  blocks_writes: boolean;
  blocks_reads: boolean;
  /** How long the statement ran on the clone; on prod it holds the lock about this long. */
  build_ms: number;
}

export interface CandidateResult {
  name: string;
  kind: "index" | "rewrite";
  sql: string | null;
  query: string;
  checkpoint_id: string;
  cold_passes: PassResult[];
  warm_passes: PassResult[];
  warm_median_ms: number | null;
  speedup_factor: number | null;
  buffer_reduction_pct: number | null;
  index_name: string | null;
  index_size_bytes: number | null;
  lock_impact: LockImpact | null;
  plan: unknown;
  error?: string;
}

export interface EvidenceBundle {
  bundle_version: 1;
  created_at: string;
  query: string;
  query_sha256: string;
  snapshot_id: string | null;
  pg_version: string | null;
  glibc_version: string | null;
  shared_buffers: string | null;
  work_mem: string | null;
  cold_passes: { baseline: PassResult[]; candidate: PassResult[] };
  warm_passes: { baseline: PassResult[]; candidate: PassResult[] };
  baseline_plan: unknown;
  candidate_plan: unknown;
  winner: string | null;
  speedup_factor: number | null;
  buffer_reduction_pct: number | null;
  lock_impact: LockImpact | null;
  index_size_bytes: number | null;
  concurrently_sql: string | null;
  console_permalinks: string[];
  plan_visualizer_url: string;
  candidates: Omit<CandidateResult, "plan" | "cold_passes" | "warm_passes">[];
  checkpoints: { base: string };
  notes: string[];
  markdown: string;
}

export const PGPRISM_URL = "https://pgprism.dev";

export interface OptimizeOptions {
  query: string;
  candidates: Candidate[];
  coldPasses?: number;
  warmPasses?: number;
  /** Minimum speedup to call a candidate a winner (default 1.1). */
  minSpeedup?: number;
  /** Keep candidate checkpoints after the loop (default false: they are dropped). */
  keepCheckpoints?: boolean;
}

export const MAX_PASSES = 10;
export const MAX_CANDIDATES = 10;

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

type PlanNode = Record<string, unknown> & { Plans?: PlanNode[] };

function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** The root `{Plan, Execution Time, ...}` object, from any of the shapes EXPLAIN JSON comes in. */
function planRoot(plan: unknown): Record<string, unknown> | null {
  let p: unknown = plan;
  if (typeof p === "string") {
    try {
      p = JSON.parse(p);
    } catch {
      return null;
    }
  }
  if (Array.isArray(p)) p = p[0];
  if (p && typeof p === "object" && !Array.isArray(p)) {
    const o = p as Record<string, unknown>;
    // `select ... explain` via pg returns [{ "QUERY PLAN": [...] }]
    if ("QUERY PLAN" in o) return planRoot(o["QUERY PLAN"]);
    return o;
  }
  return null;
}

/** Timing and buffers from EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON). */
export function planMetrics(plan: unknown): PlanMetrics {
  const root = planRoot(plan);
  const top = (root?.Plan ?? (root && "Node Type" in root ? root : null)) as PlanNode | null;
  const hit = num(top?.["Shared Hit Blocks"]) ?? 0;
  const read = num(top?.["Shared Read Blocks"]) ?? 0;
  return {
    execution_ms: num(root?.["Execution Time"]),
    planning_ms: num(root?.["Planning Time"]),
    shared_hit: hit,
    shared_read: read,
    shared_total: hit + read,
    top_node: typeof top?.["Node Type"] === "string" ? (top["Node Type"] as string) : null,
  };
}

export function median(xs: number[]): number | null {
  const v = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

function round(x: number, digits = 2): number {
  const f = 10 ** digits;
  return Math.round(x * f) / f;
}

const CREATE_INDEX_RE =
  /^\s*create\s+(unique\s+)?index\s+(concurrently\s+)?(if\s+not\s+exists\s+)?("?[\w$]+"?(?:\."?[\w$]+"?)?)?\s*on\s+/i;

/** The index name a `create index` statement makes, or null. */
export function indexNameOf(sql: string): string | null {
  const m = CREATE_INDEX_RE.exec(sql);
  if (!m || !m[4]) return null;
  return m[4].replace(/"/g, "");
}

/** `create index ...` → `create index concurrently ...` (copy-pasteable for prod). */
export function toConcurrentlySql(sql: string): string | null {
  const m = CREATE_INDEX_RE.exec(sql);
  if (!m) return null;
  let s = sql.trim().replace(/;+\s*$/, "");
  if (!m[2]) {
    s = s.replace(/^\s*create\s+(unique\s+)?index\s+/i, (_x, u) => `create ${u ? "unique " : ""}index concurrently `);
  }
  return `${s};`;
}

/** Lock taken by a DDL statement, as the Postgres docs list it. */
export function lockImpactOf(sql: string, buildMs: number): LockImpact {
  const s = sql.trim().toLowerCase();
  const stmt = s.replace(/\s+/g, " ").slice(0, 200);
  const mk = (lock_mode: string, blocks_writes: boolean, blocks_reads: boolean): LockImpact => ({
    statement: stmt, lock_mode, blocks_writes, blocks_reads, build_ms: round(buildMs, 1),
  });
  if (/^create\s+(unique\s+)?index\s+concurrently/.test(s)) return mk("share update exclusive", false, false);
  if (/^create\s+(unique\s+)?index/.test(s)) return mk("share", true, false);
  if (/^alter\s+table/.test(s)) return mk("access exclusive", true, true);
  if (/^(create|drop)\s+(or\s+replace\s+)?(view|function|statistics)/.test(s)) return mk("share update exclusive", false, false);
  if (/^analyze/.test(s)) return mk("share update exclusive", false, false);
  return mk("unknown", false, false);
}

export function queryFingerprint(query: string): string {
  return createHash("sha256").update(query.trim().replace(/\s+/g, " ")).digest("hex");
}

// ---------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------

async function runPasses(
  driver: OptimizeDriver,
  query: string,
  checkpointId: string,
  cold: number,
  warm: number,
): Promise<{ cold: PassResult[]; warm: PassResult[]; plan: unknown }> {
  const coldRes: PassResult[] = [];
  const warmRes: PassResult[] = [];
  let plan: unknown = null;
  for (let i = 0; i < cold; i++) {
    await driver.rewind(checkpointId);
    const r = await driver.explain(query);
    coldRes.push({ pass: "cold", ...planMetrics(r.plan), permalink: r.permalink ?? null });
  }
  for (let i = 0; i < warm; i++) {
    const r = await driver.explain(query);
    warmRes.push({ pass: "warm", ...planMetrics(r.plan), permalink: r.permalink ?? null });
    plan = r.plan;
  }
  return { cold: coldRes, warm: warmRes, plan };
}

function passInt(v: number | undefined, dflt: number, name: string, min: number): number {
  const n = v ?? dflt;
  if (!Number.isInteger(n) || n < min || n > MAX_PASSES) {
    throw new Error(`${name} must be an integer ${min}..${MAX_PASSES}`);
  }
  return n;
}

export async function runOptimizationLoop(driver: OptimizeDriver, opts: OptimizeOptions): Promise<EvidenceBundle> {
  const query = String(opts.query ?? "").trim();
  if (!query) throw new Error("query is required");
  if (!Array.isArray(opts.candidates) || opts.candidates.length === 0) {
    throw new Error("at least one candidate is required");
  }
  if (opts.candidates.length > MAX_CANDIDATES) throw new Error(`at most ${MAX_CANDIDATES} candidates`);
  for (const c of opts.candidates) {
    if (!c || !c.name || (!c.sql && !c.query)) throw new Error("each candidate needs a name and sql or query");
  }
  const cold = passInt(opts.coldPasses, 1, "cold_passes", 0);
  const warm = passInt(opts.warmPasses, 3, "warm_passes", 1);
  const minSpeedup = opts.minSpeedup ?? 1.1;
  const now = driver.now ?? (() => Date.now());
  const notes: string[] = [];

  const env = await driver.env();
  const base = await driver.checkpoint("joe-optimize: base");

  const createdCheckpoints: string[] = [];
  let baseline!: { cold: PassResult[]; warm: PassResult[]; plan: unknown };
  const results: CandidateResult[] = [];
  let hasLoopError = false;

  try {
    // Baseline. Rewind first so the warm baseline starts from the same state as
    // every candidate does.
    await driver.rewind(base);
    baseline = await runPasses(driver, query, base, cold, warm);
    const baseWarm = median(baseline.warm.map((p) => p.execution_ms ?? NaN));
    const baseBuf = median(baseline.warm.map((p) => p.shared_total));

    for (const c of opts.candidates) {
      await driver.rewind(base);
      const kind: CandidateResult["kind"] = c.query ? "rewrite" : "index";
      const candQuery = c.query?.trim() || query;
      const idx = c.sql ? indexNameOf(c.sql) : null;
      const res: CandidateResult = {
        name: c.name, kind, sql: c.sql ?? null, query: candQuery, checkpoint_id: base,
        cold_passes: [], warm_passes: [], warm_median_ms: null, speedup_factor: null,
        buffer_reduction_pct: null, index_name: idx, index_size_bytes: null, lock_impact: null, plan: null,
      };
      try {
        if (c.sql) {
          // Build the plain (non-concurrent) form on the clone: nobody else is on
          // it, and it is the honest upper bound of the lock window.
          const t0 = now();
          await driver.exec(c.sql);
          res.lock_impact = lockImpactOf(c.sql, now() - t0);
          if (idx) res.index_size_bytes = await driver.relationSize(idx);
          const ckId = await driver.checkpoint(`joe-optimize: ${c.name}`);
          createdCheckpoints.push(ckId);
          res.checkpoint_id = ckId;
        }
        const p = await runPasses(driver, candQuery, res.checkpoint_id, cold, warm);
        res.cold_passes = p.cold;
        res.warm_passes = p.warm;
        res.plan = p.plan;
        res.warm_median_ms = median(p.warm.map((x) => x.execution_ms ?? NaN));
        const buf = median(p.warm.map((x) => x.shared_total));
        if (baseWarm !== null && res.warm_median_ms !== null && res.warm_median_ms > 0) {
          res.speedup_factor = round(baseWarm / res.warm_median_ms);
        }
        if (baseBuf !== null && baseBuf > 0 && buf !== null) {
          res.buffer_reduction_pct = round(((baseBuf - buf) / baseBuf) * 100, 1);
        }
      } catch (err) {
        res.error = err instanceof Error ? err.message : String(err);
      }
      results.push(res);
    }
  } catch (err) {
    hasLoopError = true;
    throw err;
  } finally {
    // Always leave the clone the way we found it, even on a mid-loop failure.
    let rewindError: unknown = null;
    try {
      await driver.rewind(base);
    } catch (err) {
      rewindError = err;
    }
    if (!opts.keepCheckpoints && driver.dropCheckpoint) {
      for (const ckId of createdCheckpoints) {
        try {
          await driver.dropCheckpoint(ckId);
        } catch (err) {
          notes.push(`could not drop checkpoint ${ckId}: ${err instanceof Error ? err.message : String(err)}`);
        }
      }
    }
    if (!hasLoopError && rewindError) {
      throw rewindError;
    }
  }

  const ok = results.filter((r) => !r.error && r.speedup_factor !== null);
  ok.sort((a, b) => (b.speedup_factor ?? 0) - (a.speedup_factor ?? 0));
  const best = ok[0] && (ok[0].speedup_factor ?? 0) >= minSpeedup ? ok[0] : null;
  if (!best) notes.push(`no candidate reached ${minSpeedup}x; keep the query as is or try other candidates`);
  if (cold > 0) notes.push("cold = first run after rewind (Postgres restarted, shared_buffers empty); host page cache may be warm");
  for (const r of results) if (r.error) notes.push(`${r.name}: ${r.error}`);

  const permalinks = [...baseline.cold, ...baseline.warm, ...(best ? [...best.cold_passes, ...best.warm_passes] : [])]
    .map((p) => p.permalink)
    .filter((u): u is string => typeof u === "string" && u.length > 0);

  const bundle: Omit<EvidenceBundle, "markdown"> = {
    bundle_version: 1,
    created_at: new Date(now()).toISOString(),
    query,
    query_sha256: queryFingerprint(query),
    ...env,
    cold_passes: { baseline: baseline.cold, candidate: best?.cold_passes ?? [] },
    warm_passes: { baseline: baseline.warm, candidate: best?.warm_passes ?? [] },
    baseline_plan: baseline.plan,
    candidate_plan: best?.plan ?? null,
    winner: best?.name ?? null,
    speedup_factor: best?.speedup_factor ?? null,
    buffer_reduction_pct: best?.buffer_reduction_pct ?? null,
    lock_impact: best?.lock_impact ?? null,
    index_size_bytes: best?.index_size_bytes ?? null,
    concurrently_sql: best?.sql ? toConcurrentlySql(best.sql) : null,
    console_permalinks: [...new Set(permalinks)],
    plan_visualizer_url: PGPRISM_URL,
    candidates: results.map(({ plan: _p, cold_passes: _c, warm_passes: _w, ...rest }) => rest),
    checkpoints: { base },
    notes,
  };
  return { ...bundle, markdown: formatBundleMarkdown(bundle) };
}

// ---------------------------------------------------------------------------
// Markdown
// ---------------------------------------------------------------------------

function fmtMs(v: number | null | undefined): string {
  return v === null || v === undefined ? "n/a" : `${round(v, 2)} ms`;
}

function fmtBytes(v: number | null | undefined): string {
  if (v === null || v === undefined) return "n/a";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let x = v;
  let i = 0;
  while (x >= 1024 && i < units.length - 1) {
    x /= 1024;
    i++;
  }
  return `${round(x, 1)} ${units[i]}`;
}

/** Human summary of a bundle. Also accepts a bundle read back from JSON. */
export function formatBundleMarkdown(b: Omit<EvidenceBundle, "markdown" | "plan_visualizer_url"> & { plan_visualizer_url?: string } | EvidenceBundle): string {
  const baseWarm = median(b.warm_passes.baseline.map((p) => p.execution_ms ?? NaN));
  const candWarm = median(b.warm_passes.candidate.map((p) => p.execution_ms ?? NaN));
  const baseCold = median(b.cold_passes.baseline.map((p) => p.execution_ms ?? NaN));
  const candCold = median(b.cold_passes.candidate.map((p) => p.execution_ms ?? NaN));
  const baseBuf = median(b.warm_passes.baseline.map((p) => p.shared_total));
  const candBuf = median(b.warm_passes.candidate.map((p) => p.shared_total));
  const lines: string[] = [];
  lines.push("## joe optimization: evidence bundle");
  lines.push("");
  lines.push(`query sha256 \`${b.query_sha256.slice(0, 16)}\` · snapshot \`${b.snapshot_id ?? "n/a"}\``);
  lines.push(`postgres ${b.pg_version ?? "n/a"} · glibc ${b.glibc_version ?? "n/a"} · shared_buffers ${b.shared_buffers ?? "n/a"} · work_mem ${b.work_mem ?? "n/a"}`);
  lines.push("");
  if (b.winner) {
    const pct = b.buffer_reduction_pct;
    const buffers = typeof pct !== "number" ? "n/a" : pct >= 0 ? `−${pct}%` : `+${-pct}%`;
    lines.push(`**winner: ${b.winner}** · ${b.speedup_factor}x faster (warm median) · buffers ${buffers}`);
  } else {
    lines.push("**no winner** — no candidate was fast enough");
  }
  lines.push("");
  lines.push("| | baseline | candidate |");
  lines.push("|---|---|---|");
  lines.push(`| cold median | ${fmtMs(baseCold)} | ${fmtMs(candCold)} |`);
  lines.push(`| warm median | ${fmtMs(baseWarm)} | ${fmtMs(candWarm)} |`);
  lines.push(`| shared buffers (warm) | ${baseBuf ?? "n/a"} | ${candBuf ?? "n/a"} |`);
  lines.push(`| top node | ${b.warm_passes.baseline[0]?.top_node ?? "n/a"} | ${b.warm_passes.candidate[0]?.top_node ?? "n/a"} |`);
  lines.push("");
  if (b.candidates.length > 1) {
    lines.push("candidates:");
    for (const c of b.candidates) {
      lines.push(`- ${c.name}: ${c.error ? `error: ${c.error}` : `${c.speedup_factor ?? "n/a"}x, warm ${fmtMs(c.warm_median_ms)}, index ${fmtBytes(c.index_size_bytes)}`}`);
    }
    lines.push("");
  }
  if (b.lock_impact) {
    lines.push(`lock: \`${b.lock_impact.lock_mode}\` for ~${b.lock_impact.build_ms} ms on the clone${b.lock_impact.blocks_writes ? " (blocks writes as built; use the concurrently form on prod)" : ""}`);
  }
  if (b.index_size_bytes !== null) lines.push(`index size: ${fmtBytes(b.index_size_bytes)}`);
  if (b.concurrently_sql) {
    lines.push("");
    lines.push("for prod:");
    lines.push("```sql");
    lines.push(b.concurrently_sql);
    lines.push("```");
  }
  if (b.console_permalinks.length) {
    lines.push("");
    lines.push("console:");
    for (const u of b.console_permalinks) lines.push(`- ${u}`);
  }
  const visualizer = b.plan_visualizer_url ?? PGPRISM_URL;
  if (visualizer) {
    lines.push("");
    lines.push(`plan visualizer: ${visualizer}`);
  }
  if (b.notes.length) {
    lines.push("");
    for (const n of b.notes) lines.push(`note: ${n}`);
  }
  return lines.join("\n");
}

/** Validate a bundle read back from JSON (the `format` action). */
export function assertEvidenceBundle(v: unknown): asserts v is EvidenceBundle {
  const b = v as Partial<EvidenceBundle> | null;
  if (!b || typeof b !== "object") throw new Error("bundle must be an object");
  if (b.bundle_version !== 1) throw new Error("bundle_version must be 1");
  if (typeof b.query_sha256 !== "string") throw new Error("bundle.query_sha256 is missing");
  if (!b.warm_passes || !Array.isArray(b.warm_passes.baseline) || !Array.isArray(b.warm_passes.candidate)) {
    throw new Error("bundle.warm_passes is missing");
  }
  if (!b.cold_passes || !Array.isArray(b.cold_passes.baseline) || !Array.isArray(b.cold_passes.candidate)) {
    throw new Error("bundle.cold_passes is missing");
  }
  if (!Array.isArray(b.candidates)) throw new Error("bundle.candidates is missing");
  if (!Array.isArray(b.console_permalinks)) throw new Error("bundle.console_permalinks is missing");
  if (!Array.isArray(b.notes)) throw new Error("bundle.notes is missing");
}
