/**
 * EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) → text, the way Joe prints it
 * (E4, database-lab#824): buffers first, then time, then the tree.
 *
 * Pure: no I/O, no network, so `pgai joe format <file|->` works offline and
 * the same code renders engine replies.
 *
 * Per node it shows inclusive and exclusive time (exclusive = own total × loops
 * minus the children's, never below 0), shared hit/read/dirtied/written with
 * sizes, estimated vs actual rows (with the misestimate factor), and loops.
 * Under Gather / Gather Merge, loops count every process, so time × loops is
 * divided by the process count; a child is never longer than its parent.
 * Nodes with `Actual Loops` 0 are "(never executed)". ANALYZE with TIMING OFF
 * keeps rows and loops without times. Without ANALYZE it degrades to an
 * estimates-only tree.
 */

export interface PlanNode {
  "Node Type"?: string;
  "Parent Relationship"?: string;
  "Subplan Name"?: string;
  "Relation Name"?: string;
  Schema?: string;
  Alias?: string;
  "Index Name"?: string;
  "Join Type"?: string;
  Strategy?: string;
  "Startup Cost"?: number;
  "Total Cost"?: number;
  "Plan Rows"?: number;
  "Plan Width"?: number;
  "Actual Startup Time"?: number;
  "Actual Total Time"?: number;
  "Actual Rows"?: number;
  "Actual Loops"?: number;
  "Shared Hit Blocks"?: number;
  "Shared Read Blocks"?: number;
  "Shared Dirtied Blocks"?: number;
  "Shared Written Blocks"?: number;
  "Local Hit Blocks"?: number;
  "Local Read Blocks"?: number;
  "Temp Read Blocks"?: number;
  "Temp Written Blocks"?: number;
  "I/O Read Time"?: number;
  "I/O Write Time"?: number;
  "Shared I/O Read Time"?: number;
  "Shared I/O Write Time"?: number;
  "Rows Removed by Filter"?: number;
  "Rows Removed by Index Recheck"?: number;
  "Heap Fetches"?: number;
  "Workers Planned"?: number;
  "Workers Launched"?: number;
  Filter?: string;
  "Index Cond"?: string;
  "Recheck Cond"?: string;
  "Hash Cond"?: string;
  "Merge Cond"?: string;
  "Join Filter"?: string;
  "Sort Key"?: string[];
  "Sort Method"?: string;
  "Sort Space Used"?: number;
  "Sort Space Type"?: string;
  "Group Key"?: string[];
  Plans?: PlanNode[];
  [key: string]: unknown;
}

export interface ExplainRoot {
  Plan: PlanNode;
  "Planning Time"?: number;
  "Execution Time"?: number;
  Planning?: { "Shared Hit Blocks"?: number; "Shared Read Blocks"?: number; [k: string]: unknown };
  Triggers?: Array<{ "Trigger Name"?: string; Relation?: string; Time?: number; Calls?: number }>;
  JIT?: { Functions?: number; Timing?: { Total?: number } };
  [key: string]: unknown;
}

export interface FormatOptions {
  /** Postgres block size (default 8 KiB). */
  blockSize?: number;
  /** How many "top nodes" to list in the summary (default 3). */
  top?: number;
  /** Misestimate factor that earns a warning (default 10). */
  misestimateFactor?: number;
}

export class PlanFormatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PlanFormatError";
  }
}

/**
 * Accept what people paste: the bare JSON array/object, psql's `QUERY PLAN`
 * header and `+` continuation marks, or a `{ plan_json: ... }` wrapper.
 */
export function parsePlanInput(input: string | unknown): ExplainRoot {
  let value: unknown = input;
  if (typeof input === "string") {
    let text = input.trim();
    if (!text) throw new PlanFormatError("empty input: expected EXPLAIN (FORMAT JSON) output");
    try {
      value = JSON.parse(text);
    } catch {
      // psql aligned output: strip the header, the dashes, the "(1 row)" and the "+" wraps.
      text = text
        .split(/\r?\n/)
        .filter((l) => !/^\s*QUERY PLAN\s*$/.test(l) && !/^\s*-+\s*$/.test(l) && !/^\s*\(\d+ rows?\)\s*$/.test(l))
        .map((l) => l.replace(/\s*\+\s*$/, ""))
        .join("\n");
      const start = text.search(/[[{]/);
      const end = Math.max(text.lastIndexOf("]"), text.lastIndexOf("}"));
      if (start < 0 || end < start) throw new PlanFormatError("no JSON found: expected EXPLAIN (FORMAT JSON) output");
      try {
        value = JSON.parse(text.slice(start, end + 1));
      } catch (err) {
        throw new PlanFormatError(`invalid plan JSON: ${(err as Error).message}`);
      }
    }
  }
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const v = value as Record<string, unknown>;
    if (v.plan_json !== undefined) return parsePlanInput(v.plan_json);
    if (v["QUERY PLAN"] !== undefined) return parsePlanInput(v["QUERY PLAN"]);
  }
  if (Array.isArray(value)) {
    if (value.length === 0) throw new PlanFormatError("empty plan array");
    value = value[0];
    if (value && typeof value === "object" && (value as Record<string, unknown>)["QUERY PLAN"] !== undefined) {
      return parsePlanInput((value as Record<string, unknown>)["QUERY PLAN"]);
    }
  }
  if (!value || typeof value !== "object") throw new PlanFormatError("plan must be a JSON object or array");
  const obj = value as Record<string, unknown>;
  if (obj.Plan && typeof obj.Plan === "object") return obj as ExplainRoot;
  if (typeof obj["Node Type"] === "string") return { Plan: obj as PlanNode };
  throw new PlanFormatError('no "Plan" in the JSON: run EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)');
}

const num = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? v : 0);

export interface BufferCounts {
  hit: number;
  read: number;
  dirtied: number;
  written: number;
  tempRead: number;
  tempWritten: number;
}

function buffersOf(n: PlanNode): BufferCounts {
  return {
    hit: num(n["Shared Hit Blocks"]),
    read: num(n["Shared Read Blocks"]),
    dirtied: num(n["Shared Dirtied Blocks"]),
    written: num(n["Shared Written Blocks"]),
    tempRead: num(n["Temp Read Blocks"]),
    tempWritten: num(n["Temp Written Blocks"]),
  };
}

function minus(a: BufferCounts, b: BufferCounts): BufferCounts {
  const z = (x: number) => Math.max(0, x);
  return {
    hit: z(a.hit - b.hit), read: z(a.read - b.read), dirtied: z(a.dirtied - b.dirtied),
    written: z(a.written - b.written), tempRead: z(a.tempRead - b.tempRead), tempWritten: z(a.tempWritten - b.tempWritten),
  };
}

function sum(list: BufferCounts[]): BufferCounts {
  return list.reduce(
    (acc, b) => ({
      hit: acc.hit + b.hit, read: acc.read + b.read, dirtied: acc.dirtied + b.dirtied,
      written: acc.written + b.written, tempRead: acc.tempRead + b.tempRead, tempWritten: acc.tempWritten + b.tempWritten,
    }),
    { hit: 0, read: 0, dirtied: 0, written: 0, tempRead: 0, tempWritten: 0 }
  );
}

export interface AnalyzedNode {
  node: PlanNode;
  /** A Limit above it may stop it early, so its actual rows are not a misestimate. */
  underLimit: boolean;
  depth: number;
  path: string;
  label: string;
  /** EXPLAIN ANALYZE ran: actual rows and loops are known. */
  analyzed: boolean;
  /** Actual times are known (false for ANALYZE with TIMING OFF). */
  timed: boolean;
  /** Inclusive wall time over all loops, ms. */
  inclusiveMs: number;
  /** Exclusive (self) time, ms. */
  exclusiveMs: number;
  inclusiveBuffers: BufferCounts;
  exclusiveBuffers: BufferCounts;
  estRows: number;
  actualRows: number | null;
  /** 0 = never executed. */
  loops: number;
  /** actual/estimated rows per loop, >1 underestimate; null without ANALYZE or when never executed. */
  misestimate: number | null;
  children: AnalyzedNode[];
}

/**
 * Wall time of a node over all loops: actual total time is per loop in EXPLAIN.
 * Inside a parallel subtree the loops of all `procs` processes add up, so divide by them.
 */
function inclusiveMsOf(n: PlanNode, procs: number): number {
  return (num(n["Actual Total Time"]) * Math.max(1, num(n["Actual Loops"]))) / procs;
}

export function nodeLabel(n: PlanNode): string {
  let label = n["Node Type"] ?? "?";
  // EXPLAIN text names: HashAggregate, GroupAggregate, MixedAggregate, HashSetOp.
  if (label === "Aggregate" && n.Strategy) {
    label = ({ Hashed: "HashAggregate", Sorted: "GroupAggregate", Mixed: "MixedAggregate" } as Record<string, string>)[n.Strategy] ?? label;
  } else if (label === "SetOp" && n.Strategy === "Hashed") {
    label = "HashSetOp";
  }
  if (n["Join Type"] && /Join|Nested Loop/.test(label) && n["Join Type"] !== "Inner") label = `${label} ${n["Join Type"]}`;
  if (n["Index Name"]) label += ` using ${n["Index Name"]}`;
  if (n["Relation Name"]) {
    label += ` on ${n.Schema && n.Schema !== "public" ? `${n.Schema}.` : ""}${n["Relation Name"]}`;
    if (n.Alias && n.Alias !== n["Relation Name"]) label += ` ${n.Alias}`;
  }
  if (n["Subplan Name"]) label = `${n["Subplan Name"]} → ${label}`;
  return label;
}

export function analyzePlan(root: ExplainRoot): AnalyzedNode {
  const isCteSubplan = (n: PlanNode) => n["Parent Relationship"] === "InitPlan" && String(n["Subplan Name"] ?? "").startsWith("CTE ");
  const walk = (n: PlanNode, depth: number, path: string, underLimit: boolean, procs: number, capMs: number): AnalyzedNode => {
    // ANALYZE with TIMING OFF has Actual Rows and Actual Loops but no Actual Total Time.
    const analyzed = typeof n["Actual Loops"] === "number" || typeof n["Actual Total Time"] === "number";
    const timed = typeof n["Actual Total Time"] === "number";
    const loops = analyzed && n["Actual Loops"] === 0 ? 0 : Math.max(1, num(n["Actual Loops"]) || 1);
    const inclusiveMs = timed ? Math.min(capMs, inclusiveMsOf(n, procs)) : 0;
    const gather = n["Node Type"] === "Gather" || n["Node Type"] === "Gather Merge";
    const childProcs = gather ? num(n["Workers Launched"] ?? n["Workers Planned"]) + 1 : procs;
    const childUnderLimit = underLimit || n["Node Type"] === "Limit";
    const children = (n.Plans ?? []).map((c, i) =>
      walk(c, depth + 1, `${path}.${i + 1}`, childUnderLimit, childProcs, timed ? inclusiveMs : capMs));
    // InitPlans run once per their parent's execution but are reported as children;
    // subtracting them is what EXPLAIN text readers do, too. A CTE subplan is the exception:
    // it runs inside the CTE Scan that reads it, so its time and buffers are subtracted there.
    const counted = children.filter((c) => !isCteSubplan(c.node));
    const childMs = counted.reduce((acc, c) => acc + c.inclusiveMs, 0);
    const inclusiveBuffers = buffersOf(n);
    const exclusiveBuffers = minus(inclusiveBuffers, sum(counted.map((c) => c.inclusiveBuffers)));
    const estRows = num(n["Plan Rows"]);
    // A never-executed node has no actual rows: 0 would read as a misestimate.
    const actualRows = analyzed && loops > 0 ? num(n["Actual Rows"]) : null;
    let misestimate: number | null = null;
    if (actualRows !== null) {
      const est = Math.max(1, estRows);
      const act = Math.max(1, actualRows);
      misestimate = act / est;
    }
    return {
      node: n, underLimit, depth, path, label: nodeLabel(n), analyzed, timed,
      inclusiveMs, exclusiveMs: Math.max(0, inclusiveMs - childMs),
      inclusiveBuffers, exclusiveBuffers, estRows, actualRows, loops, misestimate, children,
    };
  };
  const tree = walk(root.Plan, 0, "1", false, 1, Infinity);
  // Each CTE's time and buffers come off its CTE Scans, in plan order, until used up.
  // A CTE is visible only in the query level that defines it: the subtree of the node that holds
  // its InitPlan, minus any deeper node that defines a CTE of the same name.
  const scansOf = (n: AnalyzedNode, cteName: string, top: boolean): AnalyzedNode[] =>
    !top && n.children.some((c) => isCteSubplan(c.node) && c.node["Subplan Name"] === `CTE ${cteName}`)
      ? []
      : [
          ...(n.node["Node Type"] === "CTE Scan" && n.node["CTE Name"] === cteName ? [n] : []),
          ...n.children.flatMap((c) => scansOf(c, cteName, false)),
        ];
  for (const parent of flatten(tree)) for (const cte of parent.children.filter((c) => isCteSubplan(c.node))) {
    const name = String(cte.node["Subplan Name"]).slice("CTE ".length);
    let ms = cte.inclusiveMs;
    let buffers = cte.inclusiveBuffers;
    for (const scan of scansOf(parent, name, true)) {
      const take = Math.min(ms, scan.exclusiveMs);
      scan.exclusiveMs -= take;
      ms -= take;
      const left = minus(scan.exclusiveBuffers, buffers);
      buffers = minus(buffers, scan.exclusiveBuffers);
      scan.exclusiveBuffers = left;
    }
  }
  return tree;
}

function flatten(n: AnalyzedNode): AnalyzedNode[] {
  return [n, ...n.children.flatMap(flatten)];
}

export function formatSize(blocks: number, blockSize = 8192): string {
  const bytes = blocks * blockSize;
  const units = ["bytes", "KiB", "MiB", "GiB", "TiB"];
  let v = bytes;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return i === 0 ? `${v} bytes` : `${v.toFixed(2)} ${units[i]}`;
}

export function formatMs(ms: number): string {
  if (ms >= 60_000) {
    const m = Math.floor(ms / 60_000);
    const s = (ms - m * 60_000) / 1000;
    return `${m}min ${s.toFixed(3)}s`;
  }
  if (ms >= 1000) return `${(ms / 1000).toFixed(3)} s`;
  return `${ms.toFixed(3)} ms`;
}

function fmtInt(n: number): string {
  return Math.round(n).toLocaleString("en-US");
}

function bufferLine(b: BufferCounts): string {
  const parts: string[] = [];
  if (b.hit) parts.push(`hit=${b.hit}`);
  if (b.read) parts.push(`read=${b.read}`);
  if (b.dirtied) parts.push(`dirtied=${b.dirtied}`);
  if (b.written) parts.push(`written=${b.written}`);
  const shared = parts.length ? `shared ${parts.join(" ")}` : "";
  const temp: string[] = [];
  if (b.tempRead) temp.push(`read=${b.tempRead}`);
  if (b.tempWritten) temp.push(`written=${b.tempWritten}`);
  return [shared, temp.length ? `temp ${temp.join(" ")}` : ""].filter(Boolean).join(", ");
}

function misestimateText(f: number | null): string {
  if (f === null) return "";
  if (f >= 1) return f >= 2 ? ` (×${f >= 100 ? fmtInt(f) : f.toFixed(1)} under)` : "";
  const inv = 1 / f;
  return inv >= 2 ? ` (×${inv >= 100 ? fmtInt(inv) : inv.toFixed(1)} over)` : "";
}

export interface PlanSummary {
  analyzed: boolean;
  hasBuffers: boolean;
  planningMs: number | null;
  executionMs: number | null;
  ioReadMs: number | null;
  ioWriteMs: number | null;
  buffers: BufferCounts;
  planningBuffers: { hit: number; read: number } | null;
  topByBuffers: AnalyzedNode[];
  topByTime: AnalyzedNode[];
  warnings: string[];
}

export function summarizePlan(root: ExplainRoot, opts: FormatOptions = {}): { tree: AnalyzedNode; summary: PlanSummary } {
  const tree = analyzePlan(root);
  const all = flatten(tree);
  const top = opts.top ?? 3;
  const factor = opts.misestimateFactor ?? 10;
  const blockSize = opts.blockSize ?? 8192;
  const p = root.Plan;
  const ioRead = typeof p["I/O Read Time"] === "number" ? p["I/O Read Time"] : typeof p["Shared I/O Read Time"] === "number" ? p["Shared I/O Read Time"] : null;
  const ioWrite = typeof p["I/O Write Time"] === "number" ? p["I/O Write Time"] : typeof p["Shared I/O Write Time"] === "number" ? p["Shared I/O Write Time"] : null;
  const total = (b: BufferCounts) => b.hit + b.read + b.dirtied + b.written + b.tempRead + b.tempWritten;
  const topByBuffers = [...all].filter((n) => total(n.exclusiveBuffers) > 0).sort((a, b) => total(b.exclusiveBuffers) - total(a.exclusiveBuffers)).slice(0, top);
  const topByTime = tree.analyzed ? [...all].filter((n) => n.exclusiveMs > 0).sort((a, b) => b.exclusiveMs - a.exclusiveMs).slice(0, top) : [];

  const warnings: string[] = [];
  const hasBuffers = all.some((n) => n.node["Shared Hit Blocks"] !== undefined);
  if (!tree.analyzed) warnings.push("no ANALYZE data: estimates only — run EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)");
  else if (!hasBuffers) warnings.push("no BUFFERS data: add BUFFERS to EXPLAIN — buffer counts are the stable signal, timing is not");
  for (const n of all) {
    const t = n.node["Node Type"];
    const removed = num(n.node["Rows Removed by Filter"]) * n.loops;
    if (t === "Seq Scan" && n.analyzed && removed > 1000 && removed > 10 * (n.actualRows ?? 0) * n.loops) {
      warnings.push(`[${n.path}] ${n.label}: filter removed ${fmtInt(removed)} rows to return ${fmtInt((n.actualRows ?? 0) * n.loops)} — an index on the filter columns may help`);
    }
    if (n.misestimate !== null && !n.underLimit && (n.misestimate >= factor || n.misestimate <= 1 / factor) && Math.max(n.estRows, n.actualRows ?? 0) >= 100) {
      warnings.push(`[${n.path}] ${n.label}: rows estimated ${fmtInt(n.estRows)}, actual ${fmtInt(n.actualRows ?? 0)}${misestimateText(n.misestimate)} — check statistics (ANALYZE, default_statistics_target, extended statistics)`);
    }
    if (n.exclusiveBuffers.tempWritten > 0) {
      warnings.push(`[${n.path}] ${n.label}: spilled ${formatSize(n.exclusiveBuffers.tempWritten, blockSize)} to temp files — work_mem is too small for it`);
    }
    if (t === "Index Only Scan" && num(n.node["Heap Fetches"]) > 0 && num(n.node["Heap Fetches"]) >= Math.max(1, (n.actualRows ?? 0) * n.loops) * 0.1) {
      warnings.push(`[${n.path}] ${n.label}: ${fmtInt(num(n.node["Heap Fetches"]))} heap fetches — the visibility map is stale; VACUUM the table`);
    }
  }
  const planning = root.Planning;
  return {
    tree,
    summary: {
      analyzed: tree.analyzed,
      hasBuffers,
      planningMs: typeof root["Planning Time"] === "number" ? root["Planning Time"] : null,
      executionMs: typeof root["Execution Time"] === "number" ? root["Execution Time"] : null,
      ioReadMs: ioRead,
      ioWriteMs: ioWrite,
      buffers: tree.inclusiveBuffers,
      planningBuffers: planning ? { hit: num(planning["Shared Hit Blocks"]), read: num(planning["Shared Read Blocks"]) } : null,
      topByBuffers,
      topByTime,
      warnings,
    },
  };
}

function detailLines(n: PlanNode): string[] {
  const out: string[] = [];
  for (const key of ["Index Cond", "Recheck Cond", "Hash Cond", "Merge Cond", "Join Filter", "Filter"] as const) {
    if (typeof n[key] === "string") out.push(`${key}: ${n[key]}`);
  }
  if (num(n["Rows Removed by Filter"])) out.push(`Rows Removed by Filter: ${fmtInt(num(n["Rows Removed by Filter"]))}`);
  if (num(n["Rows Removed by Index Recheck"])) out.push(`Rows Removed by Index Recheck: ${fmtInt(num(n["Rows Removed by Index Recheck"]))}`);
  if (n["Heap Fetches"] !== undefined) out.push(`Heap Fetches: ${fmtInt(num(n["Heap Fetches"]))}`);
  if (Array.isArray(n["Sort Key"])) out.push(`Sort Key: ${n["Sort Key"].join(", ")}`);
  if (n["Sort Method"]) out.push(`Sort Method: ${n["Sort Method"]}${n["Sort Space Used"] !== undefined ? `  ${n["Sort Space Type"] ?? "Memory"}: ${n["Sort Space Used"]}kB` : ""}`);
  if (Array.isArray(n["Group Key"])) out.push(`Group Key: ${n["Group Key"].join(", ")}`);
  if (n["Workers Planned"] !== undefined) out.push(`Workers Planned: ${n["Workers Planned"]}${n["Workers Launched"] !== undefined ? `, Launched: ${n["Workers Launched"]}` : ""}`);
  return out;
}

function renderTree(tree: AnalyzedNode, opts: FormatOptions): string[] {
  const lines: string[] = [];
  const blockSize = opts.blockSize ?? 8192;
  const visit = (n: AnalyzedNode) => {
    const indent = n.depth === 0 ? "" : "  ".repeat(n.depth - 1) + "  ";
    const arrow = n.depth === 0 ? "" : "-> ";
    const cost = `(cost=${num(n.node["Startup Cost"]).toFixed(2)}..${num(n.node["Total Cost"]).toFixed(2)} rows=${fmtInt(n.estRows)} width=${num(n.node["Plan Width"])})`;
    const actual = !n.analyzed
      ? ""
      : n.loops === 0
        ? " (never executed)"
        : n.timed
          ? ` (actual time=${num(n.node["Actual Startup Time"]).toFixed(3)}..${num(n.node["Actual Total Time"]).toFixed(3)} rows=${fmtInt(n.actualRows ?? 0)} loops=${n.loops})`
          : ` (actual rows=${fmtInt(n.actualRows ?? 0)} loops=${n.loops})`;
    lines.push(`${indent}${arrow}[${n.path}] ${n.label}  ${cost}${actual}`);
    const sub = indent + (n.depth === 0 ? "  " : "     ");
    const buf = bufferLine(n.inclusiveBuffers);
    if (buf) {
      const total = n.inclusiveBuffers.hit + n.inclusiveBuffers.read;
      const excl = bufferLine(n.exclusiveBuffers);
      lines.push(`${sub}Buffers: ${buf} (~${formatSize(total, blockSize)})${excl && excl !== buf ? `; self: ${excl}` : ""}`);
    }
    if (n.timed && n.loops > 0) {
      lines.push(`${sub}Time: ${formatMs(n.inclusiveMs)} inclusive, ${formatMs(n.exclusiveMs)} exclusive; rows: est ${fmtInt(n.estRows)} → actual ${fmtInt(n.actualRows ?? 0)}${misestimateText(n.misestimate)} × ${n.loops} loop${n.loops === 1 ? "" : "s"}`);
    }
    for (const d of detailLines(n.node)) lines.push(`${sub}${d}`);
    n.children.forEach(visit);
  };
  visit(tree);
  return lines;
}

/** Render a plan as Joe prints it: buffers-first summary, timing, hot spots, the tree, warnings. */
export function formatPlan(input: string | unknown, opts: FormatOptions = {}): string {
  const root = parsePlanInput(input);
  const blockSize = opts.blockSize ?? 8192;
  const { tree, summary } = summarizePlan(root, opts);
  const b = summary.buffers;
  const lines: string[] = [];

  if (!summary.hasBuffers) {
    lines.push("Shared buffers: N/A (no BUFFERS data)");
  } else {
    lines.push("Shared buffers:");
    lines.push(`  - hits: ${fmtInt(b.hit)} (~${formatSize(b.hit, blockSize)}) from the buffer pool`);
    lines.push(`  - reads: ${fmtInt(b.read)} (~${formatSize(b.read, blockSize)}) from the OS file cache, including disk I/O`);
    lines.push(`  - dirtied: ${fmtInt(b.dirtied)}${b.dirtied ? ` (~${formatSize(b.dirtied, blockSize)})` : ""}`);
    lines.push(`  - writes: ${fmtInt(b.written)}${b.written ? ` (~${formatSize(b.written, blockSize)})` : ""}${b.written ? " ⚠ the query wrote pages itself — the bgwriter/checkpointer is behind" : ""}`);
  }
  if (b.tempRead || b.tempWritten) {
    lines.push(`Temp buffers: read ${fmtInt(b.tempRead)} (~${formatSize(b.tempRead, blockSize)}), written ${fmtInt(b.tempWritten)} (~${formatSize(b.tempWritten, blockSize)})`);
  }
  if (summary.planningBuffers && (summary.planningBuffers.hit || summary.planningBuffers.read)) {
    lines.push(`Planning buffers: hit=${summary.planningBuffers.hit} read=${summary.planningBuffers.read}`);
  }
  lines.push("");

  if (summary.analyzed) {
    const totalMs = (summary.planningMs ?? 0) + (summary.executionMs ?? 0);
    lines.push(`Time: ${formatMs(totalMs)}`);
    lines.push(`  - planning: ${summary.planningMs === null ? "N/A" : formatMs(summary.planningMs)}`);
    lines.push(`  - execution: ${summary.executionMs === null ? "N/A" : formatMs(summary.executionMs)}`);
    lines.push(`    - I/O read: ${summary.ioReadMs === null ? "N/A" : formatMs(summary.ioReadMs)}`);
    lines.push(`    - I/O write: ${summary.ioWriteMs === null ? "N/A" : formatMs(summary.ioWriteMs)}`);
  } else {
    lines.push(`Time: N/A (no ANALYZE); estimated total cost ${num(root.Plan["Total Cost"]).toFixed(2)}${summary.planningMs !== null ? `, planning ${formatMs(summary.planningMs)}` : ""}`);
  }
  lines.push("");

  if (summary.topByBuffers.length > 0) {
    lines.push("Top nodes by buffers (self):");
    for (const n of summary.topByBuffers) {
      const e = n.exclusiveBuffers;
      lines.push(`  - [${n.path}] ${n.label}: ${fmtInt(e.hit + e.read)} (~${formatSize(e.hit + e.read, blockSize)})${bufferLine(e) ? ` — ${bufferLine(e)}` : ""}`);
    }
  }
  if (summary.topByTime.length > 0) {
    lines.push("Top nodes by time (self):");
    const execMs = summary.executionMs ?? tree.inclusiveMs;
    for (const n of summary.topByTime) {
      const pct = execMs > 0 ? ` (${((n.exclusiveMs / execMs) * 100).toFixed(1)}%)` : "";
      lines.push(`  - [${n.path}] ${n.label}: ${formatMs(n.exclusiveMs)}${pct}`);
    }
  }
  if (summary.topByBuffers.length > 0 || summary.topByTime.length > 0) lines.push("");

  lines.push("Plan:");
  lines.push(...renderTree(tree, opts));

  if (root.Triggers && root.Triggers.length > 0) {
    lines.push("");
    for (const t of root.Triggers) {
      lines.push(`Trigger ${t["Trigger Name"] ?? "?"}${t.Relation ? ` on ${t.Relation}` : ""}: time=${num(t.Time).toFixed(3)} calls=${num(t.Calls)}`);
    }
  }
  if (root.JIT) {
    lines.push(`JIT: functions=${num(root.JIT.Functions)}, total ${formatMs(num(root.JIT.Timing?.Total))}`);
  }
  if (summary.warnings.length > 0) {
    lines.push("");
    lines.push("Recommendations:");
    for (const w of summary.warnings) lines.push(`  ⚑ ${w}`);
  }
  return lines.join("\n");
}
