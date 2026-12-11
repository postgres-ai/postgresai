import {
  analyzePlan,
  formatForLLM,
  isLikelyExplainPlan,
  jsonToText,
  parsePlan,
  type Diagnostic,
  type FormatForLLMOptions,
  type NodeTypeSummary,
  type PlanAnalysis,
  type RelationSummary,
} from "../vendor/pgprism/pgprism.mjs";

export type { Diagnostic, FormatForLLMOptions, NodeTypeSummary, RelationSummary };

export interface PlanInsightsSummary {
  format: "json" | "text";
  is_analyze: boolean;
  execution_time_ms: number | null;
  planning_time_ms: number | null;
  cpu_ms: number | null;
  io_ms: number | null;
  buffer_hit_percent: number | null;
  total_buffer_blocks: number;
  query_id: string | null;
  diagnostics: Diagnostic[];
  hot_path_ids: string[];
  by_relation: RelationSummary[];
  by_node_type: NodeTypeSummary[];
}

export type DetectedExplainPlanKind =
  | "execution_json"
  | "execution_text"
  | "plan_json"
  | "plan_text"
  | "invalid_json";

export interface DetectedExplainPlan {
  kind: DetectedExplainPlanKind;
  plan_execution_json?: string;
  plan_execution_text?: string;
  plan_json?: string;
  plan_text?: string;
  error?: string;
}

function formatDurationMs(ms: number): string {
  if (ms >= 10_000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms >= 100) return `${ms.toFixed(1)} ms`;
  if (ms >= 1) return `${ms.toFixed(2)} ms`;
  return `${ms.toFixed(3)} ms`;
}

/**
 * Run pgprism analysis on a PostgreSQL EXPLAIN / EXPLAIN ANALYZE plan (JSON string,
 * parsed EXPLAIN JSON object/array, or text EXPLAIN output) and return a flat,
 * JSON-serializable summary.
 */
export function analyzeExplainPlan(input: string | unknown): PlanInsightsSummary {
  const analysis: PlanAnalysis = analyzePlan(input);
  const { parsed } = analysis;
  const executionTimeMs =
    parsed.executionTimeMs !== undefined
      ? parsed.executionTimeMs
      : parsed.hasTiming
        ? parsed.effectiveTotalTimeMs
        : null;

  return {
    format: parsed.sourceFormat,
    is_analyze: parsed.isAnalyze,
    execution_time_ms: executionTimeMs,
    planning_time_ms: parsed.planningTimeMs ?? null,
    cpu_ms: parsed.hasTiming ? analysis.exclusiveCpuMs : null,
    io_ms: parsed.hasTiming ? analysis.exclusiveIoMs : null,
    buffer_hit_percent: analysis.bufferHitPercent,
    total_buffer_blocks: analysis.totalBufferBlocks,
    query_id: parsed.queryIdentifier ?? null,
    diagnostics: analysis.diagnostics,
    hot_path_ids: Array.from(parsed.hotPathIds),
    by_relation: analysis.byRelation,
    by_node_type: analysis.byNodeType,
  };
}

/**
 * Format an already-computed {@link PlanInsightsSummary} into concise, human-readable text.
 */
export function formatPlanInsightsSummaryText(summary: PlanInsightsSummary): string {
  const headerParts: string[] = [
    `EXPLAIN${summary.is_analyze ? " ANALYZE" : " (estimate-only)"}`,
    summary.format.toUpperCase(),
  ];
  if (summary.execution_time_ms !== null) {
    headerParts.push(`exec ${formatDurationMs(summary.execution_time_ms)}`);
  }
  if (summary.planning_time_ms !== null) {
    headerParts.push(`plan ${formatDurationMs(summary.planning_time_ms)}`);
  }
  if (summary.cpu_ms !== null && summary.io_ms !== null && summary.io_ms > 0) {
    headerParts.push(`CPU ${formatDurationMs(summary.cpu_ms)} / I/O ${formatDurationMs(summary.io_ms)}`);
  }
  if (summary.total_buffer_blocks > 0 || summary.buffer_hit_percent !== null) {
    const hit = summary.buffer_hit_percent !== null ? ` (${summary.buffer_hit_percent.toFixed(1)}% hit)` : "";
    headerParts.push(`buffers ${summary.total_buffer_blocks.toLocaleString("en-US")} blocks${hit}`);
  }
  if (summary.query_id) {
    headerParts.push(`queryid ${summary.query_id}`);
  }

  const lines: string[] = [headerParts.join(" · ")];

  if (summary.diagnostics.length === 0) {
    lines.push("Findings: none");
  } else {
    lines.push(`Findings (${summary.diagnostics.length}):`);
    for (const diag of summary.diagnostics) {
      lines.push(`- [${diag.severity.toUpperCase()}] ${diag.title} (${diag.nodeTitle}) — ${diag.detail}`);
    }
  }

  if (summary.by_relation.length > 0) {
    lines.push("Top relations:");
    for (const rel of summary.by_relation.slice(0, 5)) {
      if (summary.is_analyze && rel.exclusiveTimeMs > 0) {
        const blocks = rel.exclusiveBufferBlocks > 0 ? `, ${rel.exclusiveBufferBlocks} blocks` : "";
        lines.push(`- ${rel.name} (${rel.kind}): ${formatDurationMs(rel.exclusiveTimeMs)} (${rel.pctTime.toFixed(1)}%)${blocks}`);
      } else {
        const blocks = rel.exclusiveBufferBlocks > 0 ? `, ${rel.exclusiveBufferBlocks} blocks` : "";
        lines.push(`- ${rel.name} (${rel.kind}): ${rel.nodeCount} node${rel.nodeCount === 1 ? "" : "s"}${blocks}`);
      }
    }
  }

  return lines.join("\n");
}

/**
 * Analyze a plan input and format human-readable pgprism findings + stats.
 */
export function formatPlanInsightsText(input: string | unknown): string {
  return formatPlanInsightsSummaryText(analyzeExplainPlan(input));
}

/**
 * Format a plan input as compact LLM-friendly Markdown via pgprism.
 */
export function formatPlanForLLM(input: string | unknown, options?: FormatForLLMOptions): string {
  return formatForLLM(input, options);
}

/**
 * Auto-detect raw plan input as EXPLAIN ANALYZE vs estimate-only and JSON vs text.
 * For valid JSON plans, also populates the matching text representation via `jsonToText`.
 */
export function detectExplainPlan(raw: string): DetectedExplainPlan {
  const trimmed = String(raw ?? "").trim();
  if (!trimmed) {
    return { kind: "invalid_json", error: "Plan input is empty" };
  }

  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      JSON.parse(trimmed);
    } catch (err) {
      return {
        kind: "invalid_json",
        error: err instanceof Error ? err.message : String(err),
      };
    }

    try {
      const parsed = parsePlan(trimmed);
      const text = jsonToText(trimmed);
      if (parsed.isAnalyze) {
        return {
          kind: "execution_json",
          plan_execution_json: trimmed,
          plan_execution_text: text,
        };
      }
      return {
        kind: "plan_json",
        plan_json: trimmed,
        plan_text: text,
      };
    } catch (err) {
      return {
        kind: "invalid_json",
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  try {
    const parsed = parsePlan(trimmed);
    if (!parsed.hasCosts && !parsed.isAnalyze && !isLikelyExplainPlan(trimmed)) {
      const message = "Input does not look like a valid PostgreSQL EXPLAIN plan";
      if (/actual\s+time=|Execution Time:/i.test(trimmed)) {
        return { kind: "execution_text", plan_execution_text: trimmed, error: message };
      }
      return { kind: "plan_text", plan_text: trimmed, error: message };
    }
    if (parsed.sourceFormat === "json" && parsed.rawJsonString) {
      const cleanJson = parsed.rawJsonString;
      const text = jsonToText(cleanJson);
      if (parsed.isAnalyze) {
        return {
          kind: "execution_json",
          plan_execution_json: cleanJson,
          plan_execution_text: text,
        };
      }
      return {
        kind: "plan_json",
        plan_json: cleanJson,
        plan_text: text,
      };
    }
    if (parsed.isAnalyze) {
      return { kind: "execution_text", plan_execution_text: trimmed };
    }
    return { kind: "plan_text", plan_text: trimmed };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    if (/actual\s+time=|Execution Time:/i.test(trimmed)) {
      return { kind: "execution_text", plan_execution_text: trimmed, error: message };
    }
    return { kind: "plan_text", plan_text: trimmed, error: message };
  }
}
