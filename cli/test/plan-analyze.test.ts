import { describe, test, expect } from "bun:test";
import {
  analyzeExplainPlan,
  detectExplainPlan,
  formatPlanForLLM,
  formatPlanInsightsText,
} from "../lib/plan-analysis";

const ANALYZE_JSON = JSON.stringify([
  {
    Plan: {
      "Node Type": "Sort",
      "Parallel Aware": false,
      "Async Capable": false,
      "Startup Cost": 1200.5,
      "Total Cost": 1350.75,
      "Plan Rows": 10,
      "Plan Width": 64,
      "Actual Startup Time": 40.1,
      "Actual Total Time": 52.4,
      "Actual Rows": 5000,
      "Actual Loops": 1,
      "Sort Key": ["created_at DESC"],
      "Sort Method": "external merge",
      "Sort Space Used": 2048,
      "Sort Space Type": "Disk",
      "Shared Hit Blocks": 900,
      "Shared Read Blocks": 100,
      "Shared I/O Read Time": 12.4,
      Plans: [
        {
          "Node Type": "Seq Scan",
          "Parent Relationship": "Outer",
          "Parallel Aware": false,
          "Async Capable": false,
          "Relation Name": "orders",
          "Alias": "orders",
          "Startup Cost": 0.0,
          "Total Cost": 900.0,
          "Plan Rows": 10,
          "Plan Width": 64,
          "Actual Startup Time": 0.05,
          "Actual Total Time": 32.0,
          "Actual Rows": 5000,
          "Actual Loops": 1,
          "Filter": "(status = 'pending'::text)",
          "Rows Removed by Filter": 45000,
          "Shared Hit Blocks": 900,
          "Shared Read Blocks": 100,
          "Shared I/O Read Time": 12.4,
        },
      ],
    },
    "Planning Time": 0.45,
    "Execution Time": 53.2,
    "Query Identifier": "__QID__",
  },
]).replace('"__QID__"', "7712349901234567890");

const ESTIMATE_JSON = JSON.stringify([
  {
    Plan: {
      "Node Type": "Seq Scan",
      "Relation Name": "users",
      "Startup Cost": 0.0,
      "Total Cost": 125.0,
      "Plan Rows": 500,
      "Plan Width": 48,
    },
  },
]);

const ANALYZE_TEXT = [
  "Sort  (cost=1200.50..1350.75 rows=10 width=64) (actual time=40.100..52.400 rows=5000 loops=1)",
  "  Sort Key: created_at DESC",
  "  Sort Method: external merge  Disk: 2048kB",
  "  ->  Seq Scan on orders  (cost=0.00..900.00 rows=10 width=64) (actual time=0.050..32.000 rows=5000 loops=1)",
  "        Filter: (status = 'pending'::text)",
  "        Rows Removed by Filter: 45000",
  "Planning Time: 0.450 ms",
  "Execution Time: 53.200 ms",
].join("\n");

const ESTIMATE_TEXT = [
  "Index Scan using users_pkey on users  (cost=0.29..8.31 rows=1 width=64)",
  "  Index Cond: (id = 42)",
].join("\n");

const PARALLEL_TEXT = [
  "Gather  (cost=1000.00..15000.00 rows=1000 width=8) (actual time=0.500..100.000 rows=1000 loops=1)",
  "  Workers Planned: 2",
  "  Workers Launched: 2",
  "  ->  Parallel Seq Scan on events  (cost=0.00..13900.00 rows=417 width=8) (actual time=0.100..80.000 rows=333 loops=3)",
  "        Buffers: shared hit=300",
  "Execution Time: 100.500 ms",
].join("\n");

describe("analyzeExplainPlan", () => {
  test("computes timing, CPU/I/O split, buffer hit ratio, diagnostics, hot path, and lossless query_id from ANALYZE JSON", () => {
    const summary = analyzeExplainPlan(ANALYZE_JSON);

    expect(summary.format).toBe("json");
    expect(summary.is_analyze).toBe(true);
    expect(summary.execution_time_ms).toBe(53.2);
    expect(summary.planning_time_ms).toBe(0.45);
    expect(summary.io_ms).toBeCloseTo(12.4, 3);
    expect(summary.cpu_ms).toBeCloseTo(53.2 - 12.4, 3);
    expect(summary.total_buffer_blocks).toBe(1000);
    expect(summary.buffer_hit_percent).toBeCloseTo(90, 1);
    expect(summary.query_id).toBe("7712349901234567890");
    expect(summary.hot_path_ids.length).toBeGreaterThan(0);
    expect(summary.by_relation[0]?.name).toBe("orders");
    expect(summary.by_node_type.length).toBeGreaterThanOrEqual(2);

    const codes = summary.diagnostics.map((d) => d.code);
    expect(codes).toContain("disk-spill");
    expect(codes).toContain("row-misestimate");
    expect(codes).toContain("filter-discard");

    // Result must be clean JSON with no Set/Map/Infinity.
    expect(() => JSON.stringify(summary)).not.toThrow();
  });

  test("handles estimate-only JSON cleanly with null timing/buffers", () => {
    const summary = analyzeExplainPlan(ESTIMATE_JSON);
    expect(summary.format).toBe("json");
    expect(summary.is_analyze).toBe(false);
    expect(summary.execution_time_ms).toBeNull();
    expect(summary.planning_time_ms).toBeNull();
    expect(summary.cpu_ms).toBeNull();
    expect(summary.io_ms).toBeNull();
    expect(summary.buffer_hit_percent).toBeNull();
    expect(summary.total_buffer_blocks).toBe(0);
    expect(summary.by_relation[0]?.name).toBe("users");
  });

  test("handles text EXPLAIN ANALYZE including no-buffers diagnostic", () => {
    const summary = analyzeExplainPlan(ANALYZE_TEXT);
    expect(summary.format).toBe("text");
    expect(summary.is_analyze).toBe(true);
    expect(summary.execution_time_ms).toBe(53.2);
    const codes = summary.diagnostics.map((d) => d.code);
    expect(codes).toContain("disk-spill");
    expect(codes).toContain("row-misestimate");
    expect(codes).toContain("filter-discard");
    expect(codes).toContain("no-buffers");
  });

  test("falls back to effectiveTotalTimeMs when timed EXPLAIN ANALYZE plan omits Execution Time footer", () => {
    const TIMED_NO_FOOTER = [
      "Seq Scan on users  (cost=0.00..25.00 rows=500 width=32) (actual time=0.020..12.345 rows=500 loops=1)",
      "  Filter: (active IS TRUE)",
    ].join("\n");
    const summary = analyzeExplainPlan(TIMED_NO_FOOTER);
    expect(summary.format).toBe("text");
    expect(summary.is_analyze).toBe(true);
    expect(summary.execution_time_ms).toBeCloseTo(12.345, 3);
    expect(summary.planning_time_ms).toBeNull();
    expect(summary.cpu_ms).toBeCloseTo(12.345, 3);
    expect(summary.io_ms).toBe(0);
  });

  test("computes accurate parallel worker timing (no loops*time overcount)", () => {
    const summary = analyzeExplainPlan(PARALLEL_TEXT);
    expect(summary.is_analyze).toBe(true);
    expect(summary.execution_time_ms).toBe(100.5);
    const gather = summary.by_node_type.find((n) => n.nodeType === "Gather");
    const scan = summary.by_node_type.find((n) => n.nodeType === "Seq Scan");
    expect(scan?.exclusiveTimeMs).toBeCloseTo(80, 1);
    expect(gather?.exclusiveTimeMs).toBeCloseTo(20, 1);
  });
});

describe("detectExplainPlan", () => {
  test("detects execution_json and renders plan_execution_text via jsonToText", () => {
    const detected = detectExplainPlan(ANALYZE_JSON);
    expect(detected.kind).toBe("execution_json");
    expect(detected.plan_execution_json).toBeDefined();
    expect(detected.plan_execution_text).toContain("Seq Scan on orders");
    expect(detected.plan_execution_text).toContain("Execution Time: 53.200 ms");
    expect(detected.plan_json).toBeUndefined();
    expect(detected.plan_text).toBeUndefined();
  });

  test("detects estimate-only plan_json and renders plan_text via jsonToText", () => {
    const detected = detectExplainPlan(ESTIMATE_JSON);
    expect(detected.kind).toBe("plan_json");
    expect(detected.plan_json).toBe(ESTIMATE_JSON);
    expect(detected.plan_text).toContain("Seq Scan on users");
    expect(detected.plan_execution_json).toBeUndefined();
  });

  test("detects execution_text", () => {
    const detected = detectExplainPlan(ANALYZE_TEXT);
    expect(detected.kind).toBe("execution_text");
    expect(detected.plan_execution_text).toBe(ANALYZE_TEXT);
    expect(detected.error).toBeUndefined();
  });

  test("detects estimate-only plan_text", () => {
    const detected = detectExplainPlan(ESTIMATE_TEXT);
    expect(detected.kind).toBe("plan_text");
    expect(detected.plan_text).toBe(ESTIMATE_TEXT);
    expect(detected.error).toBeUndefined();
  });

  test("returns invalid_json with error on malformed or non-EXPLAIN JSON", () => {
    const malformed = detectExplainPlan("{not valid json");
    expect(malformed.kind).toBe("invalid_json");
    expect(malformed.error).toBeDefined();

    const nonPlan = detectExplainPlan('{"foo": "bar"}');
    expect(nonPlan.kind).toBe("invalid_json");
    expect(nonPlan.error).toContain("Plan");
  });

  test("sets error on non-plan plain text and unparseable psql-framed inputs", () => {
    const plain = detectExplainPlan("hello world");
    expect(plain.error).toBeDefined();

    const bordered = detectExplainPlan("+---+\n| QUERY PLAN |\n+---+\n| hello |\n+---+");
    expect(bordered.error).toBeDefined();

    const wrappedJson = detectExplainPlan(" QUERY PLAN\n-----\n [ +\n  {\"Plan\": {}}\n ]\n(1 row)");
    expect(wrappedJson.error).toBeDefined();
  });
});

describe("formatPlanInsightsText and formatPlanForLLM", () => {
  test("formatPlanInsightsText includes timing, buffers, and findings", () => {
    const text = formatPlanInsightsText(ANALYZE_JSON);
    expect(text).toContain("EXPLAIN ANALYZE");
    expect(text).toContain("Findings (");
    expect(text).toContain("Spilled to temporary disk");
    expect(text).toContain("Top relations:");
    expect(text).toContain("orders");
  });

  test("formatPlanForLLM renders Markdown summary with findings and plan block", () => {
    const md = formatPlanForLLM(ANALYZE_TEXT);
    expect(md).toContain("# PostgreSQL execution plan summary");
    expect(md).toContain("## Findings");
    expect(md).toContain("## Execution plan");
  });
});
