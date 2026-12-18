import { describe, test, expect, mock, beforeEach, afterEach, spyOn } from "bun:test";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { CallToolRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { createMcpServer, handleToolCall, type McpToolRequest } from "../lib/mcp-server";
import * as config from "../lib/config";
import { GLOBAL_TOKEN_PREFIX } from "../lib/config";
import { GIB, TIB } from "../lib/cliffs";

const originalFetch = globalThis.fetch;
const originalEnv = { ...process.env };

const GLOBAL_TOKEN = `${GLOBAL_TOKEN_PREFIX}${"a".repeat(43)}`;
const LEGACY_TOKEN = Buffer.from(
  Buffer.from("5225.abcdefghijklmnopqrstuvwx").toString("base64"),
).toString("base64");
const INSTANCE_ID = "00000000-0000-4000-8000-000000000001";

const LEGACY_CFG = {
  apiKey: LEGACY_TOKEN,
  baseUrl: "https://api.test.local",
  storageBaseUrl: null,
  orgId: 5225,
  defaultProject: null,
  projectName: null,
};

const GLOBAL_CFG = {
  apiKey: GLOBAL_TOKEN,
  baseUrl: "https://api.test.local",
  storageBaseUrl: null,
  orgId: null,
  defaultProject: null,
  projectName: null,
};

function createRequest(name: string, args?: Record<string, unknown>): McpToolRequest {
  return {
    params: {
      name,
      arguments: args,
    },
  };
}

function getResponseText(response: { content: Array<{ text: string }> }): string {
  return response.content[0]?.text || "";
}

interface CapturedCall {
  url: string;
  body: Record<string, unknown> | null;
  headers: Record<string, string>;
}

interface MockV4Options {
  sqlResponder?: (query: string) => {
    status?: string;
    result?: unknown;
    error?: string | null;
  };
  promResponder?: (body: Record<string, unknown>) => {
    status?: string;
    result?: unknown;
    error?: string | null;
  };
}

function installMockMonitoringFetch(opts?: MockV4Options): CapturedCall[] {
  const calls: CapturedCall[] = [];
  const jobs = new Map<string, Record<string, unknown>>();
  let jobSeq = 0;
  const nowMs = Date.now();
  const dayMs = 86_400_000;

  globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
    const urlStr = String(url);
    const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : null;
    const headers = (init?.headers ?? {}) as Record<string, string>;
    calls.push({ url: urlStr, body, headers });

    if (urlStr.includes("/rpc/projects_list")) {
      return Response.json([
        {
          project_id: 1,
          alias: "prod-main",
          name: "prod-main",
          monitoring_instance_ids: [INSTANCE_ID],
        },
      ]);
    }

    if (urlStr.includes("/rpc/instance_query_enqueue")) {
      const jobId = `job-${++jobSeq}`;
      jobs.set(jobId, body ?? {});
      return Response.json({ job_id: jobId, first_answer_estimate_s: 1 });
    }

    if (urlStr.includes("/rpc/instance_query_result")) {
      const jobId = String(body?.p_job_id ?? "");
      const job = jobs.get(jobId) ?? {};
      const kind = String(job.p_kind ?? "");
      const query = String(job.p_query ?? "");

      if (kind === "sql") {
        if (query === "SELECT 1 AS ok") {
          return Response.json({
            status: "done",
            outcome: "ok",
            result: { columns: ["ok"], rows: [[1]], truncated: false },
            error: null,
            failure_class: null,
            started_at: null,
            finished_at: null,
          });
        }

        if (opts?.sqlResponder) {
          const custom = opts.sqlResponder(query);
          return Response.json({
            status: custom.status ?? "done",
            outcome: custom.status === "failed" ? "error" : "ok",
            result: custom.result ?? null,
            error: custom.error ?? null,
            failure_class: null,
            started_at: null,
            finished_at: null,
          });
        }

        const rows: unknown[][] = [];
        if (query.includes("'db_size'")) {
          for (let i = 0; i < 20; i++) {
            rows.push(["db_size", nowMs - (19 - i) * dayMs, 46 * TIB + i * 100 * GIB]);
          }
        }
        if (query.includes("'mx_members'")) {
          rows.push(["mx_members", nowMs, 4.5 * GIB]);
        }
        if (query.includes("'set_num||'")) {
          rows.push(["set_num||server_version_num||rds-node-1", nowMs, 170006]);
          rows.push(["set_num||max_connections||rds-node-1", nowMs, 500]);
          rows.push(["set_num||max_locks_per_transaction||rds-node-1", nowMs, 64]);
        }
        if (query.includes("'host_disk_size'")) {
          rows.push(["host_disk_size", nowMs, 64 * TIB]);
        }
        if (query.includes("'table_bloat'")) {
          rows.push(["table_bloat", nowMs, 4 * TIB]);
        }
        if (query.includes("'max_idx_per_table'")) {
          rows.push(["max_idx_per_table", nowMs, 20]);
        }
        if (query.includes("'invalid_idx_cnt'")) {
          rows.push(["invalid_idx_cnt", nowMs, 2]);
        }

        return Response.json({
          status: "done",
          outcome: "ok",
          result: { columns: ["id", "t", "value"], rows, truncated: false },
          error: null,
          failure_class: null,
          started_at: null,
          finished_at: null,
        });
      }

      if (kind === "promql_instant" || kind === "promql_range") {
        if (opts?.promResponder) {
          const custom = opts.promResponder(job);
          return Response.json({
            status: custom.status ?? "done",
            outcome: custom.status === "failed" ? "error" : "ok",
            result: custom.result ?? null,
            error: custom.error ?? null,
            failure_class: null,
            started_at: null,
            finished_at: null,
          });
        }
        const payload =
          kind === "promql_range"
            ? {
                resultType: "matrix",
                result: [{ metric: {}, values: [[Math.floor(nowMs / 1000), "42"]] }],
              }
            : {
                resultType: "vector",
                result: [{ metric: {}, value: [Math.floor(nowMs / 1000), "42"] }],
              };
        return Response.json({
          status: "done",
          outcome: "ok",
          result: payload,
          error: null,
          failure_class: null,
          started_at: null,
          finished_at: null,
        });
      }

      return Response.json({
        status: "failed",
        outcome: "error",
        result: null,
        error: `unexpected kind: ${kind}`,
        failure_class: null,
        started_at: null,
        finished_at: null,
      });
    }

    return new Response("not found", { status: 404 });
  }) as unknown as typeof fetch;

  return calls;
}

describe("Cliffs & Walls MCP handlers", () => {
  beforeEach(() => {
    delete process.env.PGAI_API_KEY;
    delete process.env.PGAI_ORG;
    delete process.env.PGAI_ORG_ID;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    process.env = { ...originalEnv };
  });

  describe("list_walls_and_cliffs", () => {
    test("returns active walls and cliffs on happy path and excludes SAFE/UNKNOWN by default", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      installMockMonitoringFetch();
      try {
        const res = await handleToolCall(
          createRequest("list_walls_and_cliffs", {
            instance_id: INSTANCE_ID,
            platform: "aws_rds",
            history_days: 30,
          }),
        );

        expect(res.isError).toBeUndefined();
        const parsed = JSON.parse(getResponseText(res));
        expect(parsed.schema_version).toBe("cliffs-and-walls/v1");
        expect(parsed.target.pg_major).toBe(17);
        expect(parsed.target.platform).toBe("aws_rds");
        expect(parsed.items.length).toBeGreaterThan(0);
        expect(parsed.items.every((i: { status: string }) => i.status !== "safe" && i.status !== "unknown")).toBe(true);
        const ids = parsed.items.map((i: { id: string }) => i.id);
        expect(ids).toContain("W1_total_storage");
        expect(ids).toContain("W5_multixact_members");
        expect(ids).toContain("C1_lockmanager_fastpath");
        expect(ids).toContain("C14_invalid_indexes_hot");

        const w1 = parsed.items.find((i: { id: string }) => i.id === "W1_total_storage");
        expect(w1.forecast.metric_class).toBe("cumulative_wall");
        expect(typeof w1.forecast.horizon_cap_days).toBe("number");
        expect(typeof w1.forecast.calendar_capped).toBe("boolean");
        expect(typeof w1.forecast.wide_cone_suppressed).toBe("boolean");
        expect(typeof w1.forecast.p10_suppressed).toBe("boolean");
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("exposes v3 C10/C11 evidence and Smart Forecast fields in MCP JSON schema", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const nowMs = Date.now();
      installMockMonitoringFetch({
        sqlResponder: (q) => {
          const rows: unknown[][] = [];
          if (q.includes("'set_num||'")) {
            rows.push(["set_num||server_version_num||synth-node-2", nowMs, 170006]);
          }
          if (q.includes("'set_norm||'")) {
            rows.push(["set_norm||lock_timeout", nowMs, 2.5]);
            rows.push(["set_norm||deadlock_timeout", nowMs, 1.0]);
          }
          if (q.includes("pgai_samples('pgwatch_lock_waits_blocked_ms'")) {
            rows.push(["ddl_blocked_max_7d_ms", nowMs, 63_720_000]);
            rows.push(["ddl_blocked_5m_AccessExclusiveLock", nowMs, 63_720_000]);
          }
          return { result: { columns: ["id", "t", "value"], rows, truncated: false } };
        },
      });
      try {
        const res = await handleToolCall(
          createRequest("inspect_wall_or_cliff", {
            instance_id: INSTANCE_ID,
            item_id: "C11",
          }),
        );
        expect(res.isError).toBeUndefined();
        const c11 = JSON.parse(getResponseText(res));
        expect(c11.id).toBe("C11_lock_timeout_pileup");
        expect(c11.status).toBe("firing");
        expect(c11.summary).toContain("17.7h");
        expect(c11.evidence.autovacuum_ddl_blocked_active_ms).toBe(63_720_000);
        expect(c11.evidence.autovacuum_ddl_blocked_active_mode).toBe("AccessExclusiveLock");
        expect(c11.evidence.autovacuum_ddl_blocked_max_7d_ms).toBe(63_720_000);
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("returns all 25 catalog items when include_safe is true and forwards org header with global token", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(GLOBAL_CFG);
      const calls = installMockMonitoringFetch();
      try {
        const res = await handleToolCall(
          createRequest("list_walls_and_cliffs", {
            org_id: 777,
            instance_id: INSTANCE_ID,
            include_safe: true,
          }),
        );

        expect(res.isError).toBeUndefined();
        const parsed = JSON.parse(getResponseText(res));
        expect(parsed.items).toHaveLength(25);
        expect(calls.length).toBeGreaterThan(0);
        expect(calls.every((c) => c.headers["x-pgai-org-id"] === "777")).toBe(true);
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects global token when org_id is missing without calling fetch", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(GLOBAL_CFG);
      const calls = installMockMonitoringFetch();
      try {
        const res = await handleToolCall(
          createRequest("list_walls_and_cliffs", { instance_id: INSTANCE_ID }),
        );
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toContain("org_id is required");
        expect(getResponseText(res)).toContain("orgs_list");
        expect(calls).toHaveLength(0);
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects missing project and instance_id", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      try {
        const res = await handleToolCall(createRequest("list_walls_and_cliffs", {}));
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toBe("Either project or instance_id is required");
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects invalid platform value", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const calls = installMockMonitoringFetch();
      try {
        const res = await handleToolCall(
          createRequest("list_walls_and_cliffs", {
            instance_id: INSTANCE_ID,
            platform: "oracle_cloud",
          }),
        );
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toContain("Invalid platform 'oracle_cloud'");
        expect(calls).toHaveLength(0);
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("forwards extra.signal across all 4 monitoring/cliffs tools and via registered CallToolRequestSchema handler", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const calls = installMockMonitoringFetch();
      const ac = new AbortController();
      ac.abort(new Error("mcp client cancelled"));
      try {
        const requests: McpToolRequest[] = [
          createRequest("list_walls_and_cliffs", { instance_id: INSTANCE_ID }),
          createRequest("inspect_wall_or_cliff", { instance_id: INSTANCE_ID, item_id: "W1_total_storage" }),
          createRequest("simulate_upgrade_cliffs", { instance_id: INSTANCE_ID, target_pg_version: 19 }),
          createRequest("query_monitoring", { instance_id: INSTANCE_ID, dialect: "sql", query: "SELECT 1" }),
          createRequest("query_monitoring", { instance_id: INSTANCE_ID, query: "up" }),
        ];
        for (const req of requests) {
          const res = await handleToolCall(req, undefined, { signal: ac.signal });
          expect(res.isError).toBe(true);
          expect(getResponseText(res)).toContain("mcp client cancelled");
        }
        expect(calls).toHaveLength(0);

        // Verify createMcpServer registers CallToolRequestSchema handler that threads reqExtra.signal
        let callToolHandler: ((req: unknown, extra?: { signal?: AbortSignal }) => Promise<unknown>) | undefined;
        const setHandlerSpy = spyOn(Server.prototype, "setRequestHandler").mockImplementation(function (
          this: Server,
          schema: unknown,
          handler: unknown,
        ) {
          if (schema === CallToolRequestSchema) {
            callToolHandler = handler as (req: unknown, extra?: { signal?: AbortSignal }) => Promise<unknown>;
          }
          return this;
        });
        try {
          createMcpServer(undefined, { surface: "pgai" });
          expect(callToolHandler).toBeDefined();
          const res = (await callToolHandler!(
            createRequest("list_walls_and_cliffs", { instance_id: INSTANCE_ID }),
            { signal: ac.signal },
          )) as { isError?: boolean; content: Array<{ text: string }> };
          expect(res.isError).toBe(true);
          expect(getResponseText(res)).toContain("mcp client cancelled");
          expect(calls).toHaveLength(0);
        } finally {
          setHandlerSpy.mockRestore();
        }
      } finally {
        readConfigSpy.mockRestore();
      }
    });
  });

  describe("inspect_wall_or_cliff", () => {
    test("inspects a wall by exact id and by unambiguous short prefix", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      installMockMonitoringFetch();
      try {
        const exact = await handleToolCall(
          createRequest("inspect_wall_or_cliff", {
            instance_id: INSTANCE_ID,
            item_id: "W1_total_storage",
            platform: "aws_rds",
          }),
        );
        expect(exact.isError).toBeUndefined();
        const w1 = JSON.parse(getResponseText(exact));
        expect(w1.id).toBe("W1_total_storage");
        expect(w1.reclaim_simulation).not.toBeNull();
        expect(w1.remediation.length).toBeGreaterThan(0);

        // Short prefix "W1" must match W1_total_storage unambiguously (not W10/W11).
        const short = await handleToolCall(
          createRequest("inspect_wall_or_cliff", {
            instance_id: INSTANCE_ID,
            item_id: "W1",
            platform: "aws_rds",
          }),
        );
        expect(short.isError).toBeUndefined();
        expect(JSON.parse(getResponseText(short)).id).toBe("W1_total_storage");
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects global token missing org_id", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(GLOBAL_CFG);
      try {
        const res = await handleToolCall(
          createRequest("inspect_wall_or_cliff", {
            instance_id: INSTANCE_ID,
            item_id: "W1_total_storage",
          }),
        );
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toContain("org_id is required");
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects empty item_id and invalid platform", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      try {
        const empty = await handleToolCall(
          createRequest("inspect_wall_or_cliff", {
            instance_id: INSTANCE_ID,
            item_id: "   ",
          }),
        );
        expect(empty.isError).toBe(true);
        expect(getResponseText(empty)).toBe("item_id is required");

        const badPlat = await handleToolCall(
          createRequest("inspect_wall_or_cliff", {
            instance_id: INSTANCE_ID,
            item_id: "W1_total_storage",
            platform: "baremetal_bad",
          }),
        );
        expect(badPlat.isError).toBe(true);
        expect(getResponseText(badPlat)).toContain("Invalid platform 'baremetal_bad'");
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects unknown or non-prefix item_id with available ids hint", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      installMockMonitoringFetch();
      try {
        for (const badId of ["W99_does_not_exist", "W", "W1_tot"]) {
          const res = await handleToolCall(
            createRequest("inspect_wall_or_cliff", {
              instance_id: INSTANCE_ID,
              item_id: badId,
            }),
          );
          expect(res.isError).toBe(true);
          expect(getResponseText(res)).toContain(`Unknown item_id '${badId}'`);
          expect(getResponseText(res)).toContain("W1_total_storage");
        }
      } finally {
        readConfigSpy.mockRestore();
      }
    });
  });

  describe("simulate_upgrade_cliffs", () => {
    test("simulates PG17 -> PG19 upgrade and reports eliminated walls and improved cliffs", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      installMockMonitoringFetch();
      try {
        const res = await handleToolCall(
          createRequest("simulate_upgrade_cliffs", {
            instance_id: INSTANCE_ID,
            target_pg_version: 19,
          }),
        );
        expect(res.isError).toBeUndefined();
        const sim = JSON.parse(getResponseText(res));
        expect(sim.from_pg_major).toBe(17);
        expect(sim.to_pg_major).toBe(19);
        expect(sim.eliminated_count).toBeGreaterThanOrEqual(1);
        expect(sim.diffs.find((d: { id: string }) => d.id === "W5_multixact_members")?.impact).toBe("eliminated");
        expect(sim.diffs.find((d: { id: string }) => d.id === "C1_lockmanager_fastpath")?.impact).toBe("improved");
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects global token missing org_id", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(GLOBAL_CFG);
      try {
        const res = await handleToolCall(
          createRequest("simulate_upgrade_cliffs", {
            instance_id: INSTANCE_ID,
            target_pg_version: 19,
          }),
        );
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toContain("org_id is required");
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects invalid target_pg_version values", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const calls = installMockMonitoringFetch();
      try {
        for (const badVersion of [13, 26, 18.5, "not-a-version", undefined]) {
          const res = await handleToolCall(
            createRequest("simulate_upgrade_cliffs", {
              instance_id: INSTANCE_ID,
              target_pg_version: badVersion,
            }),
          );
          expect(res.isError).toBe(true);
          expect(getResponseText(res)).toContain("target_pg_version must be an integer Postgres major version");
        }
        expect(calls).toHaveLength(0);
      } finally {
        readConfigSpy.mockRestore();
      }
    });
  });

  describe("as_of on the three cliffs tools", () => {
    test("rejects a bad value; anchors the SQL, marks the snapshot and carries warnings in the payload", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const asOfMs = Date.UTC(2026, 0, 2, 3, 4);
      const tools: Record<string, Record<string, unknown>> = {
        list_walls_and_cliffs: {},
        inspect_wall_or_cliff: { item_id: "W1_total_storage" },
        simulate_upgrade_cliffs: { target_pg_version: 19 },
      };
      try {
        for (const [tool, extra] of Object.entries(tools)) {
          const calls = installMockMonitoringFetch({
            sqlResponder: (q) =>
              q.includes("'db_size'")
                ? { status: "failed", error: "chunk timeout" }
                : { result: { columns: ["id", "t", "value"], rows: [], truncated: false } },
          });
          const bad = await handleToolCall(createRequest(tool, { instance_id: INSTANCE_ID, ...extra, as_of: "12/9/2026" }));
          expect(bad.isError).toBe(true);
          expect(getResponseText(bad)).toContain("Invalid as_of '12/9/2026'");
          expect(calls).toHaveLength(0);

          const res = await handleToolCall(
            createRequest(tool, { instance_id: INSTANCE_ID, ...extra, as_of: "2026-01-02T03:04:00Z" }),
          );
          expect(res.isError).toBeUndefined();
          expect(calls.some((c) => String(c.body?.p_query ?? "").includes(`, ${asOfMs}, `))).toBe(true);
          const payload = JSON.parse(getResponseText(res));
          expect(payload.data_as_of_ms).toBe(asOfMs);
          expect(payload.is_historical_snapshot).toBe(true);
          expect(payload.snapshot_note).toBe("Historical snapshot · as of 2026-01-02 03:04 UTC");
          expect(payload.warnings).toHaveLength(1);
          expect(payload.warnings[0]).toContain("chunk timeout");
        }
      } finally {
        readConfigSpy.mockRestore();
      }
    });
  });

  describe("query_monitoring", () => {
    test("runs read-only DuckDB SQL query (including leading comments and WITH CTEs)", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const calls = installMockMonitoringFetch({
        sqlResponder: () => ({
          result: { columns: ["cnt"], rows: [[7]], truncated: false },
        }),
      });
      try {
        const res = await handleToolCall(
          createRequest("query_monitoring", {
            project: "prod-main",
            dialect: "sql",
            query: "-- count rows\nWITH s AS (SELECT 7 AS cnt) SELECT cnt FROM s",
          }),
        );

        expect(res.isError).toBe(false);
        const parsed = JSON.parse(getResponseText(res));
        expect(parsed.dialect).toBe("v4_sql");
        expect(parsed.kind).toBe("sql");
        expect(parsed.status).toBe("done");
        expect(parsed.error).toBeNull();
        expect(parsed.result.rows).toEqual([[7]]);
        expect(calls.some((c) => c.url.includes("/rpc/projects_list"))).toBe(true);
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("runs v3 PromQL instant and range queries with timing parameters", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const calls = installMockMonitoringFetch();
      try {
        const instant = await handleToolCall(
          createRequest("query_monitoring", {
            instance_id: INSTANCE_ID,
            dialect: "promql",
            query: "up",
            at: "2026-11-01T00:00:00Z",
          }),
        );
        expect(instant.isError).toBe(false);
        expect(JSON.parse(getResponseText(instant)).kind).toBe("promql_instant");
        const instantEnqueue = calls.find((c) => c.body?.p_kind === "promql_instant");
        expect(instantEnqueue?.body?.p_at).toBe("2026-11-01T00:00:00Z");

        const range = await handleToolCall(
          createRequest("query_monitoring", {
            instance_id: INSTANCE_ID,
            dialect: "promql",
            query: "sum(pgwatch_db_size_size_b)",
            start: "2026-10-01T00:00:00Z",
            end: "2026-11-01T00:00:00Z",
            step_s: 3600,
          }),
        );
        expect(range.isError).toBe(false);
        expect(JSON.parse(getResponseText(range)).kind).toBe("promql_range");
        const rangeEnqueue = calls.find((c) => c.body?.p_kind === "promql_range");
        expect(rangeEnqueue?.body?.p_step_s).toBe(3600);
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects global token missing org_id", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(GLOBAL_CFG);
      try {
        const res = await handleToolCall(
          createRequest("query_monitoring", {
            instance_id: INSTANCE_ID,
            dialect: "sql",
            query: "SELECT 1",
          }),
        );
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toContain("org_id is required");
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("rejects queries exceeding 32768 bytes without calling fetch", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const calls = installMockMonitoringFetch();
      try {
        const oversized = `SELECT '${"x".repeat(32768)}'`;
        expect(oversized.length).toBeGreaterThan(32768);

        const res = await handleToolCall(
          createRequest("query_monitoring", {
            instance_id: INSTANCE_ID,
            dialect: "sql",
            query: oversized,
          }),
        );
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toContain("32768");
        expect(calls).toHaveLength(0);
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("blocks mutating SQL and DuckDB file/network I/O functions in v4 SQL mode", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      const calls = installMockMonitoringFetch();
      try {
        const blockedQueries = [
          "DROP TABLE metrics",
          "DELETE FROM metrics",
          "INSERT INTO metrics VALUES (1)",
          "UPDATE metrics SET value = 0",
          "CREATE TABLE evil (id int)",
          "ALTER TABLE metrics ADD COLUMN x int",
          "COPY (SELECT 1) TO '/tmp/out.csv'",
          "ATTACH '/etc/passwd' AS p",
          "DETACH p",
          "INSTALL httpfs",
          "LOAD httpfs",
          "PRAGMA version",
          "SET memory_limit = '1GB'",
          "CALL pragma_version()",
          "SELECT * FROM read_csv('/etc/passwd')",
          "SELECT * FROM read_parquet('s3://bucket/secret.parquet')",
          "SELECT * FROM read_json('/etc/hosts')",
          "SELECT * FROM read_text('/etc/passwd')",
          "SELECT * FROM glob('/etc/*')",
          "/* sneak */ SELECT * FROM read_parquet('/tmp/a.parquet')",
          "-- comment\nDROP TABLE metrics",
        ];

        for (const query of blockedQueries) {
          const res = await handleToolCall(
            createRequest("query_monitoring", {
              instance_id: INSTANCE_ID,
              dialect: "sql",
              query,
            }),
          );
          expect({ query, isError: res.isError }).toEqual({ query, isError: true });
          expect(getResponseText(res)).toContain("read-only SELECT/WITH");
        }
        expect(calls).toHaveLength(0);
      } finally {
        readConfigSpy.mockRestore();
      }
    });

    test("marks response as isError when remote monitoring query fails", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(LEGACY_CFG);
      installMockMonitoringFetch({
        sqlResponder: () => ({
          status: "failed",
          result: null,
          error: "Catalog Error: Table with name nope does not exist",
        }),
      });
      try {
        const res = await handleToolCall(
          createRequest("query_monitoring", {
            instance_id: INSTANCE_ID,
            dialect: "sql",
            query: "SELECT * FROM nope",
          }),
        );
        expect(res.isError).toBe(true);
        const parsed = JSON.parse(getResponseText(res));
        expect(parsed.status).toBe("failed");
        expect(parsed.error).toContain("nope does not exist");
      } finally {
        readConfigSpy.mockRestore();
      }
    });
  });
});
