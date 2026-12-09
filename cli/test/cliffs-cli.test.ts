import { describe, test, expect, mock, afterEach } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import {
  collectMonitoringCliffsReport,
  detectMonitoringDialect,
  evaluateCliffsAndWalls,
  extractPromScalar,
  extractPromSeries,
  getCliffsFixture,
  listCliffsFixtures,
  renderCliffInspect,
  renderCliffsReport,
  renderUpgradeSimulation,
  runMonitoringQuery,
  simulateUpgrade,
  type PromQLPayload,
} from "../lib/cliffs";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

async function runCli(args: string[]) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const bunBin = typeof process.execPath === "string" && process.execPath.length > 0 ? process.execPath : "bun";
  const cfgHome = mkdtempSync(resolve(tmpdir(), "cliffs-cli-test-"));
  const childEnv: Record<string, string | undefined> = { ...process.env };
  for (const key of Object.keys(childEnv)) {
    if (key.startsWith("PGAI_")) delete childEnv[key];
  }
  childEnv.HOME = cfgHome;
  childEnv.XDG_CONFIG_HOME = cfgHome;

  try {
    const proc = Bun.spawn([bunBin, cliPath, ...args], {
      env: childEnv,
      stdout: "pipe",
      stderr: "pipe",
    });
    const [status, stdout, stderr] = await Promise.all([
      proc.exited,
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
    ]);
    return { status, stdout, stderr };
  } finally {
    rmSync(cfgHome, { recursive: true, force: true });
  }
}

describe("monitoring-query transport & PromQL extractors", () => {
  const INSTANCE_ID = "00000000-0000-4000-8000-000000000010";
  const BASE = "https://api.test.local";

  test("detectMonitoringDialect returns v4_sql when SQL probe succeeds", async () => {
    globalThis.fetch = mock(async (url: string | URL) => {
      const u = String(url);
      if (u.includes("/rpc/instance_query_enqueue")) {
        return Response.json({ job_id: "probe-1", first_answer_estimate_s: 1 });
      }
      if (u.includes("/rpc/instance_query_result")) {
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
      return new Response("not found", { status: 404 });
    }) as unknown as typeof fetch;

    const dialect = await detectMonitoringDialect("test-key", INSTANCE_ID, { apiBaseUrl: BASE });
    expect(dialect).toBe("v4_sql");
  });

  test("detectMonitoringDialect falls back to v3_promql on SQL probe failure or HTTP error", async () => {
    globalThis.fetch = mock(async (url: string | URL) => {
      const u = String(url);
      if (u.includes("/rpc/instance_query_enqueue")) {
        return Response.json({ job_id: "probe-fail" });
      }
      if (u.includes("/rpc/instance_query_result")) {
        return Response.json({
          status: "failed",
          outcome: "error",
          result: null,
          error: "unknown_kind: sql",
          failure_class: "unknown_kind",
          started_at: null,
          finished_at: null,
        });
      }
      return new Response("not found", { status: 404 });
    }) as unknown as typeof fetch;

    expect(await detectMonitoringDialect("test-key", INSTANCE_ID, { apiBaseUrl: BASE })).toBe("v3_promql");

    globalThis.fetch = mock(async () => new Response("server error", { status: 500 })) as unknown as typeof fetch;
    expect(await detectMonitoringDialect("test-key", INSTANCE_ID, { apiBaseUrl: BASE })).toBe("v3_promql");
  });

  test("runMonitoringQuery handles timeout, failed jobs, and enqueue errors", async () => {
    // Non-terminal running job exceeding short timeout (<500ms first poll interval)
    globalThis.fetch = mock(async (url: string | URL) => {
      const u = String(url);
      if (u.includes("/rpc/instance_query_enqueue")) {
        return Response.json({ job_id: "job-timeout" });
      }
      return Response.json({
        status: "running",
        outcome: null,
        result: null,
        error: null,
        failure_class: null,
        started_at: null,
        finished_at: null,
      });
    }) as unknown as typeof fetch;

    const timedOut = await runMonitoringQuery(
      "test-key",
      { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
      { apiBaseUrl: BASE, timeoutMs: 250 },
    );
    expect(timedOut.dialect).toBe("v4_sql");
    expect(timedOut.status).toBe("running");
    expect(timedOut.result).toBeNull();
    expect(timedOut.error).toContain("Timed out while job was 'running'");

    // Terminal failed job with fallback error message
    globalThis.fetch = mock(async (url: string | URL) => {
      const u = String(url);
      if (u.includes("/rpc/instance_query_enqueue")) {
        return Response.json({ job_id: "job-expired" });
      }
      return Response.json({
        status: "expired",
        outcome: null,
        result: null,
        error: null,
        failure_class: null,
        started_at: null,
        finished_at: null,
      });
    }) as unknown as typeof fetch;

    const expired = await runMonitoringQuery(
      "test-key",
      { instanceId: INSTANCE_ID, kind: "promql_instant", query: "up" },
      { apiBaseUrl: BASE },
    );
    expect(expired.dialect).toBe("v3_promql");
    expect(expired.status).toBe("expired");
    expect(expired.error).toBe("Query failed (expired)");

    // Enqueue missing job_id throws
    globalThis.fetch = mock(async () => Response.json({})) as unknown as typeof fetch;
    await expect(
      runMonitoringQuery("test-key", { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" }, { apiBaseUrl: BASE }),
    ).rejects.toThrow(/no job_id/);
  });

  test("extractPromScalar supports max, sum, first, skips NaN/Inf, and returns null on empty", () => {
    const payload: PromQLPayload = {
      resultType: "vector",
      result: [
        { metric: { db: "a" }, value: [1700000000, "12.5"] },
        { metric: { db: "b" }, value: [1700000000, "37.5"] },
        { metric: { db: "c" }, value: [1700000000, "NaN"] },
        { metric: { db: "d" }, value: [1700000000, "Inf"] },
      ],
    };

    expect(extractPromScalar(payload, "max")).toBe(37.5);
    expect(extractPromScalar(payload, "sum")).toBe(50);
    expect(extractPromScalar(payload, "first")).toBe(12.5);
    expect(extractPromScalar(null)).toBeNull();
    expect(extractPromScalar(undefined)).toBeNull();
    expect(extractPromScalar({ resultType: "vector", result: [] })).toBeNull();
  });

  test("extractPromSeries aggregates timestamps in max/sum modes, converts sec to ms, and sorts ascending", () => {
    const payload: PromQLPayload = {
      resultType: "matrix",
      result: [
        {
          metric: { db: "a" },
          values: [
            [1700000200, "10"],
            [1700000100, "5"],
            [1700000300, "NaN"],
          ],
        },
        {
          metric: { db: "b" },
          values: [
            [1700000100, "20"],
            [1700000200, "4"],
          ],
        },
      ],
    };

    expect(extractPromSeries(payload, "max")).toEqual([
      { ts: 1700000100_000, value: 20 },
      { ts: 1700000200_000, value: 10 },
    ]);
    expect(extractPromSeries(payload, "sum")).toEqual([
      { ts: 1700000100_000, value: 25 },
      { ts: 1700000200_000, value: 14 },
    ]);
    expect(extractPromSeries(null)).toEqual([]);
  });
});

describe("monitoring collector PG14-16 bgwriter fallback for C13", () => {
  const INSTANCE_ID = "00000000-0000-4000-8000-000000000016";
  const BASE = "https://api.test.local";

  test("falls back to pgwatch_bgwriter_checkpoints_{timed,req} when checkpointer metrics are absent (PG16)", async () => {
    const nowMs = Date.now();
    const seenQueries: string[] = [];
    const jobs = new Map<string, string>();
    let seq = 0;

    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      const u = String(url);
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (u.includes("/rpc/instance_query_enqueue")) {
        const id = `j-${++seq}`;
        const q = String(body.p_query ?? "");
        jobs.set(id, q);
        seenQueries.push(q);
        return Response.json({ job_id: id, first_answer_estimate_s: 1 });
      }
      if (u.includes("/rpc/instance_query_result")) {
        const q = jobs.get(String(body.p_job_id ?? "")) ?? "";
        if (q === "SELECT 1 AS ok") {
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
        const rows: unknown[][] = [];
        if (q.includes("'set_num||'")) {
          rows.push(["set_num||server_version_num||pg16-node", nowMs, 160004]);
        }
        if (q.includes("pgwatch_bgwriter_checkpoints_timed")) {
          rows.push(["bgwriter_ckpt_timed_inc", nowMs, 10]);
        }
        if (q.includes("pgwatch_bgwriter_checkpoints_req")) {
          rows.push(["bgwriter_ckpt_req_inc", nowMs, 30]);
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
      return new Response("not found", { status: 404 });
    }) as unknown as typeof fetch;

    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
    });

    expect(report.target.pg_major).toBe(16);
    expect(seenQueries.some((q) => q.includes("pgwatch_bgwriter_checkpoints_timed"))).toBe(true);
    expect(seenQueries.some((q) => q.includes("pgwatch_bgwriter_checkpoints_req"))).toBe(true);

    const c13 = report.items.find((i) => i.id === "C13_wal_insert_checkpoint")!;
    expect(c13.status).toBe("warning");
    expect(c13.current_value).toBe(0.75);
    expect(c13.evidence.checkpoint_requested_ratio).toBe(0.75);
  });

  test("skips bgwriter fallback when PG17+ checkpointer metrics are present", async () => {
    const nowMs = Date.now();
    const seenQueries: string[] = [];
    const jobs = new Map<string, string>();
    let seq = 0;

    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      const u = String(url);
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (u.includes("/rpc/instance_query_enqueue")) {
        const id = `j-${++seq}`;
        const q = String(body.p_query ?? "");
        jobs.set(id, q);
        seenQueries.push(q);
        return Response.json({ job_id: id, first_answer_estimate_s: 1 });
      }
      if (u.includes("/rpc/instance_query_result")) {
        const q = jobs.get(String(body.p_job_id ?? "")) ?? "";
        if (q === "SELECT 1 AS ok") {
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
        const rows: unknown[][] = [];
        if (q.includes("'set_num||'")) {
          rows.push(["set_num||server_version_num||pg17-node", nowMs, 170006]);
        }
        if (q.includes("pgwatch_checkpointer_num_timed")) {
          rows.push(["ckpt_timed_inc", nowMs, 80]);
        }
        if (q.includes("pgwatch_checkpointer_num_requested")) {
          rows.push(["ckpt_req_inc", nowMs, 20]);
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
      return new Response("not found", { status: 404 });
    }) as unknown as typeof fetch;

    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
    });

    expect(seenQueries.some((q) => q.includes("pgwatch_bgwriter_checkpoints_"))).toBe(false);
    const c13 = report.items.find((i) => i.id === "C13_wal_insert_checkpoint")!;
    expect(c13.status).toBe("watch");
    expect(c13.current_value).toBe(0.2);
  });
});

describe("cliffs renderers terminology & crossing labels", () => {
  test("renderCliffInspect uses Mitigation:, sentence case, Postgres, and Hard wall vs Cliff threshold crossing", () => {
    const fx = getCliffsFixture("rds-pg17-pressure")!;
    const report = evaluateCliffsAndWalls(fx.input);

    const table = renderCliffsReport(report);
    expect(table).toContain("Postgres 17.6");
    expect(table).not.toContain("PostgreSQL");

    const w1 = report.items.find((i) => i.id === "W1_total_storage")!;
    const w1Out = renderCliffInspect(w1);
    expect(w1Out).toContain("Hard wall crossing:");
    expect(w1Out).not.toContain("Cliff threshold crossing:");
    expect(w1Out).toContain("Buy runway simulation");
    expect(w1Out).toContain("Postgres 17 behavior:");
    expect(w1Out).toContain("Mitigation:");
    expect(w1Out).not.toContain("PostgreSQL");

    const c4 = report.items.find((i) => i.id === "C4_uuidv4_ram_cliff")!;
    expect(c4.kind).toBe("cliff");
    expect(c4.forecast?.days_to_limit_p50).not.toBeNull();
    const c4Out = renderCliffInspect(c4);
    expect(c4Out).toContain("Cliff threshold crossing:");
    expect(c4Out).not.toContain("Hard wall crossing:");
    expect(c4Out).toContain("Mitigation:");

    const sim = simulateUpgrade(report.items, 17, 19);
    const simOut = renderUpgradeSimulation(sim);
    expect(simOut).toContain("Upgrade simulation: Postgres 17 -> Postgres 19");
    expect(simOut).not.toContain("PostgreSQL");
  });
});

describe("pgai cliffs CLI --list-fixtures, --fixture, and flag validation", () => {
  test("--list-fixtures prints all fixtures in text and --json formats", async () => {
    const expected = listCliffsFixtures();
    expect(expected.length).toBeGreaterThanOrEqual(6);

    const text = await runCli(["cliffs", "--list-fixtures"]);
    expect(text.status).toBe(0);
    for (const fx of expected) {
      expect(text.stdout).toContain(fx.name);
    }

    const json = await runCli(["cliffs", "--list-fixtures", "--json"]);
    expect(json.status).toBe(0);
    const parsed = JSON.parse(json.stdout) as Array<{ name: string; description: string }>;
    expect(parsed.map((f) => f.name)).toEqual(expected.map((f) => f.name));
  });

  test("--fixture runs report, inspect, and simulate offline", async () => {
    const rep = await runCli(["cliffs", "--fixture", "rds-pg17-pressure"]);
    expect(rep.status).toBe(0);
    expect(rep.stdout).toContain("Cliffs & Walls  |  Postgres 17.6");
    expect(rep.stdout).toContain("W1_total_storage");

    const repJson = await runCli(["cliffs", "--fixture", "rds-pg17-pressure", "--json"]);
    expect(repJson.status).toBe(0);
    const parsed = JSON.parse(repJson.stdout);
    expect(parsed.schema_version).toBe("cliffs-and-walls/v1");
    expect(parsed.items).toHaveLength(25);

    const insp = await runCli(["cliffs", "inspect", "W1_total_storage", "--fixture", "rds-pg17-pressure"]);
    expect(insp.status).toBe(0);
    expect(insp.stdout).toContain("Buy runway simulation");
    expect(insp.stdout).toContain("Hard wall crossing:");
    expect(insp.stdout).toContain("Mitigation:");

    const sim = await runCli(["cliffs", "simulate", "--upgrade-to", "19", "--fixture", "rds-pg17-pressure"]);
    expect(sim.status).toBe(0);
    expect(sim.stdout).toContain("Upgrade simulation: Postgres 17 -> Postgres 19");
    expect(sim.stdout).toContain("W5_multixact_members");
  });

  test("rejects invalid fixture, platform, storage-limit-gib, since, item id, and upgrade-to", async () => {
    const badFixture = await runCli(["cliffs", "--fixture", "no-such-fixture"]);
    expect(badFixture.status).toBe(1);
    expect(badFixture.stderr).toContain("Unknown fixture 'no-such-fixture'");

    const badPlatform = await runCli(["cliffs", "--fixture", "rds-pg17-pressure", "--platform", "invalid_cloud"]);
    expect(badPlatform.status).toBe(1);
    expect(badPlatform.stderr).toContain("Invalid --platform 'invalid_cloud'");

    const badLimit = await runCli(["cliffs", "--fixture", "rds-pg17-pressure", "--storage-limit-gib", "-10"]);
    expect(badLimit.status).toBe(1);
    expect(badLimit.stderr).toContain("Invalid --storage-limit-gib '-10'");

    const badSince = await runCli(["cliffs", "--fixture", "rds-pg17-pressure", "--since", "not-a-date"]);
    expect(badSince.status).toBe(1);
    expect(badSince.stderr).toContain("Invalid --since date 'not-a-date'");

    const badInspect = await runCli(["cliffs", "inspect", "W99_missing", "--fixture", "rds-pg17-pressure"]);
    expect(badInspect.status).toBe(1);
    expect(badInspect.stderr).toContain("Unknown wall/cliff 'W99_missing'");

    const badUpgrade = await runCli(["cliffs", "simulate", "--upgrade-to", "12", "--fixture", "rds-pg17-pressure"]);
    expect(badUpgrade.status).toBe(1);
    expect(badUpgrade.stderr).toContain("Invalid --upgrade-to '12'");
  });
});
