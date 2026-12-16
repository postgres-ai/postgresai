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
  formatUtcTimestamp,
  getCliffsFixture,
  listCliffsFixtures,
  parseAsOfTimestamp,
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

async function runCli(args: string[], env: Record<string, string> = {}) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const bunBin = typeof process.execPath === "string" && process.execPath.length > 0 ? process.execPath : "bun";
  const cfgHome = mkdtempSync(resolve(tmpdir(), "cliffs-cli-test-"));
  const childEnv: Record<string, string | undefined> = { ...process.env };
  for (const key of Object.keys(childEnv)) {
    if (key.startsWith("PGAI_")) delete childEnv[key];
  }
  childEnv.HOME = cfgHome;
  childEnv.XDG_CONFIG_HOME = cfgHome;
  Object.assign(childEnv, env);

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

/**
 * Fake monitoring box for the cliffs collector. `answer` gets each job's query text and body and
 * returns the job result (SQL rows, or a PromQL payload when `v3`), or an error text for a failed job.
 * `handle` serves both a mocked `fetch` and a real `Bun.serve` (for CLI runs in a child process).
 */
function fakeBox(answer: (q: string, job: Record<string, unknown>) => unknown, opts: { v3?: boolean } = {}) {
  const jobs: Record<string, unknown>[] = [];
  const handle = async (url: string, bodyText?: string): Promise<Response> => {
    const body = bodyText ? (JSON.parse(bodyText) as Record<string, unknown>) : {};
    if (url.includes("/rpc/instance_query_enqueue")) {
      jobs.push(body);
      return Response.json({ job_id: String(jobs.length), first_answer_estimate_s: 1 });
    }
    if (!url.includes("/rpc/instance_query_result")) return new Response("not found", { status: 404 });
    const job = jobs[Number(body.p_job_id) - 1] ?? {};
    const q = String(job.p_query ?? "");
    const out = q === "SELECT 1 AS ok" ? (opts.v3 ? "no SQL on v3" : [[1]]) : answer(q, job);
    const failed = typeof out === "string";
    return Response.json({
      status: failed ? "failed" : "done",
      outcome: failed ? "error" : "ok",
      result: failed ? null : Array.isArray(out) ? { columns: ["id", "t", "value"], rows: out, truncated: false } : out,
      error: failed ? out : null,
      failure_class: null,
      started_at: null,
      finished_at: null,
    });
  };
  globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) =>
    handle(String(url), init?.body ? String(init.body) : undefined),
  ) as unknown as typeof fetch;
  return { jobs, handle };
}

describe("monitoring collector wait-event AAS (v4)", () => {
  const INSTANCE_ID = "00000000-0000-4000-8000-000000000017";
  const BASE = "https://api.test.local";
  const H = 3_600_000;
  const D = 86_400_000;

  // Current wait-event AAS of each cliff family, as the report shows it.
  const waitEvidence = (report: { items: Array<{ id: string; evidence: Record<string, unknown> }> }) => {
    const ev = (id: string, key: string) => report.items.find((i) => i.id === id)!.evidence[key];
    return {
      lm: ev("C1_lockmanager_fastpath", "wait_lockmanager_aas"),
      subtrans: ev("C3_subtrans_slru", "wait_subtrans_aas"),
      sinval: ev("C6_sinval_queue_wrap", "wait_sinval_aas"),
      mx: ev("C7_multixact_slru", "wait_multixact_slru_aas"),
      wal: ev("C13_wal_insert_checkpoint", "wait_wal_insert_aas"),
      oid_gen: ev("W11_toast_oid_exhaustion", "wait_oid_gen_aas"),
      lock_rel: ev("C11_lock_timeout_pileup", "wait_lock_relation_aas"),
    };
  };

  test("AAS = summed sessions / up scrapes per instance and bucket; each event goes to its own cliff family", async () => {
    const nowMs = Date.now();
    const box = fakeBox((q) => {
      const rows: unknown[][] = [];
      if (q.includes("'waits_peak_by_ev||'")) {
        // Daily peak of hourly AAS: WAL day -1 peaks at 0.2 + 0.3 (same hour), day 0 at 0.6.
        rows.push(["waits_peak_by_ev||LWLock||WALInsert", nowMs - D - H, 0.2]);
        rows.push(["waits_peak_by_ev||LWLock||WALWrite", nowMs - D - H, 0.3]);
        rows.push(["waits_peak_by_ev||LWLock||WALInsert", nowMs - D - 3 * H, 0.4]);
        rows.push(["waits_peak_by_ev||LWLock||WALBufMapping", nowMs - H, 0.6]);
        rows.push(["waits_peak_by_ev||IO||WALWrite", nowMs - 2 * H, 9]);
        rows.push(["waits_peak_by_ev||LWLock||LockManager", nowMs - D - H, 1.5]);
        rows.push(["waits_peak_by_ev||LWLock||LockManager", nowMs - H, 2]);
        rows.push(["waits_peak_by_ev||LWLock||SInvalRead", nowMs - H, 0.4]);
        rows.push(["waits_peak_by_ev||LWLock||MultiXactOffsetSLRU", nowMs - H, 0.8]);
      }
      if (q.includes("'waits||'")) {
        // Peak 15-minute AAS in the last 3 h: SubtransSLRU + SubtransBuffer in one bucket.
        rows.push(["waits||LWLock||SubtransSLRU", nowMs, 0.4]);
        rows.push(["waits||LWLock||SubtransBuffer", nowMs, 0.4]);
        rows.push(["waits||LWLock||SubtransSLRU", nowMs - 15 * 60_000, 0.5]);
        rows.push(["waits||LWLock||WALInsert", nowMs, 0.3]);
        rows.push(["waits||IO||WALWrite", nowMs, 5]);
        // LockManager peaks 2 h ago, not in the latest bucket.
        rows.push(["waits||LWLock||LockManager", nowMs - 2 * H, 3]);
        rows.push(["waits||LWLock||LockManager", nowMs, 0.2]);
        rows.push(["waits||LWLock||OidGenLock", nowMs, 0.6]);
        rows.push(["waits||LWLock||SInvalRead", nowMs, 0.7]);
        rows.push(["waits||LWLock||MultiXactMemberSLRU", nowMs, 0.9]);
        rows.push(["waits||IPC||MultixactCreation", nowMs, 1.2]);
        rows.push(["waits||Lock||relation", nowMs, 2.5]);
        rows.push(["waits||IO||relation", nowMs, 7]);
      }
      if (q.includes("'set_num||'")) rows.push(["set_num||server_version_num||pg16-node", nowMs, 160004]);
      return rows;
    });

    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
      includeConePoints: true,
    });

    // The box runs this SQL; the fake box ignores it, so check the parts that make AAS right.
    const leaf = /prom_sum_over_time\('pgwatch_wait_events_total', (\[.*?\]\]), (\d+), (\d+), (\d+), (\d+)\)/;
    const windows = { "'waits_peak_by_ev||'": [7 * D, H], "'waits||'": [3 * H - 15 * 60_000, 15 * 60_000] };
    for (const [id, [span, step]] of Object.entries(windows)) {
      const job = String(box.jobs.find((j) => String(j.p_query).includes(id))?.p_query);
      const sql = job.split("\nUNION ALL\n").find((part) => part.includes(id))!;
      expect(sql).toContain(" AS k, coalesce(labels['instance'], '') AS instance, t, sum(value) AS v\n");
      expect(sql).toContain("SELECT coalesce(labels['instance'], '') AS instance, t, sum(value) AS n\n");
      expect(sql).toContain("prom_sum_over_time('up', [['job', '=', 'pgwatch-prometheus']]");
      expect(sql).toContain("HAVING sum(value) > 0\n) USING (instance, t)");
      expect(sql).toContain("max(v / n)");
      const [, matcher, start, end, stepMs, windowMs] = sql.match(leaf)!;
      expect(Number(end)).toBeGreaterThanOrEqual(nowMs);
      expect([Number(end) - Number(start), Number(stepMs), Number(windowMs)]).toEqual([span, step, step]);
      // The 3 h leaf keeps every event, so an idle node still has a sample (the sampler's own CPU* row).
      if (id === "'waits||'") expect(matcher).toBe("[['datname', '!=', 'server_process']]");
    }

    expect(waitEvidence(report)).toEqual({ lm: 3, subtrans: 0.8, sinval: 0.7, mx: 0.9, wal: 0.3, oid_gen: 0.6, lock_rel: 2.5 });
    expect(report.items.find((i) => i.id === "C1_lockmanager_fastpath")!.status).toBe("firing");
    const daily = (id: string) => report.items.find((i) => i.id === id)!.forecast?.observed_points?.map((p) => p.value);
    expect(daily("C1_lockmanager_fastpath")).toEqual([1.5, 2]);
    expect(daily("C6_sinval_queue_wrap")).toEqual([0.4]);
    expect(daily("C7_multixact_slru")).toEqual([0.8]);
    expect(daily("C13_wal_insert_checkpoint")).toEqual([0.5, 0.6]);
    expect(report.items.find((i) => i.id === "C13_wal_insert_checkpoint")!.summary).toContain(
      "LWLock:WALInsert/WALWrite/WALBufMapping peak AAS=0.30",
    );
  });

  test("AAS reads 0 only when the 3 h wait-event query returned samples; otherwise unknown", async () => {
    const nowMs = Date.now();
    const zero = { lm: 0, subtrans: 0, sinval: 0, mx: 0, wal: 0, oid_gen: 0, lock_rel: 0 };
    const unknown = { lm: null, subtrans: null, sinval: null, mx: null, wal: null, oid_gen: null, lock_rel: null };
    const telemetry = (q: string): unknown[][] =>
      q.includes("'set_num||'") ? [["set_num||server_version_num||pg16-node", nowMs, 160004]]
        : q.includes("'db_size'") ? [["db_size", nowMs, 1e9]]
          : [];
    const cases = [
      // The 3 h query fails (it shares a job with the 30-day leaf): unknown, never SAFE.
      { name: "wait job fails", answer: (q: string) => (q.includes("'waits||'") ? "query timeout" : telemetry(q)), expected: unknown },
      // Other metrics are live, but no wait-event sample in 3 h.
      { name: "no wait samples", answer: telemetry, expected: unknown },
      // Only the sampler's idle CPU* row: the node is live and has none of these waits.
      { name: "idle sampler row", answer: (q: string) => (q.includes("'waits||'") ? [["waits||CPU*||CPU*", nowMs, 0]] : []), expected: zero },
    ];
    for (const { name, answer, expected } of cases) {
      fakeBox(answer);
      const report = await collectMonitoringCliffsReport({ apiKey: "test-key", apiBaseUrl: BASE, instanceId: INSTANCE_ID, historyDays: 7 });
      expect({ name, ...waitEvidence(report) }).toEqual({ name, ...expected });
      if (expected === unknown) {
        for (const id of ["C1_lockmanager_fastpath", "C3_subtrans_slru", "C6_sinval_queue_wrap", "C7_multixact_slru", "C13_wal_insert_checkpoint"]) {
          expect({ name, id, status: report.items.find((i) => i.id === id)!.status }).toEqual({ name, id, status: "unknown" });
        }
      }
    }
  });

  test("paused scraping: uses a daily peak from the last 2 days, ignores an older one", async () => {
    const nowMs = Date.now();
    fakeBox((q) =>
      q.includes("'waits_peak_by_ev||'")
        ? [
            ["waits_peak_by_ev||LWLock||WALWrite", nowMs - 6 * H, 2.5],
            ["waits_peak_by_ev||LWLock||LockManager", nowMs - 5 * D, 9],
          ]
        : [],
    );

    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
    });

    const c13 = report.items.find((i) => i.id === "C13_wal_insert_checkpoint")!;
    expect(c13.evidence.wait_wal_insert_aas).toBe(2.5);
    expect(c13.status).toBe("firing");

    const c1 = report.items.find((i) => i.id === "C1_lockmanager_fastpath")!;
    expect(c1.evidence.wait_lockmanager_aas).toBeNull();
  });
});

describe("monitoring collector W5 max_mxid_age and W6 simultaneous connections (v4 & v3)", () => {
  const INSTANCE_ID = "00000000-0000-4000-8000-000000000020";
  const BASE = "https://api.test.local";
  const H = 3_600_000;
  const D = 86_400_000;
  const GIB = 1024 ** 3;

  test("v4 fetches pgwatch_pg_database_wraparound_age_datminmxid and wires snapshots.max_mxid_age", async () => {
    const asOfMs = Date.UTC(2026, 10, 15, 18, 0, 0);
    const box = fakeBox((q) => {
      const rows: unknown[][] = [];
      if (q.includes("'set_num||'")) rows.push(["set_num||server_version_num||pg17-node", asOfMs, 170006]);
      if (q.includes("'mx_members'")) rows.push(["mx_members", asOfMs, 4.5 * GIB]);
      if (q.includes("pgwatch_pg_database_wraparound_age_datminmxid")) rows.push(["mxid_age", asOfMs, 25_000_000]);
      return rows;
    });

    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
      asOf: asOfMs,
    });

    const mxidJob = box.jobs.find((j) => String(j.p_query).includes("pgwatch_pg_database_wraparound_age_datminmxid"));
    expect(mxidJob).toBeDefined();
    const mxidLeaf = String(mxidJob!.p_query)
      .split("\nUNION ALL\n")
      .find((part) => part.includes("pgwatch_pg_database_wraparound_age_datminmxid"))!;
    expect(mxidLeaf).toContain("prom_last_over_time('pgwatch_pg_database_wraparound_age_datminmxid'");
    expect(mxidLeaf).toContain("max(value)");
    expect(mxidLeaf).toContain("[['datname', '!=', 'server_process']]");

    const w5 = report.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5.evidence.max_mxid_age).toBe(25_000_000);
    expect(w5.precursors.some((p) => p.name.includes("blind spot"))).toBe(true);
  });

  test("v3 fetches max_mxid_age and sums connections across DBs before daily max_over_time", async () => {
    const asOfMs = Date.UTC(2026, 10, 15, 18, 0, 0);
    const asOfSec = Math.floor(asOfMs / 1000);
    const box = fakeBox(
      (q, job) => {
        if (job.p_kind === "promql_instant" && q.includes("pgwatch_pg_database_wraparound_age_datminmxid")) {
          return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "30000000"] }] };
        }
        if (job.p_kind === "promql_instant" && q.includes("server_version_num")) {
          return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "170006"] }] };
        }
        if (job.p_kind === "promql_instant" && q.includes("max_connections")) {
          return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "500"] }] };
        }
        if (job.p_kind === "promql_range" && q.includes("pgwatch_multixact_size_members_bytes")) {
          return { resultType: "matrix", result: [{ metric: {}, values: [[asOfSec, String(4.5 * GIB)]] }] };
        }
        if (job.p_kind === "promql_range" && q.includes("pgwatch_db_stats_numbackends")) {
          return { resultType: "matrix", result: [{ metric: {}, values: [[asOfSec, "215"]] }] };
        }
        return job.p_kind === "promql_range"
          ? { resultType: "matrix", result: [] }
          : { resultType: "vector", result: [] };
      },
      { v3: true },
    );

    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
      asOf: asOfMs,
    });

    const mxidQuery = String(
      box.jobs.find((j) => String(j.p_query).includes("pgwatch_pg_database_wraparound_age_datminmxid"))?.p_query ?? "",
    );
    expect(mxidQuery).toContain("last_over_time(pgwatch_pg_database_wraparound_age_datminmxid");
    expect(mxidQuery).toContain('datname!="server_process"');

    const connQuery = String(
      box.jobs.find((j) => String(j.p_query).includes("pgwatch_db_stats_numbackends"))?.p_query ?? "",
    );
    expect(connQuery).toBe("max_over_time((sum(max_over_time(pgwatch_db_stats_numbackends[1h])))[1d:1h])");

    const w5 = report.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5.evidence.max_mxid_age).toBe(30_000_000);
    expect(w5.precursors.some((p) => p.name.includes("blind spot"))).toBe(true);

    const w6 = report.items.find((i) => i.id === "W6_max_connections")!;
    expect(w6.current_value).toBe(215);
  });

  test("v4 takes per-DB max_over_time per 1h/3h bucket, sums per bucket, and folds full days including startMs", async () => {
    const asOfMs = Date.UTC(2026, 10, 15, 18, 0, 0);
    const historyDays = 21;
    const startMs = asOfMs - historyDays * D;
    const expectedConnStartShort = startMs - D + H;
    const expectedDailyPeaks = Array.from({ length: 22 }, (_, d) => 150 + d * 3);

    const boxShort = fakeBox((q) => {
      const rows: unknown[][] = [];
      if (q.includes("'set_num||'")) {
        rows.push(["set_num||server_version_num||pg17-node", asOfMs, 170006]);
        rows.push(["set_num||max_connections||pg17-node", asOfMs, 500]);
      }
      if (q.includes("'conn_max'")) {
        for (let d = 0; d < 22; d++) {
          const dayEnd = asOfMs - (21 - d) * D;
          // Simulate 2 DBs peaking in different hours (DB A at -10h, DB B at -2h) plus a
          // 1-DB intra-hour spike captured by max_over_time, and full 24h coverage on day 0 (startMs):
          // bucket -23h falls inside (startMs - 1d, startMs] for d=0 and folds to dayTs=startMs.
          rows.push(["conn_max", dayEnd - 23 * H, 100 + d * 2]);
          rows.push(["conn_max", dayEnd - 10 * H, 150 + d * 3]); // DB A hour peak / intra-hour spike
          rows.push(["conn_max", dayEnd - 2 * H, 120 + d * 2]); // DB B different-hour peak (never added to DB A)
          rows.push(["conn_max", dayEnd, 110 + d * 2]); // later lower hour at exact day boundary
        }
      }
      return rows;
    });

    const reportShort = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays,
      asOf: asOfMs,
      includeConePoints: true,
    });

    const shortLeaf = String(boxShort.jobs.find((j) => String(j.p_query).includes("'conn_max'"))?.p_query ?? "")
      .split("\nUNION ALL\n")
      .find((part) => part.includes("'conn_max'"))!;
    expect(shortLeaf).toContain("prom_max_over_time('pgwatch_db_stats_numbackends'");
    expect(shortLeaf).not.toContain("prom_last_over_time('pgwatch_db_stats_numbackends'");
    expect(shortLeaf).toContain("sum(value)");
    expect(shortLeaf).toContain(`, ${expectedConnStartShort}, ${asOfMs}, ${H}, ${H})`);

    const w6 = reportShort.items.find((i) => i.id === "W6_max_connections")!;
    expect(w6.current_value).toBe(213);
    expect(w6.forecast?.observed_points?.map((p) => p.value)).toEqual(expectedDailyPeaks);
    expect(w6.forecast?.observed_points?.[0]?.ts).toBe(startMs);
    expect(w6.forecast?.observed_points?.[0]?.value).toBe(150);

    // Above 35 days, v4 switches conn_max to 3h buckets starting at startMs - 1d + 3h
    const longDays = 60;
    const expectedConnStartLong = asOfMs - longDays * D - D + 3 * H;
    const boxLong = fakeBox((q) =>
      q.includes("'set_num||'") ? [["set_num||server_version_num||pg17-node", asOfMs, 170006]] : [],
    );
    await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: longDays,
      asOf: asOfMs,
    });
    const longLeaf = String(boxLong.jobs.find((j) => String(j.p_query).includes("'conn_max'"))?.p_query ?? "")
      .split("\nUNION ALL\n")
      .find((part) => part.includes("'conn_max'"))!;
    expect(longLeaf).toContain("prom_max_over_time('pgwatch_db_stats_numbackends'");
    expect(longLeaf).toContain(`, ${expectedConnStartLong}, ${asOfMs}, ${3 * H}, ${3 * H})`);
  });
});

describe("monitoring collector frozen snapshot auto-anchor, --as-of, and query failure handling", () => {
  const INSTANCE_ID = "00000000-0000-4000-8000-000000000018";
  const BASE = "https://api.test.local";

  test("parseAsOfTimestamp: ISO-8601 (no offset = UTC), epoch seconds or ms; rejects other text and future times", () => {
    const expectedMs = Date.UTC(2026, 11, 9, 20, 16, 0);
    const expectedSec = Math.floor(expectedMs / 1000);
    const tz = process.env.TZ;
    process.env.TZ = "America/New_York";
    try {
      expect(parseAsOfTimestamp("2026-12-09T20:16:00Z")).toBe(expectedMs);
      expect(parseAsOfTimestamp("2026-12-09 20:16Z")).toBe(expectedMs);
      expect(parseAsOfTimestamp("2026-12-09 20:16")).toBe(expectedMs);
      expect(parseAsOfTimestamp("2026-12-09T20:16:00")).toBe(expectedMs);
      expect(parseAsOfTimestamp("2026-12-09 20:16+0530")).toBe(expectedMs - 5.5 * 3_600_000);
      expect(parseAsOfTimestamp("2026-12-09")).toBe(Date.UTC(2026, 11, 9));
    } finally {
      if (tz === undefined) delete process.env.TZ;
      else process.env.TZ = tz;
    }
    expect(parseAsOfTimestamp(String(expectedSec))).toBe(expectedMs);
    expect(parseAsOfTimestamp(expectedSec)).toBe(expectedMs);
    expect(parseAsOfTimestamp(String(expectedMs))).toBe(expectedMs);
    expect(parseAsOfTimestamp(expectedMs)).toBe(expectedMs);

    expect(parseAsOfTimestamp("12/9/2026")).toBeNull();
    expect(parseAsOfTimestamp("Dec 9 2026")).toBeNull();
    expect(parseAsOfTimestamp("2099-01-01")).toBeNull();
    expect(parseAsOfTimestamp(Date.now() + 10 * 60_000)).toBeNull();
    expect(parseAsOfTimestamp(Date.now() + 30_000)).not.toBeNull();
    expect(parseAsOfTimestamp("not-a-time")).toBeNull();
    expect(parseAsOfTimestamp("")).toBeNull();
    expect(parseAsOfTimestamp("42")).toBeNull();
    expect(parseAsOfTimestamp(-1)).toBeNull();
    expect(parseAsOfTimestamp(0)).toBeNull();
    expect(parseAsOfTimestamp(9e15)).toBeNull();
  });

  test("auto-anchors frozen v4 snapshots via prom_tlast_over_time when latest scrape is >15m old", async () => {
    const frozenMs = Math.floor((Date.now() - 10 * 86_400_000) / 60_000) * 60_000;
    const frozenSec = Math.floor(frozenMs / 1000);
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
        if (q.includes("prom_tlast_over_time('pgwatch_db_size_size_b'")) {
          rows.push(["latest_scrape", 0, frozenSec]);
        }
        if (q.includes("'set_num||'")) {
          rows.push(["set_num||server_version_num||frozen-node", frozenMs, 170006]);
        }
        if (q.includes("'db_size'")) {
          rows.push(["db_size", frozenMs - 86_400_000, 100 * 1024 ** 3]);
          rows.push(["db_size", frozenMs, 105 * 1024 ** 3]);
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
      historyDays: 30,
    });

    expect(seenQueries.some((q) => q.includes("prom_tlast_over_time('pgwatch_db_size_size_b'"))).toBe(true);
    const rangeQuery = seenQueries.find((q) => q.includes("'db_size'"));
    const instantQuery = seenQueries.find((q) => q.includes("'set_num||'"));
    expect(rangeQuery).toContain(`, ${frozenMs}, `);
    expect(instantQuery).toContain(`${frozenMs}, ${frozenMs}, `);

    const expectedNote = `Historical snapshot · last scrape ${formatUtcTimestamp(frozenMs)}`;
    expect(report.data_as_of_ms).toBe(frozenMs);
    expect(report.is_historical_snapshot).toBe(true);
    expect(report.snapshot_note).toBe(expectedNote);
    expect(renderCliffsReport(report)).toContain(expectedNote);
  });

  test("honors explicit asOf option without running prom_tlast_over_time probe", async () => {
    const explicitMs = Math.floor((Date.now() - 5 * 86_400_000) / 60_000) * 60_000;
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
        return Response.json({
          status: "done",
          outcome: "ok",
          result: { columns: ["id", "t", "value"], rows: [], truncated: false },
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
      asOf: explicitMs,
    });

    expect(seenQueries.some((q) => q.includes("prom_tlast_over_time"))).toBe(false);
    expect(seenQueries.find((q) => q.includes("'db_size'"))).toContain(`, ${explicitMs}, `);
    expect(seenQueries.find((q) => q.includes("'set_num||'"))).toContain(`${explicitMs}, ${explicitMs}, `);
    expect(report.data_as_of_ms).toBe(explicitMs);
    expect(report.is_historical_snapshot).toBe(true);
    expect(report.snapshot_note).toBe(`Historical snapshot · as of ${formatUtcTimestamp(explicitMs)}`);

    // An asOf 1 min ago is within the 15 min threshold: a live report, not a historical snapshot.
    const recentMs = Date.now() - 60_000;
    const recent = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
      asOf: recentMs,
    });
    expect(recent.data_as_of_ms).toBe(recentMs);
    expect(recent.is_historical_snapshot).toBeUndefined();
    expect(recent.snapshot_note).toBeUndefined();
  });

  test("throws when all v4 SQL queries fail instead of returning silent 0d history", async () => {
    const jobs = new Map<string, string>();
    let seq = 0;

    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      const u = String(url);
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (u.includes("/rpc/instance_query_enqueue")) {
        const id = `j-${++seq}`;
        jobs.set(id, String(body.p_query ?? ""));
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
        return Response.json({
          status: "failed",
          outcome: "error",
          result: null,
          error: "box restarting: duckdb unavailable",
          failure_class: "execution_error",
          started_at: null,
          finished_at: null,
        });
      }
      return new Response("not found", { status: 404 });
    }) as unknown as typeof fetch;

    await expect(
      collectMonitoringCliffsReport({
        apiKey: "test-key",
        apiBaseUrl: BASE,
        instanceId: INSTANCE_ID,
        historyDays: 7,
      }),
    ).rejects.toThrow(/Failed to query monitoring box \(\d+ queries failed; last error: box restarting: duckdb unavailable\)/);
  });

  test("throws when dialect probe and all fallback PromQL queries fail (HTTP 503)", async () => {
    globalThis.fetch = mock(async () => new Response("Service Unavailable", { status: 503 })) as unknown as typeof fetch;

    await expect(
      collectMonitoringCliffsReport({
        apiKey: "test-key",
        apiBaseUrl: BASE,
        instanceId: INSTANCE_ID,
        historyDays: 7,
      }),
    ).rejects.toThrow(/Failed to query monitoring box \(\d+ queries failed; last error: Service Unavailable\)/);
  });

  test("attaches visible warnings on partial query failure while preserving succeeded metrics", async () => {
    const nowMs = Date.now();
    const jobs = new Map<string, string>();
    let seq = 0;

    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      const u = String(url);
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (u.includes("/rpc/instance_query_enqueue")) {
        const id = `j-${++seq}`;
        jobs.set(id, String(body.p_query ?? ""));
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
        if (q.includes("'db_size'")) {
          return Response.json({
            status: "failed",
            outcome: "error",
            result: null,
            error: "timeout on chunk 1",
            failure_class: "timeout",
            started_at: null,
            finished_at: null,
          });
        }
        const rows: unknown[][] = [];
        if (q.includes("'set_num||'")) {
          rows.push(["set_num||server_version_num||pg17-node", nowMs, 170006]);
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

    expect(report.target.pg_major).toBe(17);
    expect(report.warnings).toBeDefined();
    expect(report.warnings!.length).toBe(1);
    expect(report.warnings![0]).toContain("Partial monitoring query failure");
    expect(report.warnings![0]).toContain("timeout on chunk 1");
  });

  test("auto-anchor: a probe 2 min old or in the future keeps now; a probe in ms anchors to that time", async () => {
    const frozenMs = Math.floor((Date.now() - 10 * 86_400_000) / 60_000) * 60_000;
    const cases = [
      { probe: Math.floor((Date.now() - 2 * 60_000) / 1000), anchoredTo: null },
      { probe: Math.floor((Date.now() + 10 * 60_000) / 1000), anchoredTo: null },
      { probe: frozenMs, anchoredTo: frozenMs },
    ];
    for (const { probe, anchoredTo } of cases) {
      fakeBox((q) => (q.includes("prom_tlast_over_time(") ? [["latest_scrape", 0, probe]] : []));
      const startedMs = Date.now();
      const report = await collectMonitoringCliffsReport({
        apiKey: "test-key",
        apiBaseUrl: BASE,
        instanceId: INSTANCE_ID,
        historyDays: 7,
      });
      if (anchoredTo === null) {
        expect(report.data_as_of_ms!).toBeGreaterThanOrEqual(startedMs);
        expect(report.is_historical_snapshot).toBeUndefined();
        expect(report.snapshot_note).toBeUndefined();
      } else {
        expect(report.data_as_of_ms).toBe(anchoredTo);
        expect(report.is_historical_snapshot).toBe(true);
      }
    }
  });

  test("v3: asOf anchors PromQL instant `at` and range end; failed jobs give a warning, or an error when all fail", async () => {
    const asOfMs = Date.UTC(2026, 0, 2, 3, 4);
    const asOfIso = new Date(asOfMs).toISOString();
    const vector = { resultType: "vector", result: [{ metric: {}, value: [asOfMs / 1000, "42"] }] };
    const matrix = { resultType: "matrix", result: [{ metric: {}, values: [[asOfMs / 1000, "42"]] }] };
    const box = fakeBox(
      (q, job) =>
        q.includes("pgwatch_db_size_size_b") || q.includes("host_disk_size_bytes")
          ? "vmselect timeout"
          : job.p_kind === "promql_range"
            ? matrix
            : vector,
      { v3: true },
    );
    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
      asOf: asOfMs,
    });
    const instant = box.jobs.filter((j) => j.p_kind === "promql_instant");
    const range = box.jobs.filter((j) => j.p_kind === "promql_range");
    expect(instant.length).toBeGreaterThan(0);
    expect(range.length).toBeGreaterThan(0);
    expect(instant.every((j) => j.p_at === asOfIso)).toBe(true);
    expect(range.every((j) => j.p_end === asOfIso)).toBe(true);
    expect(report.data_as_of_ms).toBe(asOfMs);
    expect(report.warnings).toHaveLength(1);
    expect(report.warnings![0]).toMatch(/: 2 of \d+ queries failed \(last error: vmselect timeout\)/);

    fakeBox(() => "vmselect down", { v3: true });
    await expect(
      collectMonitoringCliffsReport({ apiKey: "test-key", apiBaseUrl: BASE, instanceId: INSTANCE_ID, historyDays: 7 }),
    ).rejects.toThrow(/Failed to query monitoring box \(\d+ queries failed; last error: vmselect down\)/);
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

    for (const cmd of [["cliffs"], ["cliffs", "inspect", "W1_total_storage"], ["cliffs", "simulate", "--upgrade-to", "19"]]) {
      for (const bad of ["not-a-time", "2099-01-01"]) {
        const badAsOf = await runCli([...cmd, "--fixture", "rds-pg17-pressure", "--as-of", bad]);
        expect(badAsOf.status).toBe(1);
        expect(badAsOf.stderr).toContain(`Invalid --as-of '${bad}'`);
      }
    }

    const badInspect = await runCli(["cliffs", "inspect", "W99_missing", "--fixture", "rds-pg17-pressure"]);
    expect(badInspect.status).toBe(1);
    expect(badInspect.stderr).toContain("Unknown wall/cliff 'W99_missing'");

    const badUpgrade = await runCli(["cliffs", "simulate", "--upgrade-to", "12", "--fixture", "rds-pg17-pressure"]);
    expect(badUpgrade.status).toBe(1);
    expect(badUpgrade.stderr).toContain("Invalid --upgrade-to '12'");
  });

  test("--as-of on a monitoring box: reaches the SQL, prints the snapshot note and stderr warnings, adds the fields to --json", async () => {
    const asOfMs = Date.UTC(2026, 0, 2, 3, 4);
    const note = "Historical snapshot · as of 2026-01-02 03:04 UTC";
    const box = fakeBox((q) =>
      q.includes("'db_size'")
        ? "chunk timeout"
        : q.includes("'set_num||'")
          ? [["set_num||server_version_num||node-1", asOfMs, 170006]]
          : [],
    );
    globalThis.fetch = originalFetch;
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: async (req) => box.handle(req.url, await req.text()),
    });
    const env = { PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: `http://127.0.0.1:${server.port}` };
    const at = ["--instance", "00000000-0000-4000-8000-000000000019", "--as-of", "2026-01-02T03:04:00Z"];
    try {
      const runs = {
        report: ["cliffs", ...at, "--json"],
        inspect: ["cliffs", "inspect", "W1_total_storage", ...at],
        inspectJson: ["cliffs", "inspect", "W1_total_storage", ...at, "--json"],
        simulate: ["cliffs", "simulate", "--upgrade-to", "19", ...at],
        simulateJson: ["cliffs", "simulate", "--upgrade-to", "19", ...at, "--json"],
      };
      for (const [name, args] of Object.entries(runs)) {
        box.jobs.length = 0;
        const r = await runCli(args, env);
        expect(r.status).toBe(0);
        expect(r.stderr).toContain("Warning: Partial monitoring query failure");
        expect(box.jobs.some((j) => String(j.p_query).includes(`, ${asOfMs}, `))).toBe(true);
        if (name === "inspect" || name === "simulate") {
          expect(r.stdout.startsWith(note)).toBe(true);
        } else {
          const out = JSON.parse(r.stdout);
          expect(out.data_as_of_ms).toBe(asOfMs);
          expect(out.is_historical_snapshot).toBe(true);
          expect(out.snapshot_note).toBe(note);
          expect(out.warnings).toHaveLength(1);
        }
      }
    } finally {
      server.stop(true);
    }
  });
});
