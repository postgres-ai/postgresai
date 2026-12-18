import { describe, test, expect, mock, afterEach, spyOn } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import {
  cliffsErrorExitCode,
  CliSignalAbortError,
  collectDirectCliffsReport,
  collectMonitoringCliffsReport,
  combineAbortSignals,
  createRetryBudget,
  detectMonitoringDialect,
  evaluateCliffsAndWalls,
  extractPromScalar,
  extractPromSeries,
  formatUtcTimestamp,
  getCliffsFixture,
  InFlightConflictError,
  listCliffsFixtures,
  parseAsOfTimestamp,
  renderCliffInspect,
  renderCliffsReport,
  renderUpgradeSimulation,
  runMonitoringQuery,
  simulateUpgrade,
  withCliAbortSignal,
  type PromQLPayload,
} from "../lib/cliffs";
import { getMetricDefinition } from "../lib/metrics-loader";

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

  test("runMonitoringQuery retries bounded PT409 in-flight conflicts and honors AbortSignal", async () => {
    const delays: number[] = [];
    let enqueueCalls = 0;
    globalThis.fetch = mock(async (url: string | URL) => {
      const u = String(url);
      if (u.includes("/rpc/instance_query_enqueue")) {
        enqueueCalls += 1;
        if (enqueueCalls <= 2) {
          return Response.json(
            { code: "PT409", message: "Conflict", details: "This instance already has a query in flight." },
            { status: 409 },
          );
        }
        return Response.json({ job_id: "job-after-retry", first_answer_estimate_s: 1 });
      }
      return Response.json({
        status: "done",
        outcome: "ok",
        result: { columns: ["ok"], rows: [[1]], truncated: false },
        error: null,
        failure_class: null,
        started_at: null,
        finished_at: null,
      });
    }) as unknown as typeof fetch;

    const ok = await runMonitoringQuery(
      "test-key",
      { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
      {
        apiBaseUrl: BASE,
        jitter: () => 1,
        retrySleep: async (ms) => {
          delays.push(ms);
        },
      },
    );
    expect(ok.status).toBe("done");
    expect(enqueueCalls).toBe(3);
    expect(delays).toEqual([1000, 2000]);

    // Caps at 5 attempts total (4 backoff waits: 1s, 2s, 4s, 8s = 15s) on persistent "already running"
    const exhaustedDelays: number[] = [];
    let exhaustedCalls = 0;
    globalThis.fetch = mock(async () => {
      exhaustedCalls += 1;
      return Response.json(
        { code: "PT409", message: "Conflict", details: "Another query is already running on this instance." },
        { status: 409 },
      );
    }) as unknown as typeof fetch;

    await expect(
      runMonitoringQuery(
        "test-key",
        { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
        {
          apiBaseUrl: BASE,
          jitter: () => 1,
          retrySleep: async (ms) => {
            exhaustedDelays.push(ms);
          },
        },
      ),
    ).rejects.toThrow(/already running/);
    expect(exhaustedCalls).toBe(5);
    expect(exhaustedDelays).toEqual([1000, 2000, 4000, 8000]);

    // timeoutMs: 5000 caps cumulative retry wait on persistent conflict
    const shortTimeoutDelays: number[] = [];
    globalThis.fetch = mock(async () =>
      Response.json(
        { code: "PT409", message: "Conflict", details: "a query is already in flight" },
        { status: 409 },
      ),
    ) as unknown as typeof fetch;

    await expect(
      runMonitoringQuery(
        "test-key",
        { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
        {
          apiBaseUrl: BASE,
          timeoutMs: 5_000,
          jitter: () => 1,
          retrySleep: async (ms) => {
            shortTimeoutDelays.push(ms);
          },
        },
      ),
    ).rejects.toThrow(/in flight/);
    expect(shortTimeoutDelays.reduce((a, b) => a + b, 0)).toBeLessThanOrEqual(5_000);
    expect(shortTimeoutDelays).toEqual([1000, 2000, 2000]);

    // Real defaultAbortableSleep (no retrySleep stub) rejects in <1s when aborted after 5ms
    const realAc = new AbortController();
    let realAbortCalls = 0;
    globalThis.fetch = mock(async () => {
      realAbortCalls += 1;
      return Response.json(
        { code: "PT409", message: "Conflict", details: "a query is already in flight" },
        { status: 409 },
      );
    }) as unknown as typeof fetch;

    const abortStarted = Date.now();
    const timer = setTimeout(() => realAc.abort(new Error("user cancelled")), 5);
    try {
      await expect(
        runMonitoringQuery(
          "test-key",
          { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
          {
            apiBaseUrl: BASE,
            signal: realAc.signal,
            jitter: () => 1,
          },
        ),
      ).rejects.toThrow(/user cancelled/);
    } finally {
      clearTimeout(timer);
    }
    expect(Date.now() - abortStarted).toBeLessThan(1_000);
    expect(realAbortCalls).toBe(1);
  });

  test("runMonitoringQuery fails fast immediately on PT409 'not active', combined 'in flight'+'not active', unrelated 409, 401, 403, and 400", async () => {
    const cases = [
      { status: 409, body: JSON.stringify({ code: "PT409", details: "This monitoring instance is not active." }) },
      { status: 409, body: JSON.stringify({ code: "PT409", details: "Instance is not active while query in flight." }) },
      { status: 409, body: JSON.stringify({ code: "PT409", details: "Another organization is connected." }) },
      { status: 401, body: "Unauthorized" },
      { status: 403, body: "Forbidden" },
      { status: 400, body: "Bad Request: invalid query syntax" },
    ];
    for (const c of cases) {
      let calls = 0;
      const delays: number[] = [];
      globalThis.fetch = mock(async () => {
        calls += 1;
        return new Response(c.body, { status: c.status });
      }) as unknown as typeof fetch;

      await expect(
        runMonitoringQuery(
          "test-key",
          { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
          {
            apiBaseUrl: BASE,
            retrySleep: async (ms) => {
              delays.push(ms);
            },
          },
        ),
      ).rejects.toThrow();
      expect({ status: c.status, body: c.body, calls, delays }).toEqual({
        status: c.status,
        body: c.body,
        calls: 1,
        delays: [],
      });
    }
  });

  test("shared retryBudget trips circuit-breaker across multi-job runs and dialect probe never falls back to v3 on PT409", async () => {
    // Dialect probe hitting persistent PT409 must reject with InFlightConflictError (not downgrade to v3_promql)
    const probeDelays: number[] = [];
    let probeCalls = 0;
    globalThis.fetch = mock(async () => {
      probeCalls += 1;
      return Response.json(
        { code: "PT409", message: "Conflict", details: "This instance already has a query in flight." },
        { status: 409 },
      );
    }) as unknown as typeof fetch;

    await expect(
      detectMonitoringDialect("test-key", INSTANCE_ID, {
        apiBaseUrl: BASE,
        jitter: () => 1,
        retryBudget: createRetryBudget(3_000),
        retrySleep: async (ms) => {
          probeDelays.push(ms);
        },
      }),
    ).rejects.toBeInstanceOf(InFlightConflictError);
    expect(probeDelays).toEqual([1000, 2000]);
    expect(probeCalls).toBe(3);

    // Multi-job collection run: probe succeeds, then all subsequent jobs hit persistent PT409 ->
    // shared retry budget stops retrying after <= 3000ms total wait instead of 15s * 46 jobs.
    const runDelays: number[] = [];
    let dataEnqueues = 0;
    let probeDone = false;
    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      const u = String(url);
      if (u.includes("/monitoring_instances")) {
        return Response.json([]);
      }
      if (u.includes("/rpc/instance_query_enqueue")) {
        const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
        if (body.p_query === "SELECT 1 AS ok" && !probeDone) {
          probeDone = true;
          return Response.json({ job_id: "probe-ok", first_answer_estimate_s: 1 });
        }
        dataEnqueues += 1;
        return Response.json(
          { code: "PT409", message: "Conflict", details: "a query is already in flight" },
          { status: 409 },
        );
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

    const budget = createRetryBudget(3_000);
    await expect(
      collectMonitoringCliffsReport({
        apiKey: "test-key",
        apiBaseUrl: BASE,
        instanceId: INSTANCE_ID,
        historyDays: 7,
        asOf: Date.UTC(2026, 10, 15, 18, 0, 0),
        retryBudget: budget,
        jitter: () => 1,
        retrySleep: async (ms) => {
          runDelays.push(ms);
        },
      }),
    ).rejects.toThrow(/Failed to query monitoring box/);
    expect(budget.exhausted).toBe(true);
    expect(runDelays.reduce((a, b) => a + b, 0)).toBeLessThanOrEqual(3_000);
    // Only the first failing job spent retries (2 waits = 3s); every remaining job failed fast in 1 attempt
    expect(runDelays).toEqual([1000, 2000]);
    expect(dataEnqueues).toBeGreaterThan(2);

    // Default 18s createRetryBudget(): 1st failing job exhausts 5 attempts (15s), sets exhausted=true,
    // and every subsequent job in the same run makes 1 enqueue call and 0 retry waits.
    const defaultBudgetDelays: number[] = [];
    const defaultBudget = createRetryBudget();
    let jobCalls = 0;
    globalThis.fetch = mock(async () => {
      jobCalls += 1;
      return Response.json(
        { code: "PT409", message: "Conflict", details: "a query is already in flight" },
        { status: 409 },
      );
    }) as unknown as typeof fetch;

    await expect(
      runMonitoringQuery(
        "test-key",
        { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
        {
          apiBaseUrl: BASE,
          retryBudget: defaultBudget,
          jitter: () => 1,
          retrySleep: async (ms) => {
            defaultBudgetDelays.push(ms);
          },
        },
      ),
    ).rejects.toBeInstanceOf(InFlightConflictError);
    expect(defaultBudget.exhausted).toBe(true);
    expect(jobCalls).toBe(5);
    expect(defaultBudgetDelays).toEqual([1000, 2000, 4000, 8000]);

    const beforeSecondJobCalls = jobCalls;
    await expect(
      runMonitoringQuery(
        "test-key",
        { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 2" },
        {
          apiBaseUrl: BASE,
          retryBudget: defaultBudget,
          jitter: () => 1,
          retrySleep: async (ms) => {
            defaultBudgetDelays.push(ms);
          },
        },
      ),
    ).rejects.toBeInstanceOf(InFlightConflictError);
    expect(jobCalls - beforeSecondJobCalls).toBe(1);
    expect(defaultBudgetDelays).toEqual([1000, 2000, 4000, 8000]);
  });

  test("abort signal stops collectMonitoringCliffsReport immediately, withCliAbortSignal restores SIGINT/SIGTERM listeners, and combineAbortSignals works without AbortSignal.any", async () => {
    // (a) v4 collectMonitoringCliffsReport({ signal }): dialect probe succeeds on enqueue 1,
    // abort triggers on enqueue 2 (data query) -> rejects with exact abort reason and <=2 enqueues
    const ac = new AbortController();
    const v4Reason = new CliSignalAbortError("SIGINT");
    let enqueues = 0;
    globalThis.fetch = mock(async (url: string | URL) => {
      const u = String(url);
      if (u.includes("/monitoring_instances")) return Response.json([]);
      if (u.includes("/rpc/instance_query_enqueue")) {
        enqueues += 1;
        if (enqueues === 2) {
          ac.abort(v4Reason);
        }
        return Response.json({ job_id: `j-${enqueues}`, first_answer_estimate_s: 1 });
      }
      return Response.json({
        status: "done",
        outcome: "ok",
        result: { columns: ["ok"], rows: [[1]], truncated: false },
        error: null,
        failure_class: null,
        started_at: null,
        finished_at: null,
      });
    }) as unknown as typeof fetch;

    let caughtV4: unknown = null;
    try {
      await collectMonitoringCliffsReport({
        apiKey: "test-key",
        apiBaseUrl: BASE,
        instanceId: INSTANCE_ID,
        historyDays: 7,
        asOf: Date.UTC(2026, 10, 15, 18, 0, 0),
        signal: ac.signal,
      });
      expect.unreachable("expected v4 abort rejection");
    } catch (err) {
      caughtV4 = err;
    }
    expect(caughtV4).toBe(v4Reason);
    expect((caughtV4 as Error).message).not.toMatch(/Failed to query monitoring box/);
    expect(enqueues).toBeLessThanOrEqual(2);

    // (a2) v3 PromQL collectMonitoringCliffsReport({ signal }): dialect probe fails with unknown_kind
    // on enqueue 1, enters v3 PromQL, aborts on enqueue 2 -> rejects with exact abort reason and <=2 enqueues
    const acV3 = new AbortController();
    const v3Reason = new Error("aborted on v3 promql query");
    let enqueuesV3 = 0;
    globalThis.fetch = mock(async (url: string | URL) => {
      const u = String(url);
      if (u.includes("/monitoring_instances")) return Response.json([]);
      if (u.includes("/rpc/instance_query_enqueue")) {
        enqueuesV3 += 1;
        if (enqueuesV3 === 2) {
          acV3.abort(v3Reason);
        }
        return Response.json({ job_id: `v3-${enqueuesV3}`, first_answer_estimate_s: 1 });
      }
      return Response.json({
        status: "failed",
        outcome: "error",
        result: null,
        error: "unknown_kind: sql",
        failure_class: "unknown_kind",
        started_at: null,
        finished_at: null,
      });
    }) as unknown as typeof fetch;

    let caughtV3: unknown = null;
    try {
      await collectMonitoringCliffsReport({
        apiKey: "test-key",
        apiBaseUrl: BASE,
        instanceId: INSTANCE_ID,
        historyDays: 7,
        asOf: Date.UTC(2026, 10, 15, 18, 0, 0),
        signal: acV3.signal,
      });
      expect.unreachable("expected v3 abort rejection");
    } catch (err) {
      caughtV3 = err;
    }
    expect(caughtV3).toBe(v3Reason);
    expect((caughtV3 as Error).message).not.toMatch(/Failed to query monitoring box/);
    expect(enqueuesV3).toBeLessThanOrEqual(2);

    // (b) withCliAbortSignal: normal completion, SIGINT (130), SIGTERM (143), and listener cleanup
    const baseSigInt = process.listenerCount("SIGINT");
    const baseSigTerm = process.listenerCount("SIGTERM");
    const normalVal = await withCliAbortSignal(async (sig) => {
      expect(sig.aborted).toBe(false);
      return "ok";
    });
    expect(normalVal).toBe("ok");
    expect(process.listenerCount("SIGINT")).toBe(baseSigInt);
    expect(process.listenerCount("SIGTERM")).toBe(baseSigTerm);

    let capturedSigInt: unknown = null;
    await withCliAbortSignal(async (sig) => {
      expect(process.listenerCount("SIGINT")).toBe(baseSigInt + 1);
      expect(process.listenerCount("SIGTERM")).toBe(baseSigTerm + 1);
      process.emit("SIGINT");
      expect(sig.aborted).toBe(true);
      capturedSigInt = sig.reason;
    });
    expect(capturedSigInt).toBeInstanceOf(CliSignalAbortError);
    expect(cliffsErrorExitCode(capturedSigInt)).toBe(130);
    expect(process.listenerCount("SIGINT")).toBe(baseSigInt);
    expect(process.listenerCount("SIGTERM")).toBe(baseSigTerm);

    let capturedSigTerm: unknown = null;
    await withCliAbortSignal(async (sig) => {
      process.emit("SIGTERM");
      expect(sig.aborted).toBe(true);
      capturedSigTerm = sig.reason;
    });
    expect(capturedSigTerm).toBeInstanceOf(CliSignalAbortError);
    expect(cliffsErrorExitCode(capturedSigTerm)).toBe(143);
    expect(cliffsErrorExitCode(new Error("boom"))).toBe(1);
    expect(process.listenerCount("SIGINT")).toBe(baseSigInt);
    expect(process.listenerCount("SIGTERM")).toBe(baseSigTerm);

    // (c) combineAbortSignals fallback when AbortSignal.any is unavailable (Node < 18.17 / 19.0-20.2)
    const origAny = (AbortSignal as unknown as { any?: unknown }).any;
    Object.defineProperty(AbortSignal, "any", { value: undefined, configurable: true, writable: true });
    try {
      const callerAc = new AbortController();
      let fetchSawAbort = false;
      globalThis.fetch = mock(
        async (_url: string | URL, init?: RequestInit) =>
          new Promise<Response>((_resolve, reject) => {
            const sig = init?.signal;
            if (!sig) return reject(new Error("missing signal"));
            sig.addEventListener(
              "abort",
              () => {
                fetchSawAbort = true;
                reject(sig.reason ?? new Error("aborted"));
              },
              { once: true },
            );
            queueMicrotask(() => callerAc.abort(new Error("node18 fallback abort")));
          }),
      ) as unknown as typeof fetch;

      await expect(
        runMonitoringQuery(
          "test-key",
          { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
          { apiBaseUrl: BASE, signal: callerAc.signal },
        ),
      ).rejects.toThrow(/node18 fallback abort/);
      expect(fetchSawAbort).toBe(true);

      // Direct cleanup check on combineAbortSignals fallback
      const directAc = new AbortController();
      const combined = combineAbortSignals(directAc.signal, 5_000);
      expect(combined.signal.aborted).toBe(false);
      combined.cleanup();
      directAc.abort(new Error("after cleanup"));
      expect(combined.signal.aborted).toBe(false);

      // Pre-aborted signal immediately yields aborted combined signal
      const preAbortedAc = new AbortController();
      preAbortedAc.abort(new Error("already aborted"));
      const preCombined = combineAbortSignals(preAbortedAc.signal, 5_000);
      expect(preCombined.signal.aborted).toBe(true);
      preCombined.cleanup();

      // Short timeoutMs triggers timeout abort on fallback controller
      const liveAc = new AbortController();
      const shortCombined = combineAbortSignals(liveAc.signal, 10);
      await new Promise<void>((resolve) => {
        if (shortCombined.signal.aborted) return resolve();
        shortCombined.signal.addEventListener("abort", () => resolve(), { once: true });
      });
      expect(shortCombined.signal.aborted).toBe(true);
      shortCombined.cleanup();
    } finally {
      Object.defineProperty(AbortSignal, "any", { value: origAny, configurable: true, writable: true });
    }
  });

  test("post-PT409 TimeoutError escalates to InFlightConflictError while pure TimeoutError and ECONNRESET rethrow untouched, and polling keeps >=5s floor", async () => {
    // (a) PT409 once then TimeoutError -> InFlightConflictError + budget.exhausted = true + dialect probe does NOT downgrade to v3
    const makeTimeoutError = () => {
      const e = new Error("The operation timed out.");
      e.name = "TimeoutError";
      return e;
    };
    const budget1 = createRetryBudget();
    let seq1 = 0;
    globalThis.fetch = mock(async () => {
      seq1 += 1;
      if (seq1 === 1) {
        return Response.json(
          { code: "PT409", message: "Conflict", details: "This instance already has a query in flight." },
          { status: 409 },
        );
      }
      throw makeTimeoutError();
    }) as unknown as typeof fetch;

    await expect(
      runMonitoringQuery(
        "test-key",
        { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
        { apiBaseUrl: BASE, retryBudget: budget1, jitter: () => 1, retrySleep: async () => {} },
      ),
    ).rejects.toBeInstanceOf(InFlightConflictError);
    expect(budget1.exhausted).toBe(true);

    let seqProbe = 0;
    globalThis.fetch = mock(async () => {
      seqProbe += 1;
      if (seqProbe === 1) {
        return Response.json(
          { code: "PT409", message: "Conflict", details: "a query is already in flight" },
          { status: 409 },
        );
      }
      throw makeTimeoutError();
    }) as unknown as typeof fetch;
    await expect(
      detectMonitoringDialect("test-key", INSTANCE_ID, {
        apiBaseUrl: BASE,
        jitter: () => 1,
        retrySleep: async () => {},
      }),
    ).rejects.toBeInstanceOf(InFlightConflictError);

    // (b) Negative case 1: TimeoutError with NO prior PT409 rethrows original TimeoutError
    globalThis.fetch = mock(async () => {
      throw makeTimeoutError();
    }) as unknown as typeof fetch;
    try {
      await runMonitoringQuery(
        "test-key",
        { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
        { apiBaseUrl: BASE },
      );
      expect.unreachable("expected TimeoutError");
    } catch (err) {
      expect(err).not.toBeInstanceOf(InFlightConflictError);
      expect((err as Error).name).toBe("TimeoutError");
    }

    // (c) Negative case 2: PT409 once then ECONNRESET rethrows ECONNRESET untouched
    const budget2 = createRetryBudget();
    let seqNet = 0;
    globalThis.fetch = mock(async () => {
      seqNet += 1;
      if (seqNet === 1) {
        return Response.json(
          { code: "PT409", message: "Conflict", details: "a query is already in flight" },
          { status: 409 },
        );
      }
      throw new Error("ECONNRESET: socket hang up");
    }) as unknown as typeof fetch;
    try {
      await runMonitoringQuery(
        "test-key",
        { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
        { apiBaseUrl: BASE, retryBudget: budget2, jitter: () => 1, retrySleep: async () => {} },
      );
      expect.unreachable("expected ECONNRESET");
    } catch (err) {
      expect(err).not.toBeInstanceOf(InFlightConflictError);
      expect((err as Error).message).toContain("ECONNRESET");
      expect(budget2.exhausted).toBe(false);
    }

    // (d) Polling floor: enqueue consumes 19.9s of 20s timeout, poll 1 returns running, poll 2 returns done -> succeeds
    let fakeNow = 1_760_000_000_000;
    const nowSpy = spyOn(Date, "now").mockImplementation(() => fakeNow);
    let pollSeq = 0;
    globalThis.fetch = mock(async (url: string | URL) => {
      const u = String(url);
      if (u.includes("/rpc/instance_query_enqueue")) {
        fakeNow += 19_900;
        return Response.json({ job_id: "job-floor", first_answer_estimate_s: 1 });
      }
      pollSeq += 1;
      if (pollSeq === 1) {
        return Response.json({
          status: "running",
          outcome: null,
          result: null,
          error: null,
          failure_class: null,
          started_at: null,
          finished_at: null,
        });
      }
      return Response.json({
        status: "done",
        outcome: "ok",
        result: { columns: ["ok"], rows: [[1]], truncated: false },
        error: null,
        failure_class: null,
        started_at: null,
        finished_at: null,
      });
    }) as unknown as typeof fetch;
    try {
      const res = await runMonitoringQuery(
        "test-key",
        { instanceId: INSTANCE_ID, kind: "sql", query: "SELECT 1" },
        { apiBaseUrl: BASE, timeoutMs: 20_000 },
      );
      expect(res.status).toBe("done");
      expect(pollSeq).toBe(2);
    } finally {
      nowSpy.mockRestore();
    }
  });
});

describe("monitoring collector C10/C11 & GUC parity (v4 pgai_samples & v3 PromQL)", () => {
  const INSTANCE_ID = "00000000-0000-4000-8000-000000000021";
  const BASE = "https://api.test.local";

  test("v4 wires C10, C11 via pgai_samples (never raw FROM samples) and missing GUCs", async () => {
    const asOfMs = Date.UTC(2026, 10, 15, 18, 0, 0);
    const box = fakeBox((q) => {
      const rows: unknown[][] = [];
      if (q.includes("'set_num||'")) {
        rows.push(["set_num||server_version_num||synth-node-1", asOfMs, 170006]);
        rows.push(["set_num||max_connections||synth-node-1", asOfMs, 200]);
        rows.push(["set_num||reserved_connections||synth-node-1", asOfMs, 10]);
        rows.push(["set_num||superuser_reserved_connections||synth-node-1", asOfMs, 3]);
        rows.push(["set_num||autovacuum_freeze_max_age||synth-node-1", asOfMs, 250_000_000]);
        rows.push(["set_num||vacuum_failsafe_age||synth-node-1", asOfMs, 1_500_000_000]);
        rows.push(["set_num||max_slot_wal_keep_size||synth-node-1", asOfMs, -1]);
      }
      if (q.includes("'set_norm||'")) {
        rows.push(["set_norm||lock_timeout", asOfMs, 2.5]);
        rows.push(["set_norm||deadlock_timeout", asOfMs, 1.0]);
        rows.push(["set_norm||max_slot_wal_keep_size", asOfMs, -1]);
      }
      if (q.includes("'conn_max'")) {
        rows.push(["conn_max", asOfMs, 100]);
      }
      if (q.includes("'wal_max'")) {
        rows.push(["wal_max", asOfMs, 15 * 1024 ** 3]);
      }
      if (q.includes("'host_disk_free'")) {
        rows.push(["host_disk_free", asOfMs, 200 * 1024 ** 3]);
      }
      if (q.includes("'inactive_slots'")) {
        rows.push(["inactive_slots", asOfMs, 1]);
      }
      if (q.includes("'max_slot_lag'")) {
        rows.push(["max_slot_lag", asOfMs, 15 * 1024 ** 3]);
      }
      if (q.includes("'av_active'")) {
        rows.push(["av_active", asOfMs, 2]);
      }
      if (q.includes("'av_max'")) {
        rows.push(["av_max", asOfMs, 6]);
      }
      if (q.includes("'av_blocked||'")) {
        rows.push(["av_blocked||4410", asOfMs, 420]);
      }
      if (q.includes("'av_overdue'")) {
        rows.push(["av_overdue", asOfMs, 6.4]);
      }
      if (q.includes("pgai_samples('pgwatch_pg_vacuum_progress_index_vacuum_count'")) {
        rows.push(["aggr_7d_hours", asOfMs, 52]);
        rows.push(["aggr_max_run_hours", asOfMs, 14]);
        rows.push(["aggr_phase3_share", asOfMs, 0.72]);
        rows.push(["aggr_active_hours", asOfMs, 3.5]);
      }
      if (q.includes("pgai_samples('pgwatch_lock_waits_blocked_ms'")) {
        rows.push(["ddl_blocked_max_7d_ms", asOfMs, 63_720_000]);
        rows.push(["ddl_blocked_5m_AccessExclusiveLock", asOfMs, 63_720_000]);
      }
      return rows;
    });

    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
      asOf: asOfMs,
    });

    const allSql = box.jobs.map((j) => String(j.p_query ?? "")).join("\n");
    expect(allSql).toContain("pgai_samples('pgwatch_pg_vacuum_progress_index_vacuum_count'");
    expect(allSql).toContain("pgai_samples('pgwatch_lock_waits_blocked_ms'");
    expect(allSql).toContain("coalesce(labels['blocker_user'], '') = ''");
    expect(allSql).toContain("AccessExclusiveLock|ShareUpdateExclusiveLock|ShareLock|ShareRowExclusiveLock|ExclusiveLock");
    expect(allSql).not.toMatch(/\bFROM\s+samples\b/i);

    // GUCs wired: reserved_connections -> W6 ceiling = 200 - 10 - 3 = 187
    const w6 = report.items.find((i) => i.id === "W6_max_connections")!;
    expect(w6.limit_value).toBe(187);

    // GUCs wired: max_slot_wal_keep_size = -1 triggers unlimited guard on W9
    const w9 = report.items.find((i) => i.id === "W9_wal_slot_disk")!;
    const guardPrec = w9.precursors.find((p) => p.name === "max_slot_wal_keep_size guard")!;
    expect(guardPrec.current).toBe("unlimited (-1)");
    expect(guardPrec.triggered).toBe(true);

    // C10 wired: blocked wait 420s -> firing + aggressive 7d evidence populated
    const c10 = report.items.find((i) => i.id === "C10_autovacuum_saturation")!;
    expect(c10.status).toBe("firing");
    expect(c10.evidence.blocked_count).toBe(1);
    expect(c10.evidence.blocked_max_wait_sec).toBe(420);
    expect(c10.evidence.max_overdue_factor).toBe(6.4);
    expect(c10.evidence.aggressive_autovacuum_7d_hours).toBe(52);
    expect(c10.evidence.aggressive_autovacuum_phase3_share).toBe(0.72);

    // C11 wired: 63,720,000ms active AccessExclusiveLock -> firing + formatted as 17.7h
    const c11 = report.items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(c11.status).toBe("firing");
    expect(c11.summary).toContain("17.7h");
    expect(c11.evidence.autovacuum_ddl_blocked_active_ms).toBe(63_720_000);
    expect(c11.evidence.autovacuum_ddl_blocked_active_mode).toBe("AccessExclusiveLock");
  });

  test("v3 PromQL wires C10, C11, and missing GUCs", async () => {
    const asOfMs = Date.UTC(2026, 10, 15, 18, 0, 0);
    const asOfSec = Math.floor(asOfMs / 1000);
    const aggrValues: Array<[number, string]> = Array.from({ length: 72 }, (_, idx) => [
      asOfSec - (71 - idx) * 300,
      "1",
    ]);

    fakeBox(
      (q, job) => {
        if (job.p_kind === "promql_instant") {
          if (q.includes('setting_name="server_version_num"')) return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "170006"] }] };
          if (q.includes('setting_name="max_connections"')) return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "200"] }] };
          if (q.includes('setting_name="reserved_connections"')) return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "15"] }] };
          if (q.includes('setting_name="lock_timeout"')) return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "2.5"] }] };
          if (q.includes('setting_name="deadlock_timeout"')) return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "1.0"] }] };
          if (q.includes("pgwatch_pg_autovacuum_blocked_wait_seconds")) {
            return { resultType: "vector", result: [{ metric: { worker_pid: "881" }, value: [asOfSec, "120"] }] };
          }
          if (q.includes("pgwatch_pg_autovacuum_queue_autovacuum_overdue_factor")) {
            return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "7.5"] }] };
          }
          if (q.includes("max by (blocked_mode) (max_over_time(pgwatch_lock_waits_blocked_ms")) {
            return { resultType: "vector", result: [{ metric: { blocked_mode: "ShareUpdateExclusiveLock" }, value: [asOfSec, "900000"] }] };
          }
          if (q.includes("max(max_over_time(pgwatch_lock_waits_blocked_ms")) {
            return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "63720000"] }] };
          }
          return { resultType: "vector", result: [] };
        }
        if (job.p_kind === "promql_range" && q.includes("pgwatch_pg_vacuum_progress_index_vacuum_count")) {
          return { resultType: "matrix", result: [{ metric: { phase: "3" }, values: aggrValues }] };
        }
        return { resultType: "matrix", result: [] };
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

    const w6 = report.items.find((i) => i.id === "W6_max_connections")!;
    expect(w6.limit_value).toBe(182);

    const c10 = report.items.find((i) => i.id === "C10_autovacuum_saturation")!;
    expect(c10.evidence.blocked_count).toBe(1);
    expect(c10.evidence.blocked_max_wait_sec).toBe(120);
    expect(c10.evidence.max_overdue_factor).toBe(7.5);
    expect(c10.evidence.aggressive_autovacuum_7d_hours).toBe(6);
    expect(c10.evidence.aggressive_autovacuum_phase3_share).toBe(1);

    const c11 = report.items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(c11.status).toBe("firing");
    expect(c11.evidence.autovacuum_ddl_blocked_active_ms).toBe(900_000);
    expect(c11.evidence.autovacuum_ddl_blocked_active_mode).toBe("ShareUpdateExclusiveLock");
    expect(c11.evidence.autovacuum_ddl_blocked_max_7d_ms).toBe(63_720_000);
  });

  test("v4 densifyWaitPeakSeries zero-fills quiet monitored days in daily wait-event series", async () => {
    const asOfMs = Date.UTC(2026, 10, 15, 18, 0, 0);
    const D = 86_400_000;
    const H = 3_600_000;
    fakeBox((q) => {
      const rows: unknown[][] = [];
      if (q.includes("'set_num||'")) rows.push(["set_num||server_version_num||synth-node-3", asOfMs, 170006]);
      if (q.includes("'db_size'")) {
        for (let d = 4; d >= 0; d--) {
          rows.push(["db_size", asOfMs - d * D, 100 * 1024 ** 3]);
        }
      }
      if (q.includes("'waits_peak_by_ev||'")) {
        rows.push(["waits_peak_by_ev||LWLock||LockManager", asOfMs - 3 * D - H, 1.5]);
        rows.push(["waits_peak_by_ev||LWLock||LockManager", asOfMs - H, 2.0]);
      }
      if (q.includes("'waits||'")) {
        rows.push(["waits||LWLock||LockManager", asOfMs, 2.0]);
      }
      return rows;
    });

    const report = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
      asOf: asOfMs,
      includeConePoints: true,
    });

    const c1 = report.items.find((i) => i.id === "C1_lockmanager_fastpath")!;
    expect(c1.forecast?.observed_points?.map((p) => p.value)).toEqual([0, 1.5, 0, 0, 2]);
  });

  test("v3 splits aggressive-vacuum runs across >10m gaps, computes mixed phase3 share, and filters RowExclusiveLock", async () => {
    const asOfMs = Date.UTC(2026, 10, 15, 18, 0, 0);
    const asOfSec = Math.floor(asOfMs / 1000);
    // Run 1: 12 buckets (1.0h) in phase 2, ending well before Run 2 (>10m gap)
    const run1StartSec = asOfSec - 100 * 300;
    const phase2Run: Array<[number, string]> = Array.from({ length: 12 }, (_, i) => [run1StartSec + i * 300, "1"]);
    // Run 2 (active): 36 buckets (3.0h) in phase 3, ending at asOfSec
    const phase3Run: Array<[number, string]> = Array.from({ length: 36 }, (_, i) => [asOfSec - (35 - i) * 300, "1"]);

    fakeBox(
      (q, job) => {
        if (job.p_kind === "promql_instant") {
          if (q.includes('setting_name="server_version_num"')) return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "170006"] }] };
          if (q.includes('setting_name="lock_timeout"')) return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "2.5"] }] };
          if (q.includes('setting_name="deadlock_timeout"')) return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "1.0"] }] };
          if (q.includes("max by (blocked_mode) (max_over_time(pgwatch_lock_waits_blocked_ms")) {
            return {
              resultType: "vector",
              result: [
                { metric: { blocked_mode: "RowExclusiveLock" }, value: [asOfSec, "999000"] },
                { metric: { blocked_mode: "ShareLock" }, value: [asOfSec, "660000"] },
              ],
            };
          }
          return { resultType: "vector", result: [] };
        }
        if (job.p_kind === "promql_range" && q.includes("pgwatch_pg_vacuum_progress_index_vacuum_count")) {
          return {
            resultType: "matrix",
            result: [
              { metric: { phase: "2" }, values: phase2Run },
              { metric: { phase: "3" }, values: phase3Run },
            ],
          };
        }
        return { resultType: "matrix", result: [] };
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

    const c10 = report.items.find((i) => i.id === "C10_autovacuum_saturation")!;
    expect(c10.evidence.aggressive_autovacuum_7d_hours).toBe(4);
    expect(c10.evidence.aggressive_autovacuum_max_run_hours).toBe(3);
    expect(c10.evidence.aggressive_autovacuum_active_hours).toBe(3);
    expect(c10.evidence.aggressive_autovacuum_phase3_share).toBe(0.75);

    const c11 = report.items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(c11.status).toBe("firing");
    expect(c11.evidence.autovacuum_ddl_blocked_active_ms).toBe(660_000);
    expect(c11.evidence.autovacuum_ddl_blocked_active_mode).toBe("ShareLock");

    // Active-run window check: longest run (4h = 48 buckets) ended 2 days ago, active run is 1h (12 buckets)
    const oldRunStartSec = asOfSec - 2 * 86_400;
    const oldRun4h: Array<[number, string]> = Array.from({ length: 48 }, (_, i) => [oldRunStartSec + i * 300, "1"]);
    const activeRun1h: Array<[number, string]> = Array.from({ length: 12 }, (_, i) => [asOfSec - (11 - i) * 300, "1"]);
    fakeBox(
      (q, job) => {
        if (job.p_kind === "promql_instant" && q.includes('setting_name="server_version_num"')) {
          return { resultType: "vector", result: [{ metric: {}, value: [asOfSec, "170006"] }] };
        }
        if (job.p_kind === "promql_range" && q.includes("pgwatch_pg_vacuum_progress_index_vacuum_count")) {
          return { resultType: "matrix", result: [{ metric: { phase: "3" }, values: [...oldRun4h, ...activeRun1h] }] };
        }
        return job.p_kind === "promql_range"
          ? { resultType: "matrix", result: [] }
          : { resultType: "vector", result: [] };
      },
      { v3: true },
    );
    const activeSplitRep = await collectMonitoringCliffsReport({
      apiKey: "test-key",
      apiBaseUrl: BASE,
      instanceId: INSTANCE_ID,
      historyDays: 7,
      asOf: asOfMs,
    });
    const c10Split = activeSplitRep.items.find((i) => i.id === "C10_autovacuum_saturation")!;
    expect(c10Split.evidence.aggressive_autovacuum_7d_hours).toBe(5);
    expect(c10Split.evidence.aggressive_autovacuum_max_run_hours).toBe(4);
    expect(c10Split.evidence.aggressive_autovacuum_active_hours).toBe(1);
  });
});

describe("direct-to-Postgres collector C10/C11 embedded metrics parity", () => {
  test("lock_waits PG 11-13 SQL omits .query_id and matches all 17 PG 14+ output column aliases in order", () => {
    const def = getMetricDefinition("lock_waits");
    expect(def).toBeDefined();
    const sql11 = def!.sqls[11];
    const sql14 = def!.sqls[14];
    expect(sql11).toBeDefined();
    expect(sql14).toBeDefined();
    expect(sql11).not.toMatch(/\.query_id\b/);

    const extractOutCols = (sql: string): string[] => {
      const m = sql.match(/\)\s*\n\s*select\b([\s\S]*?)\n\s*from\s+pg_catalog\.pg_locks/i);
      expect(m).not.toBeNull();
      return [...m![1].matchAll(/\bas\s+([a-z0-9_]+)\b/gi)].map((x) => x[1]);
    };
    const cols11 = extractOutCols(sql11);
    const cols14 = extractOutCols(sql14);
    expect(cols11).toHaveLength(17);
    expect(cols11).toEqual(cols14);
    expect(cols11).toContain("blocked_ms");
    expect(cols11).toContain("tag_blocked_query_id");
    expect(cols11).toContain("tag_blocker_query_id");
  });
  function makeStubClient(handler: (sql: string) => Record<string, unknown>[] | Error) {
    return () => ({
      connect: async () => {},
      end: async () => {},
      query: async (sql: string) => {
        const norm = sql.trim().toLowerCase();
        if (
          norm === "begin read only" ||
          norm === "commit" ||
          norm === "rollback" ||
          norm.startsWith("set local ")
        ) {
          return { rows: [] };
        }
        const res = handler(sql);
        if (res instanceof Error) throw res;
        return { rows: res };
      },
    });
  }

  test("collectDirectCliffsReport runs real embedded SQL for C10/C11 metrics (populated, empty, and failed)", async () => {
    const seenMetrics = new Set<string>();
    const runDirect = async (mode: "populated" | "empty" | "failed") =>
      collectDirectCliffsReport({
        connectionString: "postgres://synth:pass@localhost:5432/synth_db",
        createClient: makeStubClient((sql) => {
          if (sql.includes("server_version_num")) {
            return [{ server_version: "17.6", server_version_num: 170006, db: "synth_db" }];
          }
          if (sql.includes("from pg_settings where name in")) {
            return [
              { name: "lock_timeout", setting: "2500", unit: "ms" },
              { name: "deadlock_timeout", setting: "1000", unit: "ms" },
              { name: "autovacuum_max_workers", setting: "6", unit: null },
            ];
          }
          if (sql.includes("av_workers_blocked")) {
            seenMetrics.add("pg_autovacuum_blocked");
            if (mode === "failed") return new Error("blocked metric failed");
            if (mode === "empty") return [];
            return [
              { tag_worker_pid: "501", wait_seconds: 120 },
              { tag_worker_pid: "501", wait_seconds: 180 },
            ];
          }
          if (sql.includes("autovacuum_overdue_factor")) {
            seenMetrics.add("pg_autovacuum_queue");
            if (mode === "failed") return new Error("queue metric failed");
            if (mode === "empty") return [];
            return [
              { n_dead_tup: 12_000, autovacuum_overdue_factor: 99.0 },
              { n_dead_tup: 75_000, autovacuum_overdue_factor: 6.5 },
            ];
          }
          if (sql.includes("pg_stat_progress_vacuum")) {
            seenMetrics.add("pg_vacuum_progress");
            if (mode === "failed") return new Error("vacuum progress failed");
            if (mode === "empty") return [];
            return [
              { tag_vacuum_mode: "autovacuum", query_start: Date.now() / 1000 - 10 * 3600 },
              { tag_vacuum_mode: "aggressive_autovacuum", query_start: Date.now() / 1000 - 2.5 * 3600 },
            ];
          }
          if (sql.includes("blocked_ms") && sql.includes("sa_snapshot")) {
            seenMetrics.add("lock_waits");
            if (mode === "failed") return new Error("lock waits failed");
            if (mode === "empty") return [];
            return [
              {
                blocker_mode: "ShareUpdateExclusiveLock",
                tag_blocker_user: "alice",
                blocked_mode: "AccessExclusiveLock",
                blocked_ms: 999_000,
              },
              {
                blocker_mode: "RowExclusiveLock",
                tag_blocker_user: "",
                blocked_mode: "AccessExclusiveLock",
                blocked_ms: 999_000,
              },
              {
                blocker_mode: "ShareUpdateExclusiveLock",
                tag_blocker_user: "",
                blocked_mode: "RowExclusiveLock",
                blocked_ms: 999_000,
              },
              {
                blocker_mode: "ShareUpdateExclusiveLock",
                tag_blocker_user: "",
                blocked_mode: "AccessExclusiveLock",
                blocked_ms: 720_000,
              },
            ];
          }
          if (sql.includes("active_workers") && sql.includes("max_workers")) {
            if (mode === "failed") return new Error("worker snapshot failed");
            return [{ active_workers: 2, max_workers: 6 }];
          }
          return [];
        }),
      });

    // 1. Populated rows -> C10 warning + C11 firing
    const pop = await runDirect("populated");
    expect([...seenMetrics].sort()).toEqual([
      "lock_waits",
      "pg_autovacuum_blocked",
      "pg_autovacuum_queue",
      "pg_vacuum_progress",
    ]);
    const c10Pop = pop.items.find((i) => i.id === "C10_autovacuum_saturation")!;
    expect(c10Pop.status).toBe("warning");
    expect(c10Pop.evidence.blocked_count).toBe(1);
    expect(c10Pop.evidence.blocked_max_wait_sec).toBe(180);
    expect(c10Pop.evidence.max_overdue_factor).toBe(6.5);
    expect(Number(c10Pop.evidence.aggressive_autovacuum_active_hours)).toBeGreaterThan(2.4);
    expect(Number(c10Pop.evidence.aggressive_autovacuum_active_hours)).toBeLessThan(3);

    const c11Pop = pop.items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(c11Pop.status).toBe("firing");
    expect(c11Pop.evidence.autovacuum_ddl_blocked_active_ms).toBe(720_000);
    expect(c11Pop.evidence.autovacuum_ddl_blocked_active_mode).toBe("AccessExclusiveLock");

    // 2. Empty rows -> zero active waits/blocks and safe statuses
    const empty = await runDirect("empty");
    const c10Empty = empty.items.find((i) => i.id === "C10_autovacuum_saturation")!;
    expect(c10Empty.status).toBe("safe");
    expect(c10Empty.evidence.blocked_count).toBe(0);
    expect(c10Empty.evidence.blocked_max_wait_sec).toBe(0);
    expect(c10Empty.evidence.max_overdue_factor).toBeNull();
    expect(c10Empty.evidence.aggressive_autovacuum_active_hours).toBeNull();

    const c11Empty = empty.items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(c11Empty.status).toBe("safe");
    expect(c11Empty.evidence.autovacuum_ddl_blocked_active_ms).toBe(0);
    expect(c11Empty.evidence.autovacuum_ddl_blocked_active_mode).toBeNull();

    // 3. Failed metric queries -> null signals and unknown C10
    const failed = await runDirect("failed");
    const c10Fail = failed.items.find((i) => i.id === "C10_autovacuum_saturation")!;
    expect(c10Fail.status).toBe("unknown");
    expect(c10Fail.evidence.blocked_max_wait_sec).toBeNull();
    expect(c10Fail.evidence.max_overdue_factor).toBeNull();
    expect(c10Fail.evidence.aggressive_autovacuum_active_hours).toBeNull();

    const c11Fail = failed.items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(c11Fail.evidence.autovacuum_ddl_blocked_active_ms).toBeNull();
    expect(c11Fail.evidence.autovacuum_ddl_blocked_active_mode).toBeNull();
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
      "LWLock:WALInsert/WALWrite/WALBufMapping peak AAS=0.60 (last 3h=0.30)",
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
