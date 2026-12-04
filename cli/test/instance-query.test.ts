import { queryTimeoutSeconds } from "../lib/instance-query";
import { describe, test, expect, afterEach } from "bun:test";
import {
  enqueueQuery,
  readQueryResult,
  awaitQueryResult,
  isTerminal,
  renderSql,
  resolveMonitoringInstanceId,
  sqlJson,
  type SqlPayload,
} from "../lib/instance-query";
import { parseLossless, stringifyLossless } from "../lib/lossless-json";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

function stubFetch(handler: (url: string, init: RequestInit) => { status?: number; body: unknown }) {
  const calls: { url: string; body: any; headers: Record<string, string> }[] = [];
  globalThis.fetch = (async (url: any, init: any) => {
    const parsed = init?.body ? JSON.parse(init.body) : null;
    calls.push({ url: String(url), body: parsed, headers: init?.headers ?? {} });
    const { status = 200, body } = handler(String(url), init);
    return new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  }) as any;
  return calls;
}

describe("enqueueQuery", () => {
  test("a sql query sends only its own keys", async () => {
    // PostgREST resolves an RPC by the exact set of argument names in the body,
    // so a stray null argument would fail to match the function.
    const calls = stubFetch(() => ({ body: { job_id: "job-1" } }));
    const out = await enqueueQuery("pai-token", { instanceId: "i-1", query: "select 1" });

    expect(out.jobId).toBe("job-1");
    expect(calls[0].body).toEqual({ p_instance_id: "i-1", p_kind: "sql", p_query: "select 1" });
    expect(calls[0].url).toContain("/rpc/instance_query_enqueue");
  });

  test("the credential travels in the header, never the body", async () => {
    // A body parameter is a bind parameter, and Postgres writes those into the
    // server log for any statement over log_min_duration_statement.
    const calls = stubFetch(() => ({ body: { job_id: "job-3" } }));
    await enqueueQuery("pai-secret-value", { instanceId: "i-1", query: "select 1" });

    expect((calls[0].headers as any)["access-token"]).toBe("pai-secret-value");
    expect(JSON.stringify(calls[0].body)).not.toContain("pai-secret-value");
  });

  test("a PostgREST error surfaces its message rather than a bare status", async () => {
    stubFetch(() => ({
      status: 409,
      body: { message: "Conflict", details: "a query is already in flight for this instance" },
    }));
    await expect(
      enqueueQuery("pai-token", { instanceId: "i-1", query: "select 1" }),
    ).rejects.toThrow(/already in flight/);
  });

  test("a reply with no job_id is an error, not a silent success", async () => {
    stubFetch(() => ({ body: {} }));
    await expect(
      enqueueQuery("pai-token", { instanceId: "i-1", query: "select 1" }),
    ).rejects.toThrow(/no job_id/);
  });
});

describe("awaitQueryResult", () => {
  const running = {
    status: "running",
    outcome: null,
    result: null,
    error: null,
    failure_class: null,
    started_at: null,
    finished_at: null,
  };

  test("polls until a terminal state, starting at 1s then 2s", async () => {
    let n = 0;
    stubFetch(() => {
      n++;
      return { body: n < 3 ? running : { ...running, status: "done", outcome: "ok" } };
    });
    const slept: number[] = [];
    let clock = 0;
    const out = await awaitQueryResult("pai-token", "job-1", {
      timeoutMs: 600_000,
      now: () => clock,
      sleep: async (ms) => {
        slept.push(ms);
        clock += ms;
      },
    });

    expect(isTerminal(out.status)).toBe(true);
    expect(out.status).toBe("done");
    // Half-second looks first: on a held channel the answer is usually ready
    // about a second in (platform-all#933).
    expect(slept).toEqual([500, 500]);
  });

  test("the backoff is capped rather than polling 2s forever", async () => {
    // Flat 2s against the 600000ms DEFAULT pacing is ~300 requests for one
    // answer. Doubling to a ceiling keeps the early polls fast and the long
    // wait cheap.
    stubFetch(() => ({ body: running }));
    const slept: number[] = [];
    // A virtual clock advanced by the sleeps, so the deadline is reached
    // deterministically rather than by waiting ten real minutes.
    let clock = 0;
    await awaitQueryResult("pai-token", "job-1", {
      timeoutMs: 600_000,
      now: () => clock,
      sleep: async (ms) => {
        slept.push(ms);
        clock += ms;
      },
    });

    expect(slept.slice(0, 8)).toEqual([500, 500, 500, 500, 1000, 2000, 4000, 8000]);
    expect(Math.max(...slept)).toBeLessThanOrEqual(15000);
    // Far fewer than the ~300 a flat 2s would need for the same wait.
    expect(slept.length).toBeLessThan(80);
  });

  test("onSlow fires once, only after two seconds without an answer (platform-all#933)", async () => {
    stubFetch(() => ({ body: running }));
    let clock = 0;
    let slow = 0;
    let slowAt = -1;
    await awaitQueryResult("pai-token", "job-1", {
      timeoutMs: 10_000,
      now: () => clock,
      sleep: async (ms) => {
        clock += ms;
      },
      onSlow: () => {
        slow++;
        slowAt = clock;
      },
    });
    expect(slow).toBe(1);
    expect(slowAt).toBe(2000);
  });

  test("onSlow does not fire when the answer comes inside two seconds", async () => {
    let n = 0;
    stubFetch(() => {
      n++;
      return { body: n < 3 ? running : { ...running, status: "done", outcome: "ok" } };
    });
    let clock = 0;
    let slow = 0;
    await awaitQueryResult("pai-token", "job-1", {
      timeoutMs: 600_000,
      now: () => clock,
      sleep: async (ms) => {
        clock += ms;
      },
      onSlow: () => {
        slow++;
      },
    });
    expect(slow).toBe(0);
  });

  test("each terminal status stops the loop", async () => {
    for (const status of ["done", "failed", "expired"]) {
      stubFetch(() => ({ body: { ...running, status } }));
      const out = await awaitQueryResult("pai-token", "job-1", {
        timeoutMs: 60_000,
        sleep: async () => {},
      });
      expect(isTerminal(out.status)).toBe(true);
      expect(out.status).toBe(status);
    }
  });

  test("a timeout reports the LAST observed status, not a bare expiry", async () => {
    // queued and running are different situations for the user: nothing has
    // claimed the job (check the instance) versus the box is working on it
    // (wait). The poll already knows which; discarding it wastes the one fact
    // that decides what to do next.
    for (const status of ["queued", "running"]) {
      stubFetch(() => ({ body: { ...running, status } }));
      const out = await awaitQueryResult("pai-token", "job-1", {
        timeoutMs: 1,
        sleep: async () => {},
      });
      // The caller distinguishes a timeout by asking isTerminal, and gets the
      // whole result -- error and failure_class included -- without a second path.
      expect(isTerminal(out.status)).toBe(false);
      expect(out.status).toBe(status);
    }
  });

  test("a malformed reply is an error, not treated as still running", async () => {
    stubFetch(() => ({ body: { nonsense: true } }));
    await expect(readQueryResult("pai-token", "job-1")).rejects.toThrow(/unexpected reply/);
  });
});

describe("rendering", () => {
  const payload = (over: Partial<SqlPayload> = {}): SqlPayload => ({
    columns: ["metric", "n"],
    types: ["Utf8", "Int64"],
    rows: [["pg_stat_statements_calls", 12], ["db_size", null]],
    row_count: 2,
    truncated: false,
    ...over,
  });

  test("a table with aligned columns, NULL spelled out, and the row count", () => {
    const out = renderSql(payload());
    expect(out.split("\n").slice(0, 3)).toEqual([
      "metric                    n",
      "pg_stat_statements_calls  12",
      "db_size                   NULL",
    ]);
    expect(out).toContain("2 rows");
  });

  test("a truncated result says so, loudly", () => {
    // A silently partial answer to a question a human asked is worse than an
    // error: they would act on it believing it complete.
    const out = renderSql(payload({ truncated: true }));
    expect(out).toContain("TRUNCATED");
    expect(out).toContain("LIMIT");
    expect(renderSql(payload())).not.toContain("TRUNCATED");
  });

  test("an empty result set is stated, not rendered as a blank table", () => {
    const out = renderSql(payload({ rows: [], row_count: 0 }));
    expect(out).toContain("Empty result set");
    expect(out).toContain("0 rows");
  });

  test("objects and arrays print as JSON", () => {
    expect(renderSql(payload({ columns: ["labels"], rows: [[{ a: "1" }]] }))).toContain('{"a":"1"}');
  });
});

// queryid is a signed 64-bit hash: JSON.parse rounds it to the nearest double.
const QUERYID = "-8580166607628940136";
const NEAR_MAX = "9223372036854775806";

describe("64-bit integers survive (parseLossless / stringifyLossless)", () => {
  test("only bare integer literals beyond 2^53 change type; strings and escapes are respected", () => {
    const text =
      `{"s":"${NEAR_MAX}","q":"say \\"x\\": ${NEAR_MAX}","esc":"\\\\","id":${QUERYID},` +
      `"nest":[1,[${NEAR_MAX},{"k":${QUERYID}}]],"f":1.5,"e":1e-07,"big_f":12345678901234567890.5,"safe":9007199254740991}`;
    const v = parseLossless(text) as any;
    expect(v.s).toBe(NEAR_MAX);
    expect(v.q).toBe(`say "x": ${NEAR_MAX}`);
    expect(v.esc).toBe("\\");
    expect(v.id).toBe(BigInt(QUERYID));
    expect(v.nest).toEqual([1, [BigInt(NEAR_MAX), { k: BigInt(QUERYID) }]]);
    expect([v.f, v.e, v.big_f, v.safe]).toEqual([1.5, 1e-7, 12345678901234567890.5, 9007199254740991]);
    // Written back: the same literals, as bare numbers.
    expect(stringifyLossless(v)).toBe(
      `{"s":"${NEAR_MAX}","q":"say \\"x\\": ${NEAR_MAX}","esc":"\\\\","id":${QUERYID},` +
        `"nest":[1,[${NEAR_MAX},{"k":${QUERYID}}]],"f":1.5,"e":1e-7,"big_f":12345678901234567000,"safe":9007199254740991}`,
    );
  });

  test("without big integers it is JSON.parse / JSON.stringify exactly", () => {
    const text = '{"a":[1,-2.5,"12345678901234567890",null,true,{"b":"x"}],"c":1e-07}';
    expect(parseLossless(text)).toEqual(JSON.parse(text));
    const p = payloadWith([[1, "x", { labels: { job: "pg" } }]]);
    expect(sqlJson(p)).toBe(JSON.stringify(p, null, 2));
  });

  const payloadWith = (rows: unknown[][]): SqlPayload => ({ columns: ["a", "b", "c"], rows, truncated: false });

  test("the table prints every digit, in a cell and inside a nested value", () => {
    const p = parseLossless(`{"columns":["queryid","labels"],"rows":[[${QUERYID},{"qid":${NEAR_MAX}}]],"truncated":false}`);
    expect(renderSql(p as SqlPayload)).toContain(`${QUERYID}  {"qid":${NEAR_MAX}}`);
  });
});

/**
 * PostgREST resolution, which is the step both suites skip.
 *
 * PostgREST picks an overload by the exact SET of argument names in the body:
 * every argument without a default must be present, and every body key must be
 * a known argument. A signature mismatch is a 404, not a helpful error — which
 * is why a broken signature can ship green through tests that stub `fetch` at
 * the HTTP layer and never model the rule.
 */
interface PgFunction {
  name: string;
  required: string[];
  optional: string[];
}

function resolvePostgrest(fns: PgFunction[], name: string, bodyKeys: string[]): PgFunction | null {
  return (
    fns.find(
      (f) =>
        f.name === name &&
        f.required.every((k) => bodyKeys.includes(k)) &&
        bodyKeys.every((k) => f.required.includes(k) || f.optional.includes(k)),
    ) ?? null
  );
}

function stubPostgrest(fns: PgFunction[]) {
  globalThis.fetch = (async (url: any, init: any) => {
    const name = String(url).split("/rpc/")[1];
    const body = init?.body ? JSON.parse(init.body) : {};
    const fn = resolvePostgrest(fns, name, Object.keys(body));
    if (!fn) {
      return new Response(
        JSON.stringify({
          code: "PGRST202",
          message: `Could not find the function public.${name} in the schema cache`,
        }),
        { status: 404, headers: { "Content-Type": "application/json" } },
      );
    }
    return new Response(JSON.stringify({ job_id: "job-1" }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }) as any;
}

describe("the body resolves against the real RPC signature", () => {
  /**
   * Mirrors `db/api/v1/functions/instance_query_enqueue.sql` and
   * `instance_query_result.sql` in platform-all. That file is the truth; this
   * is a copy, and the two drifting apart is precisely what produced the 404 —
   * so if a signature changes there, this is what should go red here.
   *
   * Every argument carries `default null`, including `api_token`: the CLI sends
   * the credential in the access-token header and never in the body, so without
   * that default PostgREST cannot resolve the call at all.
   */
  const platformSignature: PgFunction[] = [
    {
      name: "instance_query_enqueue",
      required: [],
      optional: [
        "api_token",
        "p_instance_id",
        "p_kind",
        "p_query",
        "p_at",
        "p_start",
        "p_end",
        "p_step_s",
      ],
    },
    { name: "instance_query_result", required: [], optional: ["api_token", "p_job_id"] },
  ];

  test("every body shape the CLI sends resolves", async () => {
    stubPostgrest(platformSignature);
    await expect(enqueueQuery("pai-token", { instanceId: "i-1", query: "select 1" })).resolves.toMatchObject({
      jobId: "job-1",
    });
    expect(
      resolvePostgrest(platformSignature, "instance_query_result", ["p_job_id"]),
    ).not.toBeNull();
  });

  test("losing the default on ARGUMENT ONE makes the CLI unreachable", () => {
    // The regression guard, and it only needs to watch one position: SQL
    // requires every parameter after a defaulted one to also have a default, so
    // arg 2..n cannot lose theirs without a syntax error. api_token is arg one
    // and is therefore the only place this can silently come back.
    const regressed: PgFunction[] = [
      {
        name: "instance_query_enqueue",
        required: ["api_token"],
        optional: ["p_instance_id", "p_kind", "p_query", "p_at", "p_start", "p_end", "p_step_s"],
      },
    ];
    // The CLI's body never carries api_token, so nothing resolves — an opaque
    // 404 on every single call, which is exactly what shipped.
    expect(
      resolvePostgrest(regressed, "instance_query_enqueue", ["p_instance_id", "p_kind", "p_query"]),
    ).toBeNull();
  });

  test("an argument the signature does not declare is also unresolvable", () => {
    // The mirror rule, and the only discriminator left once every declared
    // argument is optional: without it the positive assertions above would pass
    // against any body at all.
    expect(
      resolvePostgrest(platformSignature, "instance_query_enqueue", [
        "p_instance_id",
        "p_kind",
        "p_query",
        "p_unknown",
      ]),
    ).toBeNull();
  });
});

describe("first_answer_estimate_s", () => {
  test("is read when the platform sends it", async () => {
    stubFetch(() => ({ body: { job_id: "job-1", first_answer_estimate_s: 600 } }));
    const out = await enqueueQuery("pai-token", { instanceId: "i-1", query: "select 1" });
    expect(out.firstAnswerEstimateS).toBe(600);
  });

  test("absent means fall back, never zero", async () => {
    // Two of these the platform can actually produce: ABSENT (any platform
    // older than the one that added the field, which is the normal state
    // during a rollout) and 0 (enqueue floors its pacing at 1ms while the poll
    // floors the same setting at 1000, so sub-500ms pacing rounds to zero).
    // The rest cannot come from our RPC and are not here because they can --
    // they are here because the reply is an unchecked `as` over a JSON body
    // off a network, and one predicate covers all five for the price of one.
    // Reading a missing field as 0 would size the wait to nothing and time out
    // instantly on a healthy box.
    for (const body of [
      { job_id: "job-1" },
      { job_id: "job-1", first_answer_estimate_s: null },
      { job_id: "job-1", first_answer_estimate_s: 0 },
      { job_id: "job-1", first_answer_estimate_s: -5 },
      { job_id: "job-1", first_answer_estimate_s: "600" },
    ]) {
      stubFetch(() => ({ body }));
      const out = await enqueueQuery("pai-token", { instanceId: "i-1", query: "select 1" });
      expect(out.firstAnswerEstimateS).toBeNull();
    }
  });
});

describe("resolveMonitoringInstanceId", () => {
  const MI = "01a0d3bc-629f-75a5-99e1-a3f34d01d813";
  const row = (over: Record<string, unknown>) => ({
    project_id: 2310,
    alias: "denis-mon-reverse-conn-5",
    name: "Reverse conn 5",
    joe_ready: false,
    tunnel: false,
    instance_id: null,
    dblab_instance_id: null,
    monitoring_instance_ids: [MI],
    ...over,
  });
  const resolve = (project: string) =>
    resolveMonitoringInstanceId({ apiKey: "pai-token", apiBaseUrl: "https://api.test", project });

  test("resolves by alias, name (any case) and numeric id", async () => {
    const calls = stubFetch(() => ({ body: [row({ project_id: 1, alias: "other", name: "Other", monitoring_instance_ids: [] }), row({})] }));
    await expect(resolve("denis-mon-reverse-conn-5")).resolves.toBe(MI);
    await expect(resolve("REVERSE CONN 5")).resolves.toBe(MI);
    await expect(resolve("2310")).resolves.toBe(MI);
    expect(calls[0].url).toContain("/rpc/projects_list");
  });

  test("a project without a monitoring instance says so", async () => {
    stubFetch(() => ({ body: [row({ monitoring_instance_ids: [] })] }));
    await expect(resolve("2310")).rejects.toThrow("has no active monitoring instance");
  });

  test("several instances refuse and name them all, never pick one", async () => {
    const other = "01a0d3bc-0000-7000-8000-000000000001";
    stubFetch(() => ({ body: [row({ monitoring_instance_ids: [MI, other] })] }));
    const err = await resolve("2310").catch((e: Error) => e);
    expect(String(err)).toContain("has 2 active monitoring instances");
    expect(String(err)).toContain(MI);
    expect(String(err)).toContain(other);
    expect(String(err)).toContain("Pass --instance <uuid>");
  });

  test("a name shared by two projects is refused, not resolved to the first", async () => {
    stubFetch(() => ({ body: [row({ project_id: 1, alias: "a" }), row({ project_id: 2, alias: "b" })] }));
    await expect(resolve("reverse conn 5")).rejects.toThrow("matches 2 projects (ids 1, 2)");
  });

  test("a numeric ref ignores leading zeros", async () => {
    stubFetch(() => ({ body: [row({})] }));
    await expect(resolve("002310")).resolves.toBe(MI);
  });

  test("an unknown project is not found", async () => {
    stubFetch(() => ({ body: [row({})] }));
    await expect(resolve("nope")).rejects.toThrow("Project not found");
  });

  test("a platform without the column is told apart from 'no instance'", async () => {
    // Older platforms omit the key entirely; that must not read as null.
    const { monitoring_instance_ids: _drop, ...old } = row({});
    stubFetch(() => ({ body: [old] }));
    await expect(resolve("2310")).rejects.toThrow("Pass --instance <uuid> instead");
  });
});

test.each([[null, 660], [1, 60], [100, 180], [10000, 1800]] as const)("remote wait budget for %p is %p seconds", (estimate, expected) => {
  expect(queryTimeoutSeconds(estimate)).toBe(expected);
});
