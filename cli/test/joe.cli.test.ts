import { describe, test, expect } from "bun:test";
import { resolve, join } from "path";
import { mkdtempSync, writeFileSync, rmSync } from "fs";
import { tmpdir } from "os";

// Sync runner for OFFLINE tests only (help / fail-fast). Never use it for a test
// that round-trips the in-process Bun.serve: spawnSync blocks the JS event loop, so
// the fake server can't answer and the two deadlock (see runCliAsync).
function runCli(args: string[], env: Record<string, string> = {}, stdinText?: string) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const bunBin = typeof process.execPath === "string" && process.execPath.length > 0 ? process.execPath : "bun";
  const result = Bun.spawnSync([bunBin, cliPath, ...args], {
    env: { ...process.env, ...env },
    ...(stdinText !== undefined ? { stdin: new TextEncoder().encode(stdinText) } : {}),
  });
  return {
    status: result.exitCode,
    stdout: new TextDecoder().decode(result.stdout),
    stderr: new TextDecoder().decode(result.stderr),
  };
}

// Async runner for tests that hit the fake server — keeps the event loop free.
async function runCliAsync(args: string[], env: Record<string, string> = {}) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const bunBin = typeof process.execPath === "string" && process.execPath.length > 0 ? process.execPath : "bun";
  const proc = Bun.spawn([bunBin, cliPath, ...args], {
    env: { ...process.env, ...env },
    stdout: "pipe",
    stderr: "pipe",
  });
  const [status, stdout, stderr] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  return { status, stdout, stderr };
}

/** Isolate config so tests never touch real user state. */
function isolatedEnv(extra: Record<string, string> = {}) {
  const cfgHome = mkdtempSync(resolve(tmpdir(), "joe-cli-test-"));
  return { XDG_CONFIG_HOME: cfgHome, HOME: cfgHome, ...extra };
}

interface RecordedRequest {
  pathname: string;
  body: Record<string, unknown>;
}

/**
 * Fake PostgREST server for the Joe rpcs. Instance 55 ("cold-db") never posts a
 * result (stays `pending`, exercising the resume path); instance 66 ("no-role")
 * returns the Joe-API-v2 role-gate PT403; instance 22 ("inverted-db") is reached
 * over the job channel and answers PT426 unless the caller opted in, then 202
 * with a handle; instance 3 completes.
 * Command ids are ABOVE 2^53 so any parseInt round-trip in the CLI corrupts
 * them and the string-preservation assertions fail.
 */
function startFakeApi() {
  const requests: RecordedRequest[] = [];
  const COLD_INSTANCE = 55;
  const FORBIDDEN_INSTANCE = 66;
  const ERROR_INSTANCE = 33;
  const FLAKY_INSTANCE = 44;
  const INVERTED_INSTANCE = 22;
  // #1171: a backend that returns the Console permalink. LINKED answers ok with
  // it, LINKED_ERROR answers a terminal error that HAS a result row (so it also
  // carries a link), NO_CONSOLE answers ok with console_url null (no console
  // address configured on the platform).
  const LINKED_INSTANCE = 88;
  const LINKED_ERROR_INSTANCE = 89;
  const NO_CONSOLE_INSTANCE = 90;
  const RICH_INSTANCE = 91;
  const CONSOLE_BASE = "https://console.example.com/acme/projects/main-db/sessions/4242/commands/";
  let nextId = 9007199254740993000n; // > Number.MAX_SAFE_INTEGER
  const commands = new Map<string, { command: string; instanceId: number }>();

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const bodyText = await req.text();
      let body: Record<string, unknown> = {};
      try {
        body = bodyText ? (JSON.parse(bodyText) as Record<string, unknown>) : {};
      } catch {
        body = {};
      }
      requests.push({ pathname: url.pathname, body });

      const respond = (obj: unknown, status = 200): Response =>
        new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });

      if (req.method === "POST" && url.pathname.endsWith("/rpc/projects_list")) {
        return respond([
          { project_id: 12, alias: "main-db", name: "Main DB", joe_ready: true, tunnel: true, instance_id: 3 },
          { project_id: 77, alias: "cold-db", name: "Cold DB", joe_ready: true, tunnel: true, instance_id: COLD_INSTANCE },
          { project_id: 99, alias: "no-role", name: "No Role", joe_ready: true, tunnel: true, instance_id: FORBIDDEN_INSTANCE },
          { project_id: 14, alias: "no-joe", name: "No Joe", joe_ready: false, tunnel: false, instance_id: null },
          { project_id: 15, alias: "err-db", name: "Err DB", joe_ready: true, tunnel: true, instance_id: ERROR_INSTANCE },
          { project_id: 16, alias: "flaky-db", name: "Flaky DB", joe_ready: true, tunnel: true, instance_id: FLAKY_INSTANCE },
          { project_id: 18, alias: "inverted-db", name: "Inverted DB", joe_ready: true, tunnel: false, instance_id: INVERTED_INSTANCE },
          { project_id: 19, alias: "linked-db", name: "Linked DB", joe_ready: true, tunnel: true, instance_id: LINKED_INSTANCE },
          { project_id: 20, alias: "linked-err-db", name: "Linked Err DB", joe_ready: true, tunnel: true, instance_id: LINKED_ERROR_INSTANCE },
          { project_id: 21, alias: "no-console-db", name: "No Console DB", joe_ready: true, tunnel: true, instance_id: NO_CONSOLE_INSTANCE },
          { project_id: 22, alias: "rich-db", name: "Rich DB", joe_ready: true, tunnel: true, instance_id: RICH_INSTANCE },
        ]);
      }

      if (req.method === "POST" && url.pathname.endsWith("/rpc/joe_command_run")) {
        const instanceId = Number(body.instance_id);
        if (instanceId === FORBIDDEN_INSTANCE) {
          return respond(
            { code: "PT403", message: "Forbidden", details: "Joe API v2 requires the All Features role." },
            403
          );
        }
        const commandId = String(nextId++);
        commands.set(commandId, { command: String(body.command), instanceId });
        if (instanceId === INVERTED_INSTANCE) {
          // The job channel: the real rpc refuses a caller that has not declared
          // it understands a handle, and writes NO row when it does.
          if (body.accept_async !== true) {
            commands.delete(commandId);
            return respond(
              {
                code: "PT426",
                message: "Upgrade Required",
                details:
                  "This Joe instance answers over the job channel, so the command cannot be " +
                  "delivered synchronously. Re-send it with accept_async = true and poll " +
                  "v1.joe_command_output with the returned command_id.",
              },
              426
            );
          }
          return respond(
            {
              pgai_async: "joe_call",
              status: "accepted",
              command_id: commandId,
              job_id: "9001",
              poll_rpc: "joe_command_output",
              retry_safe: false,
              first_answer_estimate_s: 2,
              expires_in_s: 3600,
              message: "Accepted over the Joe job channel. Poll v1.joe_command_output with this command_id.",
            },
            202
          );
        }
        // The dial path's rpc returns the id as a bare JSON string.
        return respond(commandId);
      }

      if (req.method === "POST" && url.pathname.endsWith("/rpc/joe_command_output")) {
        const commandId = String(body.command_id);
        if (commandId === "424242") {
          // Terminal failure without a structured row (e.g. clone init failed).
          return respond({ command_id: commandId, status: "error", created_at: "2026-07-22T10:00:00", error: "ERROR: something failed" });
        }
        if (commandId === "424244") {
          return respond({ command_id: commandId, status: "pending", created_at: "2026-07-22T10:00:00" });
        }
        const cmd = commands.get(commandId);
        if (!cmd) {
          return respond({ code: "PT404", message: "Not found", details: "Specified command not found." }, 404);
        }
        if (cmd.instanceId === COLD_INSTANCE) {
          return respond({ command_id: commandId, status: "pending", created_at: "2026-07-22T10:00:00" });
        }
        if (cmd.instanceId === ERROR_INSTANCE) {
          // Joe posted a terminal failure for this command.
          return respond({
            command_id: commandId,
            status: "error",
            created_at: "2026-07-22T10:00:00",
            queryid: null,
            plan_json: null,
            plan_text: null,
            error: "ERROR: relation \"nope\" does not exist",
          });
        }
        if (cmd.instanceId === LINKED_ERROR_INSTANCE) {
          return respond({
            command_id: commandId,
            status: "error",
            created_at: "2026-07-22T10:00:00",
            queryid: null,
            plan_json: null,
            plan_text: null,
            error: "ERROR: canceling statement due to statement timeout",
            session_id: "4242",
            console_command_id: "777001",
            console_url: `${CONSOLE_BASE}777001`,
          });
        }
        if (cmd.instanceId === LINKED_INSTANCE || cmd.instanceId === NO_CONSOLE_INSTANCE) {
          return respond({
            command_id: commandId,
            status: "ok",
            created_at: "2026-07-22T10:00:00",
            command: cmd.command.split(" ")[0],
            query: cmd.command.replace(/^\S+\s*/, "") || null,
            queryid: null,
            response: null,
            plan_text: "Index Scan using orders_pkey on orders",
            plan_json: null,
            plan_execution_text: null,
            plan_execution_json: null,
            stats: null,
            recommendations: null,
            error: null,
            session_id: "4242",
            console_command_id: "777000",
            console_url: cmd.instanceId === LINKED_INSTANCE ? `${CONSOLE_BASE}777000` : null,
          });
        }
        if (cmd.instanceId === FLAKY_INSTANCE) {
          // The output endpoint is down (proxy hiccup / pod restart) — every
          // poll 502s while the command id remains perfectly valid.
          return new Response("Bad Gateway", { status: 502 });
        }
        if (cmd.instanceId === RICH_INSTANCE) {
          return respond({
            command_id: commandId,
            status: "ok",
            created_at: "2026-07-22T10:00:00",
            command: cmd.command.split(" ")[0],
            query: cmd.command.replace(/^\S+\s*/, "") || null,
            queryid: "7712349901234567890",
            response: null,
            plan_text: "Sort (cost=100.00..200.00 rows=10 width=32)\n  ->  Seq Scan on events (cost=0.00..50.00 rows=10 width=32)",
            plan_json: [{ Plan: { "Node Type": "Seq Scan", "Relation Name": "events" } }],
            plan_execution_text:
              "Sort (cost=100.00..200.00 rows=10 width=32) (actual time=20.0..35.0 rows=3000 loops=1)\n  Sort Method: external merge  Disk: 1024kB\n  ->  Seq Scan on events (actual time=0.1..18.0 rows=3000 loops=1)\nExecution Time: 36.0 ms",
            plan_execution_json: [
              {
                Plan: {
                  "Node Type": "Sort",
                  "Startup Cost": 100.0,
                  "Total Cost": 200.0,
                  "Plan Rows": 10,
                  "Plan Width": 32,
                  "Actual Startup Time": 20.0,
                  "Actual Total Time": 35.0,
                  "Actual Rows": 3000,
                  "Actual Loops": 1,
                  "Sort Method": "external merge",
                  "Sort Space Used": 1024,
                  "Sort Space Type": "Disk",
                  "Shared Hit Blocks": 80,
                  "Shared Read Blocks": 20,
                  "Shared I/O Read Time": 5.0,
                  Plans: [
                    {
                      "Node Type": "Seq Scan",
                      "Relation Name": "events",
                      "Startup Cost": 0.0,
                      "Total Cost": 50.0,
                      "Plan Rows": 10,
                      "Plan Width": 32,
                      "Actual Startup Time": 0.1,
                      "Actual Total Time": 18.0,
                      "Actual Rows": 3000,
                      "Actual Loops": 1,
                      "Shared Hit Blocks": 80,
                      "Shared Read Blocks": 20,
                      "Shared I/O Read Time": 5.0,
                    },
                  ],
                },
                "Planning Time": 0.3,
                "Execution Time": 36.0,
              },
            ],
            stats: "Time: 36.0 ms",
            recommendations: null,
            error: null,
          });
        }
        if (cmd.command.startsWith("exec ") || cmd.command.startsWith("\\d")) {
          return respond({
            command_id: commandId,
            status: "ok",
            created_at: "2026-07-22T10:00:00",
            command: cmd.command.split(" ")[0],
            query: null,
            queryid: null,
            response: cmd.command.startsWith("exec ") ? "CREATE INDEX" : "Table \"public.users\"",
            plan_text: null,
            plan_json: null,
            plan_execution_text: null,
            plan_execution_json: null,
            stats: null,
            recommendations: null,
            error: null,
          });
        }
        return respond({
          command_id: commandId,
          status: "ok",
          created_at: "2026-07-22T10:00:00",
          command: cmd.command.split(" ")[0],
          query: cmd.command.replace(/^\S+\s*/, "") || null,
          queryid: "7712349901234567890",
          response: null,
          plan_text: "Seq Scan on users  (cost=0.00..48210.00 rows=1 width=812)",
          plan_json: [{ Plan: { "Node Type": "Seq Scan", "Relation Name": "users" } }],
          plan_execution_text: "Seq Scan on users (actual time=0.05..12.30 rows=1 loops=1)",
          plan_execution_json: [{ Plan: {} }],
          stats: "Time: 12.4 ms",
          recommendations: null,
          error: null,
        });
      }

      if (req.method === "POST" && url.pathname.endsWith("/rpc/joe_session_command_post")) {
        const commandId = String(nextId++);
        return respond({
          command_id: commandId,
          command_link: `${CONSOLE_BASE}${commandId}`,
        });
      }

      return new Response("not found", { status: 404 });
    },
  });

  const baseUrl = `http://${server.hostname}:${server.port}/api/general`;
  return { baseUrl, requests, stop: () => server.stop(true) };
}

describe("CLI Joe command surface (grouped under `pgai joe …`)", () => {
  test("top-level help lists the joe group and top-level projects", () => {
    const r = runCli(["--help"], isolatedEnv());
    const out = `${r.stdout}\n${r.stderr}`;
    expect(out).toContain("joe");
    expect(out).toContain("projects");
  });

  test("pgai joe --help lists all the Joe verbs (and no async-era flags)", () => {
    const r = runCli(["joe", "--help"], isolatedEnv());
    expect(r.status).toBe(0);
    const out = `${r.stdout}\n${r.stderr}`;
    for (const verb of ["plan", "explain", "exec", "hypo", "activity", "terminate", "reset", "describe", "result", "add-query"]) {
      expect(out).toContain(verb);
    }
    // The --project/--instance-id requirement is stated up front, not only at
    // runtime — every verb except `result` and `add-query` needs one of them.
    // Collapse commander's 80-col line wrap while still pinning the exact sentence.
    expect(out.replace(/\s+/g, " ")).toContain("require --project <id|alias> or --instance-id <id>");
    // The async-era Platform surface (new-session, status) stays gone. Sessions
    // and history are back only as the DBLab 5 embedded-Joe verbs (engine API).
    expect(out).not.toContain("new-session");
    expect(out).toMatch(/sessions \[options\]\s+list embedded-Joe sessions/);
    expect(out).toMatch(/history \[options\]\s+a Joe session's commands/);
  });

  test("pgai joe plan --help offers --instance-id and --budget; --session only on the DBLab 5 engine route", () => {
    const r = runCli(["joe", "plan", "--help"], isolatedEnv());
    expect(r.status).toBe(0);
    const out = `${r.stdout}\n${r.stderr}`;
    expect(out).toContain("--instance-id");
    expect(out).toContain("--budget");
    expect(out).toContain("--project");
    // Not a Platform-route flag: it is labelled as the DBLab 5 engine route.
    expect(out).toMatch(/--session <id>\s+DBLab 5:/);
  });

  test("pgai projects prints the table", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(["projects"], isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl }));
      expect(r.status).toBe(0);
      expect(r.stdout).toContain("PROJECT_ID");
      expect(r.stdout).toContain("ALIAS");
      expect(r.stdout).toContain("JOE");
      expect(r.stdout).toContain("TUNNEL");
      expect(r.stdout).toContain("main-db");
      expect(r.stdout).toContain("ready");
      const listReq = api.requests.find((x) => x.pathname.endsWith("/rpc/projects_list"));
      expect(listReq).toBeDefined();
    } finally {
      api.stop();
    }
  });

  test("pgai projects --json prints a machine-readable project array", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["projects", "--json"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      const projects = JSON.parse(r.stdout) as Array<{ project_id: number; alias: string }>;
      expect(projects).toBeArray();
      expect(projects[0]).toMatchObject({ project_id: 12, alias: "main-db" });
    } finally {
      api.stop();
    }
  });

  test("pgai joe plan --project 12 sends the RAW text against the project's instance", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select * from users where email = 'x@acme.io'", "--project", "12"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      expect(r.stdout).toContain("Seq Scan on users");
      // client-side plan flag from the structured plan_json
      expect(r.stdout).toContain("⚑");
      const run = api.requests.find((x) => x.pathname.endsWith("/rpc/joe_command_run"));
      // The run rpc keys on the INSTANCE id (3), resolved from project 12, and
      // the command is the raw text with the verb prefix — no structured body.
      expect(run?.body).toEqual({
        instance_id: 3,
        command: "plan select * from users where email = 'x@acme.io'",
        accept_async: true,
      });
      // A numeric project still needs the listing — the instance id lives there.
      expect(api.requests.some((x) => x.pathname.endsWith("/rpc/projects_list"))).toBe(true);
    } finally {
      api.stop();
    }
  });

  test("pgai joe plan --json prints the full output row as JSON", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "12", "--json"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      const result = JSON.parse(r.stdout) as {
        command_id: string;
        status: string;
        plan_text: string;
        plan_execution_text: string;
        stats: string;
        plan_json: unknown;
        queryid: string;
      };
      expect(result.command_id).toMatch(/^\d+$/);
      expect(result.status).toBe("ok");
      expect(result.plan_text).toContain("Seq Scan on users");
      // A >2^53 queryid survives the output rpc round-trip VERBATIM as a string.
      expect(result.queryid).toBe("7712349901234567890");
      // The sync contract surfaces the FULL body — execution plan and stats too.
      expect(result.plan_execution_text).toContain("actual time");
      expect(result.stats).toBe("Time: 12.4 ms");
      expect(Array.isArray(result.plan_json)).toBe(true);
    } finally {
      api.stop();
    }
  });

  test("pgai joe plan --project main-db resolves the alias via projects_list", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "main-db"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      expect(api.requests.some((x) => x.pathname.endsWith("/rpc/projects_list"))).toBe(true);
      const run = api.requests.find((x) => x.pathname.endsWith("/rpc/joe_command_run"));
      expect(run?.body.instance_id).toBe(3);
    } finally {
      api.stop();
    }
  });

  test("every verb maps to its raw Joe command text", async () => {
    const cases: Array<{ argv: string[]; text: string }> = [
      { argv: ["joe", "explain", "select 1", "--project", "12"], text: "explain select 1" },
      { argv: ["joe", "exec", "create index on users (email)", "--project", "12"], text: "exec create index on users (email)" },
      { argv: ["joe", "hypo", "create index on users (email)", "--project", "12"], text: "hypo create index on users (email)" },
      { argv: ["joe", "activity", "--project", "12"], text: "activity" },
      { argv: ["joe", "reset", "--project", "12"], text: "reset" },
      { argv: ["joe", "terminate", "4711", "--project", "12"], text: "terminate 4711" },
      { argv: ["joe", "describe", "users", "--project", "12"], text: "\\d users" },
      { argv: ["joe", "describe", "users", "--project", "12", "--variant", "\\d+"], text: "\\d+ users" },
    ];
    for (const c of cases) {
      const api = startFakeApi();
      try {
        const r = await runCliAsync(c.argv, isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl }));
        expect(r.status).toBe(0);
        const run = api.requests.find((x) => x.pathname.endsWith("/rpc/joe_command_run"));
        expect(run?.body.command).toBe(c.text);
        expect(run?.body.instance_id).toBe(3);
      } finally {
        api.stop();
      }
    }
  });

  test("pgai joe plan against an INVERTED instance never sees the 426 (#402)", async () => {
    // The whole of #402 end to end: the platform refuses a caller that has not
    // opted in, so a run that reaches the 202 handle and prints Joe's answer is
    // the proof the opt-in went on the wire and the handle was followed.
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "inverted-db"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      expect(`${r.stdout}\n${r.stderr}`).not.toContain("426");
      expect(r.stdout).toContain("Seq Scan on users");
      const runs = api.requests.filter((x) => x.pathname.endsWith("/rpc/joe_command_run"));
      // ONE run: an enqueued command is never re-sent (retry_safe is false).
      expect(runs.length).toBe(1);
      expect(runs[0].body.accept_async).toBe(true);
      // The handle's command_id is what was polled, not its job_id.
      const polls = api.requests.filter((x) => x.pathname.endsWith("/rpc/joe_command_output"));
      expect(polls.length).toBeGreaterThan(0);
      for (const poll of polls) {
        expect(poll.body.command_id).not.toBe("9001");
        expect(String(poll.body.command_id)).toMatch(/^[0-9]{19}$/);
      }
    } finally {
      api.stop();
    }
  });

  test("pgai joe explain --instance-id targets the instance directly (no projects_list)", async () => {
    // The direct path: --instance-id makes the joe verbs fully usable with a
    // manual instance id — project resolution is skipped entirely and the id
    // goes on the wire as the given string.
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "explain", "select 1", "--instance-id", "1"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      const run = api.requests.find((x) => x.pathname.endsWith("/rpc/joe_command_run"));
      expect(run?.body).toEqual({ instance_id: "1", command: "explain select 1", accept_async: true });
      expect(api.requests.some((x) => x.pathname.endsWith("/rpc/projects_list"))).toBe(false);
    } finally {
      api.stop();
    }
  });

  test("exec surfaces Joe's response body", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "exec", "create index on users (email)", "--project", "12"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      expect(r.stdout).toContain("CREATE INDEX");
    } finally {
      api.stop();
    }
  });

  test("cold clone exceeds the budget -> resume handle (exit 0), then pgai joe result", async () => {
    const api = startFakeApi();
    const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
    try {
      // cold-db (instance 55) stays `pending`; --budget 0 forces immediate resume.
      const r = await runCliAsync(["joe", "plan", "select 1", "--project", "cold-db", "--budget", "0"], env);
      expect(r.status).toBe(0);
      expect(r.stdout).toContain("resume:");
      expect(r.stdout).toMatch(/pgai joe result \d+/);

      const match = r.stdout.match(/pgai joe result (\d+)/);
      const commandId = match ? match[1] : "";
      // The id is one the fake minted ABOVE 2^53 — it must be the exact string
      // the run rpc returned (a parseInt round-trip would corrupt it).
      expect(commandId).toMatch(/^900719925474099\d+$/);

      // `pgai joe result <id>` still returns pending for the cold instance and
      // exits 1 — the output rpc must receive the id VERBATIM as a string.
      const resumed = await runCliAsync(["joe", "result", commandId], env);
      expect(resumed.status).toBe(1);
      expect(resumed.stderr).toContain("result is not ready");
      const outputReq = api.requests.filter((x) => x.pathname.endsWith("/rpc/joe_command_output")).pop();
      expect(outputReq?.body.command_id).toBe(commandId);

      const jsonRun = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "cold-db", "--budget", "0", "--json"],
        env
      );
      expect(jsonRun.status).toBe(0);
      const jsonResume = JSON.parse(jsonRun.stdout) as {
        command_id: string;
        status: string;
        budget_expired: boolean;
        resume: string;
      };
      expect(jsonResume.budget_expired).toBe(true);
      expect(jsonResume.status).toBe("pending");
      expect(jsonResume.resume).toBe(`pgai joe result ${jsonResume.command_id}`);
    } finally {
      api.stop();
    }
  });

  test("pgai joe result renders a completed command's full output", async () => {
    const api = startFakeApi();
    const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
    try {
      // Complete a command on the warm instance, then re-fetch it by id.
      const run = await runCliAsync(["joe", "plan", "select 1", "--project", "12", "--json"], env);
      expect(run.status).toBe(0);
      const commandId = (JSON.parse(run.stdout) as { command_id: string }).command_id;

      const resumed = await runCliAsync(["joe", "result", commandId], env);
      expect(resumed.status).toBe(0);
      expect(resumed.stdout).toContain("Seq Scan on users");
      expect(resumed.stdout).toContain("stats:");

      const resumedJson = await runCliAsync(["joe", "result", commandId, "--json"], env);
      expect(resumedJson.status).toBe(0);
      const jsonResult = JSON.parse(resumedJson.stdout) as { status: string; plan_text: string };
      expect(jsonResult.status).toBe("ok");
      expect(jsonResult.plan_text).toContain("Seq Scan on users");
    } finally {
      api.stop();
    }
  });

  test("pgai joe result exits 1 for a terminal error (JSON still printed with --json)", async () => {
    const api = startFakeApi();
    const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
    try {
      const human = await runCliAsync(["joe", "result", "424242"], env);
      expect(human.status).toBe(1);
      expect(human.stderr).toContain("ERROR: something failed");

      const asJson = await runCliAsync(["joe", "result", "424242", "--json"], env);
      expect(asJson.status).toBe(1);
      expect((JSON.parse(asJson.stdout) as { status: string }).status).toBe("error");

      const pending = await runCliAsync(["joe", "result", "424244", "--json"], env);
      expect(pending.status).toBe(1);
      expect((JSON.parse(pending.stdout) as { status: string }).status).toBe("pending");
    } finally {
      api.stop();
    }
  });

  test("a terminal error from the one-shot exits 1 with the error message", async () => {
    // A plan against the role-gated instance surfaces the PT403 detail and exits 1.
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "no-role"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(1);
      expect(`${r.stdout}\n${r.stderr}`).toContain("Joe API v2 requires the All Features role");
    } finally {
      api.stop();
    }
  });

  test("a command Joe fails (status=error) exits 1 with the error; --json still prints the row", async () => {
    const api = startFakeApi();
    const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
    try {
      const human = await runCliAsync(["joe", "plan", "select * from nope", "--project", "err-db"], env);
      expect(human.status).toBe(1);
      expect(human.stderr).toContain('ERROR: relation "nope" does not exist');

      const asJson = await runCliAsync(["joe", "plan", "select * from nope", "--project", "err-db", "--json"], env);
      expect(asJson.status).toBe(1);
      const row = JSON.parse(asJson.stdout) as { status: string; error: string };
      expect(row.status).toBe("error");
      expect(row.error).toContain("does not exist");
    } finally {
      api.stop();
    }
  });

  test("a 502-ing output endpoint surfaces the resume handle instead of losing the id", async () => {
    // The run rpc succeeded (valid command id); every output poll 502s. The
    // one-shot must NOT throw the id away — it exits 0 with the resume line,
    // and the id is the exact string the run rpc returned.
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "flaky-db", "--budget", "0.2"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      expect(r.stdout).toContain("resume:");
      const match = r.stdout.match(/pgai joe result (\d+)/);
      expect(match?.[1]).toMatch(/^900719925474099\d+$/);
      // The run rpc really was hit and the polls really did 502.
      expect(api.requests.some((x) => x.pathname.endsWith("/rpc/joe_command_run"))).toBe(true);
      expect(api.requests.some((x) => x.pathname.endsWith("/rpc/joe_command_output"))).toBe(true);
    } finally {
      api.stop();
    }
  });

  test("a terminal 404 on joe result aborts with a legible message", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "result", "111"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("Failed to fetch command output");
      expect(r.stderr).toContain("404");
    } finally {
      api.stop();
    }
  });

  test("budget-expiry resume hint reports the ACTUAL --budget, not the hardcoded default", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "cold-db", "--budget", "0"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      expect(r.stdout).toContain("budget 0s reached");
      expect(r.stdout).not.toContain("budget 25s reached");
    } finally {
      api.stop();
    }
  });

  test("negative --budget is rejected before any network call", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "12", "--budget", "-5"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("--budget must be a non-negative number");
      expect(api.requests.length).toBe(0);
    } finally {
      api.stop();
    }
  });

  test("joe terminate rejects a non-numeric / trailing-garbage pid (no network at all)", async () => {
    // A pid must be a bare positive integer. parseInt() would silently accept
    // "12x"→12, "-5"→-5, "1.5"→1 and terminate a WRONG backend. Those must be
    // a clean, typed rejection that never reaches any rpc.
    const api = startFakeApi();
    try {
      for (const bad of ["0", "12x", "abc", "1.5", "0x10", "  "]) {
        const r = await runCliAsync(
          ["joe", "terminate", bad, "--project", "12"],
          isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
        );
        expect(r.status).toBe(1);
        expect(`${r.stdout}\n${r.stderr}`).toContain("pid must be a positive integer");
      }
      expect(api.requests.length).toBe(0);
    } finally {
      api.stop();
    }
  });

  test("joe describe rejects a variant outside Joe's psql allowlist", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "describe", "users", "--project", "12", "--variant", "\\dx"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(1);
      expect(`${r.stdout}\n${r.stderr}`).toContain("Unsupported describe variant");
      expect(api.requests.length).toBe(0);
    } finally {
      api.stop();
    }
  });

  test("a project without a Joe instance fails with a clear message", async () => {
    const api = startFakeApi();
    try {
      const r = await runCliAsync(
        ["joe", "plan", "select 1", "--project", "no-joe"],
        isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(1);
      expect(`${r.stdout}\n${r.stderr}`).toContain("has no Joe instance");
      expect(api.requests.some((x) => x.pathname.endsWith("/rpc/joe_command_run"))).toBe(false);
    } finally {
      api.stop();
    }
  });

  test("neither --project nor --instance-id fails fast with the targeting hint", () => {
    const r = runCli(["joe", "plan", "select 1"], isolatedEnv({ PGAI_API_KEY: "k" }));
    expect(r.status).toBe(1);
    // Pin the exact message so a wording regression (e.g. dropping --project)
    // fails here rather than passing on a loose substring.
    expect(`${r.stdout}\n${r.stderr}`).toContain(
      "Specify --project <id|alias> or --instance-id <id>."
    );
  });

  test("missing API key fails fast", () => {
    const r = runCli(["joe", "plan", "select 1", "--project", "12"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  describe("Console permalink (#1171)", () => {
    const LINK_OK = "console: https://console.example.com/acme/projects/main-db/sessions/4242/commands/777000";
    const LINK_ERR = "console: https://console.example.com/acme/projects/main-db/sessions/4242/commands/777001";

    test("explain prints `console: <url>` right under the ok header, on stdout", async () => {
      const api = startFakeApi();
      const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
      try {
        const r = await runCliAsync(["joe", "explain", "select * from orders where id = 1", "--project", "linked-db"], env);
        expect(r.status).toBe(0);
        const lines = r.stdout.split("\n");
        expect(lines[0]).toMatch(/^command \d+ · ok$/);
        expect(lines[1]).toBe(LINK_OK);
        expect(r.stdout).toContain("Index Scan using orders_pkey");
        expect(r.stderr).not.toContain("console:");
      } finally {
        api.stop();
      }
    });

    test("--json passes session_id, console_command_id and console_url through and prints no extra line", async () => {
      const api = startFakeApi();
      const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
      try {
        const r = await runCliAsync(["joe", "plan", "select 1", "--project", "linked-db", "--json"], env);
        expect(r.status).toBe(0);
        const row = JSON.parse(r.stdout) as { session_id: string; console_command_id: string; console_url: string };
        expect(row.session_id).toBe("4242");
        expect(row.console_command_id).toBe("777000");
        expect(row.console_url).toBe(LINK_OK.replace("console: ", ""));
        expect(r.stderr).not.toContain("console:");
      } finally {
        api.stop();
      }
    });

    test("a terminal error with a result row prints the link on stderr after the error, stdout empty", async () => {
      const api = startFakeApi();
      const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
      try {
        const r = await runCliAsync(["joe", "explain", "select pg_sleep(99)", "--project", "linked-err-db"], env);
        expect(r.status).toBe(1);
        expect(r.stdout).toBe("");
        const lines = r.stderr.trim().split("\n");
        expect(lines[0]).toMatch(/^command \d+ error: ERROR: canceling statement/);
        expect(lines[1]).toBe(LINK_ERR);

        // --json: the link is in the object on stdout; stderr carries only the error.
        const j = await runCliAsync(["joe", "explain", "select pg_sleep(99)", "--project", "linked-err-db", "--json"], env);
        expect(j.status).toBe(1);
        expect((JSON.parse(j.stdout) as { console_url: string }).console_url).toBe(LINK_ERR.replace("console: ", ""));
        expect(j.stderr).not.toContain("console:");
      } finally {
        api.stop();
      }
    });

    test("pgai joe result prints the link for ok (stdout) and for error (stderr)", async () => {
      const api = startFakeApi();
      const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
      try {
        const okRun = await runCliAsync(["joe", "plan", "select 1", "--project", "linked-db", "--json"], env);
        const okId = (JSON.parse(okRun.stdout) as { command_id: string }).command_id;
        const ok = await runCliAsync(["joe", "result", okId], env);
        expect(ok.status).toBe(0);
        expect(ok.stdout.split("\n")[0]).toBe(`command ${okId} · ok`);
        expect(ok.stdout.split("\n")[1]).toBe(LINK_OK);

        const errRun = await runCliAsync(["joe", "plan", "select 1", "--project", "linked-err-db", "--json"], env);
        const errId = (JSON.parse(errRun.stdout) as { command_id: string }).command_id;
        const err = await runCliAsync(["joe", "result", errId], env);
        expect(err.status).toBe(1);
        expect(err.stdout).toBe("");
        expect(err.stderr.trim().split("\n")[1]).toBe(LINK_ERR);
      } finally {
        api.stop();
      }
    });

    test("no link from an older backend, a null console_url, an error without a row, or a budget-expired run", async () => {
      const api = startFakeApi();
      const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
      try {
        const older = await runCliAsync(["joe", "plan", "select 1", "--project", "main-db"], env);
        expect(older.status).toBe(0);
        expect(`${older.stdout}${older.stderr}`).not.toContain("console:");

        const unset = await runCliAsync(["joe", "plan", "select 1", "--project", "no-console-db"], env);
        expect(unset.status).toBe(0);
        expect(`${unset.stdout}${unset.stderr}`).not.toContain("console:");
        expect(unset.stdout).toContain("Index Scan using orders_pkey");

        const noRow = await runCliAsync(["joe", "result", "424242"], env);
        expect(noRow.status).toBe(1);
        expect(`${noRow.stdout}${noRow.stderr}`).not.toContain("console:");

        const cold = await runCliAsync(["joe", "plan", "select 1", "--project", "cold-db", "--budget", "0"], env);
        expect(cold.status).toBe(0);
        expect(cold.stdout).toContain("resume:");
        expect(`${cold.stdout}${cold.stderr}`).not.toContain("console:");
      } finally {
        api.stop();
      }
    });
  });

  describe("pgprism insights, --llm, pgai plan analyze, and pgai joe add-query", () => {
    const SAMPLE_PLAN_JSON = JSON.stringify([
      {
        Plan: {
          "Node Type": "Sort",
          "Startup Cost": 100.0,
          "Total Cost": 200.0,
          "Plan Rows": 10,
          "Plan Width": 32,
          "Actual Startup Time": 20.0,
          "Actual Total Time": 35.0,
          "Actual Rows": 3000,
          "Actual Loops": 1,
          "Sort Method": "external merge",
          "Sort Space Used": 1024,
          "Sort Space Type": "Disk",
          "Shared Hit Blocks": 80,
          "Shared Read Blocks": 20,
          "Shared I/O Read Time": 5.0,
          Plans: [
            {
              "Node Type": "Seq Scan",
              "Relation Name": "events",
              "Startup Cost": 0.0,
              "Total Cost": 50.0,
              "Plan Rows": 10,
              "Plan Width": 32,
              "Actual Startup Time": 0.1,
              "Actual Total Time": 18.0,
              "Actual Rows": 3000,
              "Actual Loops": 1,
              "Shared Hit Blocks": 80,
              "Shared Read Blocks": 20,
              "Shared I/O Read Time": 5.0,
            },
          ],
        },
        "Planning Time": 0.3,
        "Execution Time": 36.0,
      },
    ]);

    test("pgai plan analyze works completely offline from file and stdin (--json, --llm, default)", () => {
      const dir = mkdtempSync(join(tmpdir(), "pgai-plan-cli-"));
      try {
        const planPath = join(dir, "plan.json");
        writeFileSync(planPath, SAMPLE_PLAN_JSON);

        // No API key, no network — default text mode
        const textRun = runCli(["plan", "analyze", planPath], isolatedEnv());
        expect(textRun.status).toBe(0);
        expect(textRun.stdout).toContain("EXPLAIN ANALYZE");
        expect(textRun.stdout).toContain("Findings (");
        expect(textRun.stdout).toContain("Spilled to temporary disk");

        // --json mode
        const jsonRun = runCli(["plan", "analyze", planPath, "--json"], isolatedEnv());
        expect(jsonRun.status).toBe(0);
        const parsed = JSON.parse(jsonRun.stdout) as {
          is_analyze: boolean;
          execution_time_ms: number;
          diagnostics: Array<{ code: string }>;
          hot_path_ids: string[];
        };
        expect(parsed.is_analyze).toBe(true);
        expect(parsed.execution_time_ms).toBe(36.0);
        expect(parsed.diagnostics.map((d) => d.code)).toContain("disk-spill");
        expect(parsed.hot_path_ids.length).toBeGreaterThan(0);

        // --llm mode from stdin (`-`)
        const llmRun = runCli(["plan", "analyze", "-", "--llm"], isolatedEnv(), SAMPLE_PLAN_JSON);
        expect(llmRun.status).toBe(0);
        expect(llmRun.stdout).toContain("# PostgreSQL execution plan summary");
        expect(llmRun.stdout).toContain("## Findings");

        // Invalid plan exits 1
        const badRun = runCli(["plan", "analyze", "-"], isolatedEnv(), "{invalid json");
        expect(badRun.status).toBe(1);

        // --json and --llm are mutually exclusive across plan analyze, joe plan/explain, and joe result
        const bothPlanAnalyze = runCli(["plan", "analyze", "-", "--json", "--llm"], isolatedEnv(), SAMPLE_PLAN_JSON);
        expect(bothPlanAnalyze.status).toBe(1);
        expect(bothPlanAnalyze.stderr).toContain("Choose either --json or --llm, not both.");

        const envWithKey = isolatedEnv({ PGAI_API_KEY: "k" });
        const bothJoePlan = runCli(["joe", "plan", "select 1", "--project", "rich-db", "--json", "--llm"], envWithKey);
        expect(bothJoePlan.status).toBe(1);
        expect(bothJoePlan.stderr).toContain("Choose either --json or --llm, not both.");

        const bothJoeResult = runCli(["joe", "result", "1", "--json", "--llm"], envWithKey);
        expect(bothJoeResult.status).toBe(1);
        expect(bothJoeResult.stderr).toContain("Choose either --json or --llm, not both.");
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });

    test("pgai joe explain --json includes pgprism insights and --llm prints Markdown", async () => {
      const api = startFakeApi();
      const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
      try {
        const explainJson = await runCliAsync(
          ["joe", "explain", "select * from events order by id", "--project", "rich-db", "--json"],
          env
        );
        expect(explainJson.status).toBe(0);
        const row = JSON.parse(explainJson.stdout) as {
          command_id: string;
          status: string;
          insights?: {
            diagnostics: Array<{ code: string }>;
            timing: { execution_time_ms: number; io_ms: number };
            buffers: { hit_percent: number; total_blocks: number };
            hot_path_ids: string[];
            by_relation: Array<{ name: string }>;
          };
        };
        expect(row.status).toBe("ok");
        expect(row.insights).toBeDefined();
        expect(row.insights!.timing.execution_time_ms).toBe(36.0);
        expect(row.insights!.buffers.total_blocks).toBe(100);
        expect(row.insights!.buffers.hit_percent).toBeCloseTo(80, 1);
        expect(row.insights!.by_relation[0]?.name).toBe("events");
        expect(row.insights!.diagnostics.map((d) => d.code)).toContain("disk-spill");

        const planLlm = await runCliAsync(
          ["joe", "plan", "select * from events", "--project", "rich-db", "--llm"],
          env
        );
        expect(planLlm.status).toBe(0);
        expect(planLlm.stdout).toContain("# PostgreSQL execution plan summary");

        const resultLlm = await runCliAsync(["joe", "result", row.command_id, "--llm"], env);
        expect(resultLlm.status).toBe(0);
        expect(resultLlm.stdout).toContain("# PostgreSQL execution plan summary");
      } finally {
        api.stop();
      }
    });

    test("pgai joe add-query reads @file flags and uploads query + plan + context", async () => {
      const api = startFakeApi();
      const dir = mkdtempSync(join(tmpdir(), "pgai-add-query-"));
      const env = isolatedEnv({ PGAI_API_KEY: "k", PGAI_API_BASE_URL: api.baseUrl });
      try {
        const sqlPath = join(dir, "q.sql");
        const planPath = join(dir, "p.json");
        const tablesPath = join(dir, "tables.json");
        writeFileSync(sqlPath, "SELECT * FROM events ORDER BY id;");
        writeFileSync(planPath, SAMPLE_PLAN_JSON);
        writeFileSync(tablesPath, JSON.stringify([{ name: "events", reltuples: 3000, size: "512 kB" }]));

        const r = await runCliAsync(
          [
            "joe",
            "add-query",
            "--project",
            "main-db",
            "--query",
            `@${sqlPath}`,
            "--plan",
            `@${planPath}`,
            "--pg-version",
            "16.4",
            "--tables-json",
            `@${tablesPath}`,
            "--comment",
            "from cli test",
            "--json",
          ],
          env
        );
        expect(r.status).toBe(0);
        const result = JSON.parse(r.stdout) as { command_id: string; command_link: string };
        expect(result.command_id).toMatch(/^\d+$/);
        expect(result.command_link).toContain(result.command_id);

        const post = api.requests.find((x) => x.pathname.endsWith("/rpc/joe_session_command_post"));
        expect(post).toBeDefined();
        expect(post!.body.query).toBe("SELECT * FROM events ORDER BY id;");
        expect(post!.body.pg_version).toBe("16.4");
        expect(post!.body.context).toEqual({
          source: "cli",
          tables: [{ name: "events", reltuples: 3000, size: "512 kB" }],
        });
        expect(String(post!.body.plan_execution_text)).toContain("Seq Scan on events");
      } finally {
        rmSync(dir, { recursive: true, force: true });
        api.stop();
      }
    });
  });
});
