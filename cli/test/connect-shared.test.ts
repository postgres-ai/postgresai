import { describe, expect, test } from "bun:test";
import { connect, connectStatus, resultLines, stepProgress, type ConnectDeps, type Database } from "../lib/connect";
import { monitoringSteps } from "../lib/deploy";

// platform-all#1378: pgai mon deploy for a trial or Starter org runs the database on
// PostgresAI's shared monitoring machine: no box to place, a free trial to confirm, the
// addresses to allow, the Console dashboards instead of Grafana.

const URL = "postgresql://postgres:adminpw@db.example.com:5432/app?sslmode=require";
const MON = "postgresql://postgres_ai_mon:genpw@db.example.com:5432/app?sslmode=require";
const NAME = "db.example.com/app";
const ALLOW = { ipv4: ["203.0.113.7"], ipv6: ["2001:db8::7"] };
const SHARED_TRIAL = {
  plan: "startup", org_alias: "acme", billed: false, free_slots: { remaining: 0, total: 0 }, subscription: false, quantity: 0,
  price: { amount: 1600, currency: "usd", interval: "month" }, has_payment_method: false, requires_payment_method: false,
  placement: "shared" as const, trial: true, trial_days: 14, allowlist: ALLOW,
};
const CONSOLE = "https://console.postgres.ai/acme/monitoring/instances/i-1/dashboards";

function fake(over: Partial<ConnectDeps> & { createReply?: Record<string, unknown>; rows?: Database[] } = {}) {
  const calls: string[] = [];
  const lines: string[] = [];
  let listed = 0;
  const deps: ConnectDeps = {
    list: async () => { calls.push("list"); return listed++ === 0 ? [] : over.rows ?? []; },
    create: async (body) => {
      calls.push(`create ${JSON.stringify(body)}`);
      return (over.createReply ?? { id: "i-1", name: NAME, status: "placed", shared: true, queued: false, trial: true, allowlist: ALLOW, console_url: CONSOLE }) as never;
    },
    prepare: async (_url, provider, o) => { calls.push(`${o?.check ? "check" : "prepare"} ${provider}`); return o?.check ? { checked: true } : { monitoringUrl: MON }; },
    unprepare: async () => true,
    localStackRunning: () => false,
    clickhouseOrg: async () => { throw new Error("no"); },
    selfHosted: async () => {},
    supabaseStart: async () => { throw new Error("no"); },
    supabaseStatus: async () => { throw new Error("no"); },
    supabaseConnect: async () => { throw new Error("no"); },
    quote: async () => { calls.push("quote"); return SHARED_TRIAL; },
    deployOptions: async () => { calls.push("options"); throw new Error("a shared cluster has no box to place"); },
    billingUrl: (alias) => `https://console.postgres.ai/${alias}/billing`,
    confirm: async (q) => { calls.push(`confirm ${q}`); return false; },
    resetLock: async () => ({ lock_id: "l" }),
    resetUnlock: async () => {},
    sleep: async () => {},
    now: () => Date.now(),
    progress: (e) => lines.push(e.message),
    ...over,
  };
  return { deps, calls, lines };
}

const active = (extra: Partial<Database> = {}): Database => ({
  id: "i-1", name: NAME, provider: "self-managed", status: "active", dashboard_url: null, host_metrics: false,
  shared: true, console_url: CONSOLE, cluster: "db.example.com:5432", database: "app", ...extra,
});

describe("pgai mon deploy on the shared monitoring machine", () => {
  test("L1: at a terminal the free trial is asked for; yes creates it with no box, then the Console dashboards", async () => {
    const f = fake({ confirm: async (q) => { f.calls.push(`confirm ${q}`); return true; }, rows: [active()] });
    const r = await connect(URL, { waitMs: 60_000, vcpus: 2 }, f.deps);
    expect(f.calls).not.toContain("options");
    expect(f.calls).toContain(`confirm Start the free 14-day trial for ${NAME}? (y/N): `);
    const create = f.calls.find((c) => c.startsWith("create "))!;
    expect(create).not.toContain("server_location");
    expect(create).not.toContain('"cloud"');
    expect(f.lines).toContain("Runs on PostgresAI's shared monitoring machine (no box of its own)");
    expect(f.lines).toContain("Free for 14 days on the Starter plan, no card needed");
    // the addresses to allow come before the question (found by story L1)
    const allow = f.lines.findIndex((l) => l.startsWith("Allow these addresses if the database only accepts listed ones:"));
    expect(allow).toBeGreaterThanOrEqual(0);
    expect(f.lines[allow]).toContain("IPv4 203.0.113.7");
    expect(f.lines[allow]).toContain("IPv6 2001:db8::7");
    expect(r).toMatchObject({ status: "ready", shared: true, queued: false, allowlist: ALLOW, console_url: CONSOLE, dashboard_url: null });
    // no box: the progress never says "Monitoring box"
    expect(f.lines.filter((l) => l.startsWith("Monitoring box"))).toEqual([]);
    expect(resultLines(r)).toContain(`  Dashboards:      ${CONSOLE}`);
    expect(resultLines(r)).toContain("  Runs on:         PostgresAI's shared monitoring machine");
  });

  test("L2: no terminal and no --yes: nothing created, says to use --yes", async () => {
    const f = fake();
    const r = await connect(URL, { waitMs: 0, vcpus: 2 }, f.deps);
    expect(f.calls.some((c) => c.startsWith("create "))).toBe(false);
    expect(r).toMatchObject({ status: "action_required", shared: true, trial: true, next: "Re-run with --yes to start the free trial. Nothing was created" });
  });

  test("L6: sslmode=disable is refused before the database is probed, prepared, or anything is created (found by story L6)", async () => {
    const f = fake({});
    const r = await connect(URL.replace("sslmode=require", "sslmode=disable"), { waitMs: 60_000, yes: true, vcpus: 2 }, f.deps);
    expect(r).toMatchObject({ status: "failed", shared: true });
    expect(r.next).toContain("sslmode=disable is not allowed");
    // rejected BEFORE prepare(check: true) opens any plaintext connection
    expect(f.calls.filter((c) => c.startsWith("check") || c.startsWith("prepare") || c.startsWith("create"))).toEqual([]);
  });

  test("P1-2: sslmode=allow, prefer, duplicate, encoded key, and query with ? are rejected before DB probe", async () => {
    for (const [qs, expected] of [
      ["sslmode=allow", "sslmode=allow"],
      ["sslmode=prefer", "sslmode=prefer"],
      ["sslmode=require&sslmode=disable", "sslmode=disable"],
      ["application_name=a?b&sslmode=disable", "sslmode=disable"],
      ["%73slmode=disable", "sslmode=disable"],
    ] as const) {
      const f = fake({
        prepare: async () => { throw new Error("must not connect over plaintext"); },
      });
      const r = await connect(URL.replace("sslmode=require", qs), { waitMs: 0, yes: true, vcpus: 2 }, f.deps);
      expect(r).toMatchObject({ status: "failed", shared: true });
      expect(r.next).toContain(`${expected} is not allowed`);
    }
  });

  test("L4: --cloud and --location are said to be ignored, and not sent", async () => {
    const f = fake({ rows: [active()] });
    await connect(URL, { waitMs: 60_000, vcpus: 2, yes: true, cloud: "hetzner", location: "fsn1" }, f.deps);
    expect(f.lines).toContain("--cloud and --location ignored: Starter and trial databases run on the shared monitoring machine");
    const create = f.calls.find((c) => c.startsWith("create "))!;
    expect(create).not.toContain("fsn1");
    expect(create).not.toContain("hetzner");
  });

  test("L5: --ip-first shows the addresses and creates nothing without probing an unreachable DB (exit 3)", async () => {
    const f = fake({
      prepare: async () => { throw new Error("getaddrinfo ENOTFOUND example.invalid"); },
      verifyTls: async () => { throw new Error("ETIMEDOUT firewalled DB"); },
    });
    const r = await connect(`${URL}&channel_binding=require`, { waitMs: 0, vcpus: 2, yes: true, ipFirst: true }, f.deps);
    expect(f.calls.some((c) => c.startsWith("check") || c.startsWith("create ") || c.startsWith("prepare "))).toBe(false);
    expect(r).toMatchObject({ status: "action_required", step: "allow_shared", allowlist: ALLOW });
    expect(resultLines(r)).toEqual([
      "Allow these addresses if the database only accepts listed ones:", "  IPv4 203.0.113.7", "  IPv6 2001:db8::7",
      "Nothing was created. Allow these addresses on the database, then re-run pgai mon deploy without --ip-first",
    ]);
  });

  test("P1-2: --ip-first without a database URL prints shared allowlist and exits 0 (status ready)", async () => {
    const f = fake({
      prepare: async () => { throw new Error("must not touch DB"); },
    });
    const r = await connect("", { waitMs: 0, ipFirst: true }, f.deps);
    expect(f.calls).toEqual(["quote"]);
    expect(r).toMatchObject({ status: "ready", step: "allow_shared", shared: true, allowlist: ALLOW });
    expect(resultLines(r)).toEqual([
      "Allow these addresses if the database only accepts listed ones:", "  IPv4 203.0.113.7", "  IPv6 2001:db8::7",
      "Allow these addresses on your database, then run pgai mon deploy <database-url>",
    ]);
  });

  test("P1-2: --ip-first without a URL on a dedicated plan asks for the database URL", async () => {
    const f = fake({
      quote: async (_c, _cl, plan) => {
        f.calls.push(`quote:${plan ?? ""}`);
        return { ...SHARED_TRIAL, plan: "scale", placement: "dedicated" as const, trial: false, allowlist: undefined };
      },
    });
    const r = await connect("", { waitMs: 0, ipFirst: true, plan: "scale" }, f.deps);
    expect(f.calls).toEqual(["quote:scale"]);
    expect(r.status).toBe("action_required");
    expect(r.next).toContain("pgai mon deploy <database-url> --ip-first");
  });

  test("P1-2: --plan scale forces dedicated-box flow and sends software_plan=scale; --plan starter maps to startup; invalid rejected", async () => {
    const seenPlans: Array<string | undefined> = [];
    const f = fake({
      quote: async (_c, _cl, plan) => {
        seenPlans.push(plan);
        return { ...SHARED_TRIAL, plan: "scale", placement: "dedicated" as const, trial: false, billed: true, has_payment_method: true, allowlist: undefined };
      },
      deployOptions: async () => {
        f.calls.push("options");
        return { choice: { cloud: "aws", location: "us-east-1", reason: "default", reason_text: "default" }, clouds: [{ code: "aws", name: "AWS", locations: [{ code: "us-east-1", name: "us-east-1" }] }] } as never;
      },
      createReply: { id: "i-2", name: NAME, status: "launch_requested" },
      rows: [{ id: "i-2", name: NAME, provider: "self-managed", status: "active", dashboard_url: "https://g.example", host_metrics: false, cluster: "db.example.com:5432", database: "app" }],
    });
    const r = await connect(URL, { waitMs: 60_000, yes: true, vcpus: 2, plan: "scale" }, f.deps);
    expect(seenPlans).toEqual(["scale"]);
    expect(f.calls).toContain("options");
    const create = f.calls.find((c) => c.startsWith("create "))!;
    expect(create).toContain('"software_plan":"scale"');
    expect(r.status).toBe("ready");

    // --plan starter normalizes to startup
    const starterPlans: Array<string | undefined> = [];
    const fs2 = fake({
      quote: async (_c, _cl, plan) => { starterPlans.push(plan); return SHARED_TRIAL; },
      rows: [active()],
    });
    await connect(URL, { waitMs: 60_000, yes: true, vcpus: 2, plan: "starter" }, fs2.deps);
    expect(starterPlans).toEqual(["startup"]);
    expect(fs2.calls.find((c) => c.startsWith("create "))!).toContain('"software_plan":"startup"');

    // Invalid plan rejected
    await expect(connect(URL, { waitMs: 0, plan: "bogus" }, fake().deps)).rejects.toThrow("--plan must be starter or scale");
  });

  test("L7: a full machine queues the database and returns at once (exit 0)", async () => {
    const f = fake({
      quote: async () => ({ ...SHARED_TRIAL, placement: "queued" as const }),
      createReply: { id: "i-1", name: NAME, status: "queued", shared: true, queued: true, trial: true, allowlist: ALLOW, console_url: CONSOLE },
    });
    const r = await connect(URL, { waitMs: 60_000, vcpus: 2, yes: true }, f.deps);
    expect(f.lines[0]).toBe("Runs on PostgresAI's shared monitoring machine, which is full right now: it starts as soon as a slot frees");
    expect(r).toMatchObject({ status: "in_progress", queued: true, shared: true, next: "pgai mon instances watch i-1" });
    expect(resultLines(r)[0]).toContain("is in line for PostgresAI's shared monitoring machine");
  });

  test("a re-run on a queued database returns at once, not after the wait (REV !626)", async () => {
    const f = fake({ list: async () => [active({ status: "queued" })] });
    const t0 = Date.now();
    let slept = 0;
    f.deps.sleep = async () => { slept++; };
    const r = await connect(URL, { waitMs: 20 * 60_000, vcpus: 2, yes: true }, f.deps);
    expect(r).toMatchObject({ status: "in_progress", queued: true, shared: true });
    expect(r.next).not.toContain("Still in progress");
    expect(slept).toBe(0);
    expect(Date.now() - t0).toBeLessThan(5_000);
  });

  test("trials switched off: says so, and asks for a card (found by story C16)", async () => {
    const f = fake({});
    f.deps.quote = async () => ({ ...(await fake({}).deps.quote()), trial: false, trial_state: "paused", requires_payment_method: true }) as never;
    const r = await connect(URL, { waitMs: 60_000, yes: true, vcpus: 2 }, f.deps);
    expect(r.status).toBe("action_required");
    expect(r.next).toStartWith("New free trials are paused right now. ");
    expect(f.calls.filter((c) => c.startsWith("create"))).toEqual([]);
  });

  test("a paid Starter cluster (no trial) shows its price and asks as for any billed box", async () => {
    const f = fake({ quote: async () => ({ ...SHARED_TRIAL, trial: false, billed: true, has_payment_method: true, subscription: true, quantity: 1 }) });
    const r = await connect(URL, { waitMs: 0, vcpus: 2 }, f.deps);
    expect(f.calls.some((c) => c.startsWith("confirm Provision"))).toBe(true);
    expect(r).toMatchObject({ status: "action_required", shared: true });
    expect(f.calls.some((c) => c.startsWith("create "))).toBe(false);
  });

  test("list and watch: queued is progress; degraded is the user's to fix, with why", () => {
    expect(connectStatus(active({ status: "queued" }))).toMatchObject({ status: "in_progress", queued: true });
    expect(connectStatus(active({ degraded: true, degraded_cause: "connection refused: the database does not allow the shared machine's addresses" })))
      .toMatchObject({ status: "action_required", next: `PostgresAI can't collect from ${NAME}: connection refused: the database does not allow the shared machine's addresses` });
  });

  test("the terminal's step list and notes say no box on the shared machine (found by story L1)", () => {
    expect(monitoringSteps("self-managed", true).map((x) => x.label).join(" | ")).not.toContain("box");
    expect(monitoringSteps("supabase", true)[0].label).toBe("Connect Supabase");
    let madeShared: boolean | undefined;
    const notes: string[] = [];
    const view = { start() {}, advance() {}, log() {}, setNote(n: string) { notes.push(n); } };
    const p = stepProgress({ json: false, tty: true, makeView: (shared) => { madeShared = shared; return view as never; },
      writeLine: () => {}, writeEvent: () => {} });
    p.progress({ event: "preparing", elapsed_s: 0, message: "Runs on PostgresAI's shared monitoring machine (no box of its own)", shared: true });
    p.progress({ event: "billing", elapsed_s: 0, message: "Free for 14 days on the Starter plan, no card needed" });
    p.progress({ event: "box", elapsed_s: 9, message: "Monitoring: ready", state: "active", id: "i-1" });
    expect(madeShared).toBe(true);
    expect(notes).toEqual(["monitoring: ready"]);
  });

  test("P1-2 & P2-4: CLI --ip-first without URL exits 0 with allowlist, --help and MCP deploy_monitoring document shared machine", async () => {
    const { spawnSync } = await import("node:child_process");
    const fs = await import("node:fs");
    const path = await import("node:path");
    const { handleToolCall } = await import("../lib/mcp-server");
    const cliDir = path.resolve(import.meta.dir, "..");

    // --help mentions shared machine, 14-day free trial, --plan, --ip-first, allow_shared, console_url, sslmode=require
    const help = spawnSync(process.execPath, ["bin/postgres-ai.ts", "mon", "deploy", "--help"], {
      cwd: cliDir,
      encoding: "utf8",
    });
    expect(help.status).toBe(0);
    const helpText = help.stdout.replace(/\s+/g, " ");
    for (const needle of ["shared monitoring machine", "14-day free trial", "--plan", "--ip-first", "allow_shared", "console_url", "sslmode=require"]) {
      expect(helpText).toContain(needle);
    }

    // MCP deploy_monitoring tool definition mentions shared machine, 14-day free trial, plan, allow_shared, console_url, sslmode=require
    const mcpSrc = fs.readFileSync(path.join(cliDir, "lib/mcp-server.ts"), "utf8");
    const deployIdx = mcpSrc.indexOf('name: "deploy_monitoring"');
    const deployBlock = mcpSrc.slice(deployIdx, mcpSrc.indexOf('name: "list_reports"', deployIdx));
    for (const needle of ["shared monitoring machine", "14-day free trial", "allow_shared", "console_url", "sslmode=require", "plan:"]) {
      expect(deployBlock).toContain(needle);
    }

    // Live mock server: CLI --ip-first without URL exits 0; MCP ip_first without database_url returns allow_shared
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      async fetch(req) {
        const p = new globalThis.URL(req.url).pathname;
        if (p.endsWith("/rpc/cloud_monitoring_quote")) return Response.json(SHARED_TRIAL);
        if (p.endsWith("/rpc/cloud_monitoring_list")) return Response.json([]);
        return new Response("not found", { status: 404 });
      },
    });
    try {
      const proc = Bun.spawn(
        [process.execPath, "bin/postgres-ai.ts", "--api-key", "test_tok_1", "--api-base-url", `http://127.0.0.1:${server.port}`, "mon", "deploy", "--ip-first", "--json"],
        { cwd: cliDir, stdout: "pipe", stderr: "pipe" },
      );
      const [exitCode, stdout] = await Promise.all([proc.exited, new Response(proc.stdout).text()]);
      expect(exitCode).toBe(0);
      const parsed = JSON.parse(stdout);
      expect(parsed).toMatchObject({ status: "ready", step: "allow_shared", shared: true, allowlist: ALLOW });

      const mcp = await handleToolCall(
        { params: { name: "deploy_monitoring", arguments: { ip_first: true } } },
        { apiKey: "test_tok_1", apiBaseUrl: `http://127.0.0.1:${server.port}`, uiBaseUrl: "https://console.example" },
      );
      expect(mcp.isError).toBe(false);
      expect(JSON.parse(mcp.content[0].text)).toMatchObject({ status: "ready", step: "allow_shared", shared: true, allowlist: ALLOW });
    } finally {
      server.stop(true);
    }
  });

  test("R1-1: PrivateLink and Supabase refuse --plan cleanly; #fragment weak sslmode rejected", async () => {
    // 1. weakSslmode rejects trailing #fragment before DB probe
    const frag = fake({
      prepare: async () => { throw new Error("prepare must not be called for #fragment weak sslmode"); },
    });
    const rFrag = await connect("postgresql://postgres:adminpw@db.example.com:5432/app?sslmode=disable#foo", { waitMs: 0, yes: true }, frag.deps);
    expect(rFrag).toMatchObject({ status: "failed", shared: true });
    expect(rFrag.next).toContain("sslmode=disable is not allowed");
    expect(frag.calls.filter((c) => c.startsWith("check") || c.startsWith("prepare"))).toEqual([]);

    // 2. PrivateLink refuses --plan starter and --plan scale cleanly before quoting or provisioning
    const rdsUrl = "postgresql://postgres:adminpw@mydb.abc123def456.us-east-1.rds.amazonaws.com:5432/app?sslmode=require";
    for (const p of ["starter", "scale"]) {
      const pl = fake({
        rdsProvision: async () => { throw new Error("rdsProvision must not be called"); },
      });
      const rPl = await connect(rdsUrl, { waitMs: 0, privatelink: true, plan: p, yes: true }, pl.deps);
      expect(rPl.status).toBe("action_required");
      expect(rPl.next).toContain("--plan is not supported for AWS PrivateLink deploys yet");
      expect(pl.calls).toEqual([]);
    }

    // 3. Supabase CLI refuses --plan scale and --plan starter cleanly (URL and --supabase-project paths)
    const sbUrl = "postgresql://postgres:pw@db.abcdefghijklmnopqrst.supabase.co:5432/postgres";
    for (const p of ["scale", "starter"]) {
      const sb = fake();
      const rSb = await connect(sbUrl, { waitMs: 0, plan: p, yes: true }, sb.deps);
      expect(rSb.status).toBe("action_required");
      expect(rSb.next).toContain("--plan is not supported for Supabase CLI deploys yet");
      expect(sb.calls).toEqual([]);
    }
    const sbProj = fake();
    const rSbProj = await connect("", { waitMs: 0, provider: "supabase", supabaseProject: "abcdefghijklmnopqrst", plan: "scale", yes: true }, sbProj.deps);
    expect(rSbProj.status).toBe("action_required");
    expect(rSbProj.next).toContain("--plan is not supported for Supabase CLI deploys yet");
    expect(sbProj.calls).toEqual([]);
  });
});
