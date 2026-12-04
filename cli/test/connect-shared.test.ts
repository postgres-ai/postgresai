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

  test("L6: sslmode=disable is refused before the database is prepared or anything is created (found by story L6)", async () => {
    const f = fake({});
    const r = await connect(URL.replace("sslmode=require", "sslmode=disable"), { waitMs: 60_000, yes: true, vcpus: 2 }, f.deps);
    expect(r).toMatchObject({ status: "failed", shared: true });
    expect(r.next).toContain("sslmode=disable is not allowed");
    // (a read-only connection check runs first; nothing is prepared or created)
    expect(f.calls.filter((c) => c.startsWith("prepare") || c.startsWith("create"))).toEqual([]);
  });

  test("L4: --cloud and --location are said to be ignored, and not sent", async () => {
    const f = fake({ rows: [active()] });
    await connect(URL, { waitMs: 60_000, vcpus: 2, yes: true, cloud: "hetzner", location: "fsn1" }, f.deps);
    expect(f.lines).toContain("--cloud and --location ignored: Starter and trial databases run on the shared monitoring machine");
    const create = f.calls.find((c) => c.startsWith("create "))!;
    expect(create).not.toContain("fsn1");
    expect(create).not.toContain("hetzner");
  });

  test("L5: --ip-first shows the addresses and creates nothing (exit 3)", async () => {
    const f = fake();
    const r = await connect(URL, { waitMs: 0, vcpus: 2, yes: true, ipFirst: true }, f.deps);
    expect(f.calls.some((c) => c.startsWith("create ") || c.startsWith("prepare "))).toBe(false);
    expect(r).toMatchObject({ status: "action_required", step: "allow_shared", allowlist: ALLOW });
    expect(resultLines(r)).toEqual([
      "Allow these addresses if the database only accepts listed ones:", "  IPv4 203.0.113.7", "  IPv6 2001:db8::7",
      "Nothing was created. Allow these addresses on the database, then re-run pgai mon deploy without --ip-first",
    ]);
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
});
