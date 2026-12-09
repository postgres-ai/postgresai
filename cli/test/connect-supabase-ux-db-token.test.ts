import { describe, expect, test } from "bun:test";
import { connect, stepProgress, type ConnectDeps, type Database, type DeployOptions, type ProgressEvent, type Quote } from "../lib/connect";
import { HttpStatusError } from "../lib/util";

const REF = "abcdefghijklmnopqrst";
const SB = `postgresql://postgres:secretpw@db.${REF}.supabase.co:5432/postgres`;
const SB_NAME = `db.${REF}.supabase.co/postgres`;
const SB_PUBLIC = `postgresql://db.${REF}.supabase.co:5432/postgres`;
const AUTH_RO = "https://api.supabase.com/v1/oauth/authorize?client_id=ro-client&state=s1";
const AUTH_FULL = "https://api.supabase.com/v1/oauth/authorize?client_id=full-client&state=s2";

const SHARED_TRIAL_QUOTE: Quote = {
  plan: "startup",
  org_alias: "acme",
  billed: false,
  subscription: false,
  quantity: 0,
  price: { amount: 1600, currency: "usd", interval: "month" },
  placement: "shared",
  trial: true,
  trial_days: 14,
  free_slots: { remaining: 0, total: 0 },
  has_payment_method: false,
  requires_payment_method: false,
  allowlist: { ipv4: ["203.0.113.10/32"], ipv6: ["2001:db8::10/128"] },
};

const SCALE_TRIAL_QUOTE: Quote = {
  plan: "scale",
  org_alias: "acme",
  billed: false,
  subscription: false,
  quantity: 0,
  price: { amount: 51200, currency: "usd", interval: "month" },
  placement: "dedicated",
  trial: true,
  trial_days: 14,
  free_slots: { remaining: 0, total: 0 },
  has_payment_method: false,
  requires_payment_method: false,
};

const PAID_QUOTE: Quote = {
  plan: "scale",
  org_alias: "acme",
  billed: true,
  subscription: false,
  quantity: 0,
  placement: "dedicated",
  price: { amount: 51200, currency: "usd", interval: "month" },
  free_slots: { remaining: 0, total: 0 },
  has_payment_method: true,
  requires_payment_method: false,
};

const DEPLOY_OPTS: DeployOptions = {
  clouds: [{ code: "aws", label: "AWS", available: true }],
  locations: { aws: [{ code: "us-east-1", label: "US East (N. Virginia)", world_part: "North America" }] },
  choice: { cloud: "aws", cloud_label: "AWS", location: "us-east-1", location_label: "US East (N. Virginia)", reason: "database_region", reason_text: "same region as your database" },
  error: null,
};

function makeRow(status: string | null, extra: Partial<Database> = {}): Database {
  return {
    id: "i-1",
    name: SB_NAME,
    provider: "supabase",
    cluster: `db.${REF}.supabase.co:5432`,
    database: "postgres",
    status,
    dashboard_url: null,
    host_metrics: false,
    ...extra,
  };
}

function makeRig(over: Partial<ConnectDeps> = {}) {
  const calls: string[] = [];
  const events: ProgressEvent[] = [];
  const rows: (Database | undefined)[] = [undefined, makeRow("placed", { shared: true, console_url: "https://console.postgres.ai/acme/monitoring/instances/i-1/dashboards" })];
  let listIdx = 0;
  let pollIdx = 0;
  let clock = 0;
  const statuses: { status: "pending" | "connected" | "error"; error?: string }[] = [{ status: "connected" }];

  const deps: ConnectDeps = {
    list: async () => {
      calls.push("list");
      const r = rows[Math.min(listIdx++, rows.length - 1)];
      return r ? [r] : [];
    },
    create: async () => { throw new Error("unexpected create"); },
    prepare: async () => { throw new Error("unexpected prepare"); },
    unprepare: async () => false,
    localStackRunning: () => false,
    clickhouseOrg: async () => { throw new Error("unexpected clickhouseOrg"); },
    selfHosted: async () => { throw new Error("unexpected selfHosted"); },
    supabaseStart: async (dbUrl, opts) => {
      calls.push(`start ${dbUrl}${opts?.fullAccess ? " full" : ""}`);
      return { connected: true, project_ref: REF };
    },
    supabaseStatus: async (id) => {
      calls.push(`status ${id}`);
      return statuses[Math.min(pollIdx++, statuses.length - 1)]!;
    },
    supabaseConnect: async (body) => {
      calls.push(`connect ${JSON.stringify(body)}`);
      return {
        id: "i-1",
        name: SB_NAME,
        status: "placed",
        shared: true,
        queued: false,
        console_url: "https://console.postgres.ai/acme/monitoring/instances/i-1/dashboards",
        allowlist: { ipv4: ["203.0.113.10/32"], ipv6: ["2001:db8::10/128"] },
      };
    },
    quote: async () => {
      calls.push("quote");
      return SHARED_TRIAL_QUOTE;
    },
    billingUrl: (org) => `https://console.postgres.ai/${org}/billing`,
    confirm: async (q) => {
      calls.push(`confirm ${q}`);
      return false;
    },
    choosePlace: async () => {
      calls.push("choosePlace");
      return false;
    },
    deployOptions: async () => {
      calls.push("deployOptions");
      return DEPLOY_OPTS;
    },
    openUrl: (u) => {
      calls.push(`open ${u}`);
    },
    resetLock: async () => ({ lock_id: "l" }),
    resetUnlock: async () => {},
    sleep: async (ms) => { clock += ms; calls.push("sleep"); },
    now: () => clock,
    progress: (e) => { events.push(e); },
    ...over,
  };
  return { deps, calls, events, statuses };
}

describe("Supabase CLI deploy: zero hidden post-browser step & read-only DB Token Access (#593)", () => {
  test("1a: shared-machine Starter trial after browser OAuth skips placeBox & confirm and forwards shared fields", async () => {
    const r = makeRig({
      supabaseStart: async (dbUrl) => {
        r.calls.push(`start ${dbUrl}`);
        return { auth_url: AUTH_RO, session_id: "sess-ro-1" };
      },
    });
    const result = await connect(SB, { waitMs: 60_000 }, r.deps);
    expect(result.status).toBe("action_required"); // waitMs elapsed while placed (waiting for active)
    expect(result.id).toBe("i-1");
    expect(result.shared).toBe(true);
    expect(result.console_url).toBe("https://console.postgres.ai/acme/monitoring/instances/i-1/dashboards");
    expect(result.allowlist).toEqual({ ipv4: ["203.0.113.10/32"], ipv6: ["2001:db8::10/128"] });
    expect(r.calls).not.toContain("deployOptions");
    expect(r.calls).not.toContain("choosePlace");
    expect(r.calls.some((c) => c.startsWith("confirm "))).toBe(false);
    expect(r.calls).toContain(`connect ${JSON.stringify({ project_ref: REF })}`);
  });

  test("1b: dedicated Scale 14-day trial after browser OAuth proceeds without blocking on choosePlace/confirm", async () => {
    const r = makeRig({
      supabaseStart: async (dbUrl) => {
        r.calls.push(`start ${dbUrl}`);
        return { auth_url: AUTH_RO, session_id: "sess-scale-1" };
      },
      quote: async () => {
        r.calls.push("quote");
        return SCALE_TRIAL_QUOTE;
      },
      supabaseConnect: async (body) => {
        r.calls.push(`connect ${JSON.stringify(body)}`);
        return { id: "i-1", name: SB_NAME, status: "launch_requested" };
      },
      list: async () => {
        r.calls.push("list");
        return r.calls.some((c) => c.startsWith("connect ")) ? [makeRow("active")] : [];
      },
    });
    const result = await connect(SB, { plan: "scale", waitMs: 60_000 }, r.deps);
    expect(result.status).toBe("ready");
    expect(r.calls).toContain("deployOptions");
    expect(r.calls).not.toContain("choosePlace");
    expect(r.calls.some((c) => c.startsWith("confirm "))).toBe(false);
  });

  test("1c: billed (paid) deploy after browser OAuth STILL asks for confirmation before charging", async () => {
    const r = makeRig({
      supabaseStart: async (dbUrl) => {
        r.calls.push(`start ${dbUrl}`);
        return { auth_url: AUTH_RO, session_id: "sess-paid-1" };
      },
      quote: async () => {
        r.calls.push("quote");
        return PAID_QUOTE;
      },
    });
    const result = await connect(SB, { plan: "scale", waitMs: 60_000 }, r.deps);
    expect(result.status).toBe("action_required");
    expect(r.calls).toContain("choosePlace");
    expect(r.calls.some((c) => c.startsWith("connect "))).toBe(false);
  });

  test("1d: already-connected shared-machine trial skips deployOptions/placeBox and confirms trial only", async () => {
    const r = makeRig();
    const result = await connect(SB, { waitMs: 0 }, r.deps);
    expect(result.status).toBe("action_required");
    expect(r.calls).not.toContain("deployOptions");
    expect(r.calls).not.toContain("choosePlace");
    expect(r.calls.some((c) => c.startsWith("confirm Start the free 14-day trial"))).toBe(true);
  });

  test("2a: ssl_confirmation_required in agent/non-interactive mode returns clear action_required with --confirm-ssl-enforcement", async () => {
    const sslErr = async () => {
      throw new HttpStatusError(
        "Enabling Database Token Access turns on SSL enforcement for this project.",
        412,
        undefined,
        "ssl_confirmation_required",
      );
    };
    const rAgent = makeRig({ supabaseConnect: sslErr });
    const agentRes = await connect(SB, { waitMs: 0, yes: true, agent: true }, rAgent.deps);
    expect(agentRes.status).toBe("action_required");
    expect(agentRes.step).toBe("confirm_ssl_enforcement");
    expect(agentRes.next).toContain("confirm_ssl_enforcement: true");
    expect(agentRes.next).toContain("pg_monitor: true");

    const rCli = makeRig({ supabaseConnect: sslErr });
    const cliRes = await connect(SB, { waitMs: 0, yes: true }, rCli.deps);
    expect(cliRes.status).toBe("action_required");
    expect(cliRes.step).toBe("confirm_ssl_enforcement");
    expect(cliRes.next).toContain("--confirm-ssl-enforcement");
    expect(cliRes.next).toContain("--pg-monitor");
  });

  test("2b: --confirm-ssl-enforcement passes confirm_ssl_enforcement: true to supabaseConnect", async () => {
    const r = makeRig();
    const result = await connect(SB, { waitMs: 0, yes: true, confirmSslEnforcement: true }, r.deps);
    expect(result.status).toBe("in_progress");
    expect(r.calls).toContain(`connect ${JSON.stringify({ project_ref: REF, confirm_ssl_enforcement: true })}`);
  });

  test("2c: interactive TTY ssl_confirmation_required prompt confirms and retries with confirm_ssl_enforcement: true", async () => {
    let attempts = 0;
    const r = makeRig({
      ask: async (q) => {
        r.calls.push(`ask ${q}`);
        return "y";
      },
      list: async () => {
        r.calls.push("list");
        return attempts >= 2 ? [makeRow("active", { shared: true })] : [];
      },
      supabaseConnect: async (body) => {
        r.calls.push(`connect ${JSON.stringify(body)}`);
        if (++attempts === 1) {
          throw new HttpStatusError(
            "Enabling Database Token Access turns on SSL enforcement for this project.",
            412,
            undefined,
            "ssl_confirmation_required",
          );
        }
        return { id: "i-1", name: SB_NAME, status: "placed", shared: true };
      },
    });
    const result = await connect(SB, { waitMs: 60_000, yes: true }, r.deps);
    expect(result.status).toBe("ready");
    expect(r.calls).toContain(`connect ${JSON.stringify({ project_ref: REF, confirm_ssl_enforcement: true })}`);
  });

  test("2d: full_access_required triggers full-access OAuth upgrade on TTY and retries supabaseConnect", async () => {
    let connectAttempts = 0;
    const r = makeRig({
      supabaseStart: async (dbUrl, opts) => {
        r.calls.push(`start ${dbUrl}${opts?.fullAccess ? " full" : ""}`);
        return opts?.fullAccess
          ? { auth_url: AUTH_FULL, session_id: "sess-full-1" }
          : { connected: true, project_ref: REF };
      },
      list: async () => {
        r.calls.push("list");
        return connectAttempts >= 2 ? [makeRow("active", { shared: true })] : [];
      },
      supabaseConnect: async (body) => {
        r.calls.push(`connect ${JSON.stringify(body)}`);
        if (++connectAttempts === 1) {
          throw new HttpStatusError(
            "Database Token Access requires Postgres 17.6.1.081 or later.",
            409,
            undefined,
            "full_access_required",
          );
        }
        return { id: "i-1", name: SB_NAME, status: "placed", shared: true };
      },
    });
    const result = await connect(SB, { waitMs: 60_000, yes: true }, r.deps);
    expect(result.status).toBe("ready");
    expect(r.calls).toContain(`start ${SB_PUBLIC} full`);
    expect(r.calls).toContain(`open ${AUTH_FULL}`);
    expect(connectAttempts).toBe(2);
  });

  test("2e: --pg-monitor passes fullAccess: true to supabaseStart and use_pg_monitor: true to supabaseConnect", async () => {
    const r = makeRig();
    const result = await connect(SB, { waitMs: 0, yes: true, pgMonitor: true }, r.deps);
    expect(result.status).toBe("in_progress");
    expect(r.calls).toContain(`start ${SB_PUBLIC} full`);
    expect(r.calls).toContain(`connect ${JSON.stringify({ project_ref: REF, use_pg_monitor: true })}`);
  });

  test("1e: non-interactive CLI (--json --wait 5, no TTY prompts) does NOT auto-confirm unbilled trial and returns step full_access_required instead of hanging", async () => {
    const r = makeRig({
      ask: undefined,
      choosePlace: undefined,
      openUrl: undefined,
      supabaseStart: async (dbUrl) => {
        r.calls.push(`start ${dbUrl}`);
        return { auth_url: AUTH_RO, session_id: "sess-ro-1" };
      },
    });
    const res = await connect(SB, { waitMs: 60_000 }, r.deps);
    expect(res.status).toBe("action_required");
    expect(r.calls.some((c) => c.startsWith("connect "))).toBe(false);

    // With --yes, non-interactive CLI returns step: "full_access_required" instead of opening OAuth.
    const rFull = makeRig({
      ask: undefined,
      choosePlace: undefined,
      openUrl: undefined,
      supabaseConnect: async () => {
        throw new HttpStatusError("PG 15 requires full access", 409, undefined, "full_access_required");
      },
    });
    const fullRes = await connect(SB, { waitMs: 60_000, yes: true }, rFull.deps);
    expect(fullRes.status).toBe("action_required");
    expect(fullRes.step).toBe("full_access_required");
    expect(rFull.calls).not.toContain(`start ${SB_PUBLIC} full`);
  });

  test("2f: interactive [p] at ssl_confirmation_required switches to use_pg_monitor and completes full-access upgrade", async () => {
    let connectAttempt = 0;
    const r = makeRig({
      ask: async (q) => {
        r.calls.push(`ask ${q}`);
        return "p";
      },
      supabaseStart: async (dbUrl, opts) => {
        r.calls.push(`start ${dbUrl}${opts?.fullAccess ? " full" : ""}`);
        return opts?.fullAccess
          ? { auth_url: AUTH_FULL, session_id: "sess-full-p" }
          : { connected: true, project_ref: REF };
      },
      list: async () => {
        r.calls.push("list");
        return connectAttempt >= 3 ? [makeRow("active", { shared: true })] : [];
      },
      supabaseConnect: async (body) => {
        r.calls.push(`connect ${JSON.stringify(body)}`);
        connectAttempt++;
        if (connectAttempt === 1) {
          throw new HttpStatusError("SSL is off", 412, undefined, "ssl_confirmation_required");
        }
        if (connectAttempt === 2) {
          throw new HttpStatusError("pg_monitor needs full access", 409, undefined, "full_access_required");
        }
        return { id: "i-1", name: SB_NAME, status: "placed", shared: true };
      },
    });
    const result = await connect(SB, { waitMs: 60_000, yes: true }, r.deps);
    expect(result.status).toBe("ready");
    expect(r.calls).toContain(`connect ${JSON.stringify({ project_ref: REF, use_pg_monitor: true })}`);
    expect(r.calls).toContain(`start ${SB_PUBLIC} full`);
    expect(connectAttempt).toBe(3);
  });

  test("2g: ssl_confirmation_required when confirmSslEnforcement is already true exits with action_required instead of looping", async () => {
    let askCount = 0;
    const r = makeRig({
      ask: async () => { askCount++; return "y"; },
      supabaseConnect: async () => {
        throw new HttpStatusError("SSL still off", 412, undefined, "ssl_confirmation_required");
      },
    });
    const res = await connect(SB, { waitMs: 60_000, yes: true, confirmSslEnforcement: true }, r.deps);
    expect(res.status).toBe("action_required");
    expect(res.step).toBe("confirm_ssl_enforcement");
    expect(askCount).toBe(0);
  });

  test("2h: stepProgress logs auth_url above the steps when view is already active after billing", () => {
    const logged: string[] = [];
    const lines: string[] = [];
    const sp = stepProgress({
      json: false,
      tty: true,
      makeView: () => ({
        start: () => {},
        stop: () => {},
        advance: () => {},
        complete: () => {},
        fail: () => {},
        setNote: () => {},
        log: (s: string) => { logged.push(s); },
      }),
      writeLine: (s) => lines.push(s),
      writeEvent: () => {},
    });
    sp.progress({ event: "billing", elapsed_s: 0, message: "Estimated cost: free" });
    sp.progress({ event: "provisioning", elapsed_s: 1, message: "Provisioning..." });
    sp.progress({ event: "preparing", elapsed_s: 2, message: `Connect Supabase: open ${AUTH_FULL}`, auth_url: AUTH_FULL });
    expect(logged.some((l) => l.includes(AUTH_FULL))).toBe(true);
  });
});
