import { describe, expect, spyOn, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { TenantManager, type ManagerConfig } from "../lib/tenants/manager";
import type { DesiredSet, DesiredTenant } from "../lib/tenants/plan";
import { configDir, UID_BASE } from "../lib/tenants/template";

function makeManager() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pgai-tm-review-"));
  const cfg: ManagerConfig = {
    api_base_url: "https://api.example",
    credential_file: path.join(dir, "host.cred"),
    journal_file: path.join(dir, "journal.json"),
    instance_id: "i-test",
    stagger_ms: 0,
    report_interval_ms: 30_000,
    checkup_concurrency: 1,
    creds_listen_host: "127.0.0.1",
    creds_listen_port: 0,
    sts_endpoint: "https://sts.example",
    tenant_role_arn: "arn:aws:iam::123456789012:role/test-tenant",
    collector_role_arn: "",
    host: {
      registry: "postgresai",
      bucket: "bkt",
      region: "us-east-1",
      credsUrl: "http://169.254.170.2",
      apiBaseUrl: "https://api.example",
      configRoot: path.join(dir, "cfg"),
      dataRoot: path.join(dir, "data"),
    },
  };
  fs.writeFileSync(cfg.credential_file, "test_host_cred_1\n");
  const mgr = new TenantManager(cfg) as any;
  return { dir, cfg, mgr };
}

const tenant = (id: string, uid_number: number, state: DesiredTenant["state"] = "active"): DesiredTenant => ({
  tenant_id: id,
  uid_number,
  generation: 1,
  state,
  retention_days: 14,
  box_token_version: 1,
  extra_ports: [],
  rds: null,
});

const hostMeta = (rollout: "run" | "pause" | "abort", rollout_id = 1) => ({
  id: 1,
  version: "4.0.0-rc.7",
  rollout,
  rollout_id,
  host_credential_version: 1,
});

describe("TenantManager P2-1 review fixes", () => {
  test("rollBack skips non-active (suspended/frozen/deleting) tenants", async () => {
    const { dir, mgr } = makeManager();
    try {
      const started: string[] = [];
      mgr.journal.lastHealthyVersion = "4.0.0-rc.6";
      mgr.desired = {
        set_generation: 1,
        host: hostMeta("abort"),
        tenants: [
          tenant("t-active", 1, "active"),
          tenant("t-susp", 2, "suspended"),
          tenant("t-frozen", 3, "frozen"),
          tenant("t-del", 4, "deleting"),
        ],
      } satisfies DesiredSet;
      mgr.startTenant = async (t: DesiredTenant, _takeover: boolean, ver?: string) => {
        started.push(`${t.tenant_id}@${ver}`);
      };
      await mgr.rollBack(["t-active", "t-susp", "t-frozen", "t-del"], "aborted");
      expect(started).toEqual(["t-active@4.0.0-rc.6"]);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test("stepRollout skips non-active tenants and collecting does not stall or roll back on them", async () => {
    const { dir, mgr } = makeManager();
    try {
      const started: string[] = [];
      mgr.journal.lastHealthyVersion = "4.0.0-rc.6";
      mgr.desired = {
        set_generation: 1,
        host: hostMeta("run"),
        tenants: [
          tenant("t-active", 1, "active"),
          tenant("t-susp", 2, "suspended"),
          tenant("t-frozen", 3, "frozen"),
          tenant("t-del", 4, "deleting"),
        ],
      } satisfies DesiredSet;
      for (const [id, uid_number, applied_state] of [
        ["t-active", 1, "active"],
        ["t-susp", 2, "suspended"],
        ["t-frozen", 3, "frozen"],
        ["t-del", 4, "deleted"],
      ] as const) {
        mgr.journal.entries.set(id, {
          tenant_id: id, uid_number, applied_generation: 1, applied_state,
          version: "4.0.0-rc.6", committed_version: null, box_token_version: 1,
          started_at: new Date().toISOString(), last_report_at: null,
        });
      }
      mgr.rollout = { target: "4.0.0-rc.7", batches: [["t-active", "t-susp", "t-frozen", "t-del"]], idx: 0, batchAt: 0, soakUntil: 0 };
      mgr.startTenant = async (t: DesiredTenant, _takeover: boolean, ver?: string) => {
        started.push(`${t.tenant_id}@${ver}`);
      };
      await mgr.stepRollout();
      expect(started).toEqual(["t-active@4.0.0-rc.7"]);

      // Non-active/deleted tenants are not running, yet collecting() returns true so the rollout advances
      mgr.host.ps = async () => [];
      expect(await mgr.collecting("t-susp")).toBe(true);
      expect(await mgr.collecting("t-frozen")).toBe(true);
      expect(await mgr.collecting("t-del")).toBe(true);
      // Desired-suspended while journal still active also returns true (exercises !t || t.state !== "active")
      mgr.journal.entries.get("t-susp")!.applied_state = "active";
      expect(await mgr.collecting("t-susp")).toBe(true);
      // Active tenant still on old version (e.g. startTenant threw) must return false even if old container is healthy
      mgr.host.ps = async () => [{ service: "pgai-mon", state: "running", exitCode: 0 }];
      mgr.health = async () => ({ collector: { by_source: { main: { databases: { main: { last_success_ms: Date.now() } } } } } });
      expect(await mgr.collecting("t-active")).toBe(false);
      // Once journal records target version and container is collecting, collecting() returns true
      mgr.journal.entries.get("t-active")!.version = "4.0.0-rc.7";
      expect(await mgr.collecting("t-active")).toBe(true);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test("reconcile preserves host target version on passed-batch crash, soaking-batch config restart, and paused rollout", async () => {
    const { dir, mgr } = makeManager();
    try {
      const started: string[] = [];
      mgr.journal.lastHealthyVersion = "4.0.0-rc.6";
      mgr.desired = {
        set_generation: 1,
        host: hostMeta("run"),
        tenants: [
          tenant("t-canary", 1, "active"),
          tenant("t-batch1", 2, "active"),
          { ...tenant("t-soak-cfg", 3, "active"), generation: 2 },
        ],
      } satisfies DesiredSet;
      for (const t of mgr.desired.tenants) {
        mgr.journal.entries.set(t.tenant_id, {
          tenant_id: t.tenant_id,
          uid_number: t.uid_number,
          applied_generation: 1,
          applied_state: "active",
          version: "4.0.0-rc.7",
          committed_version: null,
          box_token_version: 1,
          started_at: new Date().toISOString(),
          last_report_at: null,
        });
      }
      // idx = 2: batch 0 (t-canary) passed; batch 1 (t-batch1 crashed, t-soak-cfg running with generation bump) is being checked
      mgr.rollout = { target: "4.0.0-rc.7", batches: [["t-canary"], ["t-batch1", "t-soak-cfg"]], idx: 2, batchAt: Date.now(), soakUntil: 0 };
      mgr.host.psOrNull = async (uid: number) => uid === UID_BASE + 3 ? [{ service: "pgai-mon", state: "running", exitCode: 0 }] : [];
      mgr.startTenant = async (t: DesiredTenant, _takeover: boolean, ver?: string) => { started.push(`${t.tenant_id}@${ver}`); };
      await mgr.reconcile(false);
      // t-canary (passed) restarts on target; t-soak-cfg (config restart) keeps target; t-batch1 (crashed in current batch) is left to stepRollout
      expect(started).toEqual(["t-canary@4.0.0-rc.7", "t-soak-cfg@4.0.0-rc.7"]);

      // On pause (rollout === null), already-upgraded crashed tenant still keeps target version
      started.length = 0;
      mgr.rollout = null;
      mgr.desired.host = hostMeta("pause");
      mgr.host.psOrNull = async () => [];
      await mgr.reconcile(false);
      expect(started).toEqual(["t-canary@4.0.0-rc.7", "t-batch1@4.0.0-rc.7", "t-soak-cfg@4.0.0-rc.7"]);

      // On abort, reconcile passes undefined (delegating to lastHealthyVersion)
      started.length = 0;
      mgr.desired.host = hostMeta("abort");
      await mgr.reconcile(false);
      expect(started).toEqual(["t-canary@undefined", "t-batch1@undefined", "t-soak-cfg@undefined"]);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test("registerRunningCreds enforces uidHeldBy and refuses colliding uid", async () => {
    const { dir, cfg, mgr } = makeManager();
    const logSpy = spyOn(console, "log").mockImplementation(() => {});
    try {
      const uid = UID_BASE + 5;
      const cdir = configDir(cfg.host, uid);
      fs.mkdirSync(cdir, { recursive: true });
      fs.writeFileSync(path.join(cdir, "creds.token"), "test_cred_tok_1\n");

      mgr.journal.entries.set("t-holder", {
        tenant_id: "t-holder", uid_number: 5, applied_generation: 1, applied_state: "active",
        version: "4.0.0-rc.7", committed_version: null, box_token_version: 1, started_at: new Date().toISOString(), last_report_at: null,
      });
      mgr.journal.entries.set("t-collider", {
        tenant_id: "t-collider", uid_number: 5, applied_generation: 1, applied_state: "active",
        version: "4.0.0-rc.7", committed_version: null, box_token_version: 1, started_at: new Date().toISOString(), last_report_at: null,
      });
      mgr.desired = {
        set_generation: 1,
        host: hostMeta("run", 0),
        tenants: [tenant("t-collider", 5, "active")],
      } satisfies DesiredSet;

      await mgr.registerRunningCreds();
      expect(mgr.creds.has("t-collider")).toBe(false);
      const logged = logSpy.mock.calls.map((c) => c.join(" ")).join("\n");
      expect(logged).toContain("still belongs to t-holder");

      // refreshBoxToken must also refuse the colliding UID before touching secrets or pgwatch-config
      let secretFetched = false;
      let rewritten = false;
      mgr.channel.secrets = async () => { secretFetched = true; return { box_token: "tok", box_token_version: 2 }; };
      mgr.host.rewriteInPlace = () => { rewritten = true; };
      await expect(mgr.refreshBoxToken(tenant("t-collider", 5, "active"))).rejects.toThrow("still belongs to t-holder");
      expect(secretFetched).toBe(false);
      expect(rewritten).toBe(false);
    } finally {
      logSpy.mockRestore();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test("Supabase Database Token Access (#1421): a token tenant gets its relay, password_url and instance secret", async () => {
    const { dir, cfg, mgr } = makeManager();
    const logSpy = spyOn(console, "log").mockImplementation(() => {});
    try {
      const files = new Map<string, string>();
      const owners = new Map<string, [number, number]>();
      mgr.host.ensureUser = async () => {};
      mgr.host.ensureDir = (d: string) => fs.mkdirSync(d, { recursive: true });
      mgr.host.writeFile = (f: string, c: string, uid: number, mode: number) => {
        fs.writeFileSync(f, c); files.set(path.basename(f), c); owners.set(path.basename(f), [uid, mode]);
      };
      mgr.host.rewriteInPlace = (f: string, c: string) => { fs.writeFileSync(f, c); files.set(path.basename(f), c); };
      mgr.host.up = async () => {};
      mgr.host.stopReader = async () => {};
      mgr.creds.set = () => {};
      const secret = "b".repeat(64);
      let boxToken = "tok";
      let tokenOn = true;
      let hostMetrics = true;
      mgr.channel.secrets = async () => ({
        db_urls: ["postgresql://postgres_ai_user_1d114c46.abcdefghijklmnopqrst@aws-1-eu-west-1.pooler.supabase.com:5432/postgres?sslmode=verify-full"],
        rds_role_arn: null, rds_external_id: null, box_token: boxToken, box_token_version: 1, project: "7", cluster: "shop",
        supabase_db_token: tokenOn, instance_secret: tokenOn ? secret : null,
        supabase_host_metrics: hostMetrics, supabase_project_ref: "abcdefghijklmnopqrst",
      });
      mgr.desired = { set_generation: 1, host: hostMeta("run", 0), tenants: [tenant("t-tok", 7)] } satisfies DesiredSet;
      await mgr.startTenant(tenant("t-tok", 7), false, "4.0.0-pre14");

      const relay = fs.readFileSync(path.join(configDir(cfg.host, UID_BASE + 7), "dbtoken-relay.secret"), "utf8").trim();
      expect(relay).toMatch(/^[0-9a-f]{48}$/);
      const compose = files.get("compose.yml") ?? [...files.entries()].find(([k]) => k.endsWith(".yml") && files.get(k)!.includes("services"))?.[1] ?? "";
      expect(compose).toContain("PGAI_SUPABASE_DB_TOKEN: 'true'");
      expect(compose.split(`PGAI_SUPABASE_DB_TOKEN_SECRET: ${relay}`).length - 1).toBe(3); // pgai-mon, instance-jobs, postgres-reports
      expect(files.get("instances.yml")).toContain("password_url: http://instance-jobs:9188/supabase/db-token");
      expect(files.get("pgwatch-config")).toContain(`instance_secret=${secret}\n`);
      expect(owners.get("dbtoken-relay.secret")).toEqual([0, 0o600]);
      // platform-all#1455: the platform's host-metrics fields become the scrape job and the relay env
      expect(files.get("pgai-mon.yml")).toContain("job_name: supabase-host-metrics");
      expect(files.get("pgai-mon.yml")).toContain("regex: abcdefghijklmnopqrst");
      expect(compose).toContain("PGAI_SUPABASE_HOST_METRICS: 'true'");

      // a restart reuses the relay secret: pgai-mon, the reporter and instance-jobs must agree on it
      await mgr.startTenant(tenant("t-tok", 7), false, "4.0.0-pre14");
      expect(fs.readFileSync(path.join(configDir(cfg.host, UID_BASE + 7), "dbtoken-relay.secret"), "utf8").trim()).toBe(relay);

      // a box token refresh rewrites the config and keeps the instance secret
      boxToken = "tok2";
      await mgr.refreshBoxToken(tenant("t-tok", 7));
      expect(files.get("pgwatch-config")).toContain("api_key=tok2\n");
      expect(files.get("pgwatch-config")).toContain(`instance_secret=${secret}\n`);

      // token access without the platform's host-metrics flag: no scrape job, no host-metrics env
      hostMetrics = false;
      await mgr.startTenant(tenant("t-nohm", 9), false, "4.0.0-pre14");
      expect(files.get("pgai-mon.yml")).not.toContain("supabase-host-metrics");
      expect(files.get("compose.yml")).toContain("services:");
      expect(files.get("compose.yml")).not.toContain("PGAI_SUPABASE_HOST_METRICS");
      hostMetrics = true;

      // without token access: no password_url, no instance secret, no relay env
      tokenOn = false;
      await mgr.startTenant(tenant("t-plain", 8), false, "4.0.0-pre14");
      expect(files.get("instances.yml")).not.toContain("password_url");
      expect(files.get("pgwatch-config")).not.toContain("instance_secret=");
      expect(fs.existsSync(path.join(configDir(cfg.host, UID_BASE + 8), "dbtoken-relay.secret"))).toBe(false);
      // host metrics need the relay: the flag alone turns nothing on
      expect(files.get("pgai-mon.yml")).not.toContain("supabase-host-metrics");
    } finally {
      logSpy.mockRestore();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test("an archived run (frozen from the start): files only, then its reader on the first Console job", async () => {
    const { dir, cfg, mgr } = makeManager();
    const logSpy = spyOn(console, "log").mockImplementation(() => {});
    try {
      const calls: string[] = [];
      mgr.host.ensureUser = async () => {};
      mgr.host.ensureDir = (d: string) => fs.mkdirSync(d, { recursive: true });
      mgr.host.writeFile = (f: string, c: string) => fs.writeFileSync(f, c);
      mgr.host.ps = async () => [];
      mgr.host.up = async () => { calls.push("up"); };
      mgr.host.startReader = async (_u: number, _c: string, svc = "pgai-mon-reader") => { calls.push(svc); };
      mgr.warmReader = async () => ({ alive: true, text: "warm" });
      mgr.host.stopReader = async () => {};
      // the pass that starts the reader, then the one its warm-up wakes
      const serve = async () => { for (let i = 0; i < 2; i++) { await mgr.serveFrozen(); await Bun.sleep(0); } };
      mgr.creds.set = () => {};
      mgr.channel.secrets = async () => ({
        db_urls: [], rds_role_arn: null, rds_external_id: null, box_token: "tok", box_token_version: 1, project: "7", cluster: "run-1",
      });
      mgr.channel.frozenJobPoll = async () => ({ tenants: ["t-run"], next_poll_ms: 3000 });
      mgr.desired = { set_generation: 1, host: hostMeta("run", 0), tenants: [tenant("t-run", 9, "frozen")] } satisfies DesiredSet;

      await mgr.reconcile(false);
      expect(calls).toEqual([]);
      expect(mgr.journal.entries.get("t-run")).toMatchObject({ applied_state: "frozen", version: "4.0.0-rc.7", uid_number: 9 });
      const cdir = configDir(cfg.host, UID_BASE + 9);
      expect(fs.readFileSync(path.join(cdir, "reader.yml"), "utf8")).toContain("store_dir: s3://bkt/tenants/t-run\nread_only: true");

      await serve();
      expect(calls).toEqual(["pgai-mon-reader", "instance-jobs"]);

      // a replaced machine: the journal was rebuilt, the files are gone
      mgr.readersUp.clear();
      fs.rmSync(cdir, { recursive: true });
      await serve();
      expect(fs.existsSync(path.join(cdir, "compose.yml"))).toBe(true);
      expect(calls).toEqual(["pgai-mon-reader", "instance-jobs", "pgai-mon-reader", "instance-jobs"]);

      // the same, found by the reconcile loop: one pass repairs it and records the token version
      fs.rmSync(cdir, { recursive: true });
      mgr.journal.entries.clear();
      mgr.journal.rebuildFrom(mgr.desired, "i-new");
      await mgr.reconcile(false);
      expect(fs.existsSync(path.join(cdir, "compose.yml"))).toBe(true);
      expect(mgr.journal.entries.get("t-run")).toMatchObject({ applied_state: "frozen", box_token_version: 1 });

      // stopped and frozen: Docker is not asked again on every pass
      let asked = 0;
      mgr.host.psOrNull = async () => { asked++; return []; };
      mgr.channel.report = async () => ({ ok: true });
      await mgr.reconcile(false);
      await mgr.report();
      expect(asked).toBe(0);
      // until it is started again
      mgr.journal.entries.get("t-run").applied_state = "active";
      await mgr.startTenant(tenant("t-run", 9), false);
      await mgr.report();
      expect(asked).toBe(1);
    } finally {
      logSpy.mockRestore();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  /** Frozen tenants t-1..t-n on a fake Docker and a fake clock; `pass` is one loop pass with these jobs waiting. */
  async function frozenHost(n: number, body: (h: {
    mgr: any; calls: string[]; pass: (...waiting: string[]) => Promise<void>; advance: (ms: number) => void;
    kill: (n: number, svc?: string) => void; noData: Set<number>; asked: () => number;
  }) => Promise<void>) {
    const { dir, cfg, mgr } = makeManager();
    const logSpy = spyOn(console, "log").mockImplementation(() => {});
    let now = Date.parse("2026-12-15T12:00:00Z");
    const clock = spyOn(Date, "now").mockImplementation(() => now);
    try {
      const calls: string[] = [];
      const noData = new Set<number>(); // their reader exits at once, as with a store that has no catalog
      const running = new Map<string, boolean>();
      let waiting: string[] = [];
      let asked = 0;
      for (let i = 1; i <= n; i++) {
        const cdir = configDir(cfg.host, UID_BASE + i);
        fs.mkdirSync(cdir, { recursive: true });
        for (const f of ["compose.yml", "mon-read.token"]) fs.writeFileSync(path.join(cdir, f), "x");
        mgr.journal.entries.set(`t-${i}`, {
          tenant_id: `t-${i}`, uid_number: i, applied_generation: 1, applied_state: "frozen",
          version: "4.0.0-rc.7", committed_version: null, box_token_version: 1,
        });
      }
      mgr.channel.frozenJobPoll = async () => ({ tenants: waiting, next_poll_ms: 3000 });
      mgr.host.startReader = async (uid: number, _c: string, svc = "pgai-mon-reader") => {
        calls.push(`${svc} ${uid - UID_BASE}`);
        running.set(`${svc} ${uid - UID_BASE}`, !(svc === "pgai-mon-reader" && noData.has(uid - UID_BASE)));
      };
      mgr.host.stopReader = async (uid: number) => {
        calls.push(`stop ${uid - UID_BASE}`);
        for (const svc of ["pgai-mon-reader", "instance-jobs"]) running.set(`${svc} ${uid - UID_BASE}`, false);
      };
      mgr.host.psOrNull = async (uid: number) => {
        asked++;
        return ["pgai-mon-reader", "instance-jobs"].filter((s) => running.has(`${s} ${uid - UID_BASE}`))
          .map((service) => ({ service, state: running.get(`${service} ${uid - UID_BASE}`) ? "running" : "exited", exitCode: 1 }));
      };
      mgr.host.ip = async (uid: number) => (running.get(`pgai-mon-reader ${uid - UID_BASE}`) ? "127.0.0.1" : null);
      const realFetch = globalThis.fetch;
      globalThis.fetch = (async () => new Response("{}")) as unknown as typeof fetch;
      try {
        await body({
          mgr, calls, noData,
          pass: async (...ids) => { waiting = ids; await mgr.serveFrozen(); await new Promise((r) => setTimeout(r, 5)); },
          advance: (ms) => { now += ms; },
          kill: (i, svc = "pgai-mon-reader") => { running.set(`${svc} ${i}`, false); },
          asked: () => asked,
        });
      } finally {
        globalThis.fetch = realFetch;
      }
    } finally {
      clock.mockRestore();
      logSpy.mockRestore();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }

  test("a frozen tenant's reader that died is started again, warm before its job runner", async () => {
    await frozenHost(2, async ({ mgr, calls, pass, advance, kill, asked }) => {
      let woken = 0;
      mgr.wake = () => { woken++; };
      await pass("t-1", "t-2");
      expect(woken).toBe(2); // each warm-up ends the loop's sleep
      await pass("t-1", "t-2");
      expect(calls).toEqual(["pgai-mon-reader 1", "pgai-mon-reader 2", "instance-jobs 1", "instance-jobs 2"]);

      // no jobs waiting: Docker is not asked on every pass
      const before = asked();
      for (let i = 0; i < 5; i++) { advance(2_000); await pass(); }
      expect(asked()).toBe(before);

      // the reader ran longer than the first retry delay: back at once
      advance(60_000);
      kill(1);
      calls.length = 0;
      await pass("t-1");
      await pass("t-1");
      expect(calls).toEqual(["stop 1", "pgai-mon-reader 1", "instance-jobs 1"]);

      // its job runner claims the jobs before the host sees them: found within a minute all the same
      advance(120_000);
      await pass();
      kill(1);
      calls.length = 0;
      advance(14_000);
      await pass();
      expect(calls).toEqual([]);
      advance(1_000);
      await pass();
      await pass();
      expect(calls).toEqual(["stop 1", "pgai-mon-reader 1", "instance-jobs 1"]);

      // Docker does not answer: nothing is known, nothing is restarted
      kill(1);
      mgr.host.psOrNull = async () => null;
      calls.length = 0;
      await pass("t-1");
      expect(calls).toEqual([]);
    });
  });

  test("a run with no stored data: its jobs get their error at once, and its reader backs off", async () => {
    await frozenHost(2, async ({ calls, pass, advance, noData }) => {
      noData.add(1);
      await pass("t-1", "t-2");
      await pass("t-1", "t-2");
      // the job runner answers the waiting jobs also without a reader; the other tenant is served
      expect(calls).toEqual(["pgai-mon-reader 1", "pgai-mon-reader 2", "instance-jobs 1", "instance-jobs 2"]);

      // an hour of a viewer that keeps asking, a pass every 5 s
      calls.length = 0;
      for (let t = 0; t < 3600; t += 5) { advance(5_000); await pass("t-1"); }
      const starts = calls.filter((c) => c === "pgai-mon-reader 1").length;
      expect(starts).toBeGreaterThan(5);
      expect(starts).toBeLessThan(20);

      // the data arrived after all: served within the longest delay
      noData.clear();
      calls.length = 0;
      for (let t = 0; t <= 300; t += 5) { advance(5_000); await pass("t-1"); }
      expect(calls).toEqual(["stop 1", "pgai-mon-reader 1", "instance-jobs 1"]);
    });
  }, 30_000);

  test("a reader that cannot start or never warms does not hold up the other tenants", async () => {
    await frozenHost(3, async ({ mgr, calls, pass }) => {
      const start = mgr.host.startReader;
      mgr.host.startReader = async (uid: number, c: string, svc?: string) => {
        if (uid === UID_BASE + 1) throw new Error("pull access denied");
        return start(uid, c, svc);
      };
      const warm = mgr.warmReader.bind(mgr);
      mgr.warmReader = (uid: number, wanted: () => boolean) => (uid === UID_BASE + 2 ? new Promise(() => {}) : warm(uid, wanted));
      await pass("t-1", "t-2", "t-3");
      await pass("t-1", "t-2", "t-3");
      expect(calls).toEqual(["pgai-mon-reader 2", "pgai-mon-reader 3", "instance-jobs 3"]);
    });
  });

  test("a restarted manager takes over the readers that still run: it restarts a dead one and stops an idle one", async () => {
    const { dir, mgr } = makeManager();
    const logSpy = spyOn(console, "log").mockImplementation(() => {});
    const now = spyOn(Date, "now");
    try {
      let clock = 1_800_000_000_000;
      now.mockImplementation(() => clock);
      mgr.desired = { set_generation: 1, host: hostMeta("run", 0), tenants: [tenant("t-f", 7, "frozen"), tenant("t-idle", 8, "frozen")] } satisfies DesiredSet;
      for (const [id, uid_number] of [["t-f", 7], ["t-idle", 8]] as const) {
        mgr.journal.entries.set(id, {
          tenant_id: id, uid_number, applied_generation: 1, applied_state: "frozen",
          version: "4.0.0-rc.7", committed_version: null, box_token_version: 1,
        });
      }
      const up = ["pgai-mon-reader", "instance-jobs"].map((service) => ({ service, state: "running", exitCode: 0 }));
      const states = new Map([[UID_BASE + 7, up], [UID_BASE + 8, []]] as [number, typeof up][]);
      mgr.host.psOrNull = async (uid: number) => states.get(uid);
      mgr.channel.frozenJobPoll = async () => ({ tenants: [], next_poll_ms: 3000 });
      mgr.prepareFrozen = async () => {};
      mgr.warmReader = async () => ({ alive: true, text: "warm" });
      const calls: string[] = [];
      mgr.host.startReader = async (uid: number, _c: string, svc = "pgai-mon-reader") => { calls.push(`start ${uid - UID_BASE} ${svc}`); };
      mgr.host.stopReader = async (uid: number) => { calls.push(`stop ${uid - UID_BASE}`); };

      await mgr.reconcile(false); // the first pass after the restart
      await mgr.serveFrozen();
      expect([...mgr.readersUp.keys()]).toEqual(["t-f"]); // nothing runs for the other one
      expect(calls).toEqual([]);

      // it dies, and the platform never shows a waiting job (the job runner claims them first)
      states.set(UID_BASE + 7, [{ service: "pgai-mon-reader", state: "exited", exitCode: 137 }, up[1]]);
      for (let i = 0; i < 12; i++) { clock += 5_000; await mgr.serveFrozen(); await Bun.sleep(0); }
      expect(calls).toContain("start 7 pgai-mon-reader");

      states.set(UID_BASE + 7, up);
      clock += 31 * 60_000;
      await mgr.serveFrozen();
      expect(calls.at(-1)).toBe("stop 7");
      expect(mgr.readersUp.size).toBe(0);
    } finally {
      now.mockRestore();
      logSpy.mockRestore();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test("a frozen tenant's writer is taken as stopped only on a real answer from Docker", async () => {
    const { dir, mgr } = makeManager();
    const logSpy = spyOn(console, "log").mockImplementation(() => {});
    try {
      const t = tenant("t-f", 7, "frozen");
      mgr.desired = { set_generation: 1, host: hostMeta("run", 0), tenants: [t] } satisfies DesiredSet;
      const entry = () => mgr.journal.entries.set("t-f", {
        tenant_id: "t-f", uid_number: 7, applied_generation: 1, applied_state: "frozen",
        version: "4.0.0-rc.7", committed_version: null, box_token_version: 1,
      });
      // the first ps fails, and the writer does run: the next pass still stops it
      entry();
      const answers = [null, [{ service: "pgai-mon", state: "running", exitCode: 0 }]];
      mgr.host.psOrNull = async () => (answers.length ? answers.shift() : [{ service: "pgai-mon", state: "exited", exitCode: 0 }]);
      mgr.host.ps = async () => [];
      let stops = 0;
      mgr.host.stop = async () => { stops++; };
      for (let i = 0; i < 4; i++) await mgr.reconcile(false);
      expect(stops).toBe(1);

      // a fenced writer is still known as fenced after an unfreeze: never started by itself
      mgr.stoppedFrozen.clear();
      entry();
      mgr.host.psOrNull = async () => [{ service: "pgai-mon", state: "exited", exitCode: 4 }];
      let starts = 0;
      mgr.startTenant = async () => { starts++; };
      await mgr.reconcile(false);
      mgr.desired = { ...mgr.desired, tenants: [tenant("t-f", 7, "active")] };
      await mgr.reconcile(false);
      expect(starts).toBe(0);
    } finally {
      logSpy.mockRestore();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test("stopReader errors during stop transition are logged rather than silently swallowed", async () => {
    const { dir, mgr } = makeManager();
    const logSpy = spyOn(console, "log").mockImplementation(() => {});
    try {
      const t = tenant("t-frozen", 7, "suspended");
      mgr.journal.entries.set(t.tenant_id, {
        tenant_id: t.tenant_id, uid_number: 7, applied_generation: 1, applied_state: "frozen",
        version: "4.0.0-rc.7", committed_version: null, box_token_version: 1, started_at: new Date().toISOString(), last_report_at: null,
      });
      mgr.host.ps = async () => [];
      mgr.host.stop = async () => {};
      mgr.host.stopReader = async () => { throw new Error("docker compose stop reader boom"); };
      await mgr.apply({ kind: "stop", tenant: t, to: "suspended" });
      const logged = logSpy.mock.calls.map((c) => c.join(" ")).join("\n");
      expect(logged).toContain("reader stop t-frozen: docker compose stop reader boom");
    } finally {
      logSpy.mockRestore();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
