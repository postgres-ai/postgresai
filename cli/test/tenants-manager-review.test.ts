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
      mgr.host.ps = async (uid: number) => uid === UID_BASE + 3 ? [{ service: "pgai-mon", state: "running", exitCode: 0 }] : [];
      mgr.startTenant = async (t: DesiredTenant, _takeover: boolean, ver?: string) => { started.push(`${t.tenant_id}@${ver}`); };
      await mgr.reconcile(false);
      // t-canary (passed) restarts on target; t-soak-cfg (config restart) keeps target; t-batch1 (crashed in current batch) is left to stepRollout
      expect(started).toEqual(["t-canary@4.0.0-rc.7", "t-soak-cfg@4.0.0-rc.7"]);

      // On pause (rollout === null), already-upgraded crashed tenant still keeps target version
      started.length = 0;
      mgr.rollout = null;
      mgr.desired.host = hostMeta("pause");
      mgr.host.ps = async () => [];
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
      mgr.channel.secrets = async () => ({
        db_urls: ["postgresql://postgres_ai_user_1d114c46.abcdefghijklmnopqrst@aws-1-eu-west-1.pooler.supabase.com:5432/postgres?sslmode=verify-full"],
        rds_role_arn: null, rds_external_id: null, box_token: boxToken, box_token_version: 1, project: "7", cluster: "shop",
        supabase_db_token: tokenOn, instance_secret: tokenOn ? secret : null,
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

      // a restart reuses the relay secret: pgai-mon, the reporter and instance-jobs must agree on it
      await mgr.startTenant(tenant("t-tok", 7), false, "4.0.0-pre14");
      expect(fs.readFileSync(path.join(configDir(cfg.host, UID_BASE + 7), "dbtoken-relay.secret"), "utf8").trim()).toBe(relay);

      // a box token refresh rewrites the config and keeps the instance secret
      boxToken = "tok2";
      await mgr.refreshBoxToken(tenant("t-tok", 7));
      expect(files.get("pgwatch-config")).toContain("api_key=tok2\n");
      expect(files.get("pgwatch-config")).toContain(`instance_secret=${secret}\n`);

      // without token access: no password_url, no instance secret, no relay env
      tokenOn = false;
      await mgr.startTenant(tenant("t-plain", 8), false, "4.0.0-pre14");
      expect(files.get("instances.yml")).not.toContain("password_url");
      expect(files.get("pgwatch-config")).not.toContain("instance_secret=");
      expect(fs.existsSync(path.join(configDir(cfg.host, UID_BASE + 8), "dbtoken-relay.secret"))).toBe(false);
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
