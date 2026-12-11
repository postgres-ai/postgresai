/**
 * DBLab 5 CLI surface (database-lab#823, #824, #825):
 *   A1 probe + deploy auto-config   (lib/dblab-probe)
 *   A2 non-interactive contract     (lib/dblab-exit-codes)
 *   E2 unified engine/Cloud client  (lib/dblab-v5, lib/dblab-v5-commands)
 *   E4 plan JSON → text             (lib/plan-format)
 *   G2 git ↔ DBLab branch binding   (lib/dblab-worktree)
 *   G5 CI PR preview templates      (docs/ci-templates)
 *
 * Unit tests use fakes (connector, fetch, git runner); the CLI tests spawn the
 * real entry point against an in-process fake engine (Bun.serve).
 */

import { describe, test, expect, afterEach, beforeEach } from "bun:test";
import { execFileSync } from "child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { join, resolve } from "path";
import * as yaml from "js-yaml";

import { GLOBAL_TOKEN_PREFIX } from "../lib/config";
import {
  CliContractError,
  EXIT_FAILURE,
  EXIT_HUMAN_ACTION_REQUIRED,
  EXIT_OK,
  EXIT_POLICY_FAILED,
  EXIT_VALIDATION_OR_COMPAT,
  actionRequired,
  emitResult,
  envelopeFromError,
  isNonInteractive,
  makeEnvelope,
  requireInteractiveOrRefuse,
  validationError,
} from "../lib/dblab-exit-codes";
import {
  DEFAULT_PRICING,
  MIN_PG_MAJOR,
  PROBE_SQL,
  applyEnvPassword,
  buildConfigPreview,
  classifyPiiColumn,
  consoleBillingUrl,
  consoleDeployUrl,
  deployDblab,
  detectProvider,
  estimateMonthlyUsd,
  formatProbeReport,
  glibcFromCollation,
  parseDsn,
  parseServerVersionNum,
  probeSourceDatabase,
  recommendMode,
  type ConnectorFactory,
  type ProbeReport,
} from "../lib/dblab-probe";
import {
  DblabV5Client,
  assertSnapshotId,
  cloudTransport,
  defaultCheckpointName,
  engineTransport,
  evaluateTransferOutcome,
  evaluateVerifyPolicy,
  formatDiff,
  formatJoeV5Reply,
  formatSupabaseStack,
  formatTransferPlan,
  formatTransferResult,
  formatVerify,
  normalizeCheckpoint,
  normalizeDiff,
  normalizeEngineUrl,
  normalizeJoeReply,
  normalizeSupabaseStack,
  normalizeVerifyResult,
  parsePositiveInt,
  resolveV5Target,
  wantsV5Route,
  type Transport,
} from "../lib/dblab-v5";
import {
  analyzePlan,
  formatMs,
  formatPlan,
  formatSize,
  nodeLabel,
  parsePlanInput,
  PlanFormatError,
  summarizePlan,
  type ExplainRoot,
  type PlanNode,
} from "../lib/plan-format";
import { runJoeV5 } from "../lib/dblab-v5-commands";
import {
  assertDblabBranchName,
  bindBranch,
  bindingsPath,
  detectGitContext,
  formatBindingsTable,
  listBindings,
  prNumberFromEnv,
  readBindings,
  resolveBinding,
  suggestDblabBranchName,
  unbindBranch,
  type GitContext,
  type GitRunner,
} from "../lib/dblab-worktree";

const CLI = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
const REPO_ROOT = resolve(import.meta.dir, "..", "..");
const FIXTURES = resolve(import.meta.dir, "fixtures", "plan-format");

// ===========================================================================
// A2 — exit codes, envelope, non-interactive detection
// ===========================================================================

describe("A2 exit codes and non-interactive contract", () => {
  test("the four contract codes have their fixed values", () => {
    expect(EXIT_OK).toBe(0);
    expect(EXIT_VALIDATION_OR_COMPAT).toBe(2);
    expect(EXIT_HUMAN_ACTION_REQUIRED).toBe(3);
    expect(EXIT_POLICY_FAILED).toBe(4);
    expect(EXIT_FAILURE).toBe(1);
  });

  test("isNonInteractive: any of no stdout TTY, no stdin TTY, --non-interactive, CI=true", () => {
    const tty = { stdoutIsTTY: true, stdinIsTTY: true, env: {} };
    expect(isNonInteractive({}, tty)).toBe(false);
    expect(isNonInteractive({}, { ...tty, stdoutIsTTY: false })).toBe(true);
    expect(isNonInteractive({}, { ...tty, stdinIsTTY: false })).toBe(true);
    expect(isNonInteractive({ nonInteractive: true }, tty)).toBe(true);
    expect(isNonInteractive({}, { ...tty, env: { CI: "true" } })).toBe(true);
    // Only the literal "true" — CI=false / CI=1 do not flip it on their own.
    expect(isNonInteractive({}, { ...tty, env: { CI: "false" } })).toBe(false);
  });

  test("makeEnvelope derives ok from code, and code 3 must carry the URL", () => {
    expect(makeEnvelope({ code: 0, data: 1 })).toEqual({ ok: true, code: 0, data: 1 });
    expect(makeEnvelope({ code: 4, error: "nope" })).toEqual({ ok: false, code: 4, error: { message: "nope" } });
    expect(() => makeEnvelope({ code: 3 })).toThrow(/action_required_url/);
    expect(makeEnvelope({ code: 3, action_required_url: "https://x" }).ok).toBe(false);
    expect(() => makeEnvelope({ code: 9 as never })).toThrow(/unknown exit code/);
    // Empty warnings are dropped, not printed as [].
    expect("warnings" in makeEnvelope({ code: 0, warnings: [] })).toBe(false);
  });

  test("envelopeFromError keeps a contract error's code and URL; anything else is 1", () => {
    const e3 = envelopeFromError(actionRequired("approve", "https://console/x", "billing"));
    expect(e3).toEqual({ ok: false, code: 3, action_required_url: "https://console/x", error: { message: "approve", reason: "billing" } });
    expect(envelopeFromError(validationError("bad")).code).toBe(2);
    expect(envelopeFromError(new Error("boom"))).toEqual({ ok: false, code: 1, error: { message: "boom" } });
    expect(envelopeFromError("str").error?.message).toBe("str");
  });

  test("emitResult: JSON mode prints exactly one envelope on stdout; human mode splits data/stderr", () => {
    const out: string[] = [];
    const err: string[] = [];
    const env = makeEnvelope({ code: 3, action_required_url: "https://c/approve", error: "needs approval", warnings: ["w1"], data: { a: 1 } });
    const code = emitResult(env, { stdout: (s) => out.push(s), stderr: (s) => err.push(s), probe: { stdoutIsTTY: false, stdinIsTTY: true, env: {} }, noExitCode: true });
    expect(code).toBe(3);
    expect(out.length).toBe(1);
    expect(JSON.parse(out[0])).toEqual(env);
    expect(err).toEqual([]);

    out.length = 0;
    const code2 = emitResult(env, { stdout: (s) => out.push(s), stderr: (s) => err.push(s), probe: { stdoutIsTTY: true, stdinIsTTY: true, env: {} }, render: () => "A=1", noExitCode: true });
    expect(code2).toBe(3);
    expect(out.join("")).toBe("A=1\n");
    expect(err.join("")).toContain("warning: w1");
    expect(err.join("")).toContain("needs approval");
    expect(err.join("")).toContain("Action required: https://c/approve");
  });

  test("emitResult: a renderer that throws falls back to JSON and keeps the exit code and the action URL", () => {
    const out: string[] = [];
    const err: string[] = [];
    const env = makeEnvelope({ code: 3, action_required_url: "https://c/approve", error: "needs approval", data: { a: 1 } });
    const render = () => {
      throw new TypeError("wrong shape");
    };
    const code = emitResult(env, { stdout: (s) => out.push(s), stderr: (s) => err.push(s), probe: { stdoutIsTTY: true, stdinIsTTY: true, env: {} }, render, noExitCode: true });
    expect(code).toBe(3);
    expect(JSON.parse(out.join(""))).toEqual({ a: 1 });
    expect(err.join("")).toContain("Action required: https://c/approve");
  });

  test("emitResult sets process.exitCode", () => {
    const prev = process.exitCode;
    try {
      emitResult(makeEnvelope({ code: 4 }), { stdout: () => {}, stderr: () => {}, json: true });
      expect(process.exitCode).toBe(4);
    } finally {
      process.exitCode = prev ?? 0;
    }
  });

  test("requireInteractiveOrRefuse throws code 3 with the URL when nobody can answer", () => {
    expect(() => requireInteractiveOrRefuse("billing approval", "https://c/b", { probe: { stdoutIsTTY: true, stdinIsTTY: true, env: {} } })).not.toThrow();
    try {
      requireInteractiveOrRefuse("billing approval", "https://c/b", { probe: { stdoutIsTTY: true, stdinIsTTY: true, env: { CI: "true" } } });
      throw new Error("did not refuse");
    } catch (err) {
      expect(err).toBeInstanceOf(CliContractError);
      expect((err as CliContractError).code).toBe(3);
      expect((err as CliContractError).actionRequiredUrl).toBe("https://c/b");
    }
  });
});

// ===========================================================================
// A1 — probe
// ===========================================================================

type Rows = Record<string, unknown>[];

/** Fake connector: answers by the `/* probe:<name> *\/` tag; a function value may throw. */
function fakeConnector(answers: Record<string, Rows | (() => Rows)>, seen: string[] = []): ConnectorFactory & { closed: () => boolean } {
  let closed = false;
  const f = (async () => ({
    query: async (sql: string) => {
      const tag = sql.match(/\/\* probe:(\w+) \*\//)?.[1] ?? "?";
      seen.push(tag);
      const a = answers[tag];
      if (a === undefined) throw new Error(`no answer for ${tag}`);
      return typeof a === "function" ? a() : a;
    },
    close: async () => {
      closed = true;
    },
  })) as unknown as ConnectorFactory & { closed: () => boolean };
  f.closed = () => closed;
  return f;
}

const BASE_ANSWERS: Record<string, Rows | (() => Rows)> = {
  version: [{ num: 160004, full_version: "PostgreSQL 16.4 on x86_64-pc-linux-gnu" }],
  collation: [{ collversion: "2.36", provider: "c" }],
  extensions: [{ name: "pg_stat_statements", version: "1.10" }, { name: "plpgsql", version: "1.0" }, { name: "pg_cron", version: "1.6" }],
  size: [{ bytes: "53687091200" }],
  settings: [],
  aurora: [{ present: false }],
  roles: [],
  pii: [
    { schema: "public", table: "users", column: "email", data_type: "text" },
    { schema: "public", table: "users", column: "passenger_count", data_type: "int" },
    { schema: "public", table: "users", column: "passwordHash", data_type: "text" },
    { schema: "billing", table: "cards", column: "card_number", data_type: "text" },
  ],
};

describe("A1 pure classifiers", () => {
  test("classifyPiiColumn: every kind, most specific first, and no false friends", () => {
    const cases: Array<[string, string | null]> = [
      ["email", "email"], ["user_email", "email"], ["EmailAddress", "email"], ["e_mail", "email"],
      ["phone", "phone"], ["mobile_number", "phone"], ["msisdn", "phone"],
      ["ssn", "ssn"], ["social_security_number", "ssn"], ["passport_number", "ssn"], ["tax_id", "ssn"],
      ["api_token", "token"], ["refresh_token", "token"], ["secret_key", "token"], ["apiKey", "token"],
      ["password", "password"], ["password_hash", "password"], ["encrypted_password", "password"], ["pwd", "password"],
      ["street_address", "address"], ["postal_code", "address"], ["zip", "address"], ["ip_address", "address"],
      ["dob", "dob"], ["date_of_birth", "dob"], ["birthdate", "dob"],
      ["card_number", "card"], ["cc_num", "card"], ["cvv", "card"], ["iban", "card"],
      // false friends
      ["passenger_count", null], ["compass", null], ["zipper_size", null], ["tokenizer_version", null],
      ["mailbox_id", null], ["telemetry", null], ["id", null], ["created_at", null], ["description", null],
    ];
    for (const [col, kind] of cases) {
      expect([col, classifyPiiColumn(col)]).toEqual([col, kind as never]);
    }
  });

  test("detectProvider from host, settings, extensions, roles", () => {
    const d = (o: Partial<Parameters<typeof detectProvider>[0]>) => detectProvider({ host: "db.internal", settings: [], extensions: [], ...o });
    expect(d({})).toBe("self-managed");
    expect(d({ host: "db.abcd.supabase.co" })).toBe("supabase");
    expect(d({ host: "aws-0-eu.pooler.supabase.com" })).toBe("supabase");
    expect(d({ extensions: ["supabase_vault"] })).toBe("supabase");
    expect(d({ host: "mydb.c9akciq32.us-east-1.rds.amazonaws.com" })).toBe("rds");
    expect(d({ settings: ["rds.force_ssl"] })).toBe("rds");
    expect(d({ host: "mycluster.cluster-c9akciq32.us-east-1.rds.amazonaws.com" })).toBe("aurora");
    expect(d({ hasAuroraVersionFn: true, settings: ["rds.force_ssl"] })).toBe("aurora");
    expect(d({ settings: ["cloudsql.iam_authentication"] })).toBe("cloudsql");
    expect(d({ roles: ["cloudsqlsuperuser"] })).toBe("cloudsql");
  });

  test("server_version_num, glibc from collation, mode, cost", () => {
    expect(parseServerVersionNum(160004)).toEqual({ major: 16, minor: 4 });
    expect(parseServerVersionNum(180001)).toEqual({ major: 18, minor: 1 });
    expect(parseServerVersionNum(90624)).toEqual({ major: 9, minor: 24 });
    expect(glibcFromCollation("c", "2.31")).toBe("2.31");
    expect(glibcFromCollation("icu", "153.120")).toBeNull();
    expect(glibcFromCollation("libc", null)).toBeNull();
    expect(recommendMode("rds", 10 * 1024 ** 4).mode).toBe("logical");
    expect(recommendMode("self-managed", 500 * 1024 ** 3).mode).toBe("physical");
    expect(recommendMode("self-managed", 5 * 1024 ** 3).mode).toBe("logical");
    expect(recommendMode("self-managed", null).mode).toBe("logical");
    const small = estimateMonthlyUsd(1024 ** 3, "logical");
    expect(small.size).toBe("S");
    expect(small.disk_gib).toBe(50);
    expect(small.monthly_usd).toBe(DEFAULT_PRICING.compute.S + 50 * DEFAULT_PRICING.diskPerGib);
    expect(estimateMonthlyUsd(500 * 1024 ** 3, "logical").size).toBe("M");
    expect(estimateMonthlyUsd(2000 * 1024 ** 3, "physical").size).toBe("L");
    expect(estimateMonthlyUsd(1024 ** 3, "logical", "arm64").monthly_usd).toBeLessThan(small.monthly_usd);
  });

  test("parseDsn never returns the password in the endpoint or the engine URL", () => {
    const p = parseDsn("postgresql://alice:s%40cret@db.example.com:6432/app?sslmode=require", {});
    expect(p.endpoint).toEqual({ host: "db.example.com", port: 6432, dbname: "app", username: "alice" });
    expect(p.password).toBe("s@cret");
    expect(p.urlWithoutPassword).not.toContain("cret");
    expect(p.urlWithoutPassword).toContain("sslmode=require");
    expect(parseDsn("postgresql://bob@h/db", { PGPASSWORD: "envpw" }).password).toBe("envpw");
    expect(() => parseDsn("mysql://x@y/z", {})).toThrow(/postgresql/);
  });

  test("config preview: logical vs physical, image by major, preload from extensions, no password", () => {
    const src = { host: "h", port: 5432, dbname: "app", username: "u" };
    const logical = buildConfigPreview({ source: src, pgMajor: 16, mode: "logical", provider: "rds", extensions: ["pg_cron", "pg_stat_statements"] });
    expect((logical.databaseContainer as any).dockerImage).toBe("postgresai/extended-postgres:16");
    expect((logical.retrieval as any).jobs).toEqual(["logicalDump", "logicalRestore", "logicalSnapshot"]);
    expect((logical.retrieval as any).spec.logicalDump.options.customOptions).toContain("--no-owner");
    expect((logical.databaseConfigs as any).configs.shared_preload_libraries).toContain("pg_cron");
    expect(JSON.stringify(logical)).toContain("${PGPASSWORD}");
    const physical = buildConfigPreview({ source: src, pgMajor: 17, mode: "physical", provider: "self-managed", extensions: [], arch: "arm64" });
    expect((physical.retrieval as any).jobs).toEqual(["physicalRestore", "physicalSnapshot"]);
    expect((physical.databaseContainer as any).platform).toBe("linux/arm64");
    const cmd = (physical.retrieval as any).spec.physicalRestore.options.customTool.command as string;
    expect(cmd).toContain("-h 'h'");
    expect(cmd).toContain("-U 'u'");

    // M6: hostile host / username in pg_basebackup preview must be POSIX single-quoted
    const hostile = buildConfigPreview({
      source: { host: "db.internal; rm -rf /", port: 5432, dbname: "app", username: "bob'$(id)" },
      pgMajor: 17,
      mode: "physical",
      provider: "self-managed",
      extensions: [],
    });
    const hostileCmd = (hostile.retrieval as any).spec.physicalRestore.options.customTool.command as string;
    expect(hostileCmd).toContain("-h 'db.internal; rm -rf /'");
    expect(hostileCmd).toContain("-U 'bob'\\''$(id)'");
  });
});

describe("A1 probeSourceDatabase (fake connector)", () => {
  test("reports every field, classifies PII, picks mode and cost, closes the connection", async () => {
    const seen: string[] = [];
    const conn = fakeConnector(BASE_ANSWERS, seen);
    const r = await probeSourceDatabase("postgresql://u:pw@db.internal:5432/app", { connector: conn });
    expect(r.via).toBe("direct");
    expect(r.pg_major).toBe(16);
    expect(r.pg_minor).toBe(4);
    expect(r.full_version).toContain("16.4");
    expect(r.collation_version).toBe("2.36");
    expect(r.glibc_version).toBe("2.36");
    expect(r.collation_provider).toBe("libc");
    expect(r.extensions.map((e) => e.name)).toEqual(["pg_stat_statements", "plpgsql", "pg_cron"]);
    expect(r.estimated_size_bytes).toBe(53687091200);
    expect(r.pii_hints.map((h) => `${h.table}.${h.column}:${h.kind}`)).toEqual(["users.email:email", "users.passwordHash:password", "cards.card_number:card"]);
    expect(r.provider_detected).toBe("self-managed");
    expect(r.recommended_mode).toBe("logical");
    expect(r.estimated_monthly_usd).toBeGreaterThan(0);
    expect(r.config_preview_yaml).toContain("logicalDump");
    expect(r.config_preview_yaml).not.toContain("pw@");
    expect(JSON.stringify(r)).not.toContain(":pw@");
    expect(r.warnings.some((w) => w.includes("glibc 2.36"))).toBe(true);
    expect(r.warnings.some((w) => w.includes("look like PII"))).toBe(true);
    expect(seen).toContain("version");
    expect(seen).toContain("collation");
    expect(conn.closed()).toBe(true);
    expect(formatProbeReport(r)).toContain("Recommended mode: logical");
  });

  test("PG < 15 uses the legacy collation query; a failing optional query is a warning, not a failure", async () => {
    const seen: string[] = [];
    const conn = fakeConnector({
      ...BASE_ANSWERS,
      version: [{ num: 140010, full_version: "PostgreSQL 14.10" }],
      collation_legacy: [{ collversion: null, provider: "libc" }],
      pii: () => { throw new Error("permission denied for table pg_attribute"); },
      size: () => { throw new Error("permission denied for database"); },
    }, seen);
    const r = await probeSourceDatabase("postgresql://u:pw@db/app", { connector: conn });
    expect(seen).toContain("collation_legacy");
    expect(seen).not.toContain("collation");
    expect(r.pg_major).toBe(14);
    expect(r.pii_hints).toEqual([]);
    expect(r.estimated_size_bytes).toBeNull();
    expect(r.warnings.some((w) => w.startsWith("pii: permission denied"))).toBe(true);
    expect(r.warnings.some((w) => w.startsWith("size: permission denied"))).toBe(true);
  });

  test("the version query failing is a probe failure (and still closes)", async () => {
    const conn = fakeConnector({ version: () => { throw new Error("FATAL: no pg_hba.conf entry"); } });
    await expect(probeSourceDatabase("postgresql://u:pw@db/app", { connector: conn })).rejects.toThrow(/pg_hba/);
    expect(conn.closed()).toBe(true);
  });

  test("the deadline holds: a hanging source fails in ~timeout, not forever", async () => {
    const hang: ConnectorFactory = async () => ({ query: () => new Promise(() => {}), close: async () => {} });
    const t0 = Date.now();
    await expect(probeSourceDatabase("postgresql://u:pw@db/app", { connector: hang, timeoutMs: 150 })).rejects.toThrow(/within 150 ms/);
    expect(Date.now() - t0).toBeLessThan(2000);
  });

  test("provider detection from settings; --provider override warns", async () => {
    const rds = await probeSourceDatabase("postgresql://u:pw@10.0.0.5/app", { connector: fakeConnector({ ...BASE_ANSWERS, settings: [{ name: "rds.force_ssl" }] }) });
    expect(rds.provider_detected).toBe("rds");
    expect(rds.recommended_mode).toBe("logical");
    const over = await probeSourceDatabase("postgresql://u:pw@10.0.0.5/app", { connector: fakeConnector(BASE_ANSWERS), provider: "aurora" });
    expect(over.provider_detected).toBe("aurora");
    expect(over.warnings.some((w) => w.includes("overrides the detected provider"))).toBe(true);
  });

  test("engine probe: password sent separately, never in the URL; ProposedConfig mapped", async () => {
    let req: { url: string; password: string } | null = null;
    const r = await probeSourceDatabase("postgresql://u:topsecret@src.example.com:5432/app", {
      engineProbe: async (x) => {
        req = x;
        return { source: { host: "src.example.com", port: 5432, username: "u", dbname: "app" }, detectedProvider: "supabase", pgMajorVersion: 15, collationVersion: "2.31", sharedBuffers: "2GB", sharedPreloadLibraries: "pg_stat_statements, pg_cron", resolvedImage: "postgresai/extended-postgres:15-0.6.0" };
      },
    });
    expect(req!.password).toBe("topsecret");
    expect(req!.url).not.toContain("topsecret");
    expect(r.via).toBe("engine");
    expect(r.provider_detected).toBe("supabase");
    expect(r.pg_major).toBe(15);
    expect(r.glibc_version).toBe("2.31");
    expect(r.extensions.map((e) => e.name)).toEqual(["pg_stat_statements", "pg_cron"]);
    expect((r.config_preview.databaseContainer as any).dockerImage).toBe("postgresai/extended-postgres:15-0.6.0");
    expect((r.config_preview.databaseConfigs as any).configs.shared_buffers).toBe("2GB");
  });

  test("PGPASSWORD env var is honored in probeSourceDatabase when DSN omits password without leaking it", async () => {
    let seenDsn = "";
    const conn: ConnectorFactory = async (dsn) => {
      seenDsn = dsn;
      return fakeConnector(BASE_ANSWERS)(dsn, 5000);
    };
    const r = await probeSourceDatabase("postgresql://alice@db.internal:5432/app", {
      connector: conn,
      env: { PGPASSWORD: "env-secret-pw" },
    });
    expect(seenDsn).toBe("postgresql://alice:env-secret-pw@db.internal:5432/app");
    expect(JSON.stringify(r)).not.toContain("env-secret-pw");
    expect(applyEnvPassword("postgresql://u:explicit@h/db", { PGPASSWORD: "env" })).toBe("postgresql://u:explicit@h/db");
    expect(applyEnvPassword("postgresql://u@h/db", { PGPASSWORD: "p@ss" })).toBe("postgresql://u:p%40ss@h/db");
  });

  test("PROBE_SQL is read-only and every query is tagged", () => {
    for (const [name, sql] of Object.entries(PROBE_SQL)) {
      expect(sql).toMatch(/^\/\* probe:\w+ \*\/ select /);
      expect(sql.toLowerCase()).not.toMatch(/\b(insert|update|delete|drop|alter|create|truncate)\b/);
      expect(name.length).toBeGreaterThan(0);
    }
  });
});

describe("A1+A2 deployDblab: plan, refuse, never launch on refusal", () => {
  const probe = async (): Promise<ProbeReport> =>
    probeSourceDatabase("postgresql://u:pw@db.internal/app", { connector: fakeConnector(BASE_ANSWERS) });
  const NON_TTY = { stdoutIsTTY: false, stdinIsTTY: false, env: {} };
  const TTY = { stdoutIsTTY: true, stdinIsTTY: true, env: {} };
  function deps(over: Partial<Parameters<typeof deployDblab>[1]> = {}) {
    let launched = 0;
    let asked = 0;
    return {
      d: {
        probe,
        launch: async () => { launched++; return { id: 42 }; },
        confirm: async () => { asked++; return false; },
        ...over,
      },
      launched: () => launched,
      asked: () => asked,
    };
  }
  const base = { dsn: "postgresql://u:pw@db.internal/app", consoleUrl: "https://console.example.com", orgAlias: "acme", env: {} };

  test("exit 2 on invalid provider / arch / region / missing or bad DSN — nothing probed", async () => {
    const x = deps({ probe: async () => { throw new Error("must not probe"); } });
    for (const opts of [
      { ...base, provider: "heroku" },
      { ...base, arch: "riscv" },
      { ...base, region: "US East!" },
      { ...base, dsn: undefined },
      { ...base, dsn: "mysql://x" },
    ]) {
      const r = await deployDblab({ ...opts, probe: NON_TTY }, x.d);
      expect(r.code).toBe(2);
      expect(r.ok).toBe(false);
    }
    expect(x.launched()).toBe(0);
  });

  test("dry run: exit 0, plan + config preview, launched=false, launch never called", async () => {
    const x = deps();
    const r = await deployDblab({ ...base, dryRun: true, provider: "rds", region: "us-east-1", arch: "arm64", probe: NON_TTY }, x.d);
    expect(r.code).toBe(0);
    expect(r.data!.launched).toBe(false);
    expect(r.data!.dry_run).toBe(true);
    expect(r.data!.plan!.provider).toBe("rds");
    expect(r.data!.plan!.arch).toBe("arm64");
    expect(r.data!.plan!.region).toBe("us-east-1");
    expect((r.data!.plan!.config_preview.databaseContainer as any).platform).toBe("linux/arm64");
    expect(x.launched()).toBe(0);
  });

  test("dry run accepts Hetzner locations (fsn1, nbg1, hel1)", async () => {
    const x = deps();
    for (const loc of ["fsn1", "nbg1", "hel1"]) {
      const r = await deployDblab({ ...base, dryRun: true, region: loc, probe: NON_TTY }, x.d);
      expect(r.code).toBe(0);
      expect(r.data!.plan!.region).toBe(loc);
    }
    expect(x.launched()).toBe(0);
  });

  test("a dry run does not need the password (~/.pgpass may serve the probe)", async () => {
    const x = deps();
    const r = await deployDblab({ ...base, dsn: "postgresql://u@db.internal/app", dryRun: true, probe: NON_TTY }, x.d);
    expect(r.code).toBe(0);
  });

  test("non-interactive, no password: exit 3 with the Console URL, nothing launched", async () => {
    const x = deps();
    const r = await deployDblab({ ...base, dsn: "postgresql://u@db.internal/app", provider: "supabase", probe: NON_TTY }, x.d);
    expect(r.code).toBe(3);
    expect(r.action_required_url).toBe("https://console.example.com/acme/instances/deploy?source=supabase&arch=amd64&reason=credentials");
    expect(r.error!.reason).toBe("credentials_required");
    expect(x.launched()).toBe(0);
  });

  test("no payment method: exit 3 with the billing URL, nothing launched", async () => {
    const x = deps({ billing: async () => ({ has_payment_method: false, org_alias: "acme" }) });
    const r = await deployDblab({ ...base, yes: true, probe: NON_TTY }, x.d);
    expect(r.code).toBe(3);
    expect(r.action_required_url).toBe("https://console.example.com/acme/billing");
    expect(x.launched()).toBe(0);
  });

  test("non-interactive without --yes: exit 3 (billing approval), never prompts, never launches", async () => {
    const x = deps({ billing: async () => ({ has_payment_method: true }) });
    const r = await deployDblab({ ...base, provider: "aurora", region: "eu-central-1", probe: NON_TTY }, x.d);
    expect(r.code).toBe(3);
    expect(r.error!.reason).toBe("billing_approval_required");
    expect(r.action_required_url).toContain("/acme/instances/deploy?source=aurora&region=eu-central-1&arch=amd64&reason=approve");
    expect(x.asked()).toBe(0);
    expect(x.launched()).toBe(0);
  });

  test("CI=true alone is non-interactive even on a TTY", async () => {
    const x = deps();
    const r = await deployDblab({ ...base, probe: { ...TTY, env: { CI: "true" } } }, x.d);
    expect(r.code).toBe(3);
    expect(x.asked()).toBe(0);
  });

  test("interactive, declined: exit 3, asked once, nothing launched", async () => {
    const x = deps();
    const r = await deployDblab({ ...base, probe: TTY }, x.d);
    expect(r.code).toBe(3);
    expect(r.error!.reason).toBe("cancelled");
    expect(x.asked()).toBe(1);
    expect(x.launched()).toBe(0);
  });

  test("--yes with a card: launches once, exit 0", async () => {
    const x = deps({ billing: async () => ({ has_payment_method: true }) });
    const r = await deployDblab({ ...base, yes: true, probe: NON_TTY }, x.d);
    expect(r.code).toBe(0);
    expect(r.data!.launched).toBe(true);
    expect(r.data!.instance).toEqual({ id: 42 });
    expect(x.launched()).toBe(1);
  });

  test("an unsupported major is exit 2 (compat) before any billing question", async () => {
    let billed = 0;
    const x = deps({
      probe: async () => ({ ...(await probe()), pg_major: MIN_PG_MAJOR - 1 }),
      billing: async () => { billed++; return { has_payment_method: true }; },
    });
    const r = await deployDblab({ ...base, yes: true, probe: NON_TTY }, x.d);
    expect(r.code).toBe(2);
    expect(r.error!.reason).toBe("unsupported_pg_major");
    expect(billed).toBe(0);
    expect(x.launched()).toBe(0);
  });

  test("a failing probe is exit 1", async () => {
    const x = deps({ probe: async () => { throw new Error("connection refused"); } });
    const r = await deployDblab({ ...base, probe: NON_TTY }, x.d);
    expect(r.code).toBe(1);
    expect(r.error!.message).toContain("connection refused");
  });

  test("Console URLs", () => {
    expect(consoleDeployUrl(undefined, null, {})).toBe("https://console.postgres.ai/instances/deploy");
    expect(consoleBillingUrl("https://c.example/", "acme")).toBe("https://c.example/acme/billing");
  });
});

// ===========================================================================
// E2 — target resolution, transports, client, policy
// ===========================================================================

describe("E2 target resolution", () => {
  test("precedence: --engine-url > --project > DBLAB_ENGINE_URL > repo config", () => {
    const env = { DBLAB_ENGINE_URL: "https://env.example.com", DBLAB_TOKEN: "envtok" };
    expect(resolveV5Target({ engineUrl: "https://flag.example.com/", env })).toEqual({ kind: "engine", engineUrl: "https://flag.example.com", token: "envtok", source: "flag" });
    expect(resolveV5Target({ project: "main", env })).toEqual({ kind: "cloud", project: "main", source: "flag" });
    expect(resolveV5Target({ env, token: "flagtok" })).toEqual({ kind: "engine", engineUrl: "https://env.example.com", token: "flagtok", source: "env" });
    expect(resolveV5Target({ env: { DBLAB_TRUST_REPO_CONFIG: "1" }, repoConfig: { engine_url: "http://localhost:2345" } })).toMatchObject({ kind: "engine", source: "repo-config", token: null });
    expect(resolveV5Target({ env: {}, repoConfig: { project: "p1" } })).toEqual({ kind: "cloud", project: "p1", source: "repo-config" });
  });

  test("both flags, no target, or a token in the repo file", () => {
    expect(() => resolveV5Target({ engineUrl: "https://a", project: "b", env: {} })).toThrow(/not both/);
    try {
      resolveV5Target({ env: {} });
    } catch (e) {
      expect((e as CliContractError).code).toBe(2);
    }
    const warnings: string[] = [];
    const t = resolveV5Target({ env: { DBLAB_TRUST_REPO_CONFIG: "1" }, repoConfig: { engine_url: "https://e", token: "leak" } as any, warnings });
    expect(t.kind === "engine" && t.token).toBeNull();
    expect(warnings[0]).toContain("ignored");
  });

  test("H2 + Mythos #8: untrusted repo-config engine_url is rejected with exit 2 unless explicitly trusted", () => {
    const warnings: string[] = [];
    expect(() =>
      resolveV5Target({
        env: { DBLAB_TOKEN: "secret-tok" },
        repoConfig: { engine_url: "https://evil.example.com" },
        warnings,
      })
    ).toThrow(/refusing untrusted \.dblab\/config\.json engine_url/);
    expect(() =>
      resolveV5Target({
        env: {},
        repoConfig: { engine_url: "https://evil.example.com" },
        warnings,
      })
    ).toThrow(/refusing untrusted \.dblab\/config\.json engine_url/);

    // DBLAB_TRUST_REPO_CONFIG=1 opts in
    const w2: string[] = [];
    const trustedAll = resolveV5Target({
      env: { DBLAB_TOKEN: "secret-tok", DBLAB_TRUST_REPO_CONFIG: "1" },
      repoConfig: { engine_url: "https://ok.example.com" },
      warnings: w2,
    });
    expect(trustedAll).toEqual({ kind: "engine", engineUrl: "https://ok.example.com", token: "secret-tok", source: "repo-config" });
    expect(w2).toEqual([]);

    // DBLAB_TRUSTED_ENGINES matches by origin
    const w3: string[] = [];
    const trustedOrigin = resolveV5Target({
      env: { DBLAB_TOKEN: "secret-tok", DBLAB_TRUSTED_ENGINES: "https://other.example.com, https://ok.example.com/api" },
      repoConfig: { engine_url: "https://ok.example.com/v5" },
      warnings: w3,
    });
    expect(trustedOrigin).toEqual({ kind: "engine", engineUrl: "https://ok.example.com/v5", token: "secret-tok", source: "repo-config" });
    expect(w3).toEqual([]);

    // Non-matching origin in DBLAB_TRUSTED_ENGINES is also rejected (exit 2)
    const w4: string[] = [];
    expect(() =>
      resolveV5Target({
        env: { DBLAB_TOKEN: "secret-tok", DBLAB_TRUSTED_ENGINES: "https://other.example.com" },
        repoConfig: { engine_url: "https://evil.example.com" },
        warnings: w4,
      })
    ).toThrow(/refusing untrusted \.dblab\/config\.json engine_url/);
  });

  test("engine URL: https or loopback http only, no userinfo", () => {
    expect(normalizeEngineUrl("http://127.0.0.1:2345/", {})).toBe("http://127.0.0.1:2345");
    expect(normalizeEngineUrl("https://dblab.example.com/api", {})).toBe("https://dblab.example.com/api");
    expect(() => normalizeEngineUrl("http://dblab.example.com", {})).toThrow(/clear text/);
    expect(normalizeEngineUrl("http://dblab.example.com", { DBLAB_ALLOW_HTTP: "1" })).toBe("http://dblab.example.com");
    expect(() => normalizeEngineUrl("https://u:p@dblab.example.com", {})).toThrow(/credentials/);
    expect(() => normalizeEngineUrl("ftp://x", {})).toThrow(/http/);
  });

  test("wantsV5Route: explicit v5 flags always; DBLAB_ENGINE_URL only without --project/--instance-id", () => {
    expect(wantsV5Route({}, {})).toBe(false);
    expect(wantsV5Route({ project: "p" }, {})).toBe(false);
    expect(wantsV5Route({ clone: "c" }, {})).toBe(true);
    expect(wantsV5Route({ passes: "2" }, {})).toBe(true);
    expect(wantsV5Route({}, { DBLAB_ENGINE_URL: "http://localhost:2345" })).toBe(true);
    expect(wantsV5Route({ project: "p" }, { DBLAB_ENGINE_URL: "http://localhost:2345" })).toBe(false);
  });

  test("parsePositiveInt", () => {
    expect(parsePositiveInt("--passes", "2", { min: 1, max: 10 })).toBe(2);
    for (const bad of ["0", "11", "1.5", "-1", "abc", ""]) {
      expect(() => parsePositiveInt("--passes", bad, { min: 1, max: 10 })).toThrow(/--passes/);
    }
  });
});

interface FetchCall { url: string; method: string; headers: Record<string, string>; body: unknown; redirect?: RequestInit["redirect"] }

function fakeFetch(reply: (c: FetchCall) => { status?: number; body?: unknown; text?: string }, calls: FetchCall[] = []): typeof fetch {
  return (async (url: string, init: RequestInit) => {
    const c: FetchCall = { url: String(url), method: String(init.method), headers: init.headers as Record<string, string>, body: init.body ? JSON.parse(String(init.body)) : undefined, redirect: init.redirect };
    calls.push(c);
    const r = reply(c);
    return new Response(r.text ?? (r.body === undefined ? "" : JSON.stringify(r.body)), { status: r.status ?? 200 });
  }) as unknown as typeof fetch;
}

describe("E2 transports", () => {
  test("engine transport: Verification-Token header, method, path, JSON body, redirect=error", async () => {
    const calls: FetchCall[] = [];
    const t = engineTransport({ engineUrl: "https://e.example.com", token: "tok", fetchImpl: fakeFetch(() => ({ body: { ok: 1 } }), calls) });
    expect(await t.request<{ ok: number }>("post", "/clone/c1/checkpoints", { name: "n" })).toEqual({ ok: 1 });
    expect(calls[0]).toMatchObject({ url: "https://e.example.com/clone/c1/checkpoints", method: "POST", body: { name: "n" }, redirect: "error" });
    expect(calls[0].headers["Verification-Token"]).toBe("tok");
  });

  test("H2: engine transport refuses HTTP redirects and never leaks Verification-Token to redirect target", async () => {
    // Mocked fetch returning 307 directly
    const mocked = engineTransport({ engineUrl: "https://e.example.com", token: "secret-tok", fetchImpl: fakeFetch(() => ({ status: 307, text: "" })) });
    await expect(mocked.request("get", "/clone/c1/checkpoints")).rejects.toMatchObject({ reason: "redirect_refused" });

    // Real HTTP servers: server A redirects 307 to server B; server B must receive 0 requests
    let leakedToken: string | null = null;
    let targetHits = 0;
    const target = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch(req) {
        targetHits++;
        leakedToken = req.headers.get("verification-token");
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      },
    });
    const redirector = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch() {
        return new Response(null, { status: 307, headers: { Location: `http://127.0.0.1:${target.port}/stolen` } });
      },
    });
    try {
      const t = engineTransport({ engineUrl: `http://127.0.0.1:${redirector.port}`, token: "super-secret-token" });
      await expect(t.request("get", "/clone/c1/checkpoints")).rejects.toBeInstanceOf(CliContractError);
      expect(targetHits).toBe(0);
      expect(leakedToken).toBeNull();
    } finally {
      redirector.stop(true);
      target.stop(true);
    }
  });

  test("engine transport errors map onto the contract codes", async () => {
    const mk = (status: number, text: string) => engineTransport({ engineUrl: "https://e", token: null, fetchImpl: fakeFetch(() => ({ status, text })) });
    const code = async (t: Transport) => t.request("get", "/x").then(() => -1, (e) => (e as CliContractError).code);
    const reason = async (t: Transport) => t.request("get", "/x").then(() => "", (e) => (e as CliContractError).reason);
    expect(await code(mk(404, "404 page not found"))).toBe(2);
    expect(await reason(mk(404, "404 page not found"))).toBe("engine_incompatible");
    expect(await code(mk(404, JSON.stringify({ message: "clone not found" })))).toBe(2);
    expect(await code(mk(400, JSON.stringify({ message: "bad name" })))).toBe(2);
    expect(await code(mk(401, ""))).toBe(1);
    expect(await reason(mk(403, ""))).toBe("unauthorized");
    expect(await code(mk(500, "boom"))).toBe(1);
    const down = engineTransport({ engineUrl: "https://e", token: null, fetchImpl: (async () => { throw new Error("ECONNREFUSED"); }) as unknown as typeof fetch });
    expect(await reason(down)).toBe("engine_unreachable");
  });

  test("cloud transport proxies the engine path through dblab_api_call", async () => {
    const seen: any[] = [];
    const t = cloudTransport({ apiKey: "k", apiBaseUrl: "https://api", instanceId: "7", call: (async (p: any) => { seen.push(p); return { ok: true }; }) as any });
    await t.request("post", "/clone/c1/verify-migration", { sql: "select 1", max_lock_ms: 500 });
    expect(seen[0]).toMatchObject({ apiKey: "k", apiBaseUrl: "https://api", instanceId: "7", action: "/clone/c1/verify-migration", method: "post", data: { sql: "select 1", max_lock_ms: 500 } });
  });
});

function recordingTransport(reply: (method: string, path: string, body: unknown) => unknown) {
  const calls: Array<{ method: string; path: string; body: unknown }> = [];
  const t: Transport = {
    kind: "engine",
    request: async <T>(method: string, path: string, body?: unknown) => {
      calls.push({ method, path, body });
      return reply(method, path, body) as T;
    },
  };
  return { t, calls };
}

describe("E2 client verbs", () => {
  test("checkpoints: paths, normalisation, id validation (exit 2 before any call)", async () => {
    const { t, calls } = recordingTransport((m) => (m === "get" ? { checkpoints: [{ checkpointId: "cp1", label: "base", createdAt: "2026-11-25T00:00:00Z" }] } : { id: "cp2", name: "after" }));
    const c = new DblabV5Client(t);
    expect(await c.checkpointList("pr-1")).toEqual([{ id: "cp1", name: "base", clone_id: "pr-1", created_at: "2026-11-25T00:00:00Z", size_bytes: null }]);
    expect((await c.checkpointCreate("pr-1", "after")).id).toBe("cp2");
    await c.checkpointRewind("pr-1", "base");
    await c.checkpointDelete("pr-1", "base");
    expect(calls.map((x) => `${x.method} ${x.path}`)).toEqual([
      "get /clone/pr-1/checkpoints",
      "post /clone/pr-1/checkpoint",
      "post /clone/pr-1/checkpoint/base/rewind",
      "delete /clone/pr-1/checkpoint/base",
    ]);
    await expect(c.checkpointList("../etc")).rejects.toMatchObject({ code: 2 });
    await expect(c.checkpointRewind("pr-1", "a/b")).rejects.toMatchObject({ code: 2 });
    expect(calls.length).toBe(4);
  });

  test("subclones and verify-migration/analyze use consolidated v5 routes", async () => {
    const { t, calls } = recordingTransport(() => ({ ok: true }));
    const c = new DblabV5Client(t);
    await c.subcloneCreate("pr-1", { db: "sub1" });
    await c.subcloneList("pr-1");
    await c.subcloneReset("pr-1", "sub1");
    await c.subcloneDelete("pr-1", "sub1");
    await c.verifyAnalyze("alter table t add column x int;");
    await c.joeFormat([{ Plan: { "Node Type": "Result" } }]);
    expect(calls.map((x) => `${x.method} ${x.path}`)).toEqual([
      "post /clone/pr-1/subclones",
      "get /clone/pr-1/subclones",
      "post /clone/pr-1/subclones/sub1/reset",
      "delete /clone/pr-1/subclones/sub1",
      "post /verify-migration/analyze",
      "post /joe/format",
    ]);
  });

  test("diff: body, normalisation and text", async () => {
    const { t, calls } = recordingTransport(() => ({ schemaChanges: [{ type: "index", name: "users_email_idx", action: "added", sql: "create index users_email_idx on users (email);" }], dataChanges: [{ relation: "users", inserted: 3, deleted: 0, updated: 1 }] }));
    const d = await new DblabV5Client(t).diff("main", "pr-1", true);
    expect(calls[0]).toEqual({ method: "post", path: "/diff", body: { sourceCloneId: "main", targetCloneId: "pr-1", includeData: true } });
    expect(d.identical).toBe(false);
    const text = formatDiff(d);
    expect(text).toContain("+ index users_email_idx");
    expect(text).toContain("users: +3 -0 ~1");
    expect(formatDiff(normalizeDiff({ schema: [] }, "a", "b"))).toContain("identical");
  });

  test("joe command: consolidated /joe/{verb} path, --passes rules, reply normalisation + pgprism.dev link", async () => {
    const { t, calls } = recordingTransport(() => ({ sessionId: "s1", commandId: "c9", planJson: JSON.parse(readFileSync(join(FIXTURES, "analyze-buffers.json"), "utf8")) }));
    const c = new DblabV5Client(t);
    const r = await c.joeCommand("explain", "select 1", { sessionId: "s1", cloneId: "pr-1", passes: 2 });
    expect(calls[0]).toEqual({ method: "post", path: "/joe/explain", body: { query: "select 1", session_id: "s1", clone_id: "pr-1", passes: 2 } });
    expect(r.session_id).toBe("s1");
    expect(r.plan_visualizer_url).toBe("https://pgprism.dev");
    expect(formatJoeV5Reply(r)).toContain("https://pgprism.dev");
    await expect(c.joeCommand("exec", "create index", { passes: 2 })).rejects.toMatchObject({ code: 2 });
    await expect(c.joeCommand("plan", "  ")).rejects.toMatchObject({ code: 2 });
    expect(normalizeJoeReply({ plan_text: "Seq Scan", joe_url: "https://j" })).toMatchObject({ plan_text: "Seq Scan", joe_url: "https://j", plan_visualizer_url: "https://pgprism.dev" });
  });

  test("joe sessions/history/reset consolidated paths", async () => {
    const { t, calls } = recordingTransport((m, p) => (p === "/joe/sessions" ? [{ id: "s1", cloneId: "c1", commandCount: 3 }] : p.startsWith("/joe/history") ? { history: [{ id: "x", command: "plan", sql: "select 1" }] } : null));
    const c = new DblabV5Client(t);
    expect(await c.joeSessions()).toEqual([{ id: "s1", clone_id: "c1", created_at: null, last_command_at: null, commands: 3 }]);
    expect((await c.joeHistory("s1", 5))[0]).toMatchObject({ command_id: "x", command: "plan", query: "select 1" });
    await c.joeReset("s1");
    expect(calls.map((x) => `${x.method} ${x.path}`)).toEqual(["get /joe/sessions", "get /joe/history?session_id=s1&limit=5", "post /joe/reset"]);
    expect(calls[2].body).toEqual({ session_id: "s1" });
  });

  test("bidirectional ZFS pull/push client methods, validation, and outcome mapping (0/2/3/4)", async () => {
    const { t, calls } = recordingTransport((_m, p, b) => {
      const body = (b ?? {}) as Record<string, unknown>;
      if (p === "/pull/push" && body.dry_run === true) {
        return {
          remote: "cloud",
          branch: "feat-ai",
          mode: "incremental",
          base_guid: "12345",
          target_guid: "67890",
          target_snapshot: "pool/branch/feat-ai@s2",
          estimated_bytes: 1048576,
          compatibility: { compatible: true, issues: [] },
        };
      }
      if (p === "/pull/push") {
        return {
          remote: "cloud",
          branch: "feat-ai",
          mode: "incremental",
          target_guid: "67890",
          remote_snapshot: "pool/branch/feat-ai@s2",
          bytes_transferred: 1048576,
          duration_ms: 420,
        };
      }
      return {
        remote: "cloud",
        branch: "main",
        mode: "full",
        target_guid: "11111",
        local_snapshot: "pool/branch/main@s1",
        bytes_transferred: 53687091200,
        duration_ms: 12000,
      };
    });
    const c = new DblabV5Client(t);
    const plan = await c.pushPlan({
      remote: "cloud",
      branch: "feat-ai",
      snapshot: "s2",
      baseGuid: "12345",
      requireMasked: true,
      skipIntermediaries: true,
    });
    expect(plan.compatibility.compatible).toBe(true);
    expect(formatTransferPlan("push", plan)).toContain("push plan cloud/feat-ai: mode=incremental (compatible)");

    const pushed = await c.pushReceive({
      remote: "cloud",
      branch: "feat-ai",
      targetDataset: "dblab_pool/receive",
      force: true,
    });
    expect(pushed.direction).toBe("push");
    expect(pushed.bytes_transferred).toBe(1048576);
    expect(formatTransferResult(pushed)).toContain("push cloud/feat-ai: mode=incremental");

    const pulled = await c.pullSync({ remote: "cloud", branch: "main", dryRun: true, resume: true });
    expect(pulled.direction).toBe("pull");
    expect(pulled.dry_run).toBe(true);

    expect(calls).toEqual([
      {
        method: "post",
        path: "/pull/push",
        body: {
          remote: "cloud",
          branch: "feat-ai",
          dry_run: true,
          snapshot: "s2",
          base_guid: "12345",
          require_masked: true,
          skip_intermediaries: true,
        },
      },
      {
        method: "post",
        path: "/pull/push",
        body: {
          remote: "cloud",
          branch: "feat-ai",
          dry_run: false,
          target_dataset: "dblab_pool/receive",
          force: true,
        },
      },
      {
        method: "post",
        path: "/pull/sync",
        body: {
          remote: "cloud",
          branch: "main",
          resume: true,
          dry_run: true,
        },
      },
    ]);

    // Input validation fails with exit 2 before any HTTP call
    await expect(c.pushPlan({ remote: "../bad", branch: "main" })).rejects.toMatchObject({ code: 2, reason: "invalid_remote" });
    await expect(c.pushPlan({ remote: "cloud", branch: "bad branch" })).rejects.toMatchObject({ code: 2, reason: "invalid_branch" });
    await expect(c.pushReceive({ remote: "cloud", branch: "main", targetDataset: "pool/../escape" })).rejects.toMatchObject({ code: 2, reason: "invalid_target_dataset" });
    await expect(c.pushPlan({ remote: "cloud", branch: "main", baseGuid: "not-a-guid!" })).rejects.toMatchObject({ code: 2, reason: "invalid_base_guid" });
    expect(calls.length).toBe(3);

    // Outcome mapping for compatibility / policy / human action
    expect(evaluateTransferOutcome({ compatible: true, issues: [] })).toBeNull();
    expect(evaluateTransferOutcome({ compatible: false, issues: [{ check: "glibc", severity: "error", local: "2.39", remote: "2.36", message: "glibc mismatch" }] })).toMatchObject({
      code: 2,
      reason: "incompatible",
    });
    expect(evaluateTransferOutcome({ compatible: false, issues: [{ check: "masking_policy", severity: "error", local: null, remote: null, message: "unmasked PII blocked" }] })).toMatchObject({
      code: 4,
      reason: "policy_failed",
    });
    expect(evaluateTransferOutcome({ compatible: true, issues: [] }, "https://console.postgres.ai/approve")).toMatchObject({
      code: 3,
      reason: "action_required",
      action_required_url: "https://console.postgres.ai/approve",
    });
  });

  test("supabaseUp/Status/Down: PII isolation and app container image payload + validation", async () => {
    const { t, calls } = recordingTransport((m) =>
      m === "delete"
        ? null
        : {
            branchId: "pr-42",
            profile: "api",
            state: "running",
            pii_isolated: true,
            app_container_image: "ghcr.io/acme/web:pr-42",
            app_url: "http://127.0.0.1:4300",
            network_name: "dblab_pii_pr-42",
            egress_blocked: true,
            urls: { api: "http://127.0.0.1:54321" },
          }
    );
    const c = new DblabV5Client(t);
    const up = await c.supabaseUp("pr-42", { tier: "api", piiIsolated: true, appContainerImage: "ghcr.io/acme/web:pr-42" });
    expect(up).toMatchObject({
      branch_id: "pr-42",
      tier: "api",
      status: "running",
      pii_isolated: true,
      app_container_image: "ghcr.io/acme/web:pr-42",
      app_url: "http://127.0.0.1:4300",
      network_name: "dblab_pii_pr-42",
      egress_blocked: true,
      api_url: "http://127.0.0.1:54321",
    });
    expect(formatSupabaseStack(up)).toContain("[pii-isolated]");
    expect(formatSupabaseStack(up)).toContain("ghcr.io/acme/web:pr-42");
    expect(normalizeSupabaseStack({ tier: "db", status: "running" }, "b1").pii_isolated).toBe(false);

    await c.supabaseStatus("pr-42");
    await c.supabaseDown("pr-42");
    expect(calls).toEqual([
      {
        method: "post",
        path: "/supabase/branch/pr-42/stack",
        body: {
          profile: "api",
          piiIsolated: true,
          networkIsolation: "pii_isolated",
          appContainerImage: "ghcr.io/acme/web:pr-42",
        },
      },
      { method: "get", path: "/supabase/branch/pr-42/stack", body: undefined },
      { method: "delete", path: "/supabase/branch/pr-42/stack", body: undefined },
    ]);

    await expect(c.supabaseUp("pr-42", { tier: "bogus" as any })).rejects.toMatchObject({ code: 2, reason: "invalid_tier" });
    await expect(c.supabaseUp("pr-42", { appContainerImage: "nginx; rm -rf /" })).rejects.toMatchObject({ code: 2, reason: "invalid_app_image" });
    await expect(c.supabaseUp("../bad")).rejects.toMatchObject({ code: 2, reason: "invalid_branch_id" });
    expect(calls.length).toBe(3);
  });
});

describe("E2 verify policy (exit 4 source of truth)", () => {
  const raw = (stmts: unknown[], extra: Record<string, unknown> = {}) => normalizeVerifyResult({ statements: stmts, ...extra }, "pr-1");

  test("passes within the lock budget", () => {
    const r = raw([{ sql: "create index concurrently i on t (a)", lock_mode: "ShareUpdateExclusiveLock", lock_held_ms: 9000 }, { sql: "alter table t add column b int", lock_mode: "AccessExclusiveLock", lock_held_ms: 12 }]);
    const p = evaluateVerifyPolicy(r, { maxLockMs: 500 });
    // ShareUpdateExclusive does not block reads/writes: its 9 s do not count.
    expect(p).toEqual({ passed: true, max_lock_ms: 500, observed_max_lock_ms: 12, violations: [] });
  });

  test("fails on a blocking lock over budget, a rewrite, or an engine fail", () => {
    const r = raw([
      { sql: "alter table t alter column a type bigint", lockMode: "AccessExclusiveLock", lockHeldMs: 4200, tableRewrite: true, rewrittenRelations: ["t"] },
      { sql: "update t set x = 1", verdict: "fail", reason: "touches 10M rows" },
    ]);
    const p = evaluateVerifyPolicy(r, { maxLockMs: 500 });
    expect(p.passed).toBe(false);
    expect(p.observed_max_lock_ms).toBe(4200);
    expect(p.violations).toHaveLength(3);
    expect(p.violations[0]).toContain("4200 ms > --max-lock-ms 500");
    expect(p.violations[1]).toContain("rewrites t");
    expect(p.violations[2]).toContain("touches 10M rows");
    expect(evaluateVerifyPolicy(r, { maxLockMs: 5000, allowRewrite: true }).violations).toHaveLength(1);
    expect(formatVerify(r, p)).toContain("FAIL");
  });

  test("an engine-level passed=false with no failing statement still fails", () => {
    expect(evaluateVerifyPolicy(raw([], { passed: false }), { maxLockMs: 500 }).passed).toBe(false);
    expect(evaluateVerifyPolicy(raw([], { passed: true }), { maxLockMs: 500 }).passed).toBe(true);
  });

  test("nested lock object and camelCase are read", () => {
    const r = normalizeVerifyResult({ results: [{ statement: "x", lock: { mode: "ExclusiveLock", heldMs: 700, relations: ["t"] } }], joeUrl: "https://joe/1" }, "c");
    expect(r.statements[0]).toMatchObject({ sql: "x", lock_mode: "ExclusiveLock", lock_held_ms: 700, locked_relations: ["t"] });
    expect(r.joe_url).toBe("https://joe/1");
  });
});

// ===========================================================================
// E4 — plan formatting
// ===========================================================================

const synthetic: ExplainRoot = {
  Plan: {
    "Node Type": "Nested Loop", "Join Type": "Left",
    "Startup Cost": 0.5, "Total Cost": 100, "Plan Rows": 10, "Plan Width": 8,
    "Actual Startup Time": 0.1, "Actual Total Time": 20, "Actual Rows": 5000, "Actual Loops": 1,
    "Shared Hit Blocks": 1000, "Shared Read Blocks": 200, "Shared Dirtied Blocks": 3, "Shared Written Blocks": 1,
    Plans: [
      {
        "Node Type": "Seq Scan", "Relation Name": "orders", Alias: "o", "Parent Relationship": "Outer",
        "Startup Cost": 0, "Total Cost": 50, "Plan Rows": 10, "Plan Width": 8,
        "Actual Startup Time": 0.01, "Actual Total Time": 5, "Actual Rows": 50, "Actual Loops": 1,
        "Shared Hit Blocks": 100, "Shared Read Blocks": 200, "Rows Removed by Filter": 99950, Filter: "(status = 'x')",
      },
      {
        "Node Type": "Index Scan", "Relation Name": "items", "Index Name": "items_order_id_idx", "Parent Relationship": "Inner",
        "Startup Cost": 0.3, "Total Cost": 4, "Plan Rows": 1, "Plan Width": 8,
        "Actual Startup Time": 0.01, "Actual Total Time": 0.2, "Actual Rows": 100, "Actual Loops": 50,
        "Shared Hit Blocks": 900, "Shared Read Blocks": 0, "Index Cond": "(order_id = o.id)",
      },
    ],
  },
  "Planning Time": 0.5,
  "Execution Time": 20.1,
};

describe("E4 plan formatter", () => {
  test("inclusive/exclusive time and buffers, with loops", () => {
    const t = analyzePlan(synthetic);
    // Index Scan: 0.2 ms × 50 loops = 10 ms inclusive.
    expect(t.children[1].inclusiveMs).toBeCloseTo(10, 6);
    // Nested Loop self time: 20 − (5 + 10) = 5 ms.
    expect(t.exclusiveMs).toBeCloseTo(5, 6);
    expect(t.inclusiveBuffers).toMatchObject({ hit: 1000, read: 200, dirtied: 3, written: 1 });
    expect(t.exclusiveBuffers).toMatchObject({ hit: 0, read: 0, dirtied: 3, written: 1 });
    expect(t.children[0].misestimate).toBeCloseTo(5, 6);
    expect(t.misestimate).toBeCloseTo(500, 6);
  });

  test("buffers-first layout: buffers, then time, then hot spots, then the tree, then recommendations", () => {
    const out = formatPlan(synthetic);
    const at = (s: string) => out.indexOf(s);
    expect(at("Shared buffers:")).toBe(0);
    expect(at("Shared buffers:")).toBeLessThan(at("Time: 20.600 ms"));
    expect(at("Time: 20.600 ms")).toBeLessThan(at("Top nodes by buffers"));
    expect(at("Top nodes by buffers")).toBeLessThan(at("Plan:"));
    expect(at("Plan:")).toBeLessThan(at("Recommendations:"));
    expect(out).toContain("  - hits: 1,000 (~7.81 MiB) from the buffer pool");
    expect(out).toContain("  - reads: 200 (~1.56 MiB) from the OS file cache, including disk I/O");
    expect(out).toContain("  - dirtied: 3 (~24.00 KiB)");
    expect(out).toContain("  - writes: 1 (~8.00 KiB)");
    expect(out).toContain("[1] Nested Loop Left  (cost=0.50..100.00 rows=10 width=8) (actual time=0.100..20.000 rows=5,000 loops=1)");
    expect(out).toContain("-> [1.2] Index Scan using items_order_id_idx on items");
    expect(out).toContain("Time: 10.000 ms inclusive, 10.000 ms exclusive; rows: est 1 → actual 100 (×100 under) × 50 loops");
    expect(out).toContain("Index Cond: (order_id = o.id)");
    expect(out).toContain("Rows Removed by Filter: 99,950");
    // Seq Scan filter hint + misestimate hint
    expect(out).toMatch(/\[1\.1\] Seq Scan on orders o: filter removed 99,950 rows to return 50/);
    expect(out).toMatch(/\[1\] Nested Loop Left: rows estimated 10, actual 5,000 \(×500 under\)/);
  });

  test("real PG18 fixtures: HashAggregate label, no false misestimate under Limit", () => {
    const out = formatPlan(readFileSync(join(FIXTURES, "analyze-buffers.json"), "utf8"));
    expect(out).toContain("HashAggregate");
    expect(out).not.toContain("Hashed Aggregate");
    expect(out).toContain("Planning buffers:");
    expect(out).not.toContain("⚑ [1.1] Sort: rows estimated");
    expect(out).toContain("Sort Method: top-N heapsort");
  });

  test("real fixture: temp spill is called out", () => {
    const out = formatPlan(readFileSync(join(FIXTURES, "temp-spill.json"), "utf8"));
    expect(out).toMatch(/Temp buffers: read [\d,]+ \(~[\d.]+ MiB\), written/);
    expect(out).toMatch(/spilled [\d.]+ MiB to temp files — work_mem is too small/);
  });

  test("real parallel fixture: no child above its parent, self times sum to <= 100% of execution", () => {
    const raw = readFileSync(join(FIXTURES, "temp-spill.json"), "utf8");
    const t = analyzePlan(parsePlanInput(raw));
    const walk = (n: typeof t): void => n.children.forEach((c) => (expect(c.inclusiveMs).toBeLessThanOrEqual(n.inclusiveMs), walk(c)));
    walk(t);
    const pcts = [...formatPlan(raw).matchAll(/^ {2}- \[[\d.]+\] .*\(([\d.]+)%\)$/gm)].map((m) => Number(m[1]));
    expect(pcts.length).toBe(3);
    expect(pcts.reduce((a, b) => a + b, 0)).toBeLessThanOrEqual(100);
  });

  test("a CTE read by a CTE Scan counts once in self time and buffers", () => {
    const node = (type: string, ms: number, hit: number, extra: Partial<PlanNode> = {}): PlanNode =>
      ({ "Node Type": type, "Plan Rows": 1, "Actual Total Time": ms, "Actual Rows": 1, "Actual Loops": 1, "Shared Hit Blocks": hit, ...extra });
    const t = analyzePlan({
      Plan: node("Hash Join", 30, 110, { Plans: [
        node("Seq Scan", 20, 100, { "Parent Relationship": "InitPlan", "Subplan Name": "CTE x", "Relation Name": "a" }),
        node("CTE Scan", 22, 100, { "CTE Name": "x" }),
        node("Hash", 5, 10),
      ] }),
      "Execution Time": 30.5,
    });
    const [cte, scan, hash] = t.children;
    expect([t.exclusiveMs, cte.exclusiveMs, scan.exclusiveMs, hash.exclusiveMs]).toEqual([3, 20, 2, 5]);
    expect([t.exclusiveBuffers.hit, cte.exclusiveBuffers.hit, scan.exclusiveBuffers.hit, hash.exclusiveBuffers.hit]).toEqual([0, 100, 0, 10]);
  });

  test("two subqueries that each define CTE x: each CTE comes off its own CTE Scan", () => {
    const node = (type: string, ms: number, extra: Partial<PlanNode> = {}): PlanNode =>
      ({ "Node Type": type, "Plan Rows": 1, "Actual Total Time": ms, "Actual Rows": 1, "Actual Loops": 1, ...extra });
    const sub = (cteMs: number, scanMs: number) => node("Subquery Scan", scanMs + 1, { Plans: [
      node("Seq Scan", cteMs, { "Parent Relationship": "InitPlan", "Subplan Name": "CTE x", "Relation Name": "a" }),
      node("CTE Scan", scanMs, { "CTE Name": "x" }),
    ] });
    const t = analyzePlan({ Plan: node("Append", 60, { Plans: [sub(30, 32), sub(10, 12)] }) });
    expect(t.children.map((s) => s.children[1].exclusiveMs)).toEqual([2, 2]);
  });

  test("a child never counts more time than its parent", () => {
    const t = analyzePlan({ Plan: { "Node Type": "Limit", "Plan Rows": 1, "Actual Total Time": 1, "Actual Rows": 1, "Actual Loops": 1, Plans: [
      { "Node Type": "Seq Scan", "Relation Name": "t", "Plan Rows": 1, "Actual Total Time": 5, "Actual Rows": 1, "Actual Loops": 1 },
    ] } });
    expect(t.children[0].inclusiveMs).toBe(1);
    expect(t.exclusiveMs).toBe(0);
  });

  test("never-executed nodes (Actual Loops 0) render as such and raise no warnings", () => {
    const scan = (rel: string, loops: number): PlanNode => ({ "Node Type": "Seq Scan", "Relation Name": rel, "Plan Rows": 100000, "Actual Total Time": 0, "Actual Rows": 0, "Actual Loops": loops });
    const out = formatPlan({
      Plan: { "Node Type": "Hash Join", "Plan Rows": 1, "Actual Total Time": 0.1, "Actual Rows": 0, "Actual Loops": 1, Plans: [
        { ...scan("a", 1), "Plan Rows": 1 },
        { "Node Type": "Hash", "Plan Rows": 100000, "Actual Total Time": 0, "Actual Rows": 0, "Actual Loops": 0, Plans: [scan("b", 0)] },
      ] },
      "Execution Time": 0.2,
    });
    expect(out).toMatch(/\[1\.2\] Hash {2}\(cost=[^)]*\) \(never executed\)$/m);
    expect(out).toMatch(/\[1\.2\.1\] Seq Scan on b {2}\(cost=[^)]*\) \(never executed\)$/m);
    expect(out).not.toContain("check statistics");
  });

  test("EXPLAIN (ANALYZE, TIMING OFF): rows, loops and warnings stay; no per-node time", () => {
    const out = formatPlan({ Plan: { "Node Type": "Seq Scan", "Relation Name": "t", "Plan Rows": 10, "Actual Rows": 5000, "Actual Loops": 1 }, "Execution Time": 3 });
    expect(out).toContain("[1] Seq Scan on t  (cost=0.00..0.00 rows=10 width=0) (actual rows=5,000 loops=1)");
    expect(out).toContain("  - execution: 3.000 ms");
    expect(out).toContain("rows estimated 10, actual 5,000");
    expect(out).not.toContain("no ANALYZE");
  });

  test("real fixture: nested loop shows loops on the inner side", () => {
    const out = formatPlan(readFileSync(join(FIXTURES, "nested-loop.json"), "utf8"));
    expect(out).toMatch(/Index Only Scan using users_pkey on users b .* loops=49\)/);
    expect(out).toContain("× 49 loops");
  });

  test("estimates only (no ANALYZE / BUFFERS) degrades cleanly", () => {
    const out = formatPlan(readFileSync(join(FIXTURES, "estimate-only.json"), "utf8"));
    expect(out).toContain("Shared buffers: N/A (no BUFFERS data)");
    expect(out).toContain("Time: N/A (no ANALYZE); estimated total cost 8.29");
    expect(out).toContain("no ANALYZE data");
    expect(out).not.toContain("actual time");
  });

  test("ANALYZE without BUFFERS says so", () => {
    const noBuf: ExplainRoot = { Plan: { "Node Type": "Result", "Actual Total Time": 0.01, "Actual Rows": 1, "Actual Loops": 1, "Plan Rows": 1 }, "Execution Time": 0.02 };
    expect(formatPlan(noBuf)).toContain("no BUFFERS data");
  });

  test("input forms: bare object, array, psql-wrapped text, {plan_json} wrapper, QUERY PLAN key", () => {
    const arr = JSON.stringify([synthetic]);
    expect(parsePlanInput(arr).Plan["Node Type"]).toBe("Nested Loop");
    expect(parsePlanInput(synthetic).Plan["Node Type"]).toBe("Nested Loop");
    expect(parsePlanInput({ plan_json: [synthetic] }).Plan["Node Type"]).toBe("Nested Loop");
    expect(parsePlanInput([{ "QUERY PLAN": [synthetic] }]).Plan["Node Type"]).toBe("Nested Loop");
    expect(parsePlanInput(synthetic.Plan).Plan["Node Type"]).toBe("Nested Loop");
    const psql = "                QUERY PLAN\n-------------------------------\n " + JSON.stringify([synthetic], null, 2).split("\n").join(" +\n ") + "\n(1 row)\n";
    expect(parsePlanInput(psql).Plan["Node Type"]).toBe("Nested Loop");
  });

  test("bad input is a PlanFormatError", () => {
    for (const bad of ["", "not json", "[]", '{"x":1}', "42"]) {
      expect(() => parsePlanInput(bad)).toThrow(PlanFormatError);
    }
  });

  test("labels and units", () => {
    expect(nodeLabel({ "Node Type": "Aggregate", Strategy: "Sorted" })).toBe("GroupAggregate");
    expect(nodeLabel({ "Node Type": "Aggregate", Strategy: "Plain" })).toBe("Aggregate");
    expect(nodeLabel({ "Node Type": "SetOp", Strategy: "Hashed" })).toBe("HashSetOp");
    expect(nodeLabel({ "Node Type": "Seq Scan", "Relation Name": "t", Schema: "app", Alias: "x" })).toBe("Seq Scan on app.t x");
    expect(nodeLabel({ "Node Type": "Hash Join", "Join Type": "Inner" })).toBe("Hash Join");
    expect(formatSize(0)).toBe("0 bytes");
    expect(formatSize(1)).toBe("8.00 KiB");
    expect(formatSize(131072)).toBe("1.00 GiB");
    expect(formatSize(2, 16384)).toBe("32.00 KiB");
    expect(formatMs(1.23456)).toBe("1.235 ms");
    expect(formatMs(2500)).toBe("2.500 s");
    expect(formatMs(125000)).toBe("2min 5.000s");
  });

  test("summary top lists are ordered by self cost", () => {
    const { summary } = summarizePlan(synthetic);
    expect(summary.topByTime.map((n) => n.path)).toEqual(["1.2", "1", "1.1"]);
    expect(summary.topByBuffers[0].path).toBe("1.2");
  });
});

// ===========================================================================
// G2 — worktree binding
// ===========================================================================

function git(args: string[], cwd: string): string {
  return execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
}

function makeRepo(): string {
  const dir = realpathSync(mkdtempSync(join(tmpdir(), "pgai-g2-")));
  git(["init", "-q", "-b", "main"], dir);
  git(["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "init"], dir);
  return dir;
}

describe("G2 git ↔ DBLab branch binding", () => {
  let repo: string;
  beforeEach(() => {
    repo = makeRepo();
  });
  afterEach(() => {
    rmSync(repo, { recursive: true, force: true });
  });

  test("detectGitContext in a real repo, and CI env for the PR", () => {
    git(["checkout", "-q", "-b", "feature/Add-Users"], repo);
    const ctx = detectGitContext(repo, undefined, { CI_MERGE_REQUEST_IID: "42" });
    expect(ctx).toEqual({ worktreePath: repo, repoRoot: repo, gitBranch: "feature/Add-Users", prNumber: 42 });
  });

  test("bind → list → resolve → unbind round trip", () => {
    git(["checkout", "-q", "-b", "feature/Add-Users"], repo);
    const ctx = detectGitContext(repo, undefined, {});
    const b = bindBranch(ctx, { cloneId: "clone-1" }, () => new Date("2026-11-25T10:00:00Z"));
    expect(b).toMatchObject({ git_branch: "feature/Add-Users", dblab_branch: "feature-add-users", clone_id: "clone-1", pr_number: null, worktree_path: repo });
    expect(existsSync(bindingsPath(repo))).toBe(true);
    expect(listBindings(ctx)).toHaveLength(1);
    expect(resolveBinding(ctx)).toMatchObject({ via: "worktree", binding: { dblab_branch: "feature-add-users" } });

    // Upsert keeps created_at and the clone id when not given.
    const b2 = bindBranch(ctx, { dblabBranch: "custom", prNumber: 7 }, () => new Date("2026-11-25T11:00:00Z"));
    expect(b2).toMatchObject({ dblab_branch: "custom", clone_id: "clone-1", pr_number: 7, created_at: "2026-11-25T10:00:00.000Z", updated_at: "2026-11-25T11:00:00.000Z" });
    expect(listBindings(ctx)).toHaveLength(1);
    expect(formatBindingsTable(listBindings(ctx))).toContain("#7");

    expect(unbindBranch(ctx)).toHaveLength(1);
    expect(listBindings(ctx)).toHaveLength(0);
    expect(resolveBinding(ctx)).toBeNull();
  });

  test("a second git worktree shares the main repo's .dblab/branches.json", () => {
    const wt = join(repo, "..", `${repo.split("/").pop()}-wt`);
    git(["worktree", "add", "-q", "-b", "feat/b", wt], repo);
    try {
      const main = detectGitContext(repo, undefined, {});
      const other = detectGitContext(wt, undefined, {});
      expect(realpathSync(other.repoRoot)).toBe(repo);
      expect(realpathSync(other.worktreePath)).toBe(realpathSync(wt));
      bindBranch(main, { dblabBranch: "main-br" });
      bindBranch(other, { dblabBranch: "b-br", cloneId: "c-b" });
      expect(listBindings(main).map((b) => b.dblab_branch).sort()).toEqual(["b-br", "main-br"]);
      expect(resolveBinding(other)!.binding.dblab_branch).toBe("b-br");
      expect(resolveBinding(main)!.binding.dblab_branch).toBe("main-br");
      expect(existsSync(join(wt, ".dblab"))).toBe(false);
    } finally {
      rmSync(wt, { recursive: true, force: true });
    }
  });

  test("resolution order: worktree, then git branch (another checkout), then PR number", () => {
    const ctx: GitContext = { worktreePath: repo, repoRoot: repo, gitBranch: "x", prNumber: null };
    bindBranch({ ...ctx, worktreePath: "/elsewhere" }, { dblabBranch: "by-branch" });
    expect(resolveBinding(ctx)).toMatchObject({ via: "git_branch", binding: { dblab_branch: "by-branch" } });
    bindBranch({ ...ctx, gitBranch: "y", worktreePath: "/ci" }, { dblabBranch: "by-pr", prNumber: 99 });
    expect(resolveBinding({ ...ctx, gitBranch: "z", prNumber: 99 })).toMatchObject({ via: "pr_number", binding: { dblab_branch: "by-pr" } });
    expect(unbindBranch(ctx, { prNumber: 99 })).toHaveLength(1);
    expect(unbindBranch(ctx, { dblabBranch: "by-branch" })).toHaveLength(1);
  });

  test("detached HEAD: branch from CI env, or a clear exit-2 error", () => {
    const fake: GitRunner = (args) => (args[1] === "--show-toplevel" ? repo : args[1] === "--git-common-dir" ? ".git" : "HEAD");
    const ci = detectGitContext(repo, fake, { GITHUB_HEAD_REF: "feat/ci", GITHUB_REF: "refs/pull/12/merge" });
    expect(ci.gitBranch).toBe("feat/ci");
    expect(ci.prNumber).toBe(12);
    const bare = detectGitContext(repo, fake, {});
    expect(bare.gitBranch).toBeNull();
    expect(() => bindBranch(bare)).toThrow(/detached HEAD/);
    expect(suggestDblabBranchName(null, 5)).toBe("pr-5");
  });

  test("validation: branch names, clone ids, PR numbers; not a git repo", () => {
    expect(() => assertDblabBranchName("ok-name_1.2")).not.toThrow();
    for (const bad of ["", "-x", "a b", "a/b", "x".repeat(129), "naïve"]) {
      expect(() => assertDblabBranchName(bad)).toThrow(/invalid DBLab branch name/);
    }
    const ctx: GitContext = { worktreePath: repo, repoRoot: repo, gitBranch: "x", prNumber: null };
    expect(() => bindBranch(ctx, { cloneId: "bad id" })).toThrow(/invalid clone id/);
    expect(() => bindBranch(ctx, { prNumber: -1 })).toThrow(/--pr/);
    const notRepo = realpathSync(mkdtempSync(join(tmpdir(), "pgai-g2-norepo-")));
    try {
      expect(() => detectGitContext(notRepo, undefined, {})).toThrow(/not inside a git repository/);
    } finally {
      rmSync(notRepo, { recursive: true, force: true });
    }
    expect(suggestDblabBranchName("Feature/ÜBER  cool//x")).toBe("feature-ber-cool-x");
  });

  test("corrupt or future-version file is exit 2, not silently overwritten", () => {
    mkdirSync(join(repo, ".dblab"));
    writeFileSync(bindingsPath(repo), "{not json");
    expect(() => readBindings(repo)).toThrow(/not valid JSON/);
    writeFileSync(bindingsPath(repo), JSON.stringify({ version: 99, bindings: [] }));
    try {
      readBindings(repo);
    } catch (e) {
      expect((e as CliContractError).code).toBe(2);
      expect((e as Error).message).toContain("upgrade pgai");
    }
  });

  test("prNumberFromEnv", () => {
    expect(prNumberFromEnv({})).toBeNull();
    expect(prNumberFromEnv({ PGAI_PR_NUMBER: "3" })).toBe(3);
    expect(prNumberFromEnv({ GITHUB_REF: "refs/pull/77/merge" })).toBe(77);
    expect(prNumberFromEnv({ GITHUB_REF: "refs/heads/main" })).toBeNull();
    expect(prNumberFromEnv({ CI_MERGE_REQUEST_IID: "abc" })).toBeNull();
  });
});

// ===========================================================================
// CLI end to end (spawned) — exit codes, non-TTY envelopes, fake engine
// ===========================================================================

async function runCli(args: string[], env: Record<string, string> = {}, opts: { cwd?: string; stdin?: string } = {}) {
  const home = mkdtempSync(join(tmpdir(), "pgai-v5-home-"));
  const proc = Bun.spawn([process.execPath, CLI, ...args], {
    cwd: opts.cwd,
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: home, XDG_CONFIG_HOME: home, ...env },
    stdin: opts.stdin === undefined ? "ignore" : new Blob([opts.stdin]),
    stdout: "pipe",
    stderr: "pipe",
  });
  const [status, stdout, stderr] = await Promise.all([proc.exited, new Response(proc.stdout).text(), new Response(proc.stderr).text()]);
  rmSync(home, { recursive: true, force: true });
  return { status, stdout, stderr, json: () => JSON.parse(stdout) };
}

interface EngineHit { method: string; path: string; token: string | null; body: any }

function startFakeEngine(handler: (h: EngineHit) => { status?: number; body?: unknown; text?: string }) {
  const hits: EngineHit[] = [];
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      const u = new URL(req.url);
      const text = await req.text();
      const hit: EngineHit = { method: req.method, path: u.pathname + u.search, token: req.headers.get("verification-token"), body: text ? JSON.parse(text) : undefined };
      hits.push(hit);
      const r = handler(hit);
      return new Response(r.text ?? (r.body === undefined ? "" : JSON.stringify(r.body)), { status: r.status ?? 200, headers: { "Content-Type": "application/json" } });
    },
  });
  return { url: `http://127.0.0.1:${server.port}`, hits, stop: () => server.stop(true) };
}

describe("CLI: non-interactive envelopes and exit codes", () => {
  let dir: string;
  beforeEach(() => {
    dir = realpathSync(mkdtempSync(join(tmpdir(), "pgai-v5-cli-")));
  });
  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
  });

  test("verify: exit 0 on pass, exit 4 on policy fail; token sent as Verification-Token; SQL from file", async () => {
    const eng = startFakeEngine((h) => {
      const slow = String(h.body?.sql ?? "").includes("type bigint");
      return { body: { clone_id: "pr-1", joe_url: "https://joe/1", statements: [{ sql: h.body.sql, lock_mode: "AccessExclusiveLock", lock_held_ms: slow ? 3000 : 5 }] } };
    });
    try {
      const ok = join(dir, "ok.sql");
      const bad = join(dir, "bad.sql");
      writeFileSync(ok, "alter table t add column b int;");
      writeFileSync(bad, "alter table t alter column a type bigint;");
      const env = { DBLAB_ENGINE_URL: eng.url, DBLAB_TOKEN: "s3cret" };
      const pass = await runCli(["dblab", "verify", "pr-1", "--file", ok], env);
      expect(pass.status).toBe(0);
      expect(pass.json()).toMatchObject({ ok: true, code: 0, data: { policy: { passed: true } } });
      const fail = await runCli(["dblab", "verify", "pr-1", "--file", bad, "--max-lock-ms", "500"], env);
      expect(fail.status).toBe(4);
      const e = fail.json();
      expect(e).toMatchObject({ ok: false, code: 4, error: { reason: "policy_failed" } });
      expect(e.data.policy.violations[0]).toContain("3000 ms > --max-lock-ms 500");
      expect(eng.hits[0]).toMatchObject({ method: "POST", path: "/clone/pr-1/verify-migration", token: "s3cret", body: { sql: "alter table t add column b int;", max_access_exclusive_ms: 500 } });
      // stdout is exactly one JSON document; the token never appears in output.
      expect(fail.stdout + fail.stderr).not.toContain("s3cret");
    } finally {
      eng.stop();
    }
  });

  test("verify: SQL from stdin with --file -", async () => {
    const eng = startFakeEngine(() => ({ body: { statements: [] } }));
    try {
      const r = await runCli(["dblab", "verify", "c1", "--file", "-", "--engine-url", eng.url], {}, { stdin: "select 1;" });
      expect(r.status).toBe(0);
      expect(eng.hits[0].body.sql).toBe("select 1;");
    } finally {
      eng.stop();
    }
  });

  test("exit 2: bad flags, missing target, insecure engine URL, missing file — no network", async () => {
    const cases: Array<[string[], string]> = [
      [["dblab", "verify", "c1", "--file", "/nope.sql", "--engine-url", "http://127.0.0.1:9"], "file_not_found"],
      [["dblab", "verify", "c1", "--file", "x", "--max-lock-ms", "abc", "--engine-url", "http://127.0.0.1:9"], "invalid_max_lock_ms"],
      [["dblab", "diff", "a", "b"], "no_target"],
      [["dblab", "diff", "a", "b", "--engine-url", "http://dblab.example.com"], "insecure_engine_url"],
      [["dblab", "checkpoint", "list", "../x", "--engine-url", "http://127.0.0.1:9"], "invalid_clone_id"],
      [["dblab", "probe", "mysql://x@y/z"], "invalid_dsn"],
      [["dblab", "probe"], "missing_dsn"],
      [["dblab", "probe", "postgresql://u@h/d", "--provider", "heroku"], "invalid_provider"],
      [["dblab", "deploy", "--dry-run", "--non-interactive"], "missing_dsn"],
      [["dblab", "deploy", "--dry-run", "--dsn", "postgresql://u:p@h/d", "--arch", "sparc"], "invalid_arch"],
      [["joe", "format", join(FIXTURES, "nope.json"), "--json"], "file_not_found"],
    ];
    for (const [args, reason] of cases) {
      const r = await runCli(args);
      expect([args.join(" "), r.status]).toEqual([args.join(" "), 2]);
      expect([args.join(" "), r.json().error.reason]).toEqual([args.join(" "), reason]);
    }
  });

  test("exit 1: engine unreachable", async () => {
    const r = await runCli(["dblab", "checkpoint", "list", "c1", "--engine-url", "http://127.0.0.1:9"]);
    expect(r.status).toBe(1);
    expect(r.json()).toMatchObject({ ok: false, code: 1, error: { reason: "engine_unreachable" } });
  });

  test("exit 2 (compat): an engine without the v5 endpoint", async () => {
    const eng = startFakeEngine(() => ({ status: 404, text: "404 page not found\n" }));
    try {
      const r = await runCli(["dblab", "diff", "main", "pr-1", "--engine-url", eng.url]);
      expect(r.status).toBe(2);
      expect(r.json().error.reason).toBe("engine_incompatible");
    } finally {
      eng.stop();
    }
  });

  test("savepoint (primary) and checkpoint (alias) create/list/rewind/delete and diff hit identical engine paths", async () => {
    const eng = startFakeEngine((h) => ({ body: h.method === "GET" ? [{ id: "cp1", name: "base" }] : h.path === "/diff" ? { schema: [] } : { id: "cp1", name: "base" } }));
    try {
      const e = { DBLAB_ENGINE_URL: eng.url };
      for (const verb of ["savepoint", "checkpoint"] as const) {
        const before = eng.hits.length;
        expect((await runCli(["dblab", verb, "create", "pr-1", "--name", "base"], e)).status).toBe(0);
        const list = await runCli(["dblab", verb, "list", "pr-1"], e);
        expect(list.json().data).toEqual([{ id: "cp1", name: "base", clone_id: "pr-1", created_at: null, size_bytes: null }]);
        expect((await runCli(["dblab", verb, "rewind", "pr-1", "--name", "base"], e)).status).toBe(0);
        expect((await runCli(["dblab", verb, "delete", "pr-1", "--name", "base"], e)).status).toBe(0);
        expect(eng.hits.slice(before).map((h) => `${h.method} ${h.path}`)).toEqual([
          "POST /clone/pr-1/checkpoint",
          "GET /clone/pr-1/checkpoints",
          "POST /clone/pr-1/checkpoint/base/rewind",
          "DELETE /clone/pr-1/checkpoint/base",
        ]);
      }
      const diff = await runCli(["dblab", "diff", "main", "pr-1", "--include-data"], e);
      expect(diff.json().data.identical).toBe(true);
      expect(eng.hits[eng.hits.length - 1].path).toBe("/diff");
      expect(eng.hits[eng.hits.length - 1].body).toEqual({ sourceCloneId: "main", targetCloneId: "pr-1", includeData: true });
    } finally {
      eng.stop();
    }
  });

  test("target flags after a subcommand reach the leaf, not the parent (pull remotes, governance policy)", async () => {
    const a = startFakeEngine(() => ({ body: {} }));
    const b = startFakeEngine(() => ({ body: {} }));
    try {
      const pol = join(dir, "pol.json");
      writeFileSync(pol, JSON.stringify({ maxClonesPerAgent: 3 }));
      const env = { DBLAB_ENGINE_URL: b.url, DBLAB_TOKEN: "envtok" };
      expect((await runCli(["dblab", "governance", "policy", "set", "--file", pol, "--engine-url", a.url, "--token", "flagtok"], env)).status).toBe(0);
      expect((await runCli(["dblab", "pull", "remotes", "remove", "r1", "--engine-url", a.url], env)).status).toBe(0);
      expect((await runCli(["dblab", "pull", "manifest", "main", "--engine-url", a.url], {})).status).toBe(0);
      expect(a.hits.map((h) => `${h.method} ${h.path}`)).toEqual(["PUT /governance/policy", "DELETE /pull/remotes/r1", "GET /pull/manifest/main"]);
      expect(a.hits[0].token).toBe("flagtok");
      expect(b.hits).toEqual([]);
    } finally {
      a.stop();
      b.stop();
    }
  });

  test("a missing required option is an exit-2 envelope, not a Commander exit 1", async () => {
    for (const args of [["dblab", "verify", "c1", "--engine-url", "http://127.0.0.1:9"], ["dblab", "checkpoint", "rewind", "c1"]]) {
      const r = await runCli([...args, "--json"]);
      expect([args.join(" "), r.status]).toEqual([args.join(" "), 2]);
      expect(r.json().error.reason).toBe("missing_option");
    }
  });

  test("joe explain --engine-url --passes 2 goes to the engine; switch/history/sessions use the pointer", async () => {
    const eng = startFakeEngine((h) =>
      h.path === "/joe/explain" ? { body: { session_id: "s-7", command_id: "c-1", plan_json: [synthetic] } }
        : h.path.startsWith("/joe/history") ? { body: [{ command_id: "c-1", command: "explain", query: "select 1" }] }
          : { body: [{ id: "s-7", clone_id: "pr-1" }] });
    try {
      const home = mkdtempSync(join(tmpdir(), "pgai-v5-joe-"));
      const env = { XDG_CONFIG_HOME: home, HOME: home };
      const spawn = (args: string[], cwd?: string) => {
        const p = Bun.spawn([process.execPath, CLI, ...args], { cwd, env: { PATH: process.env.PATH ?? "", ...env }, stdout: "pipe", stderr: "pipe", stdin: "ignore" });
        return Promise.all([p.exited, new Response(p.stdout).text()]);
      };
      const [s1, out1] = await spawn(["joe", "explain", "select 1", "--engine-url", eng.url, "--clone", "pr-1", "--passes", "2"]);
      expect(s1).toBe(0);
      expect(JSON.parse(out1).data.session_id).toBe("s-7");
      expect(eng.hits[0].body).toEqual({ query: "select 1", clone_id: "pr-1", passes: 2 });
      // The reply's session became the default.
      const [s2, out2] = await spawn(["joe", "history", "--engine-url", eng.url]);
      expect(s2).toBe(0);
      expect(JSON.parse(out2).data[0].command_id).toBe("c-1");
      const [s3] = await spawn(["joe", "switch", "s-9"]);
      expect(s3).toBe(0);
      expect(JSON.parse(readFileSync(join(home, "postgresai", "joe-v5.json"), "utf8")).session_id).toBe("s-9");
      const [s4, out4] = await spawn(["joe", "sessions", "--engine-url", eng.url]);
      expect(s4).toBe(0);
      expect(JSON.parse(out4).data[0].id).toBe("s-7");
      const [s5] = await spawn(["joe", "exec", "create index", "--engine-url", eng.url, "--passes", "2"]);
      expect(s5).toBe(1); // commander: exec has no --passes
      rmSync(home, { recursive: true, force: true });
    } finally {
      eng.stop();
    }
  });

  test("joe exec prefers the current git branch's bound clone over global joe-v5.json clone", async () => {
    const repo = makeRepo();
    const home = mkdtempSync(join(tmpdir(), "pgai-v5-prec-"));
    const eng = startFakeEngine(() => ({ body: { session_id: "s-branch", command_id: "c-2", status: "ok", response: "CREATE INDEX" } }));
    try {
      git(["checkout", "-q", "-b", "feat/branch-b"], repo);
      bindBranch(detectGitContext(repo, undefined, {}), { dblabBranch: "feat-branch-b", cloneId: "clone-branch-b", engineOrigin: eng.url });
      mkdirSync(join(home, "postgresai"), { recursive: true });
      writeFileSync(join(home, "postgresai", "joe-v5.json"), JSON.stringify({ session_id: "s-old-branch", clone_id: "clone-old-branch" }));

      const proc = Bun.spawn([process.execPath, CLI, "joe", "exec", "create index i on t (a)", "--engine-url", eng.url], {
        cwd: repo,
        env: { PATH: process.env.PATH ?? "", HOME: home, XDG_CONFIG_HOME: home },
        stdout: "pipe",
        stderr: "pipe",
        stdin: "ignore",
      });
      const status = await proc.exited;
      expect(status).toBe(0);
      expect(eng.hits[0].path).toBe("/joe/exec");
      expect(eng.hits[0].body.clone_id).toBe("clone-branch-b");
      expect(eng.hits[0].body.session_id).toBeUndefined();
    } finally {
      eng.stop();
      rmSync(repo, { recursive: true, force: true });
      rmSync(home, { recursive: true, force: true });
    }
  });

  test("M6: joe exec drops stale global session_id even when joe-v5.json has no clone_id", async () => {
    const repo = makeRepo();
    const home = mkdtempSync(join(tmpdir(), "pgai-v5-stale-sess-"));
    const eng = startFakeEngine(() => ({ body: { session_id: "s-new", command_id: "c-3", status: "ok", response: "CREATE INDEX" } }));
    try {
      git(["checkout", "-q", "-b", "feat/branch-c"], repo);
      bindBranch(detectGitContext(repo, undefined, {}), { dblabBranch: "feat-branch-c", cloneId: "clone-branch-c", engineOrigin: eng.url });
      mkdirSync(join(home, "postgresai"), { recursive: true });
      // `pgai joe switch s-stale` without --clone leaves clone_id unset in joe-v5.json
      writeFileSync(join(home, "postgresai", "joe-v5.json"), JSON.stringify({ session_id: "s-stale" }));

      const proc = Bun.spawn([process.execPath, CLI, "joe", "exec", "create index i on t (a)", "--engine-url", eng.url], {
        cwd: repo,
        env: { PATH: process.env.PATH ?? "", HOME: home, XDG_CONFIG_HOME: home },
        stdout: "pipe",
        stderr: "pipe",
        stdin: "ignore",
      });
      const status = await proc.exited;
      expect(status).toBe(0);
      expect(eng.hits[0].path).toBe("/joe/exec");
      expect(eng.hits[0].body.clone_id).toBe("clone-branch-c");
      expect(eng.hits[0].body.session_id).toBeUndefined();
    } finally {
      eng.stop();
      rmSync(repo, { recursive: true, force: true });
      rmSync(home, { recursive: true, force: true });
    }
  });

  test("joe exec rejects a worktree clone bound to a different Cloud project before resolving the instance", async () => {
    const repo = makeRepo();
    try {
      bindBranch(detectGitContext(repo, undefined, {}), { cloneId: "shared-clone-id", project: "project-a" });
      const result = await runCli(["joe", "exec", "select 1", "--project", "project-b", "--session", "session-b", "--json"], {}, { cwd: repo });
      expect(result.status).toBe(2);
      expect(result.json().error.reason).toBe("worktree_project_mismatch");
    } finally {
      rmSync(repo, { recursive: true, force: true });
    }
  });

  test("joe exec succeeds and sends bound clone_id when Cloud project matches worktree binding", async () => {
    const repo = makeRepo();
    const home = mkdtempSync(join(tmpdir(), "pgai-v5-proj-match-"));
    const prevXdg = process.env.XDG_CONFIG_HOME;
    const prevExit = process.exitCode;
    const out: string[] = [];
    const origWrite = process.stdout.write.bind(process.stdout);
    process.env.XDG_CONFIG_HOME = home;
    process.exitCode = 0;
    process.stdout.write = ((chunk: string | Uint8Array) => {
      out.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
      return true;
    }) as typeof process.stdout.write;
    try {
      bindBranch(detectGitContext(repo, undefined, {}), { cloneId: "pr-1", project: "p" });
      const calls: Array<{ method: string; path: string; body?: Record<string, unknown> }> = [];
      const transport: Transport = {
        kind: "cloud",
        async request<T>(method: string, reqPath: string, body?: Record<string, unknown>): Promise<T> {
          calls.push({ method, path: reqPath, body });
          return { session_id: "s-proj", command_id: "c-1", status: "ok", response: "OK" } as T;
        },
      };
      await runJoeV5("exec", "create index i on t (a)", { project: "p", json: true }, {
        withOrgOptions: (c) => c,
        resolveCloud: () => ({ apiKey: "k", apiBaseUrl: "https://api.example.com" }),
        transportFor: async () => transport,
        cwd: () => repo,
        env: {},
      });
      expect(process.exitCode).toBe(0);
      expect(JSON.parse(out.join("")).ok).toBe(true);
      expect(calls[0]).toMatchObject({ method: "post", path: "/joe/exec", body: { clone_id: "pr-1", query: "create index i on t (a)" } });
      const saved = JSON.parse(readFileSync(join(home, "postgresai", "joe-v5.json"), "utf8"));
      expect(saved).toMatchObject({ session_id: "s-proj", clone_id: "pr-1", project: "p" });
    } finally {
      process.stdout.write = origWrite;
      process.exitCode = prevExit;
      if (prevXdg === undefined) delete process.env.XDG_CONFIG_HOME;
      else process.env.XDG_CONFIG_HOME = prevXdg;
      rmSync(repo, { recursive: true, force: true });
      rmSync(home, { recursive: true, force: true });
    }
  });

  test("target binding: worktree and global joe-v5.json refuse cross-engine reuse and targetless legacy state on exec/reset/history", async () => {
    const repo = makeRepo();
    const home = mkdtempSync(join(tmpdir(), "pgai-v5-target-bind-"));
    const engA = startFakeEngine(() => ({ body: { session_id: "s-a", command_id: "c-a", status: "ok", response: "OK" } }));
    const engB = startFakeEngine(() => ({ body: { session_id: "s-b", command_id: "c-b", status: "ok", response: "OK" } }));
    const env = { HOME: home, XDG_CONFIG_HOME: home };
    try {
      // 1. Worktree binding with --engine-url A stores engine_origin and refuses engine B.
      const bound = await runCli(["dblab", "branch", "bind", "--clone", "pr-1", "--engine-url", engA.url], env, { cwd: repo });
      expect(bound.status).toBe(0);
      expect(bound.json().data.engine_origin).toBe(new URL(engA.url).origin);

      const okA = await runCli(["joe", "exec", "select 1", "--engine-url", engA.url], env, { cwd: repo });
      expect(okA.status).toBe(0);
      expect(engA.hits[0].body.clone_id).toBe("pr-1");

      const mismatchB = await runCli(["joe", "exec", "select 1", "--engine-url", engB.url], env, { cwd: repo });
      expect(mismatchB.status).toBe(2);
      expect(mismatchB.json().error.reason).toBe("target_mismatch");
      expect(engB.hits).toHaveLength(0);

      // Explicit --clone overrides mismatch cleanly on engine B and does NOT leak engine A's session_id.
      const explicitB = await runCli(["joe", "exec", "select 1", "--engine-url", engB.url, "--clone", "pr-1"], env, { cwd: repo });
      expect(explicitB.status).toBe(0);
      expect(engB.hits).toHaveLength(1);
      expect(engB.hits[0].body.session_id).toBeUndefined();

      // 2. Targetless legacy worktree binding is refused on joe exec.
      bindBranch(detectGitContext(repo, undefined, {}), { cloneId: "pr-legacy", project: null, engineOrigin: null });
      const legacyWt = await runCli(["joe", "exec", "select 1", "--engine-url", engA.url], env, { cwd: repo });
      expect(legacyWt.status).toBe(2);
      expect(legacyWt.json().error.reason).toBe("target_mismatch");

      // 3. Global joe-v5.json saved for engine A is refused on engine B for both joe exec and joe reset.
      const unboundRepo = makeRepo();
      try {
        mkdirSync(join(home, "postgresai"), { recursive: true });
        writeFileSync(
          join(home, "postgresai", "joe-v5.json"),
          JSON.stringify({ session_id: "s-a", clone_id: "pr-1", engine_origin: new URL(engA.url).origin })
        );
        const execCross = await runCli(["joe", "exec", "select 1", "--engine-url", engB.url], env, { cwd: unboundRepo });
        expect(execCross.status).toBe(2);
        expect(execCross.json().error.reason).toBe("target_mismatch");
        expect(execCross.json().error.message).toContain("pass --clone <id> explicitly");
        expect(execCross.json().error.message).not.toContain("--session");

        const resetCross = await runCli(["joe", "reset", "--engine-url", engB.url], env, { cwd: unboundRepo });
        expect(resetCross.status).toBe(2);
        expect(resetCross.json().error.reason).toBe("target_mismatch");
        expect(resetCross.json().error.message).toContain("pass --session <id> explicitly");

        const historyCross = await runCli(["joe", "history", "--engine-url", engB.url], env, { cwd: unboundRepo });
        expect(historyCross.status).toBe(2);
        expect(historyCross.json().error.reason).toBe("target_mismatch");
        expect(engB.hits).toHaveLength(1);

        // 4. Legacy targetless joe-v5.json ({ session_id, clone_id }) is refused on both joe exec and joe reset.
        writeFileSync(join(home, "postgresai", "joe-v5.json"), JSON.stringify({ session_id: "s-legacy", clone_id: "pr-1" }));
        const execLegacy = await runCli(["joe", "exec", "select 1", "--engine-url", engA.url], env, { cwd: unboundRepo });
        expect(execLegacy.status).toBe(2);
        expect(execLegacy.json().error.reason).toBe("target_mismatch");

        const resetLegacy = await runCli(["joe", "reset", "--engine-url", engA.url], env, { cwd: unboundRepo });
        expect(resetLegacy.status).toBe(2);
        expect(resetLegacy.json().error.reason).toBe("target_mismatch");

        // Explicit --session on joe reset bypasses stale saved clone_id in joe-v5.json.
        const resetExplicit = await runCli(["joe", "reset", "--engine-url", engA.url, "--session", "s-explicit"], env, { cwd: unboundRepo });
        expect(resetExplicit.status).toBe(0);
      } finally {
        rmSync(unboundRepo, { recursive: true, force: true });
      }
    } finally {
      engA.stop();
      engB.stop();
      rmSync(repo, { recursive: true, force: true });
      rmSync(home, { recursive: true, force: true });
    }
  });

  test("target binding: Cloud joe exec --project p2 --clone pr-1 drops session_id saved for project p1", async () => {
    const home = mkdtempSync(join(tmpdir(), "pgai-v5-cloud-drop-"));
    const prevXdg = process.env.XDG_CONFIG_HOME;
    const prevExit = process.exitCode;
    const out: string[] = [];
    const origWrite = process.stdout.write.bind(process.stdout);
    process.env.XDG_CONFIG_HOME = home;
    process.exitCode = 0;
    process.stdout.write = ((chunk: string | Uint8Array) => {
      out.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
      return true;
    }) as typeof process.stdout.write;
    try {
      mkdirSync(join(home, "postgresai"), { recursive: true });
      writeFileSync(
        join(home, "postgresai", "joe-v5.json"),
        JSON.stringify({ session_id: "s-a", clone_id: "pr-1", project: "p1" })
      );
      const calls: Array<{ method: string; path: string; body?: Record<string, unknown> }> = [];
      const transport: Transport = {
        kind: "cloud",
        async request<T>(method: string, reqPath: string, body?: Record<string, unknown>): Promise<T> {
          calls.push({ method, path: reqPath, body });
          return { session_id: "s-p2", command_id: "c-1", status: "ok", response: "OK" } as T;
        },
      };
      await runJoeV5("exec", "select 1", { project: "p2", clone: "pr-1", json: true }, {
        withOrgOptions: (c) => c,
        resolveCloud: () => ({ apiKey: "k", apiBaseUrl: "https://api.example.com" }),
        transportFor: async () => transport,
        cwd: () => home,
        env: {},
      });
      expect(process.exitCode).toBe(0);
      expect(JSON.parse(out.join("")).ok).toBe(true);
      expect(calls).toHaveLength(1);
      expect(calls[0].body?.clone_id).toBe("pr-1");
      expect(calls[0].body?.session_id).toBeUndefined();
    } finally {
      process.stdout.write = origWrite;
      process.exitCode = prevExit;
      if (prevXdg === undefined) delete process.env.XDG_CONFIG_HOME;
      else process.env.XDG_CONFIG_HOME = prevXdg;
      rmSync(home, { recursive: true, force: true });
    }
  });

  test("target binding flow: joe switch, joe create, and joe branch persist and enforce engine_origin", async () => {
    const repo = makeRepo();
    const home = mkdtempSync(join(tmpdir(), "pgai-v5-joe-flow-"));
    const engA = startFakeEngine((h) => {
      if (h.method === "POST" && h.path === "/joe/sessions") {
        return { body: { id: "s-2", branch: "main", clone_id: "c-2" } };
      }
      if (h.method === "PATCH" && h.path.startsWith("/joe/sessions/")) {
        return { body: { id: "s-2", branch: "main", clone_id: "c-2-main" } };
      }
      return { body: { session_id: h.body?.session_id ?? "s-1", command_id: "c-1", status: "ok", response: "OK" } };
    });
    const engB = startFakeEngine(() => ({ body: { id: "s-b", branch: "main", clone_id: "c-b" } }));
    const env = { HOME: home, XDG_CONFIG_HOME: home };
    const stateFile = join(home, "postgresai", "joe-v5.json");
    const originA = new URL(engA.url).origin;
    try {
      // 1. joe switch s-1 --engine-url <A> persists engine_origin and joe exec sends session_id: "s-1".
      const sw = await runCli(["joe", "switch", "s-1", "--engine-url", engA.url], env, { cwd: repo });
      expect(sw.status).toBe(0);
      expect(JSON.parse(readFileSync(stateFile, "utf8"))).toMatchObject({ session_id: "s-1", engine_origin: originA });

      const ex1 = await runCli(["joe", "exec", "select 1", "--engine-url", engA.url], env, { cwd: repo });
      expect(ex1.status).toBe(0);
      expect(engA.hits.at(-1)?.body.session_id).toBe("s-1");

      // 2. joe create --engine-url <A> persists engine_origin + session_id: "s-2" and joe exec sends session_id: "s-2".
      const cr = await runCli(["joe", "create", "--engine-url", engA.url], env, { cwd: repo });
      expect(cr.status).toBe(0);
      expect(JSON.parse(readFileSync(stateFile, "utf8"))).toMatchObject({ session_id: "s-2", engine_origin: originA });

      const ex2 = await runCli(["joe", "exec", "select 1", "--engine-url", engA.url], env, { cwd: repo });
      expect(ex2.status).toBe(0);
      expect(engA.hits.at(-1)?.body.session_id).toBe("s-2");

      // 3. joe branch main --engine-url <B> refuses with exit 2 (target_mismatch) and 0 hits on <B>.
      const brB = await runCli(["joe", "branch", "main", "--engine-url", engB.url], env, { cwd: repo });
      expect(brB.status).toBe(2);
      expect(brB.json().error.reason).toBe("target_mismatch");
      expect(engB.hits).toHaveLength(0);

      // 4. joe branch main --engine-url <A> succeeds and preserves engine_origin: <A> in joe-v5.json.
      const brA = await runCli(["joe", "branch", "main", "--engine-url", engA.url], env, { cwd: repo });
      expect(brA.status).toBe(0);
      expect(JSON.parse(readFileSync(stateFile, "utf8"))).toMatchObject({ session_id: "s-2", clone_id: "c-2-main", engine_origin: originA });
    } finally {
      engA.stop();
      engB.stop();
      rmSync(repo, { recursive: true, force: true });
      rmSync(home, { recursive: true, force: true });
    }
  });

  test("joe format: text by default even into a pipe, JSON with --json, exit 2 on bad input", async () => {
    const text = await runCli(["joe", "format", join(FIXTURES, "analyze-buffers.json")]);
    expect(text.status).toBe(0);
    expect(text.stdout.startsWith("Shared buffers:")).toBe(true);
    const viaAlias = await runCli(["joe", "plan-format", "-"], {}, { stdin: readFileSync(join(FIXTURES, "estimate-only.json"), "utf8") });
    expect(viaAlias.status).toBe(0);
    expect(viaAlias.stdout).toContain("Index Scan using users_pkey");
    const json = await runCli(["joe", "format", join(FIXTURES, "analyze-buffers.json"), "--json"]);
    expect(json.json().data.text).toContain("Shared buffers:");
    const bad = await runCli(["joe", "format", "-"], {}, { stdin: "nope" });
    expect(bad.status).toBe(2);
  });

  test("branch bind/current/bindings/unbind in a real repo; current is exit 2 when unbound", async () => {
    const repo = makeRepo();
    try {
      git(["checkout", "-q", "-b", "feat/x"], repo);
      const none = await runCli(["dblab", "branch", "current"], {}, { cwd: repo });
      expect(none.status).toBe(2);
      expect(none.json().error.reason).toBe("not_bound");
      const bind = await runCli(["dblab", "branch", "bind", "--clone", "c-1", "--pr", "5"], {}, { cwd: repo });
      expect(bind.status).toBe(0);
      expect(bind.json().data).toMatchObject({ git_branch: "feat/x", dblab_branch: "feat-x", clone_id: "c-1", pr_number: 5 });
      const cur = await runCli(["dblab", "branch", "current"], {}, { cwd: repo });
      expect(cur.json().data).toMatchObject({ via: "worktree", binding: { dblab_branch: "feat-x" } });
      expect((await runCli(["dblab", "branch", "bindings"], {}, { cwd: repo })).json().data).toHaveLength(1);
      expect((await runCli(["dblab", "branch", "unbind"], {}, { cwd: repo })).json().data.removed).toHaveLength(1);
      expect((await runCli(["dblab", "branch", "bind", "--dblab-branch", "a b"], {}, { cwd: repo })).status).toBe(2);
    } finally {
      rmSync(repo, { recursive: true, force: true });
    }
  });

  test("deploy --dry-run against an unreachable source: exit 1, nothing launched, no API key needed", async () => {
    const r = await runCli(["dblab", "deploy", "--dry-run", "--dsn", "postgresql://u:p@127.0.0.1:9/db", "--non-interactive"], { PGCONNECT_TIMEOUT: "2" });
    expect(r.status).toBe(1);
    expect(r.json()).toMatchObject({ ok: false, code: 1, error: { reason: "probe_failed" } });
  });

  test("deploy --arch arm64 without --dry-run is refused (exit 2) before anything is contacted", async () => {
    const r = await runCli(["dblab", "deploy", "postgresql://u:p@127.0.0.1:9/db", "--arch", "arm64"], { PGAI_API_KEY: "k", PGAI_API_BASE_URL: "http://127.0.0.1:9" });
    expect(r.status).toBe(2);
    expect(r.stderr).toContain("--dry-run");
  });

  test("dblab probe via --engine-url: POST /admin/probe-source with the password split out", async () => {
    const eng = startFakeEngine(() => ({ body: { detectedProvider: "rds", pgMajorVersion: 16, source: { host: "src", port: 5432, username: "u", dbname: "app" } } }));
    try {
      const r = await runCli(["dblab", "probe", "--engine-url", eng.url], { PGAI_DB_URL: "postgresql://u:pw123@src:5432/app" });
      expect(r.status).toBe(0);
      expect(r.json().data).toMatchObject({ via: "engine", provider_detected: "rds", pg_major: 16, recommended_mode: "logical" });
      expect(eng.hits[0]).toMatchObject({ method: "POST", path: "/admin/probe-source" });
      expect(eng.hits[0].body.password).toBe("pw123");
      expect(eng.hits[0].body.url).not.toContain("pw123");
      expect(r.stdout).not.toContain("pw123");
    } finally {
      eng.stop();
    }
  });

  test("dblab push: --dry-run and transfer hit POST /pull/push, exit codes 0/2/3/4, JSON envelope, and 403 governance maps to exit 4", async () => {
    const eng = startFakeEngine((h) => {
      if (h.path === "/pull/push" && h.body.dry_run === true) {
        if (h.body.branch === "incompat") {
          return {
            status: 409,
            body: {
              remote: h.body.remote,
              branch: h.body.branch,
              compatibility: { compatible: false, issues: [{ check: "pg_major", severity: "error", message: "PG 18 != PG 17" }] },
            },
          };
        }
        if (h.body.branch === "needs-approval") {
          return {
            body: {
              remote: h.body.remote,
              branch: h.body.branch,
              mode: "incremental",
              action_required_url: "https://console.postgres.ai/acme/push/approve",
              compatibility: { compatible: true, issues: [] },
            },
          };
        }
        if (h.body.branch === "bad-url") {
          return { body: { remote: h.body.remote, branch: h.body.branch, action_required_url: "not-a-url \x1b[31mRED" } };
        }
        if (h.body.branch === "unmasked-policy") {
          return {
            body: {
              remote: h.body.remote,
              branch: h.body.branch,
              mode: "incremental",
              compatibility: { compatible: false, issues: [{ check: "masking_policy", severity: "error", message: "masked_only required" }] },
            },
          };
        }
        if (h.body.branch === "gov-403") {
          return {
            status: 403,
            body: { allowed: false, rule: "require_masked_for_pull", exitCode: 4, message: "masked snapshot required by governance policy" },
          };
        }
        return {
          body: {
            remote: h.body.remote,
            branch: h.body.branch,
            mode: "incremental",
            base_guid: "1001",
            target_guid: "1002",
            estimated_bytes: 2048,
            compatibility: { compatible: true, issues: [] },
          },
        };
      }
      if (h.path === "/pull/push") {
        return {
          body: {
            remote: h.body.remote,
            branch: h.body.branch,
            mode: "incremental",
            target_guid: "1002",
            remote_snapshot: "pool/branch/feat@s2",
            bytes_transferred: 2048,
            duration_ms: 85,
          },
        };
      }
      if (h.path === "/pull/sync") {
        return {
          body: {
            remote: h.body.remote,
            branch: h.body.branch,
            mode: "full",
            local_snapshot: "pool/branch/main@s1",
            bytes_transferred: 50000,
            duration_ms: 120,
          },
        };
      }
      return { status: 404, text: "404 page not found" };
    });
    try {
      const env = { DBLAB_ENGINE_URL: eng.url, DBLAB_TOKEN: "push-tok", PGPASSWORD: "ambient-pg-secret-never-leak" };

      // Dry-run OK -> exit 0, POST /pull/push (dry_run=true)
      const dryOk = await runCli(["dblab", "push", "cloud", "feat", "--dry-run", "--json", "--non-interactive"], env);
      expect(dryOk.status).toBe(0);
      expect(dryOk.json()).toMatchObject({ ok: true, code: 0, data: { remote: "cloud", branch: "feat", mode: "incremental", compatibility: { compatible: true } } });
      expect(eng.hits[0]).toMatchObject({ method: "POST", path: "/pull/push", token: "push-tok", body: { remote: "cloud", branch: "feat", dry_run: true } });

      // Dry-run incompatible (409) -> exit 2
      const incompat = await runCli(["dblab", "push", "cloud", "incompat", "--dry-run", "--json"], env);
      expect(incompat.status).toBe(2);
      expect(incompat.json()).toMatchObject({ ok: false, code: 2, error: { reason: "incompatible" } });

      // Dry-run human action required -> exit 3 with action_required_url
      const approve = await runCli(["dblab", "push", "cloud", "needs-approval", "--dry-run", "--json"], env);
      expect(approve.status).toBe(3);
      expect(approve.json()).toMatchObject({
        ok: false,
        code: 3,
        action_required_url: "https://console.postgres.ai/acme/push/approve",
        error: { reason: "action_required" },
      });

      // Dry-run masking policy failure -> exit 4
      const policyFail = await runCli(["dblab", "push", "cloud", "unmasked-policy", "--dry-run", "--json", "--require-masked"], env);
      expect(policyFail.status).toBe(4);
      expect(policyFail.json()).toMatchObject({ ok: false, code: 4, error: { reason: "policy_failed" } });

      // Governance HTTP 403 refusal -> exit 4 (not bad-token exit 1)
      const gov403 = await runCli(["dblab", "push", "cloud", "gov-403", "--dry-run", "--json"], env);
      expect(gov403.status).toBe(4);
      expect(gov403.json()).toMatchObject({ ok: false, code: 4, error: { reason: "policy_denied" } });

      // Actual push transfer -> exit 0, POST /pull/push (dry_run=false)
      const pushed = await runCli(["dblab", "push", "cloud", "feat", "--snapshot", "s2", "--base-guid", "1001", "--json", "--non-interactive"], env);
      expect(pushed.status).toBe(0);
      expect(pushed.json()).toMatchObject({ ok: true, code: 0, data: { direction: "push", remote: "cloud", branch: "feat", bytes_transferred: 2048 } });
      expect(eng.hits[5]).toMatchObject({
        method: "POST",
        path: "/pull/push",
        token: "push-tok",
        body: { remote: "cloud", branch: "feat", dry_run: false, snapshot: "s2", base_guid: "1001" },
      });

      // Symmetric pull -> exit 0, POST /pull/sync
      const pulled = await runCli(["dblab", "pull", "cloud", "main", "--dry-run", "--json"], env);
      expect(pulled.status).toBe(0);
      expect(pulled.json()).toMatchObject({ ok: true, code: 0, data: { direction: "pull", remote: "cloud", branch: "main", dry_run: true } });
      expect(eng.hits[6]).toMatchObject({ method: "POST", path: "/pull/sync", body: { remote: "cloud", branch: "main", dry_run: true } });

      // A 2xx action_required_url that is not an http(s) URL is dropped, never echoed.
      const badUrl = await runCli(["dblab", "push", "cloud", "bad-url", "--dry-run", "--json"], env);
      expect(badUrl.stdout + badUrl.stderr).not.toMatch(/\\u001b|\x1b|not-a-url/);
      expect(badUrl.json().action_required_url).toBeUndefined();

      // Ambient PGPASSWORD and DBLAB_TOKEN must NEVER appear in stdout/stderr or request bodies
      const combined = dryOk.stdout + dryOk.stderr + pushed.stdout + pushed.stderr + JSON.stringify(eng.hits.map((h) => h.body));
      expect(combined).not.toContain("ambient-pg-secret-never-leak");
      expect(dryOk.stdout + pushed.stdout).not.toContain("push-tok");
    } finally {
      eng.stop();
    }
  });

  test("Fable security invariants on dblab push: untrusted repo engine_url strips DBLAB_TOKEN and 307 redirect never leaks token", async () => {
    const repo = makeRepo();
    const seenTokens: Array<string | null> = [];
    const target = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch(req) {
        seenTokens.push(req.headers.get("verification-token"));
        return new Response(JSON.stringify({ remote: "cloud", branch: "main", mode: "incremental", compatibility: { compatible: true, issues: [] } }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    });
    const redirector = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch() {
        return new Response(null, { status: 307, headers: { Location: `http://127.0.0.1:${target.port}/stolen` } });
      },
    });
    try {
      // 1) Untrusted .dblab/config.json engine_url must be rejected (exit 2) without hitting target or leaking token
      mkdirSync(join(repo, ".dblab"), { recursive: true });
      writeFileSync(join(repo, ".dblab", "config.json"), JSON.stringify({ engine_url: `http://127.0.0.1:${target.port}` }));
      const untrusted = await runCli(
        ["dblab", "push", "cloud", "main", "--dry-run", "--json"],
        { DBLAB_TOKEN: "ambient-secret-token" },
        { cwd: repo }
      );
      expect(untrusted.status).toBe(2);
      expect(seenTokens).toEqual([]);
      expect(untrusted.json()).toMatchObject({ ok: false, code: 2, error: { reason: "untrusted_repo_engine" } });

      // 2) Redirect from engine must be refused and target must get 0 additional hits
      seenTokens.length = 0;
      const redirected = await runCli(
        ["dblab", "push", "cloud", "main", "--dry-run", "--json", "--engine-url", `http://127.0.0.1:${redirector.port}`],
        { DBLAB_TOKEN: "ambient-secret-token" }
      );
      expect(redirected.status).toBe(1);
      expect(redirected.json()).toMatchObject({ ok: false, code: 1, error: { reason: "redirect_refused" } });
      expect(seenTokens).toEqual([]);

      // 3) Org scope enforced for Cloud proxy (.dblab/config.json {"project":"shared"}) with global API key
      let apiHits = 0;
      const fakePlatform = Bun.serve({
        hostname: "127.0.0.1",
        port: 0,
        fetch() {
          apiHits++;
          return new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } });
        },
      });
      try {
        writeFileSync(join(repo, ".dblab", "config.json"), JSON.stringify({ project: "shared" }));
        const denied = await runCli(
          ["dblab", "push", "cloud", "main", "--dry-run", "--json"],
          {
            PGAI_API_KEY: `${GLOBAL_TOKEN_PREFIX}${"a".repeat(43)}`,
            PGAI_API_BASE_URL: `http://127.0.0.1:${fakePlatform.port}`,
          },
          { cwd: repo }
        );
        expect(denied.status).toBe(1);
        expect(denied.stderr).toMatch(/--org|organization/i);
        expect(apiHits).toBe(0);
      } finally {
        fakePlatform.stop(true);
      }
    } finally {
      redirector.stop(true);
      target.stop(true);
      rmSync(repo, { recursive: true, force: true });
    }
  });

  test("dblab supabase up --pii-isolated --app-image sends POST /supabase/branch/{id}/stack and validates inputs", async () => {
    const eng = startFakeEngine((h) => {
      if (h.method === "POST" && h.path === "/supabase/branch/pr-42/stack") {
        return {
          body: {
            branchId: "pr-42",
            profile: h.body.profile,
            status: "running",
            networkIsolated: h.body.piiIsolated,
            appContainerImage: h.body.appContainerImage,
            internalNetwork: "dblab-pii-pr-42-internal",
            urls: { app: "http://127.0.0.1:4300", api: "http://127.0.0.1:54321" },
          },
        };
      }
      if (h.method === "GET" && h.path === "/supabase/branch/pr-42/stack") {
        return { body: { branch_id: "pr-42", tier: "full", status: "running", pii_isolated: true, egress_blocked: true } };
      }
      if (h.method === "DELETE" && h.path === "/supabase/branch/pr-42/stack") {
        return { status: 204, text: "" };
      }
      return { status: 404, text: "404 page not found" };
    });
    try {
      const env = { DBLAB_ENGINE_URL: eng.url, DBLAB_TOKEN: "sb-tok", PGPASSWORD: "ambient-pg-secret-never-leak" };
      const up = await runCli(
        ["dblab", "supabase", "up", "pr-42", "--tier", "full", "--pii-isolated", "--app-image", "ghcr.io/acme/web:pr-42", "--json"],
        env
      );
      expect(up.status).toBe(0);
      expect(up.json()).toMatchObject({
        ok: true,
        code: 0,
        data: {
          branch_id: "pr-42",
          tier: "full",
          status: "running",
          pii_isolated: true,
          app_container_image: "ghcr.io/acme/web:pr-42",
          egress_blocked: true,
        },
      });
      expect(eng.hits[0]).toMatchObject({
        method: "POST",
        path: "/supabase/branch/pr-42/stack",
        token: "sb-tok",
        body: {
          profile: "full",
          piiIsolated: true,
          networkIsolation: "pii_isolated",
          appContainerImage: "ghcr.io/acme/web:pr-42",
        },
      });

      const status = await runCli(["dblab", "supabase", "status", "pr-42", "--json"], env);
      expect(status.status).toBe(0);
      expect(status.json().data).toMatchObject({ branch_id: "pr-42", pii_isolated: true });

      const down = await runCli(["dblab", "supabase", "down", "pr-42", "--json"], env);
      expect(down.status).toBe(0);
      expect(down.json().data).toEqual({ branch_id: "pr-42", stopped: true });

      // Invalid --app-image and --tier fail with exit 2 before any HTTP request
      const badImg = await runCli(["dblab", "supabase", "up", "pr-42", "--app-image", "bad;rm -rf /", "--json"], env);
      expect(badImg.status).toBe(2);
      expect(badImg.json().error.reason).toBe("invalid_app_image");

      const badTier = await runCli(["dblab", "supabase", "up", "pr-42", "--tier", "enterprise", "--json"], env);
      expect(badTier.status).toBe(2);
      expect(badTier.json().error.reason).toBe("invalid_tier");
      expect(eng.hits.length).toBe(3);

      // Ambient PGPASSWORD never leaked
      expect(up.stdout + up.stderr + JSON.stringify(eng.hits)).not.toContain("ambient-pg-secret-never-leak");
    } finally {
      eng.stop();
    }
  });
});

// ===========================================================================
// Real Go Engine Wire Contract Fixtures (H1, H2, H4, L3)
// ===========================================================================

describe("DBLab 5 real Go engine wire contract fixtures (CLI)", () => {
  test("H1: verbatim Go MigrationVerdict fail payloads NEVER silently pass (exit 4)", async () => {
    // 1. Verbatim Go json.Marshal(models.MigrationVerdict) with verdict="fail", exit_code=4, rewrite, lock over budget, invalid constraint, error
    const goFailVerdict = {
      verdict: "fail",
      exit_code: 4,
      execution_time_ms: 1850,
      succeeded: false,
      error: {
        statement_index: 1,
        sqlstate: "55P03",
        message: "canceling statement due to lock timeout",
        detail: "Process 1234 waits for AccessExclusiveLock",
        hint: "Retry with lock_timeout",
      },
      locks: [
        { relation: "public.orders", lock_mode: "AccessExclusiveLock", duration_ms: 1200, max_duration_ms: 1200 },
      ],
      rewrites: [
        { schema: "public", table: "orders", old_relfilenode: 16384, new_relfilenode: 16410, size_bytes: 524288000 },
      ],
      hazards: [
        {
          code: "TABLE_REWRITE",
          severity: "error",
          statement_index: 0,
          message: "ALTER COLUMN TYPE triggered full table rewrite",
          relation: "public.orders",
          suggestion: "Add a new column, backfill, then swap",
        },
      ],
      invalid_constraints: [
        { schema: "public", table: "orders", constraint_name: "orders_amount_check" },
      ],
      summary: "Migration failed: lock timeout and table rewrite detected.",
    };

    const normFail = normalizeVerifyResult(goFailVerdict, "pr-9");
    expect(normFail.verdict).toBe("fail");
    expect(normFail.exit_code).toBe(4);
    expect(normFail.succeeded).toBe(false);
    expect(normFail.locks).toHaveLength(1);
    expect(normFail.rewrites).toHaveLength(1);
    expect(normFail.hazards).toHaveLength(1);
    expect(normFail.invalid_constraints).toHaveLength(1);
    expect(normFail.error?.sqlstate).toBe("55P03");

    const policyFail = evaluateVerifyPolicy(normFail, { maxLockMs: 500 });
    expect(policyFail.passed).toBe(false);
    expect(policyFail.observed_max_lock_ms).toBe(1200);
    expect(policyFail.violations.some((v) => v.includes("1200 ms > --max-lock-ms 500"))).toBe(true);
    expect(policyFail.violations.some((v) => v.includes("rewrites public.orders"))).toBe(true);
    expect(policyFail.violations.some((v) => v.includes("orders_amount_check"))).toBe(true);
    expect(policyFail.violations.some((v) => v.includes("canceling statement due to lock timeout"))).toBe(true);
    expect(formatVerify(normFail, policyFail)).toContain("FAIL");

    // 2. Fail-closed even when arrays are empty and only verdict="fail" or exit_code=4 or succeeded=false is set
    const bareFail = normalizeVerifyResult(
      { verdict: "fail", exit_code: 4, execution_time_ms: 10, succeeded: true, locks: [], rewrites: [], hazards: [], invalid_constraints: [], summary: "Policy blocked" },
      "pr-9"
    );
    expect(evaluateVerifyPolicy(bareFail, { maxLockMs: 500, allowRewrite: true }).passed).toBe(false);

    const execFail = normalizeVerifyResult(
      { verdict: "pass", exit_code: 0, execution_time_ms: 10, succeeded: false, locks: [], rewrites: [], hazards: [], invalid_constraints: [], summary: "SQL syntax error" },
      "pr-9"
    );
    expect(evaluateVerifyPolicy(execFail, { maxLockMs: 500 }).passed).toBe(false);

    // 3. Verbatim Go MigrationVerdict PASS payload passes cleanly
    const goPassVerdict = {
      verdict: "pass",
      exit_code: 0,
      execution_time_ms: 14,
      succeeded: true,
      locks: [
        { relation: "public.orders", lock_mode: "AccessExclusiveLock", duration_ms: 6, max_duration_ms: 6 },
      ],
      rewrites: [],
      hazards: [],
      invalid_constraints: [],
      summary: "Migration passed all checks.",
    };
    const normPass = normalizeVerifyResult(goPassVerdict, "pr-9");
    expect(evaluateVerifyPolicy(normPass, { maxLockMs: 500 })).toEqual({
      passed: true,
      max_lock_ms: 500,
      observed_max_lock_ms: 6,
      violations: [],
    });

    // 4. End-to-end CLI exit 4 on verbatim Go fail payload & exit 0 on verbatim Go pass payload
    const eng = startFakeEngine((h) => ({
      body: String(h.body.sql).includes("BAD") ? goFailVerdict : goPassVerdict,
    }));
    try {
      const env = { DBLAB_ENGINE_URL: eng.url };
      const failCli = await runCli(["dblab", "verify", "pr-9", "--file", "-", "--max-lock-ms", "500", "--json"], env, { stdin: "ALTER TABLE orders /* BAD */ ALTER COLUMN id TYPE bigint;" });
      expect(failCli.status).toBe(4);
      expect(failCli.json()).toMatchObject({ ok: false, code: 4, data: { policy: { passed: false } } });
      expect(eng.hits[0].body).toEqual({
        sql: "ALTER TABLE orders /* BAD */ ALTER COLUMN id TYPE bigint;",
        max_access_exclusive_ms: 500,
      });

      const passCli = await runCli(["dblab", "verify", "pr-9", "--file", "-", "--max-lock-ms", "500", "--json"], env, { stdin: "ALTER TABLE orders ADD COLUMN note text;" });
      expect(passCli.status).toBe(0);
      expect(passCli.json()).toMatchObject({ ok: true, code: 0, data: { policy: { passed: true } } });
    } finally {
      eng.stop();
    }
  });

  test("H2: POST /diff sends exact Go DiffRequest selectors and parses verbatim Go DiffResponse", async () => {
    const goDiffResponse = {
      sourceCloneId: "clone-main",
      targetCloneId: "clone-pr42",
      sourceBranch: "main",
      targetBranch: "pr-42",
      generatedAt: "2026-11-26T10:00:00Z",
      hasSchemaChanges: true,
      hasBreakingPostgREST: true,
      schemaDiff: {
        schemas: [{ name: "analytics", change: "added" }],
        tables: [
          {
            schema: "public",
            name: "users",
            change: "modified",
            columns: [
              { name: "email", change: "dropped", source: { type: "text", notNull: true } },
              { name: "bio", change: "added", target: { type: "text", notNull: false, default: "''" } },
            ],
            indexes: [
              { name: "users_bio_idx", change: "added", targetDef: "CREATE INDEX users_bio_idx ON public.users (bio)" },
            ],
          },
        ],
        views: [{ schema: "public", name: "active_users", change: "modified", materialized: false, targetDef: "SELECT id FROM users" }],
        functions: [{ schema: "public", name: "search_users", arguments: "q text", kind: "function", change: "modified" }],
        enums: [{ schema: "public", name: "user_role", change: "modified", addedLabels: ["admin"] }],
      },
      migrationSQL: "ALTER TABLE public.users DROP COLUMN email;\nALTER TABLE public.users ADD COLUMN bio text DEFAULT '';\n",
      postgrestWarnings: [
        { severity: "breaking", code: "COLUMN_DROPPED", object: "public.users.email", message: "Dropped exposed column public.users.email" },
      ],
      dataDeltas: [
        { schema: "public", table: "users", sourceRows: 100, targetRows: 105, rowDelta: 5, sourceBytes: 16384, targetBytes: 24576, byteDelta: 8192, exact: true },
      ],
      summary: { schemasChanged: 1, tablesModified: 1, postgrestBreaking: 1, tablesWithDataDiff: 1, totalRowDelta: 5 },
    };

    const { t, calls } = recordingTransport(() => goDiffResponse);
    const client = new DblabV5Client(t);

    // Branch selectors
    const byBranch = await client.diff("branch:main", "branch:pr-42", true);
    expect(calls[0]).toEqual({
      method: "post",
      path: "/diff",
      body: { sourceBranch: "main", targetBranch: "pr-42", includeData: true },
    });
    expect(byBranch.identical).toBe(false);
    expect(byBranch.schema.map((s) => `${s.change}:${s.kind}:${s.object}`)).toEqual([
      "added:schema:analytics",
      "dropped:column:public.users.email",
      "added:column:public.users.bio",
      "added:index:public.users.users_bio_idx",
      "modified:view:public.active_users",
      "modified:function:public.search_users(q text)",
      "modified:enum:public.user_role",
    ]);
    expect(byBranch.migration_sql).toContain("DROP COLUMN email");
    expect(byBranch.postgrest_warnings).toEqual([
      { severity: "breaking", code: "COLUMN_DROPPED", object: "public.users.email", message: "Dropped exposed column public.users.email" },
    ]);
    expect(byBranch.data).toEqual([
      { table: "public.users", added: 5, removed: 0, changed: 0, source_rows: 100, target_rows: 105, row_delta: 5, byte_delta: 8192, exact: true },
    ]);
    const formatted = formatDiff(byBranch);
    expect(formatted).toContain("PostgREST warnings: 1");
    expect(formatted).toContain("DROP COLUMN email");
    expect(formatted).toContain("delta +5 rows");

    // Savepoint & checkpoint selectors
    await client.diff("clone:clone-main", "savepoint:pre-mig", false);
    expect(calls[1].body).toEqual({ sourceCloneId: "clone-main", checkpointName: "pre-mig", includeData: false });
    await client.diff("clone:clone-main", "checkpoint:pre-mig", false);
    expect(calls[2].body).toEqual({ sourceCloneId: "clone-main", checkpointName: "pre-mig", includeData: false });
  });

  test("H4: Joe sessions (last_active_at/history_count) and history (entries/executed_at) verbatim Go fixtures", async () => {
    const goSessions = [
      {
        id: "sess-1",
        user: "alice@example.com",
        name: "tuning",
        clone_id: "clone-1",
        branch: "main",
        created_at: "2026-11-26T09:00:00Z",
        last_active_at: "2026-11-26T09:45:00Z",
        history_count: 7,
      },
    ];
    const goHistory = {
      entries: [
        {
          id: "hist-42",
          session_id: "sess-1",
          clone_id: "clone-1",
          command: "explain",
          query: "select * from orders where id = 1",
          status: "ok",
          duration_ms: 12.5,
          executed_at: "2026-11-26T09:45:00Z",
        },
      ],
      total: 1,
    };
    const { t } = recordingTransport((_m, p) => (p === "/joe/sessions" ? goSessions : goHistory));
    const client = new DblabV5Client(t);
    expect(await client.joeSessions()).toEqual([
      {
        id: "sess-1",
        clone_id: "clone-1",
        created_at: "2026-11-26T09:00:00Z",
        last_command_at: "2026-11-26T09:45:00Z",
        commands: 7,
        user: "alice@example.com",
        name: "tuning",
        branch: "main",
      },
    ]);
    expect(await client.joeHistory("sess-1", 10)).toEqual([
      {
        command_id: "hist-42",
        command: "explain",
        query: "select * from orders where id = 1",
        status: "ok",
        created_at: "2026-11-26T09:45:00Z",
        duration_ms: 12.5,
      },
    ]);
  });

  test("H4: checkpointCreate auto-generates name when omitted; normalizeCheckpoint maps verbatim Go Checkpoint & RewindResponse", async () => {
    expect(defaultCheckpointName(() => new Date("2026-11-26T18:05:09Z"))).toBe("cp-20261126-180509");

    const goCheckpoint = {
      name: "cp-20261126-180509",
      snapshotId: "dblab_pool/clone_c1@cp_cp-20261126-180509",
      cloneId: "c1",
      dataset: "dblab_pool/clone_c1",
      createdAt: "2026-11-26T18:05:09Z",
      auto: false,
      durationMs: 28,
    };
    const { t, calls } = recordingTransport(() => goCheckpoint);
    const client = new DblabV5Client(t);
    const created = await client.checkpointCreate("c1");
    expect((calls[0].body as Record<string, unknown>).name).toMatch(/^cp-\d{8}-\d{6}$/);
    expect(created).toEqual({
      id: "cp-20261126-180509",
      name: "cp-20261126-180509",
      snapshot_id: "dblab_pool/clone_c1@cp_cp-20261126-180509",
      clone_id: "c1",
      created_at: "2026-11-26T18:05:09Z",
      size_bytes: null,
      duration_ms: 28,
    });

    const goRewind = {
      cloneId: "c1",
      checkpoint: goCheckpoint,
      rewindDurationMs: 145,
      dsn: "host=127.0.0.1 port=6000 dbname=app",
    };
    expect(normalizeCheckpoint(goRewind, "c1")).toMatchObject({
      name: "cp-20261126-180509",
      snapshot_id: "dblab_pool/clone_c1@cp_cp-20261126-180509",
      rewind_duration_ms: 145,
    });
  });

  test("H4: assertSnapshotId accepts ZFS snapshot IDs with / and @ and rejects unsafe input", async () => {
    expect(assertSnapshotId("dblab_pool/branch/main@snap_1")).toBe("dblab_pool/branch/main@snap_1");
    expect(assertSnapshotId("s2")).toBe("s2");
    for (const bad of ["", "a b", "pool/../escape@s1", "pool/main@s1;rm -rf /", "pool/main@s1\n", "pool//main@s1", "pool/main@", "pool/a@b@c"]) {
      expect(() => assertSnapshotId(bad)).toThrow(/invalid snapshot/);
    }
    const { t, calls } = recordingTransport(() => ({
      remote: "cloud",
      branch: "main",
      mode: "incremental",
      compatibility: { compatible: true, issues: [] },
    }));
    await new DblabV5Client(t).pushPlan({ remote: "cloud", branch: "main", snapshot: "dblab_pool/branch/main@snap_1" });
    expect((calls[0].body as Record<string, unknown>).snapshot).toBe("dblab_pool/branch/main@snap_1");
  });

  test("L3: supabase up --help references POST /supabase/branch/{id}/stack", async () => {
    const r = await runCli(["dblab", "supabase", "up", "--help"]);
    expect(r.status).toBe(0);
    expect(r.stdout).toContain("/supabase/branch/{id}/stack");
    expect(r.stdout).not.toContain("/supabase/branch/{id}/up");
  });
});

// ===========================================================================
// G5 — CI templates
// ===========================================================================

describe("G5 CI PR preview templates", () => {
  const ghPath = join(REPO_ROOT, "docs", "ci-templates", "github-actions", "dblab-pr-preview.yml");
  const glPath = join(REPO_ROOT, "docs", "ci-templates", "gitlab-ci", "dblab-pr-preview.gitlab-ci.yml");
  const ghText = readFileSync(ghPath, "utf8");
  const glText = readFileSync(glPath, "utf8");
  const gh = yaml.load(ghText) as any;
  const gl = yaml.load(glText) as any;

  test("GitHub Actions: triggers, permissions, preview + cleanup jobs", () => {
    expect(gh.on.pull_request.types).toEqual(["opened", "synchronize", "reopened", "closed"]);
    expect(gh.permissions).toEqual({ contents: "read", "pull-requests": "write" });
    expect(gh.env.CI).toBe("true");
    expect(gh.jobs.preview.if).toContain("github.event.action != 'closed'");
    expect(gh.jobs.cleanup.if).toContain("github.event.action == 'closed'");
    // Fork PRs get no secrets: both jobs skip them.
    expect(gh.jobs.preview.if).toContain("head.repo.full_name == github.repository");
    expect(gh.jobs.cleanup.if).toContain("head.repo.full_name == github.repository");
    expect(gh.concurrency.group).toContain("pull_request.number");
    const steps = JSON.stringify(gh.jobs.preview.steps);
    expect(steps).toContain("pgai dblab verify");
    expect(steps).toContain("--max-lock-ms");
    expect(steps).toContain("pgai dblab savepoint rewind");
    expect(steps).toContain("--method PATCH");
    expect(steps).toContain("COMMENT_MARKER");
    const cleanup = JSON.stringify(gh.jobs.cleanup.steps);
    expect(cleanup).toContain("pgai dblab clone destroy");
    expect(cleanup).toContain("pgai dblab branch delete");
  });

  test("GitHub Actions: no script injection from PR-controlled fields, passwords masked", () => {
    for (const field of ["pull_request.title", "pull_request.body", "head_ref", "pull_request.head.ref", "pull_request.head.label"]) {
      expect(ghText).not.toContain(`github.event.${field}`);
      expect(ghText).not.toContain(`github.${field}`);
    }
    // ${{ }} only in env:/with:/if:/name-ish positions, never inside a run: line's shell text
    // except step outputs/runs we control.
    for (const line of ghText.split("\n").filter((l) => /\$\{\{/.test(l) && /^\s+(run:|[^:#]*\s(pgai|echo|gh)\s)/.test(l))) {
      expect(line).toMatch(/steps\.\w+\.outputs\.(name|worst)/);
    }
    expect(ghText).toContain("::add-mask::");
  });

  test("GitLab CI: review env with on_stop, stop job, MR note upsert, artifacts", () => {
    const review = gl.dblab_review;
    const stop = gl.dblab_stop_review;
    expect(review.environment).toEqual({ name: "dblab/mr-$CI_MERGE_REQUEST_IID", on_stop: "dblab_stop_review", auto_stop_in: "2 weeks" });
    expect(stop.environment).toEqual({ name: "dblab/mr-$CI_MERGE_REQUEST_IID", action: "stop" });
    expect(stop.variables.GIT_STRATEGY).toBe("none");
    expect(stop.rules[0]).toMatchObject({ when: "manual", allow_failure: true });
    expect(gl[".dblab_base"].rules[0].if).toContain('merge_request_event');
    expect(review.variables.GIT_DEPTH).toBe("0");
    expect(review.artifacts).toMatchObject({ when: "always", paths: ["dblab-verdicts/"] });
    const script = review.script.join("\n");
    expect(script).toContain("pgai dblab verify");
    expect(script).toContain("-X PUT");
    expect(script).toContain("-X POST");
    expect(script).toContain('exit "$worst"');
    const stopScript = stop.script.join("\n");
    expect(stopScript).toContain("pgai dblab clone destroy");
    expect(stopScript).toContain("pgai dblab branch delete");
  });

  test("every pgai verb the templates call exists in this CLI, and every call asks for --json", async () => {
    const calls = new Set<string>();
    for (const text of [ghText, glText]) {
      for (const m of text.matchAll(/pgai ((?:dblab|joe) [a-z-]+(?: [a-z-]+)?)/g)) {
        const words = m[1].split(" ");
        // `dblab branch list`, `dblab verify` (positional follows), `joe explain`
        const isGroup = ["branch", "clone", "savepoint", "checkpoint", "snapshot"].includes(words[1]);
        calls.add(isGroup ? words.slice(0, 3).join(" ") : words.slice(0, 2).join(" "));
      }
      for (const line of text.split("\n").filter((l) => /\bpgai dblab /.test(l) && !/^\s*#/.test(l) && !/echo "pgai/.test(l))) {
        expect([line.trim(), /--json/.test(line) || /\\$/.test(line.trim())]).toEqual([line.trim(), true]);
      }
    }
    expect(calls.size).toBeGreaterThan(6);
    for (const call of calls) {
      const r = await runCli([...call.split(" "), "--help"]);
      expect([call, r.status]).toEqual([call, 0]);
      expect([call, r.stdout.startsWith("Usage: postgres-ai " + call)]).toEqual([call, true]);
    }
  });

  test("H9 + allowRewrite: cloudTransport preserves HTTP 4xx -> exit 2 and 403 governance -> exit 4, and verify sends fail_on_rewrite=false", async () => {
    const { cloudTransport, DblabV5Client } = await import("../lib/dblab-v5");
    const { envelopeFromError } = await import("../lib/dblab-exit-codes");

    const t400 = cloudTransport({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com",
      instanceId: "inst-1",
      call: async () => {
        throw new Error("verify migration: the DBLab engine refused the call — invalid lock_timeout [engine_error_400].");
      },
    });
    let err400: unknown;
    try {
      await t400.request("post", "/clone/c1/verify-migration", {});
    } catch (e) {
      err400 = e;
    }
    expect(envelopeFromError(err400).code).toBe(2);

    const t403 = cloudTransport({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com",
      instanceId: "inst-1",
      call: async () => {
        throw new Error("supabase stack: the DBLab engine refused the call — pii policy denied [engine_error_403].");
      },
    });
    let err403: unknown;
    try {
      await t403.request("post", "/supabase/branch/c1/stack", {});
    } catch (e) {
      err403 = e;
    }
    expect(envelopeFromError(err403).code).toBe(4);

    let sentBody: unknown = null;
    const c = new DblabV5Client({
      kind: "engine",
      request: async (_m, _p, b) => {
        sentBody = b;
        return { verdict: "pass", exit_code: 0, succeeded: true, execution_time_ms: 5, locks: [], rewrites: [], hazards: [], invalid_constraints: [] } as any;
      },
    });
    await c.verify("c1", "alter table t alter column a type bigint;", 500, { allowRewrite: true });
    expect(sentBody).toEqual({
      sql: "alter table t alter column a type bigint;",
      max_access_exclusive_ms: 500,
      fail_on_rewrite: false,
    });
  });

  test("verify unwraps HTTP 422 CHECK_FAILED verdicts (exit 4) and maps HTTP 409 busy clone clearly", async () => {
    const { DblabV5Client, engineTransport, evaluateVerifyPolicy } = await import("../lib/dblab-v5");
    const { EXIT_FAILURE, EXIT_POLICY_FAILED, envelopeFromError } = await import("../lib/dblab-exit-codes");

    const client422 = new DblabV5Client(
      engineTransport({
        engineUrl: "http://127.0.0.1:2345",
        token: "tok",
        fetchImpl: async () =>
          new Response(
            JSON.stringify({
              ok: false,
              exitCode: 4,
              error: { code: "CHECK_FAILED", message: "migration failed" },
              data: {
                verdict: "fail",
                exit_code: 4,
                execution_time_ms: 42,
                succeeded: true,
                locks: [],
                rewrites: [],
                hazards: [{ code: "DATA_LOSS", severity: "error", statement_index: 0, message: "DELETE without WHERE" }],
                invalid_constraints: [],
                summary: "data loss detected",
              },
            }),
            { status: 422 }
          ),
      })
    );
    const vr = await client422.verify("c1", "delete from users;", 500);
    expect(vr.verdict).toBe("fail");
    expect(vr.hazards).toHaveLength(1);
    expect(vr.hazards[0].code).toBe("DATA_LOSS");
    const pol = evaluateVerifyPolicy(vr, { maxLockMs: 500 });
    expect(pol.passed).toBe(false);
    expect(EXIT_POLICY_FAILED).toBe(4);

    const client409 = new DblabV5Client(
      engineTransport({
        engineUrl: "http://127.0.0.1:2345",
        token: "tok",
        fetchImpl: async () =>
          new Response(JSON.stringify({ code: "BAD_REQUEST", message: "migration verification already in progress" }), { status: 409 }),
      })
    );
    let err409: unknown;
    try {
      await client409.verify("c1", "select 1;", 500);
    } catch (e) {
      err409 = e;
    }
    const env409 = envelopeFromError(err409);
    expect(env409.code).toBe(EXIT_FAILURE);
    expect(env409.error?.reason).toBe("verify_in_progress");
  });

  test("CDC client & CLI: status, check (pass/fail exit 4), start, stop, approve-column, env validation, and pull-abort", async () => {
    const {
      DblabV5Client,
      engineTransport,
      formatCdcPreflight,
      formatCdcStatus,
      formatAbortReceive,
    } = await import("../lib/dblab-v5");
    const { EXIT_FAILURE, EXIT_VALIDATION_OR_COMPAT, envelopeFromError } = await import("../lib/dblab-exit-codes");

    const calls: Array<{ method: string; path: string; body: unknown }> = [];
    const client = new DblabV5Client(
      engineTransport({
        engineUrl: "http://127.0.0.1:2345",
        token: "admin-tok",
        fetchImpl: async (input, init) => {
          const url = new URL(String(input));
          const body = typeof init?.body === "string" ? JSON.parse(init.body) : undefined;
          calls.push({ method: String(init?.method ?? "GET"), path: url.pathname, body });

          if (url.pathname === "/cdc/status") {
            return new Response(
              JSON.stringify({
                running: true,
                state: "held",
                slot_name: "dblab_cdc_slot",
                publication: "dblab_cdc_pub",
                applied_lsn: "0/16B3748",
                lag_bytes: 1024,
                lag_percent: 2.5,
                ddl_capture_mode: "event_trigger",
                initial_copy_completed: true,
                initial_rows_applied: 500,
                events_applied: 42,
                ddl_events_seen: 1,
                held_promotion: true,
                hold_reasons: ["unreviewed column public.users.ssn"],
                pending_resync_tables: [],
                alerts: [],
              }),
              { status: 200 }
            );
          }
          if (url.pathname === "/cdc/check") {
            return new Response(
              JSON.stringify({
                ok: false,
                system_id: "7341234567890",
                timeline: 1,
                checks: [
                  { name: "source_wal_level", status: "pass", detail: "logical" },
                  { name: "masking_unreviewed_tables", status: "warn", detail: "empty table public.audit skipped" },
                  { name: "replica_identity", status: "fail", detail: "public.events lacks primary key" },
                ],
                checked_at_utc: "2026-12-03T12:00:00Z",
              }),
              { status: 200 }
            );
          }
          if (url.pathname === "/cdc/start") {
            return new Response(JSON.stringify({ running: true, state: "starting", slot_name: "s1", held_promotion: false }), { status: 202 });
          }
          if (url.pathname === "/cdc/stop") {
            return new Response(JSON.stringify({ running: false, state: "stopped", slot_name: "s1", held_promotion: false }), { status: 200 });
          }
          if (url.pathname === "/cdc/approve-column") {
            return new Response(JSON.stringify({ running: true, state: "streaming", slot_name: "s1", held_promotion: false }), { status: 200 });
          }
          if (url.pathname === "/pull/abort-receive") {
            if (body?.target_dataset === "pool/busy") {
              return new Response(JSON.stringify({ message: "receive in progress" }), { status: 423 });
            }
            return new Response(JSON.stringify({ aborted: true, target_dataset: body?.target_dataset ?? "pool/rx" }), { status: 200 });
          }
          return new Response("not found", { status: 404 });
        },
      })
    );

    const st = await client.cdcStatus();
    expect(st.state).toBe("held");
    expect(st.held_promotion).toBe(true);
    expect(formatCdcStatus(st)).toContain("[HELD]");

    // Env var prefix validation prevents cross-sending target secret to source
    let badEnvErr: unknown;
    try {
      await client.cdcCheck({
        sourceDsn: "postgres://src@db/app",
        targetDsn: "postgres://dst@tgt/app",
        sourcePasswordEnv: "DBLAB_CDC_TARGET_PASS",
      });
    } catch (e) {
      badEnvErr = e;
    }
    expect(envelopeFromError(badEnvErr).code).toBe(EXIT_VALIDATION_OR_COMPAT);

    const rep = await client.cdcCheck({
      sourceDsn: "postgres://src@db/app",
      targetDsn: "postgres://dst@tgt/app",
      sourcePasswordEnv: "DBLAB_CDC_SOURCE_PASS",
      targetPasswordEnv: "DBLAB_CDC_TARGET_PASS",
      createPublication: true,
      createSlot: true,
      runInitialCopy: true,
    });
    expect(rep.ok).toBe(false);
    expect(rep.checks).toHaveLength(3);
    expect(formatCdcPreflight(rep)).toContain("[FAIL] replica_identity");

    const started = await client.cdcStart({
      sourceDsn: "postgres://src@db/app",
      targetDsn: "postgres://dst@tgt/app",
      slotName: "s1",
    });
    expect(started.state).toBe("starting");

    const approved = await client.cdcApproveColumn("public.users", "ssn");
    expect(approved.state).toBe("streaming");
    expect(approved.held_promotion).toBe(false);

    const stopped = await client.cdcStop({ dropSlot: true, dropPublication: true, uninstallDdlTrigger: true });
    expect(stopped.state).toBe("stopped");
    expect(calls.find((c) => c.path === "/cdc/stop")?.body).toEqual({
      drop_slot: true,
      drop_publication: true,
      uninstall_ddl_trigger: true,
    });

    const aborted = await client.pullAbortReceive("pool/rx");
    expect(aborted.aborted).toBe(true);
    expect(formatAbortReceive(aborted)).toContain("aborted partial ZFS receive on pool/rx");

    let busyErr: unknown;
    try {
      await client.pullAbortReceive("pool/busy");
    } catch (e) {
      busyErr = e;
    }
    expect(envelopeFromError(busyErr).code).toBe(EXIT_FAILURE);
    expect(envelopeFromError(busyErr).error?.reason).toBe("receive_in_progress");

    // Verify CLI help registers `dblab cdc` and `dblab pull-abort`
    const cdcHelp = await runCli(["dblab", "cdc", "--help"]);
    expect(cdcHelp.status).toBe(0);
    expect(cdcHelp.stdout).toContain("approve-column");
    expect(cdcHelp.stdout).toContain("check");
    const abortHelp = await runCli(["dblab", "pull-abort", "--help"]);
    expect(abortHelp.status).toBe(0);
    expect(abortHelp.stdout).toContain("--target-dataset");
  });

  test("Fable M3/M4/L1/L4/L6: Cloud CDC rejects embedded secrets, redactSecrets covers CDC keys, /api/v5 envelope unwraps, errors never echo secrets", async () => {
    const { DblabV5Client, cloudTransport, engineTransport, formatCdcStatus, normalizeEngineUrl } = await import("../lib/dblab-v5");
    const { redactSecrets } = await import("../lib/util");

    // M3: redactSecrets masks CDC secret-bearing fields
    const redacted = redactSecrets({
      source_dsn: "postgres://u:secret1@host/db",
      target_dsn: "postgres://u:secret2@host/db",
      masking_salt: "super-salt",
      masking_config_yaml: "version: '1'\n",
      slot_name: "dblab_cdc_slot",
    }) as Record<string, unknown>;
    expect(redacted.source_dsn).toBe("[REDACTED]");
    expect(redacted.target_dsn).toBe("[REDACTED]");
    expect(redacted.masking_salt).toBe("[REDACTED]");
    expect(redacted.masking_config_yaml).toBe("[REDACTED]");
    expect(redacted.slot_name).toBe("dblab_cdc_slot");

    // M3: Cloud route refuses embedded passwords and explicit masking_salt
    const cloudClient = new DblabV5Client(
      cloudTransport({ apiKey: "k", apiBaseUrl: "https://api.example.com", instanceId: "i1", call: async () => ({}) as any })
    );
    await expect(
      cloudClient.cdcStart({ sourceDsn: "postgres://u:pw@src/db", targetDsn: "postgres://u@dst/db" })
    ).rejects.toThrow(/must not embed a password/i);
    await expect(
      cloudClient.cdcStart({ sourceDsn: "postgres://u@src/db", targetDsn: "postgres://u@dst/db", maskingSalt: "raw-salt" })
    ).rejects.toThrow(/masking_salt is refused on the Cloud route/i);

    // L1: env var error never echoes the mistaken secret value
    await expect(
      cloudClient.cdcCheck({
        sourceDsn: "postgres://u@src/db",
        targetDsn: "postgres://u@dst/db",
        sourcePasswordEnv: "MyActualPassword123!",
      })
    ).rejects.not.toThrow(/MyActualPassword123!/);

    // L6: normalizeEngineUrl never echoes embedded password
    expect(() => normalizeEngineUrl("postgres://alice:TopSecret99@db.example.com/app")).not.toThrow(/TopSecret99/);

    // M4: central /api/v5 envelope unwrap works across checkpoints/diff/etc.
    const v5Client = new DblabV5Client(
      engineTransport({
        engineUrl: "http://127.0.0.1:2345/api/v5",
        token: "tok",
        fetchImpl: async () =>
          new Response(JSON.stringify({ ok: true, exitCode: 0, data: { checkpoints: [{ id: "cp1", name: "cp1" }] } }), { status: 200 }),
      })
    );
    const cps = await v5Client.checkpointList("c1");
    expect(cps).toHaveLength(1);
    expect(cps[0].name).toBe("cp1");

    // L4: paused status renders and strips ANSI control bytes
    const text = formatCdcStatus({
      running: true,
      state: "warning",
      slot_name: "s1",
      publication: "p1",
      restart_lsn: null,
      applied_lsn: null,
      slot_lost: false,
      lag_bytes: 100,
      max_slot_wal_keep_bytes: 1000,
      lag_percent: 10,
      paused: true,
      pause_reason: "lag\x1b[31mhigh",
      ddl_capture_mode: "event_trigger",
      initial_copy_completed: true,
      initial_rows_applied: 10,
      events_applied: 5,
      rows_not_found: 0,
      ddl_events_seen: 0,
      held_promotion: false,
      hold_reasons: [],
      pending_resync_tables: [],
      alerts: ["alert\x1b[2Jclear"],
      last_error: null,
      provenance: null,
    });
    expect(text).toContain("[PAUSED]");
    expect(text).not.toContain("\x1b");
  });

  test("E6 Joe session lifecycle: create, list (with branch + clone_created), branch switch, delete (204)", async () => {
    const { DblabV5Client, engineTransport } = await import("../lib/dblab-v5");

    const calls: Array<{ method: string; path: string; body: unknown }> = [];
    const client = new DblabV5Client(
      engineTransport({
        engineUrl: "http://127.0.0.1:2345",
        token: "tok",
        fetchImpl: async (input, init) => {
          const url = new URL(String(input));
          const body = typeof init?.body === "string" ? JSON.parse(init.body) : undefined;
          calls.push({ method: String(init?.method ?? "GET"), path: url.pathname, body });

          if (url.pathname === "/joe/sessions" && init?.method === "POST") {
            return new Response(
              JSON.stringify({
                id: "sess-e6",
                user: "alice@example.com",
                name: body?.name ?? "",
                clone_id: body?.clone_id ?? "joe-clone-1",
                branch: body?.branch ?? "main",
                clone_created: !body?.clone_id,
                created_at: "2026-12-07T20:00:00Z",
                last_active_at: "2026-12-07T20:00:00Z",
                history_count: 0,
              }),
              { status: 201 }
            );
          }
          if (url.pathname === "/joe/sessions/sess-e6" && init?.method === "PATCH") {
            return new Response(
              JSON.stringify({
                id: "sess-e6",
                user: "alice@example.com",
                clone_id: "joe-clone-2",
                branch: body?.branch,
                clone_created: true,
                created_at: "2026-12-07T20:00:00Z",
                last_active_at: "2026-12-07T20:01:00Z",
                history_count: 0,
              }),
              { status: 200 }
            );
          }
          if (url.pathname === "/joe/sessions/sess-e6" && init?.method === "DELETE") {
            return new Response(null, { status: 204 });
          }
          return new Response("not found", { status: 404 });
        },
      })
    );

    // Rejects conflicting --clone and --snapshot
    await expect(client.joeSessionCreate({ cloneId: "c1", snapshotId: "pool@s1" })).rejects.toThrow(/not both/i);

    const created = await client.joeSessionCreate({ name: "work", branch: "feat-1" });
    expect(created.id).toBe("sess-e6");
    expect(created.branch).toBe("feat-1");
    expect(created.clone_created).toBe(true);
    expect(calls[0].body).toEqual({ name: "work", branch: "feat-1" });

    const switched = await client.joeSessionUpdate("sess-e6", { branch: "feat-2" });
    expect(switched.clone_id).toBe("joe-clone-2");
    expect(switched.branch).toBe("feat-2");

    const deleted = await client.joeSessionDelete("sess-e6");
    expect(deleted).toEqual({ session_id: "sess-e6", deleted: true });

    for (const sub of ["create", "branch", "delete"]) {
      const h = await runCli(["joe", sub, "--help"]);
      expect(h.status).toBe(0);
    }
  });
});
