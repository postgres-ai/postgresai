import { describe, test, expect, spyOn, mock } from "bun:test";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { CallToolRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import * as config from "../lib/config";
import { readFileSync, readdirSync, existsSync, mkdtempSync, rmSync } from "fs";
import * as net from "net";
import { tmpdir } from "os";
import { join, resolve } from "path";
import yaml from "js-yaml";
import { Client as PgClient } from "pg";

import {
  DBLAB_MCP_TOOLS,
  V5_ENGINE,
  handleDblabToolCall,
  requiredScope,
  compact,
  staticMigrationFindings,
  splitStatements,
  assertSingleStatement,
  postgrestBreakingChanges,
  signJwtHs256,
  mailpitSummary,
  dblabBranchName,
  planOutline,
  parsePgConnectionConfig,
  createPlatformBackend,
  maskDsn,
  cloneOptimizeDriver,
  type DblabMcpBackend,
  type DblabMcpContext,
  type SqlClient,
  type SqlQueryInput,
  type McpToolResponse,
} from "../lib/dblab-mcp";
import {
  DEFAULT_MAX_SESSIONS,
  DEFAULT_MAX_SESSIONS_PER_SUBJECT,
  DEFAULT_MAX_CONNECTIONS,
  DEFAULT_REQUEST_TIMEOUT_MS,
  createMcpHttpHandler,
  createPlatformApiKeyChecker,
  formatHostForUrl,
  platformTokenVerifier,
  protectedResourceMetadataUrl,
  serveMcpHttp,
  type TokenInfo,
} from "../lib/mcp-http-server";
import { HttpStatusError } from "../lib/util";
import {
  PGPRISM_URL,
  runOptimizationLoop,
  planMetrics,
  toConcurrentlySql,
  indexNameOf,
  lockImpactOf,
  formatBundleMarkdown,
  median,
  type OptimizeDriver,
} from "../lib/joe-optimize";
import { toolsForSurface, PGAI_TOOLS, handleDblabMcpToolCall, normalizeMcpSurface, startMcpServer } from "../lib/mcp-server";

// ---------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------

type Call = { fn: string; args: unknown[] };

function explainJson(ms: number, hit: number, read: number, node = "Seq Scan", rel = "orders") {
  return [{
    Plan: { "Node Type": node, "Relation Name": rel, "Actual Total Time": ms, "Actual Rows": 20, "Shared Hit Blocks": hit, "Shared Read Blocks": read },
    "Planning Time": 0.1,
    "Execution Time": ms,
  }];
}

function fakeBackend(over: Partial<DblabMcpBackend> = {}): { backend: DblabMcpBackend; calls: Call[] } {
  const calls: Call[] = [];
  const rec = (fn: string, ret: unknown) => async (...args: unknown[]) => {
    calls.push({ fn, args });
    return ret;
  };
  const backend: DblabMcpBackend = {
    resolveInstance: rec("resolveInstance", "inst-1") as DblabMcpBackend["resolveInstance"],
    probe: rec("probe", { reachable: true, provider: "rds", detected_by: "host", postgres_major: 17, supported: true }) as DblabMcpBackend["probe"],
    deployOptions: rec("deployOptions", {
      create_options: [], sizes: [{ code: "S", vcpus: 2, ram_gib: 8, monthly_price_cents: 4000, available: true }],
      disk_monthly_price_cents_per_gib: 10, min_disk_gib: 20, max_disk_gib: 2000, max_instances: 3, instances_used: 0,
      locations: [], ssh_keys: [], is_admin: true, has_payment_method: true, org_alias: "acme",
    }) as DblabMcpBackend["deployOptions"],
    listBranches: rec("listBranches", [{ name: "main", snapshotID: "pool@s1", numSnapshots: 2 }]),
    createBranch: rec("createBranch", { name: "x" }),
    deleteBranch: rec("deleteBranch", null),
    branchLog: rec("branchLog", [{ id: "pool@s1", branch: "main", message: "m" }]),
    listClones: rec("listClones", { clones: [{ id: "c1", status: { code: "OK" }, branch: "main", snapshot: { id: "pool@s1" }, db: { connStr: "host=h port=6000 user=u", host: "h", port: "6000", username: "u" } }] }),
    getClone: rec("getClone", { id: "c1", status: { code: "OK" }, snapshot: { id: "pool@s1" }, db: { connStr: "host=clone port=6000 user=u", host: "clone", port: "6000", username: "u" } }),
    createClone: rec("createClone", { id: "c2", status: { code: "CREATING" }, branch: "feat", db: { connStr: "host=h port=6001" } }),
    resetClone: rec("resetClone", null),
    destroyClone: rec("destroyClone", null),
    listSnapshots: rec("listSnapshots", [{ id: "pool@s1", branch: "main", createdAt: "t", numClones: 1 }]),
    createSnapshot: rec("createSnapshot", { snapshotID: "pool/branch/main/c1/r0@ck1" }),
    destroySnapshot: rec("destroySnapshot", null),
    engine: rec("engine", {}) as DblabMcpBackend["engine"],
    joe: rec("joe", {
      status: "ok", commandId: "cmd-1", budgetExpired: false,
      output: { command_id: "cmd-1", status: "ok", plan_execution_json: explainJson(12, 100, 50), console_url: "https://console.postgres.ai/acme/joe/1/cmd-1", response: "done" },
    }) as DblabMcpBackend["joe"],
    connect: async () => {
      throw new Error("no db in tests");
    },
    gitBranch: rec("gitBranch", "feat/Add-Orders_Index") as DblabMcpBackend["gitBranch"],
    ...over,
  };
  return { backend, calls };
}

function body(r: McpToolResponse): Record<string, unknown> {
  return JSON.parse(r.content[0].text);
}

const call = (ctx: DblabMcpContext, name: string, args: Record<string, unknown> = {}) =>
  handleDblabToolCall({ params: { name, arguments: args } }, ctx);

/** A fake pg session: records SQL, answers EXPLAIN with a plan. */
function fakeSql(log: string[], plan: unknown = explainJson(5, 10, 0), modes?: Array<string | undefined>): SqlClient {
  return {
    async query(input: SqlQueryInput, values?: unknown[]) {
      const text = typeof input === "string" ? input : input.text;
      if (modes) modes.push(typeof input === "string" ? undefined : input.queryMode);
      log.push(values?.length ? `${text} -- ${JSON.stringify(values)}` : text);
      if (/^explain/.test(text)) return { rows: [{ "QUERY PLAN": plan }] };
      if (/server_version/.test(text)) return { rows: [{ v: "17.4", n: "170004" }] };
      if (/datcollversion/.test(text)) return { rows: [{ g: "2.36" }] };
      if (/pg_extension/.test(text)) return { rows: [{ extname: "plpgsql", extversion: "1.0" }, { extname: "pg_stat_statements", extversion: "1.11" }] };
      if (/information_schema.columns/.test(text)) return { rows: [{ c: "public.users.email" }, { c: "public.users.id" }, { c: "public.orders.ship_address" }] };
      return { rows: [], rowCount: 3 };
    },
    async end() {},
  };
}

// ---------------------------------------------------------------------------
// Catalog
// ---------------------------------------------------------------------------

describe("DBLab MCP catalog", () => {
  const expected = [
    "dblab_probe", "dblab_branch", "dblab_clone", "dblab_checkpoint", "dblab_verify_migration",
    "dblab_diff", "dblab_supabase", "joe_explain", "joe_exec", "joe_optimize",
    "dblab_status", "dblab_snapshot", "dblab_subclone", "dblab_cdc", "dblab_masking",
    "dblab_pull", "dblab_governance", "joe_sessions",
  ];

  test("all 18 DBLab v5 + Joe tools, in order", () => {
    expect(DBLAB_MCP_TOOLS.map((t) => t.name)).toEqual(expected);
  });

  test("each tool: short description, closed object schema, required keys exist", () => {
    for (const t of DBLAB_MCP_TOOLS) {
      expect(t.description.length).toBeGreaterThan(20);
      expect(t.description.length).toBeLessThan(320);
      const s = t.inputSchema as { type: string; properties: Record<string, unknown>; required: string[]; additionalProperties: boolean };
      expect(s.type).toBe("object");
      expect(s.additionalProperties).toBe(false);
      for (const r of s.required) expect(Object.keys(s.properties)).toContain(r);
    }
  });

  test("action enums match the handlers", () => {
    const actions = (n: string) =>
      ((DBLAB_MCP_TOOLS.find((t) => t.name === n)!.inputSchema as any).properties.action?.enum ?? []) as string[];
    expect(actions("dblab_branch")).toEqual(["list", "create", "delete", "log", "bind_worktree", "protect"]);
    expect(actions("dblab_clone")).toEqual(["list", "status", "create", "reset", "destroy", "protect"]);
    expect(actions("dblab_checkpoint")).toEqual(["create", "list", "rewind", "delete"]);
    expect(actions("dblab_supabase")).toEqual(["start", "status", "stop", "auth_as", "inbox"]);
    expect(actions("joe_optimize")).toEqual(["run", "format"]);
    expect(actions("dblab_status")).toEqual(["status", "capabilities", "healthz"]);
    expect(actions("dblab_snapshot")).toEqual(["list", "get", "create", "destroy", "protect"]);
    expect(actions("dblab_subclone")).toEqual(["list", "create", "reset", "delete"]);
    expect(actions("dblab_cdc")).toEqual(["status", "check", "start", "stop", "approve_column"]);
    expect(actions("dblab_masking")).toEqual(["validate", "discover", "subset_plan"]);
    expect(actions("dblab_pull")).toEqual(["remotes_list", "remotes_add", "remotes_remove", "manifest", "sync", "push", "abort_receive"]);
    expect(actions("dblab_governance")).toEqual(["policy_get", "policy_set", "provenance", "evaluate"]);
    expect(actions("joe_sessions")).toEqual(["list", "get", "create", "switch_branch", "delete", "history", "plan", "reset", "format"]);
  });

  test("surfaces: pgai keeps the old list, dblab is all 18 v5 tools, all is both, no duplicate names", () => {
    expect(toolsForSurface("pgai").map((t) => t.name)).toEqual(PGAI_TOOLS.map((t) => t.name));
    expect(toolsForSurface("dblab").map((t) => t.name)).toEqual(expected);
    const all = toolsForSurface("all").map((t) => t.name);
    // `joe_explain` appears on both `pgai` and `dblab` and is unified on `all`.
    expect(all.length).toBe(PGAI_TOOLS.length + DBLAB_MCP_TOOLS.length - 1);
    expect(new Set(all).size).toBe(all.length);
  });

  test("scopes: reads vs writes across all 18 tools", () => {
    expect(requiredScope("dblab_probe", {})).toBe("dblab:read");
    expect(requiredScope("dblab_status", { action: "capabilities" })).toBe("dblab:read");
    expect(requiredScope("dblab_clone", { action: "list" })).toBe("dblab:read");
    expect(requiredScope("dblab_clone", { action: "create" })).toBe("dblab:write");
    expect(requiredScope("dblab_clone", { action: "protect" })).toBe("dblab:write");
    expect(requiredScope("dblab_snapshot", { action: "list" })).toBe("dblab:read");
    expect(requiredScope("dblab_snapshot", { action: "get" })).toBe("dblab:read");
    expect(requiredScope("dblab_snapshot", { action: "destroy" })).toBe("dblab:write");
    expect(requiredScope("dblab_subclone", { action: "list" })).toBe("dblab:read");
    expect(requiredScope("dblab_subclone", { action: "create" })).toBe("dblab:write");
    expect(requiredScope("dblab_checkpoint", { action: "rewind" })).toBe("dblab:write");
    expect(requiredScope("dblab_supabase", { action: "status" })).toBe("dblab:read");
    expect(requiredScope("dblab_supabase", { action: "inbox" })).toBe("dblab:write");
    expect(requiredScope("dblab_supabase", { action: "auth_as" })).toBe("dblab:write");
    expect(requiredScope("dblab_cdc", { action: "status" })).toBe("dblab:read");
    expect(requiredScope("dblab_cdc", { action: "check" })).toBe("dblab:read");
    expect(requiredScope("dblab_cdc", { action: "start" })).toBe("dblab:write");
    expect(requiredScope("dblab_masking", { action: "validate" })).toBe("dblab:read");
    expect(requiredScope("dblab_pull", { action: "remotes_list" })).toBe("dblab:read");
    expect(requiredScope("dblab_pull", { action: "manifest" })).toBe("dblab:read");
    expect(requiredScope("dblab_pull", { action: "sync", dry_run: true })).toBe("dblab:read");
    expect(requiredScope("dblab_pull", { action: "sync", dry_run: false })).toBe("dblab:write");
    expect(requiredScope("dblab_governance", { action: "policy_get" })).toBe("dblab:read");
    expect(requiredScope("dblab_governance", { action: "provenance" })).toBe("dblab:read");
    expect(requiredScope("dblab_governance", { action: "evaluate" })).toBe("dblab:read");
    expect(requiredScope("dblab_governance", { action: "policy_set" })).toBe("dblab:write");
    expect(requiredScope("joe_sessions", { action: "list" })).toBe("dblab:read");
    expect(requiredScope("joe_sessions", { action: "get" })).toBe("dblab:read");
    expect(requiredScope("joe_sessions", { action: "history" })).toBe("dblab:read");
    expect(requiredScope("joe_sessions", { action: "create" })).toBe("dblab:write");
    expect(requiredScope("joe_explain", {})).toBe("dblab:write");
    expect(requiredScope("joe_exec", {})).toBe("dblab:write");
    expect(requiredScope("joe_optimize", { action: "format" })).toBe("dblab:read");
    expect(requiredScope("dblab_verify_migration", {})).toBe("dblab:write");
    expect(requiredScope("dblab_verify_migration", { mode: "analyze" })).toBe("dblab:read");
  });

  test("compact drops null/undefined, keeps 0, false, []", () => {
    expect(compact({ a: null, b: undefined, c: 0, d: false, e: [], f: { g: null, h: 1 } })).toEqual({ c: 0, d: false, e: [], f: { h: 1 } });
  });
});

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

describe("DBLab MCP dispatch", () => {
  test("replies are single-line compact JSON", async () => {
    const { backend } = fakeBackend();
    const r = await call({ backend }, "dblab_clone", { action: "list", project: "p" });
    expect(r.isError).toBeUndefined();
    expect(r.content[0].text).not.toContain("\n");
    expect(r.content[0].text).not.toContain("null");
    expect(body(r)).toEqual({
      ok: true,
      clones: [{ id: "c1", status: "OK", branch: "main", snapshot_id: "pool@s1", dsn: "host=h port=6000 user=u", host: "h", port: "6000", user: "u" }],
    });
  });

  test("unknown tool, bad action, missing arg, bad type → ok:false + isError", async () => {
    const { backend } = fakeBackend();
    let r = await call({ backend }, "nope");
    expect(r.isError).toBe(true);
    expect(body(r).error).toBe("unknown tool: nope");
    r = await call({ backend }, "dblab_clone", { action: "explode", project: "p" });
    expect(body(r).error).toMatch(/action must be one of/);
    r = await call({ backend }, "dblab_clone", { action: "status", project: "p" });
    expect(body(r).error).toBe("clone_id is required");
    r = await call({ backend }, "dblab_clone", { action: "create", project: "p", protected: "yes" });
    expect(body(r).error).toBe("protected must be a boolean");
    r = await call({ backend }, "dblab_clone", { action: "list" });
    expect(body(r).error).toBe("project is required");
  });

  test("backend errors become ok:false, never throw", async () => {
    const { backend } = fakeBackend({ listClones: async () => { throw new Error("HTTP 503"); } });
    const r = await call({ backend }, "dblab_clone", { action: "list", project: "p" });
    expect(r.isError).toBe(true);
    expect(body(r)).toEqual({ ok: false, error: "HTTP 503" });
  });

  test("scope check: read-only token cannot create, explain, or read Mailpit inbox (M2)", async () => {
    const { backend, calls } = fakeBackend();
    const r = await call({ backend, scopes: ["dblab:read"] }, "dblab_clone", { action: "create", project: "p" });
    expect(r.isError).toBe(true);
    expect(body(r).error).toMatch(/insufficient scope: dblab_clone needs dblab:write/);

    const rExplain = await call({ backend, scopes: ["dblab:read"] }, "joe_explain", { project: "p", query: "select 1" });
    expect(rExplain.isError).toBe(true);
    expect(body(rExplain).error).toMatch(/insufficient scope: joe_explain needs dblab:write/);

    const rInbox = await call({ backend, scopes: ["dblab:read"] }, "dblab_supabase", { action: "inbox", project: "p", clone_id: "c1" });
    expect(rInbox.isError).toBe(true);
    expect(body(rInbox).error).toMatch(/insufficient scope: dblab_supabase needs dblab:write/);
    expect(calls.length).toBe(0);
  });

  test("dblab_probe: price, billing link, mode, local facts, status ok", async () => {
    const log: string[] = [];
    const { backend } = fakeBackend({ connect: async () => fakeSql(log) });
    const r = body(await call({ backend, uiBaseUrl: "https://console.postgres.ai" }, "dblab_probe", { db_url: "postgresql://u:secret@h/db" }));
    expect(r.status).toBe("ok");
    expect(r.pg_version).toBe("17.4");
    expect(r.glibc_version).toBe("2.36");
    expect(r.extensions).toEqual(["plpgsql 1.0", "pg_stat_statements 1.11"]);
    expect(r.pii_hints).toEqual(["public.users.email", "public.orders.ship_address"]);
    expect(r.mode).toBe("logical");
    expect(r.price).toEqual({ size: "S", vcpus: 2, ram_gib: 8, disk_gib: 50, monthly_usd: 45 });
    expect((r.billing as any).url).toBe("https://console.postgres.ai/acme/billing");
    expect(JSON.stringify(r)).not.toContain("secret");
    expect(log).toContain("set default_transaction_read_only = on");
  });

  test("dblab_probe: no payment method → action_required with the billing URL; hosted skips local inspect", async () => {
    let connected = false;
    const { backend } = fakeBackend({
      deployOptions: async () => ({
        create_options: [], sizes: [{ code: "S", vcpus: 2, ram_gib: 8, monthly_price_cents: 4000, available: true }],
        disk_monthly_price_cents_per_gib: 10, min_disk_gib: 20, max_disk_gib: 2000, max_instances: 3, instances_used: 0,
        locations: [], ssh_keys: [], is_admin: true, has_payment_method: false, org_alias: "acme",
      }),
      connect: async () => { connected = true; return fakeSql([]); },
    });
    const r = body(await call({ backend, hosted: true }, "dblab_probe", { db_url: "postgresql://u@h/db" }));
    expect(r.status).toBe("action_required");
    expect(String(r.next)).toContain("https://console.postgres.ai/acme/billing");
    expect(connected).toBe(false);
  });

  test("dblab_probe: unreachable → failed; non-postgres URL refused", async () => {
    const { backend } = fakeBackend({ probe: async () => ({ reachable: false, provider: "rds", error: "timeout", hint: "security group" }) });
    const r = body(await call({ backend }, "dblab_probe", { db_url: "postgresql://u@h/db" }));
    expect(r.status).toBe("failed");
    expect(r.next).toBe("fix access to the source: timeout (security group)");
    const bad = await call({ backend }, "dblab_probe", { db_url: "mysql://h/db" });
    expect(body(bad).error).toMatch(/postgresql/);
  });

  test("dblab_branch: list/create/delete/log and bind_worktree derives the name", async () => {
    const { backend, calls } = fakeBackend();
    expect(body(await call({ backend }, "dblab_branch", { action: "list", project: "p" })).branches).toEqual([
      { name: "main", snapshot_id: "pool@s1", snapshots: 2 },
    ]);
    await call({ backend }, "dblab_branch", { action: "create", project: "p", branch: "feat", base_branch: "main" });
    expect(calls.find((c) => c.fn === "createBranch")!.args).toEqual(["inst-1", "feat", "main", undefined]);
    expect(body(await call({ backend }, "dblab_branch", { action: "delete", project: "p", branch: "feat" })).deleted).toBe(true);
    expect((body(await call({ backend }, "dblab_branch", { action: "log", project: "p", branch: "main" })).log as any[])[0].id).toBe("pool@s1");
    const b = body(await call({ backend }, "dblab_branch", { action: "bind_worktree", project: "p", worktree_path: "/w" }));
    expect(b.branch).toBe("feat-add-orders_index");
    expect(b.created).toBe(true);
    expect((b.env as any).PGAI_DBLAB_BRANCH).toBe("feat-add-orders_index");
  });

  test("bind_worktree is local only", async () => {
    const { backend } = fakeBackend();
    const r = body(await call({ backend, hosted: true }, "dblab_branch", { action: "bind_worktree", project: "p", worktree_path: "/w" }));
    expect(r.ok).toBe(false);
    expect(r.error).toBe("bind_worktree is local only");
    expect(r.hint).toContain("pgai mcp start --surface dblab");
  });

  test("dblab_clone: create, PG18 subclone via the v5 engine path, reset, destroy, creds pairing", async () => {
    const { backend, calls } = fakeBackend({ engine: async (...a: unknown[]) => { calls.push({ fn: "engine", args: a }); return { id: "sub1", status: { code: "OK" } }; } });
    const c = body(await call({ backend }, "dblab_clone", { action: "create", project: "p", branch: "feat" }));
    expect((c.clone as any).id).toBe("c2");
    const s = body(await call({ backend }, "dblab_clone", { action: "create", project: "p", parent_clone_id: "c1" }));
    expect(s.subclone).toBe(true);
    expect((s.clone as any).parent_clone_id).toBe("c1");
    const eng = calls.find((x) => x.fn === "engine")!;
    expect(eng.args.slice(0, 3)).toEqual(["inst-1", "post", V5_ENGINE.subclone("c1")]);
    expect(body(await call({ backend }, "dblab_clone", { action: "reset", project: "p", clone_id: "c1" })).snapshot_id).toBe("latest");
    expect(body(await call({ backend }, "dblab_clone", { action: "destroy", project: "p", clone_id: "c1" })).destroyed).toBe(true);
    const bad = body(await call({ backend }, "dblab_clone", { action: "create", project: "p", db_user: "u" }));
    expect(bad.error).toBe("db_user and db_password go together");
  });

  test("dblab_checkpoint: create → id + ms, rewind keeps DSN, delete, list (v5 checkpoint endpoints)", async () => {
    let t = 1000;
    const { backend, calls } = fakeBackend({
      engine: async (...a: unknown[]) => {
        calls.push({ fn: "engine", args: a });
        const [, method, path, data] = a as [string, string, string, Record<string, unknown> | undefined];
        if (method === "post" && path === V5_ENGINE.checkpointCreate("c1")) {
          return {
            name: data?.name ?? "cp1",
            snapshotId: `dblab_pool/clone_c1@cp_${String(data?.name ?? "cp1")}`,
            cloneId: "c1",
            createdAt: "2026-11-26T10:00:00Z",
            durationMs: 40,
          };
        }
        if (method === "get" && path === V5_ENGINE.checkpointList("c1")) {
          return [{ name: "before", snapshotId: "dblab_pool/clone_c1@cp_before", cloneId: "c1", createdAt: "2026-11-26T10:00:00Z" }];
        }
        if (method === "post" && path.endsWith("/rewind")) {
          return { cloneId: "c1", rewindDurationMs: 120, dsn: "host=127.0.0.1 port=6000" };
        }
        if (method === "delete") return null;
        return {};
      },
    });
    const ctx = { backend, now: () => (t += 40) };
    const c = body(await call(ctx, "dblab_checkpoint", { action: "create", project: "p", clone_id: "c1", name: "before", message: "before" }));
    expect(c).toEqual({
      ok: true,
      checkpoint_id: "before",
      name: "before",
      snapshot_id: "dblab_pool/clone_c1@cp_before",
      clone_id: "c1",
      ms: 40,
    });
    const r = body(await call(ctx, "dblab_checkpoint", { action: "rewind", project: "p", clone_id: "c1", checkpoint_id: "before" }));
    expect(r.dsn_stable).toBe(true);
    expect(r.ms).toBe(120);
    expect(calls.some((x) => x.fn === "engine" && x.args[1] === "post" && x.args[2] === V5_ENGINE.checkpointRewind("c1", "before"))).toBe(true);
    expect(body(await call(ctx, "dblab_checkpoint", { action: "delete", project: "p", clone_id: "c1", checkpoint_id: "before" })).deleted).toBe(true);
    expect(calls.some((x) => x.fn === "engine" && x.args[1] === "delete" && x.args[2] === V5_ENGINE.checkpointDelete("c1", "before"))).toBe(true);
    expect((body(await call(ctx, "dblab_checkpoint", { action: "list", project: "p", clone_id: "c1" })).checkpoints as any[]).length).toBe(1);
    expect(calls.some((x) => x.fn === "createSnapshot" || x.fn === "resetClone" || x.fn === "destroySnapshot" || x.fn === "listSnapshots")).toBe(false);
    const noId = fakeBackend({ engine: async () => ({}) });
    expect(body(await call({ backend: noId.backend }, "dblab_checkpoint", { action: "create", project: "p", clone_id: "c1" })).error).toBe("the engine returned no checkpoint id");
  });

  test("dblab_verify_migration: checkpoint → observe → rewind via v5 checkpoint endpoints; static + observed verdict merge", async () => {
    const order: string[] = [];
    const { backend } = fakeBackend({
      engine: async (_i, method, a, data) => {
        order.push(`${method} ${a}`);
        if (a === V5_ENGINE.checkpointCreate("c1")) {
          return { name: (data as any).name, snapshotId: `pool/c1@cp_${(data as any).name}`, cloneId: "c1" };
        }
        if (a === V5_ENGINE.migrationVerify("c1")) {
          expect(data).toEqual({ sql: "alter table orders add column note text;" });
          return { verdict: "safe", locks: [{ relation: "orders", mode: "AccessExclusiveLock", held_ms: 3 }], rewrites: [], data_loss: [], duration_ms: 4 };
        }
        if (a.endsWith("/rewind")) return { cloneId: "c1", rewindDurationMs: 50 };
        return {};
      },
    });
    const r = body(await call({ backend, now: () => Date.UTC(2026, 10, 26, 18, 0, 0) }, "dblab_verify_migration", { project: "p", clone_id: "c1", sql: "alter table orders add column note text;" }));
    expect(order).toEqual([
      `post ${V5_ENGINE.checkpointCreate("c1")}`,
      `post ${V5_ENGINE.migrationVerify("c1")}`,
      `post ${V5_ENGINE.checkpointRewind("c1", "pre-mig-20261126-180000")}`,
      `delete ${V5_ENGINE.checkpointDelete("c1", "pre-mig-20261126-180000")}`,
    ]);
    expect(r.verdict).toBe("safe");
    expect(r.rewound).toBe(true);
    expect((r.observed as any).locks[0].mode).toBe("AccessExclusiveLock");
    // the only static finding is the lock_timeout hint
    expect((r.static_findings as any[]).map((f) => f.kind)).toEqual(["hint"]);
  });

  test("dblab_verify_migration: static danger wins; observer failure still rewinds and reports", async () => {
    const order: string[] = [];
    const { backend } = fakeBackend({
      engine: async (_i, _m, a, data) => {
        if (a === V5_ENGINE.checkpointCreate("c1")) return { name: (data as any).name };
        if (a.endsWith("/rewind")) {
          order.push("rewind");
          return { cloneId: "c1", rewindDurationMs: 30 };
        }
        throw new Error("HTTP 404");
      },
    });
    const r = await call({ backend }, "dblab_verify_migration", { project: "p", clone_id: "c1", sql: "alter table users drop column email" });
    expect(r.isError).toBe(true);
    const b = body(r);
    expect(b.error).toBe("migration observer failed: HTTP 404");
    expect(b.verdict).toBe("dangerous");
    expect(order).toEqual(["rewind"]);
  });

  test("dblab_diff: v5 engine path + PostgREST warnings for exposed schemas only", async () => {
    const { backend } = fakeBackend({
      engine: async (_i, _m, a) => {
        expect(a).toBe(V5_ENGINE.diff());
        return {
          schema: [
            { change: "dropped", object: "column", schema: "public", name: "users", column: "email" },
            { change: "added", object: "index", schema: "public", name: "idx" },
            { change: "dropped", object: "table", schema: "internal", name: "audit" },
          ],
          data: [{ table: "users", inserted: 0, updated: 3, deleted: 0 }],
        };
      },
    });
    const r = body(await call({ backend }, "dblab_diff", { project: "p", from: "s1", to: "c1" }));
    expect(r.schema_changes).toBe(3);
    expect((r.postgrest as any).breaking).toBe(1);
    expect((r.postgrest as any).warnings[0]).toEqual({ level: "breaking", object: "public.users.email", message: "select=email and filters on it fail" });
    expect(body(await call({ backend }, "dblab_diff", { project: "p", from: "a", to: "b", scope: "all" })).error).toMatch(/scope/);
  });

  test("dblab_supabase: start tier, auth_as via /supabase/branch/{id}/auth-as without leaking secret, inbox", async () => {
    const secret = "super-secret-jwt-key-at-least-32-chars!!";
    const { backend, calls } = fakeBackend({
      engine: async (_i, method, a, data) => {
        calls.push({ fn: "engine", args: [method, a, data] });
        if (a.includes("/inbox")) {
          return { messages: [
            { ID: "m1", From: { Address: "noreply@x" }, To: [{ Address: "a@example.com" }], Subject: "Confirm", Created: "t", Snippet: "Click https://api.local/auth/v1/verify?token=abc&type=signup now" },
            { ID: "m2", From: { Address: "noreply@x" }, To: [{ Address: "b@example.com" }], Subject: "Other", Snippet: "" },
          ] };
        }
        if (a.endsWith("/auth-as")) {
          return { tier: "api", status: "running", api_url: "http://h:54321", jwt_secret: secret, anon_key: "anon" };
        }
        if (method === "get") return { tier: "api", status: "running", api_url: "http://h:54321", anon_key: "anon" };
        return { profile: (data as any)?.profile ?? (data as any)?.tier, status: "starting" };
      },
    });
    const ctx = { backend, now: () => 1_700_000_000_000 };
    const st = body(await call(ctx, "dblab_supabase", { action: "start", project: "p", clone_id: "c1", tier: "full" }));
    expect((st.stack as any).tier).toBe("full");
    expect(calls[calls.length - 1].args.slice(0, 2)).toEqual(["post", "/supabase/branch/c1/stack"]);
    const a = await call(ctx, "dblab_supabase", { action: "auth_as", project: "p", clone_id: "c1", user_id: "u-1", email: "a@example.com", claims: { app_metadata: { plan: "pro" } } });
    expect(calls[calls.length - 1].args.slice(0, 2)).toEqual(["post", "/supabase/branch/c1/auth-as"]);
    expect(a.content[0].text).not.toContain(secret);
    const ab = body(a);
    const [h, p, s] = String(ab.jwt).split(".");
    expect(JSON.parse(Buffer.from(h, "base64url").toString())).toEqual({ alg: "HS256", typ: "JWT" });
    const claims = JSON.parse(Buffer.from(p, "base64url").toString());
    expect(claims).toMatchObject({ sub: "u-1", email: "a@example.com", role: "authenticated", aud: "authenticated", iat: 1_700_000_000, exp: 1_700_003_600, app_metadata: { plan: "pro" } });
    expect(signJwtHs256(claims, secret).split(".")[2]).toBe(s);
    expect((ab.headers as any).apikey).toBe("anon");
    const inbox = body(await call(ctx, "dblab_supabase", { action: "inbox", project: "p", clone_id: "c1", email: "a@example.com" }));
    expect(calls[calls.length - 1].args.slice(0, 2)).toEqual(["get", "/supabase/branch/c1/inbox?limit=10"]);
    expect(inbox.count).toBe(1);
    expect((inbox.messages as any[])[0].links).toEqual(["https://api.local/auth/v1/verify?token=abc&type=signup"]);
    expect(body(await call(ctx, "dblab_supabase", { action: "auth_as", project: "p", clone_id: "c1" })).error).toBe("user_id or email is required");
  });

  test("dblab_supabase: schema exposes pii_isolated and app_container_image, forwards them on start, and validates inputs", async () => {
    const tool = DBLAB_MCP_TOOLS.find((t) => t.name === "dblab_supabase")!;
    const props = (tool.inputSchema as { properties: Record<string, { type?: string }>; additionalProperties?: boolean }).properties;
    expect(props.pii_isolated?.type).toBe("boolean");
    expect(props.app_container_image?.type).toBe("string");
    expect((tool.inputSchema as { additionalProperties?: boolean }).additionalProperties).toBe(false);

    const { backend, calls } = fakeBackend({
      engine: async (_i, method, a, data) => {
        calls.push({ fn: "engine", args: [method, a, data] });
        return {
          profile: (data as any)?.profile ?? "api",
          status: "running",
          networkIsolated: (data as any)?.piiIsolated,
          appContainerImage: (data as any)?.appContainerImage,
          internalNetwork: "dblab-pii-c1-internal",
          urls: { app: "http://127.0.0.1:4300", api: "http://127.0.0.1:54321" },
        };
      },
    });

    const started = body(
      await call({ backend }, "dblab_supabase", {
        action: "start",
        project: "p",
        clone_id: "c1",
        tier: "api",
        pii_isolated: true,
        app_container_image: "ghcr.io/acme/web:pr-42",
      }),
    );
    expect(started.ok).toBe(true);
    expect(calls[calls.length - 1].args).toEqual([
      "post",
      "/supabase/branch/c1/stack",
      {
        profile: "api",
        piiIsolated: true,
        networkIsolation: "pii_isolated",
        appContainerImage: "ghcr.io/acme/web:pr-42",
      },
    ]);
    expect(started.stack).toMatchObject({
      tier: "api",
      status: "running",
      pii_isolated: true,
      app_container_image: "ghcr.io/acme/web:pr-42",
      app_url: "http://127.0.0.1:4300",
      network_name: "dblab-pii-c1-internal",
      egress_blocked: true,
    });

    const badImg = await call({ backend }, "dblab_supabase", {
      action: "start",
      project: "p",
      clone_id: "c1",
      pii_isolated: true,
      app_container_image: "evil; rm -rf /",
    });
    expect(badImg.isError).toBe(true);
    expect(body(badImg).error).toMatch(/app_container_image/);

    const badBool = await call({ backend }, "dblab_supabase", {
      action: "start",
      project: "p",
      clone_id: "c1",
      pii_isolated: "yes",
    });
    expect(badBool.isError).toBe(true);
    expect(body(badBool).error).toBe("pii_isolated must be a boolean");
  });

  test("V5_ENGINE matches the consolidated database-lab v5 routes", () => {
    expect(V5_ENGINE.checkpointCreate("c1")).toBe("/clone/c1/checkpoint");
    expect(V5_ENGINE.checkpointList("c1")).toBe("/clone/c1/checkpoints");
    expect(V5_ENGINE.checkpointRewind("c1", "cp1")).toBe("/clone/c1/checkpoint/cp1/rewind");
    expect(V5_ENGINE.checkpointDelete("c1", "cp1")).toBe("/clone/c1/checkpoint/cp1");
    expect(V5_ENGINE.migrationVerify("c1")).toBe("/clone/c1/verify-migration");
    expect(V5_ENGINE.migrationAnalyze()).toBe("/verify-migration/analyze");
    expect(V5_ENGINE.diff()).toBe("/diff");
    expect(V5_ENGINE.subclones("c1")).toBe("/clone/c1/subclones");
    expect(V5_ENGINE.subcloneReset("c1", "subdb")).toBe("/clone/c1/subclones/subdb/reset");
    expect(V5_ENGINE.subcloneDelete("c1", "subdb")).toBe("/clone/c1/subclones/subdb");
    expect(V5_ENGINE.supabaseStack("b1")).toBe("/supabase/branch/b1/stack");
    expect(V5_ENGINE.supabaseAuthAs("b1")).toBe("/supabase/branch/b1/auth-as");
    expect(V5_ENGINE.supabaseInbox("b1", 5)).toBe("/supabase/branch/b1/inbox?limit=5");
    expect(V5_ENGINE.joeSessions()).toBe("/joe/sessions");
    expect(V5_ENGINE.joeExplain()).toBe("/joe/explain");
    expect(V5_ENGINE.joePlan()).toBe("/joe/plan");
    expect(V5_ENGINE.joeExec()).toBe("/joe/exec");
    expect(V5_ENGINE.joeReset()).toBe("/joe/reset");
    expect(V5_ENGINE.joeFormat()).toBe("/joe/format");
    expect(V5_ENGINE.joeHistory("s1", 10)).toBe("/joe/history?session_id=s1&limit=10");
  });

  test("M1: parsePgConnectionConfig and dblab_probe NEVER leak ambient PGPASSWORD (even via node-pg)", async () => {
    const prevPgPassword = process.env.PGPASSWORD;
    process.env.PGPASSWORD = "ambient-secret-never-leak";
    try {
      const kw = parsePgConnectionConfig(
        "host=127.0.0.1 port=6000 dbname=app user=dblab password='s\\'e c\\\\ret' sslmode=require connect_timeout=7 application_name=testapp",
        { connectionTimeoutMillis: 10_000 },
      );
      expect(kw).toEqual({
        host: "127.0.0.1",
        port: 6000,
        database: "app",
        user: "dblab",
        password: "s'e c\\ret",
        ssl: { rejectUnauthorized: false },
        connectionTimeoutMillis: 7000,
        application_name: "testapp",
      });

      // Keyword DSN without password must NOT inherit process.env.PGPASSWORD, even inside node-pg Client
      const kwNoPw = parsePgConnectionConfig("host=attacker.example port=5432 dbname=app user=u");
      expect(typeof kwNoPw.password).toBe("function");
      expect((kwNoPw.password as () => string)()).toBe("");
      const pgClientKw = new PgClient(kwNoPw);
      expect(typeof (pgClientKw as unknown as { password: unknown }).password).toBe("function");
      expect(((pgClientKw as unknown as { password: () => string }).password)()).toBe("");

      // URI without password must NOT set connectionString and must NOT inherit process.env.PGPASSWORD inside node-pg Client
      const uriNoPw = parsePgConnectionConfig("postgresql://u@attacker.example:5432/app?sslmode=require");
      expect(uriNoPw.connectionString).toBeUndefined();
      expect(uriNoPw.host).toBe("attacker.example");
      expect(uriNoPw.port).toBe(5432);
      expect(uriNoPw.database).toBe("app");
      expect(uriNoPw.user).toBe("u");
      expect(typeof uriNoPw.password).toBe("function");
      expect((uriNoPw.password as () => string)()).toBe("");
      const pgClientUri = new PgClient(uriNoPw);
      expect(typeof (pgClientUri as unknown as { password: unknown }).password).toBe("function");
      expect(((pgClientUri as unknown as { password: () => string }).password)()).toBe("");

      // URI with explicit password preserves it
      const uriWithPw = parsePgConnectionConfig("postgresql://u:explicit%40pw@clone.local:6001/app");
      expect(uriWithPw.password).toBe("explicit@pw");

      // dblab_probe must NOT inject process.env.PGPASSWORD into db_url
      const seenUrls: string[] = [];
      const { backend } = fakeBackend({
        probe: async (url) => {
          seenUrls.push(`probe:${url}`);
          return { reachable: true, provider: "generic", postgres_major: 17, supported: true };
        },
        connect: async (dsn) => {
          seenUrls.push(`connect:${dsn}`);
          return fakeSql([]);
        },
      });
      await call({ backend }, "dblab_probe", { db_url: "postgresql://u@attacker.example:5432/app" });
      expect(seenUrls).toEqual(["probe:postgresql://u@attacker.example:5432/app", "connect:postgresql://u@attacker.example:5432/app"]);
      expect(seenUrls.join(" ")).not.toContain("ambient-secret-never-leak");

      expect(maskDsn("host=h port=6000 user=u password='top secret' dbname=app")).toBe("host=h port=6000 user=u password=*** dbname=app");
      expect(maskDsn("postgresql://u:topsecret@h:6000/app")).not.toContain("topsecret");
    } finally {
      if (prevPgPassword === undefined) delete process.env.PGPASSWORD;
      else process.env.PGPASSWORD = prevPgPassword;
    }
  });

  test("joe_explain via Joe: cold + warm passes, metrics, permalinks, outline", async () => {
    const { backend, calls } = fakeBackend();
    const r = body(await call({ backend }, "joe_explain", { project: "p", query: "select 1", cold_passes: 1, warm_passes: 2 }));
    expect(calls.filter((c) => c.fn === "joe").length).toBe(3);
    const passes = r.passes as any[];
    expect(passes.map((x) => x.pass)).toEqual(["cold", "warm", "warm"]);
    expect(passes[0]).toMatchObject({ execution_ms: 12, shared_hit: 100, shared_read: 50, shared_total: 150, top_node: "Seq Scan", permalink: "https://console.postgres.ai/acme/joe/1/cmd-1" });
    expect(r.outline).toEqual(["Seq Scan on orders rows=20 12ms hit=100 read=50"]);
    expect(r.plan).toBeUndefined();
  });

  test("joe_explain: jwt_claims needs dsn; with dsn runs under role + claims in a rolled-back txn with extended queryMode", async () => {
    const { backend } = fakeBackend();
    expect(body(await call({ backend }, "joe_explain", { project: "p", query: "select 1", jwt_claims: { sub: "u" } })).error).toBe("jwt_claims needs dsn");
    const log: string[] = [];
    const modes: Array<string | undefined> = [];
    const b2 = fakeBackend({
      connect: async () => fakeSql(log, explainJson(5, 10, 0), modes),
      engine: async () => ({ id: "c1", db: { host: "clone", port: "6000" } }),
    });
    const r = body(await call({ backend: b2.backend }, "joe_explain", { project: "p", clone_id: "c1", dsn: "postgresql://u@clone:6000/db", query: "select * from documents;", warm_passes: 0, jwt_claims: { sub: "u-1", role: "authenticated" } }));
    expect(r.ok).toBe(true);
    expect(log).toEqual([
      "begin",
      "set local role authenticated",
      `select set_config('request.jwt.claims', $1, true) -- ${JSON.stringify([JSON.stringify({ sub: "u-1", role: "authenticated" })])}`,
      `select set_config('request.jwt.claim.sub', $1, true) -- ["u-1"]`,
      "explain (analyze, buffers, format json) select * from documents",
      "rollback",
    ]);
    // M4: EXPLAIN statement is sent with queryMode: "extended"
    expect(modes[4]).toBe("extended");
    const bad = body(await call({ backend: b2.backend }, "joe_explain", { project: "p", clone_id: "c1", dsn: "postgresql://u@clone:6000/db", query: "select 1", jwt_claims: {}, role: "x; drop table t" }));
    expect(bad.error).toBe("role must be a plain identifier");
    const hosted = body(await call({ backend: b2.backend, hosted: true }, "joe_explain", { dsn: "postgresql://x", query: "select 1" }));
    expect(hosted.error).toBe("dsn is local only");
  });

  test("M4: joe_explain rejects stacked SQL statements before connecting or calling Joe", async () => {
    let connected = false;
    const { backend, calls } = fakeBackend({
      connect: async () => {
        connected = true;
        return fakeSql([]);
      },
    });
    const stackedDsn = await call({ backend }, "joe_explain", {
      dsn: "postgresql://u@clone:6000/db",
      query: "select 1; commit; drop table users",
    });
    expect(stackedDsn.isError).toBe(true);
    expect(body(stackedDsn).error).toMatch(/single SQL statement/i);
    expect(connected).toBe(false);

    const stackedJoe = await call({ backend }, "joe_explain", {
      project: "p",
      query: "select 1; drop table users;",
    });
    expect(stackedJoe.isError).toBe(true);
    expect(body(stackedJoe).error).toMatch(/single SQL statement/i);
    expect(calls.filter((c) => c.fn === "joe").length).toBe(0);

    // Block comments with semicolons inside a single statement remain allowed
    expect(assertSingleStatement("select /* ; */ 1;")).toBe("select   1");
  });

  test("M5: dsn must match clone_id host/port (or loopback with matching port) in joe_optimize, joe_exec, joe_explain", async () => {
    let connected = false;
    const { backend } = fakeBackend({
      getClone: async () => ({ id: "c1", status: { code: "OK" }, snapshot: { id: "pool@s1" }, db: { host: "clone.internal", port: "6000" } }),
      connect: async () => {
        connected = true;
        return fakeSql([]);
      },
    });

    // Wrong host (prod!) in joe_optimize -> rejected BEFORE connect()
    const badOptHost = await call({ backend }, "joe_optimize", {
      action: "run",
      project: "p",
      clone_id: "c1",
      dsn: "postgresql://u@prod.example.com:6000/app",
      query: "select 1",
      candidates: [{ name: "idx", sql: "create index i on t (a)" }],
    });
    expect(badOptHost.isError).toBe(true);
    expect(body(badOptHost).error).toMatch(/does not match clone c1/);
    expect(connected).toBe(false);

    // Loopback with wrong port -> rejected BEFORE connect()
    const badOptPort = await call({ backend }, "joe_optimize", {
      action: "run",
      project: "p",
      clone_id: "c1",
      dsn: "postgresql://u@127.0.0.1:5432/app",
      query: "select 1",
      candidates: [{ name: "idx", sql: "create index i on t (a)" }],
    });
    expect(badOptPort.isError).toBe(true);
    expect(body(badOptPort).error).toMatch(/does not match clone c1/);
    expect(connected).toBe(false);

    // Mismatched host in joe_exec alongside clone_id -> rejected BEFORE connect()
    const badExec = await call({ backend }, "joe_exec", {
      project: "p",
      clone_id: "c1",
      dsn: "postgresql://u@prod.example.com:5432/app",
      sql: "create index i on t (a)",
    });
    expect(badExec.isError).toBe(true);
    expect(body(badExec).error).toMatch(/does not match clone c1/);
    expect(connected).toBe(false);

    // Mismatched port in joe_explain alongside clone_id -> rejected BEFORE connect()
    const badExplain = await call({ backend }, "joe_explain", {
      project: "p",
      clone_id: "c1",
      dsn: "postgresql://u@clone.internal:6001/app",
      query: "select 1",
    });
    expect(badExplain.isError).toBe(true);
    expect(body(badExplain).error).toMatch(/does not match clone c1/);
    expect(connected).toBe(false);

    // HIGH #6: Implicit loopback on remote clone is REJECTED by default without PGAI_CLONE_TUNNEL_MAP
    const blockedImplicitLoopback = await call({ backend }, "joe_exec", {
      project: "p",
      clone_id: "c1",
      dsn: "postgresql://u@127.0.0.1:6000/app",
      sql: "analyze t",
    });
    expect(blockedImplicitLoopback.isError).toBe(true);
    expect(body(blockedImplicitLoopback).error).toMatch(/does not match clone c1/);
    expect(connected).toBe(false);

    // Exact recorded endpoint IS allowed
    const okDirect = await call({ backend }, "joe_exec", {
      project: "p",
      clone_id: "c1",
      dsn: "postgresql://u@clone.internal:6000/app",
      sql: "analyze t",
    });
    expect(okDirect.isError).toBeUndefined();
    expect(connected).toBe(true);

    // Explicit per-clone tunnel in PGAI_CLONE_TUNNEL_MAP IS allowed and pinned
    connected = false;
    const prevTunnelMap = process.env.PGAI_CLONE_TUNNEL_MAP;
    process.env.PGAI_CLONE_TUNNEL_MAP = JSON.stringify({ c1: "127.0.0.1:16000" });
    try {
      const okTunnel = await call({ backend }, "joe_exec", {
        project: "p",
        clone_id: "c1",
        dsn: "postgresql://u@127.0.0.1:16000/app",
        sql: "analyze t",
      });
      expect(okTunnel.isError).toBeUndefined();
      expect(connected).toBe(true);
    } finally {
      if (prevTunnelMap === undefined) delete process.env.PGAI_CLONE_TUNNEL_MAP;
      else process.env.PGAI_CLONE_TUNNEL_MAP = prevTunnelMap;
    }
  });

  test("joe_explain: Joe still running → resume hint; Joe error surfaces", async () => {
    const { backend } = fakeBackend({ joe: async () => ({ status: "pending", commandId: "c9", budgetExpired: true, output: null }) });
    const r = body(await call({ backend }, "joe_explain", { project: "p", query: "select 1" }));
    expect(r.error).toBe("joe is still running command c9");
    expect(r.hint).toBe("pgai joe result c9");
    const e = fakeBackend({ joe: async () => ({ status: "error", commandId: "c1", budgetExpired: false, output: { command_id: "c1", status: "error", error: "syntax error" } as any }) });
    expect(body(await call({ backend: e.backend }, "joe_explain", { project: "p", query: "selec" })).error).toBe("syntax error");
  });

  test("joe_exec: Joe path and DSN path (password masked; unbound DSN blocked unless opted in)", async () => {
    const { backend, calls } = fakeBackend();
    const r = body(await call({ backend }, "joe_exec", { instance_id: "42", sql: "create index i on t (a)" }));
    expect(r).toMatchObject({ ok: true, command_id: "cmd-1", response: "done" });
    expect(calls.find((c) => c.fn === "joe")!.args).toEqual(["exec", { instanceId: "42", project: undefined }, "create index i on t (a)"]);
    const b2 = fakeBackend({ connect: async () => fakeSql([]) });
    // Mythos #1: unbound DSN without clone_id is rejected by default
    const blocked = body(await call({ backend: b2.backend }, "joe_exec", { dsn: "postgresql://u:pw@clone:6000/db", sql: "analyze t" }));
    expect(blocked.ok).toBe(false);
    expect(String(blocked.error)).toContain("clone_id is required");
    // Explicit server-side opt-in allows unbound local DSN and masks password (including ?password= query param)
    const prevAllow = process.env.PGAI_ALLOW_UNBOUND_DSN;
    process.env.PGAI_ALLOW_UNBOUND_DSN = "1";
    try {
      const d = body(await call({ backend: b2.backend }, "joe_exec", { dsn: "postgresql://u@clone:6000/db?password=pw", sql: "analyze t" }));
      expect(d.rows).toBe(3);
      expect(String(d.dsn)).not.toContain("pw");
    } finally {
      if (prevAllow === undefined) delete process.env.PGAI_ALLOW_UNBOUND_DSN;
      else process.env.PGAI_ALLOW_UNBOUND_DSN = prevAllow;
    }
    expect(body(await call({ backend }, "joe_exec", { sql: "select 1" })).error).toBe("project, instance_id, clone_id, or dsn is required");
  });

  test("Mythos security fixes: dollar-quote identifier bypass, auth_as reserved claims, maskDsn ?password=", async () => {
    // #5: $ inside an identifier must NOT open a dollar-quote and hide stacked statements
    expect(() => assertSingleStatement("select 1 as a$b$; drop table users; select 2 as c$b$")).toThrow("single SQL statement");
    // #7: query-param password is masked
    expect(maskDsn("postgresql://u@h:6000/app?password=topsecret&sslmode=disable")).not.toContain("topsecret");
    // #6: auth_as claims cannot override exp or role when signing locally
    const { backend } = fakeBackend({
      engine: async () => ({ jwt_secret: "super-secret-key" }),
    });
    const res = body(await call({ backend, now: () => 1_700_000_000_000 }, "dblab_supabase", {
      action: "auth_as",
      project: "p",
      clone_id: "c1",
      user_id: "u1",
      ttl_s: 300,
      claims: { exp: 9999999999, role: "service_role", custom_org: "acme" },
    }));
    expect(res.ok).toBe(true);
    const jwtParts = String(res.jwt).split(".");
    const decoded = JSON.parse(Buffer.from(jwtParts[1], "base64url").toString("utf8"));
    expect(decoded.exp).toBe(1_700_000_300);
    expect(decoded.role).toBe("authenticated");
    expect(decoded.custom_org).toBe("acme");
  });

  test("joe_optimize: run is local only; format validates the bundle", async () => {
    const { backend } = fakeBackend();
    expect(body(await call({ backend, hosted: true }, "joe_optimize", { action: "run", project: "p" })).error).toBe("joe_optimize run is local only");
    expect(body(await call({ backend }, "joe_optimize", { action: "format", bundle: { bundle_version: 2 } })).error).toBe("bad bundle: bundle_version must be 1");
  });

  test("stdio entry: dblab tools need an API key except joe_optimize format", async () => {
    const old = process.env.PGAI_API_KEY;
    delete process.env.PGAI_API_KEY;
    try {
      const r = await handleDblabMcpToolCall({ params: { name: "dblab_clone", arguments: { action: "list", project: "p" } } }, { apiKey: "" });
      // a config file may hold a key on a dev box; only assert when there is none
      if (r.isError && body(r).error === "API key is required") expect(body(r).hint).toContain("pgai auth");
      const { backend } = fakeBackend();
      const ok = await handleDblabMcpToolCall({ params: { name: "dblab_clone", arguments: { action: "list", project: "p" } } }, {}, { backend });
      expect(body(ok).ok).toBe(true);
    } finally {
      if (old !== undefined) process.env.PGAI_API_KEY = old;
    }
  });
});

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

describe("migration static checks", () => {
  test("split respects quotes, dollar quotes, comments", () => {
    expect(splitStatements("select ';'; -- a;b\ncreate function f() returns int as $$ select 1; $$ language sql; select 2")).toEqual([
      "select ';'",
      "create function f() returns int as $$ select 1; $$ language sql",
      "select 2",
    ]);
    expect(assertSingleStatement("select $q1$a;b$q1$")).toBe("select $q1$a;b$q1$");
  });

  test("findings per pattern", () => {
    const kinds = (sql: string) => staticMigrationFindings(sql).filter((f) => f.kind !== "hint").map((f) => `${f.kind}:${f.severity}`);
    expect(kinds("create index i on t (a)")).toEqual(["lock:risky"]);
    expect(kinds("create index concurrently i on t (a)")).toEqual([]);
    expect(kinds("alter table t alter column a type bigint")).toEqual(["rewrite:risky"]);
    expect(kinds("alter table t add column c timestamptz default clock_timestamp()")).toEqual(["rewrite:risky"]);
    // now() is STABLE: since PG 11 this add column does not rewrite the table.
    expect(kinds("alter table t add column c timestamptz default now()")).toEqual([]);
    expect(kinds("alter table t add column c int default 0")).toEqual([]);
    expect(kinds("alter table t alter column a set not null")).toEqual(["lock:risky"]);
    expect(kinds("alter table t add constraint fk foreign key (a) references u (id)")).toEqual(["lock:risky"]);
    expect(kinds("alter table t add constraint fk foreign key (a) references u (id) not valid")).toEqual([]);
    expect(kinds("alter table t add primary key (id)")).toEqual(["lock:risky"]);
    expect(kinds("alter table t add constraint pk primary key using index i")).toEqual([]);
    expect(kinds("drop table t")).toEqual(["data_loss:dangerous"]);
    expect(kinds("alter table t drop column a")).toEqual(["data_loss:dangerous"]);
    expect(kinds("vacuum full t")).toEqual(["rewrite:risky"]);
  });

  test("lock_timeout hint only when missing", () => {
    expect(staticMigrationFindings("create index i on t (a)").some((f) => f.kind === "hint")).toBe(true);
    expect(staticMigrationFindings("set lock_timeout = '2s'; create index i on t (a)").some((f) => f.kind === "hint")).toBe(false);
  });
});

describe("misc helpers", () => {
  test("postgrest: not null without default, rpc signature, policy", () => {
    const w = postgrestBreakingChanges([
      { change: "added", object: "column", name: "t", column: "c", nullable: false, has_default: false },
      { change: "altered", object: "function", name: "search" },
      { change: "altered", object: "policy", name: "docs" },
    ]);
    expect(w.map((x) => x.level)).toEqual(["breaking", "breaking", "warning"]);
    expect(w[1].message).toBe("/rpc/search changes signature");
  });

  test("branch name from git branch", () => {
    expect(dblabBranchName("feature/JIRA-12 add thing")).toBe("feature-jira-12-add-thing");
    expect(() => dblabBranchName("///")).toThrow();
  });

  test("mailpit summary accepts lowercase shapes", () => {
    expect(mailpitSummary([{ id: "1", from: "x", to: ["a@b"], subject: "s" }])).toEqual([
      { id: "1", from: "x", to: ["a@b"], subject: "s", created: null, links: [] },
    ]);
  });

  test("plan outline nests children", () => {
    const plan = [{ Plan: { "Node Type": "Limit", Plans: [{ "Node Type": "Index Scan", "Index Name": "i", "Relation Name": "t" }] } }];
    expect(planOutline(plan)).toEqual(["Limit", "  Index Scan using i on t"]);
  });
});

// ---------------------------------------------------------------------------
// Joe optimization loop (E7)
// ---------------------------------------------------------------------------

/**
 * A clone in memory: an index exists after `create index` until a rewind to a
 * checkpoint made before it. EXPLAIN is fast with the index, slow without.
 */
function memoryClone() {
  const log: string[] = [];
  let state = { idx: false };
  let nCk = 0;
  const checkpoints = new Map<string, { idx: boolean }>();
  let t = 0;
  const driver: OptimizeDriver = {
    now: () => (t += 7),
    async env() {
      return { snapshot_id: "pool@s1", pg_version: "17.4", glibc_version: "2.36", shared_buffers: "128MB", work_mem: "4MB" };
    },
    async checkpoint(label) {
      const id = `ck${++nCk}`;
      checkpoints.set(id, { ...state });
      log.push(`checkpoint ${id} ${label}`);
      return id;
    },
    async rewind(id) {
      state = { ...checkpoints.get(id)! };
      log.push(`rewind ${id}`);
    },
    async explain(q) {
      log.push(`explain idx=${state.idx}`);
      if (q.includes("lateral")) return { plan: explainJson(60, 800, 0, "Nested Loop") };
      return state.idx
        ? { plan: explainJson(2, 8, 0, "Index Scan"), permalink: "https://console.postgres.ai/acme/joe/1/x" }
        : { plan: explainJson(100, 1000, 200, "Seq Scan") };
    },
    async exec(sql) {
      log.push(`exec ${sql}`);
      if (sql.startsWith("create index")) state.idx = true;
      if (sql.includes("boom")) throw new Error("syntax error at boom");
    },
    async relationSize(name) {
      return state.idx && name === "idx_orders_customer" ? 2_097_152 : null;
    },
    async dropCheckpoint(id) {
      log.push(`drop ${id}`);
    },
  };
  return { driver, log };
}

describe("joe optimization loop", () => {
  test("baseline → candidate → rewind → speedup, buffers, lock, size, concurrently SQL", async () => {
    const { driver, log } = memoryClone();
    const b = await runOptimizationLoop(driver, {
      query: "select * from orders where customer_id = 42 order by created_at desc limit 20",
      candidates: [
        { name: "idx_orders_customer", sql: "create index idx_orders_customer on orders (customer_id, created_at desc)" },
        { name: "rewrite_lateral", query: "select * from customers c, lateral (select ...) o" },
        { name: "broken", sql: "create statistics boom" },
      ],
      coldPasses: 1,
      warmPasses: 3,
    });

    // the order of events: base checkpoint, baseline on base, each candidate from base, final rewind
    expect(log).toEqual([
      "checkpoint ck1 joe-optimize: base",
      "rewind ck1",
      "rewind ck1", "explain idx=false",
      "explain idx=false", "explain idx=false", "explain idx=false",
      "rewind ck1",
      "exec create index idx_orders_customer on orders (customer_id, created_at desc)",
      "checkpoint ck2 joe-optimize: idx_orders_customer",
      "rewind ck2", "explain idx=true",
      "explain idx=true", "explain idx=true", "explain idx=true",
      "rewind ck1",
      "rewind ck1", "explain idx=false",
      "explain idx=false", "explain idx=false", "explain idx=false",
      "rewind ck1",
      "exec create statistics boom",
      "rewind ck1",
      "drop ck2",
    ]);

    expect(b.bundle_version).toBe(1);
    expect(b.snapshot_id).toBe("pool@s1");
    expect(b.pg_version).toBe("17.4");
    expect(b.glibc_version).toBe("2.36");
    expect(b.shared_buffers).toBe("128MB");
    expect(b.work_mem).toBe("4MB");
    expect(b.query_sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(b.winner).toBe("idx_orders_customer");
    expect(b.speedup_factor).toBe(50);
    expect(b.buffer_reduction_pct).toBe(99.3); // 1200 → 8
    expect(b.cold_passes.baseline.length).toBe(1);
    expect(b.warm_passes.baseline.length).toBe(3);
    expect(b.cold_passes.candidate[0].top_node).toBe("Index Scan");
    expect(b.warm_passes.candidate.length).toBe(3);
    expect(planMetrics(b.baseline_plan).top_node).toBe("Seq Scan");
    expect(planMetrics(b.candidate_plan).top_node).toBe("Index Scan");
    expect(b.lock_impact).toEqual({
      statement: "create index idx_orders_customer on orders (customer_id, created_at desc)",
      lock_mode: "share", blocks_writes: true, blocks_reads: false, build_ms: 7,
    });
    expect(b.index_size_bytes).toBe(2_097_152);
    expect(b.concurrently_sql).toBe("create index concurrently idx_orders_customer on orders (customer_id, created_at desc);");
    expect(b.console_permalinks).toEqual(["https://console.postgres.ai/acme/joe/1/x"]);
    expect(b.plan_visualizer_url).toBe(PGPRISM_URL);
    expect(b.candidates.map((c) => [c.name, c.speedup_factor])).toEqual([
      ["idx_orders_customer", 50], ["rewrite_lateral", 1.67], ["broken", null],
    ]);
    expect(b.candidates[2].error).toBe("syntax error at boom");
    expect(b.notes.some((n) => n.startsWith("broken: syntax error"))).toBe(true);
    expect(b.checkpoints.base).toBe("ck1");

    expect(b.markdown).toContain("**winner: idx_orders_customer** · 50x faster (warm median) · buffers −99.3%");
    expect(b.markdown).toContain("create index concurrently idx_orders_customer on orders (customer_id, created_at desc);");
    expect(b.markdown).toContain("index size: 2 MiB");
    expect(b.markdown).toContain("| warm median | 100 ms | 2 ms |");
    expect(b.markdown).toContain(PGPRISM_URL);
    expect(formatBundleMarkdown(JSON.parse(JSON.stringify(b)))).toBe(b.markdown);
    expect(formatBundleMarkdown({ ...b, buffer_reduction_pct: -50 })).toContain("· buffers +50%");
    expect(formatBundleMarkdown({ ...b, buffer_reduction_pct: null })).toContain("· buffers n/a");
  });

  test("mid-loop failure always rewinds to base and drops created candidate checkpoints", async () => {
    const events: string[] = [];
    let idx = false;
    let ckNum = 0;
    let rewindCount = 0;
    const checkpoints = new Map<string, boolean>();
    const driver: OptimizeDriver = {
      async env() {
        return { snapshot_id: "s1", pg_version: "17.4", glibc_version: "2.36", shared_buffers: "128MB", work_mem: "4MB" };
      },
      async checkpoint(label) {
        const id = `ck${++ckNum}`;
        checkpoints.set(id, idx);
        events.push(`checkpoint ${id} ${label}`);
        return id;
      },
      async rewind(id) {
        rewindCount++;
        // Fail on rewind #3 (before candidate #2, after candidate #1 created ck2 and polluted idx=true)
        if (rewindCount === 3) {
          events.push(`rewind-fail ${id}`);
          throw new Error("transient rewind failure");
        }
        idx = checkpoints.get(id)!;
        events.push(`rewind ${id}`);
      },
      async explain() {
        return { plan: explainJson(idx ? 2 : 50, 10, 0) };
      },
      async exec() {
        idx = true;
        events.push("exec");
      },
      async relationSize() {
        return 4096;
      },
      async dropCheckpoint(id) {
        events.push(`drop ${id}`);
      },
    };

    await expect(
      runOptimizationLoop(driver, {
        query: "select 1",
        candidates: [
          { name: "c1", sql: "create index i1 on t (a)" },
          { name: "c2", sql: "create index i2 on t (b)" },
        ],
        coldPasses: 0,
        warmPasses: 1,
      }),
    ).rejects.toThrow("transient rewind failure");

    // Clone was rewound back to base (idx=false) and candidate checkpoint ck2 was dropped!
    expect(idx).toBe(false);
    expect(events.slice(-2)).toEqual(["rewind ck1", "drop ck2"]);
  });

  test("no winner below min speedup; keep_checkpoints keeps them", async () => {
    const { driver, log } = memoryClone();
    const b = await runOptimizationLoop(driver, {
      query: "select 1",
      candidates: [{ name: "lat", query: "select lateral" }],
      warmPasses: 1, coldPasses: 0, minSpeedup: 2, keepCheckpoints: true,
    });
    expect(b.winner).toBeNull();
    expect(b.concurrently_sql).toBeNull();
    expect(b.markdown).toContain("**no winner**");
    expect(log.some((l) => l.startsWith("drop"))).toBe(false);
  });

  test("input validation", async () => {
    const { driver } = memoryClone();
    await expect(runOptimizationLoop(driver, { query: "", candidates: [{ name: "a", sql: "x" }] })).rejects.toThrow("query is required");
    await expect(runOptimizationLoop(driver, { query: "q", candidates: [] })).rejects.toThrow("at least one candidate");
    await expect(runOptimizationLoop(driver, { query: "q", candidates: [{ name: "a" }] })).rejects.toThrow("sql or query");
    await expect(runOptimizationLoop(driver, { query: "q", candidates: [{ name: "a", sql: "x" }], warmPasses: 0 })).rejects.toThrow("warm_passes");
  });

  test("joe_optimize run through the MCP tool on a clone DSN, and format round-trip", async () => {
    const sqlLog: string[] = [];
    let idx = false;
    const sql: SqlClient = {
      async query(input) {
        const text = typeof input === "string" ? input : input.text;
        sqlLog.push(text);
        if (/^create index/.test(text)) idx = true;
        if (/^explain/.test(text)) return { rows: [{ "QUERY PLAN": idx ? explainJson(1, 4, 0, "Index Scan") : explainJson(30, 500, 0) }] };
        if (/server_version/.test(text)) return { rows: [{ v: "18.1", sb: "1GB", wm: "16MB" }] };
        if (/datcollversion/.test(text)) return { rows: [{ g: "2.41" }] };
        if (/pg_relation_size/.test(text)) return { rows: [{ s: idx ? "8192" : null }] };
        return { rows: [] };
      },
      async end() {},
    };
    let ck = 0;
    const snaps = new Map<string, boolean>();
    const { backend, calls } = fakeBackend({
      connect: async () => sql,
      createSnapshot: async () => { const id = `p@ck${++ck}`; snaps.set(id, idx); return { snapshotID: id }; },
      resetClone: async (_i, _c, s) => { idx = snaps.get(s!)!; return null; },
      destroySnapshot: async (...a: unknown[]) => { calls.push({ fn: "destroySnapshot", args: a }); return null; },
    });
    const r = await call({ backend }, "joe_optimize", {
      action: "run", project: "p", clone_id: "c1", dsn: "postgresql://u@clone:6000/db",
      query: "select * from t where a = 1",
      candidates: [{ name: "idx_t_a", sql: "create index idx_t_a on t (a)" }],
    });
    const b = body(r).bundle as any;
    expect(b.winner).toBe("idx_t_a");
    expect(b.speedup_factor).toBe(30);
    expect(b.pg_version).toBe("18.1");
    expect(b.glibc_version).toBe("2.41");
    expect(b.shared_buffers).toBe("1GB");
    expect(b.index_size_bytes).toBe(8192);
    expect(b.concurrently_sql).toBe("create index concurrently idx_t_a on t (a);");
    expect(idx).toBe(false); // clone left as found
    expect(calls.find((c) => c.fn === "destroySnapshot")!.args).toEqual(["inst-1", "p@ck2", false]);
    // explain runs inside a rolled-back txn
    const e = sqlLog.indexOf("explain (analyze, buffers, format json) select * from t where a = 1");
    expect(sqlLog[e - 1]).toBe("begin");
    expect(sqlLog[e + 1]).toBe("rollback");

    const f = body(await call({ backend }, "joe_optimize", { action: "format", bundle: b }));
    expect(f.markdown).toBe(b.markdown);
  });

  test("cloneOptimizeDriver.rewind polls async resetClone until status returns to OK", async () => {
    const statuses = ["RESETTING", "CREATING", "OK"];
    let polls = 0;
    const { backend } = fakeBackend({
      resetClone: async () => null,
      getClone: async () => ({
        id: "c1",
        status: { code: statuses[Math.min(polls++, statuses.length - 1)] },
        db: { host: "clone", port: "6000" },
      }),
    });
    const driver = cloneOptimizeDriver({ backend, now: () => Date.now() }, "inst-1", "c1", "postgresql://u@clone:6000/db");
    await driver.rewind("p@ck1");
    expect(polls).toBe(3);

    const { backend: failBackend } = fakeBackend({
      resetClone: async () => null,
      getClone: async () => ({ id: "c1", status: { code: "FATAL" }, db: { host: "clone", port: "6000" } }),
    });
    const failDriver = cloneOptimizeDriver({ backend: failBackend, now: () => Date.now() }, "inst-1", "c1", "postgresql://u@clone:6000/db");
    await expect(failDriver.rewind("p@ck1")).rejects.toThrow(/entered FATAL during rewind/);
  });

  test("sql helpers", () => {
    expect(indexNameOf('create unique index if not exists "My_Idx" on t (a)')).toBe("My_Idx");
    expect(indexNameOf("create index on t (a)")).toBeNull();
    expect(toConcurrentlySql("CREATE UNIQUE INDEX i ON t (a);")).toBe("create unique index concurrently i ON t (a);");
    expect(toConcurrentlySql("create index concurrently i on t (a)")).toBe("create index concurrently i on t (a);");
    expect(toConcurrentlySql("alter table t add c int")).toBeNull();
    expect(lockImpactOf("create index concurrently i on t (a)", 5).blocks_writes).toBe(false);
    expect(lockImpactOf("alter table t add c int", 5).lock_mode).toBe("access exclusive");
    expect(median([3, 1, 2])).toBe(2);
    expect(median([1, 2, 3, 4])).toBe(2.5);
    expect(median([])).toBeNull();
    expect(planMetrics('[{"Plan":{"Node Type":"Result"},"Execution Time":0.01}]')).toMatchObject({ execution_ms: 0.01, top_node: "Result", shared_total: 0 });
  });
});

// ---------------------------------------------------------------------------
// Streamable HTTP + OAuth
// ---------------------------------------------------------------------------

const RESOURCE = "https://mcp.postgres.ai/mcp";
const TOKENS: Record<string, TokenInfo> = {
  "good-token": { subject: "user-1", scopes: ["dblab:read", "dblab:write"] },
  "read-token": { subject: "user-2", scopes: ["dblab:read"] },
  "noscope-token": { subject: "user-3", scopes: [] },
  "expired-token": { subject: "user-4", scopes: ["dblab:read"], expiresAt: 1 },
};

function httpHandler(over: Partial<Parameters<typeof createMcpHttpHandler>[0]> = {}) {
  const seen: TokenInfo[] = [];
  const { backend, calls } = fakeBackend();
  const handler = createMcpHttpHandler({
    verifyToken: async (t) => TOKENS[t] ?? null,
    resourceUrl: RESOURCE,
    authorizationServers: ["https://auth.postgres.ai"],
    backendFor: (t) => { seen.push(t); return backend; },
    ...over,
  });
  return { handler, seen, calls };
}

const ACCEPT = "application/json, text/event-stream";

function post(body: unknown, token?: string, sid?: string): Request {
  const headers: Record<string, string> = { "content-type": "application/json", accept: ACCEPT, "mcp-protocol-version": "2025-06-18" };
  if (token) headers.authorization = `Bearer ${token}`;
  if (sid) headers["mcp-session-id"] = sid;
  return new Request(RESOURCE, { method: "POST", headers, body: JSON.stringify(body) });
}

const INIT = { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "test", version: "1" } } };

async function initSession(handler: ReturnType<typeof createMcpHttpHandler>, token = "good-token"): Promise<string> {
  const r = await handler.handle(post(INIT, token));
  expect(r.status).toBe(200);
  const sid = r.headers.get("mcp-session-id");
  expect(sid).toBeTruthy();
  await handler.handle(post({ jsonrpc: "2.0", method: "notifications/initialized" }, token, sid!));
  return sid!;
}

describe("Streamable HTTP MCP endpoint", () => {
  test("protected resource metadata (RFC 9728), both paths", async () => {
    const { handler } = httpHandler();
    expect(protectedResourceMetadataUrl(RESOURCE)).toBe("https://mcp.postgres.ai/.well-known/oauth-protected-resource/mcp");
    for (const p of ["/.well-known/oauth-protected-resource", "/.well-known/oauth-protected-resource/mcp"]) {
      const r = await handler.handle(new Request(`https://mcp.postgres.ai${p}`));
      expect(r.status).toBe(200);
      expect(await r.json()).toEqual({
        resource: RESOURCE,
        authorization_servers: ["https://auth.postgres.ai"],
        scopes_supported: ["dblab:read", "dblab:write"],
        bearer_methods_supported: ["header"],
        resource_name: "PostgresAI DBLab + Joe MCP",
      });
    }
  });

  test("401 without a token, with the resource_metadata challenge", async () => {
    const { handler, calls } = httpHandler();
    const r = await handler.handle(post(INIT));
    expect(r.status).toBe(401);
    expect(r.headers.get("www-authenticate")).toBe(
      'Bearer resource_metadata="https://mcp.postgres.ai/.well-known/oauth-protected-resource/mcp"',
    );
    expect(calls.length).toBe(0);
  });

  test("401 invalid_token for unknown, malformed, expired; verifier throw = reject", async () => {
    const { handler } = httpHandler();
    for (const tok of ["nope", "expired-token"]) {
      const r = await handler.handle(post(INIT, tok));
      expect(r.status).toBe(401);
      expect(r.headers.get("www-authenticate")).toContain('error="invalid_token"');
    }
    const bad = new Request(RESOURCE, { method: "POST", headers: { authorization: "Basic abc" }, body: "{}" });
    expect((await handler.handle(bad)).status).toBe(401);
    const throwing = httpHandler({ verifyToken: async () => { throw new Error("AS down"); } });
    expect((await throwing.handler.handle(post(INIT, "good-token"))).status).toBe(401);
  });

  test("403 insufficient_scope without the connect scope", async () => {
    const { handler } = httpHandler();
    const r = await handler.handle(post(INIT, "noscope-token"));
    expect(r.status).toBe(403);
    expect(r.headers.get("www-authenticate")).toContain('error="insufficient_scope"');
    expect(r.headers.get("www-authenticate")).toContain('scope="dblab:read"');
  });

  test("valid bearer: initialize → tools/list → tools/call (compact JSON, hosted ctx)", async () => {
    const { handler, seen } = httpHandler();
    const sid = await initSession(handler);
    expect(handler.sessionCount()).toBe(1);

    const list = await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", sid));
    expect(list.status).toBe(200);
    const lj = (await list.json()) as any;
    expect(lj.result.tools.map((t: any) => t.name)).toEqual(DBLAB_MCP_TOOLS.map((t) => t.name));

    const callR = await handler.handle(post({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "dblab_clone", arguments: { action: "list", project: "p" } } }, "good-token", sid));
    const cj = (await callR.json()) as any;
    expect(cj.result.isError).toBeUndefined();
    expect(JSON.parse(cj.result.content[0].text).clones[0].id).toBe("c1");
    expect(seen[0].subject).toBe("user-1");

    // hosted: local-only features refused
    const lo = await handler.handle(post({ jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "joe_exec", arguments: { dsn: "postgresql://x", sql: "select 1" } } }, "good-token", sid));
    expect(JSON.parse(((await lo.json()) as any).result.content[0].text).error).toBe("dsn is local only");
  });

  test("per-tool scope: read token can list, cannot create", async () => {
    const { handler, calls } = httpHandler();
    const sid = await initSession(handler, "read-token");
    const ok = (await (await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "dblab_clone", arguments: { action: "list", project: "p" } } }, "read-token", sid))).json()) as any;
    expect(JSON.parse(ok.result.content[0].text).ok).toBe(true);
    const before = calls.length;
    const no = (await (await handler.handle(post({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "dblab_clone", arguments: { action: "create", project: "p" } } }, "read-token", sid))).json()) as any;
    expect(no.result.isError).toBe(true);
    expect(JSON.parse(no.result.content[0].text).error).toContain("needs dblab:write");
    expect(calls.length).toBe(before);
  });

  test("sessions: required after init, bound to the subject, DELETE ends it", async () => {
    const { handler } = httpHandler();
    const noInit = await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token"));
    expect(noInit.status).toBe(400);
    const sid = await initSession(handler);
    const other = await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "read-token", sid));
    expect(other.status).toBe(404);
    const gone = await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", "no-such"));
    expect(gone.status).toBe(404);
    const del = await handler.handle(new Request(RESOURCE, { method: "DELETE", headers: { authorization: "Bearer good-token", "mcp-session-id": sid, "mcp-protocol-version": "2025-06-18" } }));
    expect(del.status).toBe(200);
    expect(handler.sessionCount()).toBe(0);
  });

  test("GET /mcp opens an SSE stream for the session; needs auth", async () => {
    const { handler } = httpHandler();
    const sid = await initSession(handler);
    expect((await handler.handle(new Request(RESOURCE, { headers: { accept: "text/event-stream" } }))).status).toBe(401);
    const r = await handler.handle(new Request(RESOURCE, { headers: { authorization: "Bearer good-token", accept: "text/event-stream", "mcp-session-id": sid, "mcp-protocol-version": "2025-06-18" } }));
    expect(r.status).toBe(200);
    expect(r.headers.get("content-type")).toContain("text/event-stream");
    await r.body?.cancel();
    await handler.close();
  });

  test("idle sessions expire", async () => {
    let t = 0;
    const { handler } = httpHandler({ now: () => t, sessionTtlMs: 1000 });
    const sid = await initSession(handler);
    t = 5000;
    const r = await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", sid));
    expect(r.status).toBe(404);
  });

  test("Mythos #3 & #4: platformTokenVerifier never caches transient errors or evicts valid tokens; global cap never evicts another subject", async () => {
    let failNext = true;
    const callsByToken = new Map<string, number>();
    const bump = (tok: string) => callsByToken.set(tok, (callsByToken.get(tok) ?? 0) + 1);
    const verifier = platformTokenVerifier({
      maxEntries: 2,
      check: async (tok) => {
        bump(tok);
        if (tok === "flaky") {
          if (failNext) {
            failNext = false;
            throw new Error("transient network error");
          }
          return { subject: "u-flaky" };
        }
        if (tok === "valid-1") return { subject: "u-1" };
        if (tok === "valid-2") return { subject: "u-2" };
        return null;
      },
    });
    // Transient error returns null once and is NOT cached, so retry succeeds immediately
    expect(await verifier("flaky")).toBeNull();
    expect(callsByToken.get("flaky")).toBe(1);
    expect((await verifier("flaky"))?.subject).toBe("u-flaky");
    expect(callsByToken.get("flaky")).toBe(2);

    // Fill validCache to maxEntries (2): valid-1 + valid-2 (evicting u-flaky)
    expect((await verifier("valid-1"))?.subject).toBe("u-1");
    expect((await verifier("valid-2"))?.subject).toBe("u-2");
    expect(callsByToken.get("valid-1")).toBe(1);
    expect(callsByToken.get("valid-2")).toBe(1);

    // Flood rejectedCache with 10 bogus tokens (well above maxEntries=2)
    for (let i = 0; i < 10; i++) expect(await verifier(`bogus-${i}`)).toBeNull();
    // Both valid tokens MUST still hit validCache with 0 extra check() calls
    expect((await verifier("valid-1"))?.subject).toBe("u-1");
    expect((await verifier("valid-2"))?.subject).toBe("u-2");
    expect(callsByToken.get("valid-1")).toBe(1);
    expect(callsByToken.get("valid-2")).toBe(1);

    // Most recent rejected token hits rejectedCache with 0 extra check() calls
    expect(callsByToken.get("bogus-9")).toBe(1);
    expect(await verifier("bogus-9")).toBeNull();
    expect(callsByToken.get("bogus-9")).toBe(1);

    // Global session cap (1) returns 429 to tenant 2 and preserves tenant 1's active session
    const { handler } = httpHandler({ maxSessions: 1, maxSessionsPerSubject: 2 });
    const s1 = await initSession(handler, "good-token");
    const denied = await handler.handle(
      post({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "t", version: "1" } } }, "read-token"),
    );
    expect(denied.status).toBe(429);
    const stillAlive = await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", s1));
    expect(stillAlive.status).toBe(200);
    await handler.close();
  });

  test("maxSessions cap rejects overflow with 429 and frees capacity on delete or idle sweep", async () => {
    expect(DEFAULT_MAX_SESSIONS).toBe(256);
    let t = 0;
    const { handler } = httpHandler({ now: () => t, sessionTtlMs: 1000, maxSessions: 2 });
    const s1 = await initSession(handler);
    const s2 = await initSession(handler);
    expect(handler.sessionCount()).toBe(2);

    const overflow = await handler.handle(post(INIT, "good-token"));
    expect(overflow.status).toBe(429);
    expect(overflow.headers.get("retry-after")).toBe("60");
    expect(handler.sessionCount()).toBe(2);

    // Deleting one session frees a slot.
    const del = await handler.handle(new Request(RESOURCE, { method: "DELETE", headers: { authorization: "Bearer good-token", "mcp-session-id": s1, "mcp-protocol-version": "2025-06-18" } }));
    expect(del.status).toBe(200);
    expect(handler.sessionCount()).toBe(1);
    const s3 = await initSession(handler);
    expect(s3).toBeTruthy();
    expect(handler.sessionCount()).toBe(2);

    // Advancing past sessionTtlMs sweeps idle sessions and accepts a new one.
    t = 5000;
    const s4 = await initSession(handler);
    expect(s4).toBeTruthy();
    expect(handler.sessionCount()).toBe(1);
    // Old sessions are gone.
    expect((await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", s2))).status).toBe(404);
    await handler.close();
  });

  test("M3: per-subject session cap evicts only that subject's oldest session so one tenant cannot 429 another", async () => {
    expect(DEFAULT_MAX_SESSIONS_PER_SUBJECT).toBe(8);
    let t = 0;
    const { handler } = httpHandler({ now: () => ++t, maxSessions: 4, maxSessionsPerSubject: 2 });
    const a1 = await initSession(handler, "good-token");
    const a2 = await initSession(handler, "good-token");
    const a3 = await initSession(handler, "good-token");
    const a4 = await initSession(handler, "good-token");
    // Tenant A (good-token) stays capped at 2 sessions even after 4 inits; oldest (a1, a2) evicted
    expect(handler.sessionCount()).toBe(2);
    expect((await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", a1))).status).toBe(404);
    expect((await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", a2))).status).toBe(404);
    expect((await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", a3))).status).toBe(200);
    expect((await handler.handle(post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, "good-token", a4))).status).toBe(200);

    // Tenant B (read-token) can still initialize sessions without getting 429'd by Tenant A
    const b1 = await initSession(handler, "read-token");
    const b2 = await initSession(handler, "read-token");
    expect(b1).toBeTruthy();
    expect(b2).toBeTruthy();
    expect(handler.sessionCount()).toBe(4);
    await handler.close();
  });

  test("origins: foreign Origin refused, allowed one gets CORS; OPTIONS preflight", async () => {
    const { handler } = httpHandler({ allowedOrigins: ["https://lovable.dev"] });
    const evil = new Request(RESOURCE, { method: "POST", headers: { origin: "https://evil.example", authorization: "Bearer good-token", "content-type": "application/json", accept: ACCEPT }, body: JSON.stringify(INIT) });
    expect((await handler.handle(evil)).status).toBe(403);
    const pre = await handler.handle(new Request(RESOURCE, { method: "OPTIONS", headers: { origin: "https://lovable.dev" } }));
    expect(pre.status).toBe(204);
    expect(pre.headers.get("access-control-allow-origin")).toBe("https://lovable.dev");
    const r = await handler.handle(new Request(RESOURCE, { method: "POST", headers: { origin: "https://lovable.dev", "content-type": "application/json", accept: ACCEPT, authorization: "Bearer good-token" }, body: JSON.stringify(INIT) }));
    expect(r.status).toBe(200);
    expect(r.headers.get("access-control-expose-headers")).toContain("mcp-session-id");
  });

  test("unknown path 404, wrong method 405", async () => {
    const { handler } = httpHandler();
    expect((await handler.handle(new Request("https://mcp.postgres.ai/other"))).status).toBe(404);
    expect((await handler.handle(new Request(RESOURCE, { method: "PUT", body: "x" }))).status).toBe(405);
  });

  test("over a real socket (node:http adapter) + M3 pre-auth 401 before body buffering & server limits", async () => {
    const { handler } = httpHandler();
    const server = await serveMcpHttp(handler, { host: "127.0.0.1", port: 0 });
    try {
      expect(server.maxConnections).toBe(DEFAULT_MAX_CONNECTIONS);
      expect(server.requestTimeout).toBe(DEFAULT_REQUEST_TIMEOUT_MS);
      const port = (server.address() as { port: number }).port;
      const url = `http://127.0.0.1:${port}/mcp`;
      const unauth = await fetch(url, { method: "POST", headers: { "content-type": "application/json", accept: ACCEPT }, body: JSON.stringify(INIT) });
      expect(unauth.status).toBe(401);
      expect(unauth.headers.get("www-authenticate")).toContain("resource_metadata=");

      // M3: unauthenticated POST with declared 5 MiB body must get 401 immediately BEFORE any body bytes are read/buffered
      const preAuthRaw = await new Promise<string>((resolveSock, rejectSock) => {
        const sock = net.createConnection({ host: "127.0.0.1", port }, () => {
          sock.write(
            `POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nContent-Type: application/json\r\nAccept: ${ACCEPT}\r\nContent-Length: ${5 * 1024 * 1024}\r\n\r\n`,
          );
        });
        let raw = "";
        sock.setEncoding("utf8");
        sock.on("data", (chunk) => {
          raw += chunk;
          if (raw.includes("\r\n\r\n")) {
            sock.destroy();
            resolveSock(raw);
          }
        });
        sock.on("error", rejectSock);
      });
      expect(preAuthRaw).toMatch(/^HTTP\/1\.1 401 /);
      expect(preAuthRaw.toLowerCase()).toContain("www-authenticate:");
      expect(preAuthRaw).toContain("resource_metadata=");

      // Well-formed bogus Bearer token with declared 5 MiB body and NO body bytes sent:
      // verifyPreAuth must return 401 immediately before reading the body.
      const bogusBearerRaw = await new Promise<string>((resolveSock, rejectSock) => {
        const sock = net.createConnection({ host: "127.0.0.1", port }, () => {
          sock.write(
            `POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nAuthorization: Bearer bogus-token\r\nContent-Type: application/json\r\nAccept: ${ACCEPT}\r\nContent-Length: ${5 * 1024 * 1024}\r\n\r\n`,
          );
        });
        let raw = "";
        sock.setEncoding("utf8");
        sock.on("data", (chunk) => {
          raw += chunk;
          if (raw.includes("\r\n\r\n")) {
            sock.destroy();
            resolveSock(raw);
          }
        });
        sock.on("error", rejectSock);
      });
      expect(bogusBearerRaw).toMatch(/^HTTP\/1\.1 401 /);
      expect(bogusBearerRaw.toLowerCase()).toContain("www-authenticate:");

      // Valid Bearer token with body > 4 MiB must return 413 Payload Too Large.
      const oversizeBody = "x".repeat(4 * 1024 * 1024 + 64);
      const tooLarge = await fetch(url, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          accept: ACCEPT,
          authorization: "Bearer good-token",
        },
        body: oversizeBody,
      });
      expect(tooLarge.status).toBe(413);

      const init = await fetch(url, { method: "POST", headers: { "content-type": "application/json", accept: ACCEPT, authorization: "Bearer good-token" }, body: JSON.stringify(INIT) });
      expect(init.status).toBe(200);
      const sid = init.headers.get("mcp-session-id")!;
      await init.text();
      const list = await fetch(url, { method: "POST", headers: { "content-type": "application/json", accept: ACCEPT, authorization: "Bearer good-token", "mcp-session-id": sid, "mcp-protocol-version": "2025-06-18" }, body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }) });
      expect(((await list.json()) as any).result.tools.length).toBe(18);
    } finally {
      await handler.close();
      await new Promise((r) => server.close(r));
    }
  });

  test("platformTokenVerifier: enforces LRU eviction order, TTL sweep, and negative cache without cache.clear() (M3)", async () => {
    const calls = new Map<string, number>();
    let totalCalls = 0;
    let t = 0;
    const v = platformTokenVerifier({
      check: async (tok) => {
        totalCalls++;
        calls.set(tok, (calls.get(tok) ?? 0) + 1);
        if (tok.startsWith("bad")) return null;
        if (tok === "transient") throw new Error("ECONNRESET");
        return { subject: `s-${tok}` };
      },
      cacheMs: 1000,
      maxEntries: 2,
      now: () => t,
    });

    // Valid token cached and grants both scopes
    expect(await v("t1")).toEqual({ subject: "s-t1", scopes: ["dblab:read", "dblab:write"], extra: { apiKey: "t1" } });
    await v("t1");
    expect(calls.get("t1")).toBe(1);

    // Fill validCache to maxEntries=2: [t1, t2], then touch t1 so t2 is LRU
    await v("t2");
    expect(calls.get("t2")).toBe(1);
    await v("t1"); // cache hit, moves t1 to MRU
    expect(calls.get("t1")).toBe(1);

    // Inserting t3 MUST evict t2 (LRU), keeping t1 and t3
    await v("t3");
    expect(calls.get("t3")).toBe(1);
    await v("t1");
    expect(calls.get("t1")).toBe(1); // still cached!
    await v("t3");
    expect(calls.get("t3")).toBe(1); // still cached!
    await v("t2");
    expect(calls.get("t2")).toBe(2); // was evicted, so check() ran again!

    // Explicit null rejection populates rejectedCache; transient throws do NOT
    expect(await v("bad-1")).toBeNull();
    expect(await v("bad-1")).toBeNull();
    expect(calls.get("bad-1")).toBe(1);
    expect(await v("transient")).toBeNull();
    expect(await v("transient")).toBeNull();
    expect(calls.get("transient")).toBe(2);

    // Advancing past TTL sweeps expired entries on next insert and forces re-check
    const beforeTtl = totalCalls;
    t = 2000;
    await v("t4");
    expect(totalCalls).toBe(beforeTtl + 1);
    await v("t2"); // expired, must re-check
    expect(calls.get("t2")).toBe(3);
  });

  test("createPlatformApiKeyChecker caches 401/403 in rejectedCache (1 Platform call for N bad tokens) and never caches 5xx/network errors", async () => {
    let platformCalls = 0;
    const verifier = platformTokenVerifier({
      check: createPlatformApiKeyChecker({
        verify: async (tok) => {
          platformCalls++;
          if (tok === "bad-401") throw new HttpStatusError("unauthorized", 401);
          if (tok === "bad-403") throw new HttpStatusError("forbidden", 403);
          if (tok === "srv-503") throw new HttpStatusError("unavailable", 503);
          if (tok === "net-err") throw new Error("ECONNREFUSED");
          return [{ project_id: 1 }];
        },
      }),
    });

    // 5 repeated calls with bad 401 token -> only 1 Platform call
    for (let i = 0; i < 5; i++) expect(await verifier("bad-401")).toBeNull();
    expect(platformCalls).toBe(1);

    // 5 repeated calls with bad 403 token -> only 1 additional Platform call
    for (let i = 0; i < 5; i++) expect(await verifier("bad-403")).toBeNull();
    expect(platformCalls).toBe(2);

    // 503 and network errors are NOT cached
    expect(await verifier("srv-503")).toBeNull();
    expect(await verifier("srv-503")).toBeNull();
    expect(platformCalls).toBe(4);
    expect(await verifier("net-err")).toBeNull();
    expect(await verifier("net-err")).toBeNull();
    expect(platformCalls).toBe(6);

    // Valid token succeeds and is cached
    const okInfo = await verifier("good-api-key");
    expect(okInfo?.subject).toMatch(/^pgai:[0-9a-f]{16}$/);
    expect(await verifier("good-api-key")).toEqual(okInfo);
    expect(platformCalls).toBe(7);

    // IPv6 host bracketing
    expect(formatHostForUrl("::1")).toBe("[::1]");
    expect(formatHostForUrl("[::1]")).toBe("[::1]");
    expect(formatHostForUrl("127.0.0.1")).toBe("127.0.0.1");
    expect(new URL(`http://${formatHostForUrl("::1")}:8787/mcp`).toString()).toBe("http://[::1]:8787/mcp");
  });
});

// ---------------------------------------------------------------------------
// Skill pack (A3)
// ---------------------------------------------------------------------------

const REPO = join(import.meta.dir, "..", "..");
const SKILLS = join(REPO, "skills");

function readSkill(name: string): { meta: Record<string, unknown>; body: string } {
  const text = readFileSync(join(SKILLS, name, "SKILL.md"), "utf8");
  const m = /^---\n([\s\S]*?)\n---\n([\s\S]*)$/.exec(text);
  if (!m) throw new Error(`${name}: no frontmatter`);
  return { meta: yaml.load(m[1]) as Record<string, unknown>, body: m[2] };
}

describe("skill pack", () => {
  test("both skills exist; frontmatter name = directory, description, license", () => {
    const dirs = readdirSync(SKILLS).filter((d) => d.startsWith("dblab-")).sort();
    expect(dirs).toEqual(["dblab-cloud-setup", "dblab-daily-agent"]);
    for (const d of dirs) {
      const { meta } = readSkill(d);
      expect(meta.name).toBe(d);
      expect(typeof meta.description).toBe("string");
      expect((meta.description as string).length).toBeGreaterThan(80);
      expect((meta.description as string).length).toBeLessThan(1024);
      expect(meta.description as string).toMatch(/Use when/);
      expect(meta.license).toBe("Apache-2.0");
    }
  });

  test("cloud setup: probe first, explicit yes, exit code 3 + Console URL, no billing on refusal, no secrets", () => {
    const { body } = readSkill("dblab-cloud-setup");
    expect(body).toContain("pgai dblab probe");
    expect(body).toContain("--json");
    expect(body).toMatch(/explicit yes/i);
    expect(body).toMatch(/Exit code 3/);
    expect(body).toContain("billing.url");
    expect(body).toMatch(/says no[\s\S]{0,80}stop/i);
    expect(body).toMatch(/do not deploy/i);
    expect(body).toMatch(/never echo a password/i);
    expect(body).toContain("PGPASSWORD");
    // the probe comes before the deploy
    expect(body.indexOf("pgai dblab probe")).toBeLessThan(body.indexOf("pgai dblab deploy 'postgresql"));
    // 2026-11-26 product sync decisions
    expect(body).toMatch(/ZFS-only/i);
    expect(body).toMatch(/LVM/i);
    expect(body).toMatch(/NVMe/i);
    expect(body).toMatch(/3-node cluster/i);
    expect(body).toMatch(/L2ARC.*SLOG.*optional/i);
    expect(body).toContain("drop_column");
    expect(body).toContain("--pii-isolated");
  });

  test("daily agent: migration loop order (diff BEFORE rewind), evidence bundle, supabase auth_as + inbox, guardrails", () => {
    const { body } = readSkill("dblab-daily-agent");
    const section = body.slice(body.indexOf("## Safe migration loop"));
    expect(section.length).toBeLessThan(body.length);
    const loop = ["dblab_checkpoint       action=create", "dblab_verify_migration", "rewind=false", "dblab_diff", "action=rewind"].map((s) => section.indexOf(s));
    expect(loop.every((i) => i >= 0)).toBe(true);
    expect([...loop].sort((a, b) => a - b)).toEqual(loop);
    for (const s of ["joe_optimize action=run", "concurrently_sql", "speedup_factor", "auth_as", "action=inbox", "jwt_claims"]) {
      expect(body).toContain(s);
    }
    expect(body).toMatch(/never point .*at prod/i);
    expect(body).toMatch(/create index concurrently/);
    // 2026-11-26 product sync decisions
    expect(body).toContain("--pii-isolated");
    expect(body).toContain("pii_isolated=true");
    expect(body).toContain("drop_column");
    expect(body).toContain("pgai dblab pull");
    expect(body).toContain("pgai dblab push");
    expect(body).toMatch(/ZFS-only/i);
    expect(body).toMatch(/3-node cluster/i);
  });

  test("mcp install --surface supports all|dblab|monitoring and rejects unknown surfaces", async () => {
    expect(normalizeMcpSurface("all")).toBe("all");
    expect(normalizeMcpSurface("dblab")).toBe("dblab");
    expect(normalizeMcpSurface("monitoring")).toBe("pgai");
    expect(normalizeMcpSurface("pgai")).toBe("pgai");
    expect(normalizeMcpSurface("bogus")).toBeNull();

    const cli = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
    const home = mkdtempSync(join(tmpdir(), "pgai-mcp-install-"));
    try {
      const runInstall = async (extra: string[]) => {
        const proc = Bun.spawn([process.execPath, cli, "mcp", "install", "cursor", ...extra], {
          env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: home },
          stdout: "pipe",
          stderr: "pipe",
          stdin: "ignore",
        });
        const [status, stdout, stderr] = await Promise.all([proc.exited, new Response(proc.stdout).text(), new Response(proc.stderr).text()]);
        return { status, stdout, stderr };
      };

      const dblab = await runInstall(["--surface", "dblab"]);
      expect(dblab.status).toBe(0);
      const cfg1 = JSON.parse(readFileSync(join(home, ".cursor", "mcp.json"), "utf8"));
      expect(cfg1.mcpServers.postgresai.args).toEqual(["-y", "pgai", "mcp", "start", "--surface", "dblab"]);

      const mon = await runInstall(["--surface", "monitoring"]);
      expect(mon.status).toBe(0);
      const cfg2 = JSON.parse(readFileSync(join(home, ".cursor", "mcp.json"), "utf8"));
      expect(cfg2.mcpServers.postgresai.args).toEqual(["-y", "pgai", "mcp", "start", "--surface", "pgai"]);

      const all = await runInstall(["--surface", "all"]);
      expect(all.status).toBe(0);
      const cfg3 = JSON.parse(readFileSync(join(home, ".cursor", "mcp.json"), "utf8"));
      expect(cfg3.mcpServers.postgresai.args).toEqual(["-y", "pgai", "mcp", "start", "--surface", "all"]);

      const bad = await runInstall(["--surface", "bogus"]);
      expect(bad.status).toBe(1);
      expect(bad.stderr).toContain("--surface must be one of");
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });

  test("SQL in skills is lowercase", () => {
    for (const d of ["dblab-cloud-setup", "dblab-daily-agent"]) {
      const { body } = readSkill(d);
      for (const block of body.match(/```sql\n([\s\S]*?)```/g) ?? []) {
        expect(block).not.toMatch(/\b(SELECT|CREATE|ALTER|INSERT|UPDATE|DELETE|FROM|WHERE)\b/);
      }
    }
  });

  test("marketplace lists the dblab plugin and its skills", () => {
    const m = JSON.parse(readFileSync(join(REPO, ".claude-plugin", "marketplace.json"), "utf8"));
    const p = m.plugins.find((x: any) => x.name === "dblab");
    expect(p.source).toBe("./plugins/dblab");
    for (const s of ["dblab-cloud-setup", "dblab-daily-agent"]) expect(existsSync(join(REPO, p.source, "skills", s, "SKILL.md"))).toBe(true);
    expect(m.plugins.find((x: any) => x.name === "pgai")).toBeTruthy();
  });
});

// ---------------------------------------------------------------------------
// Real Go Engine Wire Contract Fixtures (H1, H2, H4, M5)
// ---------------------------------------------------------------------------

describe("DBLab 5 real Go engine wire contract fixtures (MCP)", () => {
  test("H1: dblab_verify_migration NEVER drops Go MigrationVerdict fail/warn into safe", async () => {
    const goFail = {
      verdict: "fail",
      exit_code: 4,
      execution_time_ms: 920,
      succeeded: false,
      error: { statement_index: 0, sqlstate: "42P01", message: 'relation "missing" does not exist' },
      locks: [{ relation: "public.users", lock_mode: "AccessExclusiveLock", duration_ms: 900, max_duration_ms: 900 }],
      rewrites: [{ schema: "public", table: "users", old_relfilenode: 100, new_relfilenode: 200, size_bytes: 102400 }],
      hazards: [{ code: "LOCK_TIMEOUT", severity: "error", statement_index: 0, message: "lock exceeded threshold" }],
      invalid_constraints: [{ schema: "public", table: "users", constraint_name: "users_ck" }],
      summary: "Migration failed",
    };
    const goWarn = {
      verdict: "warn",
      exit_code: 0,
      execution_time_ms: 25,
      succeeded: true,
      locks: [],
      rewrites: [],
      hazards: [{ code: "INVALID_CONSTRAINT", severity: "warning", statement_index: 0, message: "constraint left NOT VALID" }],
      invalid_constraints: [{ schema: "public", table: "users", constraint_name: "users_ck" }],
      summary: "Migration succeeded with warnings",
    };
    const goPass = {
      verdict: "pass",
      exit_code: 0,
      execution_time_ms: 8,
      succeeded: true,
      locks: [{ relation: "public.users", lock_mode: "AccessExclusiveLock", duration_ms: 4, max_duration_ms: 4 }],
      rewrites: [],
      hazards: [],
      invalid_constraints: [],
      summary: "Migration passed",
    };

    const runWith = async (verdictPayload: unknown, sql = "select 1;") => {
      const { backend } = fakeBackend({
        engine: async (_i, _m, a, data) => {
          if (a === V5_ENGINE.checkpointCreate("c1")) return { name: (data as any).name, cloneId: "c1" };
          if (a === V5_ENGINE.migrationVerify("c1")) return verdictPayload;
          if (a.endsWith("/rewind")) return { cloneId: "c1", rewindDurationMs: 25 };
          return {};
        },
      });
      return body(await call({ backend }, "dblab_verify_migration", { project: "p", clone_id: "c1", sql }));
    };

    const failRes = await runWith(goFail);
    expect(failRes.verdict).toBe("dangerous");
    expect((failRes.observed as any).succeeded).toBe(false);
    expect((failRes.observed as any).exit_code).toBe(4);
    expect((failRes.observed as any).invalid_constraints).toHaveLength(1);
    expect(failRes.next).not.toBe("ship it");

    const warnRes = await runWith(goWarn);
    expect(warnRes.verdict).toBe("risky");

    const passRes = await runWith(goPass);
    expect(passRes.verdict).toBe("safe");
    expect(passRes.next).toBe("ship it");

    // Empty/unknown verdict fails closed (never silent safe)
    const unknownRes = await runWith({});
    expect(unknownRes.verdict).toBe("dangerous");
  });

  test("H2: dblab_diff sends exact Go DiffRequest and parses verbatim Go DiffResponse", async () => {
    const seen: unknown[] = [];
    const goDiffResp = {
      sourceCloneId: "c1",
      targetCloneId: "c2",
      generatedAt: "2026-11-26T10:00:00Z",
      hasSchemaChanges: true,
      hasBreakingPostgREST: true,
      schemaDiff: {
        schemas: [],
        tables: [
          {
            schema: "public",
            name: "users",
            change: "modified",
            columns: [{ name: "email", change: "dropped", source: { type: "text", notNull: true } }],
          },
        ],
        views: [],
        functions: [],
        enums: [],
      },
      migrationSQL: "ALTER TABLE public.users DROP COLUMN email;\n",
      postgrestWarnings: [
        { severity: "breaking", code: "COLUMN_DROPPED", object: "public.users.email", message: "Dropped column email" },
      ],
      dataDeltas: [
        { schema: "public", table: "users", sourceRows: 10, targetRows: 12, rowDelta: 2, sourceBytes: 8192, targetBytes: 16384, byteDelta: 8192, exact: true },
      ],
      summary: { tablesModified: 1, postgrestBreaking: 1, tablesWithDataDiff: 1, totalRowDelta: 2 },
    };
    const { backend } = fakeBackend({
      engine: async (_i, _m, _a, data) => {
        seen.push(data);
        return goDiffResp;
      },
    });

    const r = body(await call({ backend }, "dblab_diff", {
      project: "p",
      from: "branch:main",
      to: "savepoint:pre-mig",
      scope: "both",
      exposed_schemas: ["public", "api"],
    }));
    expect(seen[0]).toEqual({
      sourceBranch: "main",
      checkpointName: "pre-mig",
      includeData: true,
      includePostgREST: true,
      postgrestSchemas: ["public", "api"],
    });
    // Backward-compatible checkpoint:<name> selector works identically
    body(await call({ backend }, "dblab_diff", {
      project: "p",
      from: "branch:main",
      to: "checkpoint:pre-mig",
      scope: "schema",
    }));
    expect(seen[1]).toEqual({
      sourceBranch: "main",
      checkpointName: "pre-mig",
      includeData: false,
      includePostgREST: true,
      postgrestSchemas: ["public"],
    });
    expect(r.schema_changes).toBe(1);
    expect(r.migration_sql).toBe("ALTER TABLE public.users DROP COLUMN email;\n");
    expect((r.data as any[])[0]).toMatchObject({ schema: "public", table: "users", rowDelta: 2 });
    expect((r.postgrest as any).breaking).toBe(1);
    expect((r.postgrest as any).warnings[0]).toEqual({
      level: "breaking",
      code: "COLUMN_DROPPED",
      object: "public.users.email",
      message: "Dropped column email",
    });
  });

  test("H4: dblab_supabase auth_as sends camelCase AuthImpersonateRequest and parses Go AuthImpersonateResponse.token; stackSummary reads nested urls + anonKey", async () => {
    const seen: Array<{ method: string; path: string; data: unknown }> = [];
    const goStackStatus = {
      branchId: "pr-42",
      profile: "full",
      state: "running",
      perBranchMemoryMB: 250,
      sharedMemoryMB: 120,
      services: [],
      urls: {
        postgres: "postgres://u@127.0.0.1:6000/app",
        api: "http://127.0.0.1:54321",
        rest: "http://127.0.0.1:54321/rest/v1",
        auth: "http://127.0.0.1:54321/auth/v1",
        studio: "http://127.0.0.1:54323",
        mailpitUi: "http://127.0.0.1:54324",
        app: "http://127.0.0.1:4300",
      },
      anonKey: "eyJ-anon-key",
      networkIsolated: true,
      internalNetwork: "dblab-pii-pr-42",
      updatedAt: "2026-11-26T10:00:00Z",
    };
    const goAuthResp = {
      branchId: "pr-42",
      token: "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1LTEifQ.sig",
      role: "authenticated",
      sub: "u-1",
      email: "a@example.com",
      expiresAt: "2026-11-26T11:00:00Z",
      claims: { sub: "u-1", email: "a@example.com", role: "authenticated", app_metadata: { plan: "pro" } },
      rlsSessionSql: "set local role authenticated;\nset local request.jwt.claims = '{}';",
    };

    const { backend } = fakeBackend({
      engine: async (_i, method, path, data) => {
        seen.push({ method, path, data });
        if (path.endsWith("/auth-as")) return goAuthResp;
        return goStackStatus;
      },
    });

    const st = body(await call({ backend }, "dblab_supabase", { action: "status", project: "p", clone_id: "pr-42" }));
    expect(st.stack).toMatchObject({
      tier: "full",
      status: "running",
      api_url: "http://127.0.0.1:54321",
      rest_url: "http://127.0.0.1:54321/rest/v1",
      auth_url: "http://127.0.0.1:54321/auth/v1",
      studio_url: "http://127.0.0.1:54323",
      mailpit_url: "http://127.0.0.1:54324",
      app_url: "http://127.0.0.1:4300",
      anon_key: "eyJ-anon-key",
      pii_isolated: true,
      network_name: "dblab-pii-pr-42",
    });

    const auth = await call({ backend }, "dblab_supabase", {
      action: "auth_as",
      project: "p",
      clone_id: "pr-42",
      user_id: "u-1",
      email: "a@example.com",
      role: "authenticated",
      ttl_s: 1800,
      claims: { app_metadata: { plan: "pro" } },
    });
    expect(auth.isError).toBeUndefined();
    expect(seen[1]).toEqual({
      method: "post",
      path: "/supabase/branch/pr-42/auth-as",
      data: {
        userId: "u-1",
        email: "a@example.com",
        role: "authenticated",
        ttlSeconds: 1800,
        appMetadata: { plan: "pro" },
      },
    });
    const ab = body(auth);
    expect(ab.jwt).toBe("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1LTEifQ.sig");
    expect(ab.expires_at).toBe("2026-11-26T11:00:00Z");
    expect(ab.rls_session_sql).toContain("set local role authenticated;");
    expect((ab.headers as any).Authorization).toBe("Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1LTEifQ.sig");
  });

  test("H4: dblab_clone with parent_clone_id sends Go subcloneRequest and parses { subclones, warnings }", async () => {
    const seen: unknown[] = [];
    const goSubcloneResp = {
      subclones: [
        {
          name: "sub_worker_1",
          cloneId: "c1",
          templateDb: "app_template",
          createdAt: "2026-11-26T10:00:00Z",
          dsn: "postgres://dblab@127.0.0.1:6000/sub_worker_1",
          status: "ready",
        },
      ],
      warnings: ["Subclones share the parent buffer pool; use full clones for cold-cache Joe benchmarks."],
    };
    const { backend } = fakeBackend({
      engine: async (_i, method, path, data) => {
        seen.push({ method, path, data });
        return goSubcloneResp;
      },
    });

    const res = body(await call({ backend }, "dblab_clone", {
      action: "create",
      project: "p",
      parent_clone_id: "c1",
      clone_id: "sub_worker_1",
      template_db: "app_template",
    }));
    expect(seen[0]).toEqual({
      method: "post",
      path: "/clone/c1/subclones",
      data: { name: "sub_worker_1", templateDb: "app_template" },
    });
    expect(res.subclone).toBe(true);
    expect(res.clone).toMatchObject({
      id: "sub_worker_1",
      name: "sub_worker_1",
      status: "ready",
      dsn: "postgres://dblab@127.0.0.1:6000/sub_worker_1",
      template_db: "app_template",
      parent_clone_id: "c1",
    });
    expect((res.subclones as any[])).toHaveLength(1);
    expect((res.warnings as string[])[0]).toContain("Subclones share the parent buffer pool");
  });

  test("Round-2 NEW-H1/H2/M3: direct-engine backend enforces HTTPS, forwards clone_id + parses snake_case Joe plan, and splits DSN password for probe-source", async () => {
    const { createDirectEngineBackend } = await import("../lib/dblab-mcp");

    // NEW-M3: cleartext non-loopback HTTP is rejected by default
    expect(() =>
      createDirectEngineBackend({ engineUrl: "http://remote-dblab.example.com:2345", token: "tok" })
    ).toThrow(/clear text|https/i);

    const calls: Array<{ url: string; method: string; body: unknown; token: string | null }> = [];
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input);
      const method = String(init?.method ?? "GET").toUpperCase();
      const bodyObj = typeof init?.body === "string" ? JSON.parse(init.body) : undefined;
      const headersObj = (init?.headers ?? {}) as Record<string, string>;
      calls.push({ url, method, body: bodyObj, token: headersObj["Verification-Token"] ?? null });

      if (url.endsWith("/joe/explain")) {
        return new Response(
          JSON.stringify({
            session_id: "sess-1",
            clone_id: "c1",
            status: "ok",
            plan_text: "Seq Scan on users (actual time=0.05..0.12 rows=10 loops=1)",
            plan_json: [
              {
                Plan: { "Node Type": "Seq Scan", "Relation Name": "users", "Actual Total Time": 0.12, "Actual Rows": 10 },
                "Execution Time": 0.42,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.endsWith("/joe/exec")) {
        return new Response(
          JSON.stringify({ session_id: "sess-1", clone_id: "c1", status: "ok", command_tag: "CREATE INDEX", duration_ms: 1.5 }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.endsWith("/admin/probe-source")) {
        return new Response(
          JSON.stringify({
            detectedProvider: "rds",
            pgMajorVersion: 17,
            collationVersion: "2.39",
            resolvedImage: "postgresai/extended-postgres:17",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response("{}", { status: 200 });
    }) as typeof fetch;

    try {
      const direct = createDirectEngineBackend({ engineUrl: "http://127.0.0.1:2345", token: "secret-tok" });

      // NEW-H1: joe_explain forwards clone_id and extracts real plan_json + metrics
      const exp = body(
        await call({ backend: direct }, "joe_explain", {
          clone_id: "c1",
          query: "select * from users",
          cold_passes: 1,
          warm_passes: 1,
          include_plan: true,
        })
      );
      expect(exp.cold_ms).toBe(0.42);
      expect(exp.warm_ms).toBe(0.42);
      expect(exp.plan).toBeTruthy();
      expect((exp.outline as string[]).length).toBeGreaterThan(0);

      // NEW-H1: joe_exec forwards clone_id
      const ex = body(
        await call({ backend: direct }, "joe_exec", {
          clone_id: "c1",
          sql: "create index concurrently on users(id)",
        })
      );
      expect(ex.response).toBe("CREATE INDEX");

      // NEW-H2: dblab_probe strips password into { url, password } and maps ProposedConfig
      const pr = body(
        await call({ backend: direct }, "dblab_probe", {
          db_url: "postgresql://alice:s3cr3t%21@db.example.com:5432/app",
          inspect_locally: false,
        })
      );
      expect(pr.provider).toBe("rds");
      expect(pr.pg_major).toBe(17);
      expect(pr.glibc_version).toBe("2.39");
      expect(pr.reachable).toBe(true);

      const explainCalls = calls.filter((c) => c.url.endsWith("/joe/explain"));
      expect(explainCalls).toHaveLength(2);
      expect(explainCalls[0].body).toEqual({ query: "select * from users", clone_id: "c1" });
      expect(explainCalls[0].token).toBe("secret-tok");

      const execCall = calls.find((c) => c.url.endsWith("/joe/exec"));
      expect(execCall?.body).toEqual({ query: "create index concurrently on users(id)", clone_id: "c1" });

      const probeCall = calls.find((c) => c.url.endsWith("/admin/probe-source"));
      expect(probeCall?.body).toEqual({
        url: "postgresql://alice@db.example.com:5432/app",
        password: "s3cr3t!",
      });
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  test("DBLAB_MCP_TOOLS expose accurate MCP safety annotations and dblab_verify_migration handles 422 and 409 safely", async () => {
    const { DBLAB_MCP_TOOLS, createDirectEngineBackend, requiredScope } = await import("../lib/dblab-mcp");

    for (const tool of DBLAB_MCP_TOOLS) {
      expect(tool.annotations).toBeDefined();
      expect(typeof tool.annotations!.readOnlyHint).toBe("boolean");
      expect(typeof tool.annotations!.destructiveHint).toBe("boolean");
      expect(typeof tool.annotations!.idempotentHint).toBe("boolean");
      expect(tool.annotations!.openWorldHint).toBe(true);
      // Fable M2 invariant: any tool claiming readOnlyHint must require only dblab:read.
      if (tool.annotations!.readOnlyHint) {
        expect(requiredScope(tool.name, {})).toBe("dblab:read");
      }
    }
    const byName = Object.fromEntries(DBLAB_MCP_TOOLS.map((t) => [t.name, t.annotations!]));
    expect(byName.dblab_probe.readOnlyHint).toBe(true);
    expect(byName.dblab_diff.readOnlyHint).toBe(true);
    expect(byName.joe_explain.readOnlyHint).toBe(false);
    expect(byName.joe_exec.destructiveHint).toBe(true);
    expect(byName.dblab_verify_migration.destructiveHint).toBe(true);

    const origFetch = globalThis.fetch;
    let rewound = false;
    let deletedCp = false;
    let verifyMode: "422" | "409" | "500" = "422";
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/checkpoint")) {
        return new Response(JSON.stringify({ name: "pre-mig-1" }), { status: 200 });
      }
      if (url.endsWith("/verify-migration")) {
        if (verifyMode === "409") {
          return new Response(JSON.stringify({ code: "BAD_REQUEST", message: "verification already in progress" }), { status: 409 });
        }
        return new Response(
          JSON.stringify({
            ok: false,
            exitCode: 4,
            error: { code: "CHECK_FAILED", message: "migration failed" },
            data: {
              verdict: "fail",
              exit_code: 4,
              execution_time_ms: 15,
              succeeded: true,
              locks: [],
              rewrites: [],
              hazards: [{ code: "DATA_LOSS", severity: "error", statement_index: 0, message: "DELETE without WHERE" }],
              invalid_constraints: [],
              summary: "unsafe delete",
            },
          }),
          { status: 422 }
        );
      }
      if (url.endsWith("/rewind")) {
        rewound = true;
        return new Response(JSON.stringify({ rewound: true }), { status: 200 });
      }
      if (init?.method === "DELETE") {
        deletedCp = true;
        return new Response(JSON.stringify({ deleted: true }), { status: 200 });
      }
      if (url.endsWith("/branches")) {
        return new Response("SENSITIVE_RAW_UPSTREAM_BODY_" + "X".repeat(500), { status: 500 });
      }
      return new Response("not found", { status: 404 });
    }) as unknown as typeof fetch;

    try {
      const direct = createDirectEngineBackend({ engineUrl: "http://127.0.0.1:2345", token: "tok" });
      const res = await call({ backend: direct }, "dblab_verify_migration", {
        project: "p1",
        clone_id: "c1",
        sql: "delete from users;",
      });
      expect(res.isError).toBeUndefined();
      const b = body(res);
      expect(b.verdict).toBe("dangerous");
      expect(b.rewound).toBe(true);
      expect(rewound).toBe(true);
      expect((b.observed as Record<string, unknown>).verdict).toBe("dangerous");

      // Fable H1: HTTP 409 must NOT rewind underneath another active verification!
      rewound = false;
      deletedCp = false;
      verifyMode = "409";
      const res409 = await call({ backend: direct }, "dblab_verify_migration", {
        project: "p1",
        clone_id: "c1",
        sql: "select 1;",
      });
      expect(res409.isError).toBe(true);
      const b409 = body(res409);
      expect(b409.rewound).toBe(false);
      expect(rewound).toBe(false);
      expect(deletedCp).toBe(true);

      // Fable M1: direct-engine errors must NOT leak raw unbounded engine body in MCP reply.
      const res500 = await call({ backend: direct }, "dblab_branch", { action: "list", project: "p1" });
      expect(res500.isError).toBe(true);
      const b500 = body(res500);
      expect(b500.body).toBeUndefined();
      expect(b500.status).toBeUndefined();
      expect(String(b500.error).length).toBeLessThan(400);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  test("MEDIUM #9, #13, #8: clone/subclone read summaries strip raw connStr/passwords, dblab_supabase is destructive, and diagnostics are redacted", async () => {
    const byName = Object.fromEntries(DBLAB_MCP_TOOLS.map((t) => [t.name, t.annotations!]));
    expect(byName.dblab_supabase.destructiveHint).toBe(true);
    expect(byName.dblab_status.readOnlyHint).toBe(true);
    expect(byName.dblab_masking.readOnlyHint).toBe(true);

    // MEDIUM #9: clone list/status under dblab:read MUST NOT leak password from connStr
    const { backend } = fakeBackend({
      listClones: async () => ({
        clones: [
          {
            id: "c-secret",
            status: { code: "OK" },
            branch: "main",
            db: {
              connStr: "host=db.internal port=6000 user=dblab password=SUPER_SECRET_PW dbname=app",
              host: "db.internal",
              port: "6000",
              username: "dblab",
              password: "SUPER_SECRET_PW",
              dbName: "app",
            },
          },
        ],
      }),
      engine: async (_i, method, path) => {
        if (method === "get" && path === "/clone/c-secret/subclones") {
          return [
            {
              name: "sub1",
              cloneId: "c-secret",
              dsn: "postgres://dblab:SUB_SECRET_PW@db.internal:6000/sub1",
              status: "ready",
            },
          ];
        }
        return {};
      },
    });
    const listRes = body(await call({ backend, scopes: ["dblab:read"] }, "dblab_clone", { action: "list", project: "p1" }));
    expect(JSON.stringify(listRes)).not.toContain("SUPER_SECRET_PW");
    expect((listRes.clones as any[])[0]).toMatchObject({
      id: "c-secret",
      host: "db.internal",
      port: "6000",
      user: "dblab",
      dbname: "app",
      dsn: "host=db.internal port=6000 user=dblab dbname=app",
    });

    const subList = body(await call({ backend, scopes: ["dblab:read"] }, "dblab_subclone", { action: "list", project: "p1", clone_id: "c-secret" }));
    expect(JSON.stringify(subList)).not.toContain("SUB_SECRET_PW");
    expect((subList.subclones as any[])[0].dsn).toBe("postgres://dblab@db.internal:6000/sub1");

    // MEDIUM #8: direct engine backend scrubs Verification-Token & embedded passwords from error detail/hint
    const { createDirectEngineBackend } = await import("../lib/dblab-mcp");
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          message: "dial failed for postgresql://u:LEAKED_DB_PASS@db:5432/app",
          detail: "header tok-secret-9999 rejected",
          hint: "password=LEAKED_KW_PASS",
        }),
        { status: 500, headers: { "Content-Type": "application/json" } }
      )
    ) as unknown as typeof fetch;
    try {
      const direct = createDirectEngineBackend({ engineUrl: "http://127.0.0.1:2345", token: "tok-secret-9999" });
      const errRes = body(await call({ backend: direct }, "dblab_status", { action: "status", project: "p1" }));
      expect(errRes.ok).toBe(false);
      const errText = String(errRes.error);
      expect(errText).toContain("dial failed");
      expect(errText).toContain("***");
      expect(errText).not.toContain("LEAKED_DB_PASS");
      expect(errText).not.toContain("tok-secret-9999");
      expect(errText).not.toContain("LEAKED_KW_PASS");

      // Node reports a refused redirect as "fetch failed" with the reason in `cause`.
      globalThis.fetch = (async () => {
        throw Object.assign(new TypeError("fetch failed"), { cause: new Error("unexpected redirect") });
      }) as unknown as typeof fetch;
      const redirect = body(await call({ backend: direct }, "dblab_status", { action: "status", project: "p1" }));
      expect(String(redirect.error)).toContain("redirects are refused");
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  test("direct-engine backend: destroySnapshot sends raw ZFS path & rejects traversal, resetClone sends latest:true, probe skips max_disk_gib=0", async () => {
    const { createDirectEngineBackend } = await import("../lib/dblab-mcp");
    const calls: Array<{ url: string; method: string; body?: string }> = [];
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      calls.push({ url, method: init?.method ?? "GET", body: typeof init?.body === "string" ? init.body : undefined });
      return new Response(JSON.stringify({ reachable: true, supported: true, ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as unknown as typeof fetch;

    try {
      const direct = createDirectEngineBackend({ engineUrl: "http://127.0.0.1:2345", token: "tok" });

      // Blocker 1: ZFS snapshot ID with '/' and '@' must be sent UNENCODED
      await direct.destroySnapshot("direct", "dblab_pool/dataset_1@snap_1", false);
      expect(calls[0]).toEqual({
        url: "http://127.0.0.1:2345/snapshot/dblab_pool/dataset_1@snap_1",
        method: "DELETE",
        body: undefined,
      });

      await direct.destroySnapshot("direct", "dblab_pool/dataset_1@snap_2", true);
      expect(calls[1]).toEqual({
        url: "http://127.0.0.1:2345/snapshot/dblab_pool/dataset_1@snap_2?force=true",
        method: "DELETE",
        body: undefined,
      });

      // Traversal and invalid characters MUST be rejected before any fetch
      const beforeReject = calls.length;
      for (const badId of ["", "../admin", "pool/../x@s", "pool/./a@s", "pool//a@s", "pool/a?force=true", "pool/a#frag"]) {
        await expect(direct.destroySnapshot("direct", badId)).rejects.toThrow(/snapshotId/i);
      }
      expect(calls.length).toBe(beforeReject);

      // resetClone without snapshotId sends { latest: true }
      await direct.resetClone("direct", "c1");
      expect(calls[calls.length - 1]).toEqual({
        url: "http://127.0.0.1:2345/clone/c1/reset",
        method: "POST",
        body: JSON.stringify({ latest: true }),
      });

      // toolProbe with disk_gib > 0 works on direct backend where deployOptions returns max_disk_gib: 0
      const probed = body(await call({ backend: direct }, "dblab_probe", {
        db_url: "postgresql://u:p@db.example.com:5432/app",
        disk_gib: 100,
        inspect_locally: false,
      }));
      expect(probed.ok).toBe(true);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  test("Cloud Joe rejects clone-targeted explain and exec before making a Platform request", async () => {
    const backend = createPlatformBackend({ apiKey: "test-key", apiBaseUrl: "https://platform.example.com" });
    const originalFetch = globalThis.fetch;
    let requests = 0;
    globalThis.fetch = Object.assign(async () => {
      requests++;
      return new Response(null, { status: 500 });
    }, { preconnect: originalFetch.preconnect });
    try {
      const target = { project: "p1", clone_id: "c1" };
      const explain = body(await call({ backend }, "joe_explain", { ...target, query: "select 1" }));
      const exec = body(await call({ backend }, "joe_exec", { ...target, sql: "select 1" }));
      for (const result of [explain, exec]) {
        expect(result.ok).toBe(false);
        expect(result.error).toBe("clone_id requires direct DBLab Joe or a local clone DSN");
      }
      expect(requests).toBe(0);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  test("dblab_verify_migration preserves the recovery checkpoint on rewind error", async () => {
    const ops: string[] = [];
    const { backend } = fakeBackend({
      engine: async (_i, method, path) => {
        ops.push(`${method.toUpperCase()} ${path}`);
        if (path.endsWith("/checkpoint")) return { name: "pre-mig-1" };
        if (path.endsWith("/verify-migration")) return { verdict: "safe", succeeded: true, exit_code: 0 };
        if (path.endsWith("/rewind")) throw new Error("zfs rollback busy");
        if (method === "delete" && path.includes("/checkpoint/")) return { deleted: true };
        return {};
      },
    });
    const res = body(await call({ backend }, "dblab_verify_migration", {
      project: "p1",
      clone_id: "c1",
      sql: "select 1;",
    }));
    expect(res.ok).toBe(false);
    expect(String(res.error)).toContain("zfs rollback busy");
    expect(res.rewind_error).toBe("zfs rollback busy");
    expect(res.rewound).toBe(false);
    expect(res.checkpoint_id).toBe("pre-mig-1");
    expect(ops).not.toContain("DELETE /clone/c1/checkpoint/pre-mig-1");
  });

  // The sync route's real reply to an engine 4xx other than 400/401/404: check_dblab_http_reply
  // raises PT500 with the engine reply in `details`; PostgREST v9 answers HTTP 500 with hint and details only.
  const platformEngineError = (status: number, reason: string, message: string) =>
    new Response(JSON.stringify({
      hint: "",
      details: `Error in /clone/c1/verify-migration Full response: {"error": {}, "content": {"message": "${message}"}, "message": "${reason}", "status_code": ${status}}`,
    }), { status: 500, statusText: "Internal Server Error" });

  test("dblab_verify_migration on the Platform backend: a 409 (sync or job) never rewinds under the other run", async () => {
    const origFetch = globalThis.fetch;
    for (const shape of ["sync", "job"] as const) {
      const ops: string[] = [];
      globalThis.fetch = Object.assign(async (url: string | URL | Request, init?: RequestInit) => {
        if (String(url).endsWith("/rpc/dblab_call_result")) {
          const failed = { status: "failed", outcome: "error", error: "dblab engine returned 409: verification already in progress", failure_class: "engine_error_409" };
          return new Response(JSON.stringify(failed), { status: 200 });
        }
        const req = JSON.parse(String(init?.body));
        ops.push(`${req.method} ${req.action}`);
        if (String(req.action).endsWith("/verify-migration")) {
          return shape === "sync"
            ? platformEngineError(409, "Conflict", "verification already in progress")
            : new Response(JSON.stringify({ job_id: "j1", expires_in_s: 60 }), { status: 202 });
        }
        return new Response(JSON.stringify(String(req.action).endsWith("/checkpoint") ? { name: "pre-mig-1" } : {}), { status: 200 });
      }, { preconnect: origFetch.preconnect });
      try {
        const backend = { ...createPlatformBackend({ apiKey: "k", apiBaseUrl: "https://platform.example.com" }), resolveInstance: async () => "42" };
        const res = body(await call({ backend }, "dblab_verify_migration", { project: "p1", clone_id: "c1", sql: "select 1;" }));
        expect([shape, ops]).toEqual([shape, ["post /clone/c1/checkpoint", "post /clone/c1/verify-migration", "delete /clone/c1/checkpoint/pre-mig-1"]]);
        expect(res.rewound).toBe(false);
        expect(String(res.hint)).toContain("another migration verification");
      } finally {
        globalThis.fetch = origFetch;
      }
    }
  });

  test("dblab_verify_migration on the Platform backend: a 422 (sync or job) is a dangerous observed verdict, then a rewind", async () => {
    const origFetch = globalThis.fetch;
    for (const shape of ["sync", "job"] as const) {
      const ops: string[] = [];
      globalThis.fetch = Object.assign(async (url: string | URL | Request, init?: RequestInit) => {
        if (String(url).endsWith("/rpc/dblab_call_result")) {
          const failed = { status: "failed", outcome: "error", error: "dblab engine returned 422", failure_class: "engine_error_422" };
          return new Response(JSON.stringify(failed), { status: 200 });
        }
        const req = JSON.parse(String(init?.body));
        ops.push(`${req.method} ${req.action}`);
        if (String(req.action).endsWith("/verify-migration")) {
          return shape === "sync"
            ? platformEngineError(422, "Unprocessable Entity", "migration failed the check")
            : new Response(JSON.stringify({ job_id: "j1", expires_in_s: 60 }), { status: 202 });
        }
        return new Response(JSON.stringify(String(req.action).endsWith("/checkpoint") ? { name: "pre-mig-1" } : {}), { status: 200 });
      }, { preconnect: origFetch.preconnect });
      try {
        const backend = { ...createPlatformBackend({ apiKey: "k", apiBaseUrl: "https://platform.example.com" }), resolveInstance: async () => "42" };
        const res = body(await call({ backend }, "dblab_verify_migration", { project: "p1", clone_id: "c1", sql: "select 1;" }));
        expect([shape, res.ok, res.verdict]).toEqual([shape, true, "dangerous"]);
        expect((res.observed as any).verdict).toBe("dangerous");
        expect(res.rewound).toBe(true);
        expect(ops).toContain("post /clone/c1/checkpoint/pre-mig-1/rewind");
      } finally {
        globalThis.fetch = origFetch;
      }
    }
  });

  test("dblab_verify_migration: observer and rewind both fail; the reply names both errors and keeps the checkpoint", async () => {
    const { backend } = fakeBackend({
      engine: async (_i, _m, path) => {
        if (path.endsWith("/checkpoint")) return { name: "pre-mig-1" };
        if (path.endsWith("/rewind")) throw new Error("zfs rollback busy");
        throw new Error("observer crashed");
      },
    });
    const res = body(await call({ backend }, "dblab_verify_migration", { project: "p1", clone_id: "c1", sql: "select 1;" }));
    expect(res.ok).toBe(false);
    expect(res.error).toBe("migration observer failed: observer crashed; rewind failed: zfs rollback busy");
    expect(res.rewind_error).toBe("zfs rollback busy");
    expect(res.checkpoint_id).toBe("pre-mig-1");
  });

  test("dblab_verify_migration rewind=false with an observer error: no rewound claim, no safe verdict", async () => {
    const { backend } = fakeBackend({
      engine: async (_i, _m, path) => {
        if (path.endsWith("/checkpoint")) return { name: "pre-mig-1" };
        throw new Error("observer crashed");
      },
    });
    const res = body(await call({ backend }, "dblab_verify_migration", { project: "p1", clone_id: "c1", sql: "select 1;", rewind: false }));
    expect(res.ok).toBe(false);
    expect(String(res.hint)).not.toContain("the clone was rewound");
    expect(res.verdict).not.toBe("safe");
    expect(res.next).not.toBe("ship it");
    expect(res.checkpoint_id).toBe("pre-mig-1");
  });

  test("dblab_cdc approve_column forwards allow_unmasked exactly as given, next to rule", async () => {
    const bodies: unknown[] = [];
    const { backend } = fakeBackend({ engine: async (_i, _m, _p, data) => (bodies.push(data), {}) });
    for (const allow of [true, false, undefined]) {
      const args = { action: "approve_column", project: "p1", table: "public.users.email", rule: "hash", ...(allow === undefined ? {} : { allow_unmasked: allow }) };
      expect(body(await call({ backend }, "dblab_cdc", args)).ok).toBe(true);
    }
    expect(bodies).toEqual([
      { table: "public.users", column: "email", rule: "hash", allow_unmasked: true },
      { table: "public.users", column: "email", rule: "hash", allow_unmasked: false },
      { table: "public.users", column: "email", rule: "hash" },
    ]);
  });

  test("All 8 new DBLab v5 MCP tools + verify_migration mode=analyze + branch/clone protect dispatch exact engine routes", async () => {
    const seen: Array<{ method: string; path: string; data?: unknown }> = [];
    const { backend } = fakeBackend({
      engine: async (_i, method, path, data) => {
        seen.push({ method, path, data });
        if (path === "/api/v5/capabilities") return { apiVersion: "5", features: [] };
        if (path === "/status") return { status: { code: "OK" } };
        if (path === "/healthz") return { ok: true };
        if (path === "/verify-migration/analyze") return { verdict: "risky", hazards: [{ severity: "warning", message: "lock" }] };
        if (path.endsWith("/subclones") && method === "post") return { subclones: [{ name: "s1", cloneId: "c1", dsn: "postgres://u:pw@h:6000/s1" }] };
        if (path.startsWith("/cdc/")) return { running: true, state: "streaming" };
        if (path.startsWith("/masking/")) return { valid: true };
        if (path === "/pull/remotes" && method === "get") return [{ name: "cloud", url: "https://cloud.example.com" }];
        if (path === "/pull/remotes" && method === "post") return { name: "cloud", url: "https://cloud.example.com" };
        if (path === "/pull/manifest/main") return { branch: "main", guid: "123" };
        if (path === "/pull/sync" || path === "/pull/push") return { remote: "cloud", branch: "main", mode: "incremental" };
        if (path === "/pull/abort-receive") return { aborted: true };
        if (path === "/governance/policy") return { maxClonesPerAgent: 5 };
        if (path.startsWith("/governance/provenance/")) return { id: "pool@s1", stamped: true };
        if (path === "/governance/evaluate") return { allowed: true };
        if (path === "/joe/sessions" && method === "get") return [{ id: "js1", branch: "main" }];
        if (path === "/joe/sessions" && method === "post") return { id: "js2", branch: "feat" };
        if (path === "/joe/sessions/js2" && method === "get") return { id: "js2", branch: "feat" };
        if (path === "/joe/sessions/js2" && method === "patch") return { id: "js2", branch: "main" };
        if (path.startsWith("/joe/history")) return [{ command_id: "1", command: "plan", query: "select 1" }];
        if (path === "/joe/plan") return { session_id: "js2", plan: {} };
        if (path === "/joe/reset") return { reset: true };
        if (path === "/joe/format") return { text: "Seq Scan" };
        return { ok: true };
      },
    });

    expect(body(await call({ backend }, "dblab_status", { action: "capabilities", project: "p1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_status", { action: "status", project: "p1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_status", { action: "healthz", project: "p1" })).ok).toBe(true);

    expect(body(await call({ backend }, "dblab_snapshot", { action: "list", project: "p1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_snapshot", { action: "get", project: "p1", snapshot_id: "pool/main@s1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_snapshot", { action: "protect", project: "p1", snapshot_id: "pool/main@s1", protected: true })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_branch", { action: "protect", project: "p1", branch: "main", protected: true })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_clone", { action: "protect", project: "p1", clone_id: "c1", protected: true })).ok).toBe(true);

    const subCreate = body(await call({ backend }, "dblab_subclone", { action: "create", project: "p1", clone_id: "c1", name: "s1" }));
    expect(subCreate.ok).toBe(true);
    expect(JSON.stringify(subCreate)).not.toContain(":pw@");
    expect(body(await call({ backend }, "dblab_subclone", { action: "reset", project: "p1", clone_id: "c1", db: "s1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_subclone", { action: "delete", project: "p1", clone_id: "c1", db: "s1" })).ok).toBe(true);

    const analyze = body(await call({ backend, scopes: ["dblab:read"] }, "dblab_verify_migration", { project: "p1", mode: "analyze", sql: "create index i on t(a);" }));
    expect(analyze.ok).toBe(true);
    expect(analyze.mode).toBe("analyze");
    expect(analyze.verdict).toBe("risky");

    expect(body(await call({ backend }, "dblab_cdc", { action: "status", project: "p1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_cdc", {
      action: "check", project: "p1",
      source_dsn: "postgresql://u@src/db", target_dsn: "postgresql://u@dst/db",
      source_password_env: "DBLAB_CDC_SOURCE_PW", target_password_env: "DBLAB_CDC_TARGET_PW",
    })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_cdc", { action: "approve_column", project: "p1", table: "public.users.email", rule: "hash", resume: true })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_cdc", { action: "stop", project: "p1", drop_slot: true })).ok).toBe(true);

    expect(body(await call({ backend }, "dblab_masking", { action: "validate", project: "p1", config_yaml: "version: 1\n" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_masking", { action: "discover", project: "p1", schema: { tables: [] } })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_masking", { action: "subset_plan", project: "p1", config_yaml: "version: 1\n", schema: { tables: [] } })).ok).toBe(true);

    expect(body(await call({ backend }, "dblab_pull", { action: "remotes_list", project: "p1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_pull", { action: "remotes_add", project: "p1", name: "cloud", url: "https://cloud.example.com", token_env: "DBLAB_REMOTE_TOK" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_pull", { action: "remotes_remove", project: "p1", name: "cloud" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_pull", { action: "manifest", project: "p1", branch: "main" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_pull", { action: "sync", project: "p1", remote: "cloud", branch: "main", snapshot: "pool/main@s1", dry_run: true })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_pull", { action: "push", project: "p1", remote: "cloud", branch: "main", resume_token: "1-abc", dry_run: true })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_pull", { action: "abort_receive", project: "p1", target_dataset: "pool/branch/main" })).ok).toBe(true);

    expect(body(await call({ backend }, "dblab_governance", { action: "policy_get", project: "p1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_governance", { action: "policy_set", project: "p1", policy: { maxClonesPerAgent: 5 } })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_governance", { action: "provenance", project: "p1", snapshot_id: "pool/main@s1" })).ok).toBe(true);
    expect(body(await call({ backend }, "dblab_governance", { action: "evaluate", project: "p1", eval_action: "clone", snapshot_id: "pool/main@s1", agent: "claude" })).ok).toBe(true);

    expect(body(await call({ backend }, "joe_sessions", { action: "list", project: "p1" })).ok).toBe(true);
    expect(body(await call({ backend }, "joe_sessions", { action: "create", project: "p1", branch: "feat", name: "work" })).ok).toBe(true);
    expect(body(await call({ backend }, "joe_sessions", { action: "get", project: "p1", session_id: "js2" })).ok).toBe(true);
    expect(body(await call({ backend }, "joe_sessions", { action: "switch_branch", project: "p1", session_id: "js2", branch: "main" })).ok).toBe(true);
    expect(body(await call({ backend }, "joe_sessions", { action: "history", project: "p1", session_id: "js2", limit: 10 })).ok).toBe(true);
    expect(body(await call({ backend }, "joe_sessions", { action: "plan", project: "p1", session_id: "js2", query: "select 1", passes: 2 })).ok).toBe(true);
    expect(body(await call({ backend }, "joe_sessions", { action: "reset", project: "p1", session_id: "js2" })).ok).toBe(true);
    expect(body(await call({ backend }, "joe_sessions", { action: "format", project: "p1", plan: { Plan: {} } })).ok).toBe(true);
    expect(body(await call({ backend }, "joe_sessions", { action: "delete", project: "p1", session_id: "js2" })).ok).toBe(true);

    const routes = seen.map((s) => `${s.method.toUpperCase()} ${s.path}`);
    expect(routes).toContain("GET /api/v5/capabilities");
    expect(routes).toContain("GET /status");
    expect(routes).toContain("GET /healthz");
    expect(routes).toContain("PATCH /snapshot/pool/main@s1");
    expect(routes).toContain("PATCH /branch/main");
    expect(routes).toContain("PATCH /clone/c1");
    expect(routes).toContain("POST /verify-migration/analyze");
    expect(routes).toContain("POST /cdc/approve-column");
    expect(routes).toContain("POST /masking/validate");
    expect(routes).toContain("POST /masking/discover");
    expect(routes).toContain("POST /masking/subset-plan");
    expect(routes).toContain("GET /pull/remotes");
    expect(routes).toContain("POST /pull/remotes");
    expect(routes).toContain("DELETE /pull/remotes/cloud");
    expect(routes).toContain("GET /pull/manifest/main");
    expect(routes).toContain("PUT /governance/policy");
    expect(routes).toContain("GET /governance/provenance/pool/main@s1");
    expect(routes).toContain("POST /governance/evaluate");
    expect(routes).toContain("GET /joe/sessions/js2");
    expect(routes).toContain("PATCH /joe/sessions/js2");
    expect(routes).toContain("DELETE /joe/sessions/js2");
  });

  test("dblab_diff accepts savepoint_name and checkpoint_name compatibility alias", async () => {
    const seen: Record<string, unknown>[] = [];
    const { backend } = fakeBackend({
      async engine(_i, _m, path, reqBody) {
        if (path === "/diff") {
          seen.push(reqBody as Record<string, unknown>);
          return { summary: "ok", changes: [] };
        }
        return {};
      },
    });
    const r1 = body(await call({ backend }, "dblab_diff", { project: "p1", from: "c1", to: "c1", savepoint_name: "sp1" }));
    const r2 = body(await call({ backend }, "dblab_diff", { project: "p1", from: "c1", to: "c1", checkpoint_name: "sp2" }));
    expect(r1.ok).toBe(true);
    expect(r2.ok).toBe(true);
    expect(seen[0].checkpointName).toBe("sp1");
    expect(seen[1].checkpointName).toBe("sp2");
  });
});

describe("joe_explain surface unification & routing (pgai / dblab / all)", () => {
  const RICH_PLAN = [{
    Plan: {
      "Node Type": "Seq Scan",
      "Relation Name": "orders",
      "Startup Cost": 0,
      "Total Cost": 15,
      "Plan Rows": 20,
      "Plan Width": 8,
      "Actual Startup Time": 0.1,
      "Actual Total Time": 12,
      "Actual Rows": 20,
      "Actual Loops": 1,
      "Shared Hit Blocks": 100,
      "Shared Read Blocks": 50,
    },
    "Planning Time": 0.1,
    "Execution Time": 12,
  }];

  test("mergeJoeExplainForAll merges pgai and dblab joe_explain properties on --surface all", () => {
    const allTools = toolsForSurface("all");
    const explains = allTools.filter((t) => t.name === "joe_explain");
    expect(explains).toHaveLength(1);
    const schema = explains[0]!.inputSchema as {
      type: string;
      required: string[];
      additionalProperties: boolean;
      properties: Record<string, unknown>;
    };
    expect(schema.type).toBe("object");
    expect(schema.required).toEqual(["query"]);
    expect(schema.additionalProperties).toBe(false);
    for (const key of [
      "query", "project", "instance_id",
      // pgai surface args
      "org_id", "mode", "budget_seconds", "debug",
      // dblab surface args
      "clone_id", "dsn", "cold_passes", "warm_passes", "jwt_claims", "role", "include_plan",
    ]) {
      expect(schema.properties).toHaveProperty(key);
    }

    const pgaiProps = (toolsForSurface("pgai").find((t) => t.name === "joe_explain")!.inputSchema as { properties: Record<string, unknown> }).properties;
    expect(pgaiProps).toHaveProperty("mode");
    expect(pgaiProps).not.toHaveProperty("warm_passes");

    const dblabProps = (toolsForSurface("dblab").find((t) => t.name === "joe_explain")!.inputSchema as { properties: Record<string, unknown> }).properties;
    expect(dblabProps).toHaveProperty("warm_passes");
    expect(dblabProps).not.toHaveProperty("mode");
  });

  async function captureCallHandler(surface: "pgai" | "dblab" | "all", rootOpts?: { apiKey?: string }) {
    let callTool: ((req: any) => Promise<any>) | undefined;
    const register = spyOn(Server.prototype, "setRequestHandler").mockImplementation((schema, handler) => {
      if (Object.is(schema, CallToolRequestSchema)) callTool = handler as (req: any) => Promise<any>;
    });
    const connect = spyOn(Server.prototype, "connect").mockResolvedValue(undefined);
    await startMcpServer(rootOpts, { surface });
    expect(callTool).toBeDefined();
    return {
      callTool: callTool!,
      restore() {
        register.mockRestore();
        connect.mockRestore();
      },
    };
  }

  test("routes joe_explain across pgai, dblab, and all with org_id threading and mode='plan' guard", async () => {
    const origFetch = globalThis.fetch;
    const prevApiKey = process.env.PGAI_API_KEY;
    const prevEngineUrl = process.env.DBLAB_ENGINE_URL;
    delete process.env.PGAI_API_KEY;
    delete process.env.DBLAB_ENGINE_URL;
    const cfgSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: "per-org-key",
      baseUrl: "https://api.example.com",
      storageBaseUrl: null,
      orgId: 7,
      defaultProject: null,
      projectName: null,
    });
    const calls: Array<{ rpc: string; headers: Record<string, string>; body: Record<string, unknown> }> = [];
    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      const rpc = String(url).split("/rpc/")[1] ?? "";
      calls.push({
        rpc,
        headers: (init?.headers as Record<string, string>) ?? {},
        body: init?.body ? JSON.parse(String(init.body)) : {},
      });
      if (rpc === "projects_list") {
        return Response.json([{ project_id: 12, alias: "app", name: "App", joe_ready: true, tunnel: true, instance_id: 3, dblab_instance_id: 3 }]);
      }
      if (rpc === "joe_command_run") {
        return Response.json("4711");
      }
      if (rpc === "joe_command_output") {
        return Response.json({
          command_id: "4711",
          status: "ok",
          plan_execution_json: RICH_PLAN,
          plan_execution_text: "Seq Scan on orders",
          error: null,
        });
      }
      return new Response("not found", { status: 404 });
    }) as unknown as typeof fetch;

    try {
      // 1) --surface pgai routes joe_explain (mode='plan') to Cloud Joe + pgprism insights
      calls.length = 0;
      const pgaiSrv = await captureCallHandler("pgai", { apiKey: "pai_global_test" });
      try {
        const res = await pgaiSrv.callTool({
          params: { name: "joe_explain", arguments: { project: "app", query: "SELECT 1", mode: "plan", org_id: 23 } },
        });
        expect(res.isError).toBeUndefined();
        const parsed = JSON.parse(res.content[0].text);
        expect(parsed.command_id).toBe("4711");
        expect(parsed.insights).toBeDefined();
        expect(calls.find((c) => c.rpc === "joe_command_run")?.body.command).toBe("plan SELECT 1");
        for (const c of calls) expect(c.headers["x-pgai-org-id"]).toBe("23");
      } finally {
        pgaiSrv.restore();
      }

      // 2) --surface dblab routes joe_explain to DBLab passes and rejects mode='plan'
      calls.length = 0;
      const dblabSrv = await captureCallHandler("dblab", { apiKey: "per-org-key" });
      try {
        const okRes = await dblabSrv.callTool({
          params: { name: "joe_explain", arguments: { project: "app", query: "SELECT 1", cold_passes: 0, warm_passes: 1 } },
        });
        expect(okRes.isError).toBeUndefined();
        expect(JSON.parse(okRes.content[0].text).passes).toHaveLength(1);

        const before = calls.length;
        const badMode = await dblabSrv.callTool({
          params: { name: "joe_explain", arguments: { project: "app", query: "SELECT 1", mode: "plan" } },
        });
        expect(badMode.isError).toBe(true);
        expect(badMode.content[0].text).toContain("mode='plan'");
        expect(calls).toHaveLength(before);
      } finally {
        dblabSrv.restore();
      }

      // 3) --surface all: without DBLab-only args routes to Cloud Joe; with DBLab-only args validates org_id & mode='plan'
      const allSrv = await captureCallHandler("all", { apiKey: "pai_global_test" });
      try {
        calls.length = 0;
        const cloudRes = await allSrv.callTool({
          params: { name: "joe_explain", arguments: { project: "app", query: "SELECT 1", mode: "plan", org_id: 23 } },
        });
        expect(cloudRes.isError).toBeUndefined();
        expect(JSON.parse(cloudRes.content[0].text).insights).toBeDefined();
        expect(calls.find((c) => c.rpc === "joe_command_run")?.body.command).toBe("plan SELECT 1");

        // Missing org_id under global token + DBLab args fails closed before any fetch
        calls.length = 0;
        const missingOrg = await allSrv.callTool({
          params: { name: "joe_explain", arguments: { project: "app", query: "SELECT 1", warm_passes: 1 } },
        });
        expect(missingOrg.isError).toBe(true);
        expect(missingOrg.content[0].text).toContain("org_id is required");
        expect(calls).toHaveLength(0);

        // mode='plan' + DBLab-only args fails closed before any fetch
        const badMode = await allSrv.callTool({
          params: { name: "joe_explain", arguments: { project: "app", query: "SELECT 1", clone_id: "c1", mode: "plan", org_id: 23 } },
        });
        expect(badMode.isError).toBe(true);
        expect(badMode.content[0].text).toContain("mode='plan'");
        expect(calls).toHaveLength(0);

        // Valid DBLab-only args + org_id threads x-pgai-org-id through createPlatformBackend
        const dblabRes = await allSrv.callTool({
          params: { name: "joe_explain", arguments: { project: "app", query: "SELECT 1", cold_passes: 0, warm_passes: 1, org_id: 23 } },
        });
        expect(dblabRes.isError).toBeUndefined();
        expect(JSON.parse(dblabRes.content[0].text).passes).toHaveLength(1);
        expect(calls.length).toBeGreaterThanOrEqual(2);
        for (const c of calls) expect(c.headers["x-pgai-org-id"]).toBe("23");
      } finally {
        allSrv.restore();
      }
    } finally {
      cfgSpy.mockRestore();
      globalThis.fetch = origFetch;
      if (prevApiKey === undefined) delete process.env.PGAI_API_KEY;
      else process.env.PGAI_API_KEY = prevApiKey;
      if (prevEngineUrl === undefined) delete process.env.DBLAB_ENGINE_URL;
      else process.env.DBLAB_ENGINE_URL = prevEngineUrl;
    }
  });
});
