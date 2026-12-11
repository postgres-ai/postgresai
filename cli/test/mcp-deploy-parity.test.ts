/**
 * postgresai#597: deploy_monitoring's new arguments (supabase_project, name, reset_password,
 * Supabase without a URL), one result shape for its errors, and the list_reports /
 * update_action_item arguments the CLI has. Against a fake platform.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { GLOBAL_TOKEN_PREFIX } from "../lib/config";
import { handleToolCall, type McpToolResponse } from "../lib/mcp-server";

const KEY = `${GLOBAL_TOKEN_PREFIX}${"b".repeat(43)}`;
const ORG = 8059;
const REF = "abcdefghijklmnopqrst";

interface Seen { method: string; path: string; search: string; body: unknown; org: string | null }
let seen: Seen[];
let boxes: Record<string, unknown>[];
let projects: Record<string, unknown>;
let server: ReturnType<typeof Bun.serve>;

const project = (ref: string, name: string, extra: Record<string, unknown> = {}) => ({
  ref, name, region: "us-east-1", status: "active", postgres_version: "17.6.1.081", selectable: true, reason: null, monitored: null, ...extra,
});

beforeEach(() => {
  seen = [];
  boxes = [];
  projects = { connected: true, supabase_org_name: "Acme", synced: true, projects: [project(REF, "app"), project("zyxwvutsrqponmlkjihg", "old demo", { selectable: false, reason: "paused", status: "inactive" })] };
  server = Bun.serve({
    hostname: "127.0.0.1", port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const body = ["POST", "PATCH"].includes(req.method) ? await req.json().catch(() => null) : null;
      seen.push({ method: req.method, path: url.pathname, search: url.search, body, org: req.headers.get("x-pgai-org-id") });
      if (url.pathname.endsWith("/rpc/cloud_monitoring_list")) return Response.json(boxes);
      if (url.pathname.endsWith("/rpc/cloud_monitoring_supabase_projects")) return Response.json(projects);
      if (url.pathname.endsWith("/rpc/projects_list")) return Response.json([]);
      if (url.pathname.endsWith("/rpc/orgs_list")) return Response.json([]);
      if (url.pathname.endsWith("/rpc/issue_action_item_update")) return Response.json(null);
      if (req.method === "GET") return Response.json([]);
      if (req.method === "PATCH") return Response.json([{ id: "ai-1" }]);
      return new Response("not found", { status: 404 });
    },
  });
});
afterEach(() => server.stop(true));

const call = (name: string, args: Record<string, unknown> = {}): Promise<McpToolResponse> =>
  handleToolCall({ params: { name, arguments: { org_id: ORG, ...args } } }, { apiKey: KEY, apiBaseUrl: `http://127.0.0.1:${server.port}`, uiBaseUrl: "https://console.example" });
const json = (r: McpToolResponse) => JSON.parse(r.content[0].text);
const text = (r: McpToolResponse) => r.content[0].text;

describe("deploy_monitoring: a Supabase project without a URL (postgresai#597)", () => {
  test.each([[{ provider: "supabase" }], [{ provider: "Supabase" }]])("%p: the connected organization's projects to pick from, in tool words; nothing created", async (args) => {
    const r = await call("deploy_monitoring", args);
    expect(r.isError).toBe(false);
    expect(json(r)).toMatchObject({ status: "action_required", provider: "supabase", supabase_org: "Acme" });
    expect(json(r).projects.map((p: { name: string }) => p.name)).toEqual(["app", "old demo"]);
    expect(json(r).next).toBe("Ask the user which Supabase project to monitor, then call deploy_monitoring again with supabase_project set to the name or project ID (ref) of one of the projects listed");
    expect(seen.find((s) => s.path.endsWith("/rpc/cloud_monitoring_supabase_projects"))?.org).toBe(String(ORG));
    expect(seen.some((s) => /connect|quote/.test(s.path))).toBe(false);
  });

  test("supabase_project alone implies Supabase; an unknown one is refused with the list", async () => {
    const r = await call("deploy_monitoring", { supabase_project: "nope" });
    expect(json(r)).toMatchObject({ status: "action_required", provider: "supabase" });
    expect(json(r).next).toBe('No Supabase project "nope" in organization "Acme": call deploy_monitoring again with supabase_project set to the name or project ID (ref) of one of the projects listed');
    expect(json(r).projects).toHaveLength(2);
  });

  test("a project already monitored (picked by name, any case): its instance, no second box; name is passed and said to be ignored", async () => {
    projects = { ...projects, projects: [project(REF, "app", { selectable: false, reason: "monitored", monitored: { id: "i-1", name: "app-mon", status: "active" } })] };
    boxes = [{ id: "i-1", name: "app-mon", provider: "supabase", status: "active", dashboard_url: null, host_metrics: false }];
    const r = await call("deploy_monitoring", { supabase_project: "APP", name: "new-name" });
    expect(json(r)).toMatchObject({ status: "ready", id: "i-1", name: "app-mon" });
    expect(json(r).next).toContain("; name ignored: this database is already monitored as app-mon");
    expect(seen.some((s) => /supabase_connect|quote/.test(s.path))).toBe(false);
  });

  test("a deactivated instance is inactive, and an error result, as the CLI's exit 1", async () => {
    projects = { ...projects, projects: [project(REF, "app", { selectable: false, reason: "monitored", monitored: { id: "i-1", name: "app", status: "deactivated" } })] };
    boxes = [{ id: "i-1", name: "app", provider: "supabase", status: "deactivated", dashboard_url: null, host_metrics: false }];
    const r = await call("deploy_monitoring", { supabase_project: REF });
    expect(json(r).status).toBe("inactive");
    expect(r.isError).toBe(true);
  });

  test("supabase_project and a URL of another project: refused, in argument words", async () => {
    const r = await call("deploy_monitoring", { supabase_project: "old demo", database_url: `postgresql://postgres@db.${REF}.supabase.co:5432/postgres` });
    expect(json(r).next).toBe("supabase_project is old demo, but the database URL is for app: pass only one of them");
  });

  // REV !674: a reset breaks whatever else logs in as postgres_ai_mon, so it waits for the user's yes, as a delete does.
  test("reset_password without confirm_reset_password: action_required, nothing contacted; yes alone is not that consent", async () => {
    const next = "reset_password gives postgres_ai_mon a new password: anything else that logs in as postgres_ai_mon (a self-hosted monitoring stack, other tools) stops working until it gets the new one. Ask the user; once they agree, call again with reset_password: true and confirm_reset_password: true (yes: true still only accepts the price)";
    for (const more of [{}, { yes: true }, { confirm_reset_password: false }]) {
      const r = await call("deploy_monitoring", { database_url: "postgresql://u:p@db.example.com:5432/app?sslmode=require", reset_password: true, ...more });
      expect(r.isError).toBe(false);
      expect(json(r)).toEqual({ status: "action_required", next });
    }
    expect(seen).toEqual([]);
    expect(json(await call("deploy_monitoring", { database_url: "postgresql://u:p@db.example.com:5432/app", reset_password: true, confirm_reset_password: "yes" })))
      .toEqual({ status: "failed", next: "confirm_reset_password must be a boolean (true or false)" });
  });

  test("with confirm_reset_password the call goes on to the deploy (the price comes first: see connect.test); Supabase URL and custom role are not asked", async () => {
    const gate = "reset_password gives postgres_ai_mon a new password";
    const on = await call("deploy_monitoring", { database_url: "postgresql://u:p@db.example.com:5432/app?sslmode=require", reset_password: true, confirm_reset_password: true });
    expect(text(on)).not.toContain(gate);
    expect(seen.some((s) => s.path.endsWith("/rpc/cloud_monitoring_list"))).toBe(true);
    const sb = await call("deploy_monitoring", { database_url: `postgresql://postgres@db.${REF}.supabase.co:5432/postgres`, reset_password: true });
    expect(json(sb).next).toBe("reset_password does not apply to Supabase: PostgresAI creates postgres_ai_mon through the Supabase Management API");
    seen = [];
    const custom = await call("deploy_monitoring", { database_url: "postgresql://u:p@db.example.com:5432/app?sslmode=require", reset_password: true, monitoring_user: "my_mon" });
    expect(json(custom)).toEqual({ status: "action_required", provider: "self-managed", name: "db.example.com/app",
      next: "reset_password does not apply to a custom monitoring_user: PostgresAI keeps no password for my_mon; pass its URL (with its password) as database_url" });
    // Refused before anything: no list, no delete advice.
    expect(seen).toEqual([]);
  });

  test("reset_password does not apply to Supabase (said in argument words); a string is refused", async () => {
    expect(json(await call("deploy_monitoring", { supabase_project: "app", reset_password: true })).next)
      .toBe("reset_password does not apply to Supabase: PostgresAI creates postgres_ai_mon through the Supabase Management API");
    expect(json(await call("deploy_monitoring", { supabase_project: "app", reset_password: "yes" }))).toEqual({ status: "failed", next: "reset_password must be a boolean (true or false)" });
  });
});

describe("deploy_monitoring: errors as JSON results, in argument words", () => {
  test.each([
    [{}, 'Pass database_url: postgresql://user:password@host:5432/dbname (a Supabase project\'s URL needs no password: postgresql://postgres@db.<project-ref>.supabase.co:5432/postgres); or, for a Supabase project, provider: "supabase" (lists the projects) or supabase_project'],
    [{ database_url: "mysql://x@y/z" }, "database_url must be postgresql://user:password@host:5432/dbname (a Supabase project's URL needs no password: postgresql://postgres@db.<project-ref>.supabase.co:5432/postgres)"],
    [{ database_url: "postgresql://u:p@db.example.com:5432/app?sslmode=require", provider: "oracle" }, "provider must be one of: generic, clickhouse, rds, supabase, self-managed"],
    [{ database_url: "postgresql://u:p@db.example.com:5432/app?sslmode=require", vcpus: 0 }, "vcpus must be a whole number from 1 to 1024 (the database server's vCPUs)"],
    [{ database_url: "postgresql://u:p@db.example.com:5432/app?sslmode=require", plan: "huge" }, "plan must be starter, growth, or scale"],
    [{ supabase_project: "  " }, "supabase_project must be a project's name or project ID (ref), from the projects a previous result listed"],
  ])("%p", async (args, next) => {
    const r = await call("deploy_monitoring", args);
    expect(r.isError).toBe(true);
    expect(json(r).status).toBe("failed");
    expect(json(r).next).toStartWith(next.split(":")[0]);
    expect(json(r).next).toBe(next);
    expect(text(r)).not.toMatch(/\s--[a-z]/);
  });

  test("a global token without org_id: the same JSON shape", async () => {
    const r = await handleToolCall({ params: { name: "deploy_monitoring", arguments: { provider: "supabase" } } },
      { apiKey: KEY, apiBaseUrl: `http://127.0.0.1:${server.port}`, uiBaseUrl: "https://console.example" });
    expect(r.isError).toBe(true);
    expect(json(r).status).toBe("failed");
    expect(json(r).next).toContain("orgs_list");
    expect(json(r).next).not.toContain("pgai orgs");
  });
});

describe("list_reports: the CLI's kind, limit and --all / --before rules", () => {
  const reportsCall = () => seen.find((s) => s.method === "GET");
  test("kind filters; limit is kept within 1..100 as the CLI does", async () => {
    expect((await call("list_reports", { kind: "health", limit: 500 })).isError).toBeFalsy();
    expect(reportsCall()!.search).toContain("kind=eq.health");
    expect(reportsCall()!.search).toContain("limit=100");
    seen = [];
    await call("list_reports", { kind: "checkup", limit: 0 });
    expect(reportsCall()!.search).toContain("kind=eq.checkup");
    expect(reportsCall()!.search).toContain("limit=1");
  });

  test("a bad kind, and all with before_date: refused, nothing fetched", async () => {
    const bad = await call("list_reports", { kind: "weekly" });
    expect(bad.isError).toBe(true);
    expect(text(bad)).toBe("kind must be 'checkup' (checkup reports) or 'health' (Database health collections)");
    const both = await call("list_reports", { all: true, before_date: "2026-12-01" });
    expect(both.isError).toBe(true);
    expect(text(both)).toBe("all and before_date cannot be used together");
    expect(reportsCall()).toBeUndefined();
  });
});

describe("update_action_item: sql_action, configs, clear_configs; is_done a real boolean", () => {
  const AI = "3f1c2b7e-8a4d-4e5f-9b6a-1c2d3e4f5a6b";
  const patch = () => seen.find((s) => s.path.endsWith("/rpc/issue_action_item_update"))?.body as Record<string, unknown> | undefined;
  test("sql_action and configs are sent; clear_configs sends none; an empty sql_action clears it", async () => {
    const r = await call("update_action_item", { action_item_id: AI, sql_action: "drop index concurrently i;", configs: [{ parameter: "work_mem", value: "64MB" }] });
    expect(r.isError).toBeFalsy();
    expect(patch()).toMatchObject({ sql_action: "drop index concurrently i;", configs: [{ parameter: "work_mem", value: "64MB" }] });
    seen = [];
    await call("update_action_item", { action_item_id: AI, clear_configs: true, sql_action: "" });
    expect(patch()).toMatchObject({ sql_action: "", configs: [] });
  });

  test.each([
    [{ is_done: "false" }, "is_done must be a boolean (true or false)"],
    [{ clear_configs: "true" }, "clear_configs must be a boolean (true or false)"],
    [{ configs: [{ parameter: "work_mem" }] }, "configs must be an array of { parameter, value } strings"],
    [{ configs: [{ parameter: "work_mem", value: "1" }], clear_configs: true }, "Pass configs or clear_configs: true, not both"],
  ])("%p: refused, nothing sent", async (args, message) => {
    const r = await call("update_action_item", { action_item_id: AI, ...args });
    expect(r.isError).toBe(true);
    expect(text(r)).toBe(message);
    expect(patch()).toBeUndefined();
  });
});
