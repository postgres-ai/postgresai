/**
 * postgresai#597: the MCP tools that do what `pgai mon instances ...`, `pgai projects` and
 * `pgai billing status` do, against a fake platform. Same JSON as the CLI, errors as
 * `{ status: "failed", next }`, the org from org_id on every request, and no `pgai` command in
 * an agent's next.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { GLOBAL_TOKEN_PREFIX } from "../lib/config";
import { handleToolCall, type McpToolResponse } from "../lib/mcp-server";

const KEY = `${GLOBAL_TOKEN_PREFIX}${"a".repeat(43)}`;
const ORG = 8059;

interface Platform {
  rows: Record<string, unknown>[];
  calls: { fn: string; body: Record<string, unknown>; org: string | null }[];
  setVcpus?: (body: Record<string, unknown>) => Response;
  options?: Record<string, unknown>;
  listStatus?: number;
}

let platform: Platform;
let server: ReturnType<typeof Bun.serve>;

const row = (id: string, name: string, status: string, extra: Record<string, unknown> = {}) =>
  ({ id, name, provider: "supabase", status, dashboard_url: null, host_metrics: false, cluster: `db.${id}.supabase.co:5432`, privatelink: null, ...extra });

beforeEach(() => {
  platform = { rows: [], calls: [] };
  server = Bun.serve({
    hostname: "127.0.0.1", port: 0,
    async fetch(req) {
      const fn = new URL(req.url).pathname.split("/rpc/")[1] ?? new URL(req.url).pathname;
      const body = req.method === "POST" ? ((await req.json().catch(() => ({}))) as Record<string, unknown>) : {};
      platform.calls.push({ fn, body, org: req.headers.get("x-pgai-org-id") });
      if (fn === "cloud_monitoring_list") {
        if (platform.listStatus) return Response.json({ message: "an organization key cannot list instances" }, { status: platform.listStatus });
        return Response.json(platform.rows);
      }
      if (fn === "projects_list") return Response.json([{ project_id: 7, alias: "app-db", name: "app db", monitoring_instance_ids: ["i-1"] }]);
      if (fn === "cloud_monitoring_disconnect") return Response.json({ billing: { subscription: "active", quantity: 1 } });
      if (fn === "cloud_monitoring_set_vcpus") return platform.setVcpus?.(body) ?? Response.json({ vcpus: body.vcpus, previous_vcpus: null, changed: true, aas_status: "ok" });
      if (fn === "dblab_cloud_deploy_options") return Response.json(platform.options ?? { org_alias: "acme", has_payment_method: true });
      return new Response("not found", { status: 404 });
    },
  });
});

afterEach(() => server.stop(true));

const call = (name: string, args: Record<string, unknown> = {}): Promise<McpToolResponse> =>
  handleToolCall({ params: { name, arguments: { org_id: ORG, ...args } } }, { apiKey: KEY, apiBaseUrl: `http://127.0.0.1:${server.port}`, uiBaseUrl: "https://console.example" });
const json = (r: McpToolResponse) => JSON.parse(r.content[0].text);
/** An agent's next never names a command it cannot run (postgresai#597). */
const noCliWords = (r: McpToolResponse) => expect(r.content[0].text).not.toMatch(/\bpgai (mon|deploy|instances|auth|orgs)\b|\s--[a-z]/);

describe("list_monitoring_instances / monitoring_instance_status", () => {
  test("the list in deploy's words; status by id and by name needs no database credentials; next names a tool", async () => {
    platform.rows = [row("i-1", "app", "launch_requested"), row("i-2", "old", "active", { dashboard_url: "https://box.example/d" })];
    const list = await call("list_monitoring_instances");
    expect(list.isError).toBe(false);
    expect(json(list).map((r: { id: string; status: string }) => [r.id, r.status])).toEqual([["i-1", "in_progress"], ["i-2", "ready"]]);

    for (const ref of ["i-1", "app"]) {
      const r = await call("monitoring_instance_status", { id_or_name: ref });
      expect(r.isError).toBe(false);
      expect(json(r)).toMatchObject({ status: "in_progress", id: "i-1", name: "app", next: 'Call monitoring_instance_status with id_or_name "i-1" and wait_seconds: 50 until it is ready' });
      noCliWords(r);
    }
    // Every request carried the org the agent named (orgs_list, for the console links' alias, is org-agnostic).
    expect(platform.calls.filter((c) => c.fn !== "orgs_list").every((c) => c.org === String(ORG))).toBe(true);
  });

  test("wait_seconds follows an instance until it is ready, within the time given", async () => {
    platform.rows = [row("i-1", "app", "launch_requested")];
    setTimeout(() => { platform.rows = [row("i-1", "app", "active", { dashboard_url: "https://box.example/d" })]; }, 300);
    const started = Date.now();
    const r = await call("monitoring_instance_status", { id_or_name: "i-1", wait_seconds: 6 });
    expect(json(r).status).toBe("ready");
    expect(Date.now() - started).toBeLessThan(7_000);
  }, 15_000);

  test("a failed instance is an error result whose next is the delete tool, then deploy again", async () => {
    platform.rows = [row("i-1", "app", "failed")];
    const r = await call("monitoring_instance_status", { id_or_name: "i-1" });
    expect(r.isError).toBe(true);
    expect(json(r).next).toBe('Call delete_monitoring_instance with id_or_name "i-1" (it stops monitoring: ask the user first), then call deploy_monitoring again');
  });

  test.each([
    [{ wait_seconds: -1 }, "wait_seconds must be a whole number from 0 to 50"],
    [{ wait_seconds: 51 }, "wait_seconds must be a whole number from 0 to 50"],
    [{ wait_seconds: 1.5 }, "wait_seconds must be a whole number from 0 to 50"],
    [{ wait_seconds: "10" }, "wait_seconds must be a whole number from 0 to 50"],
    [{ id_or_name: "" }, "id_or_name must be a non-empty string"],
    [{ id_or_name: "nope" }, "No instance nope. See: list_monitoring_instances"],
  ])("bad arguments (%p): JSON failed naming the argument, nothing waited for", async (args, next) => {
    platform.rows = [row("i-1", "app", "active")];
    const r = await call("monitoring_instance_status", { id_or_name: "i-1", ...args });
    expect(r.isError).toBe(true);
    expect(json(r).status).toBe("failed");
    expect(json(r).next).toStartWith(next);
  });

  test("a name two instances share: refused with their ids and the list tool", async () => {
    platform.rows = [row("i-1", "app", "active"), row("i-2", "app", "active")];
    expect(json(await call("monitoring_instance_status", { id_or_name: "app" })).next)
      .toBe("More than one instance is named app (ids i-1, i-2): use the id. See: list_monitoring_instances");
  });
});

describe("delete_monitoring_instance", () => {
  test("without yes: action_required, nothing deleted; with yes: true, deleting with billing and how to follow it", async () => {
    platform.rows = [row("i-1", "app", "active")];
    for (const yes of [undefined, false]) {
      const r = await call("delete_monitoring_instance", { id_or_name: "app", ...(yes === undefined ? {} : { yes }) });
      expect(r.isError).toBe(false);
      expect(json(r)).toMatchObject({ status: "action_required", id: "i-1" });
      expect(json(r).next).toContain('delete_monitoring_instance with id_or_name "i-1" and yes: true');
    }
    expect(platform.calls.some((c) => c.fn === "cloud_monitoring_disconnect")).toBe(false);

    const r = await call("delete_monitoring_instance", { id_or_name: "app", yes: true });
    expect(json(r)).toEqual({ status: "deleting", provider: "supabase", name: "app", id: "i-1", billing: "1 database cluster left on the subscription",
      next: 'Before deploying this database again, call monitoring_instance_status with id_or_name "i-1" until it says deleted or that there is no such instance' });
    expect(platform.calls.filter((c) => c.fn === "cloud_monitoring_disconnect").map((c) => [c.body, c.org])).toEqual([[{ instance_id: "i-1" }, String(ORG)]]);
  });

  test("yes as a string is refused, never taken as consent", async () => {
    platform.rows = [row("i-1", "app", "active")];
    const r = await call("delete_monitoring_instance", { id_or_name: "i-1", yes: "true" });
    expect(json(r)).toEqual({ status: "failed", next: "yes must be a boolean (true or false)" });
    expect(platform.calls.some((c) => c.fn === "cloud_monitoring_disconnect")).toBe(false);
  });

  test("an instance already being deleted (by id) or gone: failed, saying so; nothing sent", async () => {
    platform.rows = [row("i-1", "app", "deleting"), row("i-2", "old", "deleted")];
    expect(json(await call("delete_monitoring_instance", { id_or_name: "i-1", yes: true }))).toEqual({ status: "failed", next: "app is being deleted: nothing to delete" });
    expect(json(await call("delete_monitoring_instance", { id_or_name: "i-2", yes: true }))).toEqual({ status: "failed", next: "old was deleted: nothing to delete" });
    expect(platform.calls.some((c) => c.fn === "cloud_monitoring_disconnect")).toBe(false);
  });
});

describe("set_monitoring_instance", () => {
  test("sets the vCPUs; the same number again changes nothing", async () => {
    platform.rows = [row("i-1", "app", "active")];
    expect(json(await call("set_monitoring_instance", { id_or_name: "app", vcpus: 2 }))).toMatchObject({ status: "ready", id: "i-1", vcpus: 2, previous_vcpus: null, changed: true });
    platform.setVcpus = () => Response.json({ vcpus: 2, previous_vcpus: 2, changed: false });
    expect(json(await call("set_monitoring_instance", { id_or_name: "app", vcpus: 2 }))).toMatchObject({ changed: false, next: "app already has 2 vCPUs: nothing changed" });
  });

  test.each([0, 1025, 2.5, "2"])("vcpus %p: failed, in the argument's name, nothing sent", async (vcpus) => {
    platform.rows = [row("i-1", "app", "active")];
    const r = await call("set_monitoring_instance", { id_or_name: "app", vcpus });
    expect(json(r)).toEqual({ status: "failed", next: "vcpus must be a whole number from 1 to 1024 (the database server's vCPUs)" });
    expect(platform.calls.some((c) => c.fn === "cloud_monitoring_set_vcpus")).toBe(false);
  });

  // Found on prod (story S12): a Supabase tenant's vCPUs follow its compute size, and the platform says so.
  test("a platform refusal: its own words, as the CLI prints them (no HTTP status line)", async () => {
    platform.rows = [row("i-1", "app", "active")];
    platform.setVcpus = () => Response.json({ details: "vCPUs come from the Supabase compute size: Nano (2 vCPUs).", hint: "Nothing was changed. Resize the project in Supabase: the vCPUs follow within a day.", code: "PT409" }, { status: 409 });
    const r = await call("set_monitoring_instance", { id_or_name: "app", vcpus: 4 });
    expect(r.isError).toBe(true);
    expect(json(r).status).toBe("failed");
    expect(json(r).next).toStartWith("vCPUs come from the Supabase compute size: Nano (2 vCPUs).");
    expect(json(r).next).not.toContain("HTTP 409");
  });

  // Code review: the status is the instance's, not the set's outcome.
  test("on a failed instance the set still succeeds: not an error result", async () => {
    platform.rows = [row("i-1", "app", "failed")];
    const r = await call("set_monitoring_instance", { id_or_name: "app", vcpus: 4 });
    expect(json(r)).toMatchObject({ status: "failed", changed: true, vcpus: 4 });
    expect(r.isError).toBe(false);
  });

  test("not an admin: action_required with what to do (not an error)", async () => {
    platform.rows = [row("i-1", "app", "active")];
    platform.setVcpus = () => Response.json({ message: "not an admin", code: "PT403" }, { status: 403 });
    const r = await call("set_monitoring_instance", { id_or_name: "app", vcpus: 2 });
    expect(r.isError).toBe(false);
    expect(json(r)).toEqual({ status: "action_required", name: "app", id: "i-1",
      next: "Only an organization admin can change a monitoring instance: ask an admin to do it, or use an admin's API key." });
  });
});

describe("list_projects / billing_status", () => {
  test("the projects as pgai projects --json, in the org named", async () => {
    const r = await call("list_projects");
    expect(json(r)).toEqual([expect.objectContaining({ project_id: 7, alias: "app-db", name: "app db", monitoring_instance_ids: ["i-1"] })]);
    expect(platform.calls.find((c) => c.fn === "projects_list")?.org).toBe(String(ORG));
    expect(platform.calls.find((c) => c.fn === "projects_list")?.body).toEqual({ org_id: ORG });
  });

  test("billing status: a card, none (not an error: the user's to add), not known (an error); always the org named", async () => {
    expect(json(await call("billing_status"))).toEqual({ org: "acme", has_payment_method: true, billing_url: "https://console.example/acme/billing" });
    platform.options = { org_alias: "acme", has_payment_method: false };
    expect((await call("billing_status")).isError).toBe(false);
    platform.options = { org_alias: "acme" };
    const unknown = await call("billing_status");
    expect(unknown.isError).toBe(true);
    expect(json(unknown).has_payment_method).toBeNull();
    expect(platform.calls.filter((c) => c.fn === "dblab_cloud_deploy_options").every((c) => c.org === String(ORG))).toBe(true);
  });
});

describe("the org under a global token", () => {
  test.each(["list_monitoring_instances", "monitoring_instance_status", "delete_monitoring_instance", "set_monitoring_instance", "list_projects", "billing_status"])(
    "%s without org_id: JSON failed naming org_id and orgs_list, nothing sent", async (name) => {
      const r = await handleToolCall({ params: { name, arguments: { id_or_name: "i-1", vcpus: 2 } } },
        { apiKey: KEY, apiBaseUrl: `http://127.0.0.1:${server.port}`, uiBaseUrl: "https://console.example" });
      expect(r.isError).toBe(true);
      expect(json(r).status).toBe("failed");
      expect(json(r).next).toContain("org_id is required");
      expect(json(r).next).toContain("orgs_list");
      noCliWords(r);
      expect(platform.calls).toEqual([]);
    });
});
