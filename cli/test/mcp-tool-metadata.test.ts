import { expect, spyOn, test } from "bun:test";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { ListToolsRequestSchema, ListToolsResultSchema } from "@modelcontextprotocol/sdk/types.js";
import { startMcpServer } from "../lib/mcp-server";

test("tools/list exposes all 39 tools with explicit safety hints and useful descriptions", async () => {
  // Exercise the registered tools/list handler without stdio, credentials, or API calls.
  let listTools: (() => unknown) | undefined;
  const register = spyOn(Server.prototype, "setRequestHandler").mockImplementation((schema, handler) => {
    if (Object.is(schema, ListToolsRequestSchema)) listTools = handler as () => unknown;
  });
  const connect = spyOn(Server.prototype, "connect").mockResolvedValue(undefined);
  try {
    await startMcpServer();
    expect(listTools).toBeDefined();
    const { tools } = ListToolsResultSchema.parse(await listTools!());
    // [readOnlyHint, idempotentHint, destructiveHint?, openWorldHint?]; openWorldHint defaults to true.
    // delete_monitoring_instance, download_file + forge_run_cancel are destructive; analyze_explain_plan runs offline.
    const expected: Record<string, [boolean, boolean, boolean?, boolean?]> = {
      orgs_list: [true, true],
      analyze_explain_plan: [true, true, false, false],
      joe_add_query: [false, false],
      joe_explain: [false, false],
      joe_result: [true, true],
      mon_sql: [true, true],
      mon_dashboard: [true, true],
      list_issues: [true, true], view_issue: [false, true],
      post_issue_comment: [false, false], create_issue: [false, false],
      update_issue: [false, true], update_issue_comment: [false, true],
      upload_file: [false, false], download_file: [false, false, true],
      view_action_item: [true, true], list_action_items: [true, true],
      create_action_item: [false, false], update_action_item: [false, true],
      deploy_monitoring: [false, false], list_reports: [true, true],
      list_report_files: [true, true], get_report_data: [true, true],
      list_monitoring_instances: [true, true], monitoring_instance_status: [true, true],
      delete_monitoring_instance: [false, false, true], set_monitoring_instance: [false, true],
      list_projects: [true, true], billing_status: [true, true],
      forge_runs_list: [true, true], forge_run_get: [true, true],
      forge_run_request: [false, false], forge_artifacts_list: [true, true],
      forge_artifact_get: [true, true], forge_run_cancel: [false, true, true],
      list_walls_and_cliffs: [true, true], inspect_wall_or_cliff: [true, true],
      simulate_upgrade_cliffs: [true, true], query_monitoring: [true, true],
    };
    expect(tools.map(tool => tool.name).sort()).toEqual(Object.keys(expected).sort());
    expect(tools.filter(tool => tool.annotations?.readOnlyHint).length).toBe(23);
    for (const tool of tools) {
      const [readOnlyHint, idempotentHint, destructiveHint = false, openWorldHint = true] = expected[tool.name]!;
      expect(tool.annotations).toEqual({ readOnlyHint, destructiveHint, idempotentHint, openWorldHint });
      expect(tool.description!.trim().length).toBeGreaterThan(60);
    }
    const orgsListTool = tools.find(t => t.name === "orgs_list")!;
    expect(orgsListTool.inputSchema.properties).not.toHaveProperty("org_id");
    expect(orgsListTool.inputSchema.additionalProperties).toBe(false);
    expect((tools.find(t => t.name === "mon_sql")!.inputSchema.properties!.timeout_seconds as {maximum: number}).maximum).toBe(1800);
    const descriptions = Object.fromEntries(tools.map(tool => [tool.name, tool.description!]));
    expect(descriptions.orgs_list).toContain("Returns a JSON");
    expect(descriptions.orgs_list).toContain("org_id");
    for (const name of ["list_issues", "list_action_items", "create_action_item", "update_action_item"]) {
      expect(descriptions[name]).toContain("Returns a JSON");
      expect(descriptions[name]).toContain(name === "list_issues" ? "view_issue" : "view_action_item");
    }
    expect(descriptions.list_issues).toContain("created_at");
    expect(descriptions.list_action_items).toContain("sql_action");
    expect(descriptions.create_action_item).toContain("id (the created action item UUID)");
    expect(descriptions.update_action_item).toContain("success: true");
    expect(descriptions.update_action_item).toContain("status_reason applies only when status is also supplied");
    // postgresai#597: descriptions an agent acts on name tools, never a pgai command to run.
    expect(descriptions.deploy_monitoring).toContain("monitoring_instance_status");
    expect(descriptions.deploy_monitoring).not.toMatch(/in a terminal|pgai mon instances|--reset-password/);
    expect(descriptions.deploy_monitoring).toContain("supabase_project");
    expect(descriptions.list_reports).toContain("Database health");
    expect(descriptions.mon_sql).toContain("list_projects");
    expect(descriptions.mon_dashboard).toContain("PGAI_ORG");
    const deploy = tools.find(t => t.name === "deploy_monitoring")!.inputSchema.properties!;
    for (const arg of ["supabase_project", "name", "reset_password"]) expect(deploy).toHaveProperty(arg);
    expect((tools.find(t => t.name === "monitoring_instance_status")!.inputSchema.properties!.wait_seconds as { maximum: number }).maximum).toBe(50);
    const forgeRequestProps = tools.find(t => t.name === "forge_run_request")!.inputSchema.properties!;
    expect(forgeRequestProps).toHaveProperty("idempotency_key");
    for (const toolName of ["forge_artifacts_list", "forge_artifact_get"]) {
      const props = tools.find(t => t.name === toolName)!.inputSchema.properties!;
      expect(props).toHaveProperty("job_id");
      expect(props).toHaveProperty("instance_id");
      expect((props.timeout_s as { maximum: number }).maximum).toBe(900);
    }
  } finally {
    register.mockRestore();
    connect.mockRestore();
  }
});

test("tools/list on --surface dblab exposes all 18 DBLab v5 + Joe tools with accurate annotations", async () => {
  let listTools: (() => unknown) | undefined;
  const register = spyOn(Server.prototype, "setRequestHandler").mockImplementation((schema, handler) => {
    if (Object.is(schema, ListToolsRequestSchema)) listTools = handler as () => unknown;
  });
  const connect = spyOn(Server.prototype, "connect").mockResolvedValue(undefined);
  try {
    await startMcpServer({}, { surface: "dblab" });
    expect(listTools).toBeDefined();
    const { tools } = ListToolsResultSchema.parse(await listTools!());
    // [readOnlyHint, destructiveHint, idempotentHint]
    const expected: Record<string, [boolean, boolean, boolean]> = {
      dblab_probe: [true, false, true],
      dblab_branch: [false, true, false],
      dblab_clone: [false, true, false],
      dblab_checkpoint: [false, true, false],
      dblab_verify_migration: [false, true, false],
      dblab_diff: [true, false, true],
      dblab_supabase: [false, true, false],
      joe_explain: [false, false, false],
      joe_exec: [false, true, false],
      joe_optimize: [false, true, false],
      dblab_status: [true, false, true],
      dblab_snapshot: [false, true, false],
      dblab_subclone: [false, true, false],
      dblab_cdc: [false, true, false],
      dblab_masking: [true, false, true],
      dblab_pull: [false, true, false],
      dblab_governance: [false, false, false],
      joe_sessions: [false, true, false],
    };
    expect(tools.map((t) => t.name).sort()).toEqual(Object.keys(expected).sort());
    for (const tool of tools) {
      const [readOnlyHint, destructiveHint, idempotentHint] = expected[tool.name]!;
      expect(tool.annotations).toEqual({ readOnlyHint, destructiveHint, idempotentHint, openWorldHint: true });
      expect(tool.description!.trim().length).toBeGreaterThan(60);
    }
  } finally {
    register.mockRestore();
    connect.mockRestore();
  }
});
