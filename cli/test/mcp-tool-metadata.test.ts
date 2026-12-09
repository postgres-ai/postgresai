import { expect, spyOn, test } from "bun:test";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { ListToolsRequestSchema, ListToolsResultSchema } from "@modelcontextprotocol/sdk/types.js";
import { startMcpServer } from "../lib/mcp-server";

test("tools/list exposes all 23 tools with explicit safety hints and useful descriptions", async () => {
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
    // [readOnlyHint, idempotentHint]; all tools are non-destructive and open-world.
    const expected: Record<string, [boolean, boolean]> = {
      orgs_list: [true, true],
      mon_sql: [true, true],
      mon_dashboard: [true, true],
      list_issues: [true, true], view_issue: [false, true],
      post_issue_comment: [false, false], create_issue: [false, false],
      update_issue: [false, true], update_issue_comment: [false, true],
      upload_file: [false, false], download_file: [false, true],
      view_action_item: [true, true], list_action_items: [true, true],
      create_action_item: [false, false], update_action_item: [false, true],
      deploy_monitoring: [false, false], list_reports: [true, true],
      list_report_files: [true, true], get_report_data: [true, true],
      list_walls_and_cliffs: [true, true], inspect_wall_or_cliff: [true, true],
      simulate_upgrade_cliffs: [true, true], query_monitoring: [true, true],
    };
    expect(tools.map(tool => tool.name).sort()).toEqual(Object.keys(expected).sort());
    expect(tools.filter(tool => tool.annotations?.readOnlyHint).length).toBe(13);
    for (const tool of tools) {
      const [readOnlyHint, idempotentHint] = expected[tool.name]!;
      expect(tool.annotations).toEqual({ readOnlyHint, destructiveHint: false, idempotentHint, openWorldHint: true });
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
  } finally {
    register.mockRestore();
    connect.mockRestore();
  }
});
