/**
 * Every user-facing `pgai` command, and how an agent on the MCP server (`pgai mcp start`) does the
 * same: the tool, or why it stays at a terminal (postgresai#597). test/mcp-cli-parity.test.ts walks
 * the real command tree and fails when a command is missing here or a tool named here does not
 * exist, so a new command needs a decision.
 */

export type Parity = { tool: string } | { cliOnly: string };

const SELF_HOSTED = "the self-hosted monitoring stack on this machine; the MCP tools manage PostgresAI Cloud monitoring (deploy_monitoring, *_monitoring_instance)";
const LOCAL = "this machine's own pgai setup (credentials, config, installed files), not an organization's data";
const DBLAB_JOE = "DBLab and Joe tools come with postgres-ai/postgresai!596";

export const CLI_MCP_PARITY: Record<string, Parity> = {
  // Organizations and billing
  orgs: { tool: "orgs_list" },
  "orgs create": { cliOnly: "creating an organization is a one-time account step for a person; agents work in an existing one (org_id)" },
  "billing status": { tool: "billing_status" },
  projects: { tool: "list_projects" },

  // PostgresAI Cloud monitoring
  "mon deploy": { tool: "deploy_monitoring" },
  "mon instances list": { tool: "list_monitoring_instances" },
  "mon instances watch": { tool: "monitoring_instance_status" },
  "mon instances delete": { tool: "delete_monitoring_instance" },
  "mon instances set": { tool: "set_monitoring_instance" },
  "mon sql": { tool: "mon_sql" },
  "mon dashboard": { tool: "mon_dashboard" },
  init: { cliOnly: "the interactive first run for a person at a terminal; an agent calls deploy_monitoring" },
  "prepare-db": { cliOnly: "deploy_monitoring prepares the database itself; checking (--verify) or printing the SQL (--print-sql) on its own stays at a terminal" },
  "unprepare-db": { cliOnly: "drops the monitoring role with the database's admin credentials at a terminal; an agent stops monitoring with delete_monitoring_instance" },
  checkup: { cliOnly: "an express checkup connects from this machine and writes local files; monitoring's checkups are read with list_reports and get_report_data" },
  promql: { cliOnly: "hidden: PromQL against a v3 box; Monitoring v4 is queried with mon_sql" },

  // Cliffs & Walls
  cliffs: { tool: "list_walls_and_cliffs" },
  "cliffs inspect": { tool: "inspect_wall_or_cliff" },
  "cliffs simulate": { tool: "simulate_upgrade_cliffs" },

  // Reports
  "reports list": { tool: "list_reports" },
  "reports files": { tool: "list_report_files" },
  "reports data": { tool: "get_report_data" },

  // Issues and action items
  "issues list": { tool: "list_issues" },
  "issues view": { tool: "view_issue" },
  "issues create": { tool: "create_issue" },
  "issues update": { tool: "update_issue" },
  "issues post-comment": { tool: "post_issue_comment" },
  "issues update-comment": { tool: "update_issue_comment" },
  "issues files upload": { tool: "upload_file" },
  "issues files download": { tool: "download_file" },
  "issues action-items": { tool: "list_action_items" },
  "issues view-action-item": { tool: "view_action_item" },
  "issues create-action-item": { tool: "create_action_item" },
  "issues update-action-item": { tool: "update_action_item" },

  // This machine
  login: { cliOnly: LOCAL },
  "auth login": { cliOnly: LOCAL },
  "auth show-key": { cliOnly: LOCAL },
  "auth remove-key": { cliOnly: LOCAL },
  "set-default-project": { cliOnly: LOCAL },
  "set-storage-url": { cliOnly: LOCAL },
  skills: { cliOnly: LOCAL },
  "skills install": { cliOnly: LOCAL },
  "skills list": { cliOnly: LOCAL },
  "skills remove": { cliOnly: LOCAL },
  "mcp install": { cliOnly: "configures this MCP server in an agent's settings" },
  "mcp start": { cliOnly: "runs this MCP server (the tools are what it serves)" },

  // Self-hosted monitoring stack
  "mon local-install": { cliOnly: SELF_HOSTED },
  "mon check": { cliOnly: SELF_HOSTED },
  "mon clean": { cliOnly: SELF_HOSTED },
  "mon config": { cliOnly: SELF_HOSTED },
  "mon generate-grafana-password": { cliOnly: SELF_HOSTED },
  "mon health": { cliOnly: SELF_HOSTED },
  "mon logs": { cliOnly: SELF_HOSTED },
  "mon reset": { cliOnly: SELF_HOSTED },
  "mon restart": { cliOnly: SELF_HOSTED },
  "mon shell": { cliOnly: SELF_HOSTED },
  "mon show-grafana-credentials": { cliOnly: SELF_HOSTED },
  "mon start": { cliOnly: SELF_HOSTED },
  "mon status": { cliOnly: SELF_HOSTED },
  "mon stop": { cliOnly: SELF_HOSTED },
  "mon update": { cliOnly: SELF_HOSTED },
  "mon update-config": { cliOnly: SELF_HOSTED },
  "mon targets add": { cliOnly: SELF_HOSTED },
  "mon targets list": { cliOnly: SELF_HOSTED },
  "mon targets remove": { cliOnly: SELF_HOSTED },
  "mon targets test": { cliOnly: SELF_HOSTED },
  "mon tenants run": { cliOnly: "runs on PostgresAI's shared monitoring machine itself, not a customer command" },

  // DBLab and Joe
  "dblab deploy": { cliOnly: DBLAB_JOE },
  "dblab instances list": { cliOnly: DBLAB_JOE },
  "dblab instances watch": { cliOnly: DBLAB_JOE },
  "dblab instances delete": { cliOnly: DBLAB_JOE },
  "dblab access add": { cliOnly: DBLAB_JOE },
  "dblab access list": { cliOnly: DBLAB_JOE },
  "dblab access remove": { cliOnly: DBLAB_JOE },
  "dblab branch create": { cliOnly: DBLAB_JOE },
  "dblab branch delete": { cliOnly: DBLAB_JOE },
  "dblab branch list": { cliOnly: DBLAB_JOE },
  "dblab branch log": { cliOnly: DBLAB_JOE },
  "dblab clone create": { cliOnly: DBLAB_JOE },
  "dblab clone destroy": { cliOnly: DBLAB_JOE },
  "dblab clone list": { cliOnly: DBLAB_JOE },
  "dblab clone reset": { cliOnly: DBLAB_JOE },
  "dblab clone status": { cliOnly: DBLAB_JOE },
  "dblab snapshot create": { cliOnly: DBLAB_JOE },
  "dblab snapshot destroy": { cliOnly: DBLAB_JOE },
  "dblab snapshot list": { cliOnly: DBLAB_JOE },
  "joe activity": { cliOnly: DBLAB_JOE },
  "joe describe": { cliOnly: DBLAB_JOE },
  "joe exec": { cliOnly: DBLAB_JOE },
  "joe explain": { cliOnly: DBLAB_JOE },
  "joe hypo": { cliOnly: DBLAB_JOE },
  "joe plan": { cliOnly: DBLAB_JOE },
  "joe reset": { cliOnly: DBLAB_JOE },
  "joe result": { cliOnly: DBLAB_JOE },
  "joe terminate": { cliOnly: DBLAB_JOE },
};

/** Tools with no single `pgai` command, and why. */
export const MCP_ONLY_TOOLS: Record<string, string> = {
  query_monitoring: "one tool for a read-only monitoring query in SQL (pgai mon sql) or PromQL (pgai promql), the dialect picked by the query",
};
