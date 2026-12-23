import { stringifyLossless } from "./lossless-json";
import { resolveMonitoringInstanceId, enqueueQuery, awaitQueryResult, isTerminal, queryFailureMessage, queryTimeoutSeconds } from "./instance-query";
import {
  fetchMonitoringDashboard,
  formatDashboardMarkdown,
  isValidDashboardVarName,
  orgLabelFromScope,
  parseDashboardUrl,
} from "./mon-dashboard";
import pkg from "../package.json";
import * as config from "./config";
import { listOrgs, resolveOrgScope } from "./org-scope";
import { resolveMcpOrgScope } from "./org-scope-mcp";
import { configOrgIdForBody } from "./org-scope";
import {
  fetchIssuesPage,
  issuesPageSummary,
  DEFAULT_ISSUES_LIMIT,
  MAX_ISSUES_PER_REQUEST,
  fetchIssueComments,
  createIssueComment,
  fetchIssue,
  recordIssueView,
  createIssue,
  updateIssue,
  describeNotifyOutcome,
  checkNotifyPossible,
  updateIssueComment,
  fetchActionItem,
  fetchActionItems,
  createActionItem,
  updateActionItem,
  presentIssue,
  presentIssueListItem,
  parseIssuePriorities,
  parseUpdatedAfter,
  parseIssuesSort,
  type IssuePriority,
  type IssuesSort,
  type ConfigChange,
} from "./issues";
import { fetchReports, fetchAllReports, fetchReportFiles, fetchReportFileData, parseFlexibleDate, ReportKindUnsupportedError, type ReportKind } from "./reports";
import { uploadFile, downloadFile, buildMarkdownLink, uploadAttachments, appendAttachmentsToContent, resolveAuthorizedWorkspaceRoots } from "./storage";
import { resolveBaseUrls, type RootOptsLike as BaseUrlOpts } from "./util";
import { connect, detectCloudProvider, errorText, parseUrl, platformDeps, providerArg, type ConnectResult } from "./connect";
import { vcpusArg } from "./deploy-surface";
import { DBLAB_MCP_TOOLS, isDblabMcpTool, handleDblabToolCall, createPlatformBackend, createDirectEngineBackend, type DblabMcpBackend } from "./dblab-mcp";
import { billingStatus } from "./billing";
import {
  FORGE_PROVIDERS,
  MAX_ARTIFACT_TIMEOUT_S,
  MCP_ARTIFACT_TIMEOUT_S,
  cancelForgeRun,
  createForgeRun,
  getForgeArtifact,
  getForgeRun,
  listForgeArtifacts,
  listForgeRuns,
  parseForgeProvider,
  parseIdempotencyKey,
  parseMaxUsd,
  parseTimeoutSeconds,
} from "./forge";
import {
  addJoeQuery,
  executeJoeCommand,
  formatJoeOutput,
  formatJoeOutputForLLM,
  getCommandOutput,
  listProjects,
  withJoePlanInsights,
  type JoeTableContext,
} from "./joe";
import { analyzeExplainPlan, formatPlanForLLM } from "./plan-analysis";
import { deleteInstance, deleteNotConfirmed, findInstance, instanceResult, listInstances, setInstanceVcpus, waitForInstance } from "./mon-instances";
import type { CloudPlatform } from "./cliffs";

// MCP SDK imports - Bun handles these directly
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";

export interface RootOptsLike extends BaseUrlOpts {
  apiKey?: string;
}

// Interpret escape sequences (e.g., \n -> newline). Input comes from JSON, but
// we still normalize common escapes for consistency.
export const interpretEscapes = (str: string): string =>
  (str || "")
    .replace(/\\n/g, "\n")
    .replace(/\\t/g, "\t")
    .replace(/\\r/g, "\r")
    .replace(/\\"/g, '"')
    .replace(/\\'/g, "'");

/**
 * The org selector every org-scoped MCP tool accepts. Optional under a per-org
 * token (the stored org is used, unchanged behaviour); REQUIRED under a global
 * token, which can reach every organization the user belongs to and will not
 * assume one (postgresai #250/#327). Spread into each tool's inputSchema so a
 * client can supply it despite the schemas' `additionalProperties: false`.
 */
const ORG_ID_TOOL_PROPERTY = {
  org_id: {
    type: "number",
    description:
      "Organization ID. Optional with a per-organization token (uses the stored org); REQUIRED with a global token, which can reach every organization the user belongs to and will not assume one. Use orgs_list / `pgai orgs` to discover valid values.",
  },
} as const;

/** The org by alias, as the CLI's --org (postgresai #543). list_issues and view_issue only. */
const ORG_ALIAS_TOOL_PROPERTY = {
  type: "string",
  description: "Organization alias, as in the Console URL and `pgai --org` (use this or org_id, not both).",
} as const;

export interface McpToolRequest {
  params: {
    name: string;
    arguments?: Record<string, unknown>;
  };
}

export interface McpToolResponse {
  content: Array<{ type: string; text: string }>;
  isError?: boolean;
}

/** Handle MCP tool calls - exported for testing */
/**
 * `is_hidden` on create_issue / update_issue: a real boolean, or absent.
 * `null` counts as absent (some agents emit it for "not set"); anything else,
 * including the strings "true"/"false", is refused instead of coerced.
 */
function parseHiddenArg(raw: unknown): { value?: boolean; error?: McpToolResponse } {
  if (raw === undefined || raw === null) return {};
  if (typeof raw === "boolean") return { value: raw };
  return { error: { content: [{ type: "text", text: "is_hidden must be a boolean" }], isError: true } };
}

/**
 * The tools that do what a `pgai` deploy-surface command does (mon deploy, mon instances, projects,
 * billing status): every result is the command's JSON, an error included, as `{status: "failed",
 * next}` (postgresai#597). isError follows the CLI's exit 1 (failed, inactive); action_required is
 * a normal step for an agent (the CLI's exit 3), so it is not an error.
 */
const DEPLOY_SURFACE_TOOLS = new Set([
  "deploy_monitoring", "list_monitoring_instances", "monitoring_instance_status", "delete_monitoring_instance",
  "set_monitoring_instance", "list_projects", "billing_status",
]);

const jsonReply = (value: unknown, isError = false): McpToolResponse => ({ content: [{ type: "text", text: JSON.stringify(value, null, 2) }], isError });
const failedReply = (next: string): McpToolResponse => jsonReply({ status: "failed", next }, true);
const surfaceReply = (r: { status: string; next?: string }): McpToolResponse => jsonReply(r, r.status === "failed" || r.status === "inactive");

/** A boolean argument: a real boolean, or absent (null counts as absent). Strings such as "false" are refused, never coerced. */
function boolArg(args: Record<string, unknown>, key: string): boolean | undefined {
  const v = args[key];
  if (v === undefined || v === null) return undefined;
  if (typeof v !== "boolean") throw new Error(`${key} must be a boolean (true or false)`);
  return v;
}

/** Monitoring instance tools: how long a status call may follow the instance (seconds), under a 60 s client timeout. */
export const MAX_STATUS_WAIT_SECONDS = 50;
/** How often a status call with wait_seconds re-reads the instance. */
const STATUS_POLL_MS = 5_000;

export async function handleToolCall(
  req: McpToolRequest,
  rootOpts?: RootOptsLike,
  extra?: { debug?: boolean; signal?: AbortSignal }
): Promise<McpToolResponse> {
  const toolName = req.params.name;
  const args = (req.params.arguments as Record<string, unknown>) || {};

  // Offline local EXPLAIN plan analyzer — must work without an API key or network.
  if (toolName === "analyze_explain_plan") {
    try {
      const plan = typeof args.plan === "string" ? args.plan : "";
      if (!plan.trim()) {
        return {
          content: [{ type: "text", text: "plan must be a non-empty EXPLAIN or EXPLAIN ANALYZE output (JSON or text)." }],
          isError: true,
        };
      }
      const format = args.format === undefined || args.format === null ? "json" : String(args.format);
      if (format !== "json" && format !== "llm") {
        return { content: [{ type: "text", text: "format must be 'json' or 'llm'." }], isError: true };
      }
      if (format === "llm") {
        return { content: [{ type: "text", text: formatPlanForLLM(plan) }] };
      }
      return { content: [{ type: "text", text: JSON.stringify(analyzeExplainPlan(plan), null, 2) }] };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return { content: [{ type: "text", text: message }], isError: true };
    }
  }

  const cfg = config.readConfig();
  const apiKey = (rootOpts?.apiKey || process.env.PGAI_API_KEY || cfg.apiKey || "").toString();
  const { apiBaseUrl, uiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

  const debug = Boolean(args.debug ?? extra?.debug);

  if (!apiKey) {
    const text = DEPLOY_SURFACE_TOOLS.has(toolName)
      ? "This MCP server has no PostgresAI API key: ask the user to sign in with the pgai CLI (auth login) or to set PGAI_API_KEY for this server"
      : "API key is required. Run 'pgai auth' or set PGAI_API_KEY.";
    if (DEPLOY_SURFACE_TOOLS.has(toolName)) return failedReply(text);
    return { content: [{ type: "text", text }], isError: true };
  }

  try {
    if (toolName === "orgs_list") {
      // Org-agnostic discovery call (same as `pgai orgs --json`): deliberately takes
      // no org_id so agents using a global token can discover valid org_id values first.
      const orgs = await listOrgs({ apiKey, apiBaseUrl, debug });
      return { content: [{ type: "text", text: JSON.stringify(orgs, null, 2) }] };
    }

    if (toolName === "mon_sql") {
      // Agents may serialize an omitted optional argument as null.
      for (const key of ["project", "instance_id", "limit", "timeout_seconds"]) {
        if (args[key] === null) delete args[key];
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      if (typeof args.query !== "string" || !args.query.trim()) throw new Error("query must be a non-empty read-only DuckDB SELECT statement.");
      for (const key of ["project", "instance_id"] as const) {
        if (args[key] !== undefined && (typeof args[key] !== "string" || !String(args[key]).trim())) {
          throw new Error(`${key} must be a non-empty string.`);
        }
      }
      if (!!args.project === !!args.instance_id) throw new Error("Pass exactly one of project or instance_id.");
      for (const key of ["limit", "timeout_seconds"] as const) {
        if (args[key] !== undefined && (!Number.isSafeInteger(args[key]) || Number(args[key]) < 1)) {
          throw new Error(`${key} must be a positive safe integer.`);
        }
      }
      if (Number(args.timeout_seconds) > 1800) throw new Error("timeout_seconds must be at most 1800.");
      const options = { apiBaseUrl, orgScope: scope.orgScope };
      const instanceId = args.instance_id as string | undefined ?? await resolveMonitoringInstanceId({
        apiKey, ...options, project: args.project as string, orgId: scope.orgId,
      });
      let jobId: string | undefined;
      let terminal = false;
      try {
        const queued = await enqueueQuery(apiKey, { instanceId, query: args.query }, options);
        jobId = queued.jobId;
        const timeout = args.timeout_seconds as number | undefined ?? queryTimeoutSeconds(queued.firstAnswerEstimateS);
        const res = await awaitQueryResult(apiKey, jobId, { ...options, timeoutMs: timeout * 1000 });
        terminal = isTerminal(res.status);
        if (!terminal) {
          const next = res.status === "queued"
            ? "Nothing has claimed it: check the instance-jobs service or wait for the next poll."
            : "The instance is working on it: wait, or use a longer timeout_seconds on a future query.";
          throw new Error(`Timed out after ${timeout}s; job is still ${res.status}. ${next}`);
        }
        if (res.status !== "done" || res.outcome !== "ok") throw new Error(queryFailureMessage(res));
        if (!res.result) throw new Error("The job finished but carried no result.");
        if (!Array.isArray(res.result.columns) || !Array.isArray(res.result.rows)) {
          throw new Error("The monitoring instance returned an invalid SQL result: expected columns and rows arrays.");
        }
        const payload = { ...res.result };
        // Presentation limit only: preserve row_count; truncated means either remote or local truncation.
        if (args.limit !== undefined && payload.rows.length > Number(args.limit)) {
          payload.rows = payload.rows.slice(0, Number(args.limit));
          payload.truncated = true;
        }
        return { content: [{ type: "text", text: stringifyLossless(payload) }] };
      } catch (err) {
        throw new Error(`${err instanceof Error ? err.message : String(err)}${jobId && !terminal ? ` Job ${jobId} was queued; it was not re-sent.` : ""}`);
      }
    }

    if (toolName === "mon_dashboard") {
      for (const key of ["org_id", "url", "project", "instance_id", "uid", "panel", "from", "to", "vars", "include_sql", "raw", "format", "timeout_seconds"]) {
        if (args[key] === null) delete args[key];
      }
      const parsedUrl = typeof args.url === "string" && args.url.trim() ? parseDashboardUrl(args.url) : null;
      if (args.url !== undefined && !parsedUrl) {
        throw new Error("url must be a valid PostgresAI Console monitoring dashboard URL.");
      }
      // Org selection precedence (matching CLI): explicit org_id > PGAI_ORG / PGAI_ORG_ID env > URL org > config.
      let scope: ReturnType<typeof resolveMcpOrgScope>;
      if (args.org_id !== undefined) {
        scope = resolveMcpOrgScope(args, apiKey, cfg);
      } else {
        const envScope = resolveOrgScope({});
        if (envScope.source !== "none") {
          scope = { orgScope: envScope, orgId: envScope.id };
        } else if (parsedUrl?.org) {
          scope = { orgScope: { alias: parsedUrl.org, source: "--org" as const }, orgId: undefined };
        } else {
          scope = resolveMcpOrgScope(args, apiKey, cfg);
        }
      }
      if ("error" in scope && scope.error) return scope.error;

      if (args.project && args.instance_id) throw new Error("Pass project or instance_id, not both.");
      const options = { apiBaseUrl, orgScope: scope.orgScope };
      const instanceId =
        (typeof args.instance_id === "string" && args.instance_id.trim() ? args.instance_id.trim() : undefined) ??
        parsedUrl?.instanceId ??
        (typeof args.project === "string" && args.project.trim()
          ? await resolveMonitoringInstanceId({ apiKey, ...options, project: args.project.trim(), orgId: scope.orgId })
          : undefined);
      if (!instanceId) {
        throw new Error("Pass url, instance_id, or project.");
      }
      let panelId: number | undefined = parsedUrl?.panelId;
      if (args.panel !== undefined) {
        if (typeof args.panel !== "number" || !Number.isSafeInteger(args.panel) || args.panel < 0) {
          throw new Error("panel must be a non-negative integer.");
        }
        panelId = args.panel;
      }
      let timeoutSeconds = 90;
      if (args.timeout_seconds !== undefined) {
        if (
          typeof args.timeout_seconds !== "number" ||
          !Number.isSafeInteger(args.timeout_seconds) ||
          args.timeout_seconds < 1 ||
          args.timeout_seconds > 1800
        ) {
          throw new Error("timeout_seconds must be an integer between 1 and 1800.");
        }
        timeoutSeconds = args.timeout_seconds;
      }
      const vars: Record<string, string | string[]> = { ...(parsedUrl?.vars ?? {}) };
      if (args.vars && typeof args.vars === "object" && !Array.isArray(args.vars)) {
        for (const [k, v] of Object.entries(args.vars as Record<string, unknown>)) {
          if (!isValidDashboardVarName(k)) {
            throw new Error(`Invalid dashboard variable name "${k}".`);
          }
          if (Array.isArray(v)) vars[k] = v.map(String);
          else if (v !== undefined && v !== null) vars[k] = String(v);
        }
      }
      const result = await fetchMonitoringDashboard({
        apiKey,
        apiBaseUrl,
        orgScope: scope.orgScope,
        org: orgLabelFromScope(scope.orgScope, scope.orgId),
        instanceId,
        uid: (typeof args.uid === "string" && args.uid.trim() ? args.uid.trim() : undefined) ?? parsedUrl?.uid,
        panelId,
        from: (typeof args.from === "string" && args.from.trim() ? args.from.trim() : undefined) ?? parsedUrl?.from,
        to: (typeof args.to === "string" && args.to.trim() ? args.to.trim() : undefined) ?? parsedUrl?.to,
        vars,
        includeSql: args.include_sql !== false,
        raw: args.raw === true,
        timeoutMs: timeoutSeconds * 1000,
      });
      const text = args.format === "json" ? JSON.stringify(result, null, 2) : formatDashboardMarkdown(result);
      return { content: [{ type: "text", text }] };
    }

    if (DEPLOY_SURFACE_TOOLS.has(toolName) && toolName !== "deploy_monitoring") {
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return failedReply(scope.error.content.map((c) => c.text).join(" "));
      const api = platformDeps({ apiKey, apiBaseUrl, uiBaseUrl, orgScope: scope.orgScope, debug, agent: true });
      const ref = (): string => {
        if (typeof args.id_or_name !== "string" || !args.id_or_name.trim()) throw new Error("id_or_name must be a non-empty string: an id or a name from list_monitoring_instances");
        return args.id_or_name.trim();
      };

      // `pgai mon instances list --json`
      if (toolName === "list_monitoring_instances") return jsonReply(await listInstances(api));

      // `pgai mon instances watch <id-or-name> --json` (--wait in seconds, capped under the client timeout).
      if (toolName === "monitoring_instance_status") {
        const raw = args.wait_seconds ?? 0;
        if (typeof raw !== "number" || !Number.isInteger(raw) || raw < 0 || raw > MAX_STATUS_WAIT_SECONDS) {
          throw new Error(`wait_seconds must be a whole number from 0 to ${MAX_STATUS_WAIT_SECONDS}`);
        }
        let row = await findInstance(api, ref(), { agent: true });
        if (raw > 0) row = await waitForInstance(api, row, { deadline: Date.now() + raw * 1000, pollMs: STATUS_POLL_MS });
        return surfaceReply(await instanceResult(api, row, true));
      }

      // `pgai mon instances delete <id-or-name> [--yes] --json`: without yes: true nothing is deleted.
      if (toolName === "delete_monitoring_instance") {
        const yes = boolArg(args, "yes");
        const row = await findInstance(api, ref(), { live: true, agent: true });
        if (yes !== true) return surfaceReply(deleteNotConfirmed(row, true));
        return surfaceReply(await deleteInstance(api, row, true));
      }

      // `pgai mon instances set <id-or-name> --vcpus <n> --json`
      if (toolName === "set_monitoring_instance") {
        const id = ref();
        if (typeof args.vcpus !== "number") throw new Error("vcpus must be a whole number from 1 to 1024 (the database server's vCPUs)");
        const vcpus = vcpusArg(String(args.vcpus), "vcpus")!;
        // Its status is the instance's state, not the outcome of the set: a refusal throws (failed), so this is never an error.
        return jsonReply(await setInstanceVcpus(api, id, vcpus, true));
      }

      // `pgai projects --json`: the org's projects, for mon_sql / mon_dashboard's project.
      if (toolName === "list_projects") {
        return jsonReply(await listProjects({ apiKey, apiBaseUrl, orgId: scope.orgId, orgScope: scope.orgScope, debug }));
      }

      // `pgai billing status --json`: read-only, safe to poll while the user adds a card.
      if (toolName === "billing_status") {
        const status = await billingStatus({ apiKey, apiBaseUrl, debug, orgScope: scope.orgScope }, uiBaseUrl);
        // The CLI's exit codes: 0 a card on file, 3 none (the user's to add), 1 not known.
        return jsonReply(status, status.has_payment_method === null);
      }
    }

    // Thin Forge Private Beta tools (postgresai#609) -- Console RPCs only.
    if (
      toolName === "forge_runs_list" ||
      toolName === "forge_run_get" ||
      toolName === "forge_run_request" ||
      toolName === "forge_run_cancel" ||
      toolName === "forge_artifacts_list" ||
      toolName === "forge_artifact_get"
    ) {
      // Only an org_id given here: the saved one can belong to another token's organization.
      const scope = resolveMcpOrgScope(args, apiKey, { orgId: null });
      if (scope.error) return scope.error;
      const forgeApi = { apiKey, apiBaseUrl, debug, orgScope: scope.orgScope };

      if (toolName === "forge_runs_list") {
        const issueId = args.issue_id === undefined || args.issue_id === null ? undefined : String(args.issue_id);
        return jsonReply(await listForgeRuns(forgeApi, { issueId, orgId: scope.orgId }));
      }
      if (toolName === "forge_run_get") {
        return jsonReply(await getForgeRun(forgeApi, String(args.run_id ?? ""), uiBaseUrl));
      }
      if (toolName === "forge_run_request") {
        const maxUsd = parseMaxUsd(args.max_usd as number | string | undefined, "max_usd");
        const provider = parseForgeProvider(args.provider as string | undefined, "provider");
        const idempotencyKey = parseIdempotencyKey(args.idempotency_key as string | undefined, "idempotency_key");
        return jsonReply(
          await createForgeRun(
            forgeApi,
            {
              issueId: String(args.issue_id ?? ""),
              prompt: String(args.prompt ?? ""),
              maxUsd,
              provider,
              idempotencyKey,
              orgId: scope.orgId,
              surface: "mcp",
            },
            uiBaseUrl,
          ),
        );
      }
      if (toolName === "forge_run_cancel") {
        return jsonReply(await cancelForgeRun(forgeApi, String(args.run_id ?? ""), uiBaseUrl));
      }
      // Which archive was used comes after the JSON, as a text of its own.
      const notices: string[] = [];
      const pollOpts = {
        jobId: args.job_id === undefined || args.job_id === null ? undefined : String(args.job_id),
        instanceId: args.instance_id === undefined || args.instance_id === null ? undefined : String(args.instance_id),
        timeoutS: parseTimeoutSeconds(args.timeout_s as number | string | undefined, "timeout_s", MCP_ARTIFACT_TIMEOUT_S),
        surface: "mcp" as const,
        onNotice: (text: string) => notices.push(text),
      };
      const reply = jsonReply(
        toolName === "forge_artifacts_list"
          ? await listForgeArtifacts(forgeApi, String(args.run_id ?? ""), pollOpts)
          : await getForgeArtifact(forgeApi, String(args.run_id ?? ""), String(args.path ?? ""), pollOpts),
      );
      reply.content.push(...notices.map((text) => ({ type: "text", text })));
      return reply;
    }

    // `pgai mon deploy`, same steps and JSON; it does not wait for the box (a tool
    // call must return), so it answers provisioning with the next step.
    if (toolName === "deploy_monitoring") {
      const str = (v: unknown) => (v === undefined || v === null ? undefined : String(v));
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return failedReply(scope.error.content.map((c) => c.text).join(" "));
      const url = String(args.database_url ?? "").trim();
      const ipFirst = args.ip_first === true;
      const provider = args.provider ? String(args.provider) : undefined;
      const supabaseProject = str(args.supabase_project)?.trim() || undefined;
      if (args.supabase_project !== undefined && args.supabase_project !== null && !supabaseProject) {
        throw new Error("supabase_project must be a project's name or project ID (ref), from the projects a previous result listed");
      }
      // A Supabase project needs no URL: the connected Supabase organization's projects are listed, or one is picked (postgresai#597).
      const supabase = providerArg(provider) === "supabase" || (!provider && !!supabaseProject);
      const urlHelp = "postgresql://user:password@host:5432/dbname (a Supabase project's URL needs no password: postgresql://postgres@db.<project-ref>.supabase.co:5432/postgres)";
      if (url) {
        const u = parseUrl(url);
        if (!u || !/^postgres(ql)?:$/.test(u.protocol)) throw new Error(`database_url must be ${urlHelp}`);
      } else if (!ipFirst && !supabase) {
        throw new Error(`Pass database_url: ${urlHelp}; or, for a Supabase project, provider: "supabase" (lists the projects) or supabase_project`);
      }
      const resetPassword = boolArg(args, "reset_password");
      // A new password breaks whatever else logs in as postgres_ai_mon (a self-hosted stack, other tools): it waits
      // for its own confirmation, so no text in a result can make an agent do it alone. Not `yes`, which accepts the
      // trial, price and place: one consent must not stand for the other (REV !674 rounds 1-2). connect() refuses a
      // reset for Supabase (also a Supabase URL) and for a custom monitoring_user: the user is not asked for those.
      const confirmReset = boolArg(args, "confirm_reset_password");
      const customRole = typeof args.monitoring_user === "string" && args.monitoring_user.trim() !== "" && args.monitoring_user.trim() !== "postgres_ai_mon";
      const supabaseUrl = !!url && !provider && detectCloudProvider(url) === "supabase";
      if (resetPassword && confirmReset !== true && !supabase && !supabaseUrl && !customRole) {
        return surfaceReply({ status: "action_required",
          next: "reset_password gives postgres_ai_mon a new password: anything else that logs in as postgres_ai_mon (a self-hosted monitoring stack, other tools) stops working until it gets the new one. Ask the user; once they agree, call again with reset_password: true and confirm_reset_password: true (yes: true still only accepts the price)" });
      }
      const name = str(args.name)?.trim();
      if (args.name !== undefined && args.name !== null && !name) throw new Error("name must not be empty");
      const result = await connect(url, {
        provider,
        supabaseProject,
        name,
        resetPassword,
        plan: str(args.plan),
        clickhouseKey: args.clickhouse_key ? String(args.clickhouse_key) : undefined,
        coupon: args.coupon === undefined || args.coupon === null ? undefined : String(args.coupon),
        yes: args.yes === true,
        vcpus: args.vcpus === undefined || args.vcpus === null ? undefined : vcpusArg(String(args.vcpus), "vcpus"),
        monitoringUser: args.monitoring_user === undefined || args.monitoring_user === null ? undefined : String(args.monitoring_user),
        // Where the box runs (platform-all#972): the user's pick from a previous result's choices.
        cloud: args.cloud === undefined || args.cloud === null ? undefined : String(args.cloud),
        location: args.location === undefined || args.location === null ? undefined : String(args.location),
        // platform-all#987: the box's IP before the box.
        ipFirst,
        ipAllowed: args.ip_allowed === true,
        // Supabase Database Token Access / pg_monitor options (postgresai#593).
        pgMonitor: args.pg_monitor === true,
        confirmSslEnforcement: args.confirm_ssl_enforcement === true,
        // AWS PrivateLink for a private RDS (postgresai#454): the stack's outputs, and an explicit override of the saved prepare_db env_file.
        privatelink: typeof args.privatelink === "boolean" ? args.privatelink : undefined,
        vpceService: str(args.vpce_service),
        hostStats: args.host_stats === true,
        hostStatsRole: str(args.host_stats_role),
        awsProfile: str(args.aws_profile),
        aws: args.no_aws === true ? false : undefined,
        terraform: args.terraform === true,
        monitoringPassword: str(args.monitoring_password),
        nonce: str(args.nonce),
        waitMs: 0,
        agent: true,
      }, {
        ...platformDeps({ apiKey, apiBaseUrl, uiBaseUrl, orgScope: scope.orgScope, debug, agent: true }),
        selfHosted: async () => { throw new Error("Self-hosted monitoring is set up at a terminal on a machine that reaches the database, not through this tool"); },
        localStackRunning: () => false,
        // An agent accepts a billed box with yes: true, never at a prompt.
        confirm: async () => false,
        progress: () => {},
      });
      return surfaceReply(result as ConnectResult);
    }

    if (toolName === "list_issues") {
      // Under a global token org_id is REQUIRED with no silent cfg fallback
      // (issue #250): a default that spans every org the user can reach is
      // exactly how content lands in the wrong organization.
      const scope = resolveMcpOrgScope(args, apiKey, cfg, { allowAlias: true });
      if (scope.error) return scope.error;
      const orgId = scope.orgId;
      const statusArg = args.status ? String(args.status) : undefined;
      let status: "open" | "closed" | undefined;
      if (statusArg === "open") status = "open";
      else if (statusArg === "closed") status = "closed";
      const limit = args.limit !== undefined ? Number(args.limit) : undefined;
      const offset = args.offset !== undefined ? Number(args.offset) : undefined;
      const hiddenOnly = Boolean(args.hidden_only);
      // List filters (#543), checked before any request as in `issues list`.
      let priorities: IssuePriority[] | undefined;
      let updatedAfter: string | undefined;
      let sort: IssuesSort | undefined;
      try {
        if (args.priority !== undefined && args.priority !== null) {
          priorities = parseIssuePriorities(Array.isArray(args.priority) ? args.priority.map(String) : String(args.priority));
        }
        if (args.updated_after !== undefined && args.updated_after !== null) updatedAfter = parseUpdatedAfter(String(args.updated_after), "updated_after");
        if (args.sort !== undefined && args.sort !== null) sort = parseIssuesSort(String(args.sort));
      } catch (err) {
        return { content: [{ type: "text", text: err instanceof Error ? err.message : String(err) }], isError: true };
      }
      // Staff-only in effect, as `issues list --hidden-only`: fetchIssuesPage
      // asks the server for hidden rows only (p_hidden_only, or is_hidden=eq.true
      // on the GET /issues fallback). A non-staff key gets no rows.
      const page = await fetchIssuesPage({ apiKey, apiBaseUrl, orgId, orgScope: scope.orgScope, status, limit, offset, hiddenOnly, priorities, updatedAfter, sort, debug });
      // Same rows as `issues list`: label names, priority from them, and the
      // "render is_hidden only when true" rule (a non-staff client can only get
      // false, and emitting it would disclose the hidden-issue mechanism).
      // List only: never records "seen by" (that is view_issue).
      const trimmed = page.items.map(presentIssueListItem);
      const content = [{ type: "text", text: JSON.stringify(trimmed, null, 2) }];
      // The CLI prints this line on stderr, which an MCP client never sees, so
      // it rides as a second block; the first stays the bare JSON array.
      const summary = issuesPageSummary(
        { shown: page.items.length, offset: page.offset, total: page.total, status, hiddenOnly, priorities, updatedAfter },
        (name, value) => `${name}=${value}`
      );
      if (summary) content.push({ type: "text", text: summary });
      return { content };
    }

    if (toolName === "view_issue") {
      const issueId = String(args.issue_id || "").trim();
      if (!issueId) {
        return { content: [{ type: "text", text: "issue_id is required" }], isError: true };
      }
      // Under a global token the org must be named explicitly; without it the
      // server cannot scope the request and rejects it (#250/#327). The MCP
      // process never runs the CLI preAction hook, so the scope is threaded here.
      const scope = resolveMcpOrgScope(args, apiKey, cfg, { allowAlias: true });
      if (scope.error) return scope.error;
      const issue = await fetchIssue({ apiKey, apiBaseUrl, issueId, orgScope: scope.orgScope, debug });
      if (!issue) {
        return { content: [{ type: "text", text: "Issue not found" }], isError: true };
      }
      // "Seen by" (platform-all #1085): an agent reading the issue records the
      // token owner "via AI agent"; omitted on a platform without the rpc.
      const [comments, seenBy] = await Promise.all([
        fetchIssueComments({ apiKey, apiBaseUrl, issueId, orgScope: scope.orgScope, debug }),
        recordIssueView({ apiKey, apiBaseUrl, issueId, orgScope: scope.orgScope, via: "agent", debug }),
      ]);
      // Mirror `issues view`: normalize the flag so is_hidden=false/undefined is
      // dropped and only a genuine true survives into the MCP response.
      const combined = { issue: { ...presentIssue(issue), ...(seenBy ? { seen_by: seenBy } : {}) }, comments };
      return { content: [{ type: "text", text: JSON.stringify(combined, null, 2) }] };
    }

    if (toolName === "post_issue_comment") {
      const issueId = String(args.issue_id || "").trim();
      const rawContent = String(args.content || "");
      const parentCommentId = args.parent_comment_id ? String(args.parent_comment_id) : undefined;
      const attachments = Array.isArray(args.attachments) ? args.attachments.map(String).filter((p) => p.length > 0) : [];
      if (!issueId) {
        return { content: [{ type: "text", text: "issue_id is required" }], isError: true };
      }
      if (!rawContent && attachments.length === 0) {
        return { content: [{ type: "text", text: "content or attachments is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      let content = interpretEscapes(rawContent);
      if (attachments.length > 0) {
        const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);
        const uploaded = await uploadAttachments({
          apiKey,
          orgScope: scope.orgScope,
          storageBaseUrl,
          attachmentPaths: attachments,
          allowedRoots: resolveAuthorizedWorkspaceRoots(),
          debug,
        });
        content = appendAttachmentsToContent(content, uploaded);
      }
      const result = await createIssueComment({ apiKey, apiBaseUrl, issueId, content, parentCommentId, orgScope: scope.orgScope, debug });
      return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
    }

    if (toolName === "create_issue") {
      const rawTitle = String(args.title || "").trim();
      if (!rawTitle) {
        return { content: [{ type: "text", text: "title is required" }], isError: true };
      }
      const title = interpretEscapes(rawTitle);
      const rawDescription = args.description ? String(args.description) : undefined;
      let description = rawDescription ? interpretEscapes(rawDescription) : undefined;
      const projectId = args.project_id !== undefined ? Number(args.project_id) : undefined;
      const labels = Array.isArray(args.labels) ? args.labels.map(String) : undefined;
      // Fail closed on a malformed flag rather than silently creating a
      // customer-visible issue out of staff-internal content.
      const hiddenArg = parseHiddenArg(args.is_hidden);
      if (hiddenArg.error) return hiddenArg.error;
      const hidden = hiddenArg.value === true;
      const attachments = Array.isArray(args.attachments) ? args.attachments.map(String).filter((p) => p.length > 0) : [];
      // org_id from args, falling back to config ONLY for a per-org token.
      // Under a global token the fallback is removed entirely (issue #250) --
      // creating in a silently-defaulted org is the bug that issue reports.
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const orgId = scope.orgId;
      // Note: orgId=0 is technically valid (though unlikely), so don't use falsy check
      if (orgId === undefined || orgId === null || Number.isNaN(orgId)) {
        return { content: [{ type: "text", text: "org_id is required. Either provide it as a parameter or run 'pgai auth' to set it in config." }], isError: true };
      }
      if (attachments.length > 0) {
        const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);
        const uploaded = await uploadAttachments({
          apiKey,
          orgScope: scope.orgScope,
          storageBaseUrl,
          attachmentPaths: attachments,
          allowedRoots: resolveAuthorizedWorkspaceRoots(),
          debug,
        });
        description = appendAttachmentsToContent(description ?? "", uploaded);
      }
      const result = await createIssue({ apiKey, apiBaseUrl, title, orgId, orgScope: scope.orgScope, description, projectId, labels, hidden, debug });
      return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
    }

    if (toolName === "update_issue") {
      const issueId = String(args.issue_id || "").trim();
      if (!issueId) {
        return { content: [{ type: "text", text: "issue_id is required" }], isError: true };
      }
      const rawTitle = args.title !== undefined ? String(args.title) : undefined;
      const title = rawTitle !== undefined ? interpretEscapes(rawTitle) : undefined;
      const rawDescription = args.description !== undefined ? String(args.description) : undefined;
      let description = rawDescription !== undefined ? interpretEscapes(rawDescription) : undefined;
      const status = args.status !== undefined ? Number(args.status) : undefined;
      const labels = Array.isArray(args.labels) ? args.labels.map(String) : undefined;
      const hiddenArg = parseHiddenArg(args.is_hidden);
      if (hiddenArg.error) return hiddenArg.error;
      const hidden = hiddenArg.value;
      // notify: like is_hidden, a real boolean or absent; only with is_hidden=false.
      if (args.notify !== undefined && args.notify !== null && typeof args.notify !== "boolean") {
        return { content: [{ type: "text", text: "notify must be a boolean" }], isError: true };
      }
      const notify = args.notify === true;
      if (notify && hidden !== false) {
        return { content: [{ type: "text", text: "notify works only with is_hidden=false (it notifies when the issue becomes visible)" }], isError: true };
      }
      const attachments = Array.isArray(args.attachments) ? args.attachments.map(String).filter((p) => p.length > 0) : [];
      // Validate that at least one update field is provided (attachments alone counts)
      if (title === undefined && description === undefined && status === undefined && labels === undefined && hidden === undefined && attachments.length === 0) {
        return { content: [{ type: "text", text: "At least one field to update is required (title, description, status, labels, is_hidden, or attachments)" }], isError: true };
      }
      // Validate status value if provided (check for NaN and valid values)
      if (status !== undefined && (Number.isNaN(status) || (status !== 0 && status !== 1))) {
        return { content: [{ type: "text", text: "status must be 0 (open) or 1 (closed)" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      // A notify the platform would refuse is refused before any upload.
      if (notify && attachments.length > 0) {
        await checkNotifyPossible({ apiKey, apiBaseUrl, issueId, orgScope: scope.orgScope, debug });
      }
      if (attachments.length > 0) {
        // If the caller did not supply a new description, fetch the existing one
        // and append to it so "add a screenshot to issue X" is one round-trip
        // for the agent. Same race-window tradeoff as the CLI flag.
        if (description === undefined) {
          const existing = await fetchIssue({ apiKey, apiBaseUrl, issueId, orgScope: scope.orgScope, debug });
          if (!existing) {
            return { content: [{ type: "text", text: `Issue not found: ${issueId}` }], isError: true };
          }
          description = (existing as { description?: string | null }).description ?? "";
        }
        const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);
        const uploaded = await uploadAttachments({
          apiKey,
          orgScope: scope.orgScope,
          storageBaseUrl,
          attachmentPaths: attachments,
          allowedRoots: resolveAuthorizedWorkspaceRoots(),
          debug,
        });
        description = appendAttachmentsToContent(description, uploaded);
      }
      const result = await updateIssue({ apiKey, apiBaseUrl, issueId, title, description, status, labels, hidden, notify, orgScope: scope.orgScope, debug });
      const content = [{ type: "text", text: JSON.stringify(result, null, 2) }];
      if (result.notify) content.push({ type: "text", text: describeNotifyOutcome(result.notify) });
      return { content };
    }

    if (toolName === "update_issue_comment") {
      const commentId = String(args.comment_id || "").trim();
      const rawContent = String(args.content || "");
      const attachments = Array.isArray(args.attachments) ? args.attachments.map(String).filter((p) => p.length > 0) : [];
      if (!commentId) {
        return { content: [{ type: "text", text: "comment_id is required" }], isError: true };
      }
      if (!rawContent.trim() && attachments.length === 0) {
        return { content: [{ type: "text", text: "content or attachments is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      let content = interpretEscapes(rawContent);
      if (attachments.length > 0) {
        const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);
        const uploaded = await uploadAttachments({
          apiKey,
          orgScope: scope.orgScope,
          storageBaseUrl,
          attachmentPaths: attachments,
          allowedRoots: resolveAuthorizedWorkspaceRoots(),
          debug,
        });
        content = appendAttachmentsToContent(content, uploaded);
      }
      const result = await updateIssueComment({ apiKey, apiBaseUrl, commentId, content, orgScope: scope.orgScope, debug });
      return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
    }

    if (toolName === "upload_file") {
      const filePath = String(args.path || "").trim();
      if (!filePath) {
        return { content: [{ type: "text", text: "path is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);
      const result = await uploadFile({
        apiKey,
        orgScope: scope.orgScope,
        storageBaseUrl,
        filePath,
        allowedRoots: resolveAuthorizedWorkspaceRoots(),
        debug,
      });
      const markdown = buildMarkdownLink(result.url, storageBaseUrl, result.metadata.originalName);
      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                success: result.success,
                url: result.url,
                markdown,
                metadata: result.metadata,
                requestId: result.requestId,
              },
              null,
              2
            ),
          },
        ],
      };
    }

    if (toolName === "download_file") {
      const fileUrl = String(args.url || "").trim();
      const outputPath = args.output_path !== undefined ? String(args.output_path) : undefined;
      if (args.overwrite !== undefined && typeof args.overwrite !== "boolean") {
        return { content: [{ type: "text", text: "overwrite must be a boolean" }], isError: true };
      }
      const allowOverwrite = args.overwrite === true;
      if (!fileUrl) {
        return { content: [{ type: "text", text: "url is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);
      const result = await downloadFile({
        apiKey,
        orgScope: scope.orgScope,
        storageBaseUrl,
        fileUrl,
        outputPath,
        allowedRoots: resolveAuthorizedWorkspaceRoots(),
        exclusive: true,
        allowOverwrite,
        debug,
      });
      return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
    }

    // Action Items Tools
    if (toolName === "view_action_item") {
      // Support both single ID and array of IDs
      let actionItemIds: string[];
      if (Array.isArray(args.action_item_ids)) {
        actionItemIds = args.action_item_ids.map((id: unknown) => String(id).trim()).filter((id: string) => id);
      } else if (args.action_item_id) {
        actionItemIds = [String(args.action_item_id).trim()];
      } else {
        actionItemIds = [];
      }
      if (actionItemIds.length === 0) {
        return { content: [{ type: "text", text: "action_item_id or action_item_ids is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const actionItems = await fetchActionItem({ apiKey, apiBaseUrl, actionItemIds, orgScope: scope.orgScope, debug });
      if (actionItems.length === 0) {
        return { content: [{ type: "text", text: "Action item(s) not found" }], isError: true };
      }
      return { content: [{ type: "text", text: JSON.stringify(actionItems, null, 2) }] };
    }

    if (toolName === "list_action_items") {
      const issueId = String(args.issue_id || "").trim();
      if (!issueId) {
        return { content: [{ type: "text", text: "issue_id is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const actionItems = await fetchActionItems({ apiKey, apiBaseUrl, issueId, orgScope: scope.orgScope, debug });
      return { content: [{ type: "text", text: JSON.stringify(actionItems, null, 2) }] };
    }

    if (toolName === "create_action_item") {
      const issueId = String(args.issue_id || "").trim();
      const rawTitle = String(args.title || "").trim();
      if (!issueId) {
        return { content: [{ type: "text", text: "issue_id is required" }], isError: true };
      }
      if (!rawTitle) {
        return { content: [{ type: "text", text: "title is required" }], isError: true };
      }
      const title = interpretEscapes(rawTitle);
      const rawDescription = args.description ? String(args.description) : undefined;
      const description = rawDescription ? interpretEscapes(rawDescription) : undefined;
      const sqlAction = args.sql_action !== undefined ? String(args.sql_action) : undefined;
      const configs = Array.isArray(args.configs) ? args.configs as ConfigChange[] : undefined;
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const result = await createActionItem({ apiKey, apiBaseUrl, issueId, title, description, sqlAction, configs, orgScope: scope.orgScope, debug });
      return { content: [{ type: "text", text: JSON.stringify({ id: result }, null, 2) }] };
    }

    if (toolName === "update_action_item") {
      const actionItemId = String(args.action_item_id || "").trim();
      if (!actionItemId) {
        return { content: [{ type: "text", text: "action_item_id is required" }], isError: true };
      }
      const rawTitle = args.title !== undefined ? String(args.title) : undefined;
      const title = rawTitle !== undefined ? interpretEscapes(rawTitle) : undefined;
      const rawDescription = args.description !== undefined ? String(args.description) : undefined;
      const description = rawDescription !== undefined ? interpretEscapes(rawDescription) : undefined;
      // A real boolean only: Boolean("false") would mark the item done (postgresai#597).
      let isDone: boolean | undefined;
      let clearConfigs: boolean | undefined;
      try {
        isDone = boolArg(args, "is_done");
        clearConfigs = boolArg(args, "clear_configs");
      } catch (err) {
        return { content: [{ type: "text", text: err instanceof Error ? err.message : String(err) }], isError: true };
      }
      const status = args.status !== undefined ? String(args.status) : undefined;
      const statusReason = args.status_reason !== undefined ? String(args.status_reason) : undefined;
      // `pgai issues update-action-item --sql-action / --config / --clear-configs`: "" clears the SQL; configs replace all.
      const sqlAction = args.sql_action !== undefined && args.sql_action !== null ? String(args.sql_action) : undefined;
      let configs: ConfigChange[] | undefined;
      if (args.configs !== undefined && args.configs !== null) {
        const ok = Array.isArray(args.configs) && args.configs.every((c) =>
          !!c && typeof c === "object" && typeof (c as ConfigChange).parameter === "string" && (c as ConfigChange).parameter.trim() !== "" && typeof (c as ConfigChange).value === "string");
        if (!ok) return { content: [{ type: "text", text: "configs must be an array of { parameter, value } strings" }], isError: true };
        configs = (args.configs as ConfigChange[]).map((c) => ({ parameter: c.parameter, value: c.value }));
      }
      if (clearConfigs && configs?.length) {
        return { content: [{ type: "text", text: "Pass configs or clear_configs: true, not both" }], isError: true };
      }
      if (clearConfigs) configs = [];

      // Validate that at least one update field is provided
      if (title === undefined && description === undefined &&
          isDone === undefined && status === undefined && statusReason === undefined && sqlAction === undefined && configs === undefined) {
        return { content: [{ type: "text", text: "At least one field to update is required (title, description, is_done, status, status_reason, sql_action, configs, or clear_configs)" }], isError: true };
      }

      // Validate status value if provided
      if (status !== undefined && !["waiting_for_approval", "approved", "rejected"].includes(status)) {
        return { content: [{ type: "text", text: "status must be 'waiting_for_approval', 'approved', or 'rejected'" }], isError: true };
      }

      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      await updateActionItem({ apiKey, apiBaseUrl, actionItemId, title, description, isDone, status, statusReason, sqlAction, configs, orgScope: scope.orgScope, debug });
      return { content: [{ type: "text", text: JSON.stringify({ success: true }, null, 2) }] };
    }

    // Reports Tools
    if (toolName === "list_reports") {
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const projectId = args.project_id !== undefined ? Number(args.project_id) : undefined;
      const status = args.status ? String(args.status) : undefined;
      // As `pgai reports list --limit`: a whole number kept within 1..100 (default 20).
      let limit: number | undefined;
      if (args.limit !== undefined && args.limit !== null) {
        const n = Math.trunc(Number(args.limit));
        limit = Number.isNaN(n) ? 20 : Math.max(1, Math.min(n, 100));
      }
      let kind: ReportKind | undefined;
      if (args.kind !== undefined && args.kind !== null) {
        if (args.kind !== "checkup" && args.kind !== "health") {
          return { content: [{ type: "text", text: "kind must be 'checkup' (checkup reports) or 'health' (Database health collections)" }], isError: true };
        }
        kind = args.kind;
      }
      const all = args.all === true;
      if (all && args.before_date) {
        return { content: [{ type: "text", text: "all and before_date cannot be used together" }], isError: true };
      }
      const beforeDate = args.before_date ? parseFlexibleDate(String(args.before_date)) : undefined;
      let reports;
      try {
        if (all) {
          reports = await fetchAllReports({ apiKey, apiBaseUrl, orgScope: scope.orgScope, projectId, status, kind, limit, debug });
        } else {
          reports = await fetchReports({ apiKey, apiBaseUrl, orgScope: scope.orgScope, projectId, status, kind, limit, beforeDate, debug });
        }
      } catch (err) {
        if (err instanceof ReportKindUnsupportedError) {
          return { content: [{ type: "text", text: "kind needs a newer PostgresAI API: call list_reports without kind to list all reports" }], isError: true };
        }
        throw err;
      }
      return { content: [{ type: "text", text: JSON.stringify(reports, null, 2) }] };
    }

    if (toolName === "list_report_files") {
      const reportId = args.report_id !== undefined ? Number(args.report_id) : undefined;
      if (reportId !== undefined && isNaN(reportId)) {
        return { content: [{ type: "text", text: "report_id must be a number" }], isError: true };
      }
      const type = args.type ? String(args.type) as "json" | "md" : "json";
      const checkId = args.check_id ? String(args.check_id) : undefined;
      if (reportId === undefined && !checkId) {
        return { content: [{ type: "text", text: "Either report_id or check_id is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const files = await fetchReportFiles({ apiKey, apiBaseUrl, orgScope: scope.orgScope, reportId, type, checkId, debug });
      return { content: [{ type: "text", text: JSON.stringify(files, null, 2) }] };
    }

    if (toolName === "get_report_data") {
      const reportId = args.report_id !== undefined ? Number(args.report_id) : undefined;
      if (reportId !== undefined && isNaN(reportId)) {
        return { content: [{ type: "text", text: "report_id must be a number" }], isError: true };
      }
      const type = args.type ? String(args.type) as "json" | "md" : "json";
      const checkId = args.check_id ? String(args.check_id) : undefined;
      if (reportId === undefined && !checkId) {
        return { content: [{ type: "text", text: "Either report_id or check_id is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const files = await fetchReportFileData({ apiKey, apiBaseUrl, orgScope: scope.orgScope, reportId, type, checkId, debug });
      return { content: [{ type: "text", text: JSON.stringify(files, null, 2) }] };
    }

    if (toolName === "joe_add_query") {
      for (const key of ["project", "plan", "stats", "pg_version", "tables", "raw_context", "comment"]) {
        if (args[key] === null) delete args[key];
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      if (typeof args.query !== "string" || !args.query.trim()) {
        throw new Error("query must be a non-empty SQL string.");
      }
      const projectRaw =
        args.project !== undefined
          ? String(args.project).trim()
          : !config.isGlobalTokenValue(apiKey) && cfg.defaultProject
            ? cfg.defaultProject.trim()
            : "";
      if (!projectRaw) {
        throw new Error("project is required.");
      }
      let tables: JoeTableContext[] | string | undefined;
      if (args.tables !== undefined) {
        if (Array.isArray(args.tables)) {
          tables = args.tables as JoeTableContext[];
        } else if (typeof args.tables === "string") {
          tables = args.tables;
        } else {
          throw new Error("tables must be an array of table metadata objects or a raw context string.");
        }
      }
      const planArg =
        args.plan === undefined
          ? undefined
          : typeof args.plan === "string"
            ? args.plan
            : typeof args.plan === "object"
              ? JSON.stringify(args.plan)
              : String(args.plan);
      const result = await addJoeQuery({
        apiKey,
        apiBaseUrl,
        uiBaseUrl,
        project: projectRaw,
        query: args.query,
        plan: planArg,
        stats: args.stats !== undefined ? String(args.stats) : undefined,
        comment: args.comment !== undefined ? String(args.comment) : undefined,
        pgVersion: args.pg_version !== undefined ? String(args.pg_version) : undefined,
        tables,
        rawContext: args.raw_context !== undefined ? String(args.raw_context) : undefined,
        source: "agent",
        orgId: scope.orgId,
        orgScope: scope.orgScope,
        debug,
      });
      return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
    }

    if (toolName === "joe_explain") {
      for (const key of ["mode", "project", "instance_id", "budget_seconds"]) {
        if (args[key] === null) delete args[key];
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      if (typeof args.query !== "string" || !args.query.trim()) {
        throw new Error("query must be a non-empty SQL statement.");
      }
      const mode = args.mode === undefined ? "explain" : String(args.mode);
      if (mode !== "explain" && mode !== "plan") {
        throw new Error("mode must be 'explain' or 'plan'.");
      }
      const project =
        args.project !== undefined
          ? (() => {
              if (typeof args.project !== "string" || !args.project.trim()) {
                throw new Error("project must be a non-empty string.");
              }
              return args.project.trim();
            })()
          : undefined;
      const instanceId =
        args.instance_id !== undefined
          ? (() => {
              if (typeof args.instance_id === "string") {
                if (!args.instance_id.trim()) throw new Error("instance_id must be a non-empty string.");
                return args.instance_id.trim();
              }
              if (typeof args.instance_id === "number" && Number.isSafeInteger(args.instance_id)) {
                return String(args.instance_id);
              }
              throw new Error("instance_id must be a numeric string.");
            })()
          : undefined;
      if (!!project === !!instanceId) {
        throw new Error("Pass exactly one of project or instance_id.");
      }
      let budgetMs: number | undefined;
      if (args.budget_seconds !== undefined) {
        const s = Number(args.budget_seconds);
        if (!Number.isFinite(s) || s < 0 || s > 3600) {
          throw new Error("budget_seconds must be a finite number between 0 and 3600.");
        }
        budgetMs = s * 1000;
      }
      const outcome = await executeJoeCommand({
        apiKey,
        apiBaseUrl,
        command: mode,
        project,
        instanceId,
        input: { arg: args.query },
        orgId: scope.orgId,
        orgScope: scope.orgScope,
        budgetMs,
        debug,
      });
      if (outcome.budgetExpired) {
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(
                {
                  command_id: outcome.commandId,
                  status: outcome.status,
                  budget_expired: true,
                  resume: `pgai joe result ${outcome.commandId}`,
                  message: "Command still running; call joe_result with this command_id.",
                },
                null,
                2
              ),
            },
          ],
        };
      }
      if (outcome.status === "error") {
        const payload = withJoePlanInsights(
          outcome.output ?? { command_id: outcome.commandId, status: "error" as const, error: "command failed" }
        );
        return { content: [{ type: "text", text: JSON.stringify(payload, null, 2) }], isError: true };
      }
      if (!outcome.output) {
        return { content: [{ type: "text", text: `command ${outcome.commandId} ok but output is empty` }], isError: true };
      }
      return { content: [{ type: "text", text: JSON.stringify(withJoePlanInsights(outcome.output), null, 2) }] };
    }

    if (toolName === "joe_result") {
      for (const key of ["format"]) {
        if (args[key] === null) delete args[key];
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      if (typeof args.command_id !== "string" || !args.command_id.trim()) {
        throw new Error("command_id must be a non-empty string.");
      }
      const format = args.format === undefined ? "json" : String(args.format);
      if (format !== "json" && format !== "llm") {
        throw new Error("format must be 'json' or 'llm'.");
      }
      const output = await getCommandOutput({
        apiKey,
        apiBaseUrl,
        commandId: args.command_id.trim(),
        orgScope: scope.orgScope,
        debug,
      });
      if (output.status === "error") {
        return { content: [{ type: "text", text: JSON.stringify(withJoePlanInsights(output), null, 2) }], isError: true };
      }
      if (output.status === "ok" && format === "llm") {
        const markdown = formatJoeOutputForLLM(output);
        return { content: [{ type: "text", text: markdown ?? formatJoeOutput(output) }] };
      }
      return { content: [{ type: "text", text: JSON.stringify(withJoePlanInsights(output), null, 2) }] };
    }

    // Cliffs & Walls + unified monitoring query tools
    const VALID_CLOUD_PLATFORMS = new Set<CloudPlatform>([
      "aws_rds",
      "aws_aurora",
      "gcp_cloudsql",
      "supabase",
      "azure_flex",
      "self_hosted",
    ]);
    const parsePlatformArg = (raw: unknown): { value?: CloudPlatform; error?: string } => {
      if (raw === undefined || raw === null) return {};
      const s = String(raw).trim();
      if (!s) return {};
      if (!VALID_CLOUD_PLATFORMS.has(s as CloudPlatform)) {
        return { error: `Invalid platform '${s}'. Allowed: ${[...VALID_CLOUD_PLATFORMS].join(", ")}` };
      }
      return { value: s as CloudPlatform };
    };

    const parseAsOfArg = (
      raw: unknown,
      parseTs: (input: string | number) => number | null,
    ): { value?: number; error?: string } => {
      if (raw === undefined || raw === null) return {};
      if (typeof raw === "string" && !raw.trim()) return {};
      const parsed =
        typeof raw === "number" || typeof raw === "string" ? parseTs(raw) : null;
      if (parsed === null) {
        return {
          error: `Invalid as_of '${String(raw)}'. Expected a past ISO-8601 time (e.g. 2026-12-09T20:16:00Z; no offset = UTC) or Unix epoch seconds/ms.`,
        };
      }
      return { value: parsed };
    };

    if (toolName === "list_walls_and_cliffs") {
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const project = args.project !== undefined ? String(args.project) : undefined;
      const instanceId = args.instance_id !== undefined ? String(args.instance_id) : undefined;
      if (!project && !instanceId) {
        return { content: [{ type: "text", text: "Either project or instance_id is required" }], isError: true };
      }
      const plat = parsePlatformArg(args.platform);
      if (plat.error) return { content: [{ type: "text", text: plat.error }], isError: true };
      const { collectMonitoringCliffsReport, parseAsOfTimestamp } = await import("./cliffs");
      const asOf = parseAsOfArg(args.as_of, parseAsOfTimestamp);
      if (asOf.error) return { content: [{ type: "text", text: asOf.error }], isError: true };
      const rawDays = args.history_days !== undefined ? Number(args.history_days) : 30;
      const historyDays = Number.isFinite(rawDays) ? Math.max(7, Math.min(Math.round(rawDays), 180)) : 30;
      const report = await collectMonitoringCliffsReport({
        apiKey,
        apiBaseUrl,
        project,
        instanceId,
        orgId: scope.orgId,
        orgScope: scope.orgScope,
        historyDays,
        asOf: asOf.value,
        platform: plat.value,
        includeConePoints: Boolean(args.include_cone_points),
        signal: extra?.signal,
      });
      const includeSafe = args.include_safe === true;
      const filtered = includeSafe
        ? report
        : {
            ...report,
            items: report.items.filter((i) => i.status !== "safe" && i.status !== "unknown"),
          };
      return { content: [{ type: "text", text: JSON.stringify(filtered, null, 2) }] };
    }

    if (toolName === "inspect_wall_or_cliff") {
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const itemId = String(args.item_id ?? "").trim();
      if (!itemId) {
        return { content: [{ type: "text", text: "item_id is required" }], isError: true };
      }
      const project = args.project !== undefined ? String(args.project) : undefined;
      const instanceId = args.instance_id !== undefined ? String(args.instance_id) : undefined;
      if (!project && !instanceId) {
        return { content: [{ type: "text", text: "Either project or instance_id is required" }], isError: true };
      }
      const plat = parsePlatformArg(args.platform);
      if (plat.error) return { content: [{ type: "text", text: plat.error }], isError: true };
      const { collectMonitoringCliffsReport, parseAsOfTimestamp } = await import("./cliffs");
      const asOf = parseAsOfArg(args.as_of, parseAsOfTimestamp);
      if (asOf.error) return { content: [{ type: "text", text: asOf.error }], isError: true };
      const rawDays = args.history_days !== undefined ? Number(args.history_days) : 30;
      const historyDays = Number.isFinite(rawDays) ? Math.max(7, Math.min(Math.round(rawDays), 180)) : 30;
      const report = await collectMonitoringCliffsReport({
        apiKey,
        apiBaseUrl,
        project,
        instanceId,
        orgId: scope.orgId,
        orgScope: scope.orgScope,
        historyDays,
        asOf: asOf.value,
        platform: plat.value,
        includeConePoints: true,
        signal: extra?.signal,
      });
      const needle = itemId.toLowerCase();
      const exact = report.items.find((i) => i.id.toLowerCase() === needle);
      const prefixMatches = exact
        ? [exact]
        : report.items.filter((i) => i.id.toLowerCase().startsWith(needle + "_"));
      if (prefixMatches.length !== 1) {
        const hint =
          prefixMatches.length > 1
            ? `Ambiguous item_id '${itemId}'. Matches: ${prefixMatches.map((i) => i.id).join(", ")}`
            : `Unknown item_id '${itemId}'. Available: ${report.items.map((i) => i.id).join(", ")}`;
        return {
          content: [{ type: "text", text: hint }],
          isError: true,
        };
      }
      const payload =
        report.is_historical_snapshot || (report.warnings && report.warnings.length > 0)
          ? {
              ...prefixMatches[0],
              ...(report.data_as_of_ms !== undefined ? { data_as_of_ms: report.data_as_of_ms } : {}),
              ...(report.is_historical_snapshot
                ? { is_historical_snapshot: true, snapshot_note: report.snapshot_note }
                : {}),
              ...(report.warnings && report.warnings.length > 0 ? { warnings: report.warnings } : {}),
            }
          : prefixMatches[0];
      return { content: [{ type: "text", text: JSON.stringify(payload, null, 2) }] };
    }

    if (toolName === "simulate_upgrade_cliffs") {
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const targetPg = Number(String(args.target_pg_version ?? "").replace(/^pg/i, ""));
      if (!Number.isInteger(targetPg) || targetPg < 14 || targetPg > 25) {
        return { content: [{ type: "text", text: "target_pg_version must be an integer Postgres major version (e.g., 18 or 19)" }], isError: true };
      }
      const project = args.project !== undefined ? String(args.project) : undefined;
      const instanceId = args.instance_id !== undefined ? String(args.instance_id) : undefined;
      if (!project && !instanceId) {
        return { content: [{ type: "text", text: "Either project or instance_id is required" }], isError: true };
      }
      const { collectMonitoringCliffsReport, parseAsOfTimestamp, simulateUpgrade } = await import("./cliffs");
      const asOf = parseAsOfArg(args.as_of, parseAsOfTimestamp);
      if (asOf.error) return { content: [{ type: "text", text: asOf.error }], isError: true };
      const report = await collectMonitoringCliffsReport({
        apiKey,
        apiBaseUrl,
        project,
        instanceId,
        orgId: scope.orgId,
        orgScope: scope.orgScope,
        historyDays: 7,
        asOf: asOf.value,
        signal: extra?.signal,
      });
      const sim = simulateUpgrade(report.items, report.target.pg_major, targetPg);
      const payload =
        report.is_historical_snapshot || (report.warnings && report.warnings.length > 0)
          ? {
              ...sim,
              ...(report.data_as_of_ms !== undefined ? { data_as_of_ms: report.data_as_of_ms } : {}),
              ...(report.is_historical_snapshot
                ? { is_historical_snapshot: true, snapshot_note: report.snapshot_note }
                : {}),
              ...(report.warnings && report.warnings.length > 0 ? { warnings: report.warnings } : {}),
            }
          : sim;
      return { content: [{ type: "text", text: JSON.stringify(payload, null, 2) }] };
    }

    if (toolName === "query_monitoring") {
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const query = String(args.query ?? "").trim();
      if (!query) {
        return { content: [{ type: "text", text: "query is required" }], isError: true };
      }
      if (query.length > 32768) {
        return { content: [{ type: "text", text: "query exceeds maximum length (32768 bytes)" }], isError: true };
      }
      const project = args.project !== undefined ? String(args.project) : undefined;
      const instanceId =
        args.instance_id !== undefined
          ? String(args.instance_id)
          : project
            ? await resolveMonitoringInstanceId({
                apiKey,
                apiBaseUrl,
                project,
                orgId: scope.orgId,
                orgScope: scope.orgScope,
              })
            : "";
      if (!instanceId) {
        return { content: [{ type: "text", text: "Either project or instance_id is required" }], isError: true };
      }
      const { detectMonitoringDialect, runMonitoringQuery } = await import("./cliffs/monitoring-query");
      const requestedDialect = args.dialect ? String(args.dialect) : "auto";
      const dialect =
        requestedDialect === "sql" || requestedDialect === "v4_sql"
          ? "v4_sql"
          : requestedDialect === "promql" || requestedDialect === "v3_promql"
            ? "v3_promql"
            : await detectMonitoringDialect(apiKey, instanceId, { apiBaseUrl, orgScope: scope.orgScope, signal: extra?.signal });
      if (dialect === "v4_sql") {
        // Defense-in-depth client guard (server-side pgai-mon also enforces read-only SELECT-only DuckDB)
        const stripped = query.replace(/^(\s*--[^\n]*\n|\s*\/\*[\s\S]*?\*\/\s*)*/g, "");
        if (!/^(select|with)\b/i.test(stripped) || /\b(copy|attach|detach|install|load|pragma|set|call|create|drop|insert|update|delete|alter|read_csv|read_parquet|read_json|read_text|glob|httpfs)\b/i.test(stripped)) {
          return {
            content: [{ type: "text", text: "query_monitoring SQL must be a read-only SELECT/WITH query over monitoring tables/macros" }],
            isError: true,
          };
        }
      }
      const kind =
        dialect === "v4_sql"
          ? "sql"
          : args.start && args.end
            ? "promql_range"
            : "promql_instant";
      const output = await runMonitoringQuery(
        apiKey,
        {
          instanceId,
          kind,
          query,
          at: args.at ? String(args.at) : undefined,
          start: args.start ? String(args.start) : undefined,
          end: args.end ? String(args.end) : undefined,
          stepS: args.step_s !== undefined ? Number(args.step_s) : undefined,
        },
        { apiBaseUrl, orgScope: scope.orgScope, signal: extra?.signal },
      );
      return { content: [{ type: "text", text: JSON.stringify(output, null, 2) }], isError: Boolean(output.error) };
    }

    throw new Error(`Unknown tool: ${toolName}`);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    // The platform's own words, as the CLI prints them (errorText: no "HTTP 409 - Request failed" prefix).
    if (DEPLOY_SURFACE_TOOLS.has(toolName)) return failedReply(errorText(err));
    return { content: [{ type: "text", text: message }], isError: true };
  }
}

/**
 * The 18 DBLab + Joe tools (./dblab-mcp) on the stdio server, with the CLI's
 * own API key. `backend` is injectable for tests.
 */
export async function handleDblabMcpToolCall(
  req: McpToolRequest,
  rootOpts?: RootOptsLike,
  extra?: { debug?: boolean; backend?: DblabMcpBackend }
): Promise<McpToolResponse> {
  const reqArgs = (req.params.arguments ?? {}) as Record<string, unknown>;
  if (
    req.params.name === "joe_explain" &&
    reqArgs.mode !== undefined &&
    reqArgs.mode !== null &&
    reqArgs.mode !== "explain"
  ) {
    const modeStr = String(reqArgs.mode);
    return {
      content: [
        {
          type: "text",
          text:
            modeStr === "plan"
              ? "mode='plan' (estimate-only EXPLAIN) cannot be combined with DBLab clone/DSN pass options (clone_id, dsn, cold_passes, warm_passes, jwt_claims, role, include_plan). Omit those DBLab options for estimate-only mode='plan', or use mode='explain'."
              : "mode must be 'explain' or 'plan'.",
        },
      ],
      isError: true,
    };
  }
  const cfg = config.readConfig();
  const { apiBaseUrl, uiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
  const debug = Boolean(reqArgs.debug ?? extra?.debug);
  let backend = extra?.backend;
  if (!backend) {
    const explicitApiKey = (rootOpts?.apiKey || process.env.PGAI_API_KEY || "").toString().trim();
    const apiKey = (explicitApiKey || cfg.apiKey || "").toString().trim();
    const directEngineUrl = (process.env.DBLAB_ENGINE_URL || "").trim();
    const directToken = (process.env.DBLAB_TOKEN || "").trim() || null;
    // joe_optimize format is pure; unbound local-DSN joe_explain/joe_exec requires explicit PGAI_ALLOW_UNBOUND_DSN=1.
    const pure = req.params.name === "joe_optimize" && reqArgs.action === "format";
    const localDsnJoe =
      process.env.PGAI_ALLOW_UNBOUND_DSN === "1" &&
      (req.params.name === "joe_explain" || req.params.name === "joe_exec") &&
      typeof reqArgs.dsn === "string" &&
      reqArgs.dsn.trim() !== "" &&
      !reqArgs.clone_id;
    // Explicit DBLAB_ENGINE_URL takes precedence over saved config apiKey unless --api-key / PGAI_API_KEY is explicitly provided.
    if (directEngineUrl && !explicitApiKey) {
      try {
        backend = createDirectEngineBackend({ engineUrl: directEngineUrl, token: directToken, debug });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        return {
          content: [{ type: "text", text: JSON.stringify({ ok: false, error: msg }) }],
          isError: true,
        };
      }
    } else if (!apiKey && !pure && !localDsnJoe) {
      return {
        content: [{ type: "text", text: JSON.stringify({ ok: false, error: "API key is required", hint: "pgai auth, set PGAI_API_KEY, or set DBLAB_ENGINE_URL + DBLAB_TOKEN for a direct engine" }) }],
        isError: true,
      };
    } else if (apiKey) {
      const scope = resolveMcpOrgScope(reqArgs, apiKey, cfg);
      if (scope.error) return scope.error;
      backend = createPlatformBackend({
        apiKey,
        apiBaseUrl,
        orgId: scope.orgId,
        orgScope: scope.orgScope,
        debug,
      });
    } else {
      backend = createPlatformBackend({ apiKey, apiBaseUrl, orgId: configOrgIdForBody(apiKey, cfg.orgId), debug });
    }
  }
  return handleDblabToolCall(req, { backend, uiBaseUrl });
}

/** The tools tools/list returns (also read by the CLI parity test and the README check, postgresai#597). */
export function mcpTools() {
  return [
    {
      name: "orgs_list",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "List organizations the current PostgresAI API token can reach (same as `pgai orgs --json`). Returns a JSON array with org_id, alias, name, and is_active. Call this first with a global token to discover valid org_id values for organization-scoped tools.",
      inputSchema: {
        type: "object",
        properties: {
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "mon_sql",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: "Run one read-only DuckDB SELECT against a Monitoring v4 (pgai-mon) telemetry store, not the production database. Discover views with duckdb_views() and metrics with metric_dict; query samples with pgai_samples(...), counter rates with prom_rate/prom_increase_pure, and query names with query_text_names (for a few statements, pgai_query_text_names([ids]) reads only those and needs far less memory; older boxes do not have it). Returns lossless JSON with columns, rows and truncated; remote results have a 1 MB budget, so aggregate or add SQL LIMIT. Requires exactly one project (from list_projects) or instance_id (from list_monitoring_instances). An unknown_kind failure means the monitoring box still runs Monitoring v3 (VictoriaMetrics), which mon_sql cannot query: tell the user that PostgresAI support upgrades it to v4.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          query: { type: "string", minLength: 1, description: "One read-only DuckDB SELECT or WITH ... SELECT; enforced by pgai-mon." },
          project: { type: "string", minLength: 1, description: "Project ID, alias or name (list_projects); not with instance_id." },
          instance_id: { type: "string", minLength: 1, description: "Monitoring instance UUID (list_monitoring_instances); not with project." },
          limit: { type: "integer", minimum: 1, description: "Optional cap on returned rows; absent preserves the CLI result. Does not reduce remote work: use SQL LIMIT for that." },
          timeout_seconds: { type: "integer", minimum: 1, maximum: 1800, description: "Wait budget in seconds; default matches CLI poll pacing (11 minutes if unavailable)." },
        },
        required: ["query"],
        additionalProperties: false,
      },
    },
    {
      name: "mon_dashboard",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: "Inspect a Monitoring v4 dashboard or single panel by Console URL or instance/uid/panel flags (defaults: 6h window, first dashboard, up to 12 panels, top 8 series). Hits the platform result cache when recently viewed, and returns baseline (p50), peak with exact UTC timestamp, server-filled DuckDB SQL for mon_sql follow-ups, plus a downsampled timeline and sibling panel IDs when focused on one panel. Organization: an explicit org_id first, then PGAI_ORG / PGAI_ORG_ID set for this MCP server, then the alias in url, then the stored org. project is from list_projects, instance_id from list_monitoring_instances.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          url: { type: "string", minLength: 1, description: "Console monitoring dashboard URL (carries org, instance UUID, dashboard uid, from/to, var-* filters, and optional panel=<id>)." },
          project: { type: "string", minLength: 1, description: "Project ID, alias or name (when url and instance_id are omitted)." },
          instance_id: { type: "string", minLength: 1, description: "Monitoring instance UUID (overrides url)." },
          uid: { type: "string", minLength: 1, description: "Dashboard UID (default: first dashboard; overrides url)." },
          panel: { type: "integer", minimum: 0, description: "Numeric panel ID to focus on (default: first 12 panels; overrides url)." },
          from: { type: "string", minLength: 1, description: "Start time: ISO UTC, epoch ms/s, or relative like now-6h (default: now-6h; overrides url)." },
          to: { type: "string", minLength: 1, description: "End time: ISO UTC, epoch ms/s, or relative like now or now-1h (default: now; overrides url)." },
          vars: { type: "object", description: "Optional dashboard variable overrides (replaces URL var for each key, e.g. { db_name: 'app' })." },
          include_sql: { type: "boolean", description: "Include server-filled DuckDB SQL per panel query (default: true)." },
          raw: { type: "boolean", description: "Include all series, rows, and full un-downsampled points (default: false)." },
          format: { type: "string", enum: ["markdown", "json"], description: "Output format: compact markdown digest (default) or structured json." },
          timeout_seconds: { type: "integer", minimum: 1, maximum: 1800, description: "Wait budget in seconds for uncached panels (default: 90)." },
        },
        additionalProperties: false,
      },
    },
    {
      name: "list_issues",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "List issues from PostgresAI API (same as CLI 'issues list'). Returns a JSON array with id, title, status (open/closed), priority, labels, created_at, updated_at, project_id, comment_count, and is_hidden only when true; a second text block provides pagination guidance when available. Listing does not mark issues as seen. Pass a returned id as issue_id to view_issue for details/comments or list_action_items for actions.",
      inputSchema: {
        type: "object",
        properties: {
          org_id: { type: "number", description: "Organization ID. Optional with a per-organization token (falls back to config); REQUIRED with a global token, which can reach every organization the user belongs to and will not assume one. Use orgs_list / `pgai orgs` to discover valid values." },
          status: { type: "string", description: "Filter by status: 'open', 'closed', or omit for all (note: the CLI defaults to open). Rows carry status as 'open'/'closed'." },
          limit: { type: "number", description: `Max number of issues to return (default: ${DEFAULT_ISSUES_LIMIT}; the API returns at most ${MAX_ISSUES_PER_REQUEST}). A second text block says which rows of how many were returned and how to get the rest.` },
          offset: { type: "number", description: "Number of issues to skip (default: 0)" },
          hidden_only: { type: "boolean", description: "List only hidden issues (PostgresAI staff; same as CLI --hidden-only)" },
          org: ORG_ALIAS_TOOL_PROPERTY,
          priority: {
            anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }],
            description: "Only issues with any of these P labels: 'P1', 'P1,P2' or ['P1','P2']. Each row's priority is its most urgent P label (P1/P2/P3/null), so an issue labelled P1 and P2 matches 'P2' but shows priority P1.",
          },
          updated_after: { type: "string", description: "Only issues updated after this ISO date or time, e.g. '2026-11-01T09:00:00Z' (no offset = UTC; sent unchanged). Not a watch method: a newly published issue keeps its creation time as updated_at, and new comments do not change updated_at. To watch, list without it and compare updated_at and comment_count per id." },
          sort: { type: "string", enum: ["id", "updated"], description: "'id' (default: newest created first) or 'updated' (last updated first)." },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "view_issue",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "View a specific issue with its comments and who has seen it (seen_by). Viewing records the token owner in the issue's seen-by list as an AI agent.",
      inputSchema: {
        type: "object",
        properties: {
          issue_id: { type: "string", description: "Issue ID (UUID)" },
          ...ORG_ID_TOOL_PROPERTY,
          org: ORG_ALIAS_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["issue_id"],
        additionalProperties: false,
      },
    },
    {
      name: "post_issue_comment",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: false,
        openWorldHint: true,
      },
      description: "Post a new comment to an issue (optionally as a reply). Local files passed via 'attachments' are uploaded to PostgresAI storage and the resulting markdown links are appended to the comment body (image extensions render inline).",
      inputSchema: {
        type: "object",
        properties: {
          issue_id: { type: "string", description: "Issue ID (UUID)" },
          ...ORG_ID_TOOL_PROPERTY,
          content: { type: "string", description: "Comment text (supports \\n as newline)" },
          parent_comment_id: { type: "string", description: "Parent comment ID (UUID) for replies" },
          attachments: {
            type: "array",
            items: { type: "string" },
            description: "Local file paths to upload and append as markdown links (images render inline). Either 'content' or 'attachments' must be non-empty.",
          },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["issue_id"],
        additionalProperties: false,
      },
    },
    {
      name: "create_issue",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: false,
        openWorldHint: true,
      },
      description: "Create a new issue in PostgresAI. Local files passed via 'attachments' are uploaded to PostgresAI storage and the resulting markdown links are appended to the issue description.",
      inputSchema: {
        type: "object",
        properties: {
          title: { type: "string", description: "Issue title (required)" },
          description: { type: "string", description: "Issue description (supports \\n as newline)" },
          org_id: { type: "number", description: "Organization ID. Optional with a per-organization token (uses the config value); REQUIRED with a global token, which can reach every organization the user belongs to and will not assume one. Use orgs_list / `pgai orgs` to discover valid values." },
          project_id: { type: "number", description: "Project ID to associate the issue with" },
          labels: {
            type: "array",
            items: { type: "string" },
            description: "Labels to apply to the issue",
          },
          attachments: {
            type: "array",
            items: { type: "string" },
            description: "Local file paths to upload and append as markdown links to the description (images render inline)",
          },
          is_hidden: { type: "boolean", description: "Create as a hidden, staff-internal issue (PostgresAI staff only; same as CLI --hidden)" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["title"],
        additionalProperties: false,
      },
    },
    {
      name: "update_issue",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "Update an existing issue (title, description, status, labels, is_hidden). Use status=1 to close, status=0 to reopen. Local files passed via 'attachments' are uploaded and appended to 'description'; if 'description' is omitted, the existing description is fetched first and appended to.",
      inputSchema: {
        type: "object",
        properties: {
          issue_id: { type: "string", description: "Issue ID (UUID)" },
          ...ORG_ID_TOOL_PROPERTY,
          title: { type: "string", description: "New title (supports \\n as newline)" },
          description: { type: "string", description: "New description (supports \\n as newline)" },
          status: { type: "number", description: "Status: 0=open, 1=closed" },
          labels: {
            type: "array",
            items: { type: "string" },
            description: "Labels to set on the issue",
          },
          attachments: {
            type: "array",
            items: { type: "string" },
            description: "Local file paths to upload and append as markdown links (images render inline). When provided without 'description', the existing description is fetched and appended to.",
          },
          is_hidden: { type: "boolean", description: "true hides the issue, false unhides it (PostgresAI staff only; same as CLI --hidden / --no-hidden). Omit (or pass null) to leave unchanged." },
          notify: { type: "boolean", description: "With is_hidden=false: send the new-issue email and Slack post (same as CLI --notify). Sent only the first time the issue becomes visible; the result says whether it was requested." },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["issue_id"],
        additionalProperties: false,
      },
    },
    {
      name: "update_issue_comment",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "Update an existing issue comment. Local files passed via 'attachments' are uploaded and appended to 'content' as markdown links.",
      inputSchema: {
        type: "object",
        properties: {
          comment_id: { type: "string", description: "Comment ID (UUID)" },
          ...ORG_ID_TOOL_PROPERTY,
          content: { type: "string", description: "New comment text (supports \\n as newline). Either 'content' or 'attachments' must be non-empty." },
          attachments: {
            type: "array",
            items: { type: "string" },
            description: "Local file paths to upload and append as markdown links (images render inline)",
          },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["comment_id"],
        additionalProperties: false,
      },
    },
    {
      name: "upload_file",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: false,
        openWorldHint: true,
      },
      description: "Upload a local file to PostgresAI storage. Returns the storage URL and a ready-to-paste markdown link (image extensions get the inline `![](url)` form, others get `[](url)`). For posting attachments alongside an issue or comment, prefer the 'attachments' parameter on the issue/comment tools — this tool is for ad-hoc uploads or when you need the URL out of band.",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string", description: "Local file path to upload (absolute or relative to CWD)" },
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["path"],
        additionalProperties: false,
      },
    },
    {
      name: "download_file",
      annotations: {
        readOnlyHint: false,
        destructiveHint: true,
        idempotentHint: false,
        openWorldHint: true,
      },
      description: "Download a file from PostgresAI storage into the authorized workspace directory (CWD or PGAI_MCP_ALLOWED_DIRS). Rejects symlinks and uses exclusive create by default unless overwrite=true.",
      inputSchema: {
        type: "object",
        properties: {
          url: { type: "string", description: "Full URL (must be under the configured storage base) or relative storage path (e.g. /files/123/foo.png)" },
          ...ORG_ID_TOOL_PROPERTY,
          output_path: { type: "string", description: "Local destination path inside the authorized workspace directory (default: derive filename from URL in CWD). Paths outside workspace roots and symlinks are rejected." },
          overwrite: { type: "boolean", description: "Allow overwriting an existing file at output_path (default false; fails if destination exists unless true)" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["url"],
        additionalProperties: false,
      },
    },
    // Action Items Tools
    {
      name: "view_action_item",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "View action item(s) with all details. Supports single ID or multiple IDs.",
      inputSchema: {
        type: "object",
        properties: {
          action_item_id: { type: "string", description: "Single action item ID (UUID)" },
          action_item_ids: { type: "array", items: { type: "string" }, description: "Multiple action item IDs (UUIDs)" },
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "list_action_items",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "List action items for an issue_id from list_issues or view_issue. Returns a JSON array with id, issue_id, title, description, severity, is_done, done_by, done_at, status, status_reason, status_changed_by, status_changed_at, sql_action, configs, created_at, and updated_at. Pass a returned id as action_item_id to view_action_item or update_action_item.",
      inputSchema: {
        type: "object",
        properties: {
          issue_id: { type: "string", description: "Issue ID (UUID)" },
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["issue_id"],
        additionalProperties: false,
      },
    },
    {
      name: "create_action_item",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: false,
        openWorldHint: true,
      },
      description: "Create an action item for an issue_id from list_issues or view_issue, with a title and optional description, sql_action, and configs. Returns a JSON object with id (the created action item UUID). Pass id as action_item_id to view_action_item for full details or update_action_item to edit it. Stores proposed SQL/configuration changes; does not execute them.",
      inputSchema: {
        type: "object",
        properties: {
          issue_id: { type: "string", description: "Issue ID (UUID)" },
          ...ORG_ID_TOOL_PROPERTY,
          title: { type: "string", description: "Action item title" },
          description: { type: "string", description: "Detailed description" },
          sql_action: { type: "string", description: "Proposed SQL, stored for the user to review and run (never executed by PostgresAI), e.g. 'DROP INDEX CONCURRENTLY idx_unused;'" },
          configs: {
            type: "array",
            items: {
              type: "object",
              properties: {
                parameter: { type: "string" },
                value: { type: "string" },
              },
              required: ["parameter", "value"],
            },
            description: "Proposed configuration parameter changes (stored, never applied by PostgresAI)",
          },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["issue_id", "title"],
        additionalProperties: false,
      },
    },
    {
      name: "update_action_item",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "Update an action item: mark as done/not done, approve/reject, or edit title/description, the proposed sql_action or configs (same as `pgai issues update-action-item`). status_reason applies only when status is also supplied. Use an action_item_id from list_action_items, view_action_item, or create_action_item. Returns a JSON object with success: true, not the updated record. Call view_action_item with the same action_item_id to fetch the updated fields. Does not execute the stored SQL/configuration changes.",
      inputSchema: {
        type: "object",
        properties: {
          action_item_id: { type: "string", description: "Action item ID (UUID)" },
          ...ORG_ID_TOOL_PROPERTY,
          title: { type: "string", description: "New title" },
          description: { type: "string", description: "New description" },
          is_done: { type: "boolean", description: "Mark as done (true) or not done (false); a real boolean, not a string" },
          status: { type: "string", description: "Approval status: 'waiting_for_approval', 'approved', or 'rejected'" },
          status_reason: { type: "string", description: "Reason for approval/rejection" },
          sql_action: { type: "string", description: "New proposed SQL (stored, never executed by PostgresAI); an empty string clears it" },
          configs: {
            type: "array",
            items: {
              type: "object",
              properties: { parameter: { type: "string" }, value: { type: "string" } },
              required: ["parameter", "value"],
            },
            description: "Proposed configuration changes: replaces all of them (not with clear_configs)",
          },
          clear_configs: { type: "boolean", description: "Remove all proposed configuration changes" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["action_item_id"],
        additionalProperties: false,
      },
    },
    {
      name: "deploy_monitoring",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: false,
        openWorldHint: true,
      },
      description: "Put a Postgres database under PostgresAI Cloud monitoring (same as `pgai mon deploy`): prepares the monitoring role (an admin URL creates it; with another user's URL the result carries the SQL for the user to run as an admin; for a private RDS over AWS PrivateLink the SQL is written to a 0600 file on this machine), starts monitoring (on PostgresAI's shared monitoring machine for Starter/Growth, or on a dedicated monitoring box for Scale — all tiers include a 14-day free trial with no card required), and returns JSON with status (ready | in_progress | deleting | deleted | inactive | action_required | failed), health_url (the project's Database health in the console), console_url (native Console dashboards on the shared machine), dashboard_url (Grafana on dedicated boxes, null on the shared machine) and next (the exact next action). Pass plan: 'starter' (shared machine, 14-day free trial with no card required, then $16/mo), 'growth' (shared machine, 14-day free trial with no card required, then $128/mo), or 'scale' (dedicated box, 14-day free trial with no card required, then $512/mo); plan is not yet supported for AWS PrivateLink deploys. Free trials, billed deploys, and dedicated boxes with cloud choice wait for yes: true (without it the result is action_required with the free-trial confirmation or price and requires_payment_method, so show it to the user first); non-trial, non-billed shared-machine deploys (such as an additional database on an already-monitored cluster or a free slot) proceed without yes: true. It does not wait for the deployment: follow it with monitoring_instance_status (id_or_name: the result's id; wait_seconds up to 50), which needs no database credentials; list_monitoring_instances lists every instance, delete_monitoring_instance stops one (also the way out of status failed), set_monitoring_instance changes its vCPUs. Safe to call again. On the shared monitoring machine, PostgresAI connects over the internet, so TLS is required (use sslmode=require or verify-full; sslmode=disable, allow, and prefer are rejected). Call with ip_first: true (with or without database_url) to get the shared machine's fixed IPv4/IPv6 allowlist (step allow_shared, allowlist: { ipv4, ipv6 }; status ready without database_url, action_required with database_url) without touching the database. For dedicated boxes, when PostgresAI can't reach the database the way an IP allowlist refuses (or with ip_first: true and database_url), the box's IP is reserved first and the result is action_required with step allow_ip (ip, cidr, host, port, reserved_until): give the user the cidr and port to allow on the database, then call again with ip_allowed: true. ClickHouse Managed Postgres, RDS and Supabase are detected from the host. An RDS instance that is not publicly accessible is monitored over AWS PrivateLink (no public IP, nothing opened): the user creates a CloudFormation stack in their AWS account from a link. Until the stack exists the result is action_required with step privatelink_stack and cfn_url: give the user the link to open in the RDS's AWS account (the stack keeps its name); once they say it is created, call again. When this machine's aws CLI can read the RDS (read-only; aws_profile picks the profile, no_aws: true skips it), the link is filled in and the stack is found by itself; otherwise pass vpce_service, the stack's VpceServiceName output. When the URL's user can't create the monitoring role, or this machine can't reach the database (a private RDS seen from outside its VPC), the result is action_required with step prepare_db, sql_file, env_file and nonce (the SQL and the monitoring password are written to 0600 files on this machine and never returned): give the user the sql_file path to run as the master user in that database, never read sql_file or env_file yourself, and once they say it ran, call again without monitoring_password and nonce (env_file is loaded automatically). host_stats: true adds host CPU, memory, disk and IOPS through a read-only role the stack creates (host_stats_role: its HostStatsRoleArn output, when not read from AWS). Aurora and RDS Proxy endpoints are not supported over PrivateLink. Supabase needs no password: pass the project's URL (postgresql://postgres@db.<project-ref>.supabase.co:5432/postgres, or its pooler URL), or no URL at all: provider: \"supabase\" lists the connected Supabase organization's projects (supabase_org, projects: name, region, ref, and why one can't be picked), and supabase_project (its exact name or ref) picks one; ask the user which. It defaults to Supabase Database Token Access (minimal read-only OAuth app; no database role created, requires PG 17.6.1.081+ and project-wide SSL enforcement): the first time, the result is action_required with a consent link in next; give it to the user to open and approve, then call again. If the result is action_required with step confirm_ssl_enforcement, warn the user that enabling Database Token Access turns on project-wide SSL enforcement and closes existing non-SSL/dedicated pooler connections, then call again with confirm_ssl_enforcement: true once confirmed (or pg_monitor: true to keep SSL unchanged and use postgres_ai_mon with full Supabase OAuth access). If step is full_access_required, explain why full access is needed and call again with pg_monitor: true once approved. Elsewhere the URL must carry its password, and only these query parameters: sslmode, channel_binding, application_name. PGAI_MON_PASSWORD, PGPASSWORD and CLICKHOUSE_KEY_ID + CLICKHOUSE_KEY_SECRET of the server process are not used (pass clickhouse_key), and a TLS failure is not retried in plaintext (use sslmode=require or verify-full; sslmode=disable is rejected on the shared machine and only works for a dedicated Scale box against a server without TLS). For another database on a server PostgresAI already monitors for the org, an admin URL with sslmode=require (or verify-*), each query parameter once, is enough: PostgresAI fills in the password of postgres_ai_mon it keeps, over TLS only (on a dedicated Scale box without TLS, pass the postgres_ai_mon URL; if nobody has its password, the user turns on TLS on the server, or sets a new password they choose from the pgai CLI). Where the server takes TLS and nobody has the password, reset_password: true with confirm_reset_password: true (once the user agrees) gives postgres_ai_mon a new generated password that only PostgresAI keeps. name sets the instance's name (default host[:port]/database).",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          database_url: { type: "string", description: "postgresql:// URL with the password in it (admin, or the postgres_ai_mon role); a Supabase project's URL needs no password. Use sslmode=require or verify-full on the shared machine. Not needed for a Supabase project picked with provider: \"supabase\" / supabase_project, nor with ip_first: true on the shared machine." },
          supabase_project: { type: "string", description: "Supabase: the project to monitor, by its exact name or project ID (ref), instead of a URL; from the projects a previous result listed. Implies provider supabase." },
          confirm_reset_password: { type: "boolean", description: "The user agreed to reset_password (anything else that logs in as postgres_ai_mon then needs the new password). Separate from yes, which accepts the trial, price and place." },
          name: { type: "string", description: "The monitoring instance's name (default: host[:port]/database); ignored for a database already monitored; not over AWS PrivateLink." },
          reset_password: { type: "boolean", description: "postgres_ai_mon exists and nobody has its password: with an admin database_url, give it a new generated password that only PostgresAI keeps (never returned). Anything else that logs in as postgres_ai_mon stops working, so it needs confirm_reset_password: true, given once the user agrees (yes: true accepts only the price). Refused while another database on the server is monitored (delete those first), for Supabase, for a custom monitoring_user, and over AWS PrivateLink." },
          plan: { type: "string", enum: ["starter", "growth", "scale"], description: "Monitoring plan: starter (shared machine, $16/mo), growth (shared machine, $128/mo), or scale (dedicated box, $512/mo) — all include a 14-day free trial with no card required. Not yet supported for AWS PrivateLink deploys." },
          provider: { type: "string", description: "generic (direct PostgreSQL URL; alias: self-managed) | clickhouse | rds | supabase (default: detected from the host)" },
          clickhouse_key: { type: "string", description: "ClickHouse Cloud API key as <key-id>:<key-secret> (Basic Service API Reader), for CPU, memory and disk" },
          yes: { type: "boolean", description: "Deploy: accept the free trial or where the box runs and its price. Without it, free trials, billed deploys, and dedicated boxes with cloud choice are not provisioned: the result has status action_required with the trial or price (and choices for dedicated boxes); show them to the user, then call again with yes: true (and cloud/location if they chose another place). Non-trial, non-billed shared-machine deploys proceed without yes: true." },
          cloud: { type: "string", description: "Where a dedicated monitoring box runs: aws or hetzner (default: the database's cloud, else the platform's default). Ignored on the shared machine." },
          location: { type: "string", description: "A location of that cloud, from the result's choices (default: the database's region, else the cloud's default). Ignored on the shared machine." },
          coupon: { type: "string", description: "Stripe promotion code for the organization's monitoring subscription (applies when it is first created)" },
          vcpus: { type: "integer", minimum: 1, maximum: 1024, description: "vCPUs of the database server. Without it there is no AAS (database load) data for this database: ask the user for it" },
          monitoring_user: { type: "string", description: "Monitoring role to create or use (default postgres_ai_mon). A custom role always carries its own password: PostgresAI keeps only postgres_ai_mon's, so pass the role's own URL as database_url (an admin URL creates only postgres_ai_mon). Not for Supabase (which uses Database Token Access by default, or postgres_ai_mon with pg_monitor: true), nor for a private RDS over AWS PrivateLink" },
          ip_first: { type: "boolean", description: "On the shared machine: return the fixed IPv4/IPv6 allowlist (step allow_shared; status ready without database_url, action_required with database_url) without connecting to the database. On dedicated boxes: reserve the box's IP and stop before the box (step allow_ip: ip, cidr, host, port, reserved_until)." },
          ip_allowed: { type: "boolean", description: "The database now allows the reserved IP (a previous result's step allow_ip): create the box with it. Give the user the cidr and port to allow first, and call with ip_allowed: true only once they confirm" },
          pg_monitor: { type: "boolean", description: "Supabase: opt out of Database Token Access and create a least-privilege postgres_ai_mon role (zero table-data access, works on PG 15–16, keeps SSL enforcement unchanged; requires full Supabase OAuth access)" },
          confirm_ssl_enforcement: { type: "boolean", description: "Supabase: confirm enabling project-wide SSL enforcement for Database Token Access (required after step confirm_ssl_enforcement when SSL enforcement is currently off)" },
          privatelink: { type: "boolean", description: "RDS: true monitors it over AWS PrivateLink (it is not publicly accessible), false directly (it is). Default: decided from AWS or public DNS; asked (action_required) when neither tells" },
          vpce_service: { type: "string", description: "RDS over PrivateLink: the stack's VpceServiceName output (com.amazonaws.vpce.<region>.vpce-svc-<id>), from the user, after step privatelink_stack" },
          host_stats: { type: "boolean", description: "RDS over PrivateLink: also host CPU, memory, disk and IOPS, through a read-only role the stack creates in the user's account" },
          host_stats_role: { type: "string", description: "RDS over PrivateLink with host_stats: the stack's HostStatsRoleArn output, when it is not read from AWS" },
          aws_profile: { type: "string", description: "RDS: the aws CLI profile that reads the RDS and its stack (read-only); default: the aws CLI's own (AWS_PROFILE, default, the instance role)" },
          no_aws: { type: "boolean", description: "RDS: do not use the aws CLI on this machine" },
          terraform: { type: "boolean", description: "RDS over PrivateLink: write the stack as a Terraform module (in the current directory) instead of the CloudFormation link" },
          monitoring_password: { type: "string", description: "RDS over PrivateLink (optional legacy override): password for postgres_ai_mon if not using the 0600 env_file written by step prepare_db (with nonce)" },
          nonce: { type: "string", description: "RDS over PrivateLink (optional legacy override): nonce matching monitoring_password if not using the 0600 env_file written by step prepare_db" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    // Monitoring instances (`pgai mon instances ...`, postgresai#597)
    {
      name: "list_monitoring_instances",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: "List the organization's monitoring instances (same as `pgai mon instances list --json`). Returns a JSON array: id, name, provider, status in deploy_monitoring's words (ready | in_progress | deleting | deleted | inactive | action_required | failed), health_url (Database health), console_url or dashboard_url, vcpus, shared, and step allow_ip for an IP waiting to be allowed. Pass an id (or a unique name) to monitoring_instance_status, delete_monitoring_instance or set_monitoring_instance, or as instance_id to mon_sql / mon_dashboard.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "monitoring_instance_status",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: `One monitoring instance as deploy_monitoring reports it (same as \`pgai mon instances watch <id-or-name> --json\`), with no database credentials: status, health_url, console_url or dashboard_url, and next (the exact next action). wait_seconds (0-${MAX_STATUS_WAIT_SECONDS}, default 0) follows an instance still in_progress until it is ready or the time is up; call again to keep following it.`,
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          id_or_name: { type: "string", minLength: 1, description: "The instance's id (from deploy_monitoring or list_monitoring_instances), or its name when unique" },
          wait_seconds: { type: "integer", minimum: 0, maximum: MAX_STATUS_WAIT_SECONDS, description: `Follow an instance in progress for up to this many seconds (default 0: answer at once; at most ${MAX_STATUS_WAIT_SECONDS}, under a 60 s tool-call timeout)` },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["id_or_name"],
        additionalProperties: false,
      },
    },
    {
      name: "delete_monitoring_instance",
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
      description: "Stop monitoring a database and delete its monitoring instance (same as `pgai mon instances delete <id-or-name> --yes --json`); also the way out of status failed before deploying again. Without yes: true nothing is deleted: the result is action_required, so ask the user first. With it: status deleting, billing (what the delete did to the subscription, when anything), and next (for a PrivateLink box, the AWS stack only the user can delete). Before deploying the same database again, call monitoring_instance_status until it says deleted or that there is no such instance (the platform drops deleted instances from the list).",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          id_or_name: { type: "string", minLength: 1, description: "The instance's id, or its name when unique (list_monitoring_instances)" },
          yes: { type: "boolean", description: "The user confirmed: delete it. Without it nothing is deleted (action_required)" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["id_or_name"],
        additionalProperties: false,
      },
    },
    {
      name: "set_monitoring_instance",
      annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: "Set the database server's vCPUs on a monitoring instance (same as `pgai mon instances set <id-or-name> --vcpus <n> --json`): AAS (database load) is collected only with them. Returns status, vcpus, previous_vcpus, changed and next. Only an organization admin can change it: otherwise the result is action_required. A Supabase project's vCPUs follow its compute size and cannot be set here (the platform refuses: tell the user to resize the project in Supabase).",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          id_or_name: { type: "string", minLength: 1, description: "The instance's id, or its name when unique (list_monitoring_instances)" },
          vcpus: { type: "integer", minimum: 1, maximum: 1024, description: "vCPUs of the database server (ask the user)" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["id_or_name", "vcpus"],
        additionalProperties: false,
      },
    },
    {
      name: "list_projects",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: "List the organization's projects (same as `pgai projects --json`). Returns a JSON array: project_id, alias, name, monitoring_instance_ids, and Joe / DBLab state (joe_ready, instance_id, dblab_instance_id, tunnel). Pass a project_id, alias or name as project to mon_sql or mon_dashboard, or a project_id to list_reports or create_issue.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "billing_status",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: "Whether the organization has a payment method on file (same as `pgai billing status --json`). Returns org, has_payment_method (true, false, or null when it could not be checked) and billing_url (where the user adds one). Read-only and safe to poll while the user adds a card; it checks no promo code and connects to no database.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    // Forge Private Beta Tools (thin Console RPC client)
    {
      name: "forge_runs_list",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: "List past and active Forge Private Beta waves for the organization (same as `pgai forge runs --json`). Returns a JSON array with id, status, cloud_provider, actual_cost_usd, estimated_cost_usd, max_cost_cap_usd, wave_number, monitoring_instance_id, and issue_id. Optionally filter by issue_id. Use forge_run_get for full details and the Console Monitoring Archive URL.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          issue_id: { type: "string", description: "Optional Console issue ID to filter Forge runs" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "forge_run_get",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: "Fetch details for a single Forge Private Beta wave by run_id (same as `pgai forge run <run-id> --json`). Returns JSON with status, cloud_provider, actual_cost_usd, estimated_cost_usd, max_cost_cap_usd, issue_id, monitoring_instance_id, the canonical Console Monitoring Archive URL when a monitoring instance is assigned, and archives: every archived monitoring instance of the run with instance_id, name, data_through (null until it is finished) and archive_url. Follow up with forge_artifacts_list to inspect archived artifacts.",
      inputSchema: {
        type: "object",
        properties: {
          run_id: { type: "string", description: "Forge run ID (from forge_runs_list or forge_run_request)" },
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["run_id"],
        additionalProperties: false,
      },
    },
    {
      name: "forge_run_request",
      annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: true },
      description: "Submit a new Forge wave request linked to a Console issue, with a USD spend cap (same as `pgai forge request --json`). It spends the organization's money: first show the user the exact prompt and max_usd, and call this tool only after they explicitly approve both. Requires Forge Private Beta access. If the reply is lost, the error gives the idempotency_key to retry with, so that no second run starts. Returns the created Forge run JSON; poll status with forge_run_get.",
      inputSchema: {
        type: "object",
        properties: {
          issue_id: { type: "string", description: "Linked Console issue ID" },
          prompt: { type: "string", description: "Experiment request prompt for the Forge wave" },
          max_usd: { type: "number", exclusiveMinimum: 0, description: "Maximum USD spend cap (must be > 0, up to 4 decimal places)" },
          provider: { type: "string", enum: [...FORGE_PROVIDERS], description: "Optional cloud provider (hetzner, aws, or gcp)" },
          idempotency_key: { type: "string", description: "Optional key that makes a retry return the same run instead of starting another (default: generated)" },
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["issue_id", "prompt", "max_usd"],
        additionalProperties: false,
      },
    },
    {
      name: "forge_run_cancel",
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: true, openWorldHint: true },
      description: "Cancel a Forge Private Beta wave that is still queued (same as `pgai forge cancel <run-id> --json`). It cannot be undone, so call it only when the user asks for it. Only an organization admin can cancel, and a wave that has started, finished or is already cancelled is refused. Returns the run JSON with status cancelled.",
      inputSchema: {
        type: "object",
        properties: {
          run_id: { type: "string", description: "Forge run ID (from forge_runs_list or forge_run_request)" },
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["run_id"],
        additionalProperties: false,
      },
    },
    {
      name: "forge_artifacts_list",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: `List archived custom monitoring artifacts for a Forge Private Beta run (same as \`pgai forge artifacts <run-id> --json\`), such as flamegraph.svg, ash.svg, pgbench.log, and observe.json. Waits up to timeout_s (default ${MCP_ARTIFACT_TIMEOUT_S}, under the 60 s limit of many MCP clients); if the archive needs longer, the error gives a job_id: call again with it to keep waiting. When the run has several archives and instance_id is omitted, a second text names the one used and the others. Fetch one artifact with forge_artifact_get.`,
      inputSchema: {
        type: "object",
        properties: {
          run_id: { type: "string", description: "Forge run ID" },
          instance_id: { type: "string", description: "Which of the run's archives (archives[].instance_id from forge_run_get). Default: the run's monitoring_instance_id" },
          job_id: { type: "string", description: "Optional existing artifact job UUID to resume polling without re-enqueueing" },
          timeout_s: {
            type: "integer",
            minimum: 1,
            maximum: MAX_ARTIFACT_TIMEOUT_S,
            description: `Poll timeout in seconds (1-${MAX_ARTIFACT_TIMEOUT_S}, default ${MCP_ARTIFACT_TIMEOUT_S})`,
          },
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["run_id"],
        additionalProperties: false,
      },
    },
    {
      name: "forge_artifact_get",
      annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
      description: `Fetch one archived custom artifact from a Forge Private Beta run by run_id and path (for example flamegraph.svg, ash.svg, pgbench.log, or observe.json). Returns JSON with content as text, or as base64 with encoding "base64" for a binary file; writes no local files. Waits up to timeout_s (default ${MCP_ARTIFACT_TIMEOUT_S}, under the 60 s limit of many MCP clients); if the archive needs longer, the error gives a job_id: call again with it to keep waiting.`,
      inputSchema: {
        type: "object",
        properties: {
          run_id: { type: "string", description: "Forge run ID" },
          path: { type: "string", description: "Artifact path from forge_artifacts_list (e.g., flamegraph.svg, observe.json)" },
          instance_id: { type: "string", description: "Which of the run's archives (archives[].instance_id from forge_run_get). Default: the run's monitoring_instance_id" },
          job_id: { type: "string", description: "Optional existing artifact job UUID to resume polling without re-enqueueing" },
          timeout_s: {
            type: "integer",
            minimum: 1,
            maximum: MAX_ARTIFACT_TIMEOUT_S,
            description: `Poll timeout in seconds (1-${MAX_ARTIFACT_TIMEOUT_S}, default ${MCP_ARTIFACT_TIMEOUT_S})`,
          },
          ...ORG_ID_TOOL_PROPERTY,
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        required: ["run_id", "path"],
        additionalProperties: false,
      },
    },
    // Reports Tools
    {
      name: "list_reports",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "List checkup reports and Database health collections (same as `pgai reports list --json`): each has kind ('checkup' or 'health'), id, project, status and timestamps. Filter with kind, project_id, status and before_date (not with all). Use get_report_data to fetch a checkup report's content.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          project_id: { type: "number", description: "Filter by project ID (list_projects)" },
          kind: { type: "string", enum: ["checkup", "health"], description: "Only checkup reports, or only Database health collections" },
          status: { type: "string", description: "Filter by status (e.g., 'completed'; Database health collections have none)" },
          limit: { type: "number", description: "Max number of reports to return (default: 20; kept within 1-100, as the CLI does)" },
          before_date: { type: "string", description: "Show reports created before this date (YYYY-MM-DD, DD.MM.YYYY, YYYY-MM-DD HH:mm, etc.); not with all" },
          all: { type: "boolean", description: "Fetch all reports (paginated automatically); not with before_date" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "list_report_files",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "List files in a checkup report (metadata only, no content). Checkup reports are JSON, one file per check. Either report_id or check_id must be provided. For findings and recommendations, use the issues tools (list_issues, view_issue).",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          report_id: { type: "number", description: "Checkup report ID (optional if check_id is provided)" },
          type: { type: "string", enum: ["json", "md"], description: "File type: 'json' (default), or 'md' for markdown that the legacy postgres-checkup tool uploaded" },
          check_id: { type: "string", description: "Filter by check ID (e.g., 'H002', 'F004')" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "get_report_data",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "Get checkup report file content: the JSON data of each check, in a 'data' field. Either report_id or check_id must be provided. For findings and recommendations, use the issues tools (list_issues, view_issue).",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          report_id: { type: "number", description: "Checkup report ID (optional if check_id is provided)" },
          type: { type: "string", enum: ["json", "md"], description: "File type: 'json' (default), or 'md' for markdown that the legacy postgres-checkup tool uploaded" },
          check_id: { type: "string", description: "Filter by check ID (e.g., 'H002', 'F004')" },
          debug: { type: "boolean", description: "Enable verbose debug logs" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "list_walls_and_cliffs",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description:
        "Evaluate version-aware Postgres Walls (hard limits: 64 TiB RDS / 256 TiB Aurora cloud storage, 32 TiB table, int4 PK/seq, XID/MultiXact wraparound, connections, lock table, OID/catalog churn, WAL slots, columns, TOAST OID exhaustion) and Performance Cliffs (LockManager fast-path, temp spilling, SubtransSLRU, UUIDv4 RAM cliff, NOTIFY global lock, SInval, MultiXact SLRU, disk IO, replica apply, autovacuum, lock_timeout <= deadlock_timeout and autovacuum-blocked DDL pileup, memory OOM, WALInsert, invalid indexes). Uses v4 DuckDB or v3 VictoriaMetrics time-series for regime-aware forecasting with 80% confidence cones.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          project: { type: "string", description: "Project ID, alias, or name" },
          instance_id: { type: "string", description: "Monitoring instance UUID (alternative to project)" },
          history_days: { type: "number", description: "Days of monitoring history for forecasting (default: 30)" },
          as_of: { type: "string", description: "Optional past ISO-8601 time (no offset = UTC) or Unix epoch seconds/ms to anchor historical snapshot queries" },
          platform: { type: "string", enum: ["aws_rds", "aws_aurora", "gcp_cloudsql", "supabase", "azure_flex", "self_hosted"], description: "Cloud platform ceiling override" },
          include_safe: { type: "boolean", description: "Include SAFE and UNKNOWN items (default: false)" },
          include_cone_points: { type: "boolean", description: "Include projected p10/p50/p90 forecast cone points" },
        },
        additionalProperties: false,
      },
    },
    {
      name: "inspect_wall_or_cliff",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description:
        "Deep-dive inspection of one specific Wall or Performance Cliff (e.g., W1_total_storage, W5_multixact_members, C1_lockmanager_fastpath, C3_subtrans_slru). Returns forecast cones, armed precursors, reclaim runway simulation, PG version behavior, and concrete mitigation steps.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          item_id: { type: "string", description: "Wall or cliff ID (e.g., W1_total_storage, C1_lockmanager_fastpath)" },
          project: { type: "string", description: "Project ID, alias, or name" },
          instance_id: { type: "string", description: "Monitoring instance UUID (alternative to project)" },
          history_days: { type: "number", description: "Days of monitoring history for forecasting (default: 30)" },
          as_of: { type: "string", description: "Optional past ISO-8601 time (no offset = UTC) or Unix epoch seconds/ms to anchor historical snapshot queries" },
          platform: { type: "string", enum: ["aws_rds", "aws_aurora", "gcp_cloudsql", "supabase", "azure_flex", "self_hosted"] },
        },
        required: ["item_id"],
        additionalProperties: false,
      },
    },
    {
      name: "simulate_upgrade_cliffs",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description:
        "Simulate how upgrading to a newer Postgres major version (e.g., PG18 or PG19) eliminates or mitigates active Walls and Performance Cliffs for a project.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          target_pg_version: { type: "number", description: "Target Postgres major version (e.g., 18 or 19)" },
          project: { type: "string", description: "Project ID, alias, or name" },
          instance_id: { type: "string", description: "Monitoring instance UUID (alternative to project)" },
          as_of: { type: "string", description: "Optional past ISO-8601 time (no offset = UTC) or Unix epoch seconds/ms to anchor historical snapshot queries" },
        },
        required: ["target_pg_version"],
        additionalProperties: false,
      },
    },
    {
      name: "query_monitoring",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description:
        "Run a live monitoring query against a project's monitoring box. Automatically supports both v4 monitoring (pgai-mon DuckDB SQL) and v3 monitoring (VictoriaMetrics PromQL instant/range).",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          query: { type: "string", description: "PromQL expression (v3) or DuckDB SQL query (v4)" },
          project: { type: "string", description: "Project ID, alias, or name" },
          instance_id: { type: "string", description: "Monitoring instance UUID (alternative to project)" },
          dialect: { type: "string", enum: ["auto", "sql", "promql"], description: "Query dialect (default: auto-detect)" },
          at: { type: "string", description: "RFC3339 timestamp for PromQL instant query" },
          start: { type: "string", description: "RFC3339 start timestamp for PromQL range query" },
          end: { type: "string", description: "RFC3339 end timestamp for PromQL range query" },
          step_s: { type: "number", description: "Step in seconds for PromQL range query" },
        },
        required: ["query"],
        additionalProperties: false,
      },
    },
    {
      name: "analyze_explain_plan",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: false,
      },
      description: "Analyze a PostgreSQL EXPLAIN or EXPLAIN ANALYZE plan (JSON or text) completely offline using pgprism without an API key or network call. Runs 12 diagnostic rules and returns the findings, CPU/I/O timing split, buffer hit ratio, hot path node IDs, and per-relation/node-type breakdowns as JSON or compact LLM Markdown.",
      inputSchema: {
        type: "object",
        properties: {
          plan: { type: "string", minLength: 1, description: "PostgreSQL EXPLAIN or EXPLAIN ANALYZE output (JSON or text)." },
          format: { type: "string", enum: ["json", "llm"], description: "Output format: 'json' (default, structured insights) or 'llm' (compact Markdown summary)." },
        },
        required: ["plan"],
        additionalProperties: false,
      },
    },
    {
      name: "joe_add_query",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: false,
        openWorldHint: true,
      },
      description: "Upload a SQL query, optional EXPLAIN/EXPLAIN ANALYZE plan (JSON or text, auto-detected), stats, PostgreSQL version, and table context to PostgresAI Console via joe_session_command_post. Returns command_id and command_link.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          project: { type: "string", minLength: 1, description: "Project ID, alias, or name (required)." },
          query: { type: "string", minLength: 1, description: "SQL query text (required)." },
          plan: { type: "string", description: "Optional EXPLAIN or EXPLAIN ANALYZE output (JSON or text; auto-detected)." },
          stats: { type: "string", description: "Optional execution statistics or context text." },
          pg_version: { type: "string", description: "Optional PostgreSQL version (e.g., '16.4')." },
          tables: {
            type: "array",
            items: {
              type: "object",
              properties: {
                name: { type: "string" },
                reltuples: { type: "number" },
                relpages: { type: "number" },
                size: { type: "string" },
                definition: { type: "string" },
              },
              required: ["name"],
            },
            description: "Optional table metadata entries ({ name, reltuples?, relpages?, size?, definition? }).",
          },
          raw_context: { type: "string", description: "Optional raw \\d+ or schema context text." },
          comment: { type: "string", description: "Optional comment to attach to the query." },
          debug: { type: "boolean", description: "Enable verbose debug logs." },
        },
        required: ["project", "query"],
        additionalProperties: false,
      },
    },
    {
      name: "joe_explain",
      annotations: {
        readOnlyHint: false,
        destructiveHint: false,
        idempotentHint: false,
        openWorldHint: true,
      },
      description: "Run EXPLAIN ANALYZE (mode='explain', executes on an ephemeral DBLab thin clone) or estimate-only EXPLAIN (mode='plan', no execution) through Joe. Returns the command result with pgprism insights (diagnostics, CPU/I/O split, buffers, hot_path_ids, by_relation), or a budget_expired handle to poll with joe_result.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          query: { type: "string", minLength: 1, description: "SQL query to plan or EXPLAIN ANALYZE on Joe." },
          mode: { type: "string", enum: ["explain", "plan"], description: "'explain' (EXPLAIN + EXPLAIN ANALYZE on clone; default) or 'plan' (estimate-only EXPLAIN, no execution)." },
          project: { type: "string", minLength: 1, description: "Project ID, alias, or name; pass exactly one of project or instance_id." },
          instance_id: { type: "string", minLength: 1, description: "Direct numeric Joe instance ID; not with project." },
          budget_seconds: { type: "number", minimum: 0, maximum: 3600, description: "Wait budget in seconds before returning a resume handle." },
          debug: { type: "boolean", description: "Enable verbose debug logs." },
        },
        required: ["query"],
        additionalProperties: false,
      },
    },
    {
      name: "joe_result",
      annotations: {
        readOnlyHint: true,
        destructiveHint: false,
        idempotentHint: true,
        openWorldHint: true,
      },
      description: "Fetch the output of a previously started Joe command by command_id (useful after joe_explain returns budget_expired). Returns the full Joe command row enriched with pgprism plan insights as JSON, or compact Markdown when format='llm'.",
      inputSchema: {
        type: "object",
        properties: {
          ...ORG_ID_TOOL_PROPERTY,
          command_id: { type: "string", minLength: 1, description: "Joe command ID returned by joe_explain or `pgai joe plan|explain`." },
          format: { type: "string", enum: ["json", "llm"], description: "Output format: 'json' (default, structured row with insights) or 'llm' (compact Markdown summary)." },
          debug: { type: "boolean", description: "Enable verbose debug logs." },
        },
        required: ["command_id"],
        additionalProperties: false,
      },
    },
  ];
}

/** The PostgresAI tools (orgs, issues, reports, files, monitoring, cliffs & walls, Joe & plan analysis). */
export const PGAI_TOOLS = mcpTools();

/** `pgai`: PostgresAI tools (default; alias: `monitoring`). `dblab`: the 18 DBLab + Joe tools. `all`: both. */
export type McpSurface = "pgai" | "dblab" | "all";
export const MCP_SURFACES: McpSurface[] = ["pgai", "dblab", "all"];
export const MCP_INSTALL_SURFACES = ["all", "dblab", "monitoring", "pgai"] as const;

export function normalizeMcpSurface(raw: string | undefined): McpSurface | null {
  const v = (raw ?? "pgai").trim().toLowerCase();
  if (v === "monitoring" || v === "pgai") return "pgai";
  if (v === "dblab" || v === "all") return v;
  return null;
}

type SurfaceToolDef = {
  name: string;
  description: string;
  annotations?: Record<string, boolean>;
  inputSchema: unknown;
};

const DBLAB_EXPLAIN_ONLY_ARGS = new Set([
  "clone_id",
  "dsn",
  "cold_passes",
  "warm_passes",
  "jwt_claims",
  "role",
  "include_plan",
]);

function mergeJoeExplainForAll(pgaiTool: SurfaceToolDef, dblabTool: SurfaceToolDef): SurfaceToolDef {
  const pgaiSchema = pgaiTool.inputSchema as { properties?: Record<string, unknown> };
  const dblabSchema = dblabTool.inputSchema as { properties?: Record<string, unknown> };
  return {
    ...pgaiTool,
    description: `${pgaiTool.description} Also accepts DBLab clone/DSN pass options (clone_id, dsn, cold_passes, warm_passes, jwt_claims, role, include_plan).`,
    inputSchema: {
      type: "object",
      properties: {
        ...(dblabSchema.properties ?? {}),
        ...(pgaiSchema.properties ?? {}),
      },
      required: ["query"],
      additionalProperties: false,
    },
  };
}

export function toolsForSurface(surface: McpSurface): SurfaceToolDef[] {
  if (surface === "pgai") return PGAI_TOOLS;
  if (surface === "dblab") return DBLAB_MCP_TOOLS;
  const dblabExplain = DBLAB_MCP_TOOLS.find((t) => t.name === "joe_explain");
  const pgaiList: SurfaceToolDef[] = dblabExplain
    ? PGAI_TOOLS.map((t) => (t.name === "joe_explain" ? mergeJoeExplainForAll(t, dblabExplain) : t))
    : PGAI_TOOLS;
  return [
    ...pgaiList,
    ...DBLAB_MCP_TOOLS.filter((t) => t.name !== "joe_explain"),
  ];
}

export function createMcpServer(
  rootOpts?: RootOptsLike,
  extra?: { debug?: boolean; surface?: McpSurface }
): Server {
  const surface: McpSurface = extra?.surface ?? "pgai";
  if (!MCP_SURFACES.includes(surface)) throw new Error(`--surface must be one of: ${MCP_SURFACES.join(", ")}`);
  const server = new Server(
    {
      name: "postgresai-mcp",
      version: pkg.version,
      title: "PostgresAI MCP Server",
    },
    { capabilities: { tools: {} } }
  );

  const tools = toolsForSurface(surface);
  server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools }));

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  server.setRequestHandler(CallToolRequestSchema, async (req: any, reqExtra?: { signal?: AbortSignal }): Promise<any> => {
    const callExtra = reqExtra?.signal ? { ...extra, signal: reqExtra.signal } : extra;
    const name = String(req?.params?.name ?? "");
    if (!tools.some((t) => t.name === name)) {
      return { content: [{ type: "text", text: `Unknown tool: ${name} (surface ${surface})` }], isError: true };
    }
    if (name === "joe_explain") {
      if (surface === "pgai") return handleToolCall(req, rootOpts, callExtra);
      if (surface === "dblab") return handleDblabMcpToolCall(req, rootOpts, callExtra);
      const reqArgs = (req?.params?.arguments ?? {}) as Record<string, unknown>;
      const useDblab = Object.keys(reqArgs).some(
        (k) => DBLAB_EXPLAIN_ONLY_ARGS.has(k) && reqArgs[k] !== undefined && reqArgs[k] !== null
      );
      return useDblab
        ? handleDblabMcpToolCall(req, rootOpts, callExtra)
        : handleToolCall(req, rootOpts, callExtra);
    }
    if (surface !== "pgai" && isDblabMcpTool(name)) return handleDblabMcpToolCall(req, rootOpts, callExtra);
    return handleToolCall(req, rootOpts, callExtra);
  });

  return server;
}

export async function startMcpServer(
  rootOpts?: RootOptsLike,
  extra?: { debug?: boolean; surface?: McpSurface }
): Promise<void> {
  const server = createMcpServer(rootOpts, extra);
  const transport = new StdioServerTransport();
  await server.connect(transport);
}
