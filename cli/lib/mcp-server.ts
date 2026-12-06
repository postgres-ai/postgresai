import pkg from "../package.json";
import * as config from "./config";
import { resolveMcpOrgScope } from "./org-scope-mcp";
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
  type ConfigChange,
} from "./issues";
import { fetchReports, fetchAllReports, fetchReportFiles, fetchReportFileData, parseFlexibleDate } from "./reports";
import { uploadFile, downloadFile, buildMarkdownLink, uploadAttachments, appendAttachmentsToContent } from "./storage";
import { resolveBaseUrls, type RootOptsLike as BaseUrlOpts } from "./util";
import { connect, parseUrl, platformDeps } from "./connect";
import { vcpusArg } from "./deploy-surface";
import {
  collectMonitoringCliffsReport,
  detectMonitoringDialect,
  resolveMonitoringInstanceId,
  runMonitoringQuery,
  simulateUpgrade,
  type CloudPlatform,
} from "./cliffs";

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

export async function handleToolCall(
  req: McpToolRequest,
  rootOpts?: RootOptsLike,
  extra?: { debug?: boolean }
): Promise<McpToolResponse> {
  const toolName = req.params.name;
  const args = (req.params.arguments as Record<string, unknown>) || {};

  const cfg = config.readConfig();
  const apiKey = (rootOpts?.apiKey || process.env.PGAI_API_KEY || cfg.apiKey || "").toString();
  const { apiBaseUrl, uiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

  const debug = Boolean(args.debug ?? extra?.debug);

  if (!apiKey) {
    return {
      content: [
        {
          type: "text",
          text: "API key is required. Run 'pgai auth' or set PGAI_API_KEY.",
        },
      ],
      isError: true,
    };
  }

  try {
    // `pgai mon deploy`, same steps and JSON; it does not wait for the box (a tool
    // call must return), so it answers provisioning with the next step.
    if (toolName === "deploy_monitoring") {
      const str = (v: unknown) => (v === undefined || v === null ? undefined : String(v));
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const url = String(args.database_url ?? "");
      const u = parseUrl(url);
      if (!u || !/^postgres(ql)?:$/.test(u.protocol)) {
        throw new Error("database_url must be postgresql://user:password@host:5432/dbname, with the password in it");
      }
      const result = await connect(url, {
        provider: args.provider ? String(args.provider) : undefined,
        clickhouseKey: args.clickhouse_key ? String(args.clickhouse_key) : undefined,
        coupon: args.coupon === undefined || args.coupon === null ? undefined : String(args.coupon),
        yes: args.yes === true,
        vcpus: args.vcpus === undefined || args.vcpus === null ? undefined : vcpusArg(String(args.vcpus)),
        monitoringUser: args.monitoring_user === undefined || args.monitoring_user === null ? undefined : String(args.monitoring_user),
        // Where the box runs (platform-all#972): the user's pick from a previous result's choices.
        cloud: args.cloud === undefined || args.cloud === null ? undefined : String(args.cloud),
        location: args.location === undefined || args.location === null ? undefined : String(args.location),
        // platform-all#987: the box's IP before the box.
        ipFirst: args.ip_first === true,
        ipAllowed: args.ip_allowed === true,
        // AWS PrivateLink for a private RDS (postgresai#454): the stack's outputs, and a printed SQL that ran.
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
        selfHosted: async () => { throw new Error("A self-hosted stack is set up from the CLI: pgai mon deploy <url> --self-hosted"); },
        localStackRunning: () => false,
        // An agent accepts a billed box with yes: true, never at a prompt.
        confirm: async () => false,
        progress: () => {},
      });
      return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }], isError: result.status === "failed" };
    }

    if (toolName === "list_issues") {
      // Under a global token org_id is REQUIRED with no silent cfg fallback
      // (issue #250): a default that spans every org the user can reach is
      // exactly how content lands in the wrong organization.
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const orgId = scope.orgId;
      const statusArg = args.status ? String(args.status) : undefined;
      let status: "open" | "closed" | undefined;
      if (statusArg === "open") status = "open";
      else if (statusArg === "closed") status = "closed";
      const limit = args.limit !== undefined ? Number(args.limit) : undefined;
      const offset = args.offset !== undefined ? Number(args.offset) : undefined;
      const hiddenOnly = Boolean(args.hidden_only);
      // Staff-only in effect, mirroring `issues list --hidden-only`: fetchIssuesPage
      // adds the server-side is_hidden=eq.true filter, which returns nothing for
      // a non-staff key (hidden rows are filtered out for them upstream anyway).
      const page = await fetchIssuesPage({ apiKey, apiBaseUrl, orgId, orgScope: scope.orgScope, status, limit, offset, hiddenOnly, debug });
      // Same "render is_hidden only when true" rule as `issues list`: a non-staff
      // MCP client can only ever get is_hidden=false, and emitting that false would
      // itself disclose the hidden-issue mechanism. Drop it unless it is true.
      const trimmed = page.items.map((issue) => presentIssue(issue));
      const content = [{ type: "text", text: JSON.stringify(trimmed, null, 2) }];
      // The CLI prints this line on stderr, which an MCP client never sees, so
      // it rides as a second block; the first stays the bare JSON array.
      const summary = issuesPageSummary(
        { shown: page.items.length, offset: page.offset, total: page.total, status, hiddenOnly },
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
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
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
        const uploaded = await uploadAttachments({ apiKey, orgScope: scope.orgScope, storageBaseUrl, attachmentPaths: attachments, debug });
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
        const uploaded = await uploadAttachments({ apiKey, orgScope: scope.orgScope, storageBaseUrl, attachmentPaths: attachments, debug });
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
        const uploaded = await uploadAttachments({ apiKey, orgScope: scope.orgScope, storageBaseUrl, attachmentPaths: attachments, debug });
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
        const uploaded = await uploadAttachments({ apiKey, orgScope: scope.orgScope, storageBaseUrl, attachmentPaths: attachments, debug });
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
      const result = await uploadFile({ apiKey, orgScope: scope.orgScope, storageBaseUrl, filePath, debug });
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
      if (!fileUrl) {
        return { content: [{ type: "text", text: "url is required" }], isError: true };
      }
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);
      const result = await downloadFile({ apiKey, orgScope: scope.orgScope, storageBaseUrl, fileUrl, outputPath, debug });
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
      const isDone = args.is_done !== undefined ? Boolean(args.is_done) : undefined;
      const status = args.status !== undefined ? String(args.status) : undefined;
      const statusReason = args.status_reason !== undefined ? String(args.status_reason) : undefined;

      // Validate that at least one update field is provided
      if (title === undefined && description === undefined &&
          isDone === undefined && status === undefined && statusReason === undefined) {
        return { content: [{ type: "text", text: "At least one field to update is required (title, description, is_done, status, or status_reason)" }], isError: true };
      }

      // Validate status value if provided
      if (status !== undefined && !["waiting_for_approval", "approved", "rejected"].includes(status)) {
        return { content: [{ type: "text", text: "status must be 'waiting_for_approval', 'approved', or 'rejected'" }], isError: true };
      }

      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      await updateActionItem({ apiKey, apiBaseUrl, actionItemId, title, description, isDone, status, statusReason, orgScope: scope.orgScope, debug });
      return { content: [{ type: "text", text: JSON.stringify({ success: true }, null, 2) }] };
    }

    // Reports Tools
    if (toolName === "list_reports") {
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const projectId = args.project_id !== undefined ? Number(args.project_id) : undefined;
      const status = args.status ? String(args.status) : undefined;
      const limit = args.limit !== undefined ? Number(args.limit) : undefined;
      const beforeDate = args.before_date ? parseFlexibleDate(String(args.before_date)) : undefined;
      const all = args.all === true;
      let reports;
      if (all) {
        reports = await fetchAllReports({ apiKey, apiBaseUrl, orgScope: scope.orgScope, projectId, status, limit, debug });
      } else {
        reports = await fetchReports({ apiKey, apiBaseUrl, orgScope: scope.orgScope, projectId, status, limit, beforeDate, debug });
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
      const rawDays = args.history_days !== undefined ? Number(args.history_days) : 30;
      const historyDays = Number.isFinite(rawDays) ? Math.max(7, Math.min(Math.round(rawDays), 180)) : 30;
      const report = await collectMonitoringCliffsReport({
        apiKey,
        apiBaseUrl,
        project,
        instanceId,
        orgId: scope.orgScope?.id,
        historyDays,
        platform: plat.value,
        includeConePoints: Boolean(args.include_cone_points),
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
      const rawDays = args.history_days !== undefined ? Number(args.history_days) : 30;
      const historyDays = Number.isFinite(rawDays) ? Math.max(7, Math.min(Math.round(rawDays), 180)) : 30;
      const report = await collectMonitoringCliffsReport({
        apiKey,
        apiBaseUrl,
        project,
        instanceId,
        orgId: scope.orgScope?.id,
        historyDays,
        platform: plat.value,
        includeConePoints: true,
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
      return { content: [{ type: "text", text: JSON.stringify(prefixMatches[0], null, 2) }] };
    }

    if (toolName === "simulate_upgrade_cliffs") {
      const scope = resolveMcpOrgScope(args, apiKey, cfg);
      if (scope.error) return scope.error;
      const targetPg = Number(String(args.target_pg_version ?? "").replace(/^pg/i, ""));
      if (!Number.isInteger(targetPg) || targetPg < 14 || targetPg > 25) {
        return { content: [{ type: "text", text: "target_pg_version must be an integer PostgreSQL major version (e.g., 18 or 19)" }], isError: true };
      }
      const project = args.project !== undefined ? String(args.project) : undefined;
      const instanceId = args.instance_id !== undefined ? String(args.instance_id) : undefined;
      if (!project && !instanceId) {
        return { content: [{ type: "text", text: "Either project or instance_id is required" }], isError: true };
      }
      const report = await collectMonitoringCliffsReport({
        apiKey,
        apiBaseUrl,
        project,
        instanceId,
        orgId: scope.orgScope?.id,
        historyDays: 7,
      });
      const sim = simulateUpgrade(report.items, report.target.pg_major, targetPg);
      return { content: [{ type: "text", text: JSON.stringify(sim, null, 2) }] };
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
                orgId: scope.orgScope?.id,
              })
            : "";
      if (!instanceId) {
        return { content: [{ type: "text", text: "Either project or instance_id is required" }], isError: true };
      }
      const requestedDialect = args.dialect ? String(args.dialect) : "auto";
      const dialect =
        requestedDialect === "sql" || requestedDialect === "v4_sql"
          ? "v4_sql"
          : requestedDialect === "promql" || requestedDialect === "v3_promql"
            ? "v3_promql"
            : await detectMonitoringDialect(apiKey, instanceId, { apiBaseUrl });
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
        { apiBaseUrl },
      );
      return { content: [{ type: "text", text: JSON.stringify(output, null, 2) }], isError: Boolean(output.error) };
    }

    throw new Error(`Unknown tool: ${toolName}`);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { content: [{ type: "text", text: message }], isError: true };
  }
}

export async function startMcpServer(rootOpts?: RootOptsLike, extra?: { debug?: boolean }): Promise<void> {
  const server = new Server(
    {
      name: "postgresai-mcp",
      version: pkg.version,
      title: "PostgresAI MCP Server",
    },
    { capabilities: { tools: {} } }
  );

  server.setRequestHandler(ListToolsRequestSchema, async () => {
    return {
      tools: [
        {
          name: "list_issues",
          description: "List issues from PostgresAI API (same as CLI 'issues list')",
          inputSchema: {
            type: "object",
            properties: {
              org_id: { type: "number", description: "Organization ID. Optional with a per-organization token (falls back to config); REQUIRED with a global token, which can reach every organization the user belongs to and will not assume one. Use orgs_list / `pgai orgs` to discover valid values." },
              status: { type: "string", description: "Filter by status: 'open', 'closed', or omit for all (note: the CLI defaults to open). Rows carry status as 'open'/'closed'." },
              limit: { type: "number", description: `Max number of issues to return (default: ${DEFAULT_ISSUES_LIMIT}; the API returns at most ${MAX_ISSUES_PER_REQUEST}). A second text block says which rows of how many were returned and how to get the rest.` },
              offset: { type: "number", description: "Number of issues to skip (default: 0)" },
              hidden_only: { type: "boolean", description: "List only hidden issues (PostgresAI staff; same as CLI --hidden-only)" },
              debug: { type: "boolean", description: "Enable verbose debug logs" },
            },
            additionalProperties: false,
          },
        },
        {
          name: "view_issue",
          description: "View a specific issue with its comments and who has seen it (seen_by). Viewing records the token owner in the issue's seen-by list as an AI agent.",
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
          name: "post_issue_comment",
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
          description: "Download a file from PostgresAI storage by URL (full URL under the storage base, or a relative path like /files/123/foo.png).",
          inputSchema: {
            type: "object",
            properties: {
              url: { type: "string", description: "Full URL (must be under the configured storage base) or relative storage path (e.g. /files/123/foo.png)" },
              ...ORG_ID_TOOL_PROPERTY,
              output_path: { type: "string", description: "Local destination path (default: derive filename from URL, save in CWD). When omitted, the path-traversal guard restricts the destination to CWD." },
              debug: { type: "boolean", description: "Enable verbose debug logs" },
            },
            required: ["url"],
            additionalProperties: false,
          },
        },
        // Action Items Tools
        {
          name: "view_action_item",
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
          description: "List action items for an issue",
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
          description: "Create a new action item for an issue",
          inputSchema: {
            type: "object",
            properties: {
              issue_id: { type: "string", description: "Issue ID (UUID)" },
              ...ORG_ID_TOOL_PROPERTY,
              title: { type: "string", description: "Action item title" },
              description: { type: "string", description: "Detailed description" },
              sql_action: { type: "string", description: "SQL command to execute, e.g. 'DROP INDEX CONCURRENTLY idx_unused;'" },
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
                description: "Configuration parameter changes",
              },
              debug: { type: "boolean", description: "Enable verbose debug logs" },
            },
            required: ["issue_id", "title"],
            additionalProperties: false,
          },
        },
        {
          name: "update_action_item",
          description: "Update an action item: mark as done/not done, approve/reject, or edit title/description",
          inputSchema: {
            type: "object",
            properties: {
              action_item_id: { type: "string", description: "Action item ID (UUID)" },
              ...ORG_ID_TOOL_PROPERTY,
              title: { type: "string", description: "New title" },
              description: { type: "string", description: "New description" },
              is_done: { type: "boolean", description: "Mark as done (true) or not done (false)" },
              status: { type: "string", description: "Approval status: 'waiting_for_approval', 'approved', or 'rejected'" },
              status_reason: { type: "string", description: "Reason for approval/rejection" },
              debug: { type: "boolean", description: "Enable verbose debug logs" },
            },
            required: ["action_item_id"],
            additionalProperties: false,
          },
        },
        {
          name: "deploy_monitoring",
          description: "Put a Postgres database under PostgresAI Cloud monitoring (same as `pgai mon deploy`): prepares the monitoring role (an admin URL creates it; otherwise returns the SQL), provisions the monitoring box, and returns JSON with status (ready | in_progress | deleting | deleted | inactive | action_required | failed: the same words as pgai dblab deploy), health_url (the project's Database health in the console), dashboard_url (Grafana, signing in with PostgresAI) and next (the exact next action). A billed box is provisioned only with yes: true: without it the result is action_required with the price (and requires_payment_method), so show the price to the user first. It does not wait for the box: call it again to see the status. Safe to call again. When PostgresAI can't reach the database the way an IP allowlist refuses (or with ip_first), the box's IP is reserved first and the result is action_required with step allow_ip (ip, cidr, host, port, reserved_until): give the user the cidr and port to allow on the database, then call again with ip_allowed: true. ClickHouse Managed Postgres, RDS and Supabase are detected from the host. An RDS instance that is not publicly accessible is monitored over AWS PrivateLink (no public IP, nothing opened): the user creates a CloudFormation stack in their AWS account from a link. Until the stack exists the result is action_required with step privatelink_stack and cfn_url: give the user the link to open in the RDS's AWS account (the stack keeps its name); once they say it is created, call again. When this machine's aws CLI can read the RDS (read-only; aws_profile picks the profile, no_aws: true skips it), the link is filled in and the stack is found by itself; otherwise pass vpce_service, the stack's VpceServiceName output. When the URL's user can't create the monitoring role, or this machine can't reach the database (a private RDS seen from outside its VPC), the result is action_required with step prepare_db, sql, nonce and monitoring_password: the user runs the SQL as the master user in that database, then call again with monitoring_password and nonce. host_stats: true adds host CPU, memory, disk and IOPS through a read-only role the stack creates (host_stats_role: its HostStatsRoleArn output, when not read from AWS). Aurora and RDS Proxy endpoints are not supported over PrivateLink. Supabase needs no password (PostgresAI prepares the database through the Supabase Management API): the first time, the result is action_required with a consent link in next; give it to the user to open and approve, then call again. Elsewhere the URL must carry its password, and only these query parameters: sslmode, channel_binding, application_name. PGAI_MON_PASSWORD, PGPASSWORD and CLICKHOUSE_KEY_ID + CLICKHOUSE_KEY_SECRET of the server process are not used (pass clickhouse_key), and a TLS failure is not retried in plaintext (say sslmode=disable for a server without TLS). For another database on a server PostgresAI already monitors for the org, an admin URL with sslmode=require (or verify-*), each query parameter once, is enough: PostgresAI fills in the password of postgres_ai_mon it keeps, over TLS only (on a server without TLS, pass the postgres_ai_mon URL; if nobody has its password, the user runs in a terminal: pgai mon instances delete the server's other databases, then pgai mon deploy <admin-url> --reset-password with PGAI_MON_PASSWORD set to a new one, then deploys them again with it).",
          inputSchema: {
            type: "object",
            properties: {
              ...ORG_ID_TOOL_PROPERTY,
              database_url: { type: "string", description: "postgresql:// URL with the password in it (admin, or the postgres_ai_mon role)" },
              provider: { type: "string", description: "generic (direct PostgreSQL URL; alias: self-managed) | clickhouse | rds | supabase (default: detected from the host)" },
              clickhouse_key: { type: "string", description: "ClickHouse Cloud API key as <key-id>:<key-secret> (Basic Service API Reader), for CPU, memory and disk" },
              yes: { type: "boolean", description: "Deploy: accept where the box runs and its price. Without it no box is provisioned, free or billed (on a platform without cloud choice, only a billed one waits for it): the result has status action_required with cloud, location, location_reason_text, price and choices (each cloud's locations); show them to the user, then call again with yes: true (and cloud/location if they chose another place)" },
              cloud: { type: "string", description: "Where the monitoring box runs: aws or hetzner (default: the database's cloud, else the platform's default). One of the result's choices" },
              location: { type: "string", description: "A location of that cloud, from the result's choices (default: the database's region, else the cloud's default)" },
              coupon: { type: "string", description: "Stripe promotion code for the organization's monitoring subscription (applies when it is first created)" },
              vcpus: { type: "integer", minimum: 1, maximum: 1024, description: "vCPUs of the database server. Without it there is no AAS (database load) data for this database: ask the user for it" },
              monitoring_user: { type: "string", description: "Monitoring role to create or use (default postgres_ai_mon). A custom role always carries its own password: PostgresAI keeps only postgres_ai_mon's, so pass the role's own URL as database_url (an admin URL creates only postgres_ai_mon). Not for Supabase, where PostgresAI creates postgres_ai_mon, nor for a private RDS over AWS PrivateLink" },
              ip_first: { type: "boolean", description: "Reserve the monitoring box's IP and stop before the box (even when PostgresAI can reach the database), so the user can allow it on the database first. The result is action_required with step allow_ip: ip, cidr, host, port, reserved_until" },
              ip_allowed: { type: "boolean", description: "The database now allows the reserved IP (a previous result's step allow_ip): create the box with it. Give the user the cidr and port to allow first, and call with ip_allowed: true only once they confirm" },
              privatelink: { type: "boolean", description: "RDS: true monitors it over AWS PrivateLink (it is not publicly accessible), false directly (it is). Default: decided from AWS or public DNS; asked (action_required) when neither tells" },
              vpce_service: { type: "string", description: "RDS over PrivateLink: the stack's VpceServiceName output (com.amazonaws.vpce.<region>.vpce-svc-<id>), from the user, after step privatelink_stack" },
              host_stats: { type: "boolean", description: "RDS over PrivateLink: also host CPU, memory, disk and IOPS, through a read-only role the stack creates in the user's account" },
              host_stats_role: { type: "string", description: "RDS over PrivateLink with host_stats: the stack's HostStatsRoleArn output, when it is not read from AWS" },
              aws_profile: { type: "string", description: "RDS: the aws CLI profile that reads the RDS and its stack (read-only); default: the aws CLI's own (AWS_PROFILE, default, the instance role)" },
              no_aws: { type: "boolean", description: "RDS: do not use the aws CLI on this machine" },
              terraform: { type: "boolean", description: "RDS over PrivateLink: write the stack as a Terraform module (in the current directory) instead of the CloudFormation link" },
              monitoring_password: { type: "string", description: "RDS over PrivateLink: the monitoring_password of a prepare_db result whose SQL the user ran (with nonce)" },
              nonce: { type: "string", description: "RDS over PrivateLink: the nonce of that prepare_db result" },
              debug: { type: "boolean", description: "Enable verbose debug logs" },
            },
            required: ["database_url"],
            additionalProperties: false,
          },
        },
        // Reports Tools
        {
          name: "list_reports",
          description: "List checkup reports. Returns report metadata: id, project, status, timestamps. Use get_report_data to fetch actual report content. Supports date-based filtering with before_date.",
          inputSchema: {
            type: "object",
            properties: {
              ...ORG_ID_TOOL_PROPERTY,
              project_id: { type: "number", description: "Filter by project ID" },
              status: { type: "string", description: "Filter by status (e.g., 'completed')" },
              limit: { type: "number", description: "Max number of reports to return (default: 20)" },
              before_date: { type: "string", description: "Show reports created before this date (YYYY-MM-DD, DD.MM.YYYY, YYYY-MM-DD HH:mm, etc.)" },
              all: { type: "boolean", description: "Fetch all reports (paginated automatically)" },
              debug: { type: "boolean", description: "Enable verbose debug logs" },
            },
            additionalProperties: false,
          },
        },
        {
          name: "list_report_files",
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
        // Cliffs & Walls v2 & Monitoring Query Tools
        {
          name: "list_walls_and_cliffs",
          description:
            "Evaluate version-aware PostgreSQL Walls (hard limits: 64 TiB cloud storage, 32 TiB table, int4 PK/seq, XID/MultiXact wraparound, connections, lock table, WAL slots, columns) and Performance Cliffs (LockManager fast-path, temp spilling, SubtransSLRU, UUIDv4 RAM cliff, NOTIFY global lock, SInval, MultiXact SLRU, disk IO, replica apply, autovacuum, lock_timeout tie-break, memory OOM, WALInsert, invalid indexes). Uses v4 DuckDB or v3 VictoriaMetrics time-series for regime-aware forecasting with 80% confidence cones.",
          inputSchema: {
            type: "object",
            properties: {
              ...ORG_ID_TOOL_PROPERTY,
              project: { type: "string", description: "Project ID, alias, or name" },
              instance_id: { type: "string", description: "Monitoring instance UUID (alternative to project)" },
              history_days: { type: "number", description: "Days of monitoring history for forecasting (default: 30)" },
              platform: { type: "string", enum: ["aws_rds", "aws_aurora", "gcp_cloudsql", "supabase", "azure_flex", "self_hosted"], description: "Cloud platform ceiling override" },
              include_safe: { type: "boolean", description: "Include SAFE and UNKNOWN items (default: false)" },
              include_cone_points: { type: "boolean", description: "Include projected p10/p50/p90 forecast cone points" },
            },
            additionalProperties: false,
          },
        },
        {
          name: "inspect_wall_or_cliff",
          description:
            "Deep-dive inspection of one specific Wall or Performance Cliff (e.g., W1_total_storage, W5_multixact_members, C1_lockmanager_fastpath, C3_subtrans_slru). Returns forecast cones, armed precursors, reclaim runway simulation, PG version behavior, and concrete remediation steps.",
          inputSchema: {
            type: "object",
            properties: {
              ...ORG_ID_TOOL_PROPERTY,
              item_id: { type: "string", description: "Wall or cliff ID (e.g., W1_total_storage, C1_lockmanager_fastpath)" },
              project: { type: "string", description: "Project ID, alias, or name" },
              instance_id: { type: "string", description: "Monitoring instance UUID (alternative to project)" },
              history_days: { type: "number", description: "Days of monitoring history for forecasting (default: 30)" },
              platform: { type: "string", enum: ["aws_rds", "aws_aurora", "gcp_cloudsql", "supabase", "azure_flex", "self_hosted"] },
            },
            required: ["item_id"],
            additionalProperties: false,
          },
        },
        {
          name: "simulate_upgrade_cliffs",
          description:
            "Simulate how upgrading to a newer PostgreSQL major version (e.g., PG18 or PG19) eliminates or mitigates active Walls and Performance Cliffs for a project.",
          inputSchema: {
            type: "object",
            properties: {
              ...ORG_ID_TOOL_PROPERTY,
              target_pg_version: { type: "number", description: "Target PostgreSQL major version (e.g., 18 or 19)" },
              project: { type: "string", description: "Project ID, alias, or name" },
              instance_id: { type: "string", description: "Monitoring instance UUID (alternative to project)" },
            },
            required: ["target_pg_version"],
            additionalProperties: false,
          },
        },
        {
          name: "query_monitoring",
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
      ],
    };
  });

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  server.setRequestHandler(CallToolRequestSchema, async (req: any): Promise<any> => {
    return handleToolCall(req, rootOpts, extra);
  });

  const transport = new StdioServerTransport();
  await server.connect(transport);
}
