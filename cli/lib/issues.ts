import { formatHttpError, maskSecret, normalizeBaseUrl } from "./util";
import { buildAuthHeaders, type OrgScope } from "./org-scope";

/**
 * Issue status constants.
 * Used in updateIssue to change issue state.
 */
export const IssueStatus = {
  /** Issue is open and active */
  OPEN: 0,
  /** Issue is closed/resolved */
  CLOSED: 1,
} as const;

/**
 * Represents a PostgreSQL configuration parameter change recommendation.
 * Used in action items to suggest config tuning.
 */
export interface ConfigChange {
  /** PostgreSQL configuration parameter name (e.g., 'work_mem', 'shared_buffers') */
  parameter: string;
  /** Recommended value for the parameter (e.g., '256MB', '4GB') */
  value: string;
}

/**
 * Headers for every issue-scoped request.
 *
 * `x-pgai-include-hidden` is the server's opt-in for staff-only hidden issues
 * (platform-all #562). It is a client capability declaration, not a user
 * preference: it says "this client knows hidden issues exist and will mark
 * them". The platform default-excludes hidden rows from any token caller that
 * does not send it, precisely because old CLI versions, curl, scripts and MCP
 * clients cannot be upgraded on demand and would otherwise render
 * staff-internal commentary as an ordinary issue.
 *
 * Every issue-scoped request carries it, reads and writes alike. The same
 * staff predicate gates the v1.issue_comments and v1.issue_action_items views
 * and the issue_hidden_access_check() guard on issue_update /
 * issue_comment_create / issue_comment_update / issue_action_item_*, so a
 * request without it cannot reach a hidden issue's comments or action items,
 * or update it — and it fails silently, because that guard raises PT404 with
 * the same shape as "no such issue". Do not strip it from a path just because
 * that path does not print the flag.
 *
 * The display obligation is the narrower one: wherever the issue ITSELF is
 * rendered — `issues list`, `issues view`, and their MCP counterparts — route
 * it through withVisibleHiddenFlag(). Sub-resources inherit their marking from
 * the issue view.
 *
 * Non-staff callers are unaffected: the server never has hidden rows to return
 * to them, with or without the header.
 */
export function issueRequestHeaders(
  apiKey: string,
  orgScope?: OrgScope
): Record<string, string> {
  // Delegates to buildAuthHeaders so org scoping (global tokens, #327) keeps
  // working: this only layers the hidden-issue capability on top.
  return buildAuthHeaders(apiKey, orgScope, {
    Prefer: "return=representation",
    "x-pgai-include-hidden": "true",
  });
}

export interface IssueActionItem {
  id: string;
  issue_id: string;
  title: string;
  description: string | null;
  severity: number;
  is_done: boolean;
  done_by: number | null;
  done_at: string | null;
  status: string;
  status_reason: string | null;
  status_changed_by: number | null;
  status_changed_at: string | null;
  sql_action: string | null;
  configs: ConfigChange[];
  created_at: string;
  updated_at: string;
}

/**
 * Summary of an action item (minimal fields for list views).
 * Used in issue detail responses to provide quick overview of action items.
 */
export interface IssueActionItemSummary {
  /** Action item ID (UUID) */
  id: string;
  /** Action item title */
  title: string;
}

export interface Issue {
  id: string;
  title: string;
  description: string | null;
  created_at: string;
  updated_at: string;
  status: number;
  url_main: string | null;
  urls_extra: string[] | null;
  data: unknown | null;
  author_id: number;
  org_id: number;
  project_id: number | null;
  is_ai_generated: boolean;
  assigned_to: number[] | null;
  labels: string[] | null;
  is_edited: boolean;
  author_display_name: string;
  comment_count: number;
  action_items: IssueActionItem[];
  // Staff-only hidden issues (platform-all #562). Never true for a non-staff
  // caller: the API filters hidden rows out server-side, so a non-staff
  // response can only ever carry false. Display it ONLY when true — printing
  // "is_hidden: false" would tell a customer the mechanism exists.
  is_hidden?: boolean;
}

export interface IssueComment {
  id: string;
  issue_id: string;
  author_id: number;
  parent_comment_id: string | null;
  content: string;
  created_at: string;
  updated_at: string;
  data: unknown | null;
}

export type IssueListItem = Pick<
  Issue,
  "id" | "title" | "status" | "created_at" | "updated_at" | "project_id" | "comment_count" | "is_hidden"
> & {
  /** v1.issues.labels: [{id, name, color}] from the issue's labels. */
  labels?: IssueLabel[] | null;
};

/** One entry of v1.issues.labels (public.get_issue_labels). */
export interface IssueLabel {
  id?: string;
  name: string;
  color?: string;
}

/**
 * The issue's priority from its labels: the most urgent of P1, P2, P3, or
 * null (postgresai #543). CheckupLoop issues get their P label from the bot
 * when published.
 */
export function issuePriorityFromLabels(labels: unknown): IssuePriority | null {
  if (!Array.isArray(labels)) return null;
  const names = new Set(
    labels.map((l) =>
      (l && typeof l === "object" ? String((l as IssueLabel).name ?? "") : String(l)).trim().toUpperCase()
    )
  );
  return ISSUE_PRIORITIES.find((p) => names.has(p)) ?? null;
}

/**
 * A list row as `issues list` and `list_issues` print it: label names instead
 * of label objects, and the priority read from them.
 */
export function presentIssueListItem(row: IssueListItem) {
  const labels = Array.isArray(row.labels)
    ? row.labels.map((l) => (l && typeof l === "object" ? String(l.name) : String(l)))
    : [];
  return presentIssue({
    id: row.id,
    title: row.title,
    status: row.status,
    priority: issuePriorityFromLabels(row.labels),
    labels,
    created_at: row.created_at,
    updated_at: row.updated_at,
    project_id: row.project_id,
    comment_count: row.comment_count,
    is_hidden: row.is_hidden,
  });
}

export const ISSUE_PRIORITIES = ["P1", "P2", "P3"] as const;
export type IssuePriority = (typeof ISSUE_PRIORITIES)[number];

/**
 * "P1,p2" or ["P1","P2"] -> ["P1","P2"]. Throws on anything else, before any
 * request is sent (postgresai #543).
 */
export function parseIssuePriorities(value: string | string[]): IssuePriority[] {
  const parts = (Array.isArray(value) ? value : value.split(","))
    .map((v) => String(v).trim().toUpperCase())
    .filter((v) => v !== "");
  if (parts.length === 0) throw new Error("priority must list P1, P2 or P3");
  for (const p of parts) {
    if (!(ISSUE_PRIORITIES as readonly string[]).includes(p)) {
      throw new Error(`priority must be P1, P2 or P3, not '${p}'`);
    }
  }
  return [...new Set(parts)] as IssuePriority[];
}

const UPDATED_AFTER_RE =
  /^(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):(\d{2})(?::(\d{2})(?:\.\d{1,9})?)?(Z|[+-]\d{2}:\d{2})?)?$/;

/**
 * Check an updated-after value and return what to send (postgresai #543).
 * `name` is the argument name for the error: "updated-after" for the CLI,
 * "updated_after" for MCP.
 * A time with an offset goes out unchanged. PostgREST gives microseconds, and
 * a rounded value would match that issue again.
 * A bare date is midnight UTC. A time without an offset is UTC.
 * Any other value throws before a request is sent.
 * This filter cannot watch for changes: a newly published issue keeps its
 * creation time as updated_at, and a new comment does not change updated_at.
 */
export function parseUpdatedAfter(value: string, name: string): string {
  const raw = String(value).trim();
  const fail = () =>
    new Error(
      `${name} must be an ISO date or time, e.g. 2026-11-01 or 2026-11-01T09:00:00Z (no offset = UTC), not '${raw}'`
    );
  const m = UPDATED_AFTER_RE.exec(raw);
  if (!m) throw fail();
  const [, y, mo, d, hh, mi, ss, offset] = m;
  const day = new Date(Date.UTC(Number(y), Number(mo) - 1, Number(d)));
  if (day.getUTCFullYear() !== Number(y) || day.getUTCMonth() !== Number(mo) - 1 || day.getUTCDate() !== Number(d)) {
    throw fail();
  }
  if (hh !== undefined && (Number(hh) > 23 || Number(mi) > 59 || (ss !== undefined && Number(ss) > 59))) throw fail();
  // Postgres takes UTC offsets up to ±15:59.
  if (offset !== undefined && (Number(offset.slice(1, 3)) > 15 || Number(offset.slice(4, 6)) > 59)) throw fail();
  if (hh === undefined) return `${raw}T00:00:00Z`;
  return offset === undefined ? `${raw}Z` : raw;
}

export type IssuesSort = "id" | "updated";

export function parseIssuesSort(value: string): IssuesSort {
  const v = String(value).trim().toLowerCase();
  if (v === "id" || v === "updated") return v;
  throw new Error(`sort must be id or updated, not '${value}'`);
}

export type IssueDetail = Pick<Issue, "id" | "title" | "description" | "status" | "created_at" | "author_display_name" | "is_hidden"> & {
  action_items: IssueActionItemSummary[];
};

/**
 * Drop `is_hidden` from an issue unless it is actually true.
 *
 * Hidden issues are staff-only (platform-all #562) and the API filters them out
 * server-side for everyone else, so a non-staff caller's rows can only ever
 * carry `is_hidden: false`. Rendering that would disclose to a customer that a
 * hidden-issue mechanism exists — the opposite of the point — so the flag is
 * shown only when set. Mirrors the console, which renders its HiddenIssueChip
 * on `issue.is_hidden &&` rather than on the caller's staff status.
 */
export function withVisibleHiddenFlag<T extends { is_hidden?: boolean }>(
  issue: T
): Omit<T, "is_hidden"> & { is_hidden?: true } {
  // The return type is deliberately narrower than T: after this call the key is
  // either absent or true, never false.
  type Visible = Omit<T, "is_hidden"> & { is_hidden?: true };
  if (!issue || issue.is_hidden === true) {
    return issue as Visible;
  }
  if (!("is_hidden" in issue)) {
    return issue as Visible;
  }
  const { is_hidden: _dropped, ...rest } = issue;
  return rest as Visible;
}

/**
 * Render `status` as the word the console shows (0 → open, 1 → closed) and
 * apply the hidden-flag rule, so every read surface (list, view, MCP) prints
 * the same shape (postgresai #367). An unexpected number is passed through
 * untouched rather than mislabelled.
 */
export function presentIssue<T extends { status: number; is_hidden?: boolean }>(
  issue: T
): Omit<T, "status" | "is_hidden"> & { status: IssueStatusLabel | number; is_hidden?: true } {
  type Presented = Omit<T, "status" | "is_hidden"> & { status: IssueStatusLabel | number; is_hidden?: true };
  const visible = withVisibleHiddenFlag(issue);
  return { ...visible, status: issueStatusLabel(issue.status) } as Presented;
}

export type IssueStatusLabel = "open" | "closed";

export function issueStatusLabel(status: number): IssueStatusLabel | number {
  if (status === IssueStatus.OPEN) return "open";
  if (status === IssueStatus.CLOSED) return "closed";
  return status;
}

export interface FetchIssuesParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  orgId?: number;
  status?: "open" | "closed";
  limit?: number;
  offset?: number;
  hiddenOnly?: boolean;
  /** Only issues with one of these P labels (postgresai #543). */
  priorities?: IssuePriority[];
  /** Only issues updated after this time (ISO; see parseUpdatedAfter). */
  updatedAfter?: string;
  /** "id" (default, newest created first) or "updated" (last updated first). */
  sort?: IssuesSort;
  debug?: boolean;
}

/** Rows `issues list` and `list_issues` return when no limit is given. */
export const DEFAULT_ISSUES_LIMIT = 50;

/** The most rows the API returns for one request (PostgREST max-rows). */
export const MAX_ISSUES_PER_REQUEST = 500;

export interface IssuesPage {
  items: IssueListItem[];
  /** Rows skipped before this page. */
  offset: number;
  /** All rows matching the filters, or null when the server did not say. */
  total: number | null;
}

/**
 * The total from a PostgREST `Content-Range` header: "0-19/43" and "*\/43"
 * give 43; "0-19/*", a malformed value or no header give null.
 */
export function parseContentRangeTotal(header: string | null): number | null {
  const match = /\/(\d+)\s*$/.exec(header ?? "");
  return match ? Number(match[1]) : null;
}

/**
 * The line that tells the caller where this page sits in the whole list, so
 * a short page is never mistaken for the complete list:
 * "Showing 1–50 of 120 open issues. Use --offset 50 for the next page, or
 * --limit 120 for all." The line names every filter ("No open P1/P2
 * issues."), so no match does not read as no issues. `option` renders a
 * parameter for the caller's surface (CLI flag or MCP argument). Null when
 * the total is unknown.
 */
export function issuesPageSummary(
  page: {
    shown: number;
    offset: number;
    total: number | null;
    status?: "open" | "closed";
    hiddenOnly?: boolean;
    priorities?: IssuePriority[];
    updatedAfter?: string;
  },
  option: (name: "offset" | "limit", value: number) => string = (name, value) => `--${name} ${value}`
): string | null {
  const { shown, offset, total, status, hiddenOnly, priorities, updatedAfter } = page;
  if (total === null) return null;
  const noun =
    [hiddenOnly ? "hidden" : "", status ?? "", (priorities ?? []).join("/"), "issues"].filter(Boolean).join(" ") +
    (updatedAfter ? ` updated after ${updatedAfter}` : "");
  if (total === 0) return `No ${noun}.`;
  if (shown === 0 && offset >= total) {
    return `Showing none of ${total} ${noun}: ${option("offset", offset)} is past the end.`;
  }
  if (shown === 0) return `Showing none of ${total} ${noun}.`;
  const last = offset + shown;
  let line = `Showing ${offset + 1}–${last} of ${total} ${noun}.`;
  if (last < total) {
    line += ` Use ${option("offset", last)} for the next page`;
    line += total <= MAX_ISSUES_PER_REQUEST ? `, or ${option("limit", total)} for all.` : ".";
  }
  return line;
}

/** The columns `issues list` asks for (postgresai #543: updated_at, labels, project_id, comment_count). */
const ISSUE_LIST_COLUMNS = "id,title,status,created_at,updated_at,labels,project_id,comment_count,is_hidden";

export async function fetchIssues(params: FetchIssuesParams): Promise<IssueListItem[]> {
  return (await fetchIssuesPage(params)).items;
}

/** One page of issues plus the total matching the filters. */
export async function fetchIssuesPage(params: FetchIssuesParams): Promise<IssuesPage> {
  const { apiKey, apiBaseUrl, orgScope, orgId, status, hiddenOnly, priorities, updatedAfter, sort, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  // v1.issues_list answers 400 for a limit outside 1..500 or a negative
  // offset, so send values in that range. A value that is not a number gets
  // the default.
  const requestedLimit = Math.trunc(params.limit ?? DEFAULT_ISSUES_LIMIT);
  const limit = Number.isNaN(requestedLimit)
    ? DEFAULT_ISSUES_LIMIT
    : Math.min(Math.max(requestedLimit, 1), MAX_ISSUES_PER_REQUEST);
  const offset = Number.isFinite(params.offset) ? Math.max(Math.trunc(params.offset!), 0) : 0;

  const base = normalizeBaseUrl(apiBaseUrl);

  // Try the indexed POST /rpc/issues_list endpoint first (platform-all #1375),
  // which returns { items, total } using Index Only Scan without PostgREST's
  // count=exact overhead. On 404 (older server without the RPC), transparently
  // fall back to GET /issues below.
  const rpcUrl = `${base}/rpc/issues_list`;
  const rpcHeaders: Record<string, string> = {
    ...issueRequestHeaders(apiKey, orgScope),
    "Content-Type": "application/json",
  };
  const rpcBody = JSON.stringify({
    p_org_id: typeof orgId === "number" ? orgId : null,
    p_status: status === "open" ? IssueStatus.OPEN : status === "closed" ? IssueStatus.CLOSED : null,
    p_hidden_only: Boolean(hiddenOnly),
    p_priorities: priorities && priorities.length > 0 ? priorities : null,
    p_updated_after: updatedAfter || null,
    p_sort: sort === "updated" ? "updated" : "id",
    p_limit: limit,
    p_offset: offset,
    p_include_count: true,
  });

  if (debug) {
    const debugHeaders: Record<string, string> = { ...rpcHeaders, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: POST URL: ${rpcUrl}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
    console.error(`Debug: Request body: ${rpcBody}`);
  }

  const rpcResponse = await fetch(rpcUrl, {
    method: "POST",
    headers: rpcHeaders,
    body: rpcBody,
  });
  const rpcData = await rpcResponse.text();

  if (debug) {
    console.error(`Debug: Response status: ${rpcResponse.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(rpcResponse.headers.entries()))}`);
  }

  if (rpcResponse.ok) {
    try {
      const parsed = JSON.parse(rpcData);
      if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.items)) {
        throw new Error("unexpected shape");
      }
      const total = typeof parsed.total === "number" && Number.isFinite(parsed.total) ? parsed.total : null;
      return { items: parsed.items as IssueListItem[], offset, total };
    } catch {
      throw new Error(`Failed to parse issues response: ${rpcData}`);
    }
  }

  if (rpcResponse.status !== 404) {
    throw new Error(formatHttpError("Failed to fetch issues", rpcResponse.status, rpcData));
  }

  if (debug) {
    console.error(`Debug: POST /rpc/issues_list returned 404; falling back to GET /issues`);
  }

  // Fallback for older servers without v1.issues_list RPC: GET /issues.
  const url = new URL(`${base}/issues`);
  // is_hidden is assumed present on v1.issues (platform migration
  // 20260803_issue_hidden_flag, on main since 2026-08-06). There is no
  // capability probe: against an endpoint older than that, PostgREST answers
  // 42703 and `issues list` fails outright rather than just losing the flag.
  url.searchParams.set("select", ISSUE_LIST_COLUMNS);
  url.searchParams.set("order", sort === "updated" ? "updated_at.desc,id.desc" : "id.desc");
  url.searchParams.set("limit", String(limit));
  url.searchParams.set("offset", String(offset));
  if (typeof orgId === "number") {
    url.searchParams.set("org_id", `eq.${orgId}`);
  }
  if (hiddenOnly) {
    // Staff-only in effect: a non-staff caller never has hidden rows to match,
    // so this returns an empty list rather than leaking anything.
    url.searchParams.set("is_hidden", "eq.true");
  }
  if (status === "open") {
    url.searchParams.set("status", "eq.0");
  } else if (status === "closed") {
    url.searchParams.set("status", "eq.1");
  }
  if (updatedAfter) {
    url.searchParams.set("updated_at", `gt.${updatedAfter}`);
  }
  if (priorities && priorities.length > 0) {
    // labels is a jsonb array of {id, name, color}: containment matches a
    // label by name. Orgs may use lowercase p1/p2/p3 labels (platform-all #1340),
    // so match both upper and lower case for each requested priority.
    const has = (name: string) => `labels.cs.[{"name":"${name}"}]`;
    const clauses = priorities.flatMap((p) => [has(p), has(p.toLowerCase())]);
    url.searchParams.set("or", `(${clauses.join(",")})`);
  }

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);
  // count=exact makes the server put the total in Content-Range ("0-19/43").
  // One Prefer header carrying both preferences: a second one would replace
  // the first.
  headers.Prefer = `${headers.Prefer}, count=exact`;

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: GET URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
  }

  const response = await fetch(url.toString(), {
    method: "GET",
    headers,
  });
  const data = await response.text();

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const total = parseContentRangeTotal(response.headers.get("content-range"));

  // With count=exact, PostgREST answers an offset past the last row with 416
  // (range not satisfiable) and "*/<total>". That is an empty page, as it was
  // before the count was asked for, not an error. Any other 416 is an error.
  if (response.status === 416 && total !== null && offset >= total) {
    return { items: [], offset, total };
  }

  if (response.ok) {
    try {
      return { items: JSON.parse(data) as IssueListItem[], offset, total };
    } catch {
      throw new Error(`Failed to parse issues response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to fetch issues", response.status, data));
  }
}


export interface FetchIssueCommentsParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  issueId: string;
  debug?: boolean;
}

export async function fetchIssueComments(params: FetchIssueCommentsParams): Promise<IssueComment[]> {
  const { apiKey, apiBaseUrl, orgScope, issueId, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!issueId) {
    throw new Error("issueId is required");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/issue_comments?issue_id=eq.${encodeURIComponent(issueId)}`);

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: GET URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
  }

  const response = await fetch(url.toString(), {
    method: "GET",
    headers,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      return JSON.parse(data) as IssueComment[];
    } catch {
      throw new Error(`Failed to parse issue comments response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to fetch issue comments", response.status, data));
  }
}

/** How an issue was first opened ("seen by", platform-all #1085). */
export type SeenVia = "console" | "cli" | "agent";

/**
 * Environment variables AI coding agents set in the shells they run
 * commands in (presence is enough). Community-documented, not vendor
 * contracts: an agent not listed here reads as "cli".
 */
export const AGENT_ENV_MARKERS = [
  "AI_AGENT", // proposed cross-tool standard
  "CLAUDECODE", // Claude Code
  "CURSOR_AGENT", // Cursor CLI agent
  "GEMINI_CLI", // Gemini CLI
  "CODEX_SANDBOX", // OpenAI Codex
  "CODEX_THREAD_ID", // OpenAI Codex
] as const;

/**
 * How `issues view` was run: PGAI_VIA=agent|cli decides when set; else an
 * agent's environment marker means "agent"; else "cli".
 */
export function cliViewVia(env: Record<string, string | undefined> = process.env): "cli" | "agent" {
  const explicit = env.PGAI_VIA?.trim().toLowerCase();
  if (explicit === "agent" || explicit === "cli") return explicit;
  return AGENT_ENV_MARKERS.some((name) => (env[name] ?? "") !== "") ? "agent" : "cli";
}

export interface SeenByEntry {
  user_id: number;
  /** null when the user has no first or last name */
  name: string | null;
  via: SeenVia;
  first_seen_at: string;
  /** The latest open and how (platforms with comment "seen by"). */
  last_seen_at?: string;
  last_via?: SeenVia;
}

export interface RecordIssueViewParams {
  apiKey: string;
  orgScope?: OrgScope;
  apiBaseUrl: string;
  issueId: string;
  via: "cli" | "agent";
  debug?: boolean;
  /** Give up after this long; the issue is printed either way. */
  timeoutMs?: number;
}

/**
 * Tell the platform the token owner opened this issue and get back who has
 * seen it, oldest first. Only the first view per person is kept, and shared
 * (non-personal) org tokens are not recorded.
 *
 * Display-only, so it never fails `issues view`: an older platform without
 * the rpc (404), a timeout or any other error returns null and the caller
 * simply prints no seen_by.
 */
export async function recordIssueView(params: RecordIssueViewParams): Promise<SeenByEntry[] | null> {
  const { apiKey, apiBaseUrl, orgScope, issueId, via, debug, timeoutMs = 3000 } = params;
  const url = `${normalizeBaseUrl(apiBaseUrl)}/rpc/issue_view_record`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { ...issueRequestHeaders(apiKey, orgScope), "Content-Type": "application/json" },
      body: JSON.stringify({ issue_id: issueId, via }),
      signal: controller.signal,
    });
    if (debug) {
      console.error(`Debug: POST ${url} -> ${response.status}`);
    }
    if (!response.ok) return null;
    const data = await response.json();
    return Array.isArray(data) ? (data as SeenByEntry[]) : null;
  } catch (err) {
    if (debug) {
      console.error(`Debug: recording the issue view failed: ${err instanceof Error ? err.message : String(err)}`);
    }
    return null;
  } finally {
    clearTimeout(timer);
  }
}

export interface FetchIssueParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  issueId: string;
  debug?: boolean;
}

export async function fetchIssue(params: FetchIssueParams): Promise<IssueDetail | null> {
  const { apiKey, apiBaseUrl, orgScope, issueId, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!issueId) {
    throw new Error("issueId is required");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/issues`);
  url.searchParams.set("select", "id,title,description,status,created_at,author_display_name,action_items,is_hidden");
  url.searchParams.set("id", `eq.${issueId}`);
  url.searchParams.set("limit", "1");

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: GET URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
  }

  const response = await fetch(url.toString(), {
    method: "GET",
    headers,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      const parsed = JSON.parse(data);
      const rawIssue = Array.isArray(parsed) ? parsed[0] : parsed;
      if (!rawIssue) {
        return null;
      }
      // Map action_items to summary (id, title only)
      const actionItemsSummary: IssueActionItemSummary[] = Array.isArray(rawIssue.action_items)
        ? rawIssue.action_items.map((item: IssueActionItem) => ({ id: item.id, title: item.title }))
        : [];
      return {
        id: rawIssue.id,
        title: rawIssue.title,
        description: rawIssue.description,
        status: rawIssue.status,
        created_at: rawIssue.created_at,
        author_display_name: rawIssue.author_display_name,
        action_items: actionItemsSummary,
        // Carry the raw flag through; withVisibleHiddenFlag() normalizes it so
        // false/undefined disappear and only a genuine `true` is rendered.
        is_hidden: rawIssue.is_hidden,
      } as IssueDetail;
    } catch {
      throw new Error(`Failed to parse issue response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to fetch issue", response.status, data));
  }
}

export interface CreateIssueParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  title: string;
  orgId: number;
  description?: string;
  projectId?: number;
  labels?: string[];
  /**
   * Create the issue as staff-only hidden (platform-all #562). Sent only when
   * true; the server rejects it for a non-staff credential (PT403).
   */
  hidden?: boolean;
  debug?: boolean;
}

export interface CreatedIssue {
  id: string;
  title: string;
  description: string | null;
  created_at: string;
  status: number;
  project_id: number | null;
  labels: string[] | null;
}

/**
 * Create a new issue in the PostgresAI platform.
 *
 * @param params - The parameters for creating an issue
 * @param params.apiKey - API key for authentication
 * @param params.apiBaseUrl - Base URL for the API
 * @param params.title - Issue title (required)
 * @param params.orgId - Organization ID (required)
 * @param params.description - Optional issue description
 * @param params.projectId - Optional project ID to associate with
 * @param params.labels - Optional array of label strings
 * @param params.debug - Enable debug logging
 * @returns The created issue object
 * @throws Error if API key, title, or orgId is missing, or if the API call fails
 */
export async function createIssue(params: CreateIssueParams): Promise<CreatedIssue> {
  const { apiKey, apiBaseUrl, orgScope, title, orgId, description, projectId, labels, hidden, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!title) {
    throw new Error("title is required");
  }
  if (typeof orgId !== "number") {
    throw new Error("orgId is required");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/rpc/issue_create`);

  const bodyObj: Record<string, unknown> = {
    title: title,
    org_id: orgId,
  };
  if (description !== undefined) {
    bodyObj.description = description;
  }
  if (projectId !== undefined) {
    bodyObj.project_id = projectId;
  }
  if (labels && labels.length > 0) {
    bodyObj.labels = labels;
  }
  if (hidden === true) {
    bodyObj.is_hidden = true;
  }
  const body = JSON.stringify(bodyObj);

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: POST URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
    console.error(`Debug: Request body: ${body}`);
  }

  const response = await fetch(url.toString(), {
    method: "POST",
    headers,
    body,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      return JSON.parse(data) as CreatedIssue;
    } catch {
      throw new Error(`Failed to parse create issue response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to create issue", response.status, data));
  }
}

export interface CreateIssueCommentParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  issueId: string;
  content: string;
  parentCommentId?: string;
  debug?: boolean;
}

export async function createIssueComment(params: CreateIssueCommentParams): Promise<IssueComment> {
  const { apiKey, apiBaseUrl, orgScope, issueId, content, parentCommentId, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!issueId) {
    throw new Error("issueId is required");
  }
  if (!content) {
    throw new Error("content is required");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/rpc/issue_comment_create`);

  const bodyObj: Record<string, unknown> = {
    issue_id: issueId,
    content: content,
  };
  if (parentCommentId) {
    bodyObj.parent_comment_id = parentCommentId;
  }
  const body = JSON.stringify(bodyObj);

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: POST URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
    console.error(`Debug: Request body: ${body}`);
  }

  const response = await fetch(url.toString(), {
    method: "POST",
    headers,
    body,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      return JSON.parse(data) as IssueComment;
    } catch {
      throw new Error(`Failed to parse create comment response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to create issue comment", response.status, data));
  }
}

export interface UpdateIssueParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  issueId: string;
  title?: string;
  description?: string;
  status?: number;
  labels?: string[];
  /** Hide (true) or unhide (false) the issue; staff-only server-side (platform-all #562). */
  hidden?: boolean;
  /**
   * With hidden=false: ask for the new-issue email and Slack post. The platform
   * sends them only on the update that makes an issue visible for the first
   * time (platform-all #837), so the issue is read first and the outcome says
   * whether they were requested.
   */
  notify?: boolean;
  debug?: boolean;
}

/**
 * What an unhide with `notify` did. The platform's v1.issue_update returns
 * nothing about it, so this is decided from the issue as read just before.
 */
export type NotifyOutcome =
  | { requested: true; reason: "first_publish" }
  | { requested: false; reason: "visible_before"; first_visible_at: string }
  | { requested: false; reason: "already_visible" };

/** One line for a person: what `notify` did. */
export function describeNotifyOutcome(outcome: NotifyOutcome): string {
  switch (outcome.reason) {
    case "first_publish":
      return "Notifications requested: the new-issue email and Slack post go out now.";
    case "visible_before":
      return `Nothing sent: this issue was visible before (${outcome.first_visible_at}); the email and Slack post go out only the first time.`;
    case "already_visible":
      return "Nothing sent: the issue is already visible.";
  }
}

interface PublishState {
  is_hidden: boolean;
  first_visible_at: string | null;
}

/**
 * Throws what an unhide with notify would refuse with (platform without notify
 * support, issue not found) before anything else happens: callers run it
 * before uploading attachments so a refusal leaves nothing behind.
 */
export async function checkNotifyPossible(params: {
  apiKey: string;
  apiBaseUrl: string;
  orgScope?: OrgScope;
  issueId: string;
  debug?: boolean;
}): Promise<void> {
  const { apiKey, apiBaseUrl, orgScope, issueId, debug } = params;
  await readPublishState(normalizeBaseUrl(apiBaseUrl), issueRequestHeaders(apiKey, orgScope), issueId, debug);
}

/**
 * Read whether the issue is hidden and when it was first visible. A platform
 * without first_visible_at (before platform-all #837) answers 400 for the
 * unknown column: that is reported as "not supported", not as a raw error.
 */
async function readPublishState(
  base: string,
  headers: Record<string, string>,
  issueId: string,
  debug?: boolean
): Promise<PublishState> {
  const url = new URL(`${base}/issues`);
  url.searchParams.set("select", "id,is_hidden,first_visible_at");
  url.searchParams.set("id", `eq.${issueId}`);
  url.searchParams.set("limit", "1");
  if (debug) {
    console.error(`Debug: GET URL: ${url.toString()}`);
  }
  const response = await fetch(url.toString(), { method: "GET", headers });
  const data = await response.text();
  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
  }
  if (!response.ok) {
    if (response.status === 400 && /first_visible_at/.test(data)) {
      throw new Error(
        "This PostgresAI platform does not support notify on unhide yet. Unhide without it, or retry after the platform update."
      );
    }
    throw new Error(formatHttpError("Failed to read the issue", response.status, data));
  }
  let rows: unknown;
  try {
    rows = JSON.parse(data);
  } catch {
    throw new Error(`Failed to parse issue response: ${data}`);
  }
  const row = Array.isArray(rows) ? (rows[0] as Partial<PublishState> | undefined) : undefined;
  if (!row) {
    throw new Error(`Issue not found: ${issueId}`);
  }
  return { is_hidden: row.is_hidden === true, first_visible_at: row.first_visible_at ?? null };
}

export interface UpdatedIssue {
  id: string;
  title: string;
  description: string | null;
  status: number;
  updated_at: string;
  labels: string[] | null;
}

/**
 * Update an existing issue in the PostgresAI platform.
 *
 * @param params - The parameters for updating an issue
 * @param params.apiKey - API key for authentication
 * @param params.apiBaseUrl - Base URL for the API
 * @param params.issueId - ID of the issue to update (required)
 * @param params.title - New title (optional)
 * @param params.description - New description (optional)
 * @param params.status - New status: 0 = open, 1 = closed (optional)
 * @param params.labels - New labels array (optional, replaces existing)
 * @param params.debug - Enable debug logging
 * @returns The updated issue object
 * @throws Error if API key or issueId is missing, if no fields to update are provided, or if the API call fails
 */
export async function updateIssue(params: UpdateIssueParams): Promise<UpdatedIssue & { notify?: NotifyOutcome }> {
  const { apiKey, apiBaseUrl, orgScope, issueId, title, description, status, labels, hidden, notify, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!issueId) {
    throw new Error("issueId is required");
  }
  if (title === undefined && description === undefined && status === undefined && labels === undefined && hidden === undefined) {
    throw new Error("At least one field to update is required (title, description, status, labels, or hidden)");
  }
  if (notify && hidden !== false) {
    throw new Error("notify works only together with unhiding the issue (hidden=false)");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/rpc/issue_update`);

  // Prod RPC expects p_* argument names (see OpenAPI at /api/general/).
  const bodyObj: Record<string, unknown> = {
    p_id: issueId,
  };
  if (title !== undefined) {
    bodyObj.p_title = title;
  }
  if (description !== undefined) {
    bodyObj.p_description = description;
  }
  if (status !== undefined) {
    bodyObj.p_status = status;
  }
  if (labels !== undefined) {
    bodyObj.p_labels = labels;
  }
  if (hidden !== undefined) {
    bodyObj.p_is_hidden = hidden;
  }

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  // Only the first publish can notify; the server ignores p_notify otherwise
  // and says nothing, so decide (and report) from the issue as it is now.
  let notifyOutcome: NotifyOutcome | undefined;
  if (notify) {
    const state = await readPublishState(base, headers, issueId, debug);
    if (!state.is_hidden) {
      notifyOutcome = { requested: false, reason: "already_visible" };
    } else if (state.first_visible_at) {
      notifyOutcome = { requested: false, reason: "visible_before", first_visible_at: state.first_visible_at };
    } else {
      notifyOutcome = { requested: true, reason: "first_publish" };
      bodyObj.p_notify = true;
    }
  }
  const body = JSON.stringify(bodyObj);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: POST URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
    console.error(`Debug: Request body: ${body}`);
  }

  const response = await fetch(url.toString(), {
    method: "POST",
    headers,
    body,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    let updated: UpdatedIssue;
    try {
      updated = JSON.parse(data) as UpdatedIssue;
    } catch {
      throw new Error(`Failed to parse update issue response: ${data}`);
    }
    return notifyOutcome ? { ...updated, notify: notifyOutcome } : updated;
  } else {
    throw new Error(formatHttpError("Failed to update issue", response.status, data));
  }
}

export interface UpdateIssueCommentParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  commentId: string;
  content: string;
  debug?: boolean;
}

export interface UpdatedIssueComment {
  id: string;
  issue_id: string;
  content: string;
  updated_at: string;
}

/**
 * Update an existing issue comment in the PostgresAI platform.
 *
 * @param params - The parameters for updating a comment
 * @param params.apiKey - API key for authentication
 * @param params.apiBaseUrl - Base URL for the API
 * @param params.commentId - ID of the comment to update (required)
 * @param params.content - New comment content (required)
 * @param params.debug - Enable debug logging
 * @returns The updated comment object
 * @throws Error if API key, commentId, or content is missing, or if the API call fails
 */
export async function updateIssueComment(params: UpdateIssueCommentParams): Promise<UpdatedIssueComment> {
  const { apiKey, apiBaseUrl, orgScope, commentId, content, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!commentId) {
    throw new Error("commentId is required");
  }
  if (!content) {
    throw new Error("content is required");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/rpc/issue_comment_update`);

  const bodyObj: Record<string, unknown> = {
    // Prod RPC expects p_* argument names (see OpenAPI at /api/general/).
    p_id: commentId,
    p_content: content,
  };
  const body = JSON.stringify(bodyObj);

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: POST URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
    console.error(`Debug: Request body: ${body}`);
  }

  const response = await fetch(url.toString(), {
    method: "POST",
    headers,
    body,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      return JSON.parse(data) as UpdatedIssueComment;
    } catch {
      throw new Error(`Failed to parse update comment response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to update issue comment", response.status, data));
  }
}

// ============================================================================
// Action Items API Functions
// ============================================================================

export interface FetchActionItemParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  actionItemIds: string | string[];
  debug?: boolean;
}

/**
 * Fetch action item(s) by ID(s).
 * Supports single ID or array of IDs.
 *
 * @param params - Fetch parameters
 * @param params.apiKey - API authentication key
 * @param params.apiBaseUrl - Base URL for the API
 * @param params.actionItemIds - Single action item ID or array of IDs (UUIDs)
 * @param params.debug - Enable debug logging
 * @returns Array of action items matching the provided IDs
 * @throws Error if API key is missing or no valid IDs provided
 *
 * @example
 * // Fetch single action item
 * const items = await fetchActionItem({ apiKey, apiBaseUrl, actionItemIds: "uuid-123" });
 *
 * @example
 * // Fetch multiple action items
 * const items = await fetchActionItem({ apiKey, apiBaseUrl, actionItemIds: ["uuid-1", "uuid-2"] });
 */
export async function fetchActionItem(params: FetchActionItemParams): Promise<IssueActionItem[]> {
  const { apiKey, apiBaseUrl, orgScope, actionItemIds, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  // UUID format pattern for validation
  const uuidPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  // Normalize to array, filter out null/undefined, trim, and validate UUID format
  const rawIds = Array.isArray(actionItemIds) ? actionItemIds : [actionItemIds];
  const validIds = rawIds
    .filter((id): id is string => id != null && typeof id === "string")
    .map(id => id.trim())
    .filter(id => id.length > 0 && uuidPattern.test(id));
  if (validIds.length === 0) {
    throw new Error("actionItemId is required and must be a valid UUID");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/issue_action_items`);
  if (validIds.length === 1) {
    url.searchParams.set("id", `eq.${validIds[0]}`);
  } else {
    // PostgREST IN syntax: id=in.(val1,val2,val3)
    url.searchParams.set("id", `in.(${validIds.join(",")})`)
  }

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: GET URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
  }

  const response = await fetch(url.toString(), {
    method: "GET",
    headers,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      const parsed = JSON.parse(data);
      if (Array.isArray(parsed)) {
        return parsed as IssueActionItem[];
      }
      return parsed ? [parsed as IssueActionItem] : [];
    } catch {
      throw new Error(`Failed to parse action item response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to fetch action item", response.status, data));
  }
}

export interface FetchActionItemsParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  issueId: string;
  debug?: boolean;
}

/**
 * Fetch all action items for an issue.
 *
 * @param params - Fetch parameters
 * @param params.apiKey - API authentication key
 * @param params.apiBaseUrl - Base URL for the API
 * @param params.issueId - Issue ID (UUID) to fetch action items for
 * @param params.debug - Enable debug logging
 * @returns Array of action items for the specified issue
 * @throws Error if API key or issue ID is missing
 */
export async function fetchActionItems(params: FetchActionItemsParams): Promise<IssueActionItem[]> {
  const { apiKey, apiBaseUrl, orgScope, issueId, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!issueId) {
    throw new Error("issueId is required");
  }
  // Validate UUID format to prevent PostgREST injection
  const uuidPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  if (!uuidPattern.test(issueId.trim())) {
    throw new Error("issueId must be a valid UUID");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/issue_action_items`);
  url.searchParams.set("issue_id", `eq.${issueId.trim()}`);

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: GET URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
  }

  const response = await fetch(url.toString(), {
    method: "GET",
    headers,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      return JSON.parse(data) as IssueActionItem[];
    } catch {
      throw new Error(`Failed to parse action items response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to fetch action items", response.status, data));
  }
}

export interface CreateActionItemParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  issueId: string;
  title: string;
  description?: string;
  sqlAction?: string;
  configs?: ConfigChange[];
  debug?: boolean;
}

/**
 * Create a new action item for an issue.
 *
 * @param params - Creation parameters
 * @param params.apiKey - API authentication key
 * @param params.apiBaseUrl - Base URL for the API
 * @param params.issueId - Issue ID (UUID) to create action item for
 * @param params.title - Action item title
 * @param params.description - Optional detailed description
 * @param params.sqlAction - Optional SQL command to execute
 * @param params.configs - Optional configuration parameter changes
 * @param params.debug - Enable debug logging
 * @returns Created action item ID
 * @throws Error if required fields are missing or API call fails
 */
export async function createActionItem(params: CreateActionItemParams): Promise<string> {
  const { apiKey, apiBaseUrl, orgScope, issueId, title, description, sqlAction, configs, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!issueId) {
    throw new Error("issueId is required");
  }
  // Validate UUID format
  const uuidPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  if (!uuidPattern.test(issueId.trim())) {
    throw new Error("issueId must be a valid UUID");
  }
  if (!title) {
    throw new Error("title is required");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/rpc/issue_action_item_create`);

  const bodyObj: Record<string, unknown> = {
    issue_id: issueId,
    title: title,
  };
  if (description !== undefined) {
    bodyObj.description = description;
  }
  if (sqlAction !== undefined) {
    bodyObj.sql_action = sqlAction;
  }
  if (configs !== undefined) {
    bodyObj.configs = configs;
  }
  const body = JSON.stringify(bodyObj);

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: POST URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
    console.error(`Debug: Request body: ${body}`);
  }

  const response = await fetch(url.toString(), {
    method: "POST",
    headers,
    body,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  const data = await response.text();

  if (response.ok) {
    try {
      return JSON.parse(data) as string;
    } catch {
      throw new Error(`Failed to parse create action item response: ${data}`);
    }
  } else {
    throw new Error(formatHttpError("Failed to create action item", response.status, data));
  }
}

export interface UpdateActionItemParams {
  apiKey: string;
  /** Selected organization, required under a global token (postgresai #327). */
  orgScope?: OrgScope;
  apiBaseUrl: string;
  actionItemId: string;
  title?: string;
  description?: string;
  isDone?: boolean;
  status?: string;
  statusReason?: string;
  sqlAction?: string;
  configs?: ConfigChange[];
  debug?: boolean;
}

/**
 * Update an existing action item.
 *
 * @param params - Update parameters
 * @param params.apiKey - API authentication key
 * @param params.apiBaseUrl - Base URL for the API
 * @param params.actionItemId - Action item ID (UUID) to update
 * @param params.title - New title
 * @param params.description - New description
 * @param params.isDone - Mark as done/not done
 * @param params.status - Approval status: 'waiting_for_approval', 'approved', 'rejected'
 * @param params.statusReason - Reason for status change
 * @param params.sqlAction - SQL command to execute
 * @param params.configs - Configuration parameter changes
 * @param params.debug - Enable debug logging
 * @throws Error if required fields missing or no update fields provided
 */
export async function updateActionItem(params: UpdateActionItemParams): Promise<void> {
  const { apiKey, apiBaseUrl, orgScope, actionItemId, title, description, isDone, status, statusReason, sqlAction, configs, debug } = params;
  if (!apiKey) {
    throw new Error("API key is required");
  }
  if (!actionItemId) {
    throw new Error("actionItemId is required");
  }
  // Validate UUID format
  const uuidPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  if (!uuidPattern.test(actionItemId.trim())) {
    throw new Error("actionItemId must be a valid UUID");
  }

  // Check that at least one update field is provided
  const hasUpdateField = title !== undefined || description !== undefined ||
    isDone !== undefined || status !== undefined ||
    statusReason !== undefined || sqlAction !== undefined || configs !== undefined;
  if (!hasUpdateField) {
    throw new Error("At least one field to update is required");
  }

  const base = normalizeBaseUrl(apiBaseUrl);
  const url = new URL(`${base}/rpc/issue_action_item_update`);

  const bodyObj: Record<string, unknown> = {
    action_item_id: actionItemId,
  };
  if (title !== undefined) {
    bodyObj.title = title;
  }
  if (description !== undefined) {
    bodyObj.description = description;
  }
  if (isDone !== undefined) {
    bodyObj.is_done = isDone;
  }
  if (status !== undefined) {
    bodyObj.status = status;
  }
  if (statusReason !== undefined) {
    bodyObj.status_reason = statusReason;
  }
  if (sqlAction !== undefined) {
    bodyObj.sql_action = sqlAction;
  }
  if (configs !== undefined) {
    bodyObj.configs = configs;
  }
  const body = JSON.stringify(bodyObj);

  const headers: Record<string, string> = issueRequestHeaders(apiKey, orgScope);

  if (debug) {
    const debugHeaders: Record<string, string> = { ...headers, "access-token": maskSecret(apiKey) };
    console.error(`Debug: Resolved API base URL: ${base}`);
    console.error(`Debug: POST URL: ${url.toString()}`);
    console.error(`Debug: Auth scheme: access-token`);
    console.error(`Debug: Request headers: ${JSON.stringify(debugHeaders)}`);
    console.error(`Debug: Request body: ${body}`);
  }

  const response = await fetch(url.toString(), {
    method: "POST",
    headers,
    body,
  });

  if (debug) {
    console.error(`Debug: Response status: ${response.status}`);
    console.error(`Debug: Response headers: ${JSON.stringify(Object.fromEntries(response.headers.entries()))}`);
  }

  if (!response.ok) {
    const data = await response.text();
    throw new Error(formatHttpError("Failed to update action item", response.status, data));
  }
}
