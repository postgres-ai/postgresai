/**
 * Thin authenticated client for PostgresAI Forge Private Beta (`pgai forge ...`).
 *
 * Calls Console PostgREST RPCs only (`forge_runs_list`, `forge_run_get`,
 * `forge_run_create`, `forge_run_cancel`, `monitoring_artifacts_list`,
 * `monitoring_artifact_get`, `monitoring_artifact_result`). No Forge engine, orchestration, VM provisioning,
 * external artifact transport, or prompt logic lives here.
 */

import type { Command } from "commander";
import { randomUUID } from "crypto";
import { mkdirSync, writeFileSync } from "fs";
import { dirname } from "path";
import { gunzipSync } from "zlib";
import { quoteArg, terminalText } from "./connect";
import { callDeployRpc, type ApiParams } from "./deploy";
import { jsonOutput } from "./deploy-surface";
import type { DeployCliDeps } from "./deploy-commands";
import { getActiveOrgScope } from "./org-scope";
import { asyncPollDelayMs, asyncRetryDelayMs, HttpStatusError, isRetryableHttpStatus, stripControlsToSpace } from "./util";

export const FORGE_PROVIDERS = ["hetzner", "aws", "gcp"] as const;
export type ForgeProvider = (typeof FORGE_PROVIDERS)[number];

export const DEFAULT_ARTIFACT_TIMEOUT_S = 120;
/** Many MCP clients give up on a tool call after 60 s: answer before that, with the job id. */
export const MCP_ARTIFACT_TIMEOUT_S = 50;
export const MAX_ARTIFACT_TIMEOUT_S = 900;
export const MAX_FORGE_CAP_USD = 100_000;
/** Largest artifact a monitoring instance serves. */
const MAX_ARTIFACT_BYTES = 10 * 1024 * 1024;
const MAX_POLL_FAILURES = 5;
/** Pause before asking again while an earlier request of the caller holds the slot (as the Console does). */
const BUSY_RETRY_MS = 1500;
/** A request started near the deadline still gets this long to answer. */
const MIN_REQUEST_MS = 5_000;

/** Who reads an error's next step: a person at the CLI (commands) or an agent (tools and arguments). */
export type ForgeSurface = "cli" | "mcp";

export const ARCHIVE_PENDING_LABEL = "(archive pending -- no monitoring instance assigned yet)";
export const ORG_ALIAS_UNAVAILABLE_LABEL = "(org alias unavailable)";

/** An archived monitoring instance of a run; `data_through` is null until the archive is finished. */
export interface ForgeRunArchive {
  instance_id: string;
  name?: string | null;
  data_through?: string | null;
  /** Its Console link, added by this client. */
  archive_url?: string;
}

export interface ForgeRun {
  id: string;
  org_id?: number | null;
  org_alias?: string | null;
  issue_id?: string | null;
  wave_number?: number | null;
  monitoring_instance_id?: number | string | null;
  archives?: ForgeRunArchive[] | null;
  cloud_provider?: string | null;
  status: string;
  prompt?: string | null;
  estimated_cost_usd?: number | null;
  max_cost_cap_usd?: number | null;
  actual_cost_usd?: number | null;
  monitoring_archive_url?: string | null;
  created_at?: string | null;
  finished_at?: string | null;
  [key: string]: unknown;
}

export interface ForgeRunCreateInput {
  issueId: string;
  prompt: string;
  maxUsd: number;
  provider?: ForgeProvider;
  idempotencyKey?: string;
  orgId?: number;
  surface?: ForgeSurface;
}

export interface ForgeArtifact {
  path: string;
  content_type?: string | null;
  bytes?: number | null;
  size_bytes?: number | null;
  sha256?: string | null;
  kind?: string | null;
  [key: string]: unknown;
}

/** A file as returned to the caller: readable text, or `encoding: "base64"` for anything else. */
export interface ForgeArtifactContent {
  path: string;
  content_type?: string | null;
  content: string;
  encoding?: string | null;
  bytes?: number | null;
  size_bytes?: number | null;
  [key: string]: unknown;
}

export interface ArtifactEnqueueReply {
  job_id: string;
  kind?: string;
  expires_in_s?: number;
}

export interface ArtifactJobResult {
  job_id?: string;
  kind?: string;
  status: "queued" | "running" | "done" | "failed" | "expired" | string;
  outcome?: "ok" | "error" | string | null;
  result?: unknown;
  failure_class?: string | null;
  error?: string | null;
  [key: string]: unknown;
}

export interface ArtifactPollOptions {
  jobId?: string;
  /** Which of the run's archives; default: its monitoring_instance_id. */
  instanceId?: string;
  /** Told which archive is used when the run has several and none was named. */
  onNotice?: (text: string) => void;
  timeoutS?: number;
  /** Replaces every pause between requests (tests). */
  pollIntervalMs?: number;
  maxWaitMs?: number;
  surface?: ForgeSurface;
  /** The CLI's --out, repeated in the resume command. */
  out?: string;
  sleep?: (ms: number) => Promise<void>;
}

/** One artifacts call: what was asked for, and until when to wait for it. */
interface ArtifactRequest {
  kind: "artifacts_list" | "artifact_get";
  runId: string;
  /** Unknown when a job is resumed without naming the instance. */
  instanceId?: string;
  path?: string;
  operation: string;
  deadline: number;
  opts: ArtifactPollOptions;
}

/**
 * Validate `--max-usd` / `max_usd`: finite number in (0, 100000] with at most 4 decimal places,
 * validated on the raw decimal string.
 */
export function parseMaxUsd(raw: number | string | undefined | null, label = "--max-usd"): number {
  if (raw === undefined || raw === null || (typeof raw === "string" && !raw.trim())) {
    throw new Error(`${label} is required and must be a number greater than 0`);
  }
  if (typeof raw === "number" && !Number.isFinite(raw)) {
    throw new Error(`${label} must be a number greater than 0`);
  }
  const str = (typeof raw === "number" ? String(raw) : raw).trim();
  if (!/^[+-]?(\d+(\.\d+)?|\.\d+)$/.test(str)) {
    throw new Error(`${label} must be a number greater than 0`);
  }
  const n = Number(str);
  if (!Number.isFinite(n) || n <= 0) {
    throw new Error(`${label} must be a number greater than 0`);
  }
  if (n > MAX_FORGE_CAP_USD) {
    throw new Error(`${label} must be at most ${MAX_FORGE_CAP_USD}`);
  }
  if (!/^\+?(?:\d+(?:\.\d{1,4})?|\.\d{1,4})$/.test(str)) {
    throw new Error(`${label} supports at most 4 decimal places`);
  }
  return n;
}

/** Validate `--timeout-s` / `timeout_s`: integer seconds in 1..900. */
export function parseTimeoutSeconds(
  raw: number | string | undefined | null,
  label = "--timeout-s",
  defaultS = DEFAULT_ARTIFACT_TIMEOUT_S,
): number {
  if (raw === undefined || raw === null || raw === "") return defaultS;
  if (typeof raw === "string" && !/^\s*\d+\s*$/.test(raw)) {
    throw new Error(`${label} must be a whole number between 1 and ${MAX_ARTIFACT_TIMEOUT_S}`);
  }
  const n = typeof raw === "number" ? raw : Number(raw.trim());
  if (!Number.isInteger(n) || n < 1 || n > MAX_ARTIFACT_TIMEOUT_S) {
    throw new Error(`${label} must be a whole number between 1 and ${MAX_ARTIFACT_TIMEOUT_S}`);
  }
  return n;
}

/** Validate `--provider` / `provider`: hetzner, aws, or gcp when supplied. */
export function parseForgeProvider(raw: string | undefined | null, label = "--provider"): ForgeProvider | undefined {
  if (raw === undefined || raw === null) return undefined;
  const normalized = String(raw).trim().toLowerCase();
  if (!normalized) return undefined;
  if ((FORGE_PROVIDERS as readonly string[]).includes(normalized)) {
    return normalized as ForgeProvider;
  }
  throw new Error(`${label} must be one of: ${FORGE_PROVIDERS.join(", ")}`);
}

/** Validate optional `--idempotency-key` / `idempotency_key`. */
export function parseIdempotencyKey(raw: string | undefined | null, label = "--idempotency-key"): string | undefined {
  if (raw === undefined || raw === null) return undefined;
  const trimmed = String(raw).trim();
  if (!trimmed) {
    throw new Error(`${label} must be a non-empty string when supplied`);
  }
  return trimmed;
}

function requireNonEmptyString(raw: unknown, label: string): string {
  if (typeof raw !== "string" || !raw.trim()) {
    throw new Error(`${label} is required and must be a non-empty string`);
  }
  return raw.trim();
}

function unwrapSingle<T>(raw: T | T[] | null | undefined, notFoundMessage: string): T {
  const item = Array.isArray(raw) ? raw[0] : raw;
  if (!item || typeof item !== "object") {
    throw new Error(notFoundMessage);
  }
  return item;
}

/**
 * The org id the caller named, if any. Never the saved config's: it can belong to another token's
 * organization, and the server takes the org from the token.
 */
function resolveNumericOrgId(api: ApiParams, explicitOrgId?: number): number | undefined {
  return explicitOrgId ?? (api.orgScope ?? getActiveOrgScope())?.id;
}

/**
 * A shell argument for a command the user is told to run next. reportError drops control characters,
 * so a value with any but a line break is written as bash's $'...', byte by byte where needed.
 */
function shellArg(value: string): string {
  const isPlain = (text: string) => stripControlsToSpace(text) === text;
  if (value.split("\n").every(isPlain)) return quoteArg(value);
  const named: Record<string, string> = { "\t": "\\t", "\r": "\\r", "\n": "\\n", "\\": "\\\\", "'": "\\'" };
  const hex = (ch: string) => [...Buffer.from(ch)].map((b) => `\\x${b.toString(16).padStart(2, "0")}`).join("");
  return `$'${[...value].map((ch) => named[ch] ?? (isPlain(ch) ? ch : hex(ch))).join("")}'`;
}

/** The org flag of the running command, for a command the user is told to run next. */
function orgFlag(api: ApiParams): string {
  const scope = api.orgScope ?? getActiveOrgScope();
  if (scope?.source === "--org" && scope.alias) return ` --org ${shellArg(scope.alias)}`;
  if (scope?.source === "--org-id" && scope.id !== undefined) return ` --org-id ${scope.id}`;
  return "";
}

function resolveOrgAlias(run: ForgeRun, api?: ApiParams): string | null {
  if (typeof run.org_alias === "string" && run.org_alias.trim()) {
    return run.org_alias.trim();
  }
  const scope = api?.orgScope ?? getActiveOrgScope();
  if (typeof scope?.alias === "string" && scope.alias.trim()) {
    return scope.alias.trim();
  }
  return null;
}

function hasMonitoringInstanceId(id: ForgeRun["monitoring_instance_id"]): id is number | string {
  if (typeof id === "number") return Number.isFinite(id);
  if (typeof id === "string") return id.trim().length > 0;
  return false;
}

function runProvider(run: ForgeRun): string {
  const p = run.cloud_provider;
  return typeof p === "string" && p.trim() ? p.trim() : "-";
}

function runCostUsd(run: ForgeRun): number | null {
  if (typeof run.actual_cost_usd === "number" && Number.isFinite(run.actual_cost_usd)) return run.actual_cost_usd;
  if (typeof run.estimated_cost_usd === "number" && Number.isFinite(run.estimated_cost_usd)) return run.estimated_cost_usd;
  return null;
}

export function formatUsd(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "-";
  return `$${value.toFixed(2)}`;
}

/**
 * Canonical Console Monitoring Archive URL built from `run.org_alias` (or `--org` alias)
 * and `run.monitoring_instance_id`. Returns null when either `monitoring_instance_id` or
 * `org_alias` is unavailable (never synthesizes an unscoped `/monitoring/instances/...` URL).
 */
export function monitoringArchiveUrl(run: ForgeRun, uiBaseUrl?: string, api?: ApiParams): string | null {
  if (!hasMonitoringInstanceId(run.monitoring_instance_id)) return null;
  if (typeof run.monitoring_archive_url === "string" && run.monitoring_archive_url.trim()) {
    return run.monitoring_archive_url.trim();
  }
  return instanceArchiveUrl(String(run.monitoring_instance_id).trim(), run, uiBaseUrl, api);
}

function instanceArchiveUrl(instanceId: string, run: ForgeRun, uiBaseUrl?: string, api?: ApiParams): string | null {
  if (!uiBaseUrl) return null;
  const orgAlias = resolveOrgAlias(run, api);
  if (!orgAlias) return null;
  const ui = uiBaseUrl.replace(/\/+$/, "");
  return `${ui}/${encodeURIComponent(orgAlias)}/monitoring/instances/${encodeURIComponent(instanceId)}/dashboards?tab=archive`;
}

/** The run with the Console link of each archive. */
function withArchiveUrls(run: ForgeRun, uiBaseUrl?: string, api?: ApiParams): ForgeRun {
  const main = monitoringArchiveUrl(run, uiBaseUrl, api);
  const archives = run.archives?.map((a) => {
    const url = instanceArchiveUrl(a.instance_id, run, uiBaseUrl, api);
    return url ? { ...a, archive_url: url } : a;
  });
  return { ...run, ...(archives ? { archives } : {}), ...(main ? { monitoring_archive_url: main } : {}) };
}

/** The run's archives, and its own instance when that is not one of them (or the server sends no list). */
function runArchives(run: ForgeRun): ForgeRunArchive[] {
  const archives = run.archives ?? [];
  if (!hasMonitoringInstanceId(run.monitoring_instance_id)) return archives;
  const id = String(run.monitoring_instance_id).trim();
  return archives.some((a) => a.instance_id === id) ? archives : [{ instance_id: id }, ...archives];
}

const archiveName = (a: ForgeRunArchive): string => (a.name ? `${a.instance_id} (${a.name})` : a.instance_id);

/** The instance to read artifacts from: the named one, which must belong to the run, or the run's own. */
function chooseInstance(run: ForgeRun, opts: ArtifactPollOptions): string {
  const archives = runArchives(run);
  const names = (list: ForgeRunArchive[]) => list.map(archiveName).join(", ");
  const arg = opts.surface === "mcp" ? "instance_id" : "--instance <id>";
  if (opts.instanceId !== undefined) {
    const wanted = opts.instanceId.trim().toLowerCase();
    const found = archives.find((a) => a.instance_id === wanted);
    if (found) return found.instance_id;
    throw new Error(`Instance '${opts.instanceId}' is not an archive of this run. Its archives: ${names(archives) || "none yet"}.`);
  }
  if (!hasMonitoringInstanceId(run.monitoring_instance_id)) {
    const unfinished = archives.length ? `. Not finished yet, choose one with ${arg}: ${names(archives)}` : "";
    throw new Error(`Archive pending: no monitoring instance attached to this run yet${unfinished}`);
  }
  const id = String(run.monitoring_instance_id).trim();
  if (archives.length > 1) {
    const [used, others] = [archives.filter((a) => a.instance_id === id), archives.filter((a) => a.instance_id !== id)];
    opts.onNotice?.(`This run has ${archives.length} archives. Using ${names(used)}; choose another with ${arg}: ${names(others)}.`);
  }
  return id;
}

// ---------------------------------------------------------------------------
// Console RPC client
// ---------------------------------------------------------------------------

export async function listForgeRuns(
  api: ApiParams,
  opts: { issueId?: string; orgId?: number } = {},
): Promise<ForgeRun[]> {
  const body: Record<string, unknown> = {};
  const orgId = resolveNumericOrgId(api, opts.orgId);
  if (orgId !== undefined) body.p_org_id = orgId;
  if (opts.issueId && opts.issueId.trim()) body.p_issue_id = opts.issueId.trim();
  const res = await callDeployRpc<ForgeRun[] | { runs?: ForgeRun[] } | null>(
    api,
    "forge_runs_list",
    body,
    "List Forge runs",
  );
  if (Array.isArray(res)) return res;
  if (res && typeof res === "object" && Array.isArray(res.runs)) return res.runs;
  return [];
}

export async function getForgeRun(api: ApiParams, runId: string, uiBaseUrl?: string): Promise<ForgeRun> {
  const id = requireNonEmptyString(runId, "run_id");
  const res = await callDeployRpc<ForgeRun | ForgeRun[] | null>(
    api,
    "forge_run_get",
    { p_run_id: id },
    "Get Forge run",
  );
  return withArchiveUrls(unwrapSingle(res, `Forge run not found: ${id}`), uiBaseUrl, api);
}

export async function createForgeRun(api: ApiParams, input: ForgeRunCreateInput, uiBaseUrl?: string): Promise<ForgeRun> {
  const issueId = requireNonEmptyString(input.issueId, "issue_id");
  const prompt = requireNonEmptyString(input.prompt, "prompt");
  const maxUsd = parseMaxUsd(input.maxUsd, "max_usd");
  const provider = parseForgeProvider(input.provider, "provider");
  // Always sent: after a lost reply, a retry with the same key cannot start a second paid run.
  const idempotencyKey = parseIdempotencyKey(input.idempotencyKey, "idempotency_key") ?? randomUUID();
  const orgId = resolveNumericOrgId(api, input.orgId);

  const body: Record<string, unknown> = {
    p_issue_id: issueId,
    p_prompt: prompt,
    p_max_cost_cap_usd: maxUsd,
    p_idempotency_key: idempotencyKey,
  };
  if (orgId !== undefined) body.p_org_id = orgId;
  if (provider) body.p_cloud_provider = provider;

  let run: ForgeRun;
  try {
    const res = await callDeployRpc<ForgeRun | ForgeRun[] | null>(api, "forge_run_create", body, "Request Forge run");
    run = unwrapSingle(res, "Forge run request returned no run details");
  } catch (err) {
    // The server refused it: no run. Anything else (timeout, transport, 5xx) may have created one.
    if (err instanceof HttpStatusError && err.status < 500 && err.status !== 408) throw err;
    const next =
      input.surface === "mcp"
        ? `Check with forge_runs_list (issue_id ${JSON.stringify(issueId)}). To retry without starting a second run, ` +
          `call forge_run_request again with the same arguments and idempotency_key ${JSON.stringify(idempotencyKey)}.`
        : `Check with: pgai forge runs --issue ${shellArg(issueId)}${orgFlag(api)}\n` +
          `To retry without starting a second run, use the same key:\n` +
          `  pgai forge request --issue ${shellArg(issueId)} --prompt ${shellArg(prompt)} --max-usd ${maxUsd}` +
          `${provider ? ` --provider ${provider}` : ""}${orgFlag(api)} --idempotency-key ${shellArg(idempotencyKey)}`;
    throw new Error(`${errorMessage(err)}\nNo confirmation arrived, so the run may already exist.\n${next}`, { cause: err });
  }
  return withArchiveUrls(run, uiBaseUrl, api);
}

/** Cancels a run that is still queued; the server refuses any other, and a caller who is not an organization admin. */
export async function cancelForgeRun(api: ApiParams, runId: string, uiBaseUrl?: string): Promise<ForgeRun> {
  const id = requireNonEmptyString(runId, "run_id");
  let res: ForgeRun | ForgeRun[] | null;
  try {
    res = await callDeployRpc<ForgeRun | ForgeRun[] | null>(api, "forge_run_cancel", { p_run_id: id }, "Cancel Forge run");
  } catch (err) {
    if (err instanceof HttpStatusError && err.status < 500 && err.status !== 408) throw err;
    throw new Error(`${errorMessage(err)}\nNo confirmation arrived, so the run may already be cancelled. Check its status before trying again.`, { cause: err });
  }
  return withArchiveUrls(unwrapSingle(res, `Forge run not found: ${id}`), uiBaseUrl, api);
}

/** A fixed pause for tests; undefined means the normal pacing. */
function fixedPauseMs(opts: ArtifactPollOptions): number | undefined {
  if (opts.pollIntervalMs !== undefined) return opts.pollIntervalMs;
  const envVal = process.env.PGAI_FORGE_POLL_INTERVAL_MS;
  return envVal && /^\d+$/.test(envVal) ? Number(envVal) : undefined;
}

/** Waits `ms`, but not past the deadline. */
async function pause(req: ArtifactRequest, ms: number): Promise<void> {
  const sleep = req.opts.sleep ?? ((d: number) => new Promise<void>((r) => setTimeout(r, d)));
  await sleep(Math.max(0, Math.min(fixedPauseMs(req.opts) ?? ms, req.deadline - Date.now())));
}

/** The same API, with each request bounded by what is left of the wait. */
const boundedApi = (api: ApiParams, req: ArtifactRequest): ApiParams => ({
  ...api,
  timeoutMs: Math.max(req.deadline - Date.now(), MIN_REQUEST_MS),
});

function artifactErrorMessage(job: ArtifactJobResult, fallback: string): string {
  if (typeof job.error === "string" && job.error.trim()) return job.error.trim();
  return job.failure_class ? `${fallback} (${job.failure_class})` : fallback;
}

/** How to go on waiting for this job, in the reader's own words. */
function resumeStep(api: ApiParams, req: ArtifactRequest, jobId: string): string {
  if (req.opts.surface === "mcp") {
    const tool = req.kind === "artifacts_list" ? "forge_artifacts_list" : "forge_artifact_get";
    const instance = req.instanceId === undefined ? "" : `instance_id ${JSON.stringify(req.instanceId)} and `;
    return `To resume, call ${tool} again with the same arguments, ${instance}job_id ${JSON.stringify(jobId)}.`;
  }
  const get = req.path === undefined ? "" : ` --get ${shellArg(req.path)}`;
  const out = req.opts.out ? ` --out ${shellArg(req.opts.out)}` : "";
  const instance = req.instanceId === undefined ? "" : ` --instance ${shellArg(req.instanceId)}`;
  return `To resume: pgai forge artifacts ${shellArg(req.runId)}${instance}${get}${out}${orgFlag(api)} --job-id ${shellArg(jobId)}`;
}

/** Refuses a resumed job that answers another question than the one asked. */
function checkJobKind(req: ArtifactRequest, jobId: string, job: ArtifactJobResult): void {
  if (job.kind === req.kind) return;
  const mcp = req.opts.surface === "mcp";
  const fresh = mcp ? "omit job_id" : "omit --job-id";
  throw new Error(
    req.kind === "artifacts_list"
      ? `${req.operation}: job ${jobId} fetches one file, it does not list them. ` +
          `To get the file, ${mcp ? "call forge_artifact_get with its path" : "add --get <path>"}; to list the files, ${fresh}.`
      : `${req.operation}: job ${jobId} lists the files, it does not fetch one. ` +
          `To see the list, ${mcp ? "call forge_artifacts_list" : "omit --get"}; to fetch the file, ${fresh}.`,
  );
}

async function pollArtifactJob(api: ApiParams, jobId: string, req: ArtifactRequest): Promise<unknown> {
  const { operation, deadline } = req;
  let lastStatus = "unknown";
  let failures = 0;
  const timedOut = () =>
    new Error(
      `${operation}: timed out waiting for artifact job ${jobId} (last status: ${lastStatus}).\n${resumeStep(api, req, jobId)}`,
    );

  if (Date.now() >= deadline) throw timedOut();
  for (let attempt = 0; ; attempt++) {
    let raw: ArtifactJobResult | ArtifactJobResult[] | null;
    try {
      raw = await callDeployRpc(boundedApi(api, req), "monitoring_artifact_result", { p_job_id: jobId }, operation);
    } catch (err) {
      if (err instanceof HttpStatusError && !isRetryableHttpStatus(err.status)) throw err;
      failures += 1;
      if (failures >= MAX_POLL_FAILURES) {
        throw new Error(
          `${operation}: ${failures} polls in a row failed for artifact job ${jobId}; it may still finish. ` +
            `Last error: ${errorMessage(err)}\n${resumeStep(api, req, jobId)}`,
          { cause: err },
        );
      }
      if (Date.now() >= deadline) throw timedOut();
      await pause(req, asyncRetryDelayMs(failures));
      continue;
    }
    failures = 0;
    const job = unwrapSingle(raw, `${operation}: artifact job not found (${jobId})`);
    checkJobKind(req, jobId, job);
    lastStatus = job.status;
    if (job.status === "done") {
      if (job.outcome !== "ok") {
        const fallback = job.outcome
          ? `artifact job finished with outcome '${job.outcome}'`
          : "artifact job finished without outcome 'ok'";
        throw new Error(`${operation}: ${artifactErrorMessage(job, fallback)}`);
      }
      return job.result;
    }
    if (job.status === "failed") {
      throw new Error(`${operation}: ${artifactErrorMessage(job, "artifact job failed")}`);
    }
    if (job.status === "expired") {
      throw new Error(`${operation}: artifact job ${jobId} expired before completion`);
    }
    if (Date.now() >= deadline) throw timedOut();
    await pause(req, asyncPollDelayMs(attempt));
  }
}

async function enqueueArtifactJob(api: ApiParams, req: ArtifactRequest): Promise<string> {
  const { operation } = req;
  const fn = req.kind === "artifacts_list" ? "monitoring_artifacts_list" : "monitoring_artifact_get";
  const body = { p_instance_id: req.instanceId, ...(req.path === undefined ? {} : { p_path: req.path }) };
  for (;;) {
    try {
      const raw = await callDeployRpc<ArtifactEnqueueReply | ArtifactEnqueueReply[] | null>(boundedApi(api, req), fn, body, operation);
      const enqueued = unwrapSingle(raw, `${operation}: enqueue returned no job_id`);
      return requireNonEmptyString(enqueued.job_id, "job_id");
    } catch (err) {
      // An earlier request of the caller still holds the slot: wait for it. Other 409s will not pass.
      const busy = err instanceof HttpStatusError && err.status === 409 && /request of yours/.test(err.message);
      if (!busy) throw err;
      if (Date.now() >= req.deadline) {
        throw new Error(`${operation}: timed out waiting for an earlier request to finish. ${err.message}`, { cause: err });
      }
      await pause(req, BUSY_RETRY_MS);
    }
  }
}

/** Enqueues the job (or takes the given one) and waits for its result, all within one deadline. */
async function runArtifactJob(
  api: ApiParams,
  request: Pick<ArtifactRequest, "kind" | "runId" | "path" | "operation">,
  opts: ArtifactPollOptions = {},
): Promise<unknown> {
  const maxWaitMs = opts.maxWaitMs ?? parseTimeoutSeconds(opts.timeoutS, "timeout_s") * 1000;
  const req: ArtifactRequest = {
    ...request,
    runId: requireNonEmptyString(request.runId, "run_id"),
    deadline: Date.now() + maxWaitMs,
    opts,
  };
  const jobId = opts.jobId?.trim();
  // A resumed job needs no instance, but a named one is still checked against the run.
  if (!jobId || opts.instanceId !== undefined) {
    req.instanceId = chooseInstance(await getForgeRun(boundedApi(api, req), req.runId), opts);
  }
  return pollArtifactJob(api, jobId || (await enqueueArtifactJob(api, req)), req);
}

export async function listForgeArtifacts(
  api: ApiParams,
  runId: string,
  opts?: ArtifactPollOptions,
): Promise<ForgeArtifact[]> {
  const result = await runArtifactJob(api, { kind: "artifacts_list", runId, operation: "List Forge artifacts" }, opts);
  if (Array.isArray(result)) return result as ForgeArtifact[];
  if (result && typeof result === "object") {
    const obj = result as Record<string, unknown>;
    if (Array.isArray(obj.files)) return obj.files as ForgeArtifact[];
    if (Array.isArray(obj.artifacts)) return obj.artifacts as ForgeArtifact[];
  }
  return [];
}

export async function getForgeArtifact(
  api: ApiParams,
  runId: string,
  artifactPath: string,
  opts?: ArtifactPollOptions,
): Promise<ForgeArtifactContent> {
  if (typeof artifactPath !== "string" || artifactPath.length === 0) {
    throw new Error("path is required and must be a non-empty string");
  }
  const operation = "Get Forge artifact";
  const result = await runArtifactJob(api, { kind: "artifact_get", runId, path: artifactPath, operation }, opts);
  if (!result || typeof result !== "object") {
    throw new Error(`Forge artifact not found: ${artifactPath}`);
  }
  const artifact = result as ForgeArtifactContent;
  if (artifact.path !== artifactPath) {
    throw new Error(
      `${operation}: this job fetched '${artifact.path}', not '${artifactPath}'. ` +
        `Ask for the path it fetched, or omit ${opts?.surface === "mcp" ? "job_id" : "--job-id"}.`,
    );
  }
  return unpackArtifact(artifact);
}

/**
 * A file too large for a plain answer arrives as gzip+base64: unpack it, so every caller gets readable
 * text, or plain base64 for a file that is not text (not UTF-8, or with a NUL byte; the sender's rule).
 */
function unpackArtifact(artifact: ForgeArtifactContent): ForgeArtifactContent {
  const { content, encoding, ...rest } = artifact;
  if (typeof content !== "string") {
    throw new Error(`Forge artifact '${artifact.path}' response contained no inline content`);
  }
  if (!encoding || encoding === "utf8") return { ...rest, content };
  if (encoding === "base64") return artifact;
  if (encoding !== "gzip+base64") {
    throw new Error(`Forge artifact '${artifact.path}' has an encoding this version cannot read: '${encoding}'. Update pgai.`);
  }
  let bytes: Buffer;
  try {
    bytes = gunzipSync(Buffer.from(content, "base64"), { maxOutputLength: MAX_ARTIFACT_BYTES });
  } catch (err) {
    const tooLarge = (err as { code?: unknown }).code === "ERR_BUFFER_TOO_LARGE";
    throw new Error(
      `Forge artifact '${artifact.path}' ${tooLarge ? "is larger than 10 MiB" : `could not be unpacked: ${errorMessage(err)}`}`,
      { cause: err },
    );
  }
  if (!bytes.includes(0)) {
    try {
      return { ...rest, content: new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes) };
    } catch {
      // Not UTF-8.
    }
  }
  return { ...rest, content: bytes.toString("base64"), encoding: "base64" };
}

/** The file's bytes, from what getForgeArtifact returned. */
export function resolveArtifactBytes(artifact: ForgeArtifactContent): Buffer {
  return Buffer.from(artifact.content, artifact.encoding === "base64" ? "base64" : "utf8");
}

/** Text a terminal shows as is: no control characters but tabs and line breaks. */
function isTerminalText(artifact: ForgeArtifactContent): boolean {
  return (
    artifact.encoding !== "base64" &&
    artifact.content.split(/\r?\n|\t/).every((part) => stripControlsToSpace(part) === part)
  );
}

// ---------------------------------------------------------------------------
// Human-readable formatters
// ---------------------------------------------------------------------------

function artifactSizeBytes(a: ForgeArtifact): number | null {
  if (typeof a.bytes === "number" && Number.isFinite(a.bytes)) return a.bytes;
  if (typeof a.size_bytes === "number" && Number.isFinite(a.size_bytes)) return a.size_bytes;
  return null;
}

function formatBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "-";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTable(headers: string[], cells: string[][]): string {
  const rows = [headers, ...cells.map((r) => r.map(stripControlsToSpace))];
  const widths = headers.map((_, i) => Math.max(...rows.map((r) => r[i]!.length)));
  return rows.map((r) => r.map((c, i) => (i === r.length - 1 ? c : c.padEnd(widths[i]!))).join("  ")).join("\n");
}

export function formatForgeRunsTable(runs: ForgeRun[]): string {
  if (runs.length === 0) return "No Forge runs found.";
  const headers = ["RUN ID", "STATUS", "PROVIDER", "COST", "MAX", "ISSUE", "CREATED"];
  const rows = runs.map((r) => [
    r.id ?? "-",
    r.status ?? "-",
    runProvider(r),
    formatUsd(runCostUsd(r)),
    formatUsd(r.max_cost_cap_usd),
    r.issue_id ?? "-",
    r.created_at ?? "-",
  ]);
  return formatTable(headers, rows);
}

/** One line per archive: its Console link, name and state; the default one is marked when there are several. */
function archiveLines(run: ForgeRun, uiBaseUrl?: string, api?: ApiParams): string[] {
  const archives = runArchives(run);
  if (archives.length === 0) return [ARCHIVE_PENDING_LABEL];
  return archives.map((a) => {
    const about = [
      a.name,
      a.data_through ? `data through ${a.data_through}` : a.data_through === null ? "not finished" : undefined,
      archives.length > 1 && a.instance_id === run.monitoring_instance_id ? "default" : undefined,
    ].filter(Boolean);
    const url = instanceArchiveUrl(a.instance_id, run, uiBaseUrl, api) ?? `${ORG_ALIAS_UNAVAILABLE_LABEL} ${a.instance_id}`;
    return about.length ? `${url} (${about.join(", ")})` : url;
  });
}

export function formatForgeRunDetail(run: ForgeRun, uiBaseUrl?: string, api?: ApiParams): string {

  const costParts: string[] = [];
  if (typeof run.actual_cost_usd === "number" && Number.isFinite(run.actual_cost_usd)) {
    costParts.push(formatUsd(run.actual_cost_usd));
  } else if (typeof run.estimated_cost_usd === "number" && Number.isFinite(run.estimated_cost_usd)) {
    costParts.push(`${formatUsd(run.estimated_cost_usd)} est.`);
  } else {
    costParts.push("-");
  }
  if (typeof run.max_cost_cap_usd === "number" && Number.isFinite(run.max_cost_cap_usd)) {
    costParts.push(`(max ${formatUsd(run.max_cost_cap_usd)})`);
  }

  const lines = [
    `Run:      ${run.id}`,
    `Status:   ${run.status ?? "-"}`,
    `Provider: ${runProvider(run)}`,
    `Cost:     ${costParts.join(" ")}`,
    `Issue:    ${run.issue_id ?? "-"}`,
  ];
  if (typeof run.wave_number === "number" && Number.isFinite(run.wave_number)) {
    lines.push(`Wave:     ${run.wave_number}`);
  }
  for (const line of archiveLines(run, uiBaseUrl, api)) lines.push(`Archive:  ${line}`);
  if (run.created_at) lines.push(`Created:  ${run.created_at}`);
  if (run.finished_at) lines.push(`Finished: ${run.finished_at}`);
  return lines.map(stripControlsToSpace).join("\n");
}

export function formatForgeArtifactsTable(artifacts: ForgeArtifact[]): string {
  if (artifacts.length === 0) return "No archived artifacts found for this Forge run.";
  const rows = artifacts.map((a) => [a.path ?? "-", formatBytes(artifactSizeBytes(a)), a.content_type ?? "-"]);
  return formatTable(["PATH", "SIZE", "CONTENT TYPE"], rows);
}

// ---------------------------------------------------------------------------
// CLI registration
// ---------------------------------------------------------------------------

const errorMessage = (err: unknown): string => (err instanceof Error ? err.message : String(err));

/** Prints the error (it can quote the server) without control characters, and exits 1. */
function reportError(err: unknown): void {
  console.error(terminalText(errorMessage(err)));
  process.exitCode = 1;
}

export function registerForgeCommands(program: Command, deps: DeployCliDeps): void {
  const forge = program
    .command("forge")
    .description("PostgresAI Forge Private Beta: list runs, submit wave requests, and fetch monitoring artifacts");

  deps.withOrgOptions(forge.command("runs"))
    .description("list past and active Forge waves with status, cloud provider, and cost")
    .option("--issue <id>", "filter waves by linked issue ID")
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(async (opts: { issue?: string; json?: boolean; debug?: boolean }) => {
      try {
        const runs = await listForgeRuns(deps.resolveApi(!!opts.debug), { issueId: opts.issue });
        if (jsonOutput(opts.json)) deps.printResult(runs, true);
        else console.log(formatForgeRunsTable(runs));
      } catch (err) {
        reportError(err);
      }
    });

  deps.withOrgOptions(forge.command("run <run-id>"))
    .description("show details for one Forge wave, linked issue, and the Console links of its archives")
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(async (runId: string, opts: { json?: boolean; debug?: boolean }) => {
      try {
        const ui = deps.uiBaseUrl?.();
        const api = deps.resolveApi(!!opts.debug);
        const run = await getForgeRun(api, runId, ui);
        if (jsonOutput(opts.json)) deps.printResult(run, true);
        else console.log(formatForgeRunDetail(run, ui, api));
      } catch (err) {
        reportError(err);
      }
    });

  deps.withOrgOptions(forge.command("request"))
    .description("submit a new Forge wave request (requires Forge Private Beta access)")
    .requiredOption("--issue <id>", "linked Console issue ID")
    .requiredOption("--prompt <text>", "experiment request prompt")
    .requiredOption("--max-usd <cap>", "maximum USD spend cap (must be > 0, up to 4 decimal places)")
    .option("--provider <provider>", `cloud provider (${FORGE_PROVIDERS.join("|")})`)
    .option("--idempotency-key <key>", "key that makes a retry return the same run instead of starting another (default: generated)")
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(
      async (opts: {
        issue: string;
        prompt: string;
        maxUsd: string;
        provider?: string;
        idempotencyKey?: string;
        json?: boolean;
        debug?: boolean;
      }) => {
        try {
          const maxUsd = parseMaxUsd(opts.maxUsd, "--max-usd");
          const provider = parseForgeProvider(opts.provider, "--provider");
          const idempotencyKey = parseIdempotencyKey(opts.idempotencyKey, "--idempotency-key");
          const ui = deps.uiBaseUrl?.();
          const api = deps.resolveApi(!!opts.debug);
          const run = await createForgeRun(
            api,
            {
              issueId: opts.issue,
              prompt: opts.prompt,
              maxUsd,
              provider,
              idempotencyKey,
            },
            ui,
          );
          if (jsonOutput(opts.json)) deps.printResult(run, true);
          else console.log(formatForgeRunDetail(run, ui, api));
        } catch (err) {
          reportError(err);
        }
      },
    );

  deps.withOrgOptions(forge.command("cancel <run-id>"))
    .description("cancel a Forge wave that is still queued (organization admins only)")
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(async (runId: string, opts: { json?: boolean; debug?: boolean }) => {
      try {
        const ui = deps.uiBaseUrl?.();
        const api = deps.resolveApi(!!opts.debug);
        const run = await cancelForgeRun(api, runId, ui);
        if (jsonOutput(opts.json)) deps.printResult(run, true);
        else console.log(formatForgeRunDetail(run, ui, api));
      } catch (err) {
        reportError(err);
      }
    });

  deps.withOrgOptions(forge.command("artifacts <run-id>"))
    .description("list or download archived custom artifacts (flamegraph.svg, ash.svg, pgbench.log, observe.json)")
    .option("--instance <id>", "which archive, when the run has several (default: the one that forge run marks)")
    .option("--get <path>", "download a specific artifact by path")
    .option("--out <file>", "write downloaded artifact to a local file (requires --get)")
    .option("--job-id <uuid>", "resume polling an existing artifact job without re-enqueueing")
    .option("--timeout-s <seconds>", `poll timeout in seconds (1-${MAX_ARTIFACT_TIMEOUT_S}, default ${DEFAULT_ARTIFACT_TIMEOUT_S})`)
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(
      async (
        runId: string,
        opts: { instance?: string; get?: string; out?: string; jobId?: string; timeoutS?: string; json?: boolean; debug?: boolean },
      ) => {
        try {
          if (opts.out && !opts.get) {
            throw new Error("--out requires --get <path>");
          }
          const timeoutS = parseTimeoutSeconds(opts.timeoutS, "--timeout-s");
          const pollOpts: ArtifactPollOptions = {
            jobId: opts.jobId,
            instanceId: opts.instance,
            timeoutS,
            out: opts.out,
            onNotice: (text) => console.error(terminalText(text)),
          };
          const api = deps.resolveApi(!!opts.debug);
          if (!opts.get) {
            const artifacts = await listForgeArtifacts(api, runId, pollOpts);
            if (jsonOutput(opts.json)) deps.printResult(artifacts, true);
            else console.log(formatForgeArtifactsTable(artifacts));
            return;
          }

          const artifact = await getForgeArtifact(api, runId, opts.get, pollOpts);
          if (opts.out) {
            const bytes = resolveArtifactBytes(artifact);
            mkdirSync(dirname(opts.out), { recursive: true });
            writeFileSync(opts.out, bytes);
            const summary = { run_id: runId, path: artifact.path, out: opts.out, bytes: bytes.length };
            if (jsonOutput(opts.json)) deps.printResult(summary, true);
            else console.log(`Saved ${summary.path} (${formatBytes(summary.bytes)}) to ${summary.out}`);
            return;
          }

          if (opts.json) {
            deps.printResult(artifact, true);
            return;
          }
          if (process.stdout.isTTY && !isTerminalText(artifact)) {
            throw new Error(`'${artifact.path}' has binary data or control characters: save it with --out <file>.`);
          }
          process.stdout.write(resolveArtifactBytes(artifact));
        } catch (err) {
          reportError(err);
        }
      },
    );
}
