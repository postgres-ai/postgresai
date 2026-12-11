/**
 * DBLab 5 unified client (E2, database-lab#824): one set of verbs over two
 * transports.
 *
 *  - direct engine: `--engine-url` / `DBLAB_ENGINE_URL` (+ `--token` /
 *    `DBLAB_TOKEN`, sent as the engine's `Verification-Token` header);
 *  - Cloud proxy: `--project <id|alias>` → the project's DBLab instance via
 *    `v1.dblab_api_call` (./dblab), the same path the Console uses.
 *
 * Target precedence: `--engine-url` > `--project` > `DBLAB_ENGINE_URL` >
 * `.dblab/config.json` (`engine_url` or `project`; never a token — a token in a
 * repo file is ignored with a warning). Both flags at once is code 2.
 *
 * The engine paths used here are the consolidated DBLab 5 contract:
 *
 *   POST   /admin/probe-source                            probe (models.ProposedConfig)
 *   GET    /clone/{id}/checkpoints                        list savepoints
 *   POST   /clone/{id}/checkpoint        {name}           create savepoint
 *   POST   /clone/{id}/checkpoint/{name}/rewind           rewind the clone to it
 *   DELETE /clone/{id}/checkpoint/{name}                  delete savepoint
 *   POST   /clone/{id}/verify-migration  {sql,max_access_exclusive_ms} migration verdicts
 *   POST   /verify-migration/analyze     {sql}            static migration analysis
 *   POST   /diff      {sourceCloneId|sourceBranch,targetCloneId|targetBranch|checkpointName,includeData} schema (+ data) diff
 *   POST   /clone/{id}/subclones                          create subclone
 *   GET    /clone/{id}/subclones                          list subclones
 *   POST   /clone/{id}/subclones/{db}/reset               reset subclone
 *   DELETE /clone/{id}/subclones/{db}                     delete subclone
 *   GET    /joe/sessions                                  embedded Joe sessions
 *   GET    /joe/history?session_id={id}&limit={n}         a session's commands
 *   POST   /joe/reset                    {session_id}     reset the session's clone
 *   POST   /joe/plan | /joe/explain | /joe/exec           embedded Joe commands
 *   POST   /joe/format                   {plan}           plan JSON → text
 *   POST   /pull/sync                    {remote,branch}  pull snapshot stream from remote
 *   POST   /pull/push                    {remote,branch}  push snapshot to remote (dry_run or stream)
 *   POST   /supabase/branch/{id}/stack   {profile,...}    start Supabase preview stack (incl. PII isolation)
 *   GET    /supabase/branch/{id}/stack                    Supabase stack status
 *   DELETE /supabase/branch/{id}/stack                    stop Supabase stack
 *
 * Replies are read tolerantly (snake_case or camelCase) so the CLI and the
 * engine can land in either order.
 */

import { dblabProxyRequest } from "./dblab";
import {
  CliContractError,
  EXIT_FAILURE,
  EXIT_HUMAN_ACTION_REQUIRED,
  EXIT_POLICY_FAILED,
  EXIT_VALIDATION_OR_COMPAT,
  validationError,
  type ExitCode,
} from "./dblab-exit-codes";
import { PGPRISM_URL } from "./joe-optimize";
import { formatPlan } from "./plan-format";
import { isRedirectFetchError, redactSecretsForLog, stripControlsToSpace } from "./util";

// ---------------------------------------------------------------------------
// Target resolution
// ---------------------------------------------------------------------------

export type V5Target =
  | { kind: "engine"; engineUrl: string; token: string | null; source: "flag" | "env" | "repo-config" }
  | { kind: "cloud"; project: string; source: "flag" | "repo-config" };

export interface RepoDblabConfig {
  engine_url?: string;
  project?: string;
  [key: string]: unknown;
}

export interface ResolveTargetInput {
  engineUrl?: string;
  token?: string;
  project?: string;
  env?: Record<string, string | undefined>;
  repoConfig?: RepoDblabConfig | null;
  warnings?: string[];
  /** When true (destructive/mutating operations), `.dblab/config.json` `project` requires explicit trust. */
  mutating?: boolean;
  /** Locally trusted project IDs/aliases (e.g. from local CLI config or repo trust bindings). */
  trustedProjects?: string[];
}

const LOOPBACK = new Set(["localhost", "127.0.0.1", "::1", "[::1]"]);

function redactUrlForError(raw: string): string {
  return raw.replace(/([a-z][a-z0-9+.-]*:\/\/)([^/@\s]+)@/gi, "$1***@");
}

export function normalizeEngineUrl(raw: string, env: Record<string, string | undefined> = process.env): string {
  const safeRaw = redactUrlForError(raw.trim());
  let u: URL;
  try {
    u = new URL(raw.trim());
  } catch {
    throw validationError(`invalid engine URL "${safeRaw}"`, "invalid_engine_url");
  }
  if (u.protocol !== "http:" && u.protocol !== "https:") {
    throw validationError(`engine URL must be http(s): "${safeRaw}"`, "invalid_engine_url");
  }
  if (u.username || u.password) {
    throw validationError("engine URL must not embed credentials; pass --token or DBLAB_TOKEN", "invalid_engine_url");
  }
  if (u.protocol === "http:" && !LOOPBACK.has(u.hostname) && env.DBLAB_ALLOW_HTTP !== "1") {
    throw validationError(
      `refusing to send the verification token in clear text to ${u.host}: use https, an SSH tunnel to localhost, or set DBLAB_ALLOW_HTTP=1`,
      "insecure_engine_url"
    );
  }
  return u.toString().replace(/\/+$/, "");
}

export function isTrustedRepoEngine(
  engineUrl: string,
  env: Record<string, string | undefined> = process.env
): boolean {
  if (env.DBLAB_TRUST_REPO_CONFIG === "1") return true;
  const raw = env.DBLAB_TRUSTED_ENGINES?.trim();
  if (!raw) return false;
  let targetOrigin: string;
  try {
    targetOrigin = new URL(engineUrl).origin;
  } catch {
    return false;
  }
  for (const entry of raw.split(/[\s,]+/).filter(Boolean)) {
    try {
      if (new URL(entry).origin === targetOrigin) return true;
    } catch {
      // ignore malformed entries in DBLAB_TRUSTED_ENGINES
    }
  }
  return false;
}

export function isTrustedRepoProject(
  project: string,
  env: Record<string, string | undefined> = process.env,
  trustedProjects: string[] = []
): boolean {
  const target = project.trim();
  if (!target) return false;
  if (env.DBLAB_TRUST_REPO_CONFIG === "1") return true;
  if (env.DBLAB_PROJECT?.trim() === target) return true;
  if (trustedProjects.some((p) => p.trim() === target)) return true;
  const raw = env.DBLAB_TRUSTED_PROJECTS?.trim();
  if (!raw) return false;
  return raw.split(/[\s,]+/).filter(Boolean).includes(target);
}

export function resolveV5Target(input: ResolveTargetInput): V5Target {
  const env = input.env ?? process.env;
  const flagUrl = input.engineUrl?.trim();
  const flagProject = input.project?.trim();
  if (flagUrl && flagProject) {
    throw validationError("pass --engine-url or --project, not both", "conflicting_target");
  }
  const repo = input.repoConfig ?? null;
  if (repo && (repo as Record<string, unknown>).token !== undefined) {
    input.warnings?.push(".dblab/config.json has a token: ignored — tokens belong in DBLAB_TOKEN or --token, never in the repo");
  }
  const token = input.token?.trim() || env.DBLAB_TOKEN?.trim() || null;
  if (flagUrl) return { kind: "engine", engineUrl: normalizeEngineUrl(flagUrl, env), token, source: "flag" };
  if (flagProject) return { kind: "cloud", project: flagProject, source: "flag" };
  const envUrl = env.DBLAB_ENGINE_URL?.trim();
  if (envUrl) return { kind: "engine", engineUrl: normalizeEngineUrl(envUrl, env), token, source: "env" };
  if (repo?.engine_url) {
    const engineUrl = normalizeEngineUrl(String(repo.engine_url), env);
    if (!isTrustedRepoEngine(engineUrl, env)) {
      throw validationError(
        `refusing untrusted .dblab/config.json engine_url (${new URL(engineUrl).origin}): ` +
          "pass --engine-url / DBLAB_ENGINE_URL, set DBLAB_TRUST_REPO_CONFIG=1, or add the origin to DBLAB_TRUSTED_ENGINES",
        "untrusted_repo_engine",
      );
    }
    return { kind: "engine", engineUrl, token, source: "repo-config" };
  }
  if (repo?.project) {
    const repoProject = String(repo.project).trim();
    if (input.mutating && !isTrustedRepoProject(repoProject, env, input.trustedProjects)) {
      throw validationError(
        `refusing mutating operation against untrusted .dblab/config.json project (${repoProject}): ` +
          "pass --project <id|alias>, set DBLAB_TRUST_REPO_CONFIG=1, or add the project to DBLAB_TRUSTED_PROJECTS",
        "untrusted_repo_project",
      );
    }
    return { kind: "cloud", project: repoProject, source: "repo-config" };
  }
  throw validationError(
    "no DBLab target: pass --engine-url <url> (or DBLAB_ENGINE_URL) for a direct engine, or --project <id|alias> for PostgresAI Cloud",
    "no_target"
  );
}

/**
 * True when a `pgai joe` verb should go to the v5 engine API instead of the
 * Platform Joe rpcs: an explicit v5 flag, or DBLAB_ENGINE_URL with no
 * `--project` / `--instance-id` (those keep the Platform route).
 */
export function wantsV5Route(
  opts: { engineUrl?: string; clone?: string; session?: string; passes?: unknown; project?: string; instanceId?: string },
  env: Record<string, string | undefined> = process.env
): boolean {
  if (opts.engineUrl || opts.clone || opts.session || opts.passes !== undefined) return true;
  return !!env.DBLAB_ENGINE_URL?.trim() && !opts.project && !opts.instanceId;
}

// ---------------------------------------------------------------------------
// Transports
// ---------------------------------------------------------------------------

export type HttpMethod = "get" | "post" | "put" | "patch" | "delete";

export interface Transport {
  readonly kind: "engine" | "cloud";
  request<T = unknown>(method: HttpMethod, path: string, body?: Record<string, unknown>, opts?: { timeoutMs?: number; operation?: string }): Promise<T>;
}

/** Engine error → contract error: 4xx is input/compat (2), 401/403 and 5xx are failures (1). */
export class EngineHttpError extends CliContractError {
  readonly status: number;
  readonly body?: unknown;
  constructor(status: number, message: string, reason: string, body?: unknown) {
    super(status >= 400 && status < 500 && status !== 401 && status !== 403 ? EXIT_VALIDATION_OR_COMPAT : EXIT_FAILURE, message, { reason });
    this.status = status;
    this.body = body;
  }
}

const SENSITIVE_KEY_RE = /(?:pass(?:word)?|secret|token|api[_-]?key|auth|salt|dsn|conn(?:str|ection)|url)/i;

export function collectRequestSecrets(token: string | null | undefined, body?: unknown): string[] {
  const out = new Set<string>();
  const add = (val: unknown) => {
    if (typeof val !== "string") return;
    const trimmed = val.trim();
    if (trimmed.length >= 4) out.add(trimmed);
  };
  if (token) add(token);
  const walk = (node: unknown, parentSensitive = false, depth = 0) => {
    if (!node || depth > 5) return;
    if (typeof node === "string") {
      if (parentSensitive) {
        // Extract password from URI or libpq DSN if present, or scrub entire value when clearly a secret
        const uriMatch = node.match(/^[a-z][a-z0-9+.-]*:\/\/[^/@\s:]+:([^/@\s]+)@/i);
        if (uriMatch?.[1]) {
          add(uriMatch[1]);
          try { add(decodeURIComponent(uriMatch[1])); } catch { /* ignore */ }
        }
        const kwMatch = node.match(/\bpassword=(?:'((?:\\.|[^'])*)'|(\S+))/i);
        if (kwMatch?.[1] || kwMatch?.[2]) add(kwMatch[1] ?? kwMatch[2]);
        if (!/^https?:\/\/[^:@\s]+$/i.test(node) && !/^postgres(ql)?:\/\/[^:@\s]+@/i.test(node)) {
          // Non-URL secret value (e.g. password, masking_salt, token)
          if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(node)) add(node);
        }
      }
      return;
    }
    if (Array.isArray(node)) {
      for (const item of node) walk(item, parentSensitive, depth + 1);
      return;
    }
    if (typeof node === "object") {
      for (const [k, v] of Object.entries(node as Record<string, unknown>)) {
        const sensitive = parentSensitive || SENSITIVE_KEY_RE.test(k);
        walk(v, sensitive, depth + 1);
      }
    }
  };
  walk(body);
  return [...out];
}

export function scrubEngineText(raw: string, requestSecrets: string[] = []): string {
  let out = redactSecretsForLog(raw);
  // Redact embedded credentials in URIs, libpq passwords, Bearer tokens, and Verification-Token values
  out = out.replace(/([a-z][a-z0-9+.-]*:\/\/[^/@\s:]+:)([^/@\s]+)(@)/gi, "$1***$3");
  out = out.replace(/\b(password|passwd|secret|token|verification-token|access-token|authorization)\s*([:=])\s*(?:'(?:\\.|[^'])*'|"(?:\\.|[^"])*"|\S+)/gi, "$1$2***");
  out = out.replace(/\bBearer\s+[A-Za-z0-9._~+/=-]+/gi, "Bearer ***");
  for (const secret of requestSecrets) {
    if (secret.length >= 4 && out.includes(secret)) {
      out = out.split(secret).join("***");
    }
  }
  return out.split("\n").map(stripControlsToSpace).join("\n");
}

function isGovernancePolicyDenial(parsed: unknown, message: string): boolean {
  if (parsed && typeof parsed === "object") {
    const obj = parsed as Record<string, unknown>;
    if (obj.allowed === false) return true;
    if (obj.exitCode === EXIT_POLICY_FAILED || obj.exit_code === EXIT_POLICY_FAILED) return true;
    if (typeof obj.rule === "string" && obj.rule.length > 0) return true;
    if (typeof obj.code === "string" && /policy|governance|isolation|masked/i.test(obj.code)) return true;
    const errObj = obj.error && typeof obj.error === "object" ? (obj.error as Record<string, unknown>) : null;
    if (errObj && (errObj.exitCode === EXIT_POLICY_FAILED || errObj.code === "policy_denied")) return true;
  }
  return /policy|governance|require_network_isolation|require_masked|masked.*required|pii.*isolat/i.test(message);
}

function engineErrorMessage(text: string, requestSecrets: string[] = []): { message: string; json: boolean; parsed?: unknown } {
  try {
    const j = JSON.parse(text) as { message?: unknown; detail?: unknown; hint?: unknown; error?: unknown };
    const errObj = j.error && typeof j.error === "object" && !Array.isArray(j.error) ? (j.error as Record<string, unknown>) : null;
    const primary = j.message ?? (typeof j.error === "string" ? j.error : errObj?.message);
    const detail = j.detail ?? errObj?.detail;
    const hint = j.hint ?? errObj?.hint;
    const parts = [primary, detail, hint]
      .filter((x): x is string => typeof x === "string" && x.length > 0)
      .map((s) => scrubEngineText(s, requestSecrets));
    const m = parts.join(" — ");
    return { message: m || scrubEngineText(text.slice(0, 300), requestSecrets), json: true, parsed: j };
  } catch {
    return { message: scrubEngineText(text.trim().slice(0, 300), requestSecrets), json: false };
  }
}

export const DEFAULT_ENGINE_TIMEOUT_MS = 30_000;

export function engineTransport(params: {
  engineUrl: string;
  token: string | null;
  fetchImpl?: (input: string | URL | Request, init?: RequestInit) => Promise<Response>;
  timeoutMs?: number;
}): Transport {
  const f = params.fetchImpl ?? fetch;
  return {
    kind: "engine",
    async request<T>(method: HttpMethod, path: string, body?: Record<string, unknown>, opts: { timeoutMs?: number; operation?: string } = {}): Promise<T> {
      const url = `${params.engineUrl}${path}`;
      const operation = opts.operation ?? `${method.toUpperCase()} ${path}`;
      const requestSecrets = collectRequestSecrets(params.token, body);
      const headers: Record<string, string> = { Accept: "application/json" };
      if (body !== undefined) headers["Content-Type"] = "application/json";
      if (params.token) headers["Verification-Token"] = params.token;
      const effectiveTimeoutMs = opts.timeoutMs !== undefined ? opts.timeoutMs : (params.timeoutMs ?? DEFAULT_ENGINE_TIMEOUT_MS);
      let res: Response;
      try {
        res = await f(url, {
          method: method.toUpperCase(),
          headers,
          body: body === undefined ? undefined : JSON.stringify(body),
          redirect: "error",
          ...(effectiveTimeoutMs > 0 ? { signal: AbortSignal.timeout(effectiveTimeoutMs) } : {}),
        });
      } catch (err) {
        const e = err as Error;
        if (isRedirectFetchError(err)) {
          throw new CliContractError(
            EXIT_FAILURE,
            `${operation}: the engine returned a redirect; redirects are refused to protect Verification-Token`,
            { reason: "redirect_refused" }
          );
        }
        const why = e.name === "TimeoutError" || e.name === "AbortError" ? "timed out" : scrubEngineText(e.message, requestSecrets);
        throw new CliContractError(EXIT_FAILURE, `${operation}: cannot reach the engine at ${params.engineUrl}: ${why}`, { reason: "engine_unreachable" });
      }
      if (res.status >= 300 && res.status < 400) {
        throw new CliContractError(
          EXIT_FAILURE,
          `${operation}: the engine returned a redirect (HTTP ${res.status}); redirects are refused to protect Verification-Token`,
          { reason: "redirect_refused" }
        );
      }
      const text = await res.text();
      if (!res.ok) {
        const { message, json, parsed } = engineErrorMessage(text, requestSecrets);
        if (res.status === 404 && !json) {
          throw new EngineHttpError(404, `${operation}: this engine has no ${path.split("?")[0]} endpoint — DBLab 5 is required`, "engine_incompatible");
        }
        if (res.status === 403 && isGovernancePolicyDenial(parsed, message)) {
          throw new CliContractError(
            EXIT_POLICY_FAILED,
            `${operation}: denied by governance policy (HTTP 403): ${message}`,
            { reason: "policy_denied" }
          );
        }
        if (res.status === 401 || res.status === 403) {
          throw new EngineHttpError(res.status, `${operation}: the engine refused the verification token (HTTP ${res.status}) — check --token / DBLAB_TOKEN`, "unauthorized", parsed);
        }
        throw new EngineHttpError(res.status, `${operation}: HTTP ${res.status}: ${message}`, res.status >= 500 ? "engine_error" : "engine_rejected", parsed);
      }
      if (!text.trim()) return null as T;
      try {
        const parsed = JSON.parse(text) as unknown;
        if (
          parsed &&
          typeof parsed === "object" &&
          !Array.isArray(parsed) &&
          (parsed as Record<string, unknown>).ok === true &&
          "exitCode" in (parsed as Record<string, unknown>) &&
          "data" in (parsed as Record<string, unknown>)
        ) {
          return (parsed as Record<string, unknown>).data as T;
        }
        return parsed as T;
      } catch {
        throw new CliContractError(EXIT_FAILURE, `${operation}: the engine replied with non-JSON`, { reason: "bad_reply" });
      }
    },
  };
}

export type ProxyCall = typeof dblabProxyRequest;

export function cloudTransport(params: {
  apiKey: string;
  apiBaseUrl: string;
  instanceId: string;
  debug?: boolean;
  call?: ProxyCall;
}): Transport {
  const call = params.call ?? dblabProxyRequest;
  return {
    kind: "cloud",
    async request<T>(method: HttpMethod, path: string, body?: Record<string, unknown>, opts: { operation?: string } = {}): Promise<T> {
      const requestSecrets = collectRequestSecrets(params.apiKey, body);
      try {
        return await call<T>({
          apiKey: params.apiKey,
          apiBaseUrl: params.apiBaseUrl,
          instanceId: params.instanceId,
          action: path,
          method,
          data: body,
          operation: opts.operation ?? `Failed: ${method.toUpperCase()} ${path}`,
          debug: params.debug,
        });
      } catch (err) {
        if (err instanceof CliContractError || err instanceof EngineHttpError) throw err;
        const msg = scrubEngineText(err instanceof Error ? err.message : String(err), requestSecrets);
        // The engine status: `callDblabApi` ends the message with "[engine_error_NNN]" on both
        // Platform routes (job: the failure class; sync: the PT500 details). The HTTP status of
        // the Platform is not the engine status. Engine text before the marker can hold the same
        // string, so the last one counts.
        const status = Number([...msg.matchAll(/\[engine_error_(\d{3})\]/g)].pop()?.[1]) || null;
        if (status === 403 && /policy|governance|pii|masked|isolated|allowed.*false|require_network_isolation|require_masked/i.test(msg)) {
          throw new CliContractError(EXIT_POLICY_FAILED, msg, { reason: "governance_denied" });
        }
        if (status === 401 || status === 403) {
          throw new EngineHttpError(status, msg, "unauthorized");
        }
        if (status !== null && status >= 400 && status < 500) {
          throw new EngineHttpError(status, msg, "engine_rejected");
        }
        throw new Error(msg);
      }
    },
  };
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

const ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const SNAPSHOT_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:@/-]{0,255}$/;
const DATASET_RE = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}$/;
const GUID_RE = /^[0-9a-fA-F]{1,64}$/;
const APP_IMAGE_RE = /^[A-Za-z0-9][A-Za-z0-9._:@/-]{0,255}$/;

export function assertId(kind: string, value: string | undefined): string {
  const v = (value ?? "").trim();
  if (!ID_RE.test(v)) {
    throw validationError(`invalid ${kind} "${value ?? ""}": letters, digits, '.', '_', ':' or '-' (max 128)`, `invalid_${kind.replace(/\W+/g, "_")}`);
  }
  return v;
}

export function assertSnapshotId(value: string | undefined): string {
  const v = value ?? "";
  const atCount = (v.match(/@/g) ?? []).length;
  if (
    !v ||
    /[\s\x00-\x1f\x7f]/.test(v) ||
    !SNAPSHOT_ID_RE.test(v) ||
    v.includes("..") ||
    v.includes("//") ||
    v.endsWith("/") ||
    v.endsWith("@") ||
    atCount > 1 ||
    v.includes("/@") ||
    v.includes("@/")
  ) {
    throw validationError(
      `invalid snapshot "${value ?? ""}": expected a snapshot name or ZFS snapshot ID (e.g. pool/branch/main@snap_1)`,
      "invalid_snapshot"
    );
  }
  return v;
}

export function defaultCheckpointName(now: () => Date = () => new Date()): string {
  const d = now();
  const pad = (n: number) => String(n).padStart(2, "0");
  return `cp-${d.getUTCFullYear()}${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())}-${pad(d.getUTCHours())}${pad(d.getUTCMinutes())}${pad(d.getUTCSeconds())}`;
}

export function assertDatasetName(value: string | undefined): string {
  const v = (value ?? "").trim();
  if (!v || !DATASET_RE.test(v) || v.includes("..") || v.endsWith("/") || v.includes("//")) {
    throw validationError(`invalid target dataset "${value ?? ""}"`, "invalid_target_dataset");
  }
  return v;
}

export function assertGuid(value: string | undefined): string {
  const v = (value ?? "").trim();
  if (!GUID_RE.test(v)) {
    throw validationError(`invalid GUID "${value ?? ""}": expected digits or hex characters`, "invalid_base_guid");
  }
  return v;
}

export function assertAppImage(value: string | undefined): string {
  const v = (value ?? "").trim();
  if (!v || !APP_IMAGE_RE.test(v) || v.includes("..")) {
    throw validationError(`invalid app image "${value ?? ""}": expected a valid container image reference`, "invalid_app_image");
  }
  return v;
}

export function parsePositiveInt(name: string, raw: unknown, { min = 1, max = Number.MAX_SAFE_INTEGER } = {}): number {
  const s = String(raw).trim();
  const n = Number(s);
  if (!/^\d+$/.test(s) || !Number.isInteger(n) || n < min || n > max) {
    throw validationError(`${name} must be a whole number from ${min} to ${max}`, `invalid_${name.replace(/^-+/, "").replace(/\W+/g, "_")}`);
  }
  return n;
}

const pick = <T>(o: Record<string, unknown> | null | undefined, ...keys: string[]): T | undefined => {
  if (!o) return undefined;
  for (const k of keys) if (o[k] !== undefined && o[k] !== null) return o[k] as T;
  return undefined;
};

// ---------------------------------------------------------------------------
// Checkpoints
// ---------------------------------------------------------------------------

export interface Checkpoint {
  id: string;
  name: string | null;
  snapshot_id?: string | null;
  clone_id: string;
  created_at: string | null;
  size_bytes: number | null;
  duration_ms?: number | null;
  rewind_duration_ms?: number | null;
}

export function normalizeCheckpoint(raw: Record<string, unknown>, cloneId: string): Checkpoint {
  const nested = pick<Record<string, unknown>>(raw, "checkpoint");
  const inner = nested && typeof nested === "object" && !Array.isArray(nested) ? nested : raw;
  const snapshotId = pick<string>(inner, "snapshotId", "snapshot_id");
  const durationMs = numOrNull(pick(inner, "durationMs", "duration_ms"));
  const rewindDurationMs = numOrNull(pick(raw, "rewindDurationMs", "rewind_duration_ms"));
  const out: Checkpoint = {
    id: String(pick(inner, "id", "checkpoint_id", "checkpointId", "name", "snapshotId", "snapshot_id") ?? ""),
    name: pick<string>(inner, "name", "label") ?? null,
    clone_id: String(pick(inner, "clone_id", "cloneId") ?? pick(raw, "clone_id", "cloneId") ?? cloneId),
    created_at: pick<string>(inner, "created_at", "createdAt") ?? null,
    size_bytes: (() => {
      const v = pick(inner, "size_bytes", "sizeBytes", "size");
      return v === undefined ? null : Number(v);
    })(),
  };
  if (snapshotId !== undefined) out.snapshot_id = snapshotId;
  if (durationMs !== null) out.duration_ms = durationMs;
  if (rewindDurationMs !== null) out.rewind_duration_ms = rewindDurationMs;
  return out;
}

function asArray(reply: unknown, ...keys: string[]): Record<string, unknown>[] {
  if (Array.isArray(reply)) return reply as Record<string, unknown>[];
  const inner = pick<unknown>(reply as Record<string, unknown>, ...keys);
  return Array.isArray(inner) ? (inner as Record<string, unknown>[]) : [];
}

// ---------------------------------------------------------------------------
// Verify (migration verdicts) + policy
// ---------------------------------------------------------------------------

export interface VerifyStatement {
  index: number;
  sql: string;
  duration_ms: number | null;
  lock_mode: string | null;
  locked_relations: string[];
  lock_held_ms: number | null;
  lock_wait_ms: number | null;
  rewrite: boolean;
  rewritten_relations: string[];
  verdict: "pass" | "warn" | "fail" | null;
  reason: string | null;
}

export interface VerifyLock {
  relation: string;
  lock_mode: string;
  duration_ms: number;
  max_duration_ms: number;
}

export interface VerifyRewrite {
  schema: string;
  table: string;
  old_relfilenode: number | null;
  new_relfilenode: number | null;
  size_bytes: number | null;
}

export interface VerifyHazard {
  code: string;
  severity: string;
  statement_index: number | null;
  message: string;
  relation: string | null;
  suggestion: string | null;
}

export interface VerifyInvalidConstraint {
  schema: string;
  table: string;
  constraint_name: string;
}

export interface VerifyMigrationError {
  statement_index: number | null;
  sqlstate: string | null;
  message: string;
  detail: string | null;
  hint: string | null;
}

export interface VerifyResult {
  clone_id: string;
  verdict: "pass" | "warn" | "fail" | null;
  exit_code: number | null;
  execution_time_ms: number | null;
  succeeded: boolean | null;
  error: VerifyMigrationError | null;
  locks: VerifyLock[];
  rewrites: VerifyRewrite[];
  hazards: VerifyHazard[];
  invalid_constraints: VerifyInvalidConstraint[];
  summary: string | Record<string, unknown> | null;
  statements: VerifyStatement[];
  engine_passed: boolean | null;
  joe_url: string | null;
  checkpoint_id: string | null;
}

export interface PolicyOutcome {
  passed: boolean;
  max_lock_ms: number;
  observed_max_lock_ms: number;
  violations: string[];
}

export function normalizeVerifyResult(raw: unknown, cloneId: string): VerifyResult {
  const r = (raw ?? {}) as Record<string, unknown>;
  const num = (v: unknown) => (v === undefined || v === null || !Number.isFinite(Number(v)) ? null : Number(v));

  const rawVerdict = String(pick(r, "verdict") ?? "").trim().toLowerCase();
  const verdict: "pass" | "warn" | "fail" | null =
    rawVerdict === "pass" || rawVerdict === "safe"
      ? "pass"
      : rawVerdict === "warn" || rawVerdict === "warning" || rawVerdict === "risky"
        ? "warn"
        : rawVerdict === "fail" || rawVerdict === "error" || rawVerdict === "dangerous"
          ? "fail"
          : rawVerdict !== ""
            ? "fail"
            : null;

  const exitCode = num(pick(r, "exit_code", "exitCode"));
  const executionTimeMs = num(pick(r, "execution_time_ms", "executionTimeMs", "duration_ms", "durationMs"));
  const rawSucceeded = pick<unknown>(r, "succeeded");
  const succeeded = typeof rawSucceeded === "boolean" ? rawSucceeded : null;

  const rawErr = pick<unknown>(r, "error");
  let error: VerifyMigrationError | null = null;
  if (rawErr && typeof rawErr === "object" && !Array.isArray(rawErr)) {
    const e = rawErr as Record<string, unknown>;
    error = {
      statement_index: num(pick(e, "statement_index", "statementIndex")),
      sqlstate: pick<string>(e, "sqlstate", "sqlState") ?? null,
      message: String(pick(e, "message", "error") ?? "migration failed"),
      detail: pick<string>(e, "detail") ?? null,
      hint: pick<string>(e, "hint") ?? null,
    };
  } else if (typeof rawErr === "string" && rawErr.trim()) {
    error = { statement_index: null, sqlstate: null, message: rawErr.trim(), detail: null, hint: null };
  }

  const locks: VerifyLock[] = asArray(r, "locks").map((l) => {
    const dur = num(pick(l, "duration_ms", "durationMs", "held_ms", "heldMs")) ?? 0;
    const maxDur = num(pick(l, "max_duration_ms", "maxDurationMs")) ?? dur;
    return {
      relation: String(pick(l, "relation", "table") ?? ""),
      lock_mode: String(pick(l, "lock_mode", "lockMode", "mode") ?? ""),
      duration_ms: dur,
      max_duration_ms: maxDur,
    };
  });

  const rewrites: VerifyRewrite[] = asArray(r, "rewrites").map((rw) => {
    if (typeof rw === "string") {
      return { schema: "", table: rw, old_relfilenode: null, new_relfilenode: null, size_bytes: null };
    }
    return {
      schema: String(pick(rw, "schema") ?? ""),
      table: String(pick(rw, "table", "relation", "name") ?? ""),
      old_relfilenode: num(pick(rw, "old_relfilenode", "oldRelfilenode")),
      new_relfilenode: num(pick(rw, "new_relfilenode", "newRelfilenode")),
      size_bytes: num(pick(rw, "size_bytes", "sizeBytes")),
    };
  });

  const hazards: VerifyHazard[] = asArray(r, "hazards").map((h) => ({
    code: String(pick(h, "code") ?? ""),
    severity: String(pick(h, "severity", "level") ?? ""),
    statement_index: num(pick(h, "statement_index", "statementIndex")),
    message: String(pick(h, "message", "reason") ?? ""),
    relation: pick<string>(h, "relation") ?? null,
    suggestion: pick<string>(h, "suggestion", "fix") ?? null,
  }));

  const invalidConstraints: VerifyInvalidConstraint[] = asArray(r, "invalid_constraints", "invalidConstraints").map((ic) => ({
    schema: String(pick(ic, "schema") ?? ""),
    table: String(pick(ic, "table", "relation") ?? ""),
    constraint_name: String(pick(ic, "constraint_name", "constraintName", "name") ?? ""),
  }));

  const rawSummary = pick<unknown>(r, "summary");
  const summary: string | Record<string, unknown> | null =
    typeof rawSummary === "string"
      ? rawSummary
      : rawSummary && typeof rawSummary === "object" && !Array.isArray(rawSummary)
        ? (rawSummary as Record<string, unknown>)
        : null;

  const stmts = asArray(r, "statements", "results", "verdicts").map((s, i) => {
    const lock = (pick<Record<string, unknown>>(s, "lock") ?? {}) as Record<string, unknown>;
    const sv = String(pick(s, "verdict", "status") ?? "").toLowerCase();
    return {
      index: Number(pick(s, "index") ?? i + 1),
      sql: String(pick(s, "sql", "statement", "query") ?? ""),
      duration_ms: num(pick(s, "duration_ms", "durationMs")),
      lock_mode: pick<string>(s, "lock_mode", "lockMode") ?? pick<string>(lock, "mode") ?? null,
      locked_relations: (pick<string[]>(s, "locked_relations", "lockedRelations") ?? pick<string[]>(lock, "relations") ?? []).map(String),
      lock_held_ms: num(pick(s, "lock_held_ms", "lockHeldMs", "max_lock_ms", "maxLockMs") ?? pick(lock, "held_ms", "heldMs")),
      lock_wait_ms: num(pick(s, "lock_wait_ms", "lockWaitMs") ?? pick(lock, "wait_ms", "waitMs")),
      rewrite: Boolean(pick(s, "rewrite", "table_rewrite", "tableRewrite")),
      rewritten_relations: (pick<string[]>(s, "rewritten_relations", "rewrittenRelations") ?? []).map(String),
      verdict: sv === "pass" || sv === "warn" || sv === "fail" ? sv : null,
      reason: pick<string>(s, "reason", "message") ?? null,
    } as VerifyStatement;
  });

  const passed = pick<boolean>(r, "passed", "ok");
  const enginePassed =
    typeof passed === "boolean"
      ? passed
      : verdict === "fail" || (exitCode !== null && exitCode !== 0) || succeeded === false || error !== null
        ? false
        : verdict === "pass" || verdict === "warn"
          ? true
          : null;

  return {
    clone_id: String(pick(r, "clone_id", "cloneId") ?? cloneId),
    verdict,
    exit_code: exitCode,
    execution_time_ms: executionTimeMs,
    succeeded,
    error,
    locks,
    rewrites,
    hazards,
    invalid_constraints: invalidConstraints,
    summary,
    statements: stmts,
    engine_passed: enginePassed,
    joe_url: pick<string>(r, "joe_url", "joeUrl") ?? null,
    checkpoint_id: pick<string>(r, "checkpoint_id", "checkpointId") ?? null,
  };
}

/** Lock modes that block normal reads or writes — the ones a lock budget is about. */
export const BLOCKING_LOCK_MODES = new Set([
  "accessexclusivelock", "exclusivelock", "sharerowexclusivelock", "sharelock",
  "access exclusive", "exclusive", "share row exclusive", "share",
]);

export function evaluateVerifyPolicy(result: VerifyResult, opts: { maxLockMs: number; allowRewrite?: boolean }): PolicyOutcome {
  const violations: string[] = [];
  let observed = 0;

  for (const s of result.statements) {
    const mode = (s.lock_mode ?? "").toLowerCase();
    const blocking = !mode || BLOCKING_LOCK_MODES.has(mode);
    if (s.lock_held_ms !== null && blocking) {
      observed = Math.max(observed, s.lock_held_ms);
      if (s.lock_held_ms > opts.maxLockMs) {
        violations.push(`#${s.index} holds ${s.lock_mode ?? "a blocking lock"}${s.locked_relations.length ? ` on ${s.locked_relations.join(", ")}` : ""} for ${s.lock_held_ms} ms > --max-lock-ms ${opts.maxLockMs}`);
      }
    }
    if (s.rewrite && !opts.allowRewrite) {
      violations.push(`#${s.index} rewrites ${s.rewritten_relations.join(", ") || "a table"} (full table rewrite under lock); pass --allow-rewrite to accept`);
    }
    if (s.verdict === "fail") violations.push(`#${s.index} engine verdict: fail${s.reason ? ` — ${s.reason}` : ""}`);
  }

  for (const l of result.locks) {
    const mode = l.lock_mode.toLowerCase();
    const blocking = !mode || BLOCKING_LOCK_MODES.has(mode);
    const held = Math.max(l.duration_ms, l.max_duration_ms);
    if (blocking) {
      observed = Math.max(observed, held);
      if (held > opts.maxLockMs) {
        violations.push(`holds ${l.lock_mode || "a blocking lock"}${l.relation ? ` on ${l.relation}` : ""} for ${held} ms > --max-lock-ms ${opts.maxLockMs}`);
      }
    }
  }

  if (!opts.allowRewrite) {
    for (const rw of result.rewrites) {
      const rel = [rw.schema, rw.table].filter(Boolean).join(".") || "a table";
      violations.push(`rewrites ${rel} (full table rewrite under lock); pass --allow-rewrite to accept`);
    }
  }

  for (const ic of result.invalid_constraints) {
    const rel = [ic.schema, ic.table].filter(Boolean).join(".");
    violations.push(`invalid constraint ${ic.constraint_name}${rel ? ` on ${rel}` : ""}`);
  }

  for (const h of result.hazards) {
    if (h.severity.toLowerCase() === "error") {
      violations.push(`hazard${h.code ? ` [${h.code}]` : ""}${h.relation ? ` on ${h.relation}` : ""}: ${h.message}`);
    }
  }

  if (result.succeeded === false) {
    const errText = result.error
      ? `${result.error.message}${result.error.sqlstate ? ` (SQLSTATE ${result.error.sqlstate})` : ""}`
      : typeof result.summary === "string" && result.summary
        ? result.summary
        : "execution failed";
    violations.push(`migration execution failed: ${errText}`);
  } else if (result.error) {
    violations.push(`migration error: ${result.error.message}${result.error.sqlstate ? ` (SQLSTATE ${result.error.sqlstate})` : ""}`);
  }

  const engineFailed =
    result.verdict === "fail" ||
    result.exit_code === EXIT_POLICY_FAILED ||
    (result.exit_code !== null && result.exit_code !== 0) ||
    result.engine_passed === false;

  if (engineFailed && violations.length === 0) {
    const summaryText = typeof result.summary === "string" && result.summary ? ` — ${result.summary}` : "";
    violations.push(`engine verdict: fail${summaryText}`);
  }

  return { passed: violations.length === 0, max_lock_ms: opts.maxLockMs, observed_max_lock_ms: observed, violations };
}

export function formatVerify(result: VerifyResult, policy: PolicyOutcome): string {
  const lines: string[] = [];
  const label = result.statements.length > 0
    ? `${result.statements.length} statement(s)`
    : `${result.locks.length} lock(s), ${result.rewrites.length} rewrite(s), ${result.hazards.length} hazard(s)`;
  lines.push(`Clone ${result.clone_id}: ${label} — ${policy.passed ? "PASS" : "FAIL"} (max lock ${policy.observed_max_lock_ms} ms, budget ${policy.max_lock_ms} ms)`);
  if (typeof result.summary === "string" && result.summary) {
    lines.push(`  summary: ${result.summary}`);
  }
  for (const s of result.statements) {
    const v = s.verdict ? s.verdict.toUpperCase() : "-";
    const lock = s.lock_mode ? `${s.lock_mode}${s.lock_held_ms !== null ? ` ${s.lock_held_ms} ms` : ""}` : "no lock data";
    const sql = s.sql.replace(/\s+/g, " ").slice(0, 80);
    lines.push(`  [${v}] #${s.index} ${sql}${s.sql.length > 80 ? "…" : ""}`);
    lines.push(`         lock: ${lock}${s.rewrite ? "; REWRITE" : ""}${s.duration_ms !== null ? `; ${s.duration_ms} ms` : ""}${s.reason ? `; ${s.reason}` : ""}`);
  }
  for (const l of result.locks) {
    lines.push(`  lock: ${l.lock_mode} on ${l.relation || "?"} (${Math.max(l.duration_ms, l.max_duration_ms)} ms)`);
  }
  for (const rw of result.rewrites) {
    const rel = [rw.schema, rw.table].filter(Boolean).join(".");
    lines.push(`  rewrite: ${rel}${rw.size_bytes !== null ? ` (${rw.size_bytes} bytes)` : ""}`);
  }
  for (const h of result.hazards) {
    lines.push(`  [${h.severity.toUpperCase()}] ${h.code ? `${h.code}: ` : ""}${h.message}`);
  }
  for (const v of policy.violations) lines.push(`  ✗ ${v}`);
  if (result.joe_url) lines.push(`Joe: ${result.joe_url}`);
  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Diff
// ---------------------------------------------------------------------------

export interface DiffChange {
  kind: string;
  object: string;
  change: "added" | "removed" | "dropped" | "changed" | "modified" | string;
  ddl: string | null;
}

export interface DiffPostgrestWarning {
  severity: string;
  code: string;
  object: string;
  message: string;
}

export interface DiffDataChange {
  table: string;
  added: number;
  removed: number;
  changed: number;
  source_rows?: number;
  target_rows?: number;
  row_delta?: number;
  byte_delta?: number;
  exact?: boolean;
}

export interface DiffResult {
  source: string;
  target: string;
  schema: DiffChange[];
  schema_diff?: Record<string, unknown> | null;
  migration_sql?: string | null;
  postgrest_warnings?: DiffPostgrestWarning[];
  data: DiffDataChange[] | null;
  identical: boolean;
}

export interface DiffRequestOptions {
  sourceBranch?: string;
  targetBranch?: string;
  checkpointName?: string;
  includePostgrest?: boolean;
  postgrestSchemas?: string[];
  schemas?: string[];
}

function fqName(schema: unknown, name: unknown): string {
  const s = typeof schema === "string" ? schema.trim() : "";
  const n = typeof name === "string" ? name.trim() : "";
  return s && n ? `${s}.${n}` : n || s;
}

function flattenGoSchemaDiff(sd: Record<string, unknown>): DiffChange[] {
  const out: DiffChange[] = [];
  for (const sc of asArray(sd, "schemas")) {
    out.push({
      kind: "schema",
      object: String(pick(sc, "name") ?? ""),
      change: String(pick(sc, "change") ?? "modified"),
      ddl: null,
    });
  }
  for (const t of asArray(sd, "tables")) {
    const tbl = fqName(pick(t, "schema"), pick(t, "name"));
    const change = String(pick(t, "change") ?? "modified");
    const cols = asArray(t, "columns");
    const idxs = asArray(t, "indexes");
    const cons = asArray(t, "constraints");
    const pols = asArray(t, "policies");
    const hasRls = Boolean(pick(t, "rls"));
    const hasPart = Boolean(pick(t, "partition"));
    if (change !== "modified" || (cols.length === 0 && idxs.length === 0 && cons.length === 0 && pols.length === 0 && !hasRls && !hasPart)) {
      out.push({ kind: "table", object: tbl, change, ddl: null });
    }
    if (change === "modified") {
      for (const col of cols) {
        const targetSpec = pick<Record<string, unknown>>(col, "target");
        const sourceSpec = pick<Record<string, unknown>>(col, "source");
        out.push({
          kind: "column",
          object: `${tbl}.${String(pick(col, "name") ?? "")}`,
          change: String(pick(col, "change") ?? "modified"),
          ddl: pick<string>(targetSpec, "type") ?? pick<string>(sourceSpec, "type") ?? null,
        });
      }
      for (const idx of idxs) {
        out.push({
          kind: "index",
          object: `${tbl}.${String(pick(idx, "name") ?? "")}`,
          change: String(pick(idx, "change") ?? "modified"),
          ddl: pick<string>(idx, "targetDef", "sourceDef") ?? null,
        });
      }
      for (const con of cons) {
        out.push({
          kind: "constraint",
          object: `${tbl}.${String(pick(con, "name") ?? "")}`,
          change: String(pick(con, "change") ?? "modified"),
          ddl: pick<string>(con, "targetDef", "sourceDef") ?? null,
        });
      }
      for (const pol of pols) {
        out.push({
          kind: "policy",
          object: `${tbl}.${String(pick(pol, "name") ?? "")}`,
          change: String(pick(pol, "change") ?? "modified"),
          ddl: null,
        });
      }
      if (hasRls) out.push({ kind: "rls", object: tbl, change: "modified", ddl: null });
      if (hasPart) out.push({ kind: "partition", object: tbl, change: "modified", ddl: null });
    }
  }
  for (const v of asArray(sd, "views")) {
    out.push({
      kind: pick<boolean>(v, "materialized") ? "materialized view" : "view",
      object: fqName(pick(v, "schema"), pick(v, "name")),
      change: String(pick(v, "change") ?? "modified"),
      ddl: pick<string>(v, "targetDef", "sourceDef") ?? null,
    });
  }
  for (const f of asArray(sd, "functions")) {
    const args = pick<string>(f, "arguments");
    out.push({
      kind: String(pick(f, "kind") ?? "function"),
      object: `${fqName(pick(f, "schema"), pick(f, "name"))}${args !== undefined ? `(${args})` : ""}`,
      change: String(pick(f, "change") ?? "modified"),
      ddl: pick<string>(f, "targetDef", "sourceDef") ?? null,
    });
  }
  for (const e of asArray(sd, "enums")) {
    out.push({
      kind: "enum",
      object: fqName(pick(e, "schema"), pick(e, "name")),
      change: String(pick(e, "change") ?? "modified"),
      ddl: null,
    });
  }
  return out;
}

export function normalizeDiff(raw: unknown, source: string, target: string): DiffResult {
  const r = (raw ?? {}) as Record<string, unknown>;
  const schemaDiffObj = pick<Record<string, unknown>>(r, "schemaDiff", "schema_diff");
  const hasSchemaDiffObj = Boolean(schemaDiffObj && typeof schemaDiffObj === "object" && !Array.isArray(schemaDiffObj));

  const schema: DiffChange[] = hasSchemaDiffObj
    ? flattenGoSchemaDiff(schemaDiffObj!)
    : asArray(r, "schema", "schema_changes", "schemaChanges").map((c) => ({
        kind: String(pick(c, "kind", "type", "object_type") ?? "object"),
        object: String(pick(c, "object", "name", "identity") ?? ""),
        change: String(pick(c, "change", "action", "op") ?? "changed"),
        ddl: pick<string>(c, "ddl", "sql") ?? null,
      }));

  const dataDeltasRaw = pick<unknown>(r, "dataDeltas", "data_deltas");
  const dataRaw = pick<unknown>(r, "data", "data_changes", "dataChanges");
  let data: DiffDataChange[] | null = null;
  if (Array.isArray(dataDeltasRaw)) {
    data = (dataDeltasRaw as Record<string, unknown>[]).map((d) => {
      const rowDelta = Number(pick(d, "rowDelta", "row_delta") ?? 0);
      return {
        table: fqName(pick(d, "schema"), pick(d, "table", "relation")),
        added: rowDelta > 0 ? rowDelta : 0,
        removed: rowDelta < 0 ? Math.abs(rowDelta) : 0,
        changed: 0,
        source_rows: Number(pick(d, "sourceRows", "source_rows") ?? 0),
        target_rows: Number(pick(d, "targetRows", "target_rows") ?? 0),
        row_delta: rowDelta,
        byte_delta: Number(pick(d, "byteDelta", "byte_delta") ?? 0),
        exact: Boolean(pick(d, "exact")),
      };
    });
  } else if (Array.isArray(dataRaw)) {
    data = (dataRaw as Record<string, unknown>[]).map((d) => ({
      table: String(pick(d, "table", "relation") ?? ""),
      added: Number(pick(d, "added", "inserted") ?? 0),
      removed: Number(pick(d, "removed", "deleted") ?? 0),
      changed: Number(pick(d, "changed", "updated") ?? 0),
    }));
  }

  const migrationSql = pick<string>(r, "migrationSQL", "migration_sql");
  const warningsRaw = pick<unknown>(r, "postgrestWarnings", "postgrest_warnings");
  const postgrestWarnings: DiffPostgrestWarning[] | undefined = Array.isArray(warningsRaw)
    ? (warningsRaw as Record<string, unknown>[]).map((w) => ({
        severity: String(pick(w, "severity", "level") ?? "warning"),
        code: String(pick(w, "code") ?? ""),
        object: String(pick(w, "object") ?? ""),
        message: String(pick(w, "message") ?? ""),
      }))
    : undefined;

  const hasSchemaChanges = pick<boolean>(r, "hasSchemaChanges", "has_schema_changes");
  const out: DiffResult = {
    source: String(pick(r, "sourceCloneId", "sourceBranch") ?? source),
    target: String(pick(r, "targetCloneId", "targetBranch", "checkpointName") ?? target),
    schema,
    data,
    identical:
      schema.length === 0 &&
      hasSchemaChanges !== true &&
      !(typeof migrationSql === "string" && migrationSql.trim().length > 0) &&
      (data === null || data.every((d) => !d.added && !d.removed && !d.changed && !d.row_delta)),
  };
  if (hasSchemaDiffObj) out.schema_diff = schemaDiffObj!;
  if (migrationSql !== undefined) out.migration_sql = migrationSql;
  if (postgrestWarnings !== undefined) out.postgrest_warnings = postgrestWarnings;
  return out;
}

export function formatDiff(d: DiffResult): string {
  if (d.identical) return `${d.source} and ${d.target} are identical${d.data === null ? " (schema; add --include-data for rows)" : ""}`;
  const sym = (c: string) => (c === "added" ? "+" : c === "removed" || c === "dropped" ? "-" : "~");
  const lines = [`Schema diff ${d.source} → ${d.target}: ${d.schema.length} change(s)`];
  for (const c of d.schema) {
    lines.push(`  ${sym(c.change)} ${c.kind} ${c.object}`);
    if (c.ddl) lines.push(...c.ddl.split("\n").map((l) => `      ${l}`));
  }
  if (d.postgrest_warnings && d.postgrest_warnings.length > 0) {
    lines.push(`PostgREST warnings: ${d.postgrest_warnings.length}`);
    for (const w of d.postgrest_warnings) {
      lines.push(`  [${w.severity.toUpperCase()}] ${w.object}: ${w.message}`);
    }
  }
  if (d.migration_sql && d.migration_sql.trim()) {
    lines.push("Migration SQL:", ...d.migration_sql.trim().split("\n").map((l) => `  ${l}`));
  }
  if (d.data) {
    lines.push(`Data diff: ${d.data.length} table(s)`);
    for (const t of d.data) {
      if (t.row_delta !== undefined) {
        lines.push(`  ${t.table}: delta ${t.row_delta >= 0 ? "+" : ""}${t.row_delta} rows (${t.source_rows ?? 0} → ${t.target_rows ?? 0})`);
      } else {
        lines.push(`  ${t.table}: +${t.added} -${t.removed} ~${t.changed}`);
      }
    }
  }
  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Joe (embedded)
// ---------------------------------------------------------------------------

export const JOE_V5_COMMANDS = ["plan", "explain", "exec"] as const;
export type JoeV5Command = (typeof JOE_V5_COMMANDS)[number];

export interface JoeV5Reply {
  session_id: string | null;
  command_id: string | null;
  status: string | null;
  plan_json: unknown;
  plan_text: string | null;
  response: string | null;
  stats: string | null;
  recommendations: string | null;
  joe_url: string | null;
  plan_visualizer_url: string | null;
  passes: unknown;
}

export function normalizeJoeReply(raw: unknown): JoeV5Reply {
  const r = (raw ?? {}) as Record<string, unknown>;
  const planJson = pick(r, "plan_json", "planJson", "plan_execution_json") ?? null;
  const planText = pick<string>(r, "plan_text", "planText", "plan_execution_text") ?? null;
  return {
    session_id: pick<string>(r, "session_id", "sessionId") ?? null,
    command_id: pick<string>(r, "command_id", "commandId", "id") ?? null,
    status: pick<string>(r, "status") ?? null,
    plan_json: planJson,
    plan_text: planText,
    response: pick<string>(r, "response", "result") ?? null,
    stats: pick<string>(r, "stats") ?? null,
    recommendations: pick<string>(r, "recommendations") ?? null,
    joe_url: pick<string>(r, "joe_url", "joeUrl", "console_url") ?? null,
    plan_visualizer_url:
      pick<string>(r, "plan_visualizer_url", "planVisualizerUrl", "pgprism_url") ??
      (planJson || planText ? PGPRISM_URL : null),
    passes: pick(r, "passes") ?? null,
  };
}

export function formatJoeV5Reply(r: JoeV5Reply): string {
  const lines: string[] = [];
  const head = [r.command_id ? `command ${r.command_id}` : null, r.session_id ? `session ${r.session_id}` : null, r.status].filter(Boolean).join(" · ");
  if (head) lines.push(head);
  if (r.plan_json) {
    try {
      lines.push(formatPlan(r.plan_json));
    } catch {
      if (r.plan_text) lines.push(r.plan_text);
    }
  } else if (r.plan_text) {
    lines.push(r.plan_text);
  }
  if (r.response) lines.push(r.response);
  if (r.stats) lines.push("", "stats:", r.stats);
  if (r.recommendations) lines.push("", "recommendations:", r.recommendations);
  if (r.joe_url) lines.push("", `Joe: ${r.joe_url}`);
  if (r.plan_visualizer_url) {
    if (!r.joe_url) lines.push("");
    lines.push(`Plan visualizer: ${r.plan_visualizer_url}`);
  }
  return lines.join("\n");
}

export interface JoeSession {
  id: string;
  user?: string | null;
  name?: string | null;
  clone_id: string | null;
  branch?: string | null;
  clone_created?: boolean | null;
  created_at: string | null;
  last_command_at: string | null;
  commands: number | null;
}

export function normalizeJoeSession(raw: unknown): JoeSession {
  const s = (raw ?? {}) as Record<string, unknown>;
  const out: JoeSession = {
    id: String(pick(s, "id", "session_id", "sessionId") ?? ""),
    clone_id: pick<string>(s, "clone_id", "cloneId") ?? null,
    created_at: pick<string>(s, "created_at", "createdAt") ?? null,
    last_command_at: pick<string>(s, "last_active_at", "lastActiveAt", "last_command_at", "lastCommandAt") ?? null,
    commands: (() => {
      const v = pick(s, "history_count", "historyCount", "commands", "command_count", "commandCount");
      return v === undefined ? null : Number(v);
    })(),
  };
  const user = pick<string>(s, "user", "owner");
  if (user !== undefined) out.user = user;
  const name = pick<string>(s, "name");
  if (name !== undefined) out.name = name;
  const branch = pick<string>(s, "branch");
  if (branch !== undefined) out.branch = branch;
  const createdFlag = pick<boolean>(s, "clone_created", "cloneCreated");
  if (typeof createdFlag === "boolean") out.clone_created = createdFlag;
  return out;
}

export interface JoeHistoryItem {
  command_id: string;
  command: string;
  query: string;
  status: string | null;
  created_at: string | null;
  duration_ms: number | null;
}

// ---------------------------------------------------------------------------
// Bidirectional ZFS pull & push
// ---------------------------------------------------------------------------

export interface CompatibilityIssue {
  check: string;
  severity: string;
  local: string | null;
  remote: string | null;
  message: string;
}

export interface CompatibilityReport {
  compatible: boolean;
  issues: CompatibilityIssue[];
}

export interface PullRequestOptions {
  remote: string;
  branch: string;
  targetDataset?: string;
  snapshot?: string;
  requireMasked?: boolean;
  resume?: boolean;
  force?: boolean;
  skipIntermediaries?: boolean;
  dryRun?: boolean;
  /** Transfer timeout in ms (0 = unlimited; default 0 for streaming pull, 60_000 for dry-run). */
  timeoutMs?: number;
}

export interface PushRequestOptions {
  remote: string;
  branch: string;
  targetDataset?: string;
  snapshot?: string;
  baseGuid?: string;
  resumeToken?: string;
  requireMasked?: boolean;
  force?: boolean;
  skipIntermediaries?: boolean;
  /** Transfer timeout in ms (0 = unlimited; default 0 for streaming push, 60_000 for dry-run). */
  timeoutMs?: number;
}

export interface TransferPlan {
  remote: string;
  branch: string;
  mode: string;
  base_guid: string | null;
  base_snapshot: string | null;
  target_guid: string | null;
  target_snapshot: string | null;
  resume_token: string | null;
  skip_intermediaries: boolean;
  estimated_bytes: number | null;
  compatibility: CompatibilityReport;
  action_required_url: string | null;
}

export interface TransferResult {
  direction: "pull" | "push";
  remote: string;
  branch: string;
  mode: string;
  base_guid: string | null;
  target_guid: string | null;
  snapshot: string | null;
  bytes_transferred: number | null;
  resumed: boolean;
  duration_ms: number | null;
  dry_run: boolean;
  plan: TransferPlan | null;
  compatibility: CompatibilityReport | null;
  action_required_url: string | null;
}

export interface TransferOutcome {
  code: ExitCode;
  reason?: string;
  message?: string;
  action_required_url?: string;
}

function numOrNull(v: unknown): number | null {
  return v === undefined || v === null || !Number.isFinite(Number(v)) ? null : Number(v);
}

export function normalizeCompatibility(raw: unknown): CompatibilityReport | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const issues = asArray(r, "issues", "errors").map((i) => ({
    check: String(pick(i, "check", "kind", "code") ?? "compatibility"),
    severity: String(pick(i, "severity", "level") ?? "error"),
    local: pick<string>(i, "local") ?? null,
    remote: pick<string>(i, "remote") ?? null,
    message: String(pick(i, "message", "detail", "reason") ?? ""),
  }));
  const explicit = pick<boolean>(r, "compatible", "ok");
  return {
    compatible: typeof explicit === "boolean" ? explicit : issues.every((i) => i.severity.toLowerCase() === "warning"),
    issues,
  };
}

/** An engine `action_required_url` we print or put in an envelope: http(s), no whitespace or control bytes. */
export const ACTION_URL_RE = /^https?:\/\/[^\s\x00-\x1f\x7f-\x9f]+$/i;

export function normalizeTransferPlan(raw: unknown, remote: string, branch: string): TransferPlan {
  const r = (raw ?? {}) as Record<string, unknown>;
  const nested = pick<Record<string, unknown>>(r, "plan");
  const src = nested ?? r;
  const actionUrl = String(pick(src, "action_required_url", "actionRequiredUrl") ?? pick(r, "action_required_url", "actionRequiredUrl") ?? "").trim();
  const manifest = pick<Record<string, unknown>>(src, "manifest") ?? pick<Record<string, unknown>>(r, "manifest") ?? {};
  const compat =
    normalizeCompatibility(pick(src, "compatibility") ?? pick(r, "compatibility")) ??
    { compatible: pick<boolean>(src, "compatible") ?? true, issues: [] };
  const baseGuid = pick<string>(src, "base_guid", "baseGuid") ?? null;
  const rawMode = pick<string>(src, "mode") ?? pick<string>(r, "mode");
  const mode = rawMode && rawMode.trim() ? rawMode.trim() : baseGuid ? "incremental" : "full";
  const targetGuid =
    pick<string>(src, "target_guid", "targetGuid", "snapshot_guid", "snapshotGuid", "guid") ??
    pick<string>(r, "target_guid", "targetGuid", "snapshot_guid", "snapshotGuid", "guid") ??
    pick<string>(manifest, "guid", "target_guid", "targetGuid", "snapshot_guid") ??
    null;
  return {
    remote: String(pick(src, "remote") ?? pick(r, "remote") ?? remote),
    branch: String(pick(src, "branch") ?? pick(r, "branch") ?? branch),
    mode,
    base_guid: baseGuid,
    base_snapshot: pick<string>(src, "base_snapshot", "baseSnapshot") ?? null,
    target_guid: targetGuid,
    target_snapshot:
      pick<string>(src, "target_snapshot", "targetSnapshot", "local_snapshot", "localSnapshot", "snapshot", "snapshot_name", "snapshotName") ??
      pick<string>(r, "target_snapshot", "targetSnapshot", "local_snapshot", "localSnapshot", "snapshot", "snapshot_name", "snapshotName") ??
      pick<string>(manifest, "snapshot_name", "snapshotName", "snapshot") ??
      null,
    resume_token: pick<string>(src, "resume_token", "resumeToken") ?? null,
    skip_intermediaries: Boolean(pick(src, "skip_intermediaries", "skipIntermediaries")),
    estimated_bytes: numOrNull(pick(src, "estimated_bytes", "estimatedBytes")),
    compatibility: compat,
    action_required_url: ACTION_URL_RE.test(actionUrl) ? actionUrl : null,
  };
}

export function normalizeTransferResult(
  raw: unknown,
  direction: "pull" | "push",
  remote: string,
  branch: string,
  dryRun = false
): TransferResult {
  const r = (raw ?? {}) as Record<string, unknown>;
  const planRaw = pick<Record<string, unknown>>(r, "plan");
  const plan = planRaw ? normalizeTransferPlan(planRaw, remote, branch) : null;
  const compat = normalizeCompatibility(pick(r, "compatibility")) ?? plan?.compatibility ?? null;
  const actionUrl = String(pick(r, "action_required_url", "actionRequiredUrl") ?? "").trim();
  return {
    direction,
    remote: String(pick(r, "remote") ?? plan?.remote ?? remote),
    branch: String(pick(r, "branch") ?? plan?.branch ?? branch),
    mode: String(pick(r, "mode") ?? plan?.mode ?? "incremental"),
    base_guid: pick<string>(r, "base_guid", "baseGuid") ?? plan?.base_guid ?? null,
    target_guid: pick<string>(r, "target_guid", "targetGuid") ?? plan?.target_guid ?? null,
    snapshot: pick<string>(r, "remote_snapshot", "remoteSnapshot", "local_snapshot", "localSnapshot", "snapshot") ?? plan?.target_snapshot ?? null,
    bytes_transferred: numOrNull(pick(r, "bytes_transferred", "bytesTransferred")),
    resumed: Boolean(pick(r, "resumed")),
    duration_ms: numOrNull(pick(r, "duration_ms", "durationMs")),
    dry_run: dryRun,
    plan,
    compatibility: compat,
    action_required_url: ACTION_URL_RE.test(actionUrl) ? actionUrl : (plan?.action_required_url ?? null),
  };
}

export function isPolicyCompatibilityIssue(issue: CompatibilityIssue): boolean {
  return /(?:^|[^a-z0-9])(mask|masked|masking|policy|pii)(?:$|[^a-z0-9])/i.test(`${issue.check} ${issue.message}`);
}

export function evaluateTransferOutcome(
  compat: CompatibilityReport | null,
  actionRequiredUrl?: string | null
): TransferOutcome | null {
  if (actionRequiredUrl) {
    return {
      code: EXIT_HUMAN_ACTION_REQUIRED,
      reason: "action_required",
      message: `transfer requires human approval: ${actionRequiredUrl}`,
      action_required_url: actionRequiredUrl,
    };
  }
  if (compat && !compat.compatible) {
    const policyFail = compat.issues.some(isPolicyCompatibilityIssue);
    const details = compat.issues.map((i) => i.message || i.check).filter(Boolean).join("; ");
    if (policyFail) {
      return {
        code: EXIT_POLICY_FAILED,
        reason: "policy_failed",
        message: `transfer rejected by policy${details ? `: ${details}` : ""}`,
      };
    }
    return {
      code: EXIT_VALIDATION_OR_COMPAT,
      reason: "incompatible",
      message: `transfer is incompatible${details ? `: ${details}` : ""}`,
    };
  }
  return null;
}

export function formatTransferPlan(direction: "pull" | "push", p: TransferPlan): string {
  const lines = [
    `${direction} plan ${p.remote}/${p.branch}: mode=${p.mode} (${p.compatibility.compatible ? "compatible" : "INCOMPATIBLE"})`,
  ];
  if (p.base_snapshot || p.base_guid) lines.push(`  base: ${p.base_snapshot ?? p.base_guid}`);
  if (p.target_snapshot || p.target_guid) lines.push(`  target: ${p.target_snapshot ?? p.target_guid}`);
  if (p.estimated_bytes !== null) lines.push(`  estimated bytes: ${p.estimated_bytes}`);
  for (const issue of p.compatibility.issues) {
    lines.push(`  [${issue.severity.toUpperCase()}] ${issue.check}: ${issue.message}`);
  }
  return lines.join("\n");
}

export function formatTransferResult(r: TransferResult): string {
  const lines = [
    `${r.direction}${r.dry_run ? " (dry-run)" : ""} ${r.remote}/${r.branch}: mode=${r.mode}`,
  ];
  if (r.snapshot) lines.push(`  snapshot: ${r.snapshot}`);
  if (r.bytes_transferred !== null) lines.push(`  bytes: ${r.bytes_transferred}`);
  if (r.duration_ms !== null) lines.push(`  duration: ${r.duration_ms} ms`);
  if (r.compatibility && !r.compatibility.compatible) {
    for (const issue of r.compatibility.issues) {
      lines.push(`  [${issue.severity.toUpperCase()}] ${issue.check}: ${issue.message}`);
    }
  }
  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Supabase stack (including zero-egress PII preview isolation)
// ---------------------------------------------------------------------------

export const SUPABASE_TIERS = ["db", "api", "full"] as const;
export type SupabaseTier = (typeof SUPABASE_TIERS)[number];

export interface SupabaseUpOptions {
  tier?: SupabaseTier;
  piiIsolated?: boolean;
  appContainerImage?: string;
}

export interface SupabaseStackResult {
  branch_id: string;
  tier: string | null;
  status: string | null;
  pii_isolated: boolean;
  app_container_image: string | null;
  app_url: string | null;
  network_name: string | null;
  egress_blocked: boolean | null;
  api_url: string | null;
  studio_url: string | null;
  mailpit_url: string | null;
  anon_key: string | null;
}

export function normalizeSupabaseStack(raw: unknown, branchId: string): SupabaseStackResult {
  const r = (raw ?? {}) as Record<string, unknown>;
  const urls = (pick<Record<string, unknown>>(r, "urls") ?? {}) as Record<string, unknown>;
  const egress = pick<boolean>(r, "egress_blocked", "egressBlocked", "network_isolated", "networkIsolated");
  return {
    branch_id: String(pick(r, "branch_id", "branchId") ?? branchId),
    tier: pick<string>(r, "tier", "profile") ?? null,
    status: pick<string>(r, "status", "state") ?? null,
    pii_isolated: Boolean(pick(r, "pii_isolated", "piiIsolated", "network_isolated", "networkIsolated")),
    app_container_image: pick<string>(r, "app_container_image", "appContainerImage") ?? null,
    app_url: pick<string>(r, "app_url", "appUrl") ?? pick<string>(urls, "app", "appUrl") ?? null,
    network_name: pick<string>(r, "network_name", "networkName", "internal_network", "internalNetwork") ?? null,
    egress_blocked: typeof egress === "boolean" ? egress : null,
    api_url: pick<string>(r, "api_url", "apiUrl") ?? pick<string>(urls, "api") ?? null,
    studio_url: pick<string>(r, "studio_url", "studioUrl") ?? pick<string>(urls, "studio") ?? null,
    mailpit_url: pick<string>(r, "mailpit_url", "mailpitUrl") ?? pick<string>(urls, "mailpitUi", "mailpit_ui") ?? null,
    anon_key: pick<string>(r, "anon_key", "anonKey") ?? null,
  };
}

export function formatSupabaseStack(s: SupabaseStackResult): string {
  const lines = [
    `Supabase stack ${s.branch_id}: tier=${s.tier ?? "-"} status=${s.status ?? "-"}${s.pii_isolated ? " [pii-isolated]" : ""}`,
  ];
  if (s.api_url) lines.push(`  api: ${s.api_url}`);
  if (s.app_url) lines.push(`  app: ${s.app_url}`);
  if (s.app_container_image) lines.push(`  app image: ${s.app_container_image}`);
  if (s.network_name) lines.push(`  network: ${s.network_name}${s.egress_blocked ? " (zero-egress)" : ""}`);
  if (s.studio_url) lines.push(`  studio: ${s.studio_url}`);
  if (s.mailpit_url) lines.push(`  mailpit: ${s.mailpit_url}`);
  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// The client
// ---------------------------------------------------------------------------

const enc = encodeURIComponent;

export class DblabV5Client {
  constructor(readonly transport: Transport) {}

  status(): Promise<Record<string, unknown>> {
    return this.transport.request<Record<string, unknown>>("get", "/status", undefined, { operation: "engine status" });
  }

  capabilities(): Promise<Record<string, unknown>> {
    return this.transport.request<Record<string, unknown>>("get", "/api/v5/capabilities", undefined, { operation: "engine capabilities" });
  }

  healthz(): Promise<Record<string, unknown>> {
    return this.transport.request<Record<string, unknown>>("get", "/healthz", undefined, { operation: "engine healthz" });
  }

  probeSource(url: string, password: string) {
    return this.transport.request<Record<string, unknown>>("post", "/admin/probe-source", { url, password }, { operation: "probe source", timeoutMs: 15_000 });
  }

  async cloneProtect(
    cloneId: string,
    opts: { protected: boolean; protectionDurationMinutes?: number }
  ): Promise<unknown> {
    const id = assertId("clone id", cloneId);
    const body: Record<string, unknown> = { protected: opts.protected };
    if (opts.protectionDurationMinutes !== undefined) body.protectionDurationMinutes = opts.protectionDurationMinutes;
    return this.transport.request("patch", `/clone/${enc(id)}`, body, { operation: "protect clone" });
  }

  async branchProtect(
    branchName: string,
    opts: { protected?: boolean; protectionDurationMinutes?: number; deleteAt?: string }
  ): Promise<unknown> {
    const name = assertId("branch", branchName);
    const body: Record<string, unknown> = {};
    if (opts.protected !== undefined) body.protected = opts.protected;
    if (opts.protectionDurationMinutes !== undefined) body.protectionDurationMinutes = opts.protectionDurationMinutes;
    if (opts.deleteAt !== undefined) body.deleteAt = opts.deleteAt;
    if (Object.keys(body).length === 0) {
      throw validationError("pass --protected/--unprotect or --delete-at", "empty_branch_update");
    }
    return this.transport.request("patch", `/branch/${enc(name)}`, body, { operation: "protect branch" });
  }

  async snapshotProtect(
    snapshotId: string,
    opts: { protected?: boolean; protectionDurationMinutes?: number; deleteAt?: string }
  ): Promise<unknown> {
    const id = assertSnapshotId(snapshotId);
    const body: Record<string, unknown> = {};
    if (opts.protected !== undefined) body.protected = opts.protected;
    if (opts.protectionDurationMinutes !== undefined) body.protectionDurationMinutes = opts.protectionDurationMinutes;
    if (opts.deleteAt !== undefined) body.deleteAt = opts.deleteAt;
    if (Object.keys(body).length === 0) {
      throw validationError("pass --protected/--unprotect or --delete-at", "empty_snapshot_update");
    }
    return this.transport.request("patch", `/snapshot/${id}`, body, { operation: "protect snapshot" });
  }

  async checkpointList(cloneId: string): Promise<Checkpoint[]> {
    const id = assertId("clone id", cloneId);
    const reply = await this.transport.request("get", `/clone/${enc(id)}/checkpoints`, undefined, { operation: "list checkpoints" });
    return asArray(reply, "checkpoints", "items").map((c) => normalizeCheckpoint(c, id));
  }

  async checkpointCreate(cloneId: string, name?: string): Promise<Checkpoint> {
    const id = assertId("clone id", cloneId);
    const cpName = name !== undefined && name.trim() !== "" ? assertId("checkpoint name", name) : defaultCheckpointName();
    const reply = await this.transport.request<Record<string, unknown>>("post", `/clone/${enc(id)}/checkpoint`, { name: cpName }, { operation: "create checkpoint", timeoutMs: 120_000 });
    return normalizeCheckpoint(reply ?? {}, id);
  }

  async checkpointRewind(cloneId: string, checkpoint: string): Promise<unknown> {
    const id = assertId("clone id", cloneId);
    const cp = assertId("checkpoint", checkpoint);
    return this.transport.request("post", `/clone/${enc(id)}/checkpoint/${enc(cp)}/rewind`, {}, { operation: "rewind to checkpoint", timeoutMs: 300_000 });
  }

  async checkpointDelete(cloneId: string, checkpoint: string): Promise<unknown> {
    const id = assertId("clone id", cloneId);
    const cp = assertId("checkpoint", checkpoint);
    return this.transport.request("delete", `/clone/${enc(id)}/checkpoint/${enc(cp)}`, undefined, { operation: "delete checkpoint" });
  }

  savepointList(cloneId: string): Promise<Checkpoint[]> {
    return this.checkpointList(cloneId);
  }

  savepointCreate(cloneId: string, name?: string): Promise<Checkpoint> {
    return this.checkpointCreate(cloneId, name);
  }

  savepointRewind(cloneId: string, savepoint: string): Promise<unknown> {
    return this.checkpointRewind(cloneId, savepoint);
  }

  savepointDelete(cloneId: string, savepoint: string): Promise<unknown> {
    return this.checkpointDelete(cloneId, savepoint);
  }

  async diff(source: string, target: string, includeData = false, opts: DiffRequestOptions = {}): Promise<DiffResult> {
    const body: Record<string, unknown> = { includeData };
    let sourceLabel = source;
    let targetLabel = target;

    if (opts.sourceBranch) {
      const sb = assertId("source branch", opts.sourceBranch);
      body.sourceBranch = sb;
      sourceLabel = sb;
    } else if (source.startsWith("branch:")) {
      const sb = assertId("source branch", source.slice("branch:".length));
      body.sourceBranch = sb;
      sourceLabel = sb;
    } else if (source.startsWith("clone:")) {
      const sc = assertId("source clone", source.slice("clone:".length));
      body.sourceCloneId = sc;
      sourceLabel = sc;
    } else {
      const sc = assertId("diff source", source);
      body.sourceCloneId = sc;
      sourceLabel = sc;
    }

    if (opts.checkpointName) {
      const cp = assertSnapshotId(opts.checkpointName);
      body.checkpointName = cp;
      targetLabel = cp;
      if (opts.targetBranch) body.targetBranch = assertId("target branch", opts.targetBranch);
    } else if (opts.targetBranch) {
      const tb = assertId("target branch", opts.targetBranch);
      body.targetBranch = tb;
      targetLabel = tb;
    } else if (target.startsWith("savepoint:")) {
      const cp = assertSnapshotId(target.slice("savepoint:".length));
      body.checkpointName = cp;
      targetLabel = cp;
    } else if (target.startsWith("checkpoint:")) {
      const cp = assertSnapshotId(target.slice("checkpoint:".length));
      body.checkpointName = cp;
      targetLabel = cp;
    } else if (target.startsWith("branch:")) {
      const tb = assertId("target branch", target.slice("branch:".length));
      body.targetBranch = tb;
      targetLabel = tb;
    } else if (target.startsWith("clone:")) {
      const tc = assertId("target clone", target.slice("clone:".length));
      body.targetCloneId = tc;
      targetLabel = tc;
    } else if (target.includes("@")) {
      const cp = assertSnapshotId(target);
      body.checkpointName = cp;
      targetLabel = cp;
    } else {
      const tc = assertId("diff target", target);
      body.targetCloneId = tc;
      targetLabel = tc;
    }

    if (opts.schemas && opts.schemas.length > 0) body.schemas = opts.schemas;
    if (opts.includePostgrest) body.includePostgREST = true;
    if (opts.postgrestSchemas && opts.postgrestSchemas.length > 0) body.postgrestSchemas = opts.postgrestSchemas;

    const reply = await this.transport.request("post", "/diff", body, { operation: "diff", timeoutMs: 600_000 });
    return normalizeDiff(reply, sourceLabel, targetLabel);
  }

  async verify(
    cloneId: string,
    sql: string,
    maxLockMs: number,
    opts: { allowRewrite?: boolean; resetAfter?: boolean } = {}
  ): Promise<VerifyResult> {
    const id = assertId("clone id", cloneId);
    if (!sql.trim()) throw validationError("the migration file is empty", "empty_sql");
    const body: Record<string, unknown> = { sql, max_access_exclusive_ms: maxLockMs };
    if (opts.allowRewrite) body.fail_on_rewrite = false;
    if (opts.resetAfter !== undefined) body.reset_after = opts.resetAfter;
    try {
      const reply = await this.transport.request("post", `/clone/${enc(id)}/verify-migration`, body, { operation: "verify migration", timeoutMs: 1_800_000 });
      const unwrapped =
        reply && typeof reply === "object" && !Array.isArray(reply) && "data" in (reply as Record<string, unknown>) &&
        typeof (reply as Record<string, unknown>).data === "object" && (reply as Record<string, unknown>).data !== null
          ? (reply as Record<string, unknown>).data
          : reply;
      return normalizeVerifyResult(unwrapped, id);
    } catch (err) {
      if (err instanceof EngineHttpError) {
        // 422 is the engine's CHECK_FAILED verdict. Only a direct engine returns its body;
        // the Cloud path keeps only the error text, so the verdict is "fail" with no details.
        if (err.status === 422) {
          const b = (err.body && typeof err.body === "object" ? err.body : {}) as Record<string, unknown>;
          const payload = (b.data && typeof b.data === "object" ? b.data : b) as Record<string, unknown>;
          return normalizeVerifyResult(
            "verdict" in payload || "succeeded" in payload
              ? payload
              : { verdict: "fail", summary: "the engine failed the migration check (HTTP 422); its reply has no details" },
            id
          );
        }
        if (err.status === 409) {
          throw new CliContractError(
            EXIT_FAILURE,
            `verify migration: another verification is already running on clone "${id}"; retry once it finishes`,
            { reason: "verify_in_progress" }
          );
        }
      }
      throw err;
    }
  }

  async verifyAnalyze(sql: string): Promise<unknown> {
    if (!sql.trim()) throw validationError("the migration SQL is empty", "empty_sql");
    return this.transport.request("post", "/verify-migration/analyze", { sql }, { operation: "analyze migration" });
  }

  async subcloneCreate(cloneId: string, body: Record<string, unknown> = {}): Promise<unknown> {
    const id = assertId("clone id", cloneId);
    return this.transport.request("post", `/clone/${enc(id)}/subclones`, body, { operation: "create subclone" });
  }

  async subcloneList(cloneId: string): Promise<unknown> {
    const id = assertId("clone id", cloneId);
    return this.transport.request("get", `/clone/${enc(id)}/subclones`, undefined, { operation: "list subclones" });
  }

  async subcloneReset(cloneId: string, db: string): Promise<unknown> {
    const id = assertId("clone id", cloneId);
    const dbName = assertId("subclone database", db);
    return this.transport.request("post", `/clone/${enc(id)}/subclones/${enc(dbName)}/reset`, {}, { operation: "reset subclone" });
  }

  async subcloneDelete(cloneId: string, db: string): Promise<unknown> {
    const id = assertId("clone id", cloneId);
    const dbName = assertId("subclone database", db);
    return this.transport.request("delete", `/clone/${enc(id)}/subclones/${enc(dbName)}`, undefined, { operation: "delete subclone" });
  }

  async joeSessions(): Promise<JoeSession[]> {
    const reply = await this.transport.request("get", "/joe/sessions", undefined, { operation: "list Joe sessions" });
    return asArray(reply, "sessions", "items").map(normalizeJoeSession);
  }

  async joeSessionGet(sessionId: string): Promise<JoeSession> {
    const id = assertId("session", sessionId);
    const reply = await this.transport.request("get", `/joe/sessions/${enc(id)}`, undefined, { operation: "get Joe session" });
    return normalizeJoeSession(reply);
  }

  async joeSessionCreate(opts: { name?: string; cloneId?: string; branch?: string; snapshotId?: string } = {}): Promise<JoeSession> {
    if (opts.cloneId && opts.snapshotId) {
      throw validationError("pass --clone or --snapshot, not both", "conflicting_session_source");
    }
    const body: Record<string, unknown> = {};
    if (opts.name !== undefined && opts.name.trim() !== "") body.name = opts.name.trim();
    if (opts.cloneId !== undefined && opts.cloneId.trim() !== "") body.clone_id = assertId("clone id", opts.cloneId);
    if (opts.branch !== undefined && opts.branch.trim() !== "") body.branch = assertId("branch", opts.branch);
    if (opts.snapshotId !== undefined && opts.snapshotId.trim() !== "") body.snapshot_id = assertSnapshotId(opts.snapshotId);
    const reply = await this.transport.request("post", "/joe/sessions", body, {
      operation: "create Joe session",
      timeoutMs: 600_000,
    });
    return normalizeJoeSession(reply);
  }

  async joeSessionUpdate(
    sessionId: string,
    opts: { name?: string; cloneId?: string; branch?: string }
  ): Promise<JoeSession> {
    const id = assertId("session", sessionId);
    const body: Record<string, unknown> = {};
    if (opts.name !== undefined && opts.name.trim() !== "") body.name = opts.name.trim();
    if (opts.cloneId !== undefined && opts.cloneId.trim() !== "") body.clone_id = assertId("clone id", opts.cloneId);
    if (opts.branch !== undefined && opts.branch.trim() !== "") body.branch = assertId("branch", opts.branch);
    if (Object.keys(body).length === 0) {
      throw validationError("pass at least one of --branch, --clone, or --name", "empty_session_update");
    }
    const reply = await this.transport.request("patch", `/joe/sessions/${enc(id)}`, body, {
      operation: "update Joe session",
      timeoutMs: 600_000,
    });
    return normalizeJoeSession(reply);
  }

  async joeSessionDelete(sessionId: string): Promise<{ session_id: string; deleted: boolean }> {
    const id = assertId("session", sessionId);
    await this.transport.request("delete", `/joe/sessions/${enc(id)}`, undefined, {
      operation: "delete Joe session",
      timeoutMs: 120_000,
    });
    return { session_id: id, deleted: true };
  }

  async joeHistory(sessionId: string, limit?: number): Promise<JoeHistoryItem[]> {
    const id = assertId("session", sessionId);
    const qs = new URLSearchParams({ session_id: id });
    if (limit !== undefined) qs.set("limit", String(limit));
    const reply = await this.transport.request("get", `/joe/history?${qs.toString()}`, undefined, { operation: "Joe history" });
    return asArray(reply, "entries", "history", "commands", "items").map((h) => ({
      command_id: String(pick(h, "command_id", "commandId", "id") ?? ""),
      command: String(pick(h, "command") ?? ""),
      query: String(pick(h, "query", "sql", "arg") ?? ""),
      status: pick<string>(h, "status") ?? null,
      created_at: pick<string>(h, "executed_at", "executedAt", "created_at", "createdAt") ?? null,
      duration_ms: (() => { const v = pick(h, "duration_ms", "durationMs"); return v === undefined ? null : Number(v); })(),
    }));
  }

  async joeReset(sessionId: string): Promise<unknown> {
    const id = assertId("session", sessionId);
    return this.transport.request("post", "/joe/reset", { session_id: id }, { operation: "Joe reset", timeoutMs: 300_000 });
  }

  async joeFormat(plan: unknown): Promise<unknown> {
    return this.transport.request("post", "/joe/format", { plan }, { operation: "Joe format" });
  }

  async joeCommand(command: JoeV5Command, query: string, opts: { sessionId?: string; cloneId?: string; passes?: number } = {}): Promise<JoeV5Reply> {
    if (!JOE_V5_COMMANDS.includes(command)) throw validationError(`unknown Joe command ${command}`, "invalid_command");
    if (!query.trim()) throw validationError("the query is empty", "empty_sql");
    const body: Record<string, unknown> = { query };
    if (opts.sessionId) body.session_id = assertId("session", opts.sessionId);
    if (opts.cloneId) body.clone_id = assertId("clone id", opts.cloneId);
    if (opts.passes !== undefined) {
      if (command === "exec") throw validationError("--passes applies to plan/explain, not exec (exec runs once)", "invalid_passes");
      body.passes = opts.passes;
    }
    const reply = await this.transport.request("post", `/joe/${command}`, body, { operation: `Joe ${command}`, timeoutMs: 1_800_000 });
    return normalizeJoeReply(reply);
  }

  async pullRemotesList(): Promise<unknown> {
    return this.transport.request("get", "/pull/remotes", undefined, { operation: "list pull remotes" });
  }

  async pullRemoteAdd(opts: { name: string; url: string; tokenEnv?: string }): Promise<unknown> {
    const name = assertId("remote", opts.name);
    const url = normalizeEngineUrl(opts.url);
    const body: Record<string, unknown> = { name, url };
    if (opts.tokenEnv !== undefined && opts.tokenEnv.trim() !== "") {
      const envName = opts.tokenEnv.trim();
      if (!/^[A-Z_][A-Z0-9_]*$/.test(envName)) {
        throw validationError(`invalid --token-env "${envName}": expected an environment variable name`, "invalid_token_env");
      }
      body.token_env = envName;
    }
    return this.transport.request("post", "/pull/remotes", body, { operation: "add pull remote" });
  }

  async pullRemoteRemove(name: string): Promise<unknown> {
    const n = assertId("remote", name);
    return this.transport.request("delete", `/pull/remotes/${enc(n)}`, undefined, { operation: "remove pull remote" });
  }

  async pullManifest(branch: string): Promise<unknown> {
    const b = assertId("branch", branch);
    return this.transport.request("get", `/pull/manifest/${enc(b)}`, undefined, { operation: "pull manifest" });
  }

  async pullSync(opts: PullRequestOptions): Promise<TransferResult> {
    const remote = assertId("remote", opts.remote);
    const branch = assertId("branch", opts.branch);
    const body: Record<string, unknown> = { remote, branch };
    if (opts.targetDataset !== undefined) body.target_dataset = assertDatasetName(opts.targetDataset);
    if (opts.snapshot !== undefined && opts.snapshot.trim() !== "") {
      body.snapshot = assertSnapshotId(opts.snapshot);
    }
    if (opts.requireMasked) body.require_masked = true;
    if (opts.resume) body.resume = true;
    if (opts.force) body.force = true;
    if (opts.skipIntermediaries) body.skip_intermediaries = true;
    if (opts.dryRun) body.dry_run = true;
    const timeoutMs = opts.timeoutMs !== undefined ? opts.timeoutMs : (opts.dryRun ? 60_000 : 0);
    const reply = await this.transport.request("post", "/pull/sync", body, {
      operation: opts.dryRun ? "pull plan" : "pull sync",
      timeoutMs,
    });
    return normalizeTransferResult(reply, "pull", remote, branch, !!opts.dryRun);
  }

  async pushPlan(opts: PushRequestOptions): Promise<TransferPlan> {
    const remote = assertId("remote", opts.remote);
    const branch = assertId("branch", opts.branch);
    const body: Record<string, unknown> = { remote, branch, dry_run: true };
    if (opts.targetDataset !== undefined) body.target_dataset = assertDatasetName(opts.targetDataset);
    if (opts.snapshot !== undefined) body.snapshot = assertSnapshotId(opts.snapshot);
    if (opts.baseGuid !== undefined) body.base_guid = assertGuid(opts.baseGuid);
    if (opts.resumeToken !== undefined && opts.resumeToken.trim() !== "") body.resume_token = opts.resumeToken.trim();
    if (opts.requireMasked) body.require_masked = true;
    if (opts.force) body.force = true;
    if (opts.skipIntermediaries) body.skip_intermediaries = true;
    const reply = await this.transport.request("post", "/pull/push", body, {
      operation: "push plan",
      timeoutMs: opts.timeoutMs ?? 60_000,
    });
    return normalizeTransferPlan(reply, remote, branch);
  }

  async pushReceive(opts: PushRequestOptions): Promise<TransferResult> {
    const remote = assertId("remote", opts.remote);
    const branch = assertId("branch", opts.branch);
    const body: Record<string, unknown> = { remote, branch, dry_run: false };
    if (opts.targetDataset !== undefined) body.target_dataset = assertDatasetName(opts.targetDataset);
    if (opts.snapshot !== undefined) body.snapshot = assertSnapshotId(opts.snapshot);
    if (opts.baseGuid !== undefined) body.base_guid = assertGuid(opts.baseGuid);
    if (opts.resumeToken !== undefined && opts.resumeToken.trim() !== "") body.resume_token = opts.resumeToken.trim();
    if (opts.requireMasked) body.require_masked = true;
    if (opts.force) body.force = true;
    if (opts.skipIntermediaries) body.skip_intermediaries = true;
    const timeoutMs = opts.timeoutMs !== undefined ? opts.timeoutMs : 0;
    const reply = await this.transport.request("post", "/pull/push", body, {
      operation: "push",
      timeoutMs,
    });
    return normalizeTransferResult(reply, "push", remote, branch, false);
  }

  async supabaseUp(branchId: string, opts: SupabaseUpOptions = {}): Promise<SupabaseStackResult> {
    const id = assertId("branch id", branchId);
    const tier = (opts.tier ?? "api").trim().toLowerCase() as SupabaseTier;
    if (!(SUPABASE_TIERS as readonly string[]).includes(tier)) {
      throw validationError(`--tier must be one of: ${SUPABASE_TIERS.join(", ")}`, "invalid_tier");
    }
    const body: Record<string, unknown> = { profile: tier };
    if (opts.piiIsolated) {
      body.piiIsolated = true;
      body.networkIsolation = "pii_isolated";
    }
    if (opts.appContainerImage !== undefined) {
      body.appContainerImage = assertAppImage(opts.appContainerImage);
    }
    const reply = await this.transport.request("post", `/supabase/branch/${enc(id)}/stack`, body, {
      operation: "supabase up",
      timeoutMs: 300_000,
    });
    return normalizeSupabaseStack(reply, id);
  }

  async supabaseStatus(branchId: string): Promise<SupabaseStackResult> {
    const id = assertId("branch id", branchId);
    const reply = await this.transport.request("get", `/supabase/branch/${enc(id)}/stack`, undefined, {
      operation: "supabase status",
    });
    return normalizeSupabaseStack(reply, id);
  }

  async supabaseDown(branchId: string): Promise<unknown> {
    const id = assertId("branch id", branchId);
    return this.transport.request("delete", `/supabase/branch/${enc(id)}/stack`, undefined, {
      operation: "supabase down",
    });
  }

  async supabaseAuthAs(
    branchId: string,
    opts: { userId?: string; email?: string; role?: string; ttlSeconds?: number; claims?: Record<string, unknown> }
  ): Promise<unknown> {
    const id = assertId("branch id", branchId);
    if (!opts.userId?.trim() && !opts.email?.trim()) {
      throw validationError("pass --user-id or --email", "missing_identity");
    }
    const body: Record<string, unknown> = {};
    if (opts.userId?.trim()) body.userId = opts.userId.trim();
    if (opts.email?.trim()) body.email = opts.email.trim();
    if (opts.role?.trim()) body.role = opts.role.trim();
    if (opts.ttlSeconds !== undefined) body.ttlSeconds = opts.ttlSeconds;
    if (opts.claims) {
      const appMeta = opts.claims.app_metadata ?? opts.claims.appMetadata;
      const userMeta = opts.claims.user_metadata ?? opts.claims.userMetadata;
      if (appMeta && typeof appMeta === "object" && !Array.isArray(appMeta)) {
        body.appMetadata = appMeta;
      } else if (!userMeta) {
        body.appMetadata = opts.claims;
      }
      if (userMeta && typeof userMeta === "object" && !Array.isArray(userMeta)) {
        body.userMetadata = userMeta;
      }
    }
    return this.transport.request("post", `/supabase/branch/${enc(id)}/auth-as`, body, {
      operation: "supabase auth-as",
    });
  }

  async supabaseInbox(branchId: string, opts: { limit?: number; latest?: boolean } = {}): Promise<unknown> {
    const id = assertId("branch id", branchId);
    const qs = new URLSearchParams();
    if (opts.limit !== undefined) qs.set("limit", String(opts.limit));
    if (opts.latest) qs.set("latest", "true");
    const q = qs.toString();
    return this.transport.request("get", `/supabase/branch/${enc(id)}/inbox${q ? `?${q}` : ""}`, undefined, {
      operation: "supabase inbox",
    });
  }

  async maskingValidate(opts: { configYaml?: string; config?: Record<string, unknown>; schema?: Record<string, unknown> }): Promise<unknown> {
    if (!opts.configYaml?.trim() && !opts.config) {
      throw validationError("pass a masking config (YAML or JSON)", "missing_masking_config");
    }
    const body: Record<string, unknown> = {};
    if (opts.configYaml?.trim()) body.config_yaml = opts.configYaml;
    if (opts.config) body.config = opts.config;
    if (opts.schema) body.schema = opts.schema;
    return this.transport.request("post", "/masking/validate", body, { operation: "masking validate" });
  }

  async maskingDiscover(opts: { schema: Record<string, unknown>; baseConfigYaml?: string; baseConfig?: Record<string, unknown> }): Promise<unknown> {
    if (!opts.schema || typeof opts.schema !== "object") {
      throw validationError("schema JSON object is required", "missing_schema");
    }
    const body: Record<string, unknown> = { schema: opts.schema };
    if (opts.baseConfigYaml?.trim()) body.base_config_yaml = opts.baseConfigYaml;
    if (opts.baseConfig) body.base_config = opts.baseConfig;
    return this.transport.request("post", "/masking/discover", body, { operation: "masking discover" });
  }

  async maskingSubsetPlan(opts: {
    schema: Record<string, unknown>;
    configYaml?: string;
    config?: Record<string, unknown>;
    subsetting?: Record<string, unknown>;
  }): Promise<unknown> {
    if (!opts.schema || typeof opts.schema !== "object") {
      throw validationError("schema JSON object is required", "missing_schema");
    }
    if (!opts.configYaml?.trim() && !opts.config && !opts.subsetting) {
      throw validationError("pass a masking config or subsetting config", "missing_masking_config");
    }
    const body: Record<string, unknown> = { schema: opts.schema };
    if (opts.configYaml?.trim()) body.config_yaml = opts.configYaml;
    if (opts.config) body.config = opts.config;
    if (opts.subsetting) body.subsetting = opts.subsetting;
    return this.transport.request("post", "/masking/subset-plan", body, { operation: "masking subset-plan" });
  }

  async governancePolicyGet(): Promise<unknown> {
    return this.transport.request("get", "/governance/policy", undefined, { operation: "get governance policy" });
  }

  async governancePolicySet(policy: Record<string, unknown>): Promise<unknown> {
    if (!policy || typeof policy !== "object" || Array.isArray(policy)) {
      throw validationError("governance policy must be a JSON object", "invalid_policy");
    }
    return this.transport.request("put", "/governance/policy", policy, { operation: "set governance policy" });
  }

  async governanceProvenance(id: string): Promise<unknown> {
    const clean = assertSnapshotId(id);
    return this.transport.request("get", `/governance/provenance/${clean}`, undefined, { operation: "get provenance" });
  }

  async governanceEvaluate(req: {
    action: "clone" | "pull";
    snapshotId?: string;
    user?: string;
    agent?: string;
    requestedStorageBytes?: number;
  }): Promise<unknown> {
    const act = req.action?.trim().toLowerCase();
    if (act !== "clone" && act !== "pull") {
      throw validationError("action must be clone or pull", "invalid_action");
    }
    const body: Record<string, unknown> = { action: act };
    if (req.snapshotId?.trim()) body.snapshotId = assertSnapshotId(req.snapshotId.trim());
    if (req.user?.trim()) body.user = req.user.trim();
    if (req.agent?.trim()) body.agent = req.agent.trim();
    if (req.requestedStorageBytes !== undefined) body.requestedStorageBytes = req.requestedStorageBytes;
    return this.transport.request("post", "/governance/evaluate", body, { operation: "evaluate governance policy" });
  }

  async pullAbortReceive(targetDataset?: string): Promise<AbortReceiveResult> {
    const body: Record<string, unknown> = {};
    if (targetDataset !== undefined && targetDataset.trim() !== "") {
      body.target_dataset = assertDatasetName(targetDataset);
    }
    try {
      const reply = await this.transport.request("post", "/pull/abort-receive", body, {
        operation: "abort receive",
        timeoutMs: 60_000,
      });
      return normalizeAbortReceive(reply);
    } catch (err) {
      if (err instanceof EngineHttpError && err.status === 423) {
        throw new CliContractError(
          EXIT_FAILURE,
          `abort receive: a transfer is currently holding the target dataset (HTTP 423): ${err.message}`,
          { reason: "receive_in_progress" }
        );
      }
      throw err;
    }
  }

  async cdcStatus(): Promise<CdcStatusResult> {
    const reply = await this.transport.request("get", "/cdc/status", undefined, {
      operation: "CDC status",
    });
    return normalizeCdcStatus(reply);
  }

  async cdcCheck(opts: CdcStartOptions): Promise<CdcPreflightReport> {
    const body = buildCdcStartBody(opts, { forbidSecretsInPayload: this.transport.kind === "cloud" });
    const reply = await this.transport.request("post", "/cdc/check", body, {
      operation: "CDC preflight check",
      timeoutMs: 120_000,
    });
    return normalizeCdcPreflight(reply);
  }

  async cdcStart(opts: CdcStartOptions): Promise<CdcStatusResult> {
    const body = buildCdcStartBody(opts, { forbidSecretsInPayload: this.transport.kind === "cloud" });
    const reply = await this.transport.request("post", "/cdc/start", body, {
      operation: "start CDC",
      timeoutMs: 120_000,
    });
    return normalizeCdcStatus(reply);
  }

  async cdcStop(opts: CdcStopOptions = {}): Promise<CdcStatusResult> {
    const body: Record<string, unknown> = {};
    if (opts.dropSlot) body.drop_slot = true;
    if (opts.dropPublication) body.drop_publication = true;
    if (opts.uninstallDdlTrigger) body.uninstall_ddl_trigger = true;
    const reply = await this.transport.request("post", "/cdc/stop", body, {
      operation: "stop CDC",
      timeoutMs: 120_000,
    });
    return normalizeCdcStatus(reply);
  }

  async cdcApproveColumn(
    table: string,
    column: string,
    opts: { rule?: string; resume?: boolean; allowUnmasked?: boolean } = {}
  ): Promise<CdcStatusResult> {
    const t = table.trim();
    const c = column.trim();
    if (!t) throw validationError("table name is required", "invalid_table");
    if (!c) throw validationError("column name is required", "invalid_column");
    const body: Record<string, unknown> = { table: t, column: c };
    if (opts.rule?.trim()) body.rule = opts.rule.trim();
    if (opts.resume !== undefined) body.resume = opts.resume;
    if (opts.allowUnmasked !== undefined) body.allow_unmasked = opts.allowUnmasked;
    const reply = await this.transport.request(
      "post",
      "/cdc/approve-column",
      body,
      { operation: "approve CDC column", timeoutMs: 60_000 }
    );
    return normalizeCdcStatus(reply);
  }
}

// ---------------------------------------------------------------------------
// Logical CDC & ZFS abort-receive
// ---------------------------------------------------------------------------

const CDC_SOURCE_ENV_RE = /^DBLAB_CDC_SOURCE_[A-Z0-9_]+$/;
const CDC_TARGET_ENV_RE = /^DBLAB_CDC_TARGET_[A-Z0-9_]+$/;

export const CDC_DDL_MODES = ["event_trigger", "catalog_diff"] as const;
export type CdcDdlMode = (typeof CDC_DDL_MODES)[number];

export interface CdcStartOptions {
  sourceDsn: string;
  targetDsn: string;
  sourcePasswordEnv?: string;
  targetPasswordEnv?: string;
  sourceSslPasswordEnv?: string;
  targetSslPasswordEnv?: string;
  slotName?: string;
  publicationName?: string;
  createPublication?: boolean;
  createSlot?: boolean;
  temporarySlot?: boolean;
  forceResync?: boolean;
  installDdlTrigger?: boolean;
  runInitialCopy?: boolean;
  startLsn?: string;
  ddlCaptureMode?: CdcDdlMode;
  slotPollSeconds?: number;
  catalogPollSeconds?: number;
  warnLagPercent?: number;
  pauseLagPercent?: number;
  maxLagBytes?: number;
  maskingConfigYaml?: string;
  maskingConfig?: Record<string, unknown>;
  maskingSalt?: string;
  pool?: string;
}

export interface CdcStopOptions {
  dropSlot?: boolean;
  dropPublication?: boolean;
  uninstallDdlTrigger?: boolean;
}

export interface CdcPreflightCheck {
  name: string;
  status: "pass" | "warn" | "fail";
  detail: string;
}

export interface CdcPreflightReport {
  ok: boolean;
  system_id: string | null;
  timeline: number | null;
  checks: CdcPreflightCheck[];
  checked_at_utc: string | null;
}

export interface CdcStatusResult {
  running: boolean;
  state: string;
  slot_name: string | null;
  publication: string | null;
  restart_lsn: string | null;
  applied_lsn: string | null;
  slot_lost: boolean;
  lag_bytes: number;
  max_slot_wal_keep_bytes: number;
  lag_percent: number;
  paused: boolean;
  pause_reason: string | null;
  ddl_capture_mode: string | null;
  initial_copy_completed: boolean;
  initial_rows_applied: number;
  events_applied: number;
  rows_not_found: number;
  ddl_events_seen: number;
  held_promotion: boolean;
  hold_reasons: string[];
  pending_resync_tables: string[];
  alerts: string[];
  last_error: string | null;
  provenance: Record<string, unknown> | null;
}

export interface AbortReceiveResult {
  aborted: boolean;
  target_dataset: string | null;
}

function unwrapEnvelope(raw: unknown): Record<string, unknown> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const r = raw as Record<string, unknown>;
  if ("data" in r && r.data && typeof r.data === "object" && !Array.isArray(r.data) && ("ok" in r || "exitCode" in r)) {
    return r.data as Record<string, unknown>;
  }
  return r;
}

function assertCdcEnvVar(flag: string, value: string, re: RegExp, patternDesc: string): string {
  const v = value.trim();
  if (!re.test(v)) {
    throw validationError(`${flag} must match ${patternDesc} (pass an engine env var name, not a secret value)`, "invalid_cdc_env_var");
  }
  return v;
}

function dsnCarriesEmbeddedSecret(dsn: string): boolean {
  const trimmed = dsn.trim();
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(trimmed)) {
    try {
      const u = new URL(trimmed);
      if (u.password) return true;
      if (u.searchParams.has("password") || u.searchParams.has("sslpassword")) return true;
    } catch {
      // fall through to keyword check
    }
  }
  return /(?:^|\s)(?:password|sslpassword)\s*=/i.test(trimmed);
}

function stripTerminalControls(s: string): string {
  return s.replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "");
}

export function buildCdcStartBody(opts: CdcStartOptions, policy: { forbidSecretsInPayload?: boolean } = {}): Record<string, unknown> {
  const sourceDsn = opts.sourceDsn?.trim();
  const targetDsn = opts.targetDsn?.trim();
  if (!sourceDsn) throw validationError("source_dsn is required", "missing_source_dsn");
  if (!targetDsn) throw validationError("target_dsn is required", "missing_target_dsn");
  if (policy.forbidSecretsInPayload) {
    if (dsnCarriesEmbeddedSecret(sourceDsn)) {
      throw validationError(
        "source_dsn must not embed a password on the Cloud route; pass --source-password-env (DBLAB_CDC_SOURCE_*)",
        "secret_in_cloud_payload"
      );
    }
    if (dsnCarriesEmbeddedSecret(targetDsn)) {
      throw validationError(
        "target_dsn must not embed a password on the Cloud route; pass --target-password-env (DBLAB_CDC_TARGET_*)",
        "secret_in_cloud_payload"
      );
    }
    if (opts.maskingSalt && opts.maskingSalt.trim() !== "") {
      throw validationError(
        "masking_salt is refused on the Cloud route; configure salt_env in the masking YAML instead",
        "secret_in_cloud_payload"
      );
    }
  }
  const body: Record<string, unknown> = {
    source_dsn: sourceDsn,
    target_dsn: targetDsn,
  };
  if (opts.sourcePasswordEnv !== undefined && opts.sourcePasswordEnv.trim() !== "") {
    body.source_password_env = assertCdcEnvVar("source_password_env", opts.sourcePasswordEnv, CDC_SOURCE_ENV_RE, "^DBLAB_CDC_SOURCE_[A-Z0-9_]+$");
  }
  if (opts.targetPasswordEnv !== undefined && opts.targetPasswordEnv.trim() !== "") {
    body.target_password_env = assertCdcEnvVar("target_password_env", opts.targetPasswordEnv, CDC_TARGET_ENV_RE, "^DBLAB_CDC_TARGET_[A-Z0-9_]+$");
  }
  if (opts.sourceSslPasswordEnv !== undefined && opts.sourceSslPasswordEnv.trim() !== "") {
    body.source_sslpassword_env = assertCdcEnvVar("source_sslpassword_env", opts.sourceSslPasswordEnv, CDC_SOURCE_ENV_RE, "^DBLAB_CDC_SOURCE_[A-Z0-9_]+$");
  }
  if (opts.targetSslPasswordEnv !== undefined && opts.targetSslPasswordEnv.trim() !== "") {
    body.target_sslpassword_env = assertCdcEnvVar("target_sslpassword_env", opts.targetSslPasswordEnv, CDC_TARGET_ENV_RE, "^DBLAB_CDC_TARGET_[A-Z0-9_]+$");
  }
  if (opts.slotName) body.slot_name = opts.slotName.trim();
  if (opts.publicationName) body.publication_name = opts.publicationName.trim();
  if (opts.createPublication) body.create_publication = true;
  if (opts.createSlot) body.create_slot = true;
  if (opts.temporarySlot) body.temporary_slot = true;
  if (opts.forceResync) body.force_resync = true;
  if (opts.installDdlTrigger) body.install_ddl_trigger = true;
  if (opts.runInitialCopy) body.run_initial_copy = true;
  if (opts.startLsn) body.start_lsn = opts.startLsn.trim();
  if (opts.ddlCaptureMode) {
    if (!(CDC_DDL_MODES as readonly string[]).includes(opts.ddlCaptureMode)) {
      throw validationError(`ddl_capture_mode must be one of: ${CDC_DDL_MODES.join(", ")}`, "invalid_ddl_mode");
    }
    body.ddl_capture_mode = opts.ddlCaptureMode;
  }
  if (opts.slotPollSeconds !== undefined) body.slot_poll_seconds = opts.slotPollSeconds;
  if (opts.catalogPollSeconds !== undefined) body.catalog_poll_seconds = opts.catalogPollSeconds;
  if (opts.warnLagPercent !== undefined) body.warn_lag_percent = opts.warnLagPercent;
  if (opts.pauseLagPercent !== undefined) body.pause_lag_percent = opts.pauseLagPercent;
  if (opts.maxLagBytes !== undefined) body.max_lag_bytes = opts.maxLagBytes;
  if (opts.maskingConfigYaml) body.masking_config_yaml = opts.maskingConfigYaml;
  if (opts.maskingConfig) body.masking_config = opts.maskingConfig;
  if (opts.maskingSalt) body.masking_salt = opts.maskingSalt;
  if (opts.pool) body.pool = opts.pool.trim();
  return body;
}

export function normalizeCdcPreflight(raw: unknown): CdcPreflightReport {
  const r = unwrapEnvelope(raw);
  const checks: CdcPreflightCheck[] = asArray(r, "checks").map((c) => {
    const rawStatus = String(pick(c, "status") ?? "fail").toLowerCase();
    const status: "pass" | "warn" | "fail" =
      rawStatus === "pass" || rawStatus === "warn" || rawStatus === "fail" ? rawStatus : "fail";
    return {
      name: String(pick(c, "name") ?? ""),
      status,
      detail: String(pick(c, "detail") ?? ""),
    };
  });
  const okRaw = pick<boolean>(r, "ok");
  return {
    ok: typeof okRaw === "boolean" ? okRaw : checks.every((c) => c.status !== "fail"),
    system_id: pick<string>(r, "system_id", "systemId") ?? null,
    timeline: numOrNull(pick(r, "timeline")),
    checks,
    checked_at_utc: pick<string>(r, "checked_at_utc", "checkedAtUtc") ?? null,
  };
}

export function formatCdcPreflight(rep: CdcPreflightReport): string {
  const head = [
    `CDC preflight: ${rep.ok ? "OK" : "FAILED"}`,
    rep.system_id ? `system_id=${rep.system_id}` : null,
    rep.timeline !== null ? `timeline=${rep.timeline}` : null,
  ]
    .filter(Boolean)
    .join(" · ");
  const lines = [head];
  for (const c of rep.checks) {
    lines.push(`  [${c.status.toUpperCase()}] ${c.name}: ${c.detail}`);
  }
  return lines.join("\n");
}

export function normalizeCdcStatus(raw: unknown): CdcStatusResult {
  const r = unwrapEnvelope(raw);
  const strList = (k1: string, k2?: string): string[] => {
    const v = k2 ? pick<unknown>(r, k1, k2) : pick<unknown>(r, k1);
    return Array.isArray(v) ? v.map(String) : [];
  };
  return {
    running: Boolean(pick(r, "running")),
    state: String(pick(r, "state") ?? "unknown"),
    slot_name: pick<string>(r, "slot_name", "slotName") ?? null,
    publication: pick<string>(r, "publication") ?? null,
    restart_lsn: pick<string>(r, "restart_lsn", "restartLsn") ?? null,
    applied_lsn: pick<string>(r, "applied_lsn", "appliedLsn") ?? null,
    slot_lost: Boolean(pick(r, "slot_lost", "slotLost")),
    lag_bytes: Number(pick(r, "lag_bytes", "lagBytes") ?? 0),
    max_slot_wal_keep_bytes: Number(pick(r, "max_slot_wal_keep_bytes", "maxSlotWalKeepBytes") ?? 0),
    lag_percent: Number(pick(r, "lag_percent", "lagPercent") ?? 0),
    paused: Boolean(pick(r, "paused")),
    pause_reason: pick<string>(r, "pause_reason", "pauseReason") ?? null,
    ddl_capture_mode: pick<string>(r, "ddl_capture_mode", "ddlCaptureMode") ?? null,
    initial_copy_completed: Boolean(pick(r, "initial_copy_completed", "initialCopyCompleted")),
    initial_rows_applied: Number(pick(r, "initial_rows_applied", "initialRowsApplied") ?? 0),
    events_applied: Number(pick(r, "events_applied", "eventsApplied") ?? 0),
    rows_not_found: Number(pick(r, "rows_not_found", "rowsNotFound") ?? 0),
    ddl_events_seen: Number(pick(r, "ddl_events_seen", "ddlEventsSeen") ?? 0),
    held_promotion: Boolean(pick(r, "held_promotion", "heldPromotion")),
    hold_reasons: strList("hold_reasons", "holdReasons"),
    pending_resync_tables: strList("pending_resync_tables", "pendingResyncTables"),
    alerts: strList("alerts"),
    last_error: pick<string>(r, "last_error", "lastError") ?? null,
    provenance: (pick<Record<string, unknown>>(r, "provenance") ?? null),
  };
}

export function formatCdcStatus(s: CdcStatusResult): string {
  const flags = [s.held_promotion ? "[HELD]" : "", s.paused ? "[PAUSED]" : ""].filter(Boolean).join(" ");
  const lines = [
    `CDC state=${stripTerminalControls(s.state)} running=${s.running ? "yes" : "no"}${flags ? ` ${flags}` : ""}`,
  ];
  if (s.pause_reason) {
    lines.push(`  pause reason: ${stripTerminalControls(s.pause_reason)}`);
  }
  if (s.slot_name || s.publication) {
    lines.push(`  slot=${stripTerminalControls(s.slot_name ?? "-")} publication=${stripTerminalControls(s.publication ?? "-")} ddl_mode=${stripTerminalControls(s.ddl_capture_mode ?? "-")}`);
  }
  lines.push(
    `  lsn applied=${stripTerminalControls(s.applied_lsn ?? "-")} restart=${stripTerminalControls(s.restart_lsn ?? "-")} lag=${s.lag_bytes} B (${s.lag_percent.toFixed(1)}%)`
  );
  lines.push(
    `  initial_copy=${s.initial_copy_completed ? "done" : "pending"} (${s.initial_rows_applied} rows) events=${s.events_applied} ddl=${s.ddl_events_seen}`
  );
  if (s.hold_reasons.length > 0) {
    lines.push("  hold reasons:", ...s.hold_reasons.map((h) => `    - ${stripTerminalControls(h)}`));
  }
  if (s.pending_resync_tables.length > 0) {
    lines.push(`  pending resync tables: ${s.pending_resync_tables.map(stripTerminalControls).join(", ")}`);
  }
  if (s.alerts.length > 0) {
    lines.push("  alerts:", ...s.alerts.map((a) => `    - ${stripTerminalControls(a)}`));
  }
  if (s.last_error) {
    lines.push(`  last error: ${stripTerminalControls(s.last_error)}`);
  }
  return lines.join("\n");
}

export function normalizeAbortReceive(raw: unknown): AbortReceiveResult {
  const r = unwrapEnvelope(raw);
  return {
    aborted: Boolean(pick(r, "aborted")),
    target_dataset: pick<string>(r, "target_dataset", "targetDataset") ?? null,
  };
}

export function formatAbortReceive(r: AbortReceiveResult): string {
  return r.aborted
    ? `aborted partial ZFS receive on ${r.target_dataset ?? "default target dataset"}`
    : `no partial ZFS receive state on ${r.target_dataset ?? "default target dataset"}`;
}

export function formatTable(header: string[], rows: string[][]): string {
  const widths = header.map((h, i) => Math.max(h.length, ...rows.map((r) => (r[i] ?? "").length)));
  const pad = (cells: string[]) => cells.map((c, i) => (i === cells.length - 1 ? c : (c ?? "").padEnd(widths[i]))).join("  ").trimEnd();
  return [pad(header), ...rows.map(pad)].join("\n");
}
