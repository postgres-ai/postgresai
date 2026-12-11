/**
 * DBLab + Joe MCP surface (DBLab 5 · E3).
 *
 * 18 tools. Each one is a noun with an `action`, so an agent picks
 * the tool by what it touches (branch, clone, checkpoint, ...) and the verb by
 * `action`. Replies are compact JSON (no indentation, no nulls): `{"ok":true,...}`
 * or `{"ok":false,"error":...,"hint":...}` with `isError`.
 *
 * Every side effect goes through an injectable {@link DblabMcpBackend}. The
 * default one ({@link createPlatformBackend}) proxies the Platform DBLab API
 * (./dblab), Joe (./joe) and the deploy rpcs (./deploy), and connects to a
 * clone DSN with `pg` for the passes that need one session (RLS claims,
 * optimization loops). With DBLAB_ENGINE_URL, {@link createDirectEngineBackend}
 * talks to a DBLab 5 engine directly (Verification-Token, no Cloud API key).
 * The hosted (Streamable-HTTP) surface turns the local-only parts off: no DSN
 * connections and no git worktree reads from a server.
 *
 * DBLab 5 engine paths (subclones, migration observer, diff, Supabase stack)
 * live in {@link V5_ENGINE}, in one place, so they track the engine.
 */

import { createHmac } from "crypto";
import { execFile } from "child_process";
import { promisify } from "util";
import { Client as PgClient, type ClientConfig as PgClientConfig } from "pg";

import {
  resolveDblabInstanceId,
  listBranches, createBranch, deleteBranch, branchLog,
  listClones, getClone, createClone, resetClone, destroyClone,
  listSnapshots, createSnapshot, destroySnapshot,
  dblabEngineCall,
} from "./dblab";
import { executeJoeCommand, type JoeCommandOutput } from "./joe";
import { probeSource, getDeployOptions, type DeployOptions } from "./deploy";
import {
  runOptimizationLoop, formatBundleMarkdown, assertEvidenceBundle, planMetrics,
  MAX_CANDIDATES, PGPRISM_URL, type OptimizeDriver, type Candidate, type PassResult,
} from "./joe-optimize";
import { formatPlan } from "./plan-format";
import type { OrgScope } from "./org-scope";
import { isRedirectFetchError } from "./util";
import {
  normalizeEngineUrl,
  collectRequestSecrets,
  scrubEngineText,
  assertId,
  assertSnapshotId,
  assertDatasetName,
  assertGuid,
  buildCdcStartBody,
  type CdcDdlMode,
} from "./dblab-v5";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface McpToolResponse {
  content: Array<{ type: string; text: string }>;
  isError?: boolean;
}

export interface McpToolDef {
  name: string;
  description: string;
  annotations?: {
    readOnlyHint: boolean;
    destructiveHint: boolean;
    idempotentHint: boolean;
    openWorldHint: boolean;
  };
  inputSchema: Record<string, unknown>;
}

export type Scope = "dblab:read" | "dblab:write";
export const DBLAB_SCOPES: Scope[] = ["dblab:read", "dblab:write"];

export type SqlQueryInput = string | { text: string; values?: unknown[]; queryMode?: "simple" | "extended" };

export interface SqlClient {
  query(text: SqlQueryInput, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  end(): Promise<void>;
}

export interface JoeRun {
  status: string;
  commandId: string;
  budgetExpired: boolean;
  output: JoeCommandOutput | null;
}

export interface JoeTarget {
  project?: string;
  instanceId?: string;
  cloneId?: string;
}

/** Every side effect the tools can have. */
export interface DblabMcpBackend {
  resolveInstance(project: string): Promise<string>;
  probe(dbUrl: string, provider?: string): Promise<Record<string, unknown>>;
  deployOptions(): Promise<DeployOptions>;
  listBranches(i: string): Promise<unknown>;
  createBranch(i: string, name: string, base?: string, snapshotId?: string): Promise<unknown>;
  deleteBranch(i: string, name: string): Promise<unknown>;
  branchLog(i: string, name: string): Promise<unknown>;
  listClones(i: string): Promise<unknown>;
  getClone(i: string, id: string): Promise<unknown>;
  createClone(i: string, p: { cloneId?: string; branch?: string; snapshotId?: string; dbUser?: string; dbPassword?: string; isProtected?: boolean }): Promise<unknown>;
  resetClone(i: string, id: string, snapshotId?: string): Promise<unknown>;
  destroyClone(i: string, id: string): Promise<unknown>;
  listSnapshots(i: string, branch?: string): Promise<unknown>;
  createSnapshot(i: string, cloneId: string, message?: string): Promise<unknown>;
  destroySnapshot(i: string, id: string, force?: boolean): Promise<unknown>;
  /** DBLab 5 engine endpoints ({@link V5_ENGINE}). */
  engine(i: string, method: "get" | "post" | "put" | "patch" | "delete", action: string, data?: Record<string, unknown>): Promise<unknown>;
  joe(command: "explain" | "exec", target: JoeTarget, arg: string): Promise<JoeRun>;
  /** Local only. */
  connect(dsn: string): Promise<SqlClient>;
  /** Local only: the checked-out branch of a git worktree. */
  gitBranch(path: string): Promise<string>;
}

export interface DblabMcpContext {
  backend: DblabMcpBackend;
  /** Hosted (remote HTTP) surface: local-only features are refused. */
  hosted?: boolean;
  /** Console base URL, for next-step links. */
  uiBaseUrl?: string;
  /** Scopes the caller holds; undefined = all (stdio, own API key). */
  scopes?: string[];
  now?: () => number;
  /** Rewind settle for DSN paths (tests pass 0). */
  reconnectTimeoutMs?: number;
}

const enc = encodeURIComponent;

/** DBLab 5 consolidated engine paths — in one place so they follow the engine. */
export const V5_ENGINE = {
  // Status & discovery
  status: () => "/status",
  capabilities: () => "/api/v5/capabilities",
  healthz: () => "/healthz",

  // Protection & snapshots
  clone: (id: string) => `/clone/${enc(id)}`,
  branch: (name: string) => `/branch/${enc(name)}`,
  snapshot: (id: string) => `/snapshot/${id}`,

  // Checkpoints
  checkpointCreate: (clone: string) => `/clone/${enc(clone)}/checkpoint`,
  checkpointList: (clone: string) => `/clone/${enc(clone)}/checkpoints`,
  checkpointRewind: (clone: string, name: string) => `/clone/${enc(clone)}/checkpoint/${enc(name)}/rewind`,
  checkpointDelete: (clone: string, name: string) => `/clone/${enc(clone)}/checkpoint/${enc(name)}`,

  // Migration verify
  migrationVerify: (clone: string) => `/clone/${enc(clone)}/verify-migration`,
  migrationAnalyze: () => "/verify-migration/analyze",

  // Diff
  diff: () => "/diff",

  // Subclones
  subclones: (parent: string) => `/clone/${enc(parent)}/subclones`,
  subclone: (parent: string) => `/clone/${enc(parent)}/subclones`,
  subcloneReset: (parent: string, db: string) => `/clone/${enc(parent)}/subclones/${enc(db)}/reset`,
  subcloneDelete: (parent: string, db: string) => `/clone/${enc(parent)}/subclones/${enc(db)}`,

  // CDC
  cdcStatus: () => "/cdc/status",
  cdcCheck: () => "/cdc/check",
  cdcStart: () => "/cdc/start",
  cdcStop: () => "/cdc/stop",
  cdcApproveColumn: () => "/cdc/approve-column",

  // Masking
  maskingValidate: () => "/masking/validate",
  maskingDiscover: () => "/masking/discover",
  maskingSubsetPlan: () => "/masking/subset-plan",

  // ZFS pull / push / remotes
  pullRemotes: () => "/pull/remotes",
  pullRemote: (name: string) => `/pull/remotes/${enc(name)}`,
  pullManifest: (branch: string) => `/pull/manifest/${enc(branch)}`,
  pullSync: () => "/pull/sync",
  pullPush: () => "/pull/push",
  pullAbortReceive: () => "/pull/abort-receive",

  // Governance & provenance
  governancePolicy: () => "/governance/policy",
  governanceProvenance: (id: string) => `/governance/provenance/${id}`,
  governanceEvaluate: () => "/governance/evaluate",

  // Supabase
  supabase: (branchOrClone: string) => `/supabase/branch/${enc(branchOrClone)}/stack`,
  supabaseStack: (branchOrClone: string) => `/supabase/branch/${enc(branchOrClone)}/stack`,
  supabaseAuthAs: (branchOrClone: string) => `/supabase/branch/${enc(branchOrClone)}/auth-as`,
  supabaseInbox: (branchOrClone: string, limit?: number) =>
    `/supabase/branch/${enc(branchOrClone)}/inbox${limit !== undefined ? `?limit=${limit}` : ""}`,
  mailpit: (branchOrClone: string, limit: number) =>
    `/supabase/branch/${enc(branchOrClone)}/inbox?limit=${limit}`,

  // Embedded Joe
  joeSessions: () => "/joe/sessions",
  joeSession: (id: string) => `/joe/sessions/${enc(id)}`,
  joeExplain: () => "/joe/explain",
  joePlan: () => "/joe/plan",
  joeExec: () => "/joe/exec",
  joeReset: () => "/joe/reset",
  joeFormat: () => "/joe/format",
  joeHistory: (sessionId?: string, limit?: number) => {
    const qs = new URLSearchParams();
    if (sessionId) qs.set("session_id", sessionId);
    if (limit !== undefined) qs.set("limit", String(limit));
    const q = qs.toString();
    return `/joe/history${q ? `?${q}` : ""}`;
  },
} as const;

// ---------------------------------------------------------------------------
// Tool catalog
// ---------------------------------------------------------------------------

const PROJECT = { type: "string", description: "Project id or alias (pgai projects)" } as const;
const CLONE_ID = { type: "string", description: "Clone id" } as const;

const obj = (properties: Record<string, unknown>, required: string[] = []) => ({
  type: "object",
  properties,
  required,
  additionalProperties: false,
});

export const DBLAB_MCP_TOOLS: McpToolDef[] = [
  {
    name: "dblab_probe",
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
    description:
      "Inspect a source database before a Cloud DBLab deploy: PG version, glibc, extensions, PII hints, mode, monthly price. Read-only. Deploy itself needs a human yes.",
    inputSchema: obj({
      db_url: { type: "string", description: "Source postgresql:// URL" },
      provider: { type: "string", enum: ["generic", "rds", "aurora", "supabase"] },
      size: { type: "string", description: "Server size for the price (S, M, L). Default S" },
      disk_gib: { type: "number", description: "Disk for the price. Default: max(50, min disk)" },
      inspect_locally: { type: "boolean", description: "Local surface: also read version, glibc, extensions, PII-looking columns over a read-only session (default true)" },
    }, ["db_url"]),
  },
  {
    name: "dblab_branch",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "DBLab branches: list, create, delete, log, protect; bind_worktree names a branch after a git worktree's branch and creates it.",
    inputSchema: obj({
      action: { type: "string", enum: ["list", "create", "delete", "log", "bind_worktree", "protect"] },
      project: PROJECT,
      branch: { type: "string" },
      base_branch: { type: "string" },
      snapshot_id: { type: "string" },
      worktree_path: { type: "string", description: "bind_worktree: path to the git worktree (local only)" },
      protected: { type: "boolean", description: "protect: enable or disable deletion protection" },
      protection_duration_minutes: { type: "number", description: "protect: protection duration in minutes" },
      delete_at: { type: "string", description: "protect: RFC3339 scheduled deletion time (mutually exclusive with protected=true)" },
    }, ["action", "project"]),
  },
  {
    name: "dblab_clone",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "Thin clones: list, status, create (from branch/snapshot, or PG18 subclone), reset, destroy, protect. Returns id, status, and safe connection fields.",
    inputSchema: obj({
      action: { type: "string", enum: ["list", "status", "create", "reset", "destroy", "protect"] },
      project: PROJECT,
      clone_id: CLONE_ID,
      branch: { type: "string" },
      snapshot_id: { type: "string" },
      parent_clone_id: { type: "string", description: "create: make a subclone of this clone (PG18)" },
      count: { type: "number", description: "create with parent_clone_id: number of subclones to pre-create (default 1)" },
      template_db: { type: "string", description: "create with parent_clone_id: immutable template database name" },
      target_db: { type: "string", description: "create with parent_clone_id: target database name inside the clone" },
      protected: { type: "boolean" },
      protection_duration_minutes: { type: "number", description: "protect: protection duration in minutes" },
      db_user: { type: "string" },
      db_password: { type: "string" },
    }, ["action", "project"]),
  },
  {
    name: "dblab_checkpoint",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "Sub-second ZFS savepoints (formerly checkpoints) of a clone: create, list, rewind (same DSN after), delete. Create a savepoint before a risky step, rewind after.",
    inputSchema: obj({
      action: { type: "string", enum: ["create", "list", "rewind", "delete"] },
      project: PROJECT,
      clone_id: CLONE_ID,
      checkpoint_id: { type: "string", description: "Savepoint id or name (compatibility alias for name)" },
      name: { type: "string", description: "Savepoint name (auto-generated on create if omitted)" },
      message: { type: "string" },
    }, ["action", "project"]),
  },
  {
    name: "dblab_verify_migration",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description:
      "Verify a migration on a clone (mode=verify: savepoint, apply, observe locks/rewrites, rewind) or run static-only analysis (mode=analyze, no clone needed).",
    inputSchema: obj({
      project: PROJECT,
      mode: { type: "string", enum: ["verify", "analyze"], description: "verify (default): run on clone; analyze: read-only static analysis via /verify-migration/analyze" },
      clone_id: CLONE_ID,
      sql: { type: "string", description: "Migration SQL" },
      rewind: { type: "boolean", description: "verify: rewind after (default true)" },
    }, ["project", "sql"]),
  },
  {
    name: "dblab_diff",
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
    description: "Schema and data diff between two snapshots/branches/clones/savepoints, with PostgREST breaking-change warnings for exposed schemas.",
    inputSchema: obj({
      project: PROJECT,
      from: { type: "string", description: "Source clone id or branch:<name>" },
      to: { type: "string", description: "Target clone id, branch:<name>, or savepoint:<name> (checkpoint:<name> alias accepted)" },
      source_branch: { type: "string", description: "Optional source branch selector (instead of clone id in from)" },
      target_branch: { type: "string", description: "Optional target branch selector (instead of clone id in to)" },
      savepoint_name: { type: "string", description: "Optional target savepoint name (alias: checkpoint_name)" },
      checkpoint_name: { type: "string", description: "Compatibility alias for savepoint_name" },
      scope: { type: "string", enum: ["schema", "data", "both"] },
      exposed_schemas: { type: "array", items: { type: "string" }, description: "PostgREST db-schemas. Default [public]" },
    }, ["project", "from", "to"]),
  },
  {
    name: "dblab_supabase",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description:
      "Supabase stack on a clone: start (tier db|api|full, optional pii_isolated and app_container_image), status, stop, auth_as (JWT for RLS), inbox (Mailpit).",
    inputSchema: obj({
      action: { type: "string", enum: ["start", "status", "stop", "auth_as", "inbox"] },
      project: PROJECT,
      clone_id: CLONE_ID,
      tier: { type: "string", enum: ["db", "api", "full"] },
      pii_isolated: { type: "boolean", description: "start: zero-egress internal network isolation for unmasked PII previews" },
      app_container_image: { type: "string", description: "start: optional app container image to run alongside the DB inside the preview network" },
      user_id: { type: "string", description: "auth_as: sub" },
      email: { type: "string", description: "auth_as: email; inbox: filter by recipient" },
      role: { type: "string", description: "auth_as: role (default authenticated)" },
      claims: { type: "object", description: "auth_as: extra claims (app_metadata, ...)" },
      ttl_s: { type: "number", description: "auth_as: token lifetime (default 3600, max 86400)" },
      limit: { type: "number", description: "inbox: max messages (default 10, max 50)" },
    }, ["action", "project", "clone_id"]),
  },
  {
    name: "joe_explain",
    annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: true },
    description:
      "explain (analyze, buffers) a query on an isolated clone: cold + warm passes, timing and buffers per pass. jwt_claims runs it as a Supabase user (RLS), needs dsn.",
    inputSchema: obj({
      project: PROJECT,
      instance_id: { type: "string", description: "Joe instance id (instead of project)" },
      clone_id: CLONE_ID,
      dsn: { type: "string", description: "Clone DSN; direct session (local only)" },
      query: { type: "string" },
      cold_passes: { type: "number", description: "Default 1" },
      warm_passes: { type: "number", description: "Default 2" },
      jwt_claims: { type: "object", description: "request.jwt.claims for RLS (dsn only)" },
      role: { type: "string", description: "With jwt_claims: role to set (default authenticated)" },
      include_plan: { type: "boolean", description: "Return the full plan JSON (default false: outline only)" },
    }, ["query"]),
  },
  {
    name: "joe_exec",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "Run DDL or a test statement (create index, analyze, ...) on an isolated clone. Never prod.",
    inputSchema: obj({
      project: PROJECT,
      instance_id: { type: "string" },
      clone_id: CLONE_ID,
      dsn: { type: "string", description: "Clone DSN (local only)" },
      sql: { type: "string" },
    }, ["sql"]),
  },
  {
    name: "joe_optimize",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description:
      "Optimization loop for one slow query: baseline cold/warm, each candidate index or rewrite on a savepoint, rewind between, evidence bundle with speedup, buffers, lock, index size, create index concurrently. action=format renders a bundle as markdown.",
    inputSchema: obj({
      action: { type: "string", enum: ["run", "format"] },
      project: PROJECT,
      clone_id: CLONE_ID,
      dsn: { type: "string", description: "Clone DSN (local only)" },
      query: { type: "string" },
      candidates: {
        type: "array",
        items: obj({ name: { type: "string" }, sql: { type: "string" }, query: { type: "string" } }, ["name"]),
      },
      cold_passes: { type: "number", description: "Default 1" },
      warm_passes: { type: "number", description: "Default 3" },
      keep_savepoints: { type: "boolean", description: "Keep candidate savepoints after the loop (alias: keep_checkpoints)" },
      keep_checkpoints: { type: "boolean", description: "Compatibility alias for keep_savepoints" },
      bundle: { type: "object", description: "format: an evidence bundle" },
    }, ["action"]),
  },
  {
    name: "dblab_status",
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
    description: "DBLab 5 engine discovery and health: status (GET /status), capabilities (GET /api/v5/capabilities), and healthz (GET /healthz). Read-only.",
    inputSchema: obj({
      action: { type: "string", enum: ["status", "capabilities", "healthz"] },
      project: PROJECT,
    }, ["action", "project"]),
  },
  {
    name: "dblab_snapshot",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "DBLab snapshots: list, get, create (from a clone), destroy, and protect (deletion protection or scheduled deleteAt).",
    inputSchema: obj({
      action: { type: "string", enum: ["list", "get", "create", "destroy", "protect"] },
      project: PROJECT,
      snapshot_id: { type: "string", description: "get/destroy/protect: snapshot id" },
      clone_id: CLONE_ID,
      branch: { type: "string", description: "list: filter by branch" },
      message: { type: "string", description: "create: optional snapshot message" },
      force: { type: "boolean", description: "destroy: force-delete even with dependent clones" },
      protected: { type: "boolean", description: "protect: enable or disable deletion protection" },
      protection_duration_minutes: { type: "number", description: "protect: protection duration in minutes" },
      delete_at: { type: "string", description: "protect: RFC3339 scheduled deletion time" },
    }, ["action", "project"]),
  },
  {
    name: "dblab_subclone",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "PG18 fast in-clone database subclones: list, create, reset, delete on a parent clone.",
    inputSchema: obj({
      action: { type: "string", enum: ["list", "create", "reset", "delete"] },
      project: PROJECT,
      clone_id: CLONE_ID,
      name: { type: "string", description: "create: subclone database name" },
      db: { type: "string", description: "reset/delete: subclone database name" },
      count: { type: "number", description: "create: number of subclones to pre-create" },
      template_db: { type: "string", description: "create: immutable template database name" },
      target_db: { type: "string", description: "create: source/target database name inside the clone" },
      max_relation_files: { type: "number", description: "create: optional relation-file preflight limit" },
      record_size: { type: "string", description: "create: optional ZFS recordsize hint" },
    }, ["action", "project", "clone_id"]),
  },
  {
    name: "dblab_cdc",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "Continuous logical CDC with DDL tracking and PII masking: status, check (preflight), start, stop, approve_column.",
    inputSchema: obj({
      action: { type: "string", enum: ["status", "check", "start", "stop", "approve_column"] },
      project: PROJECT,
      source_dsn: { type: "string", description: "check/start: source Postgres DSN (use source_password_env, never inline passwords)" },
      target_dsn: { type: "string", description: "check/start: target Postgres DSN" },
      source_password_env: { type: "string", description: "check/start: engine env var name (^DBLAB_CDC_SOURCE_[A-Z0-9_]+$)" },
      target_password_env: { type: "string", description: "check/start: engine env var name (^DBLAB_CDC_TARGET_[A-Z0-9_]+$)" },
      source_sslpassword_env: { type: "string" },
      target_sslpassword_env: { type: "string" },
      slot_name: { type: "string" },
      publication_name: { type: "string" },
      create_publication: { type: "boolean" },
      create_slot: { type: "boolean" },
      temporary_slot: { type: "boolean" },
      force_resync: { type: "boolean" },
      install_ddl_trigger: { type: "boolean" },
      run_initial_copy: { type: "boolean" },
      start_lsn: { type: "string" },
      ddl_capture_mode: { type: "string", enum: ["event_trigger", "catalog_diff"] },
      masking_config_yaml: { type: "string" },
      masking_config: { type: "object" },
      pool: { type: "string" },
      drop_slot: { type: "boolean", description: "stop: drop logical replication slot" },
      drop_publication: { type: "boolean", description: "stop: drop publication" },
      uninstall_ddl_trigger: { type: "boolean", description: "stop: uninstall DDL event trigger" },
      table: { type: "string", description: "approve_column: table name (or table.column shorthand)" },
      column: { type: "string", description: "approve_column: column name" },
      rule: { type: "string", description: "approve_column: masking rule to apply" },
      allow_unmasked: { type: "boolean", description: "approve_column: explicitly approve column without a masking rule" },
      resume: { type: "boolean", description: "approve_column: resume CDC after approval" },
    }, ["action", "project"]),
  },
  {
    name: "dblab_masking",
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: true },
    description: "Standalone PII masking validation, PII discovery, and relational subset planning (validate, discover, subset_plan). Read-only.",
    inputSchema: obj({
      action: { type: "string", enum: ["validate", "discover", "subset_plan"] },
      project: PROJECT,
      config_yaml: { type: "string", description: "validate/subset_plan: masking config YAML" },
      config: { type: "object", description: "validate/subset_plan: masking config JSON object" },
      base_config_yaml: { type: "string", description: "discover: existing base masking config YAML" },
      base_config: { type: "object", description: "discover: existing base masking config JSON object" },
      subsetting: { type: "object", description: "subset_plan: optional subsetting config JSON object" },
      schema: { type: "object", description: "Database schema JSON object" },
    }, ["action", "project"]),
  },
  {
    name: "dblab_pull",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "Bidirectional ZFS snapshot sync: remotes_list, remotes_add, remotes_remove, manifest, sync (pull), push, abort_receive.",
    inputSchema: obj({
      action: { type: "string", enum: ["remotes_list", "remotes_add", "remotes_remove", "manifest", "sync", "push", "abort_receive"] },
      project: PROJECT,
      name: { type: "string", description: "remotes_add/remotes_remove: remote name" },
      url: { type: "string", description: "remotes_add: remote engine URL" },
      token_env: { type: "string", description: "remotes_add: engine env var holding remote token" },
      remote: { type: "string", description: "sync/push: configured remote name" },
      branch: { type: "string", description: "manifest/sync/push: branch name" },
      target_dataset: { type: "string", description: "sync/push/abort_receive: target ZFS child dataset" },
      snapshot: { type: "string", description: "sync/push: snapshot name or GUID" },
      base_guid: { type: "string", description: "push: incremental base snapshot GUID" },
      resume_token: { type: "string", description: "push: ZFS receive resume token" },
      require_masked: { type: "boolean", description: "sync/push: enforce masked-only transfer policy" },
      resume: { type: "boolean", description: "sync: resume interrupted receive" },
      force: { type: "boolean", description: "sync/push: allow non-fast-forward transfer" },
      skip_intermediaries: { type: "boolean", description: "sync/push: omit intermediate snapshots" },
      dry_run: { type: "boolean", description: "sync/push: compute plan & compatibility only" },
    }, ["action", "project"]),
  },
  {
    name: "dblab_governance",
    annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: true },
    description: "DBLab 5 governance policy, provenance, and pre-flight evaluation: policy_get, policy_set, provenance, evaluate.",
    inputSchema: obj({
      action: { type: "string", enum: ["policy_get", "policy_set", "provenance", "evaluate"] },
      project: PROJECT,
      policy: { type: "object", description: "policy_set: quota and isolation policy JSON object" },
      id: { type: "string", description: "provenance: snapshot, branch, or clone id" },
      snapshot_id: { type: "string", description: "provenance/evaluate: snapshot id" },
      eval_action: { type: "string", enum: ["clone", "pull"], description: "evaluate: action to check against policy" },
      user: { type: "string", description: "evaluate: actor user" },
      agent: { type: "string", description: "evaluate: actor agent identifier" },
      requested_storage_bytes: { type: "number", description: "evaluate: requested storage bytes" },
    }, ["action", "project"]),
  },
  {
    name: "joe_sessions",
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: true },
    description: "Embedded DBLab 5 Joe sessions: list, get, create, switch_branch, delete, history, plan, reset, format.",
    inputSchema: obj({
      action: { type: "string", enum: ["list", "get", "create", "switch_branch", "delete", "history", "plan", "reset", "format"] },
      project: PROJECT,
      session_id: { type: "string", description: "get/switch_branch/delete/history/plan/reset: session id" },
      name: { type: "string", description: "create/switch_branch: session label" },
      clone_id: CLONE_ID,
      branch: { type: "string", description: "create/switch_branch: branch name" },
      snapshot_id: { type: "string", description: "create: snapshot id to provision from" },
      query: { type: "string", description: "plan: SQL query to EXPLAIN (plan-only)" },
      passes: { type: "number", description: "plan: number of passes (1..10)" },
      limit: { type: "number", description: "history: max entries (1..1000)" },
      plan: { description: "format: EXPLAIN (FORMAT JSON) object or string" },
    }, ["action"]),
  },
];

export const DBLAB_MCP_TOOL_NAMES = new Set(DBLAB_MCP_TOOLS.map((t) => t.name));

export function isDblabMcpTool(name: string): boolean {
  return DBLAB_MCP_TOOL_NAMES.has(name);
}

const READ_ACTIONS = new Set([
  "list",
  "get",
  "status",
  "capabilities",
  "healthz",
  "log",
  "format",
  "check",
  "history",
  "remotes_list",
  "manifest",
  "policy_get",
  "provenance",
  "evaluate",
  "validate",
  "discover",
  "subset_plan",
]);

/** The scope a call needs: reads need dblab:read; anything that executes on a clone or returns auth tokens needs dblab:write. */
export function requiredScope(tool: string, args: Record<string, unknown>): Scope {
  switch (tool) {
    case "dblab_probe":
    case "dblab_diff":
    case "dblab_status":
    case "dblab_masking":
      return "dblab:read";
    case "dblab_verify_migration":
      return String(args.mode ?? "verify") === "analyze" ? "dblab:read" : "dblab:write";
    case "dblab_pull": {
      const a = String(args.action ?? "");
      if (a === "remotes_list" || a === "manifest") return "dblab:read";
      if ((a === "sync" || a === "push") && args.dry_run === true) return "dblab:read";
      return "dblab:write";
    }
    case "joe_explain":
    case "joe_exec":
      return "dblab:write";
    default:
      return READ_ACTIONS.has(String(args.action ?? "")) ? "dblab:read" : "dblab:write";
  }
}

// ---------------------------------------------------------------------------
// Compact replies
// ---------------------------------------------------------------------------

class ToolError extends Error {
  constructor(message: string, readonly hint?: string, readonly extra?: Record<string, unknown>) {
    super(message);
  }
}

/**
 * Internal direct-engine HTTP error carrying status/body for typed callers
 * (such as 422 CHECK_FAILED or 409 CONFLICT on verify-migration) without ever
 * serializing raw unbounded engine error bodies into MCP fail() responses.
 */
class EngineToolError extends ToolError {
  constructor(message: string, readonly httpStatus: number, readonly responseBody: unknown) {
    super(message);
  }
}

/** Drop null/undefined recursively. Keeps [] and 0/false: those carry meaning. */
export function compact(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(compact);
  if (v && typeof v === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v as Record<string, unknown>)) {
      if (x === null || x === undefined) continue;
      out[k] = compact(x);
    }
    return out;
  }
  return v;
}

function ok(data: Record<string, unknown>): McpToolResponse {
  return { content: [{ type: "text", text: JSON.stringify(compact({ ok: true, ...data })) }] };
}

function fail(error: string, hint?: string, extra?: Record<string, unknown>): McpToolResponse {
  return { content: [{ type: "text", text: JSON.stringify(compact({ ok: false, error, hint, ...extra })) }], isError: true };
}

// ---------------------------------------------------------------------------
// Argument helpers
// ---------------------------------------------------------------------------

function str(args: Record<string, unknown>, key: string, required = false): string | undefined {
  const v = args[key];
  if (v === undefined || v === null || v === "") {
    if (required) throw new ToolError(`${key} is required`);
    return undefined;
  }
  if (typeof v !== "string" && typeof v !== "number") throw new ToolError(`${key} must be a string`);
  const s = String(v).trim();
  if (!s && required) throw new ToolError(`${key} is required`);
  return s || undefined;
}

function bool(args: Record<string, unknown>, key: string): boolean | undefined {
  const v = args[key];
  if (v === undefined || v === null) return undefined;
  if (typeof v !== "boolean") throw new ToolError(`${key} must be a boolean`);
  return v;
}

function int(args: Record<string, unknown>, key: string, dflt: number, min: number, max: number): number {
  const v = args[key];
  if (v === undefined || v === null) return dflt;
  if (typeof v !== "number" || !Number.isInteger(v) || v < min || v > max) {
    throw new ToolError(`${key} must be an integer ${min}..${max}`);
  }
  return v;
}

function action(args: Record<string, unknown>, allowed: string[]): string {
  const a = str(args, "action", true)!;
  if (!allowed.includes(a)) throw new ToolError(`action must be one of: ${allowed.join(", ")}`);
  return a;
}

function plainObject(args: Record<string, unknown>, key: string): Record<string, unknown> | undefined {
  const v = args[key];
  if (v === undefined || v === null) return undefined;
  if (typeof v !== "object" || Array.isArray(v)) throw new ToolError(`${key} must be an object`);
  return v as Record<string, unknown>;
}

function localOnly(ctx: DblabMcpContext, what: string): void {
  if (ctx.hosted) {
    throw new ToolError(`${what} is local only`, "run the local server: pgai mcp start --surface dblab");
  }
}

function applySslMode(cfg: PgClientConfig, sslmode: string | null | undefined): void {
  if (!sslmode) return;
  const mode = sslmode.toLowerCase();
  if (mode === "disable") cfg.ssl = false;
  else if (mode === "require" || mode === "no-verify") cfg.ssl = { rejectUnauthorized: false };
  else if (mode === "verify-ca" || mode === "verify-full") cfg.ssl = true;
}

/**
 * Parse libpq keyword/value DSN (`host=... port=... dbname=...`) or postgresql:// URI
 * into an explicit `pg` ClientConfig.
 *
 * Security (M1): NEVER falls back to ambient `process.env.PGPASSWORD` and NEVER returns
 * a `connectionString` (whose internal `pg-connection-string` parse yields `password: ""`,
 * causing `node-pg` to fall back to `process.env.PGPASSWORD`). When no password is present
 * in the DSN, `password` is set to a function returning `""` so `node-pg` cannot consult
 * `process.env.PGPASSWORD`.
 */
export function parsePgConnectionConfig(
  dsn: string,
  defaults: Partial<PgClientConfig> = {},
): PgClientConfig {
  const trimmed = dsn.trim();
  if (/^postgres(ql)?:\/\//i.test(trimmed)) {
    let u: URL;
    try {
      u = new URL(trimmed);
    } catch {
      throw new ToolError("invalid Postgres URI");
    }
    const cfg: PgClientConfig = { ...defaults };
    const hostParam = u.searchParams.get("host");
    const hostname = u.hostname ? decodeURIComponent(u.hostname.replace(/^\[|\]$/g, "")) : "";
    if (hostParam) cfg.host = hostParam;
    else if (hostname) cfg.host = hostname;
    const portStr = u.port || u.searchParams.get("port") || "";
    if (portStr && /^\d+$/.test(portStr)) cfg.port = Number(portStr);
    else if (cfg.port === undefined) cfg.port = 5432;
    const pathname = u.pathname.length > 1 ? decodeURIComponent(u.pathname.slice(1)) : "";
    const dbParam = u.searchParams.get("dbname");
    if (pathname) cfg.database = pathname;
    else if (dbParam) cfg.database = dbParam;
    const userParam = u.searchParams.get("user");
    if (u.username) cfg.user = decodeURIComponent(u.username);
    else if (userParam) cfg.user = userParam;
    const explicitPassword = u.password
      ? decodeURIComponent(u.password)
      : (u.searchParams.get("password") ?? undefined);
    cfg.password = explicitPassword ? explicitPassword : () => "";
    const appName = u.searchParams.get("application_name");
    if (appName) cfg.application_name = appName;
    const connectTimeout = u.searchParams.get("connect_timeout");
    if (connectTimeout && /^\d+$/.test(connectTimeout)) {
      cfg.connectionTimeoutMillis = Number(connectTimeout) * 1000;
    }
    const sslParam = u.searchParams.get("ssl");
    if (sslParam === "true" || sslParam === "1") cfg.ssl = true;
    else if (sslParam === "0" || sslParam === "false") cfg.ssl = false;
    applySslMode(cfg, u.searchParams.get("sslmode"));
    return cfg;
  }
  // Parse libpq keyword=value pairs (with optional single-quoted values supporting \' and \\).
  const pairs: Record<string, string> = {};
  let i = 0;
  let matched = 0;
  while (i < trimmed.length) {
    while (i < trimmed.length && /\s/.test(trimmed[i])) i++;
    if (i >= trimmed.length) break;
    const eq = trimmed.indexOf("=", i);
    if (eq <= i) {
      matched = 0;
      break;
    }
    const key = trimmed.slice(i, eq).trim().toLowerCase();
    if (!/^[a-z_][a-z0-9_]*$/.test(key)) {
      matched = 0;
      break;
    }
    i = eq + 1;
    let val = "";
    if (trimmed[i] === "'") {
      i++;
      while (i < trimmed.length && trimmed[i] !== "'") {
        if (trimmed[i] === "\\" && i + 1 < trimmed.length) {
          i++;
        }
        val += trimmed[i++];
      }
      if (trimmed[i] === "'") i++;
    } else {
      const start = i;
      while (i < trimmed.length && !/\s/.test(trimmed[i])) i++;
      val = trimmed.slice(start, i);
    }
    pairs[key] = val;
    matched++;
  }
  const hasKnownKey = matched > 0 && ["host", "hostaddr", "port", "dbname", "user", "password"].some((k) => k in pairs);
  if (!hasKnownKey) {
    throw new ToolError("invalid Postgres DSN: expected postgresql:// URI or libpq key=value parameters");
  }
  const cfg: PgClientConfig = { ...defaults };
  if (pairs.host ?? pairs.hostaddr) cfg.host = pairs.host ?? pairs.hostaddr;
  if (pairs.port && /^\d+$/.test(pairs.port)) cfg.port = Number(pairs.port);
  else if (cfg.port === undefined) cfg.port = 5432;
  if (pairs.dbname) cfg.database = pairs.dbname;
  if (pairs.user) cfg.user = pairs.user;
  cfg.password = pairs.password ? pairs.password : () => "";
  if (pairs.application_name) cfg.application_name = pairs.application_name;
  if (pairs.connect_timeout && /^\d+$/.test(pairs.connect_timeout)) {
    cfg.connectionTimeoutMillis = Number(pairs.connect_timeout) * 1000;
  }
  applySslMode(cfg, pairs.sslmode);
  return cfg;
}

/** A Postgres URL or libpq keyword DSN, never echoed back with its password. */
export function maskDsn(dsn: string): string {
  try {
    const u = new URL(dsn);
    if (u.password) u.password = "***";
    for (const key of [...u.searchParams.keys()]) {
      if (key.toLowerCase() === "password") {
        u.searchParams.set(key, "***");
      }
    }
    return u.toString();
  } catch {
    if (/\bpassword=/i.test(dsn)) {
      return dsn.replace(/\bpassword=(?:'(?:\\.|[^'])*'|\S*)/gi, "password=***");
    }
    return "<dsn>";
  }
}

// ---------------------------------------------------------------------------
// Shapes the engine returns → what an agent needs
// ---------------------------------------------------------------------------

type Rec = Record<string, unknown>;
const rec = (v: unknown): Rec => (v && typeof v === "object" && !Array.isArray(v) ? (v as Rec) : {});

/** Strip any password from a DSN/connStr so `dblab:read` summaries never expose raw credentials. */
export function stripDsnPassword(raw: unknown): string | null {
  if (typeof raw !== "string" || !raw.trim()) return null;
  const trimmed = raw.trim();
  if (/^postgres(ql)?:\/\//i.test(trimmed)) {
    try {
      const u = new URL(trimmed);
      u.password = "";
      for (const key of [...u.searchParams.keys()]) {
        if (key.toLowerCase() === "password") u.searchParams.delete(key);
      }
      return u.toString();
    } catch {
      return null;
    }
  }
  try {
    const cfg = parsePgConnectionConfig(trimmed);
    return buildSafeDsn(cfg.host ?? null, cfg.port ?? null, cfg.user ?? null, cfg.database ?? null);
  } catch {
    return null;
  }
}

function buildSafeDsn(host: unknown, port: unknown, user: unknown, dbname: unknown): string | null {
  const h = typeof host === "string" && host.trim() ? host.trim() : null;
  if (!h) return null;
  const p = normalizePort(port);
  const u = typeof user === "string" && user.trim() ? user.trim() : null;
  const d = typeof dbname === "string" && dbname.trim() ? dbname.trim() : null;
  const parts = [`host=${h}`];
  if (p !== null) parts.push(`port=${p}`);
  if (u) parts.push(`user=${u}`);
  if (d) parts.push(`dbname=${d}`);
  return parts.join(" ");
}

export function cloneSummary(raw: unknown): Rec {
  const c = rec(raw);
  const status = rec(c.status);
  const db = rec(c.db);
  const snap = rec(c.snapshot);
  let host: unknown = db.host ?? null;
  let port: unknown = db.port ?? null;
  let user: unknown = db.username ?? db.user ?? null;
  let dbname: unknown = db.dbName ?? db.dbname ?? db.db_name ?? null;
  // Never echo raw db.connStr or db.password on read summaries: only extract non-secret fields if missing.
  if (typeof db.connStr === "string" && db.connStr.trim() && (!host || !port || !user || !dbname)) {
    try {
      const parsed = parsePgConnectionConfig(db.connStr);
      if (!host && parsed.host) host = parsed.host;
      if (!port && parsed.port) port = String(parsed.port);
      if (!user && parsed.user) user = parsed.user;
      if (!dbname && parsed.database) dbname = parsed.database;
    } catch {
      // Ignore unparseable connStr; never fall back to returning raw connStr.
    }
  }
  return {
    id: c.id ?? null,
    status: status.code ?? c.status ?? null,
    branch: c.branch ?? null,
    snapshot_id: snap.id ?? null,
    dsn: buildSafeDsn(host, port, user, dbname),
    host: host ?? null,
    port: port ?? null,
    user: user ?? null,
    dbname: dbname ?? null,
    protected: c.protected ?? null,
    parent_clone_id: c.parentCloneID ?? c.parent_clone_id ?? null,
  };
}

function subcloneSummary(raw: unknown, parentFallback?: string): Rec {
  const sr = rec(raw);
  const safeDsn = stripDsnPassword(sr.dsn);
  let host: unknown = sr.host ?? null;
  let port: unknown = sr.port ?? null;
  let user: unknown = sr.username ?? sr.user ?? null;
  let dbname: unknown = sr.dbName ?? sr.dbname ?? sr.name ?? sr.id ?? null;
  if (typeof sr.dsn === "string" && sr.dsn.trim() && (!host || !port || !user)) {
    try {
      const parsed = parsePgConnectionConfig(sr.dsn);
      if (!host && parsed.host) host = parsed.host;
      if (!port && parsed.port) port = parsed.port;
      if (!user && parsed.user) user = parsed.user;
      if (!dbname && parsed.database) dbname = parsed.database;
    } catch {
      // Ignore unparseable DSN
    }
  }
  return {
    id: sr.name ?? sr.id ?? null,
    name: sr.name ?? sr.id ?? null,
    status: sr.status ?? null,
    dsn: safeDsn ?? buildSafeDsn(host, port, user, dbname),
    host: host ?? null,
    port: port ?? null,
    user: user ?? null,
    dbname: dbname ?? null,
    template_db: sr.templateDb ?? sr.template_db ?? null,
    created_at: sr.createdAt ?? sr.created_at ?? null,
    parent_clone_id: sr.cloneId ?? sr.clone_id ?? parentFallback ?? null,
  };
}

function listOf(raw: unknown, key: string): unknown[] {
  if (Array.isArray(raw)) return raw;
  const r = rec(raw);
  return Array.isArray(r[key]) ? (r[key] as unknown[]) : [];
}

function snapshotSummary(raw: unknown): Rec {
  const s = rec(raw);
  return {
    id: s.id ?? null,
    branch: s.branch ?? null,
    created_at: s.createdAt ?? null,
    data_state_at: s.dataStateAt ?? null,
    message: s.message ?? null,
    clones: s.numClones ?? null,
  };
}

// ---------------------------------------------------------------------------
// Static migration checks — what a migration does without running it
// ---------------------------------------------------------------------------

export type Verdict = "safe" | "risky" | "dangerous";

export interface MigrationFinding {
  kind: "lock" | "rewrite" | "data_loss" | "hint";
  severity: Verdict;
  statement: string;
  message: string;
  fix?: string;
}

const VERDICT_RANK: Record<Verdict, number> = { safe: 0, risky: 1, dangerous: 2 };

export function worstVerdict(...vs: (Verdict | null | undefined)[]): Verdict {
  let w: Verdict = "safe";
  for (const v of vs) if (v && VERDICT_RANK[v] > VERDICT_RANK[w]) w = v;
  return w;
}

/** Split on `;` outside quotes, dollar-quotes, and comments. Good enough for migrations and single-statement guards. */
export function splitStatements(sql: string): string[] {
  const out: string[] = [];
  let cur = "";
  let i = 0;
  let quote: string | null = null;
  let escapeString = false;
  while (i < sql.length) {
    const ch = sql[i];
    if (quote) {
      if (escapeString && ch === "\\" && i + 1 < sql.length) {
        cur += ch + sql[i + 1];
        i += 2;
        continue;
      }
      if (sql.startsWith(quote, i)) {
        cur += quote;
        i += quote.length;
        quote = null;
        escapeString = false;
        continue;
      }
      cur += ch;
      i++;
      continue;
    }
    if (ch === "-" && sql[i + 1] === "-") {
      const nl = sql.indexOf("\n", i);
      i = nl < 0 ? sql.length : nl + 1;
      cur += " ";
      continue;
    }
    if (ch === "/" && sql[i + 1] === "*") {
      let depth = 1;
      i += 2;
      while (i < sql.length && depth > 0) {
        if (sql[i] === "/" && sql[i + 1] === "*") {
          depth++;
          i += 2;
        } else if (sql[i] === "*" && sql[i + 1] === "/") {
          depth--;
          i += 2;
        } else {
          i++;
        }
      }
      cur += " ";
      continue;
    }
    if ((ch === "e" || ch === "E") && sql[i + 1] === "'" && (i === 0 || !/[A-Za-z0-9_$]/.test(sql[i - 1]))) {
      quote = "'";
      escapeString = true;
      cur += ch + "'";
      i += 2;
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      escapeString = false;
      cur += ch;
      i++;
      continue;
    }
    if (ch === "$" && (i === 0 || !/[A-Za-z0-9_$]/.test(sql[i - 1]))) {
      const m = /^\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$/.exec(sql.slice(i));
      if (m) {
        quote = m[0];
        escapeString = false;
        cur += m[0];
        i += m[0].length;
        continue;
      }
    }
    if (ch === ";") {
      if (cur.trim()) out.push(cur.trim());
      cur = "";
      i++;
      continue;
    }
    cur += ch;
    i++;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

/** Reject empty or stacked multi-statement SQL (defense-in-depth alongside extended query mode). */
export function assertSingleStatement(query: string): string {
  const stmts = splitStatements(query);
  if (stmts.length !== 1) {
    throw new ToolError("query must be a single SQL statement (stacked statements are not allowed)");
  }
  return stmts[0];
}

const VOLATILE_DEFAULT = /\bdefault\s+(clock_timestamp\(\)|random\(\)|gen_random_uuid\(\)|uuid_generate_v4\(\)|timeofday\(\))/;

export function staticMigrationFindings(sql: string): MigrationFinding[] {
  const findings: MigrationFinding[] = [];
  let lockTimeoutSet = false;
  let ddlNeedingTimeout = false;
  for (const raw of splitStatements(sql)) {
    const s = raw.toLowerCase().replace(/\s+/g, " ").trim();
    const st = s.slice(0, 160);
    const add = (f: Omit<MigrationFinding, "statement">) => findings.push({ statement: st, ...f });
    if (/^set (local )?lock_timeout/.test(s)) lockTimeoutSet = true;
    if (/^alter table|^create (unique )?index|^drop index(?! concurrently)/.test(s)) ddlNeedingTimeout = true;

    if (/^create (unique )?index (?!concurrently)/.test(s)) {
      add({ kind: "lock", severity: "risky", message: "create index without concurrently blocks writes for the whole build", fix: "create index concurrently ... (outside a transaction)" });
    }
    if (/^drop index (?!concurrently)/.test(s)) {
      add({ kind: "lock", severity: "risky", message: "drop index takes access exclusive on the table", fix: "drop index concurrently ..." });
    }
    if (/^drop table|^truncate/.test(s)) {
      add({ kind: "data_loss", severity: "dangerous", message: "drops data" });
    }
    if (/^alter table/.test(s)) {
      if (/\bdrop column\b/.test(s)) add({ kind: "data_loss", severity: "dangerous", message: "drop column loses data and breaks readers of the column" });
      if (/\balter column [^ ]+ (set data )?type\b/.test(s)) {
        add({ kind: "rewrite", severity: "risky", message: "column type change usually rewrites the table under access exclusive", fix: "new column + backfill in batches + swap" });
      }
      if (/\badd column\b/.test(s) && VOLATILE_DEFAULT.test(s)) {
        add({ kind: "rewrite", severity: "risky", message: "add column with a volatile default rewrites the table", fix: "add column without default, set default, backfill in batches" });
      }
      if (/\bset not null\b/.test(s)) {
        add({ kind: "lock", severity: "risky", message: "set not null scans the table under access exclusive", fix: "add check (col is not null) not valid; validate constraint; then set not null (pg12+)" });
      }
      if (/\badd constraint [^ ]+ (foreign key|check)\b/.test(s) && !/\bnot valid\b/.test(s)) {
        add({ kind: "lock", severity: "risky", message: "adding a constraint validates all rows while holding the lock", fix: "add constraint ... not valid; then validate constraint ..." });
      }
      if (/\badd (constraint [^ ]+ )?(primary key|unique)\b/.test(s) && !/\busing index\b/.test(s)) {
        add({ kind: "lock", severity: "risky", message: "primary key / unique builds an index under access exclusive", fix: "create unique index concurrently, then add constraint ... using index" });
      }
      if (/\brename (column |to )/.test(s) || / rename [^ ]+ to /.test(s)) {
        add({ kind: "lock", severity: "risky", message: "rename breaks clients that use the old name (PostgREST, ORMs)" });
      }
    }
    if (/^vacuum full|^cluster/.test(s)) {
      add({ kind: "rewrite", severity: "risky", message: "rewrites the table under access exclusive", fix: "pg_repack or pg_squeeze" });
    }
  }
  if (ddlNeedingTimeout && !lockTimeoutSet) {
    findings.push({
      kind: "hint", severity: "safe", statement: "",
      message: "no lock_timeout: a DDL waiting for its lock blocks everything queued behind it",
      fix: "set lock_timeout = '2s'; and retry",
    });
  }
  return findings;
}

// ---------------------------------------------------------------------------
// PostgREST breaking changes
// ---------------------------------------------------------------------------

export interface SchemaChange {
  change: "added" | "dropped" | "altered" | "renamed";
  object: "table" | "view" | "column" | "function" | "type" | "policy" | "index" | string;
  schema?: string;
  name: string;
  column?: string;
  from?: unknown;
  to?: unknown;
  nullable?: boolean;
  has_default?: boolean;
}

export interface BreakingWarning {
  level: "breaking" | "warning";
  object: string;
  message: string;
}

export function postgrestBreakingChanges(changes: SchemaChange[], exposedSchemas: string[] = ["public"]): BreakingWarning[] {
  const out: BreakingWarning[] = [];
  const exposed = new Set(exposedSchemas.map((s) => s.toLowerCase()));
  for (const c of changes) {
    const schema = (c.schema ?? "public").toLowerCase();
    if (!exposed.has(schema)) continue;
    const obj = `${schema}.${c.name}${c.column ? `.${c.column}` : ""}`;
    const push = (level: BreakingWarning["level"], message: string) => out.push({ level, object: obj, message });
    const api = c.object === "table" || c.object === "view";
    if (api && (c.change === "dropped" || c.change === "renamed")) {
      push("breaking", `/${c.name} endpoint ${c.change === "dropped" ? "goes away" : `moves to /${String(c.to ?? "?")}`}`);
    } else if (c.object === "function" && (c.change === "dropped" || c.change === "renamed" || c.change === "altered")) {
      push("breaking", `/rpc/${c.name} ${c.change === "altered" ? "changes signature" : "goes away"}`);
    } else if (c.object === "column" && (c.change === "dropped" || c.change === "renamed")) {
      push("breaking", `select=${c.column} and filters on it fail`);
    } else if (c.object === "column" && c.change === "altered") {
      push("breaking", `type ${String(c.from ?? "?")} → ${String(c.to ?? "?")}: JSON shape and filters can change`);
    } else if (c.object === "column" && c.change === "added" && c.nullable === false && !c.has_default) {
      push("breaking", "new not null column without default: existing inserts fail");
    } else if (c.object === "policy") {
      push("warning", `RLS policy ${c.change}: rows visible per role can change; test with dblab_supabase auth_as`);
    } else if (c.object === "type" && c.change !== "added") {
      push("warning", `type ${c.change}: columns and rpc args of this type can change shape`);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Supabase JWT (HS256) — auth_as
// ---------------------------------------------------------------------------

const b64url = (b: Buffer | string): string => Buffer.from(b).toString("base64url");

export function signJwtHs256(payload: Record<string, unknown>, secret: string): string {
  if (!secret) throw new Error("jwt secret is empty");
  const head = b64url(JSON.stringify({ alg: "HS256", typ: "JWT" }));
  const body = b64url(JSON.stringify(payload));
  const sig = createHmac("sha256", secret).update(`${head}.${body}`).digest("base64url");
  return `${head}.${body}.${sig}`;
}

const MAGIC_LINK = /https?:\/\/[^\s"'<>]+(?:token|verify|confirm|magic)[^\s"'<>]*/gi;

export function mailpitSummary(raw: unknown, toFilter?: string): Rec[] {
  const msgs = listOf(raw, "messages");
  const want = toFilter?.toLowerCase();
  return msgs
    .map((m) => {
      const r = rec(m);
      const toList = (Array.isArray(r.To) ? r.To : Array.isArray(r.to) ? r.to : []) as unknown[];
      const to = toList.map((t) => String(rec(t).Address ?? rec(t).address ?? t));
      const text = `${String(r.Snippet ?? r.snippet ?? "")} ${String(r.Text ?? r.text ?? "")}`;
      return {
        id: r.ID ?? r.id ?? null,
        from: rec(r.From).Address ?? r.from ?? null,
        to,
        subject: r.Subject ?? r.subject ?? null,
        created: r.Created ?? r.created ?? null,
        links: [...new Set(text.match(MAGIC_LINK) ?? [])],
      };
    })
    .filter((m) => !want || m.to.some((t) => t.toLowerCase() === want));
}

// ---------------------------------------------------------------------------
// Plan outline
// ---------------------------------------------------------------------------

type PlanNode = Rec & { Plans?: PlanNode[] };

export function planOutline(plan: unknown, maxLines = 25): string[] {
  let p: unknown = plan;
  if (typeof p === "string") {
    try {
      p = JSON.parse(p);
    } catch {
      return String(plan).split("\n").slice(0, maxLines);
    }
  }
  if (Array.isArray(p)) p = p[0];
  const root = rec(p);
  const top = (root.Plan ?? root["QUERY PLAN"] ?? (root["Node Type"] ? root : null)) as PlanNode | null;
  const lines: string[] = [];
  const walk = (n: PlanNode, depth: number) => {
    if (lines.length >= maxLines) return;
    const rel = n["Relation Name"] ? ` on ${String(n["Relation Name"])}` : "";
    const idx = n["Index Name"] ? ` using ${String(n["Index Name"])}` : "";
    const t = typeof n["Actual Total Time"] === "number" ? ` ${n["Actual Total Time"]}ms` : "";
    const rows = typeof n["Actual Rows"] === "number" ? ` rows=${n["Actual Rows"]}` : "";
    const buf = typeof n["Shared Hit Blocks"] === "number" ? ` hit=${n["Shared Hit Blocks"]} read=${n["Shared Read Blocks"] ?? 0}` : "";
    lines.push(`${"  ".repeat(depth)}${String(n["Node Type"] ?? "?")}${idx}${rel}${rows}${t}${buf}`);
    for (const c of n.Plans ?? []) walk(c, depth + 1);
  };
  if (top) walk(top, 0);
  return lines;
}

// ---------------------------------------------------------------------------
// SQL sessions on a clone (local only)
// ---------------------------------------------------------------------------

async function withClient<T>(ctx: DblabMcpContext, dsn: string, fn: (c: SqlClient) => Promise<T>): Promise<T> {
  const c = await ctx.backend.connect(dsn);
  try {
    return await fn(c);
  } finally {
    await c.end().catch(() => {});
  }
}

/** After a rewind Postgres restarts; wait until it takes connections. */
async function connectWithRetry(ctx: DblabMcpContext, dsn: string): Promise<SqlClient> {
  const deadline = (ctx.now ?? Date.now)() + (ctx.reconnectTimeoutMs ?? 60_000);
  let last: unknown;
  for (;;) {
    try {
      return await ctx.backend.connect(dsn);
    } catch (err) {
      last = err;
      if ((ctx.now ?? Date.now)() >= deadline) break;
      await new Promise((r) => setTimeout(r, 500));
    }
  }
  throw new Error(`clone did not come back after rewind: ${last instanceof Error ? last.message : String(last)}`);
}

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "::1"]);

function normalizeHost(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const h = raw.trim().replace(/^\[|\]$/g, "").toLowerCase();
  return h || null;
}

function normalizePort(raw: unknown): number | null {
  if (typeof raw === "number" && Number.isInteger(raw) && raw > 0 && raw <= 65535) return raw;
  if (typeof raw === "string" && /^\d+$/.test(raw.trim())) {
    const n = Number(raw.trim());
    if (n > 0 && n <= 65535) return n;
  }
  return null;
}

/**
 * Parse explicit per-clone SSH tunnel mappings from `PGAI_CLONE_TUNNEL_MAP`.
 * Accepts either a JSON object (`{"clone1":"127.0.0.1:16000"}` or `{"clone1":{"host":"127.0.0.1","port":16000}}`)
 * or a comma-separated list of `cloneId=host:port` entries (`clone1=127.0.0.1:16000,clone2=[::1]:16001`).
 */
export function parseCloneTunnelMap(raw: string | undefined): Map<string, { host: string; port: number }> {
  const out = new Map<string, { host: string; port: number }>();
  const s = (raw ?? "").trim();
  if (!s) return out;
  const parseHostPort = (val: string): { host: string; port: number } | null => {
    const trimmed = val.trim();
    const ipv6 = trimmed.match(/^\[([^\]]+)\]:(\d+)$/);
    if (ipv6) {
      const host = normalizeHost(ipv6[1]);
      const port = normalizePort(ipv6[2]);
      return host && port ? { host, port } : null;
    }
    const idx = trimmed.lastIndexOf(":");
    if (idx <= 0) return null;
    const host = normalizeHost(trimmed.slice(0, idx));
    const port = normalizePort(trimmed.slice(idx + 1));
    return host && port ? { host, port } : null;
  };
  if (s.startsWith("{")) {
    try {
      const obj = JSON.parse(s) as Record<string, unknown>;
      if (obj && typeof obj === "object" && !Array.isArray(obj)) {
        for (const [k, v] of Object.entries(obj)) {
          const cloneId = k.trim();
          if (!cloneId) continue;
          if (typeof v === "string") {
            const hp = parseHostPort(v);
            if (hp) out.set(cloneId, hp);
          } else if (v && typeof v === "object") {
            const r = v as Record<string, unknown>;
            const host = normalizeHost(r.host);
            const port = normalizePort(r.port);
            if (host && port) out.set(cloneId, { host, port });
          }
        }
      }
    } catch {
      // Ignore malformed JSON; fail closed by returning empty map.
    }
    return out;
  }
  for (const part of s.split(",").map((x) => x.trim()).filter(Boolean)) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    const cloneId = part.slice(0, eq).trim();
    const hp = parseHostPort(part.slice(eq + 1));
    if (cloneId && hp) out.set(cloneId, hp);
  }
  return out;
}

function pinDsnEndpoint(dsn: string, host: string, port: number): string {
  const trimmed = dsn.trim();
  if (/^postgres(ql)?:\/\//i.test(trimmed)) {
    const u = new URL(trimmed);
    u.hostname = host.includes(":") ? `[${host}]` : host;
    u.port = String(port);
    u.searchParams.delete("host");
    u.searchParams.delete("port");
    return u.toString();
  }
  // Libpq key=value format: rebuild with explicit verified host and port so driver cannot drift.
  const cfg = parsePgConnectionConfig(trimmed);
  const quote = (v: string) => `'${v.replace(/\\/g, "\\\\").replace(/'/g, "\\'")}'`;
  const parts = [`host=${quote(host)}`, `port=${port}`];
  if (cfg.database) parts.push(`dbname=${quote(cfg.database)}`);
  if (cfg.user) parts.push(`user=${quote(cfg.user)}`);
  if (typeof cfg.password === "string" && cfg.password) parts.push(`password=${quote(cfg.password)}`);
  if (cfg.application_name) parts.push(`application_name=${quote(cfg.application_name)}`);
  if (cfg.ssl === false) parts.push("sslmode=disable");
  else if (cfg.ssl === true) parts.push("sslmode=verify-full");
  else if (cfg.ssl && typeof cfg.ssl === "object") parts.push("sslmode=require");
  return parts.join(" ");
}

/**
 * Verify a caller-provided DSN points to the specified clone's recorded host/port
 * (or an explicitly configured per-clone tunnel in `PGAI_CLONE_TUNNEL_MAP`),
 * resolve effective host/port once, and return a canonical DSN pinned to that
 * exact endpoint so candidate DDL / EXPLAIN can never hit prod or another service.
 */
export async function assertDsnMatchesClone(
  ctx: DblabMcpContext,
  instanceId: string,
  cloneId: string,
  dsn: string,
  env: Record<string, string | undefined> = process.env,
): Promise<string> {
  const clone = rec(await ctx.backend.getClone(instanceId, cloneId));
  const db = rec(clone.db);
  let cloneHost = normalizeHost(db.host);
  let clonePort = normalizePort(db.port);
  if ((!cloneHost || !clonePort) && typeof db.connStr === "string" && db.connStr.trim()) {
    try {
      const parsed = parsePgConnectionConfig(db.connStr);
      cloneHost = cloneHost ?? normalizeHost(parsed.host);
      clonePort = clonePort ?? normalizePort(parsed.port);
    } catch {
      // fall through to fail-closed check below
    }
  }
  if (!cloneHost || !clonePort) {
    throw new ToolError(
      `cannot verify dsn against clone ${cloneId}: clone metadata has no db host/port`,
      "ensure the clone is ready and exposes db.host and db.port",
    );
  }
  const dsnCfg = parsePgConnectionConfig(dsn);
  const dsnHost = normalizeHost(dsnCfg.host);
  const dsnPort = normalizePort(dsnCfg.port);
  if (!dsnHost || !dsnPort) {
    throw new ToolError(
      `dsn must specify an explicit host and port matching clone ${cloneId} (${cloneHost}:${clonePort})`,
      "pass the clone's host and port explicitly in dsn",
    );
  }
  const directHostMatch =
    dsnHost === cloneHost ||
    (LOOPBACK_HOSTS.has(cloneHost) && LOOPBACK_HOSTS.has(dsnHost));
  const directMatch = directHostMatch && dsnPort === clonePort;

  const tunnel = parseCloneTunnelMap(env.PGAI_CLONE_TUNNEL_MAP).get(cloneId);
  const tunnelHostMatch = Boolean(
    tunnel &&
    (dsnHost === tunnel.host || (LOOPBACK_HOSTS.has(tunnel.host) && LOOPBACK_HOSTS.has(dsnHost)))
  );
  const tunnelMatch = Boolean(tunnel && tunnelHostMatch && dsnPort === tunnel.port);

  if (!directMatch && !tunnelMatch) {
    throw new ToolError(
      `dsn target ${dsnHost}:${dsnPort} does not match clone ${cloneId} (${cloneHost}:${clonePort})`,
      "use the clone's recorded host:port, or configure an explicit per-clone tunnel in PGAI_CLONE_TUNNEL_MAP",
    );
  }
  return pinDsnEndpoint(dsn, dsnHost, dsnPort);
}

const EXPLAIN = (q: string) => `explain (analyze, buffers, format json) ${q.trim().replace(/;+\s*$/, "")}`;

async function explainOnDsn(
  ctx: DblabMcpContext, dsn: string, query: string, claims?: Rec, role?: string,
): Promise<unknown> {
  const single = assertSingleStatement(query);
  return withClient(ctx, dsn, async (c) => {
    if (!claims) {
      // Analyze executes the query; a rollback keeps a DML query from changing the clone.
      // Extended query mode ensures PostgreSQL itself rejects stacked statements.
      await c.query("begin");
      try {
        const r = await c.query({ text: EXPLAIN(single), queryMode: "extended" });
        return r.rows[0]?.["QUERY PLAN"] ?? r.rows;
      } finally {
        await c.query("rollback").catch(() => {});
      }
    }
    const r = role ?? "authenticated";
    if (!/^[a-z_][a-z0-9_]*$/i.test(r)) throw new ToolError("role must be a plain identifier");
    await c.query("begin");
    try {
      await c.query(`set local role ${r}`);
      await c.query("select set_config('request.jwt.claims', $1, true)", [JSON.stringify(claims)]);
      if (typeof claims.sub === "string") {
        await c.query("select set_config('request.jwt.claim.sub', $1, true)", [claims.sub]);
      }
      const res = await c.query({ text: EXPLAIN(single), queryMode: "extended" });
      return res.rows[0]?.["QUERY PLAN"] ?? res.rows;
    } finally {
      await c.query("rollback").catch(() => {});
    }
  });
}

// ---------------------------------------------------------------------------
// Tool handlers
// ---------------------------------------------------------------------------

async function instanceFor(ctx: DblabMcpContext, args: Rec): Promise<string> {
  return ctx.backend.resolveInstance(str(args, "project", true)!);
}

const PII_COLUMN = /(^|_)(e?mail|phone|ssn|passport|dob|birth|first_?name|last_?name|full_?name|address|street|zip|postal|iban|card|cc_|tax_?id|ip_?addr)/i;

async function localSourceFacts(ctx: DblabMcpContext, dbUrl: string): Promise<Rec> {
  return withClient(ctx, dbUrl, async (c) => {
    await c.query("set statement_timeout = '5s'");
    await c.query("set default_transaction_read_only = on");
    const v = await c.query("select current_setting('server_version') as v, current_setting('server_version_num') as n");
    let glibc: unknown = null;
    try {
      const g = await c.query("select datcollversion as g from pg_database where datname = current_database()");
      glibc = g.rows[0]?.g ?? null;
    } catch {
      // datcollversion is pg15+.
    }
    const e = await c.query("select extname, extversion from pg_extension order by 1");
    const p = await c.query(
      "select table_schema || '.' || table_name || '.' || column_name as c from information_schema.columns " +
        "where table_schema not in ('pg_catalog', 'information_schema') order by 1 limit 5000",
    );
    const pii = p.rows.map((r) => String(r.c)).filter((c) => PII_COLUMN.test(c.split(".").pop() ?? "")).slice(0, 25);
    return {
      pg_version: v.rows[0]?.v ?? null,
      pg_version_num: v.rows[0]?.n ? Number(v.rows[0].n) : null,
      glibc_version: glibc,
      extensions: e.rows.map((r) => `${String(r.extname)} ${String(r.extversion)}`),
      pii_hints: pii,
    };
  });
}

/** `dblab_probe` / `pgai dblab probe`: the source, the price, and whether a human must act first. */
export async function runProbe(ctx: DblabMcpContext, args: Rec): Promise<Rec> {
  const dbUrl = str(args, "db_url", true)!;
  if (!/^postgres(ql)?:\/\//i.test(dbUrl)) throw new ToolError("db_url must be a postgresql:// URL");
  const provider = str(args, "provider");
  const [probe, opts] = await Promise.all([ctx.backend.probe(dbUrl, provider), ctx.backend.deployOptions()]);
  let local: Rec = {};
  let localError: string | null = null;
  if (!ctx.hosted && probe.reachable !== false && args.inspect_locally !== false) {
    try {
      local = await localSourceFacts(ctx, dbUrl);
    } catch (err) {
      localError = err instanceof Error ? err.message : String(err);
    }
  }
  const sizeCode = str(args, "size") ?? "S";
  const size = opts.sizes?.find((s) => s.code === sizeCode);
  const minDisk = opts.min_disk_gib && opts.min_disk_gib > 0 ? opts.min_disk_gib : 1;
  const maxDisk = opts.max_disk_gib && opts.max_disk_gib > 0 ? opts.max_disk_gib : 100_000;
  const disk = args.disk_gib === undefined ? Math.max(50, opts.min_disk_gib ?? 0) : int(args, "disk_gib", 50, minDisk, maxDisk);
  const cents = size ? size.monthly_price_cents + disk * (opts.disk_monthly_price_cents_per_gib ?? 0) : null;
  const billing = `${(ctx.uiBaseUrl ?? "https://console.postgres.ai").replace(/\/+$/, "")}/${opts.org_alias ? `${opts.org_alias}/` : ""}billing`;

  let status: "ok" | "action_required" | "failed" = "ok";
  let next = `deploy after a human yes: pgai dblab deploy <db-url> --size ${sizeCode} --disk ${disk}`;
  if (probe.reachable === false) {
    status = "failed";
    next = `fix access to the source: ${String(probe.error ?? "unreachable")}${probe.hint ? ` (${String(probe.hint)})` : ""}`;
  } else if (probe.supported === false) {
    status = "failed";
    next = String(probe.image_note ?? "this Postgres version is not supported");
  } else if (opts.is_admin === false) {
    status = "action_required";
    next = "an org admin must deploy (ask them, or get the admin role)";
  } else if (opts.has_payment_method === false) {
    status = "action_required";
    next = `add a payment method, then deploy: ${billing}`;
  } else if (size && !size.available) {
    status = "action_required";
    next = `size ${sizeCode} is not available here; pick one of: ${opts.sizes.filter((s) => s.available).map((s) => s.code).join(", ")}`;
  }
  return {
    status,
    reachable: probe.reachable ?? null,
    provider: probe.provider ?? provider ?? null,
    detected_by: probe.detected_by ?? null,
    pg_major: probe.postgres_major ?? null,
    pg_version: local.pg_version ?? probe.pg_version ?? null,
    glibc_version: local.glibc_version ?? probe.glibc_version ?? null,
    extensions: local.extensions ?? probe.extensions ?? null,
    pii_hints: local.pii_hints ?? probe.pii_hints ?? null,
    mode: probe.mode ?? "logical",
    supported: probe.supported ?? null,
    image_note: probe.image_note ?? null,
    price: size
      ? { size: sizeCode, vcpus: size.vcpus, ram_gib: size.ram_gib, disk_gib: disk, monthly_usd: Math.round(cents!) / 100 }
      : null,
    billing: { is_admin: opts.is_admin ?? null, has_payment_method: opts.has_payment_method ?? null, url: billing },
    local_inspect_error: localError,
    next,
  };
}

/** DBLab branch names: lowercase, [a-z0-9._-]. */
export function dblabBranchName(gitBranch: string): string {
  const s = gitBranch.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").replace(/-{2,}/g, "-");
  if (!s) throw new ToolError("cannot derive a branch name from the worktree");
  return s.slice(0, 63);
}

async function toolBranch(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["list", "create", "delete", "log", "bind_worktree", "protect"]);
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "list": {
      const raw = await ctx.backend.listBranches(i);
      const items = listOf(raw, "branches").map((b) => {
        const r = rec(b);
        return { name: r.name ?? b, parent: r.parent ?? null, snapshot_id: r.snapshotID ?? null, data_state_at: r.dataStateAt ?? null, snapshots: r.numSnapshots ?? null, protected: r.protected ?? null };
      });
      return ok({ branches: items });
    }
    case "create": {
      const name = str(args, "branch", true)!;
      const raw = await ctx.backend.createBranch(i, name, str(args, "base_branch"), str(args, "snapshot_id"));
      return ok({ branch: name, created: true, result: raw });
    }
    case "delete": {
      const name = str(args, "branch", true)!;
      await ctx.backend.deleteBranch(i, name);
      return ok({ branch: name, deleted: true });
    }
    case "log": {
      const name = str(args, "branch", true)!;
      const raw = await ctx.backend.branchLog(i, name);
      return ok({ branch: name, log: listOf(raw, "log").map(snapshotSummary) });
    }
    case "protect": {
      const name = assertId("branch", str(args, "branch", true)!);
      const body: Rec = {};
      const prot = bool(args, "protected");
      if (prot !== undefined) body.protected = prot;
      if (args.protection_duration_minutes !== undefined) {
        body.protectionDurationMinutes = int(args, "protection_duration_minutes", 0, 0, 525_600);
      }
      const deleteAt = str(args, "delete_at");
      if (deleteAt) body.deleteAt = deleteAt;
      if (Object.keys(body).length === 0) throw new ToolError("pass protected, protection_duration_minutes, or delete_at");
      const raw = await ctx.backend.engine(i, "patch", V5_ENGINE.branch(name), body);
      return ok({ branch: name, result: raw });
    }
    default: {
      localOnly(ctx, "bind_worktree");
      const path = str(args, "worktree_path", true)!;
      const git = await ctx.backend.gitBranch(path);
      const name = str(args, "branch") ?? dblabBranchName(git);
      const raw = await ctx.backend.listBranches(i);
      const exists = listOf(raw, "branches").some((b) => (rec(b).name ?? b) === name);
      if (!exists) await ctx.backend.createBranch(i, name, str(args, "base_branch"), str(args, "snapshot_id"));
      return ok({
        branch: name,
        git_branch: git,
        created: !exists,
        env: { PGAI_DBLAB_PROJECT: str(args, "project"), PGAI_DBLAB_BRANCH: name },
        next: "dblab_clone action=create branch=" + name,
      });
    }
  }
}

async function toolClone(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["list", "status", "create", "reset", "destroy", "protect"]);
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "list":
      return ok({ clones: listOf(await ctx.backend.listClones(i), "clones").map(cloneSummary) });
    case "status":
      return ok({ clone: cloneSummary(await ctx.backend.getClone(i, str(args, "clone_id", true)!)) });
    case "create": {
      const parent = str(args, "parent_clone_id");
      const dbUser = str(args, "db_user");
      const dbPassword = str(args, "db_password");
      if (Boolean(dbUser) !== Boolean(dbPassword)) throw new ToolError("db_user and db_password go together");
      if (parent) {
        const name = str(args, "clone_id");
        const count = args.count !== undefined ? int(args, "count", 1, 1, 100) : name ? undefined : 1;
        const templateDb = str(args, "template_db");
        const targetDb = str(args, "target_db");
        const data: Rec = {};
        if (name) data.name = name;
        if (count !== undefined) data.count = count;
        if (templateDb) data.templateDb = templateDb;
        if (targetDb) data.targetDb = targetDb;
        const raw = await ctx.backend.engine(i, "post", V5_ENGINE.subclone(parent), data);
        const rawObj = rec(raw);
        if (Array.isArray(rawObj.subclones)) {
          const subclones = (rawObj.subclones as unknown[]).map((s) => subcloneSummary(s, parent));
          const warnings = Array.isArray(rawObj.warnings) ? rawObj.warnings.map(String) : undefined;
          const first = subclones[0] ?? { parent_clone_id: parent };
          return ok({
            clone: first,
            subclones,
            ...(warnings && warnings.length ? { warnings } : {}),
            subclone: true,
          });
        }
        return ok({ clone: { ...cloneSummary(raw), parent_clone_id: parent }, subclone: true });
      }
      const raw = await ctx.backend.createClone(i, {
        cloneId: str(args, "clone_id"), branch: str(args, "branch"), snapshotId: str(args, "snapshot_id"),
        dbUser, dbPassword, isProtected: bool(args, "protected"),
      });
      return ok({ clone: cloneSummary(raw) });
    }
    case "reset": {
      const id = str(args, "clone_id", true)!;
      await ctx.backend.resetClone(i, id, str(args, "snapshot_id"));
      return ok({ clone_id: id, reset: true, snapshot_id: str(args, "snapshot_id") ?? "latest" });
    }
    case "protect": {
      const id = assertId("clone id", str(args, "clone_id", true)!);
      const prot = bool(args, "protected");
      if (prot === undefined) throw new ToolError("protected (boolean) is required for clone protect");
      const body: Rec = { protected: prot };
      if (args.protection_duration_minutes !== undefined) {
        body.protectionDurationMinutes = int(args, "protection_duration_minutes", 0, 0, 525_600);
      }
      const raw = await ctx.backend.engine(i, "patch", V5_ENGINE.clone(id), body);
      return ok({ clone: cloneSummary(raw) });
    }
    default: {
      const id = str(args, "clone_id", true)!;
      await ctx.backend.destroyClone(i, id);
      return ok({ clone_id: id, destroyed: true });
    }
  }
}

function snapshotIdOf(raw: unknown): string | null {
  const r = rec(raw);
  const id = r.snapshotID ?? r.snapshot_id ?? r.id;
  return typeof id === "string" && id ? id : null;
}

function defaultCheckpointName(now: () => number, prefix = "cp"): string {
  const d = new Date(now());
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${prefix}-${d.getUTCFullYear()}${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())}-${pad(d.getUTCHours())}${pad(d.getUTCMinutes())}${pad(d.getUTCSeconds())}`;
}

function checkpointNameOf(raw: unknown): string | null {
  const r = rec(raw);
  const id = r.name ?? r.checkpointId ?? r.checkpoint_id ?? r.id ?? r.snapshotId ?? r.snapshotID ?? r.snapshot_id;
  return typeof id === "string" && id ? id : null;
}

function checkpointSummary(raw: unknown): Rec {
  const c = rec(raw);
  return {
    id: c.name ?? c.id ?? c.snapshotId ?? c.snapshotID ?? null,
    name: c.name ?? null,
    snapshot_id: c.snapshotId ?? c.snapshotID ?? c.snapshot_id ?? null,
    clone_id: c.cloneId ?? c.clone_id ?? null,
    created_at: c.createdAt ?? c.created_at ?? null,
    data_state_at: c.dataStateAt ?? c.data_state_at ?? null,
    message: c.message ?? null,
    auto: c.auto ?? null,
    duration_ms: c.durationMs ?? c.duration_ms ?? null,
  };
}

async function toolCheckpoint(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["create", "list", "rewind", "delete"]);
  const i = await instanceFor(ctx, args);
  const now = ctx.now ?? Date.now;
  switch (a) {
    case "create": {
      const clone = str(args, "clone_id", true)!;
      const requestedName = str(args, "name") ?? str(args, "checkpoint_id") ?? defaultCheckpointName(now);
      const message = str(args, "message");
      const t0 = now();
      const raw = await ctx.backend.engine(i, "post", V5_ENGINE.checkpointCreate(clone), {
        name: requestedName,
        ...(message ? { message } : {}),
      });
      const r = rec(raw);
      const id = checkpointNameOf(raw);
      if (!id) throw new ToolError("the engine returned no checkpoint id", undefined, { result: raw });
      return ok({
        checkpoint_id: id,
        name: r.name ?? id,
        snapshot_id: r.snapshotId ?? r.snapshot_id ?? null,
        clone_id: clone,
        ms: typeof r.durationMs === "number" ? r.durationMs : now() - t0,
      });
    }
    case "list": {
      const clone = str(args, "clone_id", true)!;
      const raw = await ctx.backend.engine(i, "get", V5_ENGINE.checkpointList(clone));
      const items = Array.isArray(raw) ? raw : listOf(raw, "checkpoints");
      return ok({ clone_id: clone, checkpoints: items.map(checkpointSummary) });
    }
    case "rewind": {
      const clone = str(args, "clone_id", true)!;
      const name = str(args, "name") ?? str(args, "checkpoint_id", true)!;
      const t0 = now();
      const raw = rec(await ctx.backend.engine(i, "post", V5_ENGINE.checkpointRewind(clone, name), {}));
      return ok({
        clone_id: clone,
        checkpoint_id: name,
        rewound: true,
        dsn_stable: true,
        dsn: stripDsnPassword(raw.dsn),
        ms: typeof raw.rewindDurationMs === "number" ? raw.rewindDurationMs : now() - t0,
      });
    }
    default: {
      const clone = str(args, "clone_id", true)!;
      const name = str(args, "name") ?? str(args, "checkpoint_id", true)!;
      await ctx.backend.engine(i, "delete", V5_ENGINE.checkpointDelete(clone, name));
      return ok({ clone_id: clone, checkpoint_id: name, deleted: true });
    }
  }
}

const MCP_BLOCKING_LOCK_MODES = new Set([
  "accessexclusivelock", "exclusivelock", "sharerowexclusivelock", "sharelock",
  "access exclusive", "exclusive", "share row exclusive", "share",
]);

const DEFAULT_MAX_BLOCKING_LOCK_MS = 500;

export function normalizeObserved(raw: unknown): {
  verdict: Verdict | null;
  succeeded: boolean | null;
  exit_code: number | null;
  locks: unknown[];
  rewrites: unknown[];
  hazards: unknown[];
  invalid_constraints: unknown[];
  data_loss: unknown[];
  error: unknown;
  summary: unknown;
  duration_ms: unknown;
} {
  const r = rec(raw);
  const rawV = String(r.verdict ?? "").trim().toLowerCase();
  let verdict: Verdict | null =
    rawV === "safe" || rawV === "pass"
      ? "safe"
      : rawV === "risky" || rawV === "warn" || rawV === "warning"
        ? "risky"
        : rawV === "dangerous" || rawV === "fail" || rawV === "error"
          ? "dangerous"
          : rawV !== ""
            ? "dangerous"
            : null;

  const succeeded = typeof r.succeeded === "boolean" ? r.succeeded : null;
  const exitCode = typeof r.exit_code === "number" ? r.exit_code : typeof r.exitCode === "number" ? r.exitCode : null;
  const locks = Array.isArray(r.locks) ? r.locks : [];
  const rewrites = Array.isArray(r.rewrites) ? r.rewrites : [];
  const hazards = Array.isArray(r.hazards) ? r.hazards : [];
  const invalidConstraints = Array.isArray(r.invalid_constraints)
    ? r.invalid_constraints
    : Array.isArray(r.invalidConstraints)
      ? r.invalidConstraints
      : [];
  const dataLoss = Array.isArray(r.data_loss) ? r.data_loss : [];
  const err = r.error ?? null;
  const summary = r.summary ?? null;

  if (succeeded === false || (exitCode !== null && exitCode !== 0) || err !== null || dataLoss.length > 0) {
    verdict = worstVerdict(verdict, "dangerous");
  }
  for (const h of hazards) {
    const sev = String(rec(h).severity ?? "").toLowerCase();
    if (sev === "error") verdict = worstVerdict(verdict, "dangerous");
    else if (sev === "warning") verdict = worstVerdict(verdict, "risky");
  }
  if (rewrites.length > 0 || invalidConstraints.length > 0) {
    verdict = worstVerdict(verdict, "risky");
  }
  for (const l of locks) {
    const lr = rec(l);
    const mode = String(lr.lock_mode ?? lr.lockMode ?? lr.mode ?? "").toLowerCase();
    const blocking = !mode || MCP_BLOCKING_LOCK_MODES.has(mode);
    const dur = Math.max(
      Number(lr.duration_ms ?? lr.held_ms ?? lr.durationMs ?? lr.heldMs ?? 0) || 0,
      Number(lr.max_duration_ms ?? lr.maxDurationMs ?? 0) || 0,
    );
    if (blocking && dur > DEFAULT_MAX_BLOCKING_LOCK_MS) {
      verdict = worstVerdict(verdict, "dangerous");
    }
  }
  if (verdict === null && succeeded !== true) {
    verdict = "dangerous";
  }

  return {
    verdict,
    succeeded,
    exit_code: exitCode,
    locks,
    rewrites,
    hazards,
    invalid_constraints: invalidConstraints,
    data_loss: dataLoss,
    error: err,
    summary,
    duration_ms: r.execution_time_ms ?? r.duration_ms ?? null,
  };
}

async function toolVerifyMigration(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const i = await instanceFor(ctx, args);
  const mode = str(args, "mode") ?? "verify";
  if (mode !== "verify" && mode !== "analyze") {
    throw new ToolError("mode must be verify or analyze");
  }
  const sql = str(args, "sql", true)!;
  const findings = staticMigrationFindings(sql);
  const staticVerdict = worstVerdict(...findings.map((f) => f.severity));

  if (mode === "analyze") {
    const raw = await ctx.backend.engine(i, "post", V5_ENGINE.migrationAnalyze(), { sql });
    const rawRec = rec(raw);
    const payload = rawRec.data && typeof rawRec.data === "object" && !Array.isArray(rawRec.data) ? rawRec.data : raw;
    const observed = normalizeObserved(payload);
    const verdict = worstVerdict(staticVerdict, observed.verdict);
    return ok({
      mode: "analyze",
      verdict,
      analysis: payload,
      observed,
      static_findings: findings,
      next: verdict === "safe" ? "looks safe statically; run mode=verify on a clone before shipping" : "review findings and apply fixes",
    });
  }

  const clone = str(args, "clone_id", true)!;
  const rewind = bool(args, "rewind") ?? true;

  const ckName = defaultCheckpointName(ctx.now ?? Date.now, "pre-mig");
  const cpRaw = await ctx.backend.engine(i, "post", V5_ENGINE.checkpointCreate(clone), {
    name: ckName,
    message: "pre-migration (dblab_verify_migration)",
    auto: true,
  });
  const ck = checkpointNameOf(cpRaw);
  if (!ck) throw new ToolError("could not checkpoint the clone before the migration");

  // 1. Observe. A 409 means another verification runs on this clone and ours never ran.
  let observed: ReturnType<typeof normalizeObserved> | null = null;
  let error: string | null = null;
  let otherRunActive = false;
  try {
    const raw = await ctx.backend.engine(i, "post", V5_ENGINE.migrationVerify(clone), { sql });
    const rawRec = rec(raw);
    observed = normalizeObserved(rawRec.data && typeof rawRec.data === "object" && !Array.isArray(rawRec.data) ? rawRec.data : raw);
  } catch (err) {
    // Direct engine: EngineToolError with the body. Platform (sync and job): the last
    // "[engine_error_NNN]" in the message, without the body. The HTTP status of the
    // Platform is not the engine status: the sync route sends an engine 409 or 422 as 500.
    const message = err instanceof Error ? err.message : String(err);
    const status =
      err instanceof EngineToolError ? err.httpStatus
        : Number([...message.matchAll(/\[engine_error_(\d{3})\]/g)].pop()?.[1]) || null;
    if (status === 422) {
      // 422 is the engine's CHECK_FAILED verdict: the migration ran and failed the check.
      const bodyObj = err instanceof EngineToolError ? rec(err.responseBody) : {};
      const payload = rec(bodyObj.data && typeof bodyObj.data === "object" && !Array.isArray(bodyObj.data) ? bodyObj.data : bodyObj);
      observed = normalizeObserved(
        "verdict" in payload || "succeeded" in payload
          ? payload
          : { verdict: "dangerous", summary: "the engine failed the migration check (HTTP 422); its reply has no details" }
      );
    } else {
      error = message;
      otherRunActive = status === 409;
    }
  }

  // 2. Rewind, unless the caller keeps the result or another run owns the clone.
  let didRewind = false;
  let rewindError: string | null = null;
  if (rewind && !otherRunActive) {
    try {
      await ctx.backend.engine(i, "post", V5_ENGINE.checkpointRewind(clone, ck), {});
      didRewind = true;
    } catch (err) {
      rewindError = err instanceof Error ? err.message : String(err);
    }
  }

  // 3. Delete the checkpoint only when nothing needs it: after a good rewind, or when our migration never ran.
  //    Keep it with rewind=false (the caller may rewind later) and after a failed rewind (recovery point).
  const keepCheckpoint = !didRewind && !otherRunActive;
  if (!keepCheckpoint) {
    await ctx.backend.engine(i, "delete", V5_ENGINE.checkpointDelete(clone, ck)).catch(() => {});
  }

  // 4. Reply. Without an observed result the verdict is never "safe".
  const verdict = worstVerdict(staticVerdict, observed ? observed.verdict : "risky");
  const body = {
    verdict,
    observed,
    static_findings: findings,
    ...(keepCheckpoint ? { checkpoint_id: ck } : {}),
    rewound: didRewind,
    ...(rewindError ? { rewind_error: rewindError } : {}),
    next: rewindError
      ? "retry rewind using checkpoint_id"
      : !observed
        ? "fix the observer error, run again"
        : verdict === "safe" ? "ship it" : "apply the fixes, run again",
  };
  const cloneState = rewindError
    ? "rewind failed: the pre-migration checkpoint was kept; check the clone and retry rewind using checkpoint_id"
    : otherRunActive
      ? "another migration verification is currently running on this clone; retry once it finishes"
      : didRewind
        ? "the clone was rewound"
        : "the clone was not rewound (rewind=false); checkpoint_id is the pre-migration state";
  if (error) {
    const msg = rewindError ? `migration observer failed: ${error}; rewind failed: ${rewindError}` : `migration observer failed: ${error}`;
    return fail(msg, `static findings are below; ${cloneState}`, body);
  }
  if (rewindError) {
    return fail(`checkpoint rewind failed after migration verification: ${rewindError}`, `the migration result is below; ${cloneState}`, body);
  }
  return ok(body);
}

function mapDiffChange(c: unknown): SchemaChange["change"] {
  const s = String(c ?? "altered").toLowerCase();
  if (s === "added" || s === "dropped" || s === "altered" || s === "renamed") return s;
  if (s === "removed") return "dropped";
  return "altered";
}

function schemaChangesFromGoDiff(sd: Rec): SchemaChange[] {
  const out: SchemaChange[] = [];
  for (const sc of listOf(sd, "schemas")) {
    const r = rec(sc);
    out.push({ change: mapDiffChange(r.change), object: "schema", name: String(r.name ?? "") });
  }
  for (const t of listOf(sd, "tables")) {
    const tr = rec(t);
    const schema = typeof tr.schema === "string" ? tr.schema : "public";
    const name = String(tr.name ?? "");
    const change = mapDiffChange(tr.change);
    if (change === "added" || change === "dropped") {
      out.push({ change, object: "table", schema, name });
    }
    for (const col of listOf(tr, "columns")) {
      const cr = rec(col);
      const src = rec(cr.source);
      const dst = rec(cr.target);
      out.push({
        change: mapDiffChange(cr.change),
        object: "column",
        schema,
        name,
        column: String(cr.name ?? ""),
        from: src.type,
        to: dst.type,
        nullable: typeof dst.notNull === "boolean" ? !dst.notNull : undefined,
        has_default: typeof dst.default === "string" ? dst.default.length > 0 : undefined,
      });
    }
    for (const idx of listOf(tr, "indexes")) {
      const ir = rec(idx);
      out.push({ change: mapDiffChange(ir.change), object: "index", schema, name: String(ir.name ?? "") });
    }
    for (const con of listOf(tr, "constraints")) {
      const cr = rec(con);
      out.push({ change: mapDiffChange(cr.change), object: "constraint", schema, name: String(cr.name ?? "") });
    }
    for (const pol of listOf(tr, "policies")) {
      const pr = rec(pol);
      out.push({ change: mapDiffChange(pr.change), object: "policy", schema, name });
    }
  }
  for (const v of listOf(sd, "views")) {
    const vr = rec(v);
    out.push({
      change: mapDiffChange(vr.change),
      object: "view",
      schema: typeof vr.schema === "string" ? vr.schema : "public",
      name: String(vr.name ?? ""),
    });
  }
  for (const f of listOf(sd, "functions")) {
    const fr = rec(f);
    out.push({
      change: mapDiffChange(fr.change),
      object: "function",
      schema: typeof fr.schema === "string" ? fr.schema : "public",
      name: String(fr.name ?? ""),
    });
  }
  for (const e of listOf(sd, "enums")) {
    const er = rec(e);
    out.push({
      change: mapDiffChange(er.change),
      object: "type",
      schema: typeof er.schema === "string" ? er.schema : "public",
      name: String(er.name ?? ""),
    });
  }
  return out;
}

async function toolDiff(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const i = await instanceFor(ctx, args);
  const from = str(args, "from", true)!;
  const to = str(args, "to", true)!;
  const scope = str(args, "scope") ?? "schema";
  if (!["schema", "data", "both"].includes(scope)) throw new ToolError("scope must be schema, data, or both");
  const exposed = Array.isArray(args.exposed_schemas) ? (args.exposed_schemas as unknown[]).map(String) : ["public"];

  const reqBody: Rec = {
    includeData: scope === "data" || scope === "both",
    includePostgREST: true,
    postgrestSchemas: exposed,
  };

  const explicitSourceBranch = str(args, "source_branch");
  if (explicitSourceBranch) {
    reqBody.sourceBranch = explicitSourceBranch;
  } else if (from.startsWith("branch:")) {
    reqBody.sourceBranch = from.slice("branch:".length);
  } else if (from.startsWith("clone:")) {
    reqBody.sourceCloneId = from.slice("clone:".length);
  } else {
    reqBody.sourceCloneId = from;
  }

  const explicitCheckpoint = str(args, "savepoint_name") ?? str(args, "checkpoint_name");
  const explicitTargetBranch = str(args, "target_branch");
  if (explicitCheckpoint) {
    reqBody.checkpointName = explicitCheckpoint;
    if (explicitTargetBranch) reqBody.targetBranch = explicitTargetBranch;
  } else if (explicitTargetBranch) {
    reqBody.targetBranch = explicitTargetBranch;
  } else if (to.startsWith("savepoint:")) {
    reqBody.checkpointName = to.slice("savepoint:".length);
  } else if (to.startsWith("checkpoint:")) {
    reqBody.checkpointName = to.slice("checkpoint:".length);
  } else if (to.startsWith("branch:")) {
    reqBody.targetBranch = to.slice("branch:".length);
  } else if (to.startsWith("clone:")) {
    reqBody.targetCloneId = to.slice("clone:".length);
  } else if (to.includes("@")) {
    reqBody.checkpointName = to;
  } else {
    reqBody.targetCloneId = to;
  }

  const raw = rec(await ctx.backend.engine(i, "post", V5_ENGINE.diff(), reqBody));
  const hasGoSchemaDiff = raw.schemaDiff && typeof raw.schemaDiff === "object" && !Array.isArray(raw.schemaDiff);
  const schema = hasGoSchemaDiff
    ? schemaChangesFromGoDiff(rec(raw.schemaDiff))
    : ((Array.isArray(raw.schema) ? raw.schema : []) as SchemaChange[]);
  const data = Array.isArray(raw.dataDeltas)
    ? raw.dataDeltas
    : Array.isArray(raw.data)
      ? raw.data
      : [];
  const engineWarnings = Array.isArray(raw.postgrestWarnings)
    ? (raw.postgrestWarnings as unknown[]).map((w): BreakingWarning & { code?: string } => {
        const wr = rec(w);
        return {
          level: String(wr.severity ?? "").toLowerCase() === "breaking" ? "breaking" : "warning",
          ...(typeof wr.code === "string" && wr.code ? { code: wr.code } : {}),
          object: String(wr.object ?? ""),
          message: String(wr.message ?? ""),
        };
      })
    : null;
  const warnings = engineWarnings ?? postgrestBreakingChanges(schema, exposed);
  const migrationSql = typeof raw.migrationSQL === "string" ? raw.migrationSQL : typeof raw.migration_sql === "string" ? raw.migration_sql : null;

  return ok({
    from, to, scope,
    schema_changes: schema.length,
    schema,
    data,
    migration_sql: migrationSql,
    summary: raw.summary ?? null,
    postgrest: { exposed_schemas: exposed, breaking: warnings.filter((w) => w.level === "breaking").length, warnings },
  });
}

const APP_CONTAINER_IMAGE_RE = /^[A-Za-z0-9][A-Za-z0-9._:@/-]{0,255}$/;

async function toolSupabase(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["start", "status", "stop", "auth_as", "inbox"]);
  const i = await instanceFor(ctx, args);
  const clone = str(args, "clone_id", true)!;
  const path = V5_ENGINE.supabase(clone);
  const stackSummary = (raw: unknown) => {
    const r = rec(raw);
    const urls = rec(r.urls);
    return {
      tier: r.tier ?? r.profile ?? null,
      status: r.status ?? r.state ?? null,
      pii_isolated: r.pii_isolated ?? r.piiIsolated ?? r.network_isolated ?? r.networkIsolated ?? null,
      app_container_image: r.app_container_image ?? r.appContainerImage ?? null,
      app_url: r.app_url ?? r.appUrl ?? urls.app ?? null,
      network_name: r.network_name ?? r.networkName ?? r.internal_network ?? r.internalNetwork ?? null,
      egress_blocked: r.egress_blocked ?? r.egressBlocked ?? r.network_isolated ?? r.networkIsolated ?? null,
      api_url: r.api_url ?? r.apiUrl ?? urls.api ?? null,
      rest_url: r.rest_url ?? r.restUrl ?? urls.rest ?? null,
      auth_url: r.auth_url ?? r.authUrl ?? urls.auth ?? null,
      studio_url: r.studio_url ?? r.studioUrl ?? urls.studio ?? null,
      mailpit_url: r.mailpit_url ?? r.mailpitUrl ?? urls.mailpitUi ?? urls.mailpit_ui ?? null,
      anon_key: r.anon_key ?? r.anonKey ?? null,
    };
  };
  switch (a) {
    case "start": {
      const tier = str(args, "tier") ?? "api";
      if (!["db", "api", "full"].includes(tier)) throw new ToolError("tier must be db, api, or full");
      const piiIsolated = bool(args, "pii_isolated");
      const appContainerImage = str(args, "app_container_image");
      if (appContainerImage !== undefined && (!APP_CONTAINER_IMAGE_RE.test(appContainerImage) || appContainerImage.includes(".."))) {
        throw new ToolError("app_container_image must be a valid container image reference");
      }
      const payload: Rec = { profile: tier };
      if (piiIsolated !== undefined) {
        payload.piiIsolated = piiIsolated;
        if (piiIsolated) payload.networkIsolation = "pii_isolated";
      }
      if (appContainerImage !== undefined) payload.appContainerImage = appContainerImage;
      return ok({ stack: stackSummary(await ctx.backend.engine(i, "post", path, payload)) });
    }
    case "status":
      return ok({ stack: stackSummary(await ctx.backend.engine(i, "get", path)) });
    case "stop":
      await ctx.backend.engine(i, "delete", path);
      return ok({ clone_id: clone, stopped: true });
    case "auth_as": {
      const sub = str(args, "user_id");
      const email = str(args, "email");
      if (!sub && !email) throw new ToolError("user_id or email is required");
      const role = str(args, "role") ?? "authenticated";
      const ttl = int(args, "ttl_s", 3600, 60, 86_400);
      const extraClaims = plainObject(args, "claims");
      const iat = Math.floor((ctx.now ?? Date.now)() / 1000);
      const payload = {
        ...(extraClaims ?? {}),
        aud: "authenticated", iss: "dblab-supabase", role, iat, exp: iat + ttl,
        ...(sub ? { sub } : {}), ...(email ? { email } : {}),
      };
      const reqBody: Rec = {
        ...(sub ? { userId: sub } : {}),
        ...(email ? { email } : {}),
        role,
        ttlSeconds: ttl,
      };
      if (extraClaims) {
        const appMeta = extraClaims.app_metadata ?? extraClaims.appMetadata;
        const userMeta = extraClaims.user_metadata ?? extraClaims.userMetadata;
        if (appMeta && typeof appMeta === "object" && !Array.isArray(appMeta)) {
          reqBody.appMetadata = appMeta;
        } else if (!userMeta) {
          reqBody.appMetadata = extraClaims;
        }
        if (userMeta && typeof userMeta === "object" && !Array.isArray(userMeta)) {
          reqBody.userMetadata = userMeta;
        }
      }
      const st = rec(await ctx.backend.engine(i, "post", V5_ENGINE.supabaseAuthAs(clone), reqBody));
      let jwt =
        (typeof st.token === "string" && st.token ? st.token : "") ||
        (typeof st.jwt === "string" && st.jwt ? st.jwt : "");
      if (!jwt) {
        const secret = typeof st.jwt_secret === "string" ? st.jwt_secret : typeof st.jwtSecret === "string" ? st.jwtSecret : "";
        if (!secret) throw new ToolError("the stack reports no jwt secret", "start it with tier api or full");
        jwt = signJwtHs256(payload, secret);
      }
      const claimsOut = st.claims && typeof st.claims === "object" ? st.claims : payload;
      const anonKey = typeof st.anonKey === "string" ? st.anonKey : typeof st.anon_key === "string" ? st.anon_key : undefined;
      const headersOut = st.headers && typeof st.headers === "object"
        ? st.headers
        : { Authorization: `Bearer ${jwt}`, ...(anonKey ? { apikey: anonKey } : {}) };
      return ok({
        jwt,
        claims: claimsOut,
        rls_session_sql: typeof st.rlsSessionSql === "string" ? st.rlsSessionSql : typeof st.rls_session_sql === "string" ? st.rls_session_sql : null,
        api_url: st.api_url ?? st.apiUrl ?? rec(st.urls).api ?? null,
        expires_at:
          typeof st.expiresAt === "string"
            ? st.expiresAt
            : typeof st.expires_at === "string"
              ? st.expires_at
              : new Date((iat + ttl) * 1000).toISOString(),
        headers: headersOut,
        next: "call the API with these headers, or joe_explain jwt_claims=<claims> for the plan under RLS",
      });
    }
    default: {
      const limit = int(args, "limit", 10, 1, 50);
      const msgs = mailpitSummary(await ctx.backend.engine(i, "get", V5_ENGINE.supabaseInbox(clone, limit)), str(args, "email"));
      return ok({ messages: msgs.slice(0, limit), count: msgs.length });
    }
  }
}

function joeTarget(args: Rec): JoeTarget {
  const instanceId = str(args, "instance_id");
  const project = str(args, "project");
  const cloneId = str(args, "clone_id");
  if (!instanceId && !project && !cloneId) throw new ToolError("project, instance_id, clone_id, or dsn is required");
  return cloneId ? { instanceId, project, cloneId } : { instanceId, project };
}

function joeOutcome(run: JoeRun): { plan: unknown; error: string | null; permalink: string | null } {
  const o = run.output;
  if (run.budgetExpired || !o) {
    throw new ToolError(`joe is still running command ${run.commandId}`, `pgai joe result ${run.commandId}`);
  }
  return {
    plan: o.plan_execution_json ?? o.plan_json ?? null,
    error: o.status === "error" ? String(o.error ?? "joe error") : null,
    permalink: o.console_url ?? null,
  };
}

async function toolExplain(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const query = assertSingleStatement(str(args, "query", true)!);
  const cold = int(args, "cold_passes", 1, 0, 10);
  const warm = int(args, "warm_passes", 2, 0, 10);
  if (cold + warm < 1) throw new ToolError("need at least one pass");
  const dsn = str(args, "dsn");
  const cloneId = str(args, "clone_id");
  const claims = plainObject(args, "jwt_claims");
  const passes: PassResult[] = [];
  let lastPlan: unknown = null;
  if (dsn) {
    localOnly(ctx, "dsn");
    let effectiveDsn = dsn;
    if (cloneId) {
      const i = await instanceFor(ctx, args);
      effectiveDsn = await assertDsnMatchesClone(ctx, i, cloneId, dsn);
    } else if (process.env.PGAI_ALLOW_UNBOUND_DSN !== "1") {
      throw new ToolError(
        "clone_id is required when passing dsn (so DSN host/port can be verified against a DBLab clone)",
        "pass clone_id alongside dsn, or set PGAI_ALLOW_UNBOUND_DSN=1 to explicitly allow unbound local DSNs",
      );
    }
    for (let n = 0; n < cold + warm; n++) {
      const plan = await explainOnDsn(ctx, effectiveDsn, query, claims, str(args, "role"));
      passes.push({ pass: n < cold ? "cold" : "warm", ...planMetrics(plan) });
      lastPlan = plan;
    }
  } else {
    if (claims) throw new ToolError("jwt_claims needs dsn", "pass the clone DSN (local surface) to run under RLS");
    const target = joeTarget(args);
    for (let n = 0; n < cold + warm; n++) {
      const r = joeOutcome(await ctx.backend.joe("explain", target, query));
      if (r.error) throw new ToolError(r.error, undefined, { permalink: r.permalink });
      passes.push({ pass: n < cold ? "cold" : "warm", ...planMetrics(r.plan), permalink: r.permalink });
      lastPlan = r.plan;
    }
  }
  const med = (k: "cold" | "warm") => {
    const xs = passes.filter((p) => p.pass === k).map((p) => p.execution_ms ?? NaN).filter(Number.isFinite).sort((a, b) => a - b);
    return xs.length ? xs[Math.floor((xs.length - 1) / 2)] : null;
  };
  return ok({
    passes,
    cold_ms: med("cold"),
    warm_ms: med("warm"),
    outline: planOutline(lastPlan),
    plan: bool(args, "include_plan") ? lastPlan : null,
    plan_visualizer_url: PGPRISM_URL,
    rls: claims ? { role: str(args, "role") ?? "authenticated", claims } : null,
    note: "cold = first run on this session; joe_optimize rewinds for a real cold start",
  });
}

async function toolExec(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const sql = str(args, "sql", true)!;
  const dsn = str(args, "dsn");
  const cloneId = str(args, "clone_id");
  const now = ctx.now ?? Date.now;
  if (dsn) {
    localOnly(ctx, "dsn");
    let effectiveDsn = dsn;
    if (cloneId) {
      const i = await instanceFor(ctx, args);
      effectiveDsn = await assertDsnMatchesClone(ctx, i, cloneId, dsn);
    } else if (process.env.PGAI_ALLOW_UNBOUND_DSN !== "1") {
      throw new ToolError(
        "clone_id is required when passing dsn (so DSN host/port can be verified against a DBLab clone)",
        "pass clone_id alongside dsn, or set PGAI_ALLOW_UNBOUND_DSN=1 to explicitly allow unbound local DSNs",
      );
    }
    const t0 = now();
    const r = await withClient(ctx, effectiveDsn, (c) => c.query(sql));
    return ok({ ms: now() - t0, rows: r.rowCount ?? r.rows.length, dsn: maskDsn(effectiveDsn) });
  }
  const run = await ctx.backend.joe("exec", joeTarget(args), sql);
  const o = joeOutcome(run);
  if (o.error) throw new ToolError(o.error, undefined, { permalink: o.permalink });
  return ok({ command_id: run.commandId, response: run.output?.response ?? null, permalink: o.permalink });
}

function parseCandidates(raw: unknown): Candidate[] {
  if (!Array.isArray(raw) || raw.length === 0) throw new ToolError("candidates: give at least one {name, sql|query}");
  if (raw.length > MAX_CANDIDATES) throw new ToolError(`at most ${MAX_CANDIDATES} candidates`);
  return raw.map((c, n) => {
    const r = rec(c);
    const name = typeof r.name === "string" && r.name.trim() ? r.name.trim() : `candidate_${n + 1}`;
    const sql = typeof r.sql === "string" && r.sql.trim() ? r.sql.trim() : undefined;
    const query = typeof r.query === "string" && r.query.trim() ? r.query.trim() : undefined;
    if (!sql && !query) throw new ToolError(`candidate ${name}: sql or query is required`);
    return { name, sql, query };
  });
}

/** OptimizeDriver over a DBLab clone: checkpoints are snapshots, rewind is a reset, SQL goes to the DSN. */
export function cloneOptimizeDriver(ctx: DblabMcpContext, instanceId: string, cloneId: string, dsn: string): OptimizeDriver {
  const b = ctx.backend;
  const q = async <T>(fn: (c: SqlClient) => Promise<T>): Promise<T> => {
    const c = await connectWithRetry(ctx, dsn);
    try {
      return await fn(c);
    } finally {
      await c.end().catch(() => {});
    }
  };
  return {
    now: ctx.now,
    async env() {
      const clone = cloneSummary(await b.getClone(instanceId, cloneId));
      return q(async (c) => {
        const r = await c.query(
          "select current_setting('server_version') as v, current_setting('shared_buffers') as sb, current_setting('work_mem') as wm",
        );
        let glibc: string | null = null;
        try {
          const g = await c.query("select datcollversion as g from pg_database where datname = current_database()");
          glibc = (g.rows[0]?.g as string | null) ?? null;
        } catch {
          // pg < 15
        }
        return {
          snapshot_id: (clone.snapshot_id as string | null) ?? null,
          pg_version: (r.rows[0]?.v as string) ?? null,
          glibc_version: glibc,
          shared_buffers: (r.rows[0]?.sb as string) ?? null,
          work_mem: (r.rows[0]?.wm as string) ?? null,
        };
      });
    },
    async checkpoint(label) {
      const id = snapshotIdOf(await b.createSnapshot(instanceId, cloneId, label));
      if (!id) throw new Error("the engine returned no checkpoint id");
      return id;
    },
    async rewind(id) {
      await b.resetClone(instanceId, cloneId, id);
      // Engine clone resets are asynchronous: poll until the recreated clone returns to OK
      // so the next SQL pass or finally rewind never hits a stopping/starting container.
      const deadline = Date.now() + 30_000;
      while (Date.now() < deadline) {
        const st = String(cloneSummary(await b.getClone(instanceId, cloneId)).status ?? "").toUpperCase();
        if (st === "OK" || st === "") return;
        if (st === "FATAL" || st === "ERROR") throw new Error(`clone ${cloneId} entered ${st} during rewind`);
        await new Promise((r) => setTimeout(r, 250));
      }
      throw new Error(`clone ${cloneId} did not return to OK after rewind within 30s`);
    },
    async explain(query) {
      const single = assertSingleStatement(query);
      const plan = await q(async (c) => {
        await c.query("begin");
        try {
          const r = await c.query({ text: EXPLAIN(single), queryMode: "extended" });
          return r.rows[0]?.["QUERY PLAN"] ?? r.rows;
        } finally {
          await c.query("rollback").catch(() => {});
        }
      });
      return { plan };
    },
    async exec(sql) {
      await q((c) => c.query(sql));
    },
    async relationSize(name) {
      return q(async (c) => {
        const r = await c.query("select pg_relation_size(to_regclass($1)) as s", [name]);
        const s = r.rows[0]?.s;
        return s === null || s === undefined ? null : Number(s);
      });
    },
    async dropCheckpoint(id) {
      await b.destroySnapshot(instanceId, id, false);
    },
  };
}

async function toolOptimize(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["run", "format"]);
  if (a === "format") {
    const bundle = plainObject(args, "bundle");
    if (!bundle) throw new ToolError("bundle is required");
    try {
      assertEvidenceBundle(bundle);
    } catch (err) {
      throw new ToolError(`bad bundle: ${err instanceof Error ? err.message : String(err)}`);
    }
    return ok({ markdown: formatBundleMarkdown(bundle) });
  }
  localOnly(ctx, "joe_optimize run");
  const i = await instanceFor(ctx, args);
  const clone = str(args, "clone_id", true)!;
  const dsn = str(args, "dsn", true)!;
  const query = assertSingleStatement(str(args, "query", true)!);
  const candidates = parseCandidates(args.candidates);
  for (const cand of candidates) {
    if (cand.query) assertSingleStatement(cand.query);
  }
  const verifiedDsn = await assertDsnMatchesClone(ctx, i, clone, dsn);
  const bundle = await runOptimizationLoop(cloneOptimizeDriver(ctx, i, clone, verifiedDsn), {
    query,
    candidates,
    coldPasses: int(args, "cold_passes", 1, 0, 10),
    warmPasses: int(args, "warm_passes", 3, 1, 10),
    keepCheckpoints: bool(args, "keep_savepoints") ?? bool(args, "keep_checkpoints"),
  });
  return ok({ bundle });
}

async function toolStatus(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["status", "capabilities", "healthz"]);
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "status":
      return ok({ status: await ctx.backend.engine(i, "get", V5_ENGINE.status()) });
    case "capabilities":
      return ok({ capabilities: await ctx.backend.engine(i, "get", V5_ENGINE.capabilities()) });
    default:
      return ok({ healthz: await ctx.backend.engine(i, "get", V5_ENGINE.healthz()) });
  }
}

async function toolSnapshot(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["list", "get", "create", "destroy", "protect"]);
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "list": {
      const raw = await ctx.backend.listSnapshots(i, str(args, "branch"));
      return ok({ snapshots: listOf(raw, "snapshots").map(snapshotSummary) });
    }
    case "get": {
      const id = assertSnapshotId(str(args, "snapshot_id", true)!);
      const raw = await ctx.backend.engine(i, "get", V5_ENGINE.snapshot(id));
      return ok({ snapshot: snapshotSummary(raw), raw });
    }
    case "create": {
      const cloneId = str(args, "clone_id", true)!;
      const raw = await ctx.backend.createSnapshot(i, cloneId, str(args, "message"));
      return ok({ snapshot: snapshotSummary(raw), created: true });
    }
    case "destroy": {
      const id = assertSnapshotId(str(args, "snapshot_id", true)!);
      await ctx.backend.destroySnapshot(i, id, bool(args, "force"));
      return ok({ snapshot_id: id, destroyed: true });
    }
    default: {
      const id = assertSnapshotId(str(args, "snapshot_id", true)!);
      const body: Rec = {};
      const prot = bool(args, "protected");
      if (prot !== undefined) body.protected = prot;
      if (args.protection_duration_minutes !== undefined) {
        body.protectionDurationMinutes = int(args, "protection_duration_minutes", 0, 0, 525_600);
      }
      const deleteAt = str(args, "delete_at");
      if (deleteAt) body.deleteAt = deleteAt;
      if (Object.keys(body).length === 0) throw new ToolError("pass protected, protection_duration_minutes, or delete_at");
      const raw = await ctx.backend.engine(i, "patch", V5_ENGINE.snapshot(id), body);
      return ok({ snapshot: snapshotSummary(raw), result: raw });
    }
  }
}

async function toolSubclone(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["list", "create", "reset", "delete"]);
  const i = await instanceFor(ctx, args);
  const cloneId = assertId("clone id", str(args, "clone_id", true)!);
  switch (a) {
    case "list": {
      const raw = await ctx.backend.engine(i, "get", V5_ENGINE.subclones(cloneId));
      const items = Array.isArray(raw) ? raw : listOf(raw, "subclones");
      return ok({ clone_id: cloneId, subclones: items.map((s) => subcloneSummary(s, cloneId)) });
    }
    case "create": {
      const data: Rec = {};
      const name = str(args, "name") ?? str(args, "db");
      if (name) data.name = assertId("subclone database", name);
      if (args.count !== undefined) data.count = int(args, "count", 1, 1, 100);
      const templateDb = str(args, "template_db");
      if (templateDb) data.templateDb = templateDb;
      const targetDb = str(args, "target_db");
      if (targetDb) data.targetDb = targetDb;
      if (args.max_relation_files !== undefined) data.maxRelationFiles = int(args, "max_relation_files", 1, 1, 10_000_000);
      const recordSize = str(args, "record_size");
      if (recordSize) data.recordSize = recordSize;
      const raw = await ctx.backend.engine(i, "post", V5_ENGINE.subclone(cloneId), data);
      const rawObj = rec(raw);
      const items = Array.isArray(rawObj.subclones)
        ? (rawObj.subclones as unknown[]).map((s) => subcloneSummary(s, cloneId))
        : [subcloneSummary(raw, cloneId)];
      const warnings = Array.isArray(rawObj.warnings) ? rawObj.warnings.map(String) : undefined;
      return ok({ clone_id: cloneId, subclones: items, ...(warnings && warnings.length ? { warnings } : {}) });
    }
    case "reset": {
      const db = assertId("subclone database", str(args, "db") ?? str(args, "name", true)!);
      const raw = await ctx.backend.engine(i, "post", V5_ENGINE.subcloneReset(cloneId, db), {});
      return ok({ clone_id: cloneId, subclone: subcloneSummary(raw, cloneId), reset: true });
    }
    default: {
      const db = assertId("subclone database", str(args, "db") ?? str(args, "name", true)!);
      await ctx.backend.engine(i, "delete", V5_ENGINE.subcloneDelete(cloneId, db));
      return ok({ clone_id: cloneId, db, deleted: true });
    }
  }
}

async function toolCdc(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["status", "check", "start", "stop", "approve_column"]);
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "status":
      return ok({ cdc: await ctx.backend.engine(i, "get", V5_ENGINE.cdcStatus()) });
    case "check":
    case "start": {
      const body = buildCdcStartBody(
        {
          sourceDsn: str(args, "source_dsn", true)!,
          targetDsn: str(args, "target_dsn", true)!,
          sourcePasswordEnv: str(args, "source_password_env"),
          targetPasswordEnv: str(args, "target_password_env"),
          sourceSslPasswordEnv: str(args, "source_sslpassword_env"),
          targetSslPasswordEnv: str(args, "target_sslpassword_env"),
          slotName: str(args, "slot_name"),
          publicationName: str(args, "publication_name"),
          createPublication: bool(args, "create_publication"),
          createSlot: bool(args, "create_slot"),
          temporarySlot: bool(args, "temporary_slot"),
          forceResync: bool(args, "force_resync"),
          installDdlTrigger: bool(args, "install_ddl_trigger"),
          runInitialCopy: bool(args, "run_initial_copy"),
          startLsn: str(args, "start_lsn"),
          ddlCaptureMode: str(args, "ddl_capture_mode") as CdcDdlMode | undefined,
          maskingConfigYaml: str(args, "masking_config_yaml"),
          maskingConfig: plainObject(args, "masking_config"),
          pool: str(args, "pool"),
        },
        { forbidSecretsInPayload: true },
      );
      const endpoint = a === "check" ? V5_ENGINE.cdcCheck() : V5_ENGINE.cdcStart();
      const res = await ctx.backend.engine(i, "post", endpoint, body);
      return ok(a === "check" ? { preflight: res } : { cdc: res });
    }
    case "stop": {
      const body: Rec = {};
      if (bool(args, "drop_slot")) body.drop_slot = true;
      if (bool(args, "drop_publication")) body.drop_publication = true;
      if (bool(args, "uninstall_ddl_trigger")) body.uninstall_ddl_trigger = true;
      return ok({ cdc: await ctx.backend.engine(i, "post", V5_ENGINE.cdcStop(), body) });
    }
    default: {
      let table = str(args, "table", true)!;
      let column = str(args, "column");
      if (!column && table.includes(".")) {
        const idx = table.lastIndexOf(".");
        column = table.slice(idx + 1).trim();
        table = table.slice(0, idx).trim();
      }
      if (!table || !column) throw new ToolError("table and column are required (or pass table as 'table.column')");
      const body: Rec = { table, column };
      const rule = str(args, "rule");
      if (rule) body.rule = rule;
      const allowUnmasked = bool(args, "allow_unmasked");
      if (allowUnmasked !== undefined) body.allow_unmasked = allowUnmasked;
      const resume = bool(args, "resume");
      if (resume !== undefined) body.resume = resume;
      return ok({ cdc: await ctx.backend.engine(i, "post", V5_ENGINE.cdcApproveColumn(), body) });
    }
  }
}

async function toolMasking(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["validate", "discover", "subset_plan"]);
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "validate": {
      const configYaml = str(args, "config_yaml");
      const configObj = plainObject(args, "config");
      if (!configYaml && !configObj) throw new ToolError("config_yaml or config is required");
      const body: Rec = {};
      if (configYaml) body.config_yaml = configYaml;
      if (configObj) body.config = configObj;
      const schema = plainObject(args, "schema");
      if (schema) body.schema = schema;
      return ok({ report: await ctx.backend.engine(i, "post", V5_ENGINE.maskingValidate(), body) });
    }
    case "discover": {
      const schema = plainObject(args, "schema");
      if (!schema) throw new ToolError("schema is required");
      const body: Rec = { schema };
      const baseYaml = str(args, "base_config_yaml");
      const baseCfg = plainObject(args, "base_config");
      if (baseYaml) body.base_config_yaml = baseYaml;
      if (baseCfg) body.base_config = baseCfg;
      return ok({ discovery: await ctx.backend.engine(i, "post", V5_ENGINE.maskingDiscover(), body) });
    }
    default: {
      const schema = plainObject(args, "schema");
      if (!schema) throw new ToolError("schema is required");
      const configYaml = str(args, "config_yaml");
      const configObj = plainObject(args, "config");
      const subsetting = plainObject(args, "subsetting");
      if (!configYaml && !configObj && !subsetting) throw new ToolError("config_yaml, config, or subsetting is required");
      const body: Rec = { schema };
      if (configYaml) body.config_yaml = configYaml;
      if (configObj) body.config = configObj;
      if (subsetting) body.subsetting = subsetting;
      return ok({ plan: await ctx.backend.engine(i, "post", V5_ENGINE.maskingSubsetPlan(), body) });
    }
  }
}

async function toolPull(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["remotes_list", "remotes_add", "remotes_remove", "manifest", "sync", "push", "abort_receive"]);
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "remotes_list":
      return ok({ remotes: await ctx.backend.engine(i, "get", V5_ENGINE.pullRemotes()) });
    case "remotes_add": {
      const name = assertId("remote", str(args, "name") ?? str(args, "remote", true)!);
      const url = normalizeEngineUrl(str(args, "url", true)!);
      const body: Rec = { name, url };
      const tokenEnv = str(args, "token_env");
      if (tokenEnv) {
        if (!/^[A-Z_][A-Z0-9_]*$/.test(tokenEnv)) throw new ToolError("token_env must be an environment variable name");
        body.token_env = tokenEnv;
      }
      return ok({ remote: await ctx.backend.engine(i, "post", V5_ENGINE.pullRemotes(), body) });
    }
    case "remotes_remove": {
      const name = assertId("remote", str(args, "name") ?? str(args, "remote", true)!);
      await ctx.backend.engine(i, "delete", V5_ENGINE.pullRemote(name));
      return ok({ remote: name, removed: true });
    }
    case "manifest": {
      const branch = assertId("branch", str(args, "branch", true)!);
      return ok({ manifest: await ctx.backend.engine(i, "get", V5_ENGINE.pullManifest(branch)) });
    }
    case "sync": {
      const remote = assertId("remote", str(args, "remote", true)!);
      const branch = assertId("branch", str(args, "branch", true)!);
      const body: Rec = { remote, branch };
      const targetDataset = str(args, "target_dataset");
      if (targetDataset) body.target_dataset = assertDatasetName(targetDataset);
      const snapshot = str(args, "snapshot");
      if (snapshot) body.snapshot = assertSnapshotId(snapshot);
      if (bool(args, "require_masked")) body.require_masked = true;
      if (bool(args, "resume")) body.resume = true;
      if (bool(args, "force")) body.force = true;
      if (bool(args, "skip_intermediaries")) body.skip_intermediaries = true;
      if (bool(args, "dry_run")) body.dry_run = true;
      return ok({ result: await ctx.backend.engine(i, "post", V5_ENGINE.pullSync(), body) });
    }
    case "push": {
      const remote = assertId("remote", str(args, "remote", true)!);
      const branch = assertId("branch", str(args, "branch", true)!);
      const body: Rec = { remote, branch, dry_run: Boolean(bool(args, "dry_run")) };
      const targetDataset = str(args, "target_dataset");
      if (targetDataset) body.target_dataset = assertDatasetName(targetDataset);
      const snapshot = str(args, "snapshot");
      if (snapshot) body.snapshot = assertSnapshotId(snapshot);
      const baseGuid = str(args, "base_guid");
      if (baseGuid) body.base_guid = assertGuid(baseGuid);
      const resumeToken = str(args, "resume_token");
      if (resumeToken) body.resume_token = resumeToken;
      if (bool(args, "require_masked")) body.require_masked = true;
      if (bool(args, "force")) body.force = true;
      if (bool(args, "skip_intermediaries")) body.skip_intermediaries = true;
      return ok({ result: await ctx.backend.engine(i, "post", V5_ENGINE.pullPush(), body) });
    }
    default: {
      const body: Rec = {};
      const targetDataset = str(args, "target_dataset");
      if (targetDataset) body.target_dataset = assertDatasetName(targetDataset);
      return ok({ result: await ctx.backend.engine(i, "post", V5_ENGINE.pullAbortReceive(), body) });
    }
  }
}

async function toolGovernance(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["policy_get", "policy_set", "provenance", "evaluate"]);
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "policy_get":
      return ok({ policy: await ctx.backend.engine(i, "get", V5_ENGINE.governancePolicy()) });
    case "policy_set": {
      const policy = plainObject(args, "policy");
      if (!policy) throw new ToolError("policy object is required");
      return ok({ policy: await ctx.backend.engine(i, "put", V5_ENGINE.governancePolicy(), policy) });
    }
    case "provenance": {
      const id = assertSnapshotId(str(args, "id") ?? str(args, "snapshot_id", true)!);
      return ok({ provenance: await ctx.backend.engine(i, "get", V5_ENGINE.governanceProvenance(id)) });
    }
    default: {
      const evalAction = (str(args, "eval_action", true)!).toLowerCase();
      if (evalAction !== "clone" && evalAction !== "pull") {
        throw new ToolError("eval_action must be clone or pull");
      }
      const body: Rec = { action: evalAction };
      const snap = str(args, "snapshot_id") ?? str(args, "id");
      if (snap) body.snapshotId = assertSnapshotId(snap);
      const user = str(args, "user");
      if (user) body.user = user;
      const agent = str(args, "agent");
      if (agent) body.agent = agent;
      if (args.requested_storage_bytes !== undefined) {
        body.requestedStorageBytes = int(args, "requested_storage_bytes", 0, 0, Number.MAX_SAFE_INTEGER);
      }
      return ok({ decision: await ctx.backend.engine(i, "post", V5_ENGINE.governanceEvaluate(), body) });
    }
  }
}

async function toolJoeSessions(ctx: DblabMcpContext, args: Rec): Promise<McpToolResponse> {
  const a = action(args, ["list", "get", "create", "switch_branch", "delete", "history", "plan", "reset", "format"]);
  if (a === "format") {
    if (args.plan === undefined) throw new ToolError("plan is required");
    if (!str(args, "project")) {
      return ok({ formatted: formatPlan(typeof args.plan === "string" ? args.plan : JSON.stringify(args.plan)) });
    }
    const i = await instanceFor(ctx, args);
    return ok({ formatted: await ctx.backend.engine(i, "post", V5_ENGINE.joeFormat(), { plan: args.plan }) });
  }
  const i = await instanceFor(ctx, args);
  switch (a) {
    case "list": {
      const raw = await ctx.backend.engine(i, "get", V5_ENGINE.joeSessions());
      const sessions = Array.isArray(raw) ? raw : listOf(raw, "sessions");
      return ok({ sessions });
    }
    case "get": {
      const id = assertId("session", str(args, "session_id", true)!);
      return ok({ session: await ctx.backend.engine(i, "get", V5_ENGINE.joeSession(id)) });
    }
    case "create": {
      const cloneId = str(args, "clone_id");
      const snapshotId = str(args, "snapshot_id");
      if (cloneId && snapshotId) throw new ToolError("pass clone_id or snapshot_id, not both");
      const body: Rec = {};
      const name = str(args, "name");
      if (name) body.name = name;
      if (cloneId) body.clone_id = assertId("clone id", cloneId);
      const branch = str(args, "branch");
      if (branch) body.branch = assertId("branch", branch);
      if (snapshotId) body.snapshot_id = assertSnapshotId(snapshotId);
      return ok({ session: await ctx.backend.engine(i, "post", V5_ENGINE.joeSessions(), body) });
    }
    case "switch_branch": {
      const id = assertId("session", str(args, "session_id", true)!);
      const body: Rec = {};
      const branch = str(args, "branch");
      if (branch) body.branch = assertId("branch", branch);
      const cloneId = str(args, "clone_id");
      if (cloneId) body.clone_id = assertId("clone id", cloneId);
      const name = str(args, "name");
      if (name) body.name = name;
      if (Object.keys(body).length === 0) throw new ToolError("pass branch, clone_id, or name");
      return ok({ session: await ctx.backend.engine(i, "patch", V5_ENGINE.joeSession(id), body) });
    }
    case "delete": {
      const id = assertId("session", str(args, "session_id", true)!);
      await ctx.backend.engine(i, "delete", V5_ENGINE.joeSession(id));
      return ok({ session_id: id, deleted: true });
    }
    case "history": {
      const id = assertId("session", str(args, "session_id", true)!);
      const limit = args.limit !== undefined ? int(args, "limit", 50, 1, 1000) : undefined;
      const raw = await ctx.backend.engine(i, "get", V5_ENGINE.joeHistory(id, limit));
      return ok({ session_id: id, history: raw });
    }
    case "plan": {
      const query = str(args, "query", true)!;
      const body: Rec = { query };
      const sessionId = str(args, "session_id");
      if (sessionId) body.session_id = assertId("session", sessionId);
      const cloneId = str(args, "clone_id");
      if (cloneId) body.clone_id = assertId("clone id", cloneId);
      if (args.passes !== undefined) body.passes = int(args, "passes", 1, 1, 10);
      return ok({ reply: await ctx.backend.engine(i, "post", V5_ENGINE.joePlan(), body) });
    }
    default: {
      const id = assertId("session", str(args, "session_id", true)!);
      return ok({ session_id: id, result: await ctx.backend.engine(i, "post", V5_ENGINE.joeReset(), { session_id: id }) });
    }
  }
}

const HANDLERS: Record<string, (ctx: DblabMcpContext, args: Rec) => Promise<McpToolResponse>> = {
  dblab_probe: async (ctx, args) => ok(await runProbe(ctx, args)),
  dblab_branch: toolBranch,
  dblab_clone: toolClone,
  dblab_checkpoint: toolCheckpoint,
  dblab_verify_migration: toolVerifyMigration,
  dblab_diff: toolDiff,
  dblab_supabase: toolSupabase,
  joe_explain: toolExplain,
  joe_exec: toolExec,
  joe_optimize: toolOptimize,
  dblab_status: toolStatus,
  dblab_snapshot: toolSnapshot,
  dblab_subclone: toolSubclone,
  dblab_cdc: toolCdc,
  dblab_masking: toolMasking,
  dblab_pull: toolPull,
  dblab_governance: toolGovernance,
  joe_sessions: toolJoeSessions,
};

/** Dispatch one of the DBLab/Joe tools. Never throws: errors come back as `{"ok":false,...}` + isError. */
export async function handleDblabToolCall(
  req: { params: { name: string; arguments?: Record<string, unknown> } },
  ctx: DblabMcpContext,
): Promise<McpToolResponse> {
  const name = req.params.name;
  const handler = HANDLERS[name];
  if (!handler) return fail(`unknown tool: ${name}`, `tools: ${[...DBLAB_MCP_TOOL_NAMES].join(", ")}`);
  const args = (req.params.arguments ?? {}) as Rec;
  if (typeof args !== "object" || Array.isArray(args)) return fail("arguments must be an object");
  if (ctx.scopes) {
    const need = requiredScope(name, args);
    if (!ctx.scopes.includes(need)) return fail(`insufficient scope: ${name} needs ${need}`, "re-authorize with this scope");
  }
  const argSecrets = collectRequestSecrets(null, args);
  try {
    return await handler(ctx, args);
  } catch (err) {
    if (err instanceof ToolError) {
      return fail(
        scrubEngineText(err.message, argSecrets),
        err.hint ? scrubEngineText(err.hint, argSecrets) : undefined,
        err.extra,
      );
    }
    const message = scrubEngineText(err instanceof Error ? err.message : String(err), argSecrets);
    return fail(message);
  }
}

// ---------------------------------------------------------------------------
// Default backend: Platform DBLab API + Joe + deploy rpcs + pg
// ---------------------------------------------------------------------------

const execFileP = promisify(execFile);

export function createPlatformBackend(p: {
  apiKey: string;
  apiBaseUrl: string;
  orgId?: number;
  orgScope?: OrgScope;
  debug?: boolean;
}): DblabMcpBackend {
  const base = { apiKey: p.apiKey, apiBaseUrl: p.apiBaseUrl, orgScope: p.orgScope, debug: p.debug };
  const cache = new Map<string, Promise<string>>();
  return {
    resolveInstance(project) {
      let v = cache.get(project);
      if (!v) {
        v = resolveDblabInstanceId({ ...base, project, orgId: p.orgId });
        v.catch(() => cache.delete(project));
        cache.set(project, v);
      }
      return v;
    },
    probe: async (dbUrl, provider) =>
      (await probeSource(base, dbUrl, provider as Parameters<typeof probeSource>[2])) as unknown as Record<string, unknown>,
    deployOptions: () => getDeployOptions(base),
    listBranches: (i) => listBranches({ ...base, instanceId: i }),
    createBranch: (i, branchName, baseBranch, snapshotId) => createBranch({ ...base, instanceId: i, branchName, baseBranch, snapshotId }),
    deleteBranch: (i, branchName) => deleteBranch({ ...base, instanceId: i, branchName }),
    branchLog: (i, branchName) => branchLog({ ...base, instanceId: i, branchName }),
    listClones: (i) => listClones({ ...base, instanceId: i }),
    getClone: (i, cloneId) => getClone({ ...base, instanceId: i, cloneId }),
    createClone: (i, c) => createClone({ ...base, instanceId: i, ...c }),
    resetClone: (i, cloneId, snapshotId) => resetClone({ ...base, instanceId: i, cloneId, snapshotId }),
    destroyClone: (i, cloneId) => destroyClone({ ...base, instanceId: i, cloneId }),
    listSnapshots: (i, branchName) => listSnapshots({ ...base, instanceId: i, branchName }),
    createSnapshot: (i, cloneId, message) => createSnapshot({ ...base, instanceId: i, cloneId, message }),
    destroySnapshot: (i, snapshotId, force) => destroySnapshot({ ...base, instanceId: i, snapshotId, force }),
    engine: (i, method, a, data) =>
      dblabEngineCall({ ...base, instanceId: i, method, action: a, data, operation: `DBLab ${method} ${a.split("?")[0]}` }),
    joe: async (command, target, arg) => {
      if (target.cloneId) {
        throw new ToolError(
          "clone_id requires direct DBLab Joe or a local clone DSN",
          "configure DBLAB_ENGINE_URL for direct DBLab Joe, or pass dsn on the local MCP surface",
        );
      }
      const r = await executeJoeCommand({ ...base, command, project: target.project, instanceId: target.instanceId, input: { arg }, orgId: p.orgId });
      return { status: r.status, commandId: r.commandId, budgetExpired: r.budgetExpired, output: r.output };
    },
    connect: async (dsn) => {
      const cfg = parsePgConnectionConfig(dsn, { connectionTimeoutMillis: 10_000, application_name: "pgai-mcp" });
      const explicitPasswordFromDsn = typeof cfg.password === "function" ? await cfg.password() : cfg.password;
      const c = new PgClient({
        ...cfg,
        password: () => explicitPasswordFromDsn ?? "",
      });
      // Attach an error listener so an unexpected backend termination never crashes the MCP process.
      c.on("error", () => {});
      await c.connect();
      return c as unknown as SqlClient;
    },
    gitBranch: async (path) => {
      const { stdout } = await execFileP("git", ["-C", path, "rev-parse", "--abbrev-ref", "HEAD"], { timeout: 5000 });
      const b = stdout.trim();
      if (!b || b === "HEAD") throw new ToolError("worktree has a detached HEAD", "pass branch explicitly");
      return b;
    },
  };
}

/**
 * Direct-engine backend for local / self-hosted DBLab 5 engines configured via
 * DBLAB_ENGINE_URL + DBLAB_TOKEN (no PostgresAI Cloud API key required).
 */
export function createDirectEngineBackend(p: {
  engineUrl: string;
  token?: string | null;
  debug?: boolean;
}): DblabMcpBackend {
  const baseUrl = normalizeEngineUrl(p.engineUrl);
  const headers: Record<string, string> = { Accept: "application/json" };
  if (p.token) headers["Verification-Token"] = p.token;

  async function req(method: "get" | "post" | "put" | "patch" | "delete", path: string, data?: unknown): Promise<unknown> {
    const cleanPath = path.startsWith("/") ? path : `/${path}`;
    const requestSecrets = collectRequestSecrets(p.token, data);
    const init: RequestInit = {
      method: method.toUpperCase(),
      headers: data !== undefined ? { ...headers, "Content-Type": "application/json" } : headers,
      redirect: "error",
      signal: AbortSignal.timeout(120_000),
    };
    if (data !== undefined) init.body = JSON.stringify(data);
    let res: Response;
    try {
      res = await fetch(`${baseUrl}${cleanPath}`, init);
    } catch (e) {
      if (isRedirectFetchError(e)) {
        throw new ToolError("engine returned a redirect; redirects are refused to protect Verification-Token");
      }
      const msg = scrubEngineText(e instanceof Error ? e.message : String(e), requestSecrets);
      throw new ToolError(`engine ${method.toUpperCase()} ${cleanPath} failed: ${msg}`);
    }
    if (res.status >= 300 && res.status < 400) {
      throw new ToolError(`engine returned redirect (HTTP ${res.status}); redirects are refused to protect Verification-Token`);
    }
    const text = await res.text();
    let parsed: unknown = null;
    if (text.trim()) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = text;
      }
    }
    if (!res.ok) {
      const parsedObj = parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null;
      const errObj = parsedObj?.error && typeof parsedObj.error === "object" ? (parsedObj.error as Record<string, unknown>) : null;
      const primary = (typeof errObj?.message === "string" && errObj.message) || (typeof parsedObj?.message === "string" && parsedObj.message);
      const detail = (typeof errObj?.detail === "string" && errObj.detail) || (typeof parsedObj?.detail === "string" && parsedObj.detail);
      const hint = (typeof errObj?.hint === "string" && errObj.hint) || (typeof parsedObj?.hint === "string" && parsedObj.hint);
      const combined = [primary, detail, hint]
        .filter((x): x is string => Boolean(x))
        .map((s) => scrubEngineText(s, requestSecrets))
        .join(" — ");
      const rawMsg = combined || scrubEngineText(text.slice(0, 300), requestSecrets) || `HTTP ${res.status}`;
      throw new EngineToolError(`engine ${method.toUpperCase()} ${cleanPath} returned HTTP ${res.status}: ${rawMsg.slice(0, 300)}`, res.status, parsed);
    }
    if (
      parsed &&
      typeof parsed === "object" &&
      !Array.isArray(parsed) &&
      (parsed as Record<string, unknown>).ok === true &&
      "exitCode" in (parsed as Record<string, unknown>) &&
      "data" in (parsed as Record<string, unknown>)
    ) {
      return (parsed as Record<string, unknown>).data;
    }
    return parsed;
  }

  return {
    resolveInstance: async (project) => project || "direct",
    probe: async (dbUrl, provider) => {
      let url = dbUrl;
      let password = "";
      try {
        const parsed = new URL(dbUrl);
        if (parsed.password) {
          password = decodeURIComponent(parsed.password);
          parsed.password = "";
          url = parsed.toString();
        }
      } catch {
        // Non-URL libpq strings pass through untouched.
      }
      const raw = (await req("post", "/admin/probe-source", { url, password })) as Record<string, unknown> | null;
      const r = raw && typeof raw === "object" ? raw : {};
      const detectedProvider = typeof r.detectedProvider === "string" && r.detectedProvider ? r.detectedProvider : undefined;
      const pgMajor = typeof r.pgMajorVersion === "number" && r.pgMajorVersion > 0 ? r.pgMajorVersion : undefined;
      const collation = typeof r.collationVersion === "string" && r.collationVersion ? r.collationVersion : undefined;
      const resolvedImage = typeof r.resolvedImage === "string" && r.resolvedImage ? r.resolvedImage : undefined;
      return {
        ...r,
        reachable: r.reachable !== undefined ? r.reachable : true,
        supported: r.supported !== undefined ? r.supported : true,
        provider: r.provider ?? detectedProvider ?? provider ?? null,
        detected_by: r.detected_by ?? (detectedProvider ? "engine" : null),
        postgres_major: r.postgres_major ?? pgMajor ?? null,
        glibc_version: r.glibc_version ?? collation ?? null,
        image_note: r.image_note ?? resolvedImage ?? null,
      };
    },
    deployOptions: async () => ({
      create_options: [],
      sizes: [],
      disk_monthly_price_cents_per_gib: 0,
      min_disk_gib: 0,
      max_disk_gib: 0,
      default_disk_gib: 0,
      providers: [],
      regions: [],
      postgres_versions: [],
      default_postgres_version: "18",
    } as unknown as DeployOptions),
    listBranches: async () => (await req("get", "/branches")) as unknown[],
    createBranch: async (_i, branchName, baseBranch, snapshotId) =>
      req("post", "/branch", { branchName, ...(baseBranch ? { baseBranch } : {}), ...(snapshotId ? { snapshotID: snapshotId } : {}) }),
    deleteBranch: async (_i, branchName) => req("delete", `/branch/${enc(branchName)}`),
    branchLog: async (_i, branchName) => (await req("get", `/branch/${enc(branchName)}/log`)) as unknown[],
    listClones: async () => (await req("get", "/clones")) as unknown[],
    getClone: async (_i, cloneId) => req("get", `/clone/${enc(cloneId)}`),
    createClone: async (_i, c) =>
      req("post", "/clone", {
        id: c.cloneId,
        branch: c.branch,
        snapshot: c.snapshotId ? { id: c.snapshotId } : undefined,
        protected: c.isProtected,
        db: { username: c.dbUser, password: c.dbPassword },
      }),
    resetClone: async (_i, cloneId, snapshotId) =>
      req("post", `/clone/${enc(cloneId)}/reset`, snapshotId ? { snapshotID: snapshotId } : { latest: true }),
    destroyClone: async (_i, cloneId) => req("delete", `/clone/${enc(cloneId)}`),
    listSnapshots: async (_i, branchName) =>
      (await req("get", branchName ? `/snapshots?branch=${enc(branchName)}` : "/snapshots")) as unknown[],
    createSnapshot: async (_i, cloneId, message) =>
      req("post", "/branch/snapshot", { cloneID: cloneId, message }),
    destroySnapshot: async (_i, snapshotId, force) => {
      // Multi-segment ZFS snapshot path (pool/dataset@snap) must be passed raw;
      // enforce the same charset and dot-segment guard as cli/lib/dblab.ts.
      if (!snapshotId) throw new Error("snapshotId is required");
      if (!/^[a-zA-Z0-9_.@/:-]+$/.test(snapshotId)) {
        throw new Error("snapshotId contains invalid characters");
      }
      if (snapshotId.split("/").some((segment) => segment === "" || segment === "." || segment === "..")) {
        throw new Error("snapshotId contains an invalid path segment");
      }
      return req("delete", `/snapshot/${snapshotId}${force ? "?force=true" : ""}`);
    },
    engine: (_i, method, a, data) => req(method, a, data),
    joe: async (command, target, arg) => {
      const cmd = command.toLowerCase();
      const body: Record<string, unknown> = { query: arg };
      if (target.cloneId) body.clone_id = target.cloneId;
      const res = await req("post", `/joe/${cmd}`, body);
      const recRes = res && typeof res === "object" ? (res as Record<string, unknown>) : null;
      const planJson = recRes?.plan_json ?? recRes?.plan_execution_json ?? recRes?.plan ?? null;
      const planText = typeof recRes?.plan_text === "string" ? recRes.plan_text : undefined;
      const status = typeof recRes?.status === "string" ? recRes.status : "finished";
      const errMsg = typeof recRes?.error === "string" && recRes.error ? recRes.error : undefined;
      return {
        status,
        commandId: typeof recRes?.session_id === "string" && recRes.session_id ? recRes.session_id : `direct-${Date.now()}`,
        budgetExpired: false,
        output: {
          status: errMsg ? "error" : status,
          error: errMsg,
          response: typeof res === "string" ? res : String(planText ?? recRes?.command_tag ?? recRes?.text ?? JSON.stringify(res)),
          plan_text: planText,
          plan_json: planJson,
        } as unknown as JoeRun["output"],
      };
    },
    connect: async (dsn) => {
      const cfg = parsePgConnectionConfig(dsn, { connectionTimeoutMillis: 10_000, application_name: "pgai-mcp" });
      const explicitPasswordFromDsn = typeof cfg.password === "function" ? await cfg.password() : cfg.password;
      const c = new PgClient({
        ...cfg,
        password: () => explicitPasswordFromDsn ?? "",
      });
      c.on("error", () => {});
      await c.connect();
      return c as unknown as SqlClient;
    },
    gitBranch: async (path) => {
      const { stdout } = await execFileP("git", ["-C", path, "rev-parse", "--abbrev-ref", "HEAD"], { timeout: 5000 });
      const b = stdout.trim();
      if (!b || b === "HEAD") throw new ToolError("worktree has a detached HEAD", "pass branch explicitly");
      return b;
    },
  };
}
