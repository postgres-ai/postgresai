/**
 * Commander wiring for the DBLab 5 verbs (E2 + A1 + A2 + G2 + E4).
 *
 *   pgai dblab probe <dsn>
 *   pgai dblab savepoint create|list|rewind|delete <clone-id> (alias: checkpoint)
 *   pgai dblab diff <source> <target> [--include-data]
 *   pgai dblab verify <clone-id> --file <sql> [--max-lock-ms 500]   (exit 4 on policy fail)
 *   pgai dblab pull <remote> <branch> [--dry-run]                  (ZFS pull)
 *   pgai dblab push <remote> <branch> [--dry-run]                  (ZFS push: push-plan / receive)
 *   pgai dblab supabase up|status|down <branch-id> [--pii-isolated --app-image <img...>]
 *   pgai dblab branch bind|unbind|current|bindings                  (repo-local .dblab/branches.json)
 *   pgai joe sessions|switch|history|format                         (+ plan/explain/exec/reset via runJoeV5)
 *
 * Every verb prints one ResultEnvelope with --json or when non-interactive,
 * and exits 0/1/2/3/4 per ./dblab-exit-codes. None of them prompts.
 */

import * as fs from "fs";
import * as path from "path";
import type { Command } from "commander";
import * as config from "./config";
import { resolveDblabInstanceId } from "./dblab";
import {
  EXIT_OK,
  EXIT_POLICY_FAILED,
  EXIT_VALIDATION_OR_COMPAT,
  emitResult,
  envelopeFromError,
  makeEnvelope,
  validationError,
  type ResultEnvelope,
} from "./dblab-exit-codes";
import { formatProbeReport, parseDsn, probeSourceDatabase, PROBE_PROVIDERS, type EngineProposedConfig, type ProbeProvider } from "./dblab-probe";
import {
  ACTION_URL_RE,
  CDC_DDL_MODES,
  DblabV5Client,
  EngineHttpError,
  SUPABASE_TIERS,
  cloudTransport,
  engineTransport,
  evaluateTransferOutcome,
  evaluateVerifyPolicy,
  formatAbortReceive,
  formatCdcPreflight,
  formatCdcStatus,
  formatDiff,
  formatJoeV5Reply,
  formatSupabaseStack,
  formatTable,
  formatTransferPlan,
  formatTransferResult,
  formatVerify,
  isTrustedRepoEngine,
  normalizeCompatibility,
  normalizeEngineUrl,
  normalizeTransferPlan,
  parsePositiveInt,
  resolveV5Target,
  scrubEngineText,
  type CdcDdlMode,
  type CdcStartOptions,
  type JoeV5Command,
  type RepoDblabConfig,
  type SupabaseTier,
  type TransferPlan,
  type TransferResult,
  type Transport,
  type V5Target,
} from "./dblab-v5";
import {
  bindBranch,
  detectGitContext,
  formatBindingsTable,
  listBindings,
  resolveBinding,
  unbindBranch,
  type GitContext,
} from "./dblab-worktree";
import {
  assertDsnMatchesClone,
  assertSingleStatement,
  cloneOptimizeDriver,
  createDirectEngineBackend,
  createPlatformBackend,
  type DblabMcpContext,
} from "./dblab-mcp";
import {
  assertEvidenceBundle,
  formatBundleMarkdown,
  MAX_CANDIDATES,
  runOptimizationLoop,
  type Candidate,
} from "./joe-optimize";
import { formatPlan } from "./plan-format";

export interface V5CliDeps {
  withOrgOptions: (cmd: Command) => Command;
  /** Cloud credentials (throws when there is no API key). */
  resolveCloud: (debug: boolean, opts?: V5CommonOpts) => { apiKey: string; apiBaseUrl: string; orgId?: number };
  /** Test seam: build the transport for a resolved target. */
  transportFor?: (target: V5Target, debug: boolean) => Promise<Transport>;
  cwd?: () => string;
  env?: Record<string, string | undefined>;
  readStdin?: () => string;
}

export interface V5CommonOpts {
  engineUrl?: string;
  token?: string;
  project?: string;
  org?: string;
  orgId?: string | number;
  json?: boolean;
  nonInteractive?: boolean;
  debug?: boolean;
}

const V5_COMMANDS = new WeakSet<Command>();

/** A DBLab 5 verb (its org scope is only needed on the Cloud route, i.e. with --project). */
export function isV5Command(cmd: Command): boolean {
  return V5_COMMANDS.has(cmd);
}

function withV5Options(cmd: Command, target = true): Command {
  V5_COMMANDS.add(cmd);
  if (target) {
    cmd = cmd
      .option("--engine-url <url>", "DBLab engine URL for direct access (or DBLAB_ENGINE_URL)")
      .option("--token <token>", "engine verification token (prefer DBLAB_TOKEN: argv is visible in ps)")
      .option("--project <id|alias>", "PostgresAI Cloud project (proxied through the Platform)");
  }
  return cmd
    .option("--json", "print one JSON result envelope on stdout (the default when not a terminal)")
    .option("--non-interactive", "never prompt or open a browser; refuse with exit 3 when a human must act (also: CI=true, no TTY)")
    .option("--debug", "print HTTP requests (secrets masked)");
}

function readRepoConfig(cwd: string): RepoDblabConfig | null {
  try {
    const ctx = detectGitContext(cwd);
    const file = path.join(ctx.repoRoot, ".dblab", "config.json");
    if (!fs.existsSync(file)) return null;
    return JSON.parse(fs.readFileSync(file, "utf8")) as RepoDblabConfig;
  } catch {
    return null;
  }
}

async function defaultTransportFor(target: V5Target, debug: boolean, deps: V5CliDeps, opts: V5CommonOpts): Promise<Transport> {
  if (target.kind === "engine") {
    const token =
      target.source === "repo-config" && !isTrustedRepoEngine(target.engineUrl, deps.env ?? process.env)
        ? null
        : target.token;
    return engineTransport({ engineUrl: target.engineUrl, token });
  }
  const { apiKey, apiBaseUrl, orgId } = deps.resolveCloud(debug, opts);
  const instanceId = await resolveDblabInstanceId({ apiKey, apiBaseUrl, project: target.project, orgId, debug });
  return cloudTransport({ apiKey, apiBaseUrl, instanceId, debug });
}

function readLocalTrustedProjects(): string[] {
  try {
    const cfg = config.readConfig();
    const out: string[] = [];
    if (cfg.defaultProject) out.push(String(cfg.defaultProject));
    if (cfg.projectName) out.push(String(cfg.projectName));
    return out;
  } catch {
    return [];
  }
}

export interface StoredTarget {
  project?: string;
  engine_origin?: string;
}

function targetIdentity(target: V5Target): StoredTarget {
  return target.kind === "cloud"
    ? { project: target.project.trim() }
    : { engine_origin: new URL(target.engineUrl).origin };
}

function normalizedStoredOrigin(raw?: string | null): string | undefined {
  const trimmed = raw?.trim();
  if (!trimmed) return undefined;
  try {
    return new URL(trimmed).origin;
  } catch {
    return trimmed;
  }
}

function storedTargetMatches(stored: StoredTarget, target: V5Target): boolean {
  const storedProject = stored.project?.trim() || undefined;
  const storedOrigin = normalizedStoredOrigin(stored.engine_origin);
  if (storedProject) return target.kind === "cloud" && target.project.trim() === storedProject;
  if (storedOrigin) return target.kind === "engine" && new URL(target.engineUrl).origin === storedOrigin;
  return false;
}

function assertStoredTargetMatches(
  stored: StoredTarget,
  target: V5Target,
  opts: {
    label: string;
    requireTarget: boolean;
    hint: string;
    projectMismatchReason?: string;
  }
): void {
  const storedProject = stored.project?.trim() || undefined;
  const storedOrigin = normalizedStoredOrigin(stored.engine_origin);
  if (!storedProject && !storedOrigin) {
    if (opts.requireTarget) {
      throw validationError(
        `${opts.label} has no bound target (project or engine URL); ${opts.hint}`,
        "target_mismatch"
      );
    }
    return;
  }
  if (storedProject) {
    if (target.kind !== "cloud" || target.project.trim() !== storedProject) {
      throw validationError(
        `${opts.label} is bound to Cloud project "${storedProject}"; ${opts.hint}`,
        opts.projectMismatchReason ?? "target_mismatch"
      );
    }
    return;
  }
  if (storedOrigin) {
    const currentOrigin = target.kind === "engine" ? new URL(target.engineUrl).origin : null;
    if (currentOrigin !== storedOrigin) {
      throw validationError(
        `${opts.label} is bound to engine "${storedOrigin}"; ${opts.hint}`,
        "target_mismatch"
      );
    }
  }
}

function resolveOptionalStoredTarget(opts: V5CommonOpts, deps: V5CliDeps): StoredTarget {
  const env = deps.env ?? process.env;
  const flagProject = opts.project?.trim();
  const flagUrl = opts.engineUrl?.trim();
  if (flagProject && flagUrl) {
    throw validationError("pass --project or --engine-url, not both", "conflicting_target");
  }
  if (flagProject) return { project: flagProject };
  if (flagUrl) return { engine_origin: new URL(normalizeEngineUrl(flagUrl, env)).origin };
  const envUrl = env.DBLAB_ENGINE_URL?.trim();
  if (envUrl) return { engine_origin: new URL(normalizeEngineUrl(envUrl, env)).origin };
  const repo = readRepoConfig(deps.cwd?.() ?? process.cwd());
  if (repo?.engine_url) {
    try {
      return { engine_origin: new URL(normalizeEngineUrl(String(repo.engine_url), env)).origin };
    } catch {
      return {};
    }
  }
  if (repo?.project && String(repo.project).trim()) {
    return { project: String(repo.project).trim() };
  }
  return {};
}

export async function clientFor(
  opts: V5CommonOpts,
  deps: V5CliDeps,
  warnings: string[],
  policy: {
    mutating?: boolean;
    boundClone?: { cloneId: string; target: StoredTarget };
    savedState?: { label: string; target: StoredTarget; hint: string };
  } = {}
): Promise<{ client: DblabV5Client; target: V5Target }> {
  const env = deps.env ?? process.env;
  const cwd = deps.cwd?.() ?? process.cwd();
  const target = resolveV5Target({
    engineUrl: opts.engineUrl,
    token: opts.token,
    project: opts.project,
    env,
    repoConfig: readRepoConfig(cwd),
    warnings,
    mutating: policy.mutating,
    trustedProjects: readLocalTrustedProjects(),
  });
  if (policy.boundClone) {
    assertStoredTargetMatches(policy.boundClone.target, target, {
      label: `the worktree clone "${policy.boundClone.cloneId}"`,
      requireTarget: !!policy.mutating,
      hint: `pass --clone ${policy.boundClone.cloneId} explicitly or re-bind with 'pgai dblab branch bind --clone ${policy.boundClone.cloneId} --project <id>|--engine-url <url>'`,
      projectMismatchReason: "worktree_project_mismatch",
    });
  }
  if (policy.savedState) {
    assertStoredTargetMatches(policy.savedState.target, target, {
      label: policy.savedState.label,
      requireTarget: !!policy.mutating,
      hint: policy.savedState.hint,
    });
  }
  const transport = deps.transportFor ? await deps.transportFor(target, !!opts.debug) : await defaultTransportFor(target, !!opts.debug, deps, opts);
  return { client: new DblabV5Client(transport), target };
}

/** Run a handler and emit its envelope; any throw becomes an envelope with the right code. */
async function run<T>(
  opts: V5CommonOpts,
  render: ((d: T) => string) | undefined,
  fn: (warnings: string[]) => Promise<ResultEnvelope<T>>,
  /** Pure text filters (`joe format`) print text into a pipe too; JSON only with --json. */
  textByDefault = false,
  /** Render the human formatter on EXIT_POLICY_FAILED (4) too (for `verify` and `cdc check`, which always return full verdict data). */
  renderOnPolicyFail = false
): Promise<void> {
  const warnings: string[] = [];
  let env: ResultEnvelope<unknown>;
  try {
    env = await fn(warnings);
    if (warnings.length) env.warnings = [...(env.warnings ?? []), ...warnings];
  } catch (err) {
    env = envelopeFromError(err, warnings.length ? warnings : undefined);
  }
  emitResult(env, {
    json: opts.json,
    nonInteractive: opts.nonInteractive,
    // Render the success formatter on exit 0, and on exit 4 only for verbs whose exit-4 payload has the full verdict shape.
    render:
      env.code === EXIT_OK || (renderOnPolicyFail && env.code === EXIT_POLICY_FAILED)
        ? (render as (d: unknown) => string)
        : undefined,
    ...(textByDefault && !opts.json ? { probe: { stdoutIsTTY: true, stdinIsTTY: true, env: {} } } : {}),
  });
}

function ok<T>(data: T): ResultEnvelope<T> {
  return makeEnvelope({ code: EXIT_OK, data });
}

function allowlistedTransferErrorData(raw: Record<string, unknown>, compat: ReturnType<typeof normalizeCompatibility>, actionUrl: string | null): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  const copyStr = (key: string, ...aliases: string[]) => {
    for (const k of [key, ...aliases]) {
      const v = raw[k];
      if (typeof v === "string" && v.trim()) {
        out[key] = scrubEngineText(v);
        return;
      }
    }
  };
  copyStr("remote");
  copyStr("branch");
  copyStr("mode");
  copyStr("base_guid", "baseGuid");
  copyStr("target_guid", "targetGuid");
  copyStr("local_snapshot", "localSnapshot");
  copyStr("remote_snapshot", "remoteSnapshot");
  copyStr("dataset");
  const resumeTok = raw.resume_token ?? raw.resumeToken;
  if (typeof resumeTok === "string" && /^[A-Za-z0-9._:/-]+$/.test(resumeTok.trim())) {
    out.resume_token = resumeTok.trim();
  }
  if (compat) {
    out.compatibility = {
      compatible: compat.compatible,
      issues: compat.issues.map((i) => ({
        check: scrubEngineText(i.check),
        severity: scrubEngineText(i.severity),
        local: i.local !== null ? scrubEngineText(i.local) : null,
        remote: i.remote !== null ? scrubEngineText(i.remote) : null,
        message: scrubEngineText(i.message),
      })),
    };
  }
  if (raw.plan && typeof raw.plan === "object" && !Array.isArray(raw.plan)) {
    const plan = normalizeTransferPlan(raw.plan, String(out.remote ?? ""), String(out.branch ?? ""));
    out.plan = {
      ...plan,
      compatibility: {
        compatible: plan.compatibility.compatible,
        issues: plan.compatibility.issues.map((i) => ({
          check: scrubEngineText(i.check),
          severity: scrubEngineText(i.severity),
          local: i.local !== null ? scrubEngineText(i.local) : null,
          remote: i.remote !== null ? scrubEngineText(i.remote) : null,
          message: scrubEngineText(i.message),
        })),
      },
    };
  }
  if (actionUrl) {
    out.action_required_url = actionUrl;
  }
  return out;
}

function envelopeFromTransferError(err: unknown): ResultEnvelope<unknown> | null {
  if (!(err instanceof EngineHttpError) || !err.body || typeof err.body !== "object") return null;
  const raw = err.body as Record<string, unknown>;
  const planRaw = raw.plan && typeof raw.plan === "object" ? (raw.plan as Record<string, unknown>) : null;
  const compat = normalizeCompatibility(raw.compatibility ?? planRaw?.compatibility);
  const rawActionUrl =
    typeof raw.action_required_url === "string"
      ? raw.action_required_url
      : typeof raw.actionRequiredUrl === "string"
        ? raw.actionRequiredUrl
        : null;
  const actionUrl = rawActionUrl && ACTION_URL_RE.test(rawActionUrl.trim()) ? rawActionUrl.trim() : null;
  const outcome = evaluateTransferOutcome(compat, actionUrl);
  if (!outcome) return null;
  return makeEnvelope({
    code: outcome.code,
    data: allowlistedTransferErrorData(raw, compat, actionUrl),
    error: { message: scrubEngineText(outcome.message ?? err.message), reason: outcome.reason },
    action_required_url: outcome.action_required_url,
  });
}

function readSqlFile(file: string, deps: V5CliDeps): string {
  if (file === "-") return deps.readStdin ? deps.readStdin() : fs.readFileSync(0, "utf8");
  if (!fs.existsSync(file)) throw validationError(`no such file: ${file}`, "file_not_found");
  return fs.readFileSync(file, "utf8");
}

function gitCtx(deps: V5CliDeps): GitContext {
  return detectGitContext(deps.cwd?.() ?? process.cwd(), undefined, deps.env ?? process.env);
}

// ---------------------------------------------------------------------------
// Joe v5 session pointer (`pgai joe switch`)
// ---------------------------------------------------------------------------

export interface JoeState {
  session_id?: string;
  clone_id?: string;
  project?: string;
  engine_origin?: string;
}

export function joeStatePath(): string {
  return path.join(config.getConfigDir(), "joe-v5.json");
}

export function readJoeState(): JoeState {
  try {
    return JSON.parse(fs.readFileSync(joeStatePath(), "utf8"));
  } catch {
    return {};
  }
}

function writeJoeState(state: JoeState): void {
  const file = joeStatePath();
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  fs.writeFileSync(file, JSON.stringify(state, null, 2) + "\n", { mode: 0o600 });
}

export interface JoeV5Opts extends V5CommonOpts {
  clone?: string;
  session?: string;
  passes?: string | number;
}

/** `pgai joe plan|explain|exec|reset` over the v5 engine API. */
export async function runJoeV5(command: JoeV5Command | "reset", arg: string | null, opts: JoeV5Opts, deps: V5CliDeps): Promise<void> {
  await run(opts, (d: unknown) => (command === "reset" ? JSON.stringify(d, null, 2) : formatJoeV5Reply(d as never)), async (warnings) => {
    const mutating = command === "exec" || command === "reset";
    const state = readJoeState();
    let boundClone: { cloneId: string; target: StoredTarget } | undefined;
    if (!opts.clone && !(command === "reset" && opts.session)) {
      // Check the clone bound to this git branch/worktree BEFORE global shared state
      // so DDL (e.g. `joe exec`) never lands on another branch's clone.
      try {
        const binding = resolveBinding(gitCtx(deps))?.binding;
        if (binding?.clone_id) {
          boundClone = {
            cloneId: binding.clone_id,
            target: {
              project: binding.project?.trim() || undefined,
              engine_origin: binding.engine_origin?.trim() || undefined,
            },
          };
        }
      } catch {
        // not in a git repo: fine
      }
    }
    const usingSavedClone = !(command === "reset" && opts.session) && !opts.clone && !boundClone && !!state.clone_id;
    const usingSavedSessionForReset = command === "reset" && !opts.session && !!state.session_id;
    const usingSavedSessionOnly = command !== "reset" && !opts.clone && !boundClone && !opts.session && !state.clone_id && !!state.session_id;
    const savedState =
      usingSavedClone || usingSavedSessionForReset || usingSavedSessionOnly
        ? {
            label: usingSavedClone
              ? `saved Joe clone "${state.clone_id}"`
              : `saved Joe session "${state.session_id}"`,
            target: { project: state.project, engine_origin: state.engine_origin },
            hint: command === "reset"
              ? "pass --session <id> explicitly or re-bind with 'pgai joe switch <session> --project <id>|--engine-url <url>'"
              : "pass --clone <id> explicitly or re-bind with 'pgai joe switch <session> --clone <id> --project <id>|--engine-url <url>'",
          }
        : undefined;

    const { client, target } = await clientFor(opts, deps, warnings, {
      mutating,
      boundClone,
      savedState,
    });
    const cloneId = opts.clone ?? boundClone?.cloneId ?? state.clone_id;
    const canReuseStateSession =
      !opts.session &&
      !!state.session_id &&
      !(cloneId && cloneId !== state.clone_id) &&
      (storedTargetMatches(state, target) || (!mutating && !state.project && !state.engine_origin));
    const sessionId = opts.session ?? (canReuseStateSession ? state.session_id : undefined);
    if (command === "reset") {
      if (!sessionId) throw validationError("no Joe session: pass --session <id> or run 'pgai joe switch <id>'", "no_session");
      return ok(await client.joeReset(sessionId));
    }
    const passes = opts.passes === undefined ? undefined : parsePositiveInt("--passes", opts.passes, { min: 1, max: 10 });
    const reply = await client.joeCommand(command, arg ?? "", { sessionId, cloneId, passes });
    if (reply.session_id && !opts.session && (reply.session_id !== state.session_id || (cloneId && cloneId !== state.clone_id) || !storedTargetMatches(state, target))) {
      writeJoeState({
        session_id: reply.session_id,
        ...(cloneId ? { clone_id: cloneId } : {}),
        ...targetIdentity(target),
      });
    }
    return ok(reply);
  });
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

export function registerDblabV5Commands(dblab: Command, joe: Command, deps: V5CliDeps): void {
  const org = deps.withOrgOptions;

  const readJsonObjectFile = (file: string, label: string): Record<string, unknown> => {
    const raw = readSqlFile(file, deps);
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      throw validationError(`invalid JSON in ${label} (${file}): ${(err as Error).message}`, "invalid_json");
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw validationError(`${label} (${file}) must contain a JSON object`, "invalid_json");
    }
    return parsed as Record<string, unknown>;
  };

  const readMaskingConfigFile = (file: string): { configYaml?: string; config?: Record<string, unknown> } => {
    const raw = readSqlFile(file, deps);
    const trimmed = raw.trim();
    if (!trimmed) throw validationError(`masking config file ${file} is empty`, "empty_masking_config");
    if (trimmed.startsWith("{")) {
      try {
        const parsed = JSON.parse(trimmed);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          return { config: parsed as Record<string, unknown> };
        }
      } catch {
        // Fall through and let the engine parse as YAML.
      }
    }
    return { configYaml: raw };
  };

  // ---- engine discovery / status -------------------------------------------
  withV5Options(org(dblab.command("status")))
    .description("show DBLab 5 engine status (GET /status)")
    .action(async (opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => ok(await (await clientFor(opts, deps, w)).client.status()));
    });

  withV5Options(org(dblab.command("capabilities")))
    .description("discover DBLab 5 engine capabilities, features, and API contract (GET /api/v5/capabilities)")
    .action(async (opts: V5CommonOpts) => {
      await run(opts, (d: any) => {
        const feats = Array.isArray(d?.features) ? d.features : [];
        if (feats.length === 0) return JSON.stringify(d, null, 2);
        return formatTable(
          ["FEATURE", "STATUS", "SUMMARY"],
          feats.map((f: any) => [String(f.id ?? ""), String(f.status ?? ""), String(f.summary ?? "")])
        );
      }, async (w) => ok(await (await clientFor(opts, deps, w)).client.capabilities()));
    });

  // ---- probe (A1) ----------------------------------------------------------
  withV5Options(org(dblab.command("probe [dsn]")))
    .description("inspect a source Postgres in <10s: version, glibc/collation, extensions, size, PII hints, provider, mode, cost, DBLab config preview")
    .option("--provider <provider>", `override detection: ${PROBE_PROVIDERS.join(", ")}`)
    .option("--timeout <seconds>", "probe deadline in seconds (default 10)")
    .addHelpText("after", "\nThe DSN may also come from PGAI_DB_URL (keeps the password out of argv).\nWith --engine-url or --project, the engine probes the source (POST /admin/probe-source).\nExit codes: 0 ok, 1 probe failed, 2 invalid input.")
    .action(async (dsnArg: string | undefined, opts: V5CommonOpts & { provider?: string; timeout?: string }) => {
      await run(opts, formatProbeReport as (d: unknown) => string, async (warnings) => {
        const env = deps.env ?? process.env;
        const dsn = dsnArg?.trim() || env.PGAI_DB_URL?.trim();
        if (!dsn) throw validationError("pass the source: pgai dblab probe postgresql://user@host:5432/db (or PGAI_DB_URL)", "missing_dsn");
        try {
          parseDsn(dsn, env);
        } catch (err) {
          throw validationError((err as Error).message, "invalid_dsn");
        }
        const provider = opts.provider?.trim().toLowerCase();
        if (provider !== undefined && !(PROBE_PROVIDERS as readonly string[]).includes(provider)) {
          throw validationError(`--provider must be one of: ${PROBE_PROVIDERS.join(", ")}`, "invalid_provider");
        }
        const timeoutMs = opts.timeout === undefined ? undefined : parsePositiveInt("--timeout", opts.timeout, { min: 1, max: 120 }) * 1000;
        let engineProbe;
        if (opts.engineUrl || opts.project) {
          const { client } = await clientFor(opts, deps, warnings);
          engineProbe = (req: { url: string; password: string }) => client.probeSource(req.url, req.password) as Promise<EngineProposedConfig>;
        }
        return ok(await probeSourceDatabase(dsn, { timeoutMs, provider: provider as ProbeProvider | undefined, engineProbe, env }));
      });
    });

  // ---- savepoints (E2; `checkpoint` kept as backward-compatible alias) -----
  const savepoint = dblab
    .command("savepoint")
    .alias("checkpoint")
    .description("clone savepoints: save a clone's state, rewind to it (DBLab 5; alias: checkpoint)");
  const spRender = (d: unknown) => {
    const list = Array.isArray(d) ? d : [d];
    return formatTable(["ID", "NAME", "CREATED"], list.map((c: any) => [String(c.id ?? ""), c.name ?? "-", c.created_at ?? "-"]));
  };
  withV5Options(org(savepoint.command("create <clone-id>")))
    .description("save the clone's current state as a savepoint")
    .option("--name <name>", "savepoint name")
    .action(async (cloneId: string, opts: V5CommonOpts & { name?: string }) => {
      await run(opts, spRender, async (w) => ok(await (await clientFor(opts, deps, w, { mutating: true })).client.checkpointCreate(cloneId, opts.name)));
    });
  withV5Options(org(savepoint.command("list <clone-id>")))
    .description("list the clone's savepoints")
    .action(async (cloneId: string, opts: V5CommonOpts) => {
      await run(opts, spRender, async (w) => ok(await (await clientFor(opts, deps, w)).client.checkpointList(cloneId)));
    });
  withV5Options(org(savepoint.command("rewind <clone-id>")))
    .description("rewind the clone to a savepoint (discards changes made after it)")
    .option("--name <name|id>", "the savepoint (required)")
    .action(async (cloneId: string, opts: V5CommonOpts & { name: string }) => {
      await run(opts, undefined, async (w) => {
        if (!opts.name) throw validationError("--name is required", "missing_option");
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        await client.checkpointRewind(cloneId, opts.name);
        return ok({ clone_id: cloneId, rewound_to: opts.name });
      });
    });
  withV5Options(org(savepoint.command("delete <clone-id>")))
    .description("delete a savepoint")
    .option("--name <name|id>", "the savepoint (required)")
    .action(async (cloneId: string, opts: V5CommonOpts & { name: string }) => {
      await run(opts, undefined, async (w) => {
        if (!opts.name) throw validationError("--name is required", "missing_option");
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        await client.checkpointDelete(cloneId, opts.name);
        return ok({ clone_id: cloneId, deleted: opts.name });
      });
    });

  // ---- diff (E2) -----------------------------------------------------------
  withV5Options(org(dblab.command("diff <source> <target>")))
    .description("schema diff between two branches/clones/savepoints (DBLab 5)")
    .option("--include-data", "also diff row counts per table")
    .action(async (source: string, target: string, opts: V5CommonOpts & { includeData?: boolean }) => {
      await run(opts, formatDiff as (d: unknown) => string, async (w) => ok(await (await clientFor(opts, deps, w)).client.diff(source, target, !!opts.includeData)));
    });

  // ---- verify (E2; exit 4 on policy fail) ----------------------------------
  withV5Options(org(dblab.command("verify <clone-id>")))
    .description("run a migration on the clone and judge it: lock time, table rewrites, engine verdicts (exit 4 when it fails the policy)")
    .option("--file <path|->", "the migration SQL ('-' = stdin; required)")
    .option("--max-lock-ms <ms>", "the longest a blocking lock may be held", "500")
    .option("--allow-rewrite", "do not fail on full table rewrites")
    .addHelpText("after", "\nExit codes: 0 pass, 1 failed to run, 2 invalid input, 4 policy failed.")
    .action(async (cloneId: string, opts: V5CommonOpts & { file: string; maxLockMs: string; allowRewrite?: boolean }) => {
      await run(opts, (d: any) => formatVerify(d.result, d.policy), async (w) => {
        if (!opts.file) throw validationError("--file is required", "missing_option");
        const maxLockMs = parsePositiveInt("--max-lock-ms", opts.maxLockMs, { min: 0, max: 3_600_000 });
        const sql = readSqlFile(opts.file, deps);
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        const result = await client.verify(cloneId, sql, maxLockMs, { allowRewrite: !!opts.allowRewrite });
        const policy = evaluateVerifyPolicy(result, { maxLockMs, allowRewrite: !!opts.allowRewrite });
        return makeEnvelope({
          code: policy.passed ? EXIT_OK : EXIT_POLICY_FAILED,
          data: { result, policy },
          error: policy.passed ? undefined : { message: `migration failed the policy: ${policy.violations.length} violation(s)`, reason: "policy_failed" },
        });
      }, false, true);
    });

  // ---- static migration analysis -------------------------------------------
  withV5Options(org(dblab.command("verify-analyze")))
    .description("run static migration analysis without executing SQL on a clone (POST /verify-migration/analyze)")
    .option("--file <path|->", "the migration SQL ('-' = stdin; required)")
    .action(async (opts: V5CommonOpts & { file: string }) => {
      await run(opts, undefined, async (w) => {
        if (!opts.file) throw validationError("--file is required", "missing_option");
        const sql = readSqlFile(opts.file, deps);
        const { client } = await clientFor(opts, deps, w);
        return ok(await client.verifyAnalyze(sql));
      });
    });

  // ---- PG18 subclones ------------------------------------------------------
  const subclone = dblab.command("subclone").description("PG18 fast in-clone database subclones (DBLab 5)");
  withV5Options(org(subclone.command("create <clone-id>")))
    .description("create one or more PG18 subclones inside a parent clone (POST /clone/{id}/subclones)")
    .option("--name <name>", "subclone database name")
    .option("--count <n>", "number of subclones to pre-create")
    .option("--template-db <db>", "immutable template database name")
    .option("--target-db <db>", "source/target database name inside the clone")
    .option("--max-relation-files <n>", "max relation files preflight threshold")
    .option("--record-size <size>", "ZFS recordsize hint")
    .action(async (
      cloneId: string,
      opts: V5CommonOpts & {
        name?: string;
        count?: string;
        templateDb?: string;
        targetDb?: string;
        maxRelationFiles?: string;
        recordSize?: string;
      }
    ) => {
      await run(opts, undefined, async (w) => {
        const body: Record<string, unknown> = {};
        if (opts.name) body.name = opts.name;
        if (opts.count !== undefined) body.count = parsePositiveInt("--count", opts.count, { min: 1, max: 100 });
        if (opts.templateDb) body.templateDb = opts.templateDb;
        if (opts.targetDb) body.targetDb = opts.targetDb;
        if (opts.maxRelationFiles !== undefined) {
          body.maxRelationFiles = parsePositiveInt("--max-relation-files", opts.maxRelationFiles, { min: 1, max: 10_000_000 });
        }
        if (opts.recordSize) body.recordSize = opts.recordSize;
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(await client.subcloneCreate(cloneId, body));
      });
    });
  withV5Options(org(subclone.command("list <clone-id>")))
    .description("list subclones inside a parent clone (GET /clone/{id}/subclones)")
    .action(async (cloneId: string, opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => ok(await (await clientFor(opts, deps, w)).client.subcloneList(cloneId)));
    });
  withV5Options(org(subclone.command("reset <clone-id> <db>")))
    .description("reset a subclone database from its template (POST /clone/{id}/subclones/{db}/reset)")
    .action(async (cloneId: string, db: string, opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => ok(await (await clientFor(opts, deps, w, { mutating: true })).client.subcloneReset(cloneId, db)));
    });
  withV5Options(org(subclone.command("delete <clone-id> <db>")))
    .description("delete a subclone database (DELETE /clone/{id}/subclones/{db})")
    .action(async (cloneId: string, db: string, opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => {
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        await client.subcloneDelete(cloneId, db);
        return ok({ clone_id: cloneId, db, deleted: true });
      });
    });

  // ---- standalone PII masking & subsetting ---------------------------------
  const masking = dblab.command("masking").description("standalone PII masking validation, discovery, and subset planning (DBLab 5)");
  withV5Options(org(masking.command("validate")))
    .description("validate a masking policy YAML/JSON file against an optional schema JSON (POST /masking/validate)")
    .option("--config <file>", "path to masking config YAML or JSON ('-' = stdin; required)")
    .option("--schema <file>", "optional path to database schema JSON")
    .action(async (opts: V5CommonOpts & { config: string; schema?: string }) => {
      await run(opts, undefined, async (w) => {
        if (!opts.config) throw validationError("--config is required", "missing_option");
        const cfg = readMaskingConfigFile(opts.config);
        const schema = opts.schema ? readJsonObjectFile(opts.schema, "schema") : undefined;
        const { client } = await clientFor(opts, deps, w);
        return ok(await client.maskingValidate({ ...cfg, schema }));
      });
    });
  withV5Options(org(masking.command("discover")))
    .description("discover PII-candidate columns in a database schema JSON (POST /masking/discover)")
    .option("--schema <file>", "path to database schema JSON ('-' = stdin; required)")
    .option("--base-config <file>", "optional base masking config YAML or JSON")
    .action(async (opts: V5CommonOpts & { schema: string; baseConfig?: string }) => {
      await run(opts, undefined, async (w) => {
        if (!opts.schema) throw validationError("--schema is required", "missing_option");
        const schema = readJsonObjectFile(opts.schema, "schema");
        const base = opts.baseConfig ? readMaskingConfigFile(opts.baseConfig) : {};
        const { client } = await clientFor(opts, deps, w);
        return ok(await client.maskingDiscover({ schema, baseConfigYaml: base.configYaml, baseConfig: base.config }));
      });
    });
  withV5Options(org(masking.command("subset-plan")))
    .description("build a relational subsetting plan for a masking config and schema (POST /masking/subset-plan)")
    .option("--config <file>", "path to masking/subsetting config YAML or JSON (required)")
    .option("--schema <file>", "path to database schema JSON (required)")
    .action(async (opts: V5CommonOpts & { config: string; schema: string }) => {
      await run(opts, undefined, async (w) => {
        if (!opts.config) throw validationError("--config is required", "missing_option");
        if (!opts.schema) throw validationError("--schema is required", "missing_option");
        const cfg = readMaskingConfigFile(opts.config);
        const schema = readJsonObjectFile(opts.schema, "schema");
        const { client } = await clientFor(opts, deps, w);
        return ok(await client.maskingSubsetPlan({ ...cfg, schema }));
      });
    });

  // ---- bidirectional ZFS pull / push / remotes -----------------------------
  const pullCmd = withV5Options(org(dblab.command("pull [remote] [branch]")))
    .description("pull a ZFS snapshot stream for a branch from a remote DBLab engine, or manage pull remotes/manifests (DBLab 5)")
    .option("--dry-run", "compute the pull plan and compatibility check without transferring data")
    .option("--target-dataset <dataset>", "local ZFS child dataset to receive into")
    .option("--snapshot <id|guid>", "specific remote snapshot name or GUID to pull")
    .option("--require-masked", "refuse unmasked snapshots")
    .option("--resume", "resume an interrupted ZFS receive")
    .option("--force", "allow non-fast-forward receive")
    .option("--skip-intermediaries", "omit intermediate snapshots during incremental transfer")
    .option("--timeout <seconds>", "transfer timeout in seconds (0 = unlimited; default 0 for streaming pull)")
    .addHelpText("after", "\nSubcommands: `pull remotes list|add|remove`, `pull manifest <branch>`.\nExit codes: 0 ok, 1 failed, 2 invalid input or incompatible, 3 human action required, 4 policy failed.")
    .action(async (
      remote: string | undefined,
      branchName: string | undefined,
      opts: V5CommonOpts & {
        dryRun?: boolean;
        targetDataset?: string;
        snapshot?: string;
        requireMasked?: boolean;
        resume?: boolean;
        force?: boolean;
        skipIntermediaries?: boolean;
        timeout?: string;
      }
    ) => {
      await run(opts, (d: unknown) => formatTransferResult(d as TransferResult), async (w) => {
        if (!remote || !branchName) {
          throw validationError("usage: pgai dblab pull <remote> <branch> (or pgai dblab pull remotes|manifest ...)", "missing_arguments");
        }
        const timeoutMs = opts.timeout === undefined
          ? undefined
          : parsePositiveInt("--timeout", opts.timeout, { min: 0, max: 86_400 }) * 1000;
        const { client } = await clientFor(opts, deps, w, { mutating: !opts.dryRun });
        try {
          const result = await client.pullSync({
            remote,
            branch: branchName,
            targetDataset: opts.targetDataset,
            snapshot: opts.snapshot,
            requireMasked: !!opts.requireMasked,
            resume: !!opts.resume,
            force: !!opts.force,
            skipIntermediaries: !!opts.skipIntermediaries,
            dryRun: !!opts.dryRun,
            timeoutMs,
          });
          const outcome = evaluateTransferOutcome(result.compatibility, result.action_required_url);
          if (outcome) {
            return makeEnvelope({
              code: outcome.code,
              data: result,
              error: { message: outcome.message ?? "pull rejected", reason: outcome.reason },
              action_required_url: outcome.action_required_url,
            });
          }
          return ok(result);
        } catch (err) {
          const mapped = envelopeFromTransferError(err);
          if (mapped) return mapped;
          throw err;
        }
      });
    });

  const pullRemotes = pullCmd.command("remotes").description("manage configured ZFS pull/push remotes");
  withV5Options(org(pullRemotes.command("list")))
    .description("list configured ZFS pull/push remotes (GET /pull/remotes)")
    .action(async (opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => ok(await (await clientFor(opts, deps, w)).client.pullRemotesList()));
    });
  withV5Options(org(pullRemotes.command("add <name> <url>")))
    .description("register a remote DBLab engine for ZFS pull/push (POST /pull/remotes)")
    .option("--token-env <var>", "engine environment variable holding the remote Verification-Token")
    .action(async (name: string, url: string, opts: V5CommonOpts & { tokenEnv?: string }) => {
      await run(opts, undefined, async (w) => {
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(await client.pullRemoteAdd({ name, url, tokenEnv: opts.tokenEnv }));
      });
    });
  withV5Options(org(pullRemotes.command("remove <name>")))
    .alias("delete")
    .description("remove a configured ZFS pull/push remote (DELETE /pull/remotes/{name})")
    .action(async (name: string, opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => {
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        await client.pullRemoteRemove(name);
        return ok({ remote: name, removed: true });
      });
    });

  withV5Options(org(pullCmd.command("manifest <branch>")))
    .description("inspect a branch's ZFS pull snapshot manifest and compatibility metadata (GET /pull/manifest/{branch})")
    .action(async (branchName: string, opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => ok(await (await clientFor(opts, deps, w)).client.pullManifest(branchName)));
    });

  withV5Options(org(dblab.command("push <remote> <branch>")))
    .description("push a local ZFS branch snapshot stream to a remote DBLab engine (DBLab 5)")
    .option("--dry-run", "compute the push plan and compatibility check (POST /pull/push dry_run=true) without transferring data")
    .option("--target-dataset <dataset>", "remote ZFS child dataset to receive into")
    .option("--snapshot <name>", "local snapshot name to push")
    .option("--base-guid <guid>", "incremental base snapshot GUID")
    .option("--resume-token <token>", "ZFS receive resume token for an interrupted push")
    .option("--require-masked", "enforce masked-only transfer policy")
    .option("--force", "allow non-fast-forward push on remote")
    .option("--skip-intermediaries", "omit intermediate snapshots during incremental transfer")
    .option("--timeout <seconds>", "transfer timeout in seconds (0 = unlimited; default 0 for streaming push)")
    .addHelpText("after", "\nCalls POST /pull/push (dry_run=true on --dry-run) so the local engine negotiates /pull/push-plan and streams to the remote's /pull/receive.\nExit codes: 0 ok, 1 failed, 2 invalid input or incompatible, 3 human action required, 4 policy failed.")
    .action(async (
      remote: string,
      branchName: string,
      opts: V5CommonOpts & {
        dryRun?: boolean;
        targetDataset?: string;
        snapshot?: string;
        baseGuid?: string;
        resumeToken?: string;
        requireMasked?: boolean;
        force?: boolean;
        skipIntermediaries?: boolean;
        timeout?: string;
      }
    ) => {
      const render = (d: unknown) =>
        opts.dryRun
          ? formatTransferPlan("push", d as TransferPlan)
          : formatTransferResult(d as TransferResult);
      await run(opts, render, async (w) => {
        const timeoutMs = opts.timeout === undefined
          ? undefined
          : parsePositiveInt("--timeout", opts.timeout, { min: 0, max: 86_400 }) * 1000;
        const { client } = await clientFor(opts, deps, w, { mutating: !opts.dryRun });
        const req = {
          remote,
          branch: branchName,
          targetDataset: opts.targetDataset,
          snapshot: opts.snapshot,
          baseGuid: opts.baseGuid,
          resumeToken: opts.resumeToken,
          requireMasked: !!opts.requireMasked,
          force: !!opts.force,
          skipIntermediaries: !!opts.skipIntermediaries,
          timeoutMs,
        };
        try {
          if (opts.dryRun) {
            const plan = await client.pushPlan(req);
            const outcome = evaluateTransferOutcome(plan.compatibility, plan.action_required_url);
            if (outcome) {
              return makeEnvelope({
                code: outcome.code,
                data: plan,
                error: { message: outcome.message ?? "push plan rejected", reason: outcome.reason },
                action_required_url: outcome.action_required_url,
              });
            }
            return ok(plan);
          }
          const result = await client.pushReceive(req);
          const outcome = evaluateTransferOutcome(result.compatibility, result.action_required_url);
          if (outcome) {
            return makeEnvelope({
              code: outcome.code,
              data: result,
              error: { message: outcome.message ?? "push rejected", reason: outcome.reason },
              action_required_url: outcome.action_required_url,
            });
          }
          return ok(result);
        } catch (err) {
          const mapped = envelopeFromTransferError(err);
          if (mapped) return mapped;
          throw err;
        }
      });
    });

  withV5Options(org(dblab.command("pull-abort")))
    .alias("abort-receive")
    .description("abort a partial resumable ZFS receive state (`zfs receive -A`) on a target dataset (DBLab 5)")
    .option("--target-dataset <dataset>", "target child dataset to clear partial receive state on")
    .addHelpText("after", "\nCalls POST /pull/abort-receive. Fails with exit 1 if an active transfer currently holds the dataset (HTTP 423).\nExit codes: 0 ok, 1 failed, 2 invalid input.")
    .action(async (opts: V5CommonOpts & { targetDataset?: string }) => {
      await run(opts, (d: unknown) => formatAbortReceive(d as any), async (w) => {
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(await client.pullAbortReceive(opts.targetDataset));
      });
    });

  // ---- Logical CDC & unified PII masking (DBLab 5 core) --------------------
  const cdc = dblab.command("cdc").description("continuous logical replication (CDC) with DDL tracking and unified PII masking (DBLab 5)");

  interface CdcFlags extends V5CommonOpts {
    config?: string;
    sourceDsn?: string;
    targetDsn?: string;
    sourcePasswordEnv?: string;
    targetPasswordEnv?: string;
    sourceSslpasswordEnv?: string;
    targetSslpasswordEnv?: string;
    slot?: string;
    publication?: string;
    createPublication?: boolean;
    createSlot?: boolean;
    temporarySlot?: boolean;
    forceResync?: boolean;
    installDdlTrigger?: boolean;
    initialCopy?: boolean;
    startLsn?: string;
    ddlMode?: string;
    maskingConfig?: string;
    pool?: string;
  }

  const withCdcStartOptions = (cmd: Command) =>
    cmd
      .option("--config <json-file>", "load CDC request JSON from file (flags override fields)")
      .option("--source-dsn <dsn>", "source Postgres DSN (prefer --source-password-env instead of embedding a password)")
      .option("--target-dsn <dsn>", "target Postgres DSN (prefer --target-password-env instead of embedding a password)")
      .option("--source-password-env <var>", "engine env var holding source password (^DBLAB_CDC_SOURCE_[A-Z0-9_]+$)")
      .option("--target-password-env <var>", "engine env var holding target password (^DBLAB_CDC_TARGET_[A-Z0-9_]+$)")
      .option("--source-sslpassword-env <var>", "engine env var holding source client-key passphrase")
      .option("--target-sslpassword-env <var>", "engine env var holding target client-key passphrase")
      .option("--slot <name>", "logical replication slot name (default: dblab_cdc_slot)")
      .option("--publication <name>", "logical replication publication name (default: dblab_cdc_pub)")
      .option("--create-publication", "create a FOR ALL TABLES publication if missing")
      .option("--create-slot", "allow creating or recreating the replication slot")
      .option("--temporary-slot", "create a temporary replication slot")
      .option("--force-resync", "reset replication position and re-copy tables when combined with --initial-copy")
      .option("--install-ddl-trigger", "install event trigger on source for DDL capture")
      .option("--initial-copy", "run masked initial snapshot copy before streaming WAL")
      .option("--start-lsn <lsn>", "explicit WAL start LSN")
      .option("--ddl-mode <mode>", `DDL capture mode: ${CDC_DDL_MODES.join(", ")}`)
      .option("--masking-config <yaml-file>", "path to masking policy YAML file")
      .option("--pool <name>", "storage pool name");

  const loadCdcStartOptions = (opts: CdcFlags): CdcStartOptions => {
    let base: Record<string, unknown> = {};
    if (opts.config) {
      if (!fs.existsSync(opts.config)) throw validationError(`no such CDC config file: ${opts.config}`, "file_not_found");
      try {
        const parsed = JSON.parse(fs.readFileSync(opts.config, "utf8"));
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw validationError(`CDC config file ${opts.config} must contain a JSON object`, "invalid_cdc_config");
        }
        base = parsed as Record<string, unknown>;
      } catch (err) {
        if (err instanceof Error && err.name === "CliContractError") throw err;
        throw validationError(`invalid JSON in ${opts.config}: ${(err as Error).message}`, "invalid_cdc_config");
      }
    }
    let maskingConfigYaml = typeof base.masking_config_yaml === "string" ? base.masking_config_yaml : undefined;
    if (opts.maskingConfig) {
      if (!fs.existsSync(opts.maskingConfig)) throw validationError(`no such masking config file: ${opts.maskingConfig}`, "file_not_found");
      maskingConfigYaml = fs.readFileSync(opts.maskingConfig, "utf8");
    }
    const strOr = (flag: string | undefined, key: string): string | undefined =>
      flag ?? (typeof base[key] === "string" ? (base[key] as string) : undefined);
    const boolOr = (flag: boolean | undefined, key: string): boolean | undefined =>
      flag !== undefined ? flag : typeof base[key] === "boolean" ? (base[key] as boolean) : undefined;
    return {
      sourceDsn: strOr(opts.sourceDsn, "source_dsn") ?? "",
      targetDsn: strOr(opts.targetDsn, "target_dsn") ?? "",
      sourcePasswordEnv: strOr(opts.sourcePasswordEnv, "source_password_env"),
      targetPasswordEnv: strOr(opts.targetPasswordEnv, "target_password_env"),
      sourceSslPasswordEnv: strOr(opts.sourceSslpasswordEnv, "source_sslpassword_env"),
      targetSslPasswordEnv: strOr(opts.targetSslpasswordEnv, "target_sslpassword_env"),
      slotName: strOr(opts.slot, "slot_name"),
      publicationName: strOr(opts.publication, "publication_name"),
      createPublication: boolOr(opts.createPublication, "create_publication"),
      createSlot: boolOr(opts.createSlot, "create_slot"),
      temporarySlot: boolOr(opts.temporarySlot, "temporary_slot"),
      forceResync: boolOr(opts.forceResync, "force_resync"),
      installDdlTrigger: boolOr(opts.installDdlTrigger, "install_ddl_trigger"),
      runInitialCopy: boolOr(opts.initialCopy, "run_initial_copy"),
      startLsn: strOr(opts.startLsn, "start_lsn"),
      ddlCaptureMode: strOr(opts.ddlMode, "ddl_capture_mode") as CdcDdlMode | undefined,
      slotPollSeconds: typeof base.slot_poll_seconds === "number" ? base.slot_poll_seconds : undefined,
      catalogPollSeconds: typeof base.catalog_poll_seconds === "number" ? base.catalog_poll_seconds : undefined,
      warnLagPercent: typeof base.warn_lag_percent === "number" ? base.warn_lag_percent : undefined,
      pauseLagPercent: typeof base.pause_lag_percent === "number" ? base.pause_lag_percent : undefined,
      maxLagBytes: typeof base.max_lag_bytes === "number" ? base.max_lag_bytes : undefined,
      maskingConfigYaml,
      maskingConfig: base.masking_config && typeof base.masking_config === "object" ? (base.masking_config as Record<string, unknown>) : undefined,
      maskingSalt: typeof base.masking_salt === "string" ? base.masking_salt : undefined,
      pool: strOr(opts.pool, "pool"),
    };
  };

  withV5Options(org(cdc.command("status")))
    .description("show continuous logical CDC state, lag, fail-closed holds, and masking provenance (GET /cdc/status)")
    .action(async (opts: V5CommonOpts) => {
      await run(opts, (d: unknown) => formatCdcStatus(d as any), async (w) => {
        const { client } = await clientFor(opts, deps, w);
        return ok(await client.cdcStatus());
      });
    });

  withCdcStartOptions(withV5Options(org(cdc.command("check"))))
    .description("run read-only prerequisite checks before starting CDC (POST /cdc/check; exit 4 if any check fails)")
    .addHelpText("after", "\nExit codes: 0 all checks pass/warn, 1 failed, 2 invalid input, 4 preflight check failed.")
    .action(async (opts: CdcFlags) => {
      await run(opts, (d: unknown) => formatCdcPreflight(d as any), async (w) => {
        const req = loadCdcStartOptions(opts);
        const { client } = await clientFor(opts, deps, w);
        const report = await client.cdcCheck(req);
        if (!report.ok) {
          const failed = report.checks.filter((c) => c.status === "fail").length;
          return makeEnvelope({
            code: EXIT_POLICY_FAILED,
            data: report,
            error: { message: `CDC preflight failed: ${failed} check(s) failed`, reason: "cdc_preflight_failed" },
          });
        }
        return ok(report);
      }, false, true);
    });

  withCdcStartOptions(withV5Options(org(cdc.command("start"))))
    .description("start continuous logical CDC consumer and masked applier (POST /cdc/start; admin token only)")
    .action(async (opts: CdcFlags) => {
      await run(opts, (d: unknown) => formatCdcStatus(d as any), async (w) => {
        const req = loadCdcStartOptions(opts);
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(await client.cdcStart(req));
      });
    });

  withV5Options(org(cdc.command("stop")))
    .description("stop continuous logical CDC and optionally tear down source objects (POST /cdc/stop; admin token only)")
    .option("--drop-slot", "drop the logical replication slot on the source")
    .option("--drop-publication", "drop the publication on the source")
    .option("--uninstall-ddl-trigger", "uninstall the DDL capture event trigger on the source")
    .action(async (opts: V5CommonOpts & { dropSlot?: boolean; dropPublication?: boolean; uninstallDdlTrigger?: boolean }) => {
      await run(opts, (d: unknown) => formatCdcStatus(d as any), async (w) => {
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(
          await client.cdcStop({
            dropSlot: !!opts.dropSlot,
            dropPublication: !!opts.dropPublication,
            uninstallDdlTrigger: !!opts.uninstallDdlTrigger,
          })
        );
      });
    });

  withV5Options(org(cdc.command("approve-column <table> [column]")))
    .description("approve a held column after review so CDC resumes and clears fail-closed hold (accepts `<table> <column>` or `<table>.<column>`)")
    .option("--rule <rule>", "masking rule to bind to the approved column")
    .option("--allow-unmasked", "explicitly approve the column without a masking rule")
    .option("--resume", "resume CDC immediately after approving the column")
    .action(async (tableArg: string, columnArg: string | undefined, opts: V5CommonOpts & { rule?: string; allowUnmasked?: boolean; resume?: boolean }) => {
      await run(opts, (d: unknown) => formatCdcStatus(d as any), async (w) => {
        let table = tableArg.trim();
        let column = columnArg?.trim() ?? "";
        if (!column && table.includes(".")) {
          const idx = table.lastIndexOf(".");
          column = table.slice(idx + 1).trim();
          table = table.slice(0, idx).trim();
        }
        if (!table || !column) {
          throw validationError("pass <table> <column> or <table>.<column>", "invalid_column");
        }
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(await client.cdcApproveColumn(table, column, { rule: opts.rule, allowUnmasked: opts.allowUnmasked, resume: opts.resume }));
      });
    });

  // ---- Supabase companion stack (including zero-egress PII preview) --------
  const supabase = dblab.command("supabase").description("Supabase companion stack on a branch/clone (DBLab 5)");
  withV5Options(org(supabase.command("up <branch-id>")))
    .description("start a Supabase companion stack on a branch/clone (POST /supabase/branch/{id}/stack)")
    .option("--tier <tier>", `stack tier: ${SUPABASE_TIERS.join(", ")}`, "api")
    .option("--pii-isolated", "enable zero-egress internal network isolation for unmasked PII previews")
    .option("--app-image <image>", "optional app container image to run alongside the DB inside the preview network")
    .addHelpText("after", "\nExit codes: 0 ok, 1 failed, 2 invalid input or incompatible.")
    .action(async (branchId: string, opts: V5CommonOpts & { tier?: string; piiIsolated?: boolean; appImage?: string }) => {
      await run(opts, (d: unknown) => formatSupabaseStack(d as any), async (w) => {
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(
          await client.supabaseUp(branchId, {
            tier: opts.tier as SupabaseTier | undefined,
            piiIsolated: !!opts.piiIsolated,
            appContainerImage: opts.appImage,
          })
        );
      });
    });
  withV5Options(org(supabase.command("status <branch-id>")))
    .description("show the Supabase companion stack status for a branch/clone")
    .action(async (branchId: string, opts: V5CommonOpts) => {
      await run(opts, (d: unknown) => formatSupabaseStack(d as any), async (w) => {
        const { client } = await clientFor(opts, deps, w);
        return ok(await client.supabaseStatus(branchId));
      });
    });
  withV5Options(org(supabase.command("down <branch-id>")))
    .description("stop and remove the Supabase companion stack for a branch/clone")
    .action(async (branchId: string, opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => {
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        await client.supabaseDown(branchId);
        return ok({ branch_id: branchId, stopped: true });
      });
    });
  withV5Options(org(supabase.command("auth-as <branch-id>")))
    .description("mint a Supabase JWT and RLS session SQL for a user on a branch (POST /supabase/branch/{id}/auth-as)")
    .option("--user-id <id>", "user UUID (JWT sub)")
    .option("--email <email>", "user email")
    .option("--role <role>", "Postgres/Supabase role", "authenticated")
    .option("--ttl <seconds>", "token lifetime in seconds (60..86400)", "3600")
    .option("--claims <json>", "extra JWT claims JSON object (app_metadata / user_metadata)")
    .action(async (branchId: string, opts: V5CommonOpts & { userId?: string; email?: string; role?: string; ttl?: string; claims?: string }) => {
      await run(opts, undefined, async (w) => {
        const ttlSeconds = opts.ttl !== undefined ? parsePositiveInt("--ttl", opts.ttl, { min: 60, max: 86_400 }) : 3600;
        let claims: Record<string, unknown> | undefined;
        if (opts.claims) {
          try {
            const parsed = JSON.parse(opts.claims);
            if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
              throw new Error("expected a JSON object");
            }
            claims = parsed as Record<string, unknown>;
          } catch (err) {
            throw validationError(`invalid --claims JSON: ${(err as Error).message}`, "invalid_claims");
          }
        }
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(await client.supabaseAuthAs(branchId, {
          userId: opts.userId,
          email: opts.email,
          role: opts.role,
          ttlSeconds,
          claims,
        }));
      });
    });
  withV5Options(org(supabase.command("inbox <branch-id>")))
    .description("read Mailpit messages captured for a Supabase branch preview (GET /supabase/branch/{id}/inbox)")
    .option("--limit <n>", "max messages to return (1..50)")
    .option("--latest", "return only the latest message")
    .action(async (branchId: string, opts: V5CommonOpts & { limit?: string; latest?: boolean }) => {
      await run(opts, undefined, async (w) => {
        const limit = opts.limit !== undefined ? parsePositiveInt("--limit", opts.limit, { min: 1, max: 50 }) : undefined;
        const { client } = await clientFor(opts, deps, w);
        return ok(await client.supabaseInbox(branchId, { limit, latest: !!opts.latest }));
      });
    });

  // ---- Governance & provenance ---------------------------------------------
  const governance = dblab.command("governance").description("DBLab 5 governance policy, provenance, and pre-flight evaluation");
  const govPolicy = withV5Options(org(governance.command("policy")))
    .description("view or update the engine governance policy (GET/PUT /governance/policy)")
    .action(async (opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => ok(await (await clientFor(opts, deps, w)).client.governancePolicyGet()));
    });
  withV5Options(org(govPolicy.command("get")))
    .description("fetch the active engine governance policy (GET /governance/policy)")
    .action(async (opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => ok(await (await clientFor(opts, deps, w)).client.governancePolicyGet()));
    });
  withV5Options(org(govPolicy.command("set")))
    .description("update the engine governance policy from a JSON file (PUT /governance/policy; admin token only)")
    .option("--file <json-file>", "path to governance policy JSON ('-' = stdin; required)")
    .action(async (opts: V5CommonOpts & { file: string }) => {
      await run(opts, undefined, async (w) => {
        if (!opts.file) throw validationError("--file is required", "missing_option");
        const policyObj = readJsonObjectFile(opts.file, "governance policy");
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(await client.governancePolicySet(policyObj));
      });
    });
  // Commander lets a parent with subcommands take its options from anywhere on the line, so
  // `pull remotes list --engine-url X` sets X on `pull`. Hand those values to the leaf that runs.
  // (Positional options would need every ancestor, the root program included, to opt in.)
  for (const parent of [pullCmd, govPolicy]) {
    parent.hook("preAction", (_hooked, leaf) => {
      for (const o of leaf === parent ? [] : leaf.options) {
        const key = o.attributeName();
        if (leaf.getOptionValue(key) === undefined && parent.getOptionValue(key) !== undefined) {
          leaf.setOptionValue(key, parent.getOptionValue(key));
        }
      }
    });
  }
  withV5Options(org(governance.command("provenance <id>")))
    .description("inspect masking and lineage provenance for a snapshot, branch, or clone (GET /governance/provenance/{id})")
    .action(async (id: string, opts: V5CommonOpts) => {
      await run(opts, undefined, async (w) => ok(await (await clientFor(opts, deps, w)).client.governanceProvenance(id)));
    });
  withV5Options(org(governance.command("evaluate")))
    .description("evaluate whether a clone or pull action is allowed under current governance policy (POST /governance/evaluate)")
    .option("--action <clone|pull>", "action to evaluate: clone or pull (required)")
    .option("--snapshot <id>", "snapshot id to evaluate against")
    .option("--user <user>", "actor user identifier")
    .option("--agent <agent>", "actor agent identifier")
    .option("--storage-bytes <bytes>", "requested storage bytes")
    .action(async (opts: V5CommonOpts & { action: string; snapshot?: string; user?: string; agent?: string; storageBytes?: string }) => {
      await run(opts, undefined, async (w) => {
        if (!opts.action) throw validationError("--action is required", "missing_option");
        const requestedStorageBytes = opts.storageBytes !== undefined
          ? parsePositiveInt("--storage-bytes", opts.storageBytes, { min: 0 })
          : undefined;
        const { client } = await clientFor(opts, deps, w);
        const decision = await client.governanceEvaluate({
          action: opts.action as "clone" | "pull",
          snapshotId: opts.snapshot,
          user: opts.user,
          agent: opts.agent,
          requestedStorageBytes,
        });
        if (decision && typeof decision === "object" && (decision as Record<string, unknown>).allowed === false) {
          return makeEnvelope({
            code: EXIT_POLICY_FAILED,
            data: decision,
            error: { message: String((decision as Record<string, unknown>).reason ?? "denied by governance policy"), reason: "policy_denied" },
          });
        }
        return ok(decision);
      });
    });

  // ---- Clone / Branch / Snapshot deletion protection (PATCH) ---------------
  const cloneCmd = dblab.commands.find((c) => c.name() === "clone") ?? dblab.command("clone").description("DBLab clones");
  withV5Options(org(cloneCmd.command("protect <clone-id>")))
    .description("set or clear deletion protection on a clone (PATCH /clone/{id})")
    .option("--unprotect", "clear deletion protection instead of enabling it")
    .option("--duration-minutes <n>", "protection duration in minutes")
    .action(async (cloneId: string, opts: V5CommonOpts & { unprotect?: boolean; durationMinutes?: string }) => {
      await run(opts, undefined, async (w) => {
        const protectionDurationMinutes = opts.durationMinutes !== undefined
          ? parsePositiveInt("--duration-minutes", opts.durationMinutes, { min: 0, max: 525_600 })
          : undefined;
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        return ok(await client.cloneProtect(cloneId, { protected: !opts.unprotect, protectionDurationMinutes }));
      });
    });

  const snapshotCmd = dblab.commands.find((c) => c.name() === "snapshot") ?? dblab.command("snapshot").description("DBLab snapshots");
  withV5Options(org(snapshotCmd.command("protect <snapshot-id>")))
    .description("set/clear deletion protection or scheduled deleteAt on a snapshot (PATCH /snapshot/{id})")
    .option("--unprotect", "clear deletion protection instead of enabling it")
    .option("--duration-minutes <n>", "protection duration in minutes")
    .option("--delete-at <rfc3339>", "schedule snapshot deletion at an RFC3339 timestamp (mutually exclusive with protection)")
    .action(async (snapshotId: string, opts: V5CommonOpts & { unprotect?: boolean; durationMinutes?: string; deleteAt?: string }) => {
      await run(opts, undefined, async (w) => {
        const protectionDurationMinutes = opts.durationMinutes !== undefined
          ? parsePositiveInt("--duration-minutes", opts.durationMinutes, { min: 0, max: 525_600 })
          : undefined;
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        const prot = opts.deleteAt ? (opts.unprotect ? false : undefined) : !opts.unprotect;
        return ok(await client.snapshotProtect(snapshotId, {
          protected: prot,
          protectionDurationMinutes,
          deleteAt: opts.deleteAt,
        }));
      });
    });

  // ---- branch bindings (G2) & protection -----------------------------------
  const branch = dblab.commands.find((c) => c.name() === "branch") ?? dblab.command("branch").description("DBLab branches");
  withV5Options(org(branch.command("protect <branch-name>")))
    .description("set/clear deletion protection or scheduled deleteAt on a branch (PATCH /branch/{name})")
    .option("--unprotect", "clear deletion protection instead of enabling it")
    .option("--duration-minutes <n>", "protection duration in minutes")
    .option("--delete-at <rfc3339>", "schedule branch deletion at an RFC3339 timestamp (mutually exclusive with protection)")
    .action(async (branchName: string, opts: V5CommonOpts & { unprotect?: boolean; durationMinutes?: string; deleteAt?: string }) => {
      await run(opts, undefined, async (w) => {
        const protectionDurationMinutes = opts.durationMinutes !== undefined
          ? parsePositiveInt("--duration-minutes", opts.durationMinutes, { min: 0, max: 525_600 })
          : undefined;
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        const prot = opts.deleteAt ? (opts.unprotect ? false : undefined) : !opts.unprotect;
        return ok(await client.branchProtect(branchName, {
          protected: prot,
          protectionDurationMinutes,
          deleteAt: opts.deleteAt,
        }));
      });
    });
  const bindingRender = (d: unknown) => {
    const x = d as any;
    if (Array.isArray(x)) return formatBindingsTable(x);
    if (x?.binding) return `${x.binding.git_branch} → ${x.binding.dblab_branch}${x.binding.clone_id ? ` (clone ${x.binding.clone_id})` : ""}${x.via ? ` [via ${x.via}]` : ""}`;
    if (Array.isArray(x?.removed)) return x.removed.length ? `unbound ${x.removed.map((b: any) => `${b.git_branch} → ${b.dblab_branch}`).join(", ")}` : "nothing to unbind";
    return formatBindingsTable([x]);
  };
  withV5Options(branch.command("bind"), false)
    .description("bind this git branch/worktree (and PR) to a DBLab branch and clone in .dblab/branches.json")
    .option("--dblab-branch <name>", "DBLab branch (default: derived from the git branch)")
    .option("--clone <id>", "DBLab clone id")
    .option("--pr <number>", "PR/MR number (default: from CI env)")
    .option("--git-branch <name>", "git branch (default: current)")
    .option("--project <id|alias>", "record the Cloud project the branch lives on")
    .option("--engine-url <url>", "record the direct DBLab engine URL (origin) the branch lives on")
    .action(async (opts: V5CommonOpts & { dblabBranch?: string; clone?: string; pr?: string; gitBranch?: string }) => {
      await run(opts, bindingRender, async () => {
        const pr = opts.pr === undefined ? undefined : parsePositiveInt("--pr", opts.pr);
        const targetFields = resolveOptionalStoredTarget(opts, deps);
        return ok(bindBranch(gitCtx(deps), {
          dblabBranch: opts.dblabBranch,
          cloneId: opts.clone,
          prNumber: pr,
          gitBranch: opts.gitBranch,
          project: targetFields.project,
          engineOrigin: targetFields.engine_origin,
        }));
      });
    });
  withV5Options(branch.command("unbind"), false)
    .description("remove a binding (default: this git branch/worktree)")
    .option("--pr <number>", "remove the PR's binding")
    .option("--git-branch <name>", "remove this git branch's bindings")
    .option("--dblab-branch <name>", "remove every binding of this DBLab branch")
    .action(async (opts: V5CommonOpts & { pr?: string; gitBranch?: string; dblabBranch?: string }) => {
      await run(opts, bindingRender, async () => {
        const pr = opts.pr === undefined ? undefined : parsePositiveInt("--pr", opts.pr);
        return ok({ removed: unbindBranch(gitCtx(deps), { prNumber: pr, gitBranch: opts.gitBranch, dblabBranch: opts.dblabBranch }) });
      });
    });
  withV5Options(branch.command("current"), false)
    .description("the DBLab branch/clone bound to this git branch/worktree/PR (exit 2 when none)")
    .action(async (opts: V5CommonOpts) => {
      await run(opts, bindingRender, async () => {
        const ctx = gitCtx(deps);
        const hit = resolveBinding(ctx);
        if (!hit) {
          return makeEnvelope({
            code: EXIT_VALIDATION_OR_COMPAT,
            error: { message: `no DBLab branch bound to ${ctx.gitBranch ?? "this worktree"}: pgai dblab branch bind`, reason: "not_bound" },
            data: { git_branch: ctx.gitBranch, worktree_path: ctx.worktreePath, pr_number: ctx.prNumber },
          });
        }
        return ok(hit);
      });
    });
  withV5Options(branch.command("bindings"), false)
    .description("list this repo's git ↔ DBLab branch bindings (.dblab/branches.json)")
    .action(async (opts: V5CommonOpts) => {
      await run(opts, bindingRender, async () => ok(listBindings(gitCtx(deps))));
    });

  // ---- joe v5 (E2 + E4 + E6) -----------------------------------------------
  withV5Options(org(joe.command("sessions")))
    .description("list embedded-Joe sessions on a DBLab 5 engine")
    .action(async (opts: V5CommonOpts) => {
      const current = readJoeState().session_id;
      await run(opts, (d: any) => formatTable(["", "SESSION", "BRANCH", "CLONE", "COMMANDS", "LAST"], (d as any[]).map((s) => [s.id === current ? "*" : "", s.id, s.branch ?? "-", s.clone_id ?? "-", s.commands === null ? "-" : String(s.commands), s.last_command_at ?? "-"])),
        async (w) => ok(await (await clientFor(opts, deps, w)).client.joeSessions()));
    });
  withV5Options(org(joe.command("session <id>")))
    .description("inspect a single embedded-Joe session (GET /joe/sessions/{id})")
    .action(async (id: string, opts: V5CommonOpts) => {
      await run(
        opts,
        (d: any) => `Joe session ${d.id} (branch ${d.branch ?? "-"}, clone ${d.clone_id ?? "-"}, commands ${d.commands ?? "-"})`,
        async (w) => ok(await (await clientFor(opts, deps, w)).client.joeSessionGet(id))
      );
    });
  withV5Options(org(joe.command("create")))
    .description("create a persistent per-user Joe session (auto-provisions a clone when --clone is omitted)")
    .option("--name <name>", "session label")
    .option("--branch <branch>", "branch to start the session on")
    .option("--clone <id>", "attach to an existing clone instead of provisioning a new one")
    .option("--snapshot <id>", "provision the session clone from a specific snapshot")
    .action(async (opts: V5CommonOpts & { name?: string; branch?: string; clone?: string; snapshot?: string }) => {
      await run(opts, (d: any) => `created Joe session ${d.id} (branch ${d.branch ?? "-"}, clone ${d.clone_id ?? "-"})`, async (w) => {
        const { client, target } = await clientFor(opts, deps, w, { mutating: true });
        const sess = await client.joeSessionCreate({
          name: opts.name,
          branch: opts.branch,
          cloneId: opts.clone,
          snapshotId: opts.snapshot,
        });
        if (sess.id) {
          writeJoeState({
            session_id: sess.id,
            ...(sess.clone_id ? { clone_id: sess.clone_id } : {}),
            ...targetIdentity(target),
          });
        }
        return ok(sess);
      });
    });
  withV5Options(org(joe.command("branch <branch>")))
    .description("switch the current Joe session to another branch (provisions a clone on that branch and cleans up the old one)")
    .option("--session <id>", "the session (default: current session)")
    .action(async (branchName: string, opts: V5CommonOpts & { session?: string }) => {
      await run(opts, (d: any) => `switched Joe session ${d.id} to branch ${d.branch ?? branchName} (clone ${d.clone_id ?? "-"})`, async (w) => {
        const state = readJoeState();
        const sessionId = opts.session ?? state.session_id;
        if (!sessionId) throw validationError("no Joe session: pass --session <id> or run 'pgai joe create'", "no_session");
        const { client, target } = await clientFor(opts, deps, w, {
          mutating: true,
          savedState: !opts.session
            ? {
                label: `saved Joe session "${sessionId}"`,
                target: { project: state.project, engine_origin: state.engine_origin },
                hint: "pass --session <id> explicitly or re-bind with 'pgai joe switch' for this target",
              }
            : undefined,
        });
        const sess = await client.joeSessionUpdate(sessionId, { branch: branchName });
        if (!opts.session && sess.id) {
          writeJoeState({
            session_id: sess.id,
            ...(sess.clone_id ? { clone_id: sess.clone_id } : {}),
            ...targetIdentity(target),
          });
        }
        return ok(sess);
      });
    });
  withV5Options(org(joe.command("delete <session>")))
    .description("delete a Joe session (and destroy its engine-created clone once unused)")
    .action(async (session: string, opts: V5CommonOpts) => {
      await run(opts, (d: any) => `deleted Joe session ${d.session_id}`, async (w) => {
        const { client } = await clientFor(opts, deps, w, { mutating: true });
        const res = await client.joeSessionDelete(session);
        const cur = readJoeState();
        if (cur.session_id === res.session_id) {
          writeJoeState({});
        }
        return ok(res);
      });
    });
  withV5Options(org(joe.command("optimize")))
    .description("run the Joe query optimization loop on an isolated clone and emit an evidence bundle (or format an existing bundle offline)")
    .option("--clone <id>", "DBLab clone id to optimize on")
    .option("--dsn <dsn>", "clone Postgres DSN (or set PGAI_CLONE_DSN)")
    .option("--query <sql>", "SQL query to optimize")
    .option("--query-file <path|->", "read the SQL query from a file ('-' = stdin)")
    .option("--candidates <json-file>", "JSON file containing [{name, sql?, query?}, ...] candidates")
    .option("--candidate <name=sql>", "repeatable inline DDL candidate (name=SQL)", (v: string, prev: string[] = []) => [...prev, v], [])
    .option("--cold-passes <n>", "cold EXPLAIN passes per candidate", "1")
    .option("--warm-passes <n>", "warm EXPLAIN passes per candidate", "3")
    .option("--keep-savepoints", "retain candidate savepoints after the loop")
    .option("--keep-checkpoints", "alias for --keep-savepoints")
    .option("--format <bundle-json>", "offline: render a saved evidence bundle JSON as markdown")
    .action(async (opts: V5CommonOpts & {
      clone?: string;
      dsn?: string;
      query?: string;
      queryFile?: string;
      candidates?: string;
      candidate?: string[];
      coldPasses: string;
      warmPasses: string;
      keepSavepoints?: boolean;
      keepCheckpoints?: boolean;
      format?: string;
    }) => {
      await run(opts, (d: any) => d.markdown ?? formatBundleMarkdown(d.bundle), async (w) => {
        if (opts.format) {
          const raw = readJsonObjectFile(opts.format, "evidence bundle");
          const bundleObj = (raw.bundle && typeof raw.bundle === "object" ? raw.bundle : raw) as unknown;
          try {
            assertEvidenceBundle(bundleObj);
          } catch (err) {
            throw validationError(`invalid evidence bundle: ${(err as Error).message}`, "invalid_bundle");
          }
          return ok({ markdown: formatBundleMarkdown(bundleObj) });
        }

        const env = deps.env ?? process.env;
        const cloneId = opts.clone?.trim();
        if (!cloneId) throw validationError("--clone <id> is required (or pass --format <bundle.json>)", "missing_clone");
        const dsn = opts.dsn?.trim() || env.PGAI_CLONE_DSN?.trim();
        if (!dsn) throw validationError("--dsn <dsn> or PGAI_CLONE_DSN is required", "missing_dsn");
        const rawQuery = opts.queryFile ? readSqlFile(opts.queryFile, deps) : opts.query?.trim();
        if (!rawQuery) throw validationError("pass --query <sql> or --query-file <path>", "missing_query");
        const query = assertSingleStatement(rawQuery);

        const candidates: Candidate[] = [];
        if (opts.candidates) {
          const rawText = readSqlFile(opts.candidates, deps);
          let parsed: unknown;
          try {
            parsed = JSON.parse(rawText);
          } catch (err) {
            throw validationError(`invalid JSON in ${opts.candidates}: ${(err as Error).message}`, "invalid_candidates");
          }
          if (!Array.isArray(parsed)) throw validationError("candidates JSON must be an array", "invalid_candidates");
          for (const [idx, item] of parsed.entries()) {
            const r = item && typeof item === "object" ? (item as Record<string, unknown>) : {};
            const name = typeof r.name === "string" && r.name.trim() ? r.name.trim() : `candidate_${idx + 1}`;
            const sql = typeof r.sql === "string" && r.sql.trim() ? r.sql.trim() : undefined;
            const q = typeof r.query === "string" && r.query.trim() ? assertSingleStatement(r.query.trim()) : undefined;
            if (!sql && !q) throw validationError(`candidate ${name} needs sql or query`, "invalid_candidates");
            candidates.push({ name, sql, query: q });
          }
        }
        for (const spec of opts.candidate ?? []) {
          const eq = spec.indexOf("=");
          if (eq <= 0 || eq === spec.length - 1) {
            throw validationError(`--candidate expects name=SQL (got "${spec}")`, "invalid_candidates");
          }
          candidates.push({ name: spec.slice(0, eq).trim(), sql: spec.slice(eq + 1).trim() });
        }
        if (candidates.length === 0) {
          throw validationError("pass at least one candidate via --candidates <file> or --candidate name=SQL", "missing_candidates");
        }
        if (candidates.length > MAX_CANDIDATES) {
          throw validationError(`at most ${MAX_CANDIDATES} candidates allowed`, "too_many_candidates");
        }

        const coldPasses = parsePositiveInt("--cold-passes", opts.coldPasses, { min: 0, max: 10 });
        const warmPasses = parsePositiveInt("--warm-passes", opts.warmPasses, { min: 1, max: 10 });

        const target = resolveV5Target({
          engineUrl: opts.engineUrl,
          token: opts.token,
          project: opts.project,
          env,
          repoConfig: readRepoConfig(deps.cwd?.() ?? process.cwd()),
          warnings: w,
          mutating: true,
          trustedProjects: readLocalTrustedProjects(),
        });
        let ctx: DblabMcpContext;
        let instanceId: string;
        if (target.kind === "engine") {
          const backend = createDirectEngineBackend({ engineUrl: target.engineUrl, token: target.token, debug: !!opts.debug });
          ctx = { backend };
          instanceId = "direct";
        } else {
          const { apiKey, apiBaseUrl, orgId } = deps.resolveCloud(!!opts.debug, opts);
          const backend = createPlatformBackend({ apiKey, apiBaseUrl, orgId, debug: !!opts.debug });
          ctx = { backend };
          instanceId = await backend.resolveInstance(target.project);
        }
        const verifiedDsn = await assertDsnMatchesClone(ctx, instanceId, cloneId, dsn, env);
        const bundle = await runOptimizationLoop(cloneOptimizeDriver(ctx, instanceId, cloneId, verifiedDsn), {
          query,
          candidates,
          coldPasses,
          warmPasses,
          keepCheckpoints: !!(opts.keepSavepoints || opts.keepCheckpoints),
        });
        return ok({ bundle, markdown: formatBundleMarkdown(bundle) });
      });
    });
  withV5Options(joe.command("switch <session>"), false)
    .description("make a Joe session the default for plan/explain/exec/reset/history")
    .option("--clone <id>", "also pin the clone")
    .option("--engine-url <url>", "bind the saved session/clone to this direct DBLab engine URL")
    .option("--project <id|alias>", "bind the saved session/clone to this PostgresAI Cloud project")
    .action(async (session: string, opts: V5CommonOpts & { clone?: string }) => {
      await run(opts, (d: any) => `current Joe session: ${d.session_id}${d.clone_id ? ` (clone ${d.clone_id})` : ""}`, async () => {
        const id = session.trim();
        if (!/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/.test(id)) throw validationError(`invalid session "${session}"`, "invalid_session");
        const targetFields = resolveOptionalStoredTarget(opts, deps);
        const state: JoeState = {
          session_id: id,
          ...(opts.clone ? { clone_id: opts.clone } : {}),
          ...targetFields,
        };
        writeJoeState(state);
        return ok(state);
      });
    });
  withV5Options(org(joe.command("history")))
    .description("a Joe session's commands (default: the current session)")
    .option("--session <id>", "the session")
    .option("--limit <n>", "at most this many")
    .action(async (opts: V5CommonOpts & { session?: string; limit?: string }) => {
      await run(opts, (d: any) => formatTable(["COMMAND_ID", "CMD", "STATUS", "MS", "QUERY"], (d as any[]).map((h) => [h.command_id, h.command, h.status ?? "-", h.duration_ms === null ? "-" : String(h.duration_ms), h.query.replace(/\s+/g, " ").slice(0, 60)])),
        async (w) => {
          const state = opts.session ? undefined : readJoeState();
          const sessionId = opts.session ?? state?.session_id;
          if (!sessionId) throw validationError("no Joe session: pass --session <id> or run 'pgai joe switch <id>'", "no_session");
          const limit = opts.limit === undefined ? undefined : parsePositiveInt("--limit", opts.limit, { min: 1, max: 1000 });
          const savedState = state && {
            label: `saved Joe session "${sessionId}"`,
            target: { project: state.project, engine_origin: state.engine_origin },
            hint: "pass --session <id> explicitly or re-bind with 'pgai joe switch <session> --project <id>|--engine-url <url>'",
          };
          return ok(await (await clientFor(opts, deps, w, { savedState })).client.joeHistory(sessionId, limit));
        });
    });
  withV5Options(joe.command("format [file]"), false)
    .alias("plan-format")
    .description("render EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) as Joe's buffers-first text — offline; file or '-' for stdin")
    .option("--block-size <bytes>", "Postgres block size", "8192")
    .action(async (file: string | undefined, opts: V5CommonOpts & { blockSize: string }) => {
      await run(opts, (d: any) => d.text, async () => {
        const blockSize = parsePositiveInt("--block-size", opts.blockSize, { min: 1024, max: 65536 });
        const input = readSqlFile(file ?? "-", deps);
        try {
          return ok({ text: formatPlan(input, { blockSize }) });
        } catch (err) {
          throw validationError((err as Error).message, "invalid_plan");
        }
      }, true);
    });
}
