#!/usr/bin/env bun
import { registerSkillsCommand } from "../lib/skills";
import { ensureInitAuth } from "../lib/init-auth";

import { Command, Option } from "commander";
import pkg from "../package.json";
import buildInputs from "../build-inputs.json";
import * as config from "../lib/config";
import { isEpipe, writeStdout } from "../lib/stdout";
import * as yaml from "js-yaml";
import * as fs from "fs";
import * as path from "path";
import * as os from "os";
import { fileURLToPath } from "url";
import * as crypto from "node:crypto";
import { Client } from "pg";
import { startMcpServer, MCP_SURFACES, normalizeMcpSurface, type McpSurface } from "../lib/mcp-server";
import { createMcpHttpHandler, serveMcpHttp, platformTokenVerifier, createPlatformApiKeyChecker, formatHostForUrl, protectedResourceMetadataUrl } from "../lib/mcp-http-server";
import { createPlatformBackend } from "../lib/dblab-mcp";
import { fetchIssuesPage, issuesPageSummary, DEFAULT_ISSUES_LIMIT, MAX_ISSUES_PER_REQUEST, fetchIssueComments, createIssueComment, fetchIssue, recordIssueView, cliViewVia, createIssue, updateIssue, describeNotifyOutcome, checkNotifyPossible, updateIssueComment, fetchActionItem, fetchActionItems, createActionItem, updateActionItem, presentIssue, presentIssueListItem, parseIssuePriorities, parseUpdatedAfter, parseIssuesSort, type IssuePriority, type IssuesSort, type ConfigChange } from "../lib/issues";
import { fetchReports, fetchAllReports, fetchReportFiles, fetchReportFileData, renderMarkdownForTerminal, parseFlexibleDate, formatReportsForTerminal, type ReportKind } from "../lib/reports";
import { boxWords, CancelledError, dropMonitoringRole, clickhouseKeyHeld, LOOKUP_MS, NOT_CONFIRMED, STILL_CREATING, STILL_IN_PROGRESS, STOPPED_LOOKING, caNote, connect, connectStatus, httpStatus, pickPlace, planArg, type DeployOptions, resultLines, stepProgress, stepViewEnd, listedDatabase, errorText, databaseName, disconnectBilling, disconnecting, detectCloudProvider, parseClickhouseKey, parseUrl, platformDeps, progressText, providerArg, PROVIDERS, stateOf, type ConnectResult, type Database, type Provider, type Status, type SupabaseProject, supabaseProjectRows, terminalText, privateLinkOf, privateLinkFailure, overPrivateLink, stackTeardown, verifiedWords } from "../lib/connect";
import {
  addJoeQuery,
  executeJoeCommand,
  listProjects,
  getCommandOutput,
  formatJoeOutput,
  formatJoeOutputForLLM,
  formatJoeConsoleLine,
  formatProjectsTable,
  withJoePlanInsights,
  DEFAULT_BUDGET_MS,
  type JoeCommand,
  type JoeCommandOutput,
  type ExecuteJoeOutcome,
} from "../lib/joe";
import {
  analyzeExplainPlan,
  formatPlanForLLM,
  formatPlanInsightsText,
} from "../lib/plan-analysis";
import { registerMcpInstall } from "../lib/mcp-install";
import {
  resolveDblabInstanceId,
  createCloneWithExtras,
  parseSubcloneCount,
  validateSavepointName,
  listClones,
  getClone,
  resetClone,
  destroyClone,
  listBranches,
  createBranch,
  deleteBranch,
  branchLog,
  listSnapshots,
  createSnapshot,
  destroySnapshot,
} from "../lib/dblab";
import { canOpenBrowser, resolveBaseUrls, requestTimeoutSignal } from "../lib/util";
import { registerDblabDeployCommands, type DeployCliDeps } from "../lib/deploy-commands";
import { isV5Command, registerDblabV5Commands, runJoeV5, type JoeV5Opts, type V5CliDeps } from "../lib/dblab-v5-commands";
import { wantsV5Route } from "../lib/dblab-v5";
import { registerBillingCommands } from "../lib/billing";
import { registerPgtrueCommands } from "../lib/pgtrue";
import { registerForgeCommands } from "../lib/forge";
import { deleteInstance, deleteNotConfirmed, findInstance, instanceResult, listInstances, setInstanceVcpus, waitForInstance } from "../lib/mon-instances";
import { monitoringSteps, PRIVATELINK_STEPS, StepView } from "../lib/deploy";
import { DEPLOY_EXIT, databaseUrlArg, jsonOutput as deployJsonOutput, monitoringStatus, pickInstance, sharedDeployOptions, vcpusArg, waitMinutes } from "../lib/deploy-surface";
import {
  queryFailureMessage,
  queryTimeoutSeconds,
  enqueueQuery,
  awaitQueryResult,
  isTerminal,
  renderSql,
  sqlJson,
  resolveMonitoringInstanceId,
  runLocalSql,
} from "../lib/instance-query";
import type {
  CloudPlatform,
  MonitoringCliffsReport,
} from "../lib/cliffs";
import {
  fetchMonitoringDashboard,
  formatDashboardMarkdown,
  isValidDashboardVarName,
  orgLabelFromScope,
  parseDashboardUrl,
} from "../lib/mon-dashboard";
import { registerAasCollection, parseVcpus, aasSuccessMessage, aasArmingPath } from "../lib/aas-onboard";
import { uploadFile, downloadFile, buildMarkdownLink, uploadAttachments, appendAttachmentsToContent } from "../lib/storage";
import { addHostMetrics, removeHostMetrics } from "../lib/clickhouse";
import { cleanOrphanVolumes, composeDefinesService, composeProjectName, DEFAULT_GRAFANA_PORT, effectiveStore, DEFAULT_PGAI_MON_PORT, failedServices, grafanaBindNotice, hostPort, OLD_STACK_KEYSTONE, OLD_STACK_PROFILES, oldStackVolumeNames, parseComposePs, parseProjectPs, PGAI_MON_SERVICE, projectPsArgs, restartLoops, stackProblems, stackSwitchNotice, storeNotice } from "../lib/stack";
import { PGAI_MON_URL, isNameResolutionError, judgeTargetTestFailure, probePgaiMon } from "../lib/pgai-mon-health";
import { hostMetricsDir, rdsInstance, renderSupabaseScrapeConfig, writeScrapeFile } from "../lib/host-metrics";
import { detectProvider, applyInitPlan, applyUninitPlan, buildInitPlan, buildUninitPlan, checkCurrentUserPermissions, connectWithSslFallback, DEFAULT_MONITORING_USER, formatPermissionCheckMessages, KNOWN_PROVIDERS, maskConnectionString, renderInitPlanSql, describeInitScope, type InitPlan, resolveAdminConnection, resolvePrepareDbPassword, monitoringRoleExists, resolveProvider, validateProvider, verifyInitSetup, legacyHelperWarnings } from "../lib/init";
import { SupabaseClient, resolveSupabaseConfig, extractProjectRefFromUrl, applyInitPlanViaSupabase, verifyInitSetupViaSupabase, fetchPoolerDatabaseUrl, type PgCompatibleError } from "../lib/supabase";
import * as pkce from "../lib/pkce";
import * as authServer from "../lib/auth-server";
import { ORG_ENV, ORG_ID_ENV, OrgScopeError, configOrgIdForBody, getActiveOrgScope, listOrgs, createOrg, orgScopeHeaders, requireOrgScope, resolveOrgIdForBody, resolveOrgScope, setActiveOrgScope, type OrgOptions, type OrgScope } from "../lib/org-scope";
import { maskSecret } from "../lib/util";
import { raiseConnectAttemptTimeout } from "../lib/connect-timeout";
import { prepareDbPrivilegeAdvice, terminalDiagnosticLine } from "../lib/prepare-error";
import { createInterface } from "readline";
import { Writable } from "stream";
import * as childProcess from "child_process";
import { REPORT_GENERATORS, CHECK_INFO, generateAllReports, withCheckSummary } from "../lib/checkup";
import { getCheckupEntry } from "../lib/checkup-dictionary";
import { createCheckupReport, uploadCheckupReportJson, RpcError, formatRpcErrorForDisplay, withRetry, verifyApiKey } from "../lib/checkup-api";
import { generateCheckSummary } from "../lib/checkup-summary";
import { jsonConsole, runChild, writeEvent } from "../lib/json-stderr";
import {
  type Instance,
  InstancesParseError,
  loadInstances,
  buildInstance,
  splitChannelBinding,
  collectorConnection,
  newTargetUrl,
  testConnectionUrl,
  withVerifyFull,
  extractSslmode,
  addInstanceToFile,
  removeInstanceFromFile,
  buildClientConfig,
  sslOptionFromConnString,
  warnIfLaxSslmode,
  warnIfTransactionPoolerPort,
} from "../lib/instances";

// Node.js version check - require Node 18+
// Node 14 reached EOL in April 2023, Node 16 in September 2023.
// Node 18+ is required for native ESM, modern crypto APIs, and security updates.
const nodeVersion = parseInt(process.versions.node.split('.')[0], 10);
if (nodeVersion < 18) {
  console.error(`\x1b[31mError: postgresai requires Node 18 or higher.\x1b[0m`);
  console.error(`You are running Node.js ${process.versions.node}.`);
  console.error(`Please upgrade to Node.js 20 LTS or Node.js 22 for security updates.`);
  console.error(`\nDownload: https://nodejs.org/`);
  process.exit(1);
}

// Singleton readline interface for stdin prompts
let rl: ReturnType<typeof createInterface> | null = null;
function getReadline() {
  if (!rl) {
    rl = createInterface({ input: process.stdin, output: process.stdout });
  }
  return rl;
}
function closeReadline() {
  if (rl) {
    rl.close();
    rl = null;
  }
}

function stripMatchingQuotes(value: string): string {
  const trimmed = value.trim();
  const quote = trimmed[0];
  if (trimmed.length >= 2 && (quote === '"' || quote === "'") && trimmed.endsWith(quote)) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

/**
 * Required env vars contract for the monitoring stack.
 *
 * Keys listed here are required by the docker-compose stack and must exist in
 * `.env` for the stack to start cleanly. Each entry knows how to mint a safe
 * default if the key is missing. Existing values are always preserved
 * verbatim - this function is purely additive.
 *
 * This is the spine of the in-place upgrade story: when a user upgrades from
 * a version that didn't require a key (e.g. 0.14, pre-VM-auth) to one that
 * does (0.15), `ensureRequiredEnvVars` appends what's missing so the next
 * `docker compose up` doesn't fail with `missing "<KEY>" env var`.
 */
type EnvKeyDefault = {
  key: string;
  /** Default value or factory for green-field installs / first upgrade. */
  defaultValue: () => string;
  /** Key was introduced in this CLI version - used in human-readable migration logs. */
  introducedIn: string;
};

/**
 * The bearer token pgai-mon demands on every route but its liveness probe.
 * Grafana, the reporter and instance-jobs send it; compose passes it to each
 * from `.env`. Hex, so it survives any quoting a consumer applies.
 */
const PGAI_MON_TOKEN_KEY = "PGAI_MON_TOKEN";
/**
 * pgai-mon's read-only token: queries, no writes. Compose hands it to Grafana,
 * the reporter and instance-jobs in place of the full token, so a Grafana user
 * cannot push samples through the datasource.
 */
const PGAI_MON_READ_TOKEN_KEY = "PGAI_MON_READ_TOKEN";
/**
 * Shared bearer secret for GET /supabase/db-token on instance-jobs. Compose passes
 * it only to instance-jobs, pgai-mon and postgres-reports (never Grafana).
 */
const PGAI_SUPABASE_DB_TOKEN_SECRET_KEY = "PGAI_SUPABASE_DB_TOKEN_SECRET";

const REQUIRED_ENV_KEYS: EnvKeyDefault[] = [
  { key: "REPLICATOR_PASSWORD", defaultValue: () => crypto.randomBytes(32).toString("hex"), introducedIn: "0.13" },
  { key: PGAI_MON_TOKEN_KEY, defaultValue: () => crypto.randomBytes(32).toString("hex"), introducedIn: "0.18" },
  { key: PGAI_MON_READ_TOKEN_KEY, defaultValue: () => crypto.randomBytes(32).toString("hex"), introducedIn: "0.18" },
  { key: PGAI_SUPABASE_DB_TOKEN_SECRET_KEY, defaultValue: () => crypto.randomBytes(32).toString("hex"), introducedIn: "0.19" },
];

/**
 * `.env` keys of the old pgwatch + VictoriaMetrics stack: basic auth for the
 * metric store and its admin-endpoint keys. Nothing in the new stack reads
 * them. `mon local-install` drops them when it rewrites `.env`; the additive
 * `mon update` path leaves them where they are.
 */
const OLD_STACK_ENV_KEYS = [
  "VM_AUTH_USERNAME",
  "VM_AUTH_PASSWORD",
  "VM_DELETE_AUTH_KEY",
  "VM_SNAPSHOT_AUTH_KEY",
  "VM_FORCE_MERGE_AUTH_KEY",
  "VM_PPROF_AUTH_KEY",
];

/**
 * Read `.env` (if present), append any required keys that are missing, write
 * back at 0600, and return the list of keys that were added. The write goes to
 * a temp file and is renamed, so an interrupted run cannot truncate a file that
 * holds every secret the stack has.
 *
 * Idempotent: a second call is a no-op once all keys are present.
 *
 * Used by `mon local-install`, `mon update`, and `mon update-config` so the
 * in-place upgrade path picks up newly-required env vars without surprising
 * the user with a silent boot failure on `pgai-mon` / `grafana`.
 */
function ensureRequiredEnvVars(projectDir: string): string[] {
  const envFile = path.resolve(projectDir, ".env");
  const existing = fs.existsSync(envFile) ? fs.readFileSync(envFile, "utf8") : "";

  const added: string[] = [];
  const appendLines: string[] = [];
  let content = existing;

  for (const spec of REQUIRED_ENV_KEYS) {
    // Tolerate a leading `export ` and indentation: those lines are still read
    // by compose, and missing them appends a duplicate for the same key.
    const present = new RegExp(`^[ \t]*(?:export[ \t]+)?${spec.key}=`, "m");
    if (!present.test(content)) {
      appendLines.push(`${spec.key}=${spec.defaultValue()}`);
      added.push(spec.key);
      continue;
    }

    // A present-but-empty token is not a configured value: pgai-mon refuses
    // to start without one, and `cp .env.example .env` ships it blank. Fill it
    // in place rather than appending a second line for the same key.
    //
    // `KEY=""` and `KEY=''` count as blank - compose interpolates both to the
    // empty string. The `g` flag matters because compose reads the LAST
    // assignment of a duplicated key, so filling only the first would leave the
    // effective value empty while we reported the key as fixed. The replacement
    // is a function so a `$&` in a future default cannot be re-substituted.
    if (
      spec.key === PGAI_MON_TOKEN_KEY ||
      spec.key === PGAI_MON_READ_TOKEN_KEY ||
      spec.key === PGAI_SUPABASE_DB_TOKEN_SECRET_KEY
    ) {
      const blank = new RegExp(
        `^([ \t]*(?:export[ \t]+)?${spec.key}=)[ \t]*(?:""|'')?[ \t]*\r?$`,
        "gm",
      );
      if (blank.test(content)) {
        // One value for every occurrence of the key: two different secrets on
        // two lines for the same name is unreadable for whoever has to copy one
        // out. Keep the captured `export `/indent prefix - these .env files are
        // shell-sourced elsewhere in the repo, so dropping `export` changes
        // meaning.
        const value = spec.defaultValue();
        content = content.replace(blank, (_match, prefix: string) => `${prefix}${value}`);
        added.push(spec.key);
      }
    }
  }

  if (appendLines.length === 0 && content === existing) {
    return added;
  }

  // Append (don't overwrite) so we preserve order and any comments the user
  // may have added to their .env. Make sure we have a trailing newline first.
  const needsTrailingNewline = content.length > 0 && !content.endsWith("\n");
  const newContent =
    content +
    (needsTrailingNewline ? "\n" : "") +
    (appendLines.length > 0 ? appendLines.join("\n") + "\n" : "");
  writeEnvFile(envFile, newContent);

  return added;
}

/**
 * Write `.env` at 0600, atomically, preserving owner and any symlink.
 *
 * `writeFileSync`'s `mode` applies only when it creates the file, so writing
 * secrets over an ansible- or hand-made 0644 `.env` left them world-readable.
 * Every writer of this file goes through here (#359).
 */
function writeEnvFile(envFile: string, content: string): void {
  let before = "";
  try {
    before = fs.readFileSync(envFile, "utf8");
  } catch {
    /* no file yet */
  }
  // Resolve a symlink so the rename replaces the target, not the link.
  let targetFile = envFile;
  try {
    if (fs.existsSync(envFile)) targetFile = fs.realpathSync(envFile);
  } catch {
    /* fall back to the literal path */
  }

  const tmpFile = `${targetFile}.tmp`;
  fs.writeFileSync(tmpFile, content, { encoding: "utf8", mode: 0o600 });
  try {
    fs.chmodSync(tmpFile, 0o600);
    // Renaming replaces the inode, so carry the owner over: a Terraform box
    // owns the tree as postgres_ai while its documented commands use sudo, and
    // a root-owned .env breaks every later compose run.
    if (fs.existsSync(targetFile)) {
      const st = fs.statSync(targetFile);
      fs.chownSync(tmpFile, st.uid, st.gid);
    }
  } catch {
    /* best-effort hardening; the file is already written */
  }

  try {
    fs.renameSync(tmpFile, targetFile);
  } catch (error) {
    // Never leave a temp file holding every secret the stack has.
    try {
      fs.unlinkSync(tmpFile);
    } catch {
      /* nothing more we can do */
    }
    throw error;
  }

  // Compose takes a variable from the environment before .env. Bun loads the
  // .env of the working directory into the environment at startup, so a CLI
  // run by bun from the project directory carries the old value of every key:
  // after this write, compose would still use it (`mon update` pulled the new
  // stack's images with the old PGAI_TAG). Under bun, an environment value
  // equal to the one this write replaces follows the file. Node loads no
  // .env: there, a value in the environment was exported by the user and
  // wins, as it does in compose.
  if (!process.versions.bun) return;
  for (const key of new Set([...before.matchAll(/^[ \t]*(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)=/gm)].map((m) => m[1]))) {
    const was = parseEnvValue(before, key);
    const now = parseEnvValue(content, key);
    if (was === now || process.env[key] !== was) continue;
    if (now === undefined) delete process.env[key];
    else process.env[key] = now;
  }
}

/**
 * Env keys that `mon local-install` owns: it rewrites them on every run.
 * Everything else found in an existing `.env` is operator-owned (set by
 * ansible or by hand) and must survive the rewrite — silently dropping keys
 * such as QUERYID_RETENTION_HOURS reverted customers to the short compose
 * defaults, which deleted their metrics weeks later. The old stack's keys
 * (OLD_STACK_ENV_KEYS) are dropped rather than preserved.
 */
/** compose's `scale:` for Grafana; "0" leaves Grafana out of the stack. */
const GRAFANA_SCALE_KEY = "GRAFANA_SCALE";

/** Is Grafana part of the stack, given GRAFANA_SCALE as compose reads it? */
export function grafanaEnabled(scale: string | null | undefined): boolean {
  return scale === null || scale === undefined || stripMatchingQuotes(scale.trim()) !== "0";
}

const LOCAL_INSTALL_MANAGED_ENV_KEYS = [
  "PGAI_TAG",
  "PGAI_REGISTRY",
  "GF_SECURITY_ADMIN_PASSWORD",
  "REPLICATOR_PASSWORD",
  PGAI_MON_TOKEN_KEY,
  PGAI_MON_READ_TOKEN_KEY,
  "PGAI_SUPABASE_DB_TOKEN",
  PGAI_SUPABASE_DB_TOKEN_SECRET_KEY,
  // Owned here so the managed block writes it once, rather than preserving a
  // stale copy alongside the new one. postgresai#366.
  "PGAI_INSTANCE_ID",
  "INSTANCE_JOBS_USER",
  // Rewritten, but MERGED rather than replaced: this run only adds or removes
  // its own profile token and carries every other one over. See
  // composeProfilesValue. A run that expresses no opinion re-emits the
  // existing value unchanged, so listing it here is what stops the preserve
  // loop appending a second copy. postgresai#381.
  "COMPOSE_PROFILES",
  // Set by --no-grafana, removed by --grafana, carried over otherwise.
  GRAFANA_SCALE_KEY,
];

/**
 * The compose profile that gates the instance-jobs container.
 *
 * Enabling is a value in `.env`, not a `--profile` argument, because every
 * `mon` command would otherwise have to pass it: compose reads COMPOSE_PROFILES
 * from `.env` by itself, so a plain `up -d` / `pull` / `down` covers the
 * service once the key is there. postgresai#381.
 */
const INSTANCE_JOBS_PROFILE = "instance-jobs";

/**
 * The compose profile that gates the demo database (target-db) and its hot
 * standby. Without it a managed or self-hosted box would run a second Postgres
 * with the well-known demo password next to the real target.
 */
const DEMO_PROFILE = "demo";

/**
 * Written by `mon local-install --prestart` once the stack's infrastructure is
 * up with no target. `--continue-prestarted` takes a running stack only when
 * this file is there, so a plain re-run over a configured box still refuses.
 */
const PRESTARTED_MARKER = ".prestarted";
/** What the marker becomes once --continue-prestarted has configured the stack. */
const PRESTARTED_DONE_MARKER = ".prestarted.done";

/**
 * What `--prestart` starts: pgai-mon and Grafana. pgai-mon reloads
 * instances.yml when it changes, so it can start with an empty target list.
 * Not the reporter: it reads the target at start (TARGET_READER_SERVICES).
 */
const PRESTART_SERVICES = [PGAI_MON_SERVICE, "grafana"];

/** Containers that read the target list at start, recreated when they already run. */
const TARGET_READER_SERVICES = ["postgres-reports"];

/**
 * The COMPOSE_PROFILES value to write, given what `.env` already has and what
 * this run asks for.
 *
 * `want === undefined` means "no opinion": the existing value is carried over
 * verbatim (deduplicated), so a plain `mon local-install` never turns the
 * channel on or off by accident. `true` adds the profile, `false` removes it.
 *
 * Other profiles are preserved: this stack defines only `instance-jobs` today,
 * but COMPOSE_PROFILES is compose's own variable and an operator may have put
 * something else there. Returns null when nothing is left to write.
 */
export function composeProfilesValue(
  existing: string | null | undefined,
  want?: boolean,
  profile = INSTANCE_JOBS_PROFILE,
): string | null {
  const profiles: string[] = [];
  for (const raw of (existing ?? "").split(",")) {
    const token = raw.trim();
    if (token && !profiles.includes(token)) profiles.push(token);
  }

  const at = profiles.indexOf(profile);
  if (want === true && at === -1) profiles.push(profile);
  if (want === false && at !== -1) profiles.splice(at, 1);

  return profiles.length > 0 ? profiles.join(",") : null;
}

/** Is `profile` on, given a COMPOSE_PROFILES value? */
export function profileEnabled(composeProfiles: string | null | undefined, profile: string): boolean {
  return (composeProfiles ?? "")
    .split(",")
    .map((p) => p.trim())
    .includes(profile);
}

/** Is the instance-jobs profile on, given a COMPOSE_PROFILES value? */
export function instanceJobsProfileEnabled(composeProfiles: string | null | undefined, profile = INSTANCE_JOBS_PROFILE): boolean {
  return profileEnabled(composeProfiles, profile);
}

/**
 * What this `mon local-install` run asks for: the flag if given, else
 * PGAI_INSTANCE_JOBS, else nothing.
 *
 * The env var exists because ansible sets it: a `--instance-jobs` flag would
 * make every CLI older than this one fail the whole install with
 * `error: unknown option`, while an unknown env var is ignored — the same
 * reason PGAI_INSTANCE_ID is passed that way (see the ansible role).
 *
 * An unrecognised value is an ERROR, not a shrug: silently reading
 * `PGAI_INSTANCE_JOBS=ture` as "off" leaves the channel dead on a machine
 * somebody enabled on purpose, which is exactly the failure this whole
 * mechanism exists to make visible.
 */
export function resolveInstanceJobsRequest(
  flag: boolean | undefined,
  envValue: string | undefined,
): { enabled?: boolean; error?: string } {
  if (flag !== undefined) return { enabled: flag };
  const value = (envValue ?? "").trim().toLowerCase();
  if (value === "") return {};
  if (["1", "true", "yes", "on"].includes(value)) return { enabled: true };
  if (["0", "false", "no", "off"].includes(value)) return { enabled: false };
  return {
    error:
      `PGAI_INSTANCE_JOBS=${envValue} is not a boolean ` +
      "(use true/false, 1/0, yes/no, on/off, or leave it empty to keep the current setting)",
  };
}

/**
 * "uid:gid" of a regular file.
 *
 * Three outcomes, because the caller needs different fallbacks for two of them:
 * the owner; `undefined` for "no such file", where falling back to this
 * process's owner is right (on a fresh install `.env` is built before
 * registration creates `.pgwatch-config`, by this same owner moments later);
 * and `null` for "exists but is not a regular file", where there is no owner
 * worth copying and no fallback either.
 *
 * That last case is why this is not a boolean. Docker creates a bind-mount
 * target as a ROOT-OWNED DIRECTORY when the file is missing; copying its owner
 * wrote INSTANCE_JOBS_USER=0:0. Returning undefined there is no better, because
 * the caller's `?? processOwner()` is also 0:0 under sudo -- the documented
 * install path. Emitting no key at all is what makes compose fall back to the
 * image's unprivileged user and fail loudly, as the compose comment promises.
 */
function statOwner(file?: string | null): string | null | undefined {
  if (!file) return undefined;
  let st: fs.Stats;
  try {
    st = fs.statSync(file);
  } catch {
    return undefined;
  }
  if (!st.isFile()) return null;
  return `${st.uid}:${st.gid}`;
}

/** "uid:gid" of this process, where the platform has them. */
function processOwner(): string | null {
  if (typeof process.getuid !== "function" || typeof process.getgid !== "function") return null;
  return `${process.getuid()}:${process.getgid()}`;
}

/**
 * Build the `.env` content written by `mon local-install`.
 *
 * Managed keys keep their existing behavior: PGAI_TAG is always set to the CLI
 * version, the rest are carried over when present and generated when not.
 * Every other non-empty line of the existing file (unknown keys, comments) is
 * appended verbatim, in its original order.
 *
 * Returns the content plus the list of preserved key names for logging.
 */
function buildLocalInstallEnv(
  existingEnv: string,
  imageTag: string,
  instanceId?: string | null,
  credentialFile?: string | null,
  instanceJobs?: boolean,
  demo?: boolean,
  grafana?: boolean,
): { content: string; preservedKeys: string[] } {
  const readRaw = (key: string): string | null => {
    // Read the way compose does: tolerate `export `/indentation and take the
    // LAST assignment. A value that reduces to "" (including `KEY=""`) counts
    // as absent, so a blank token is minted rather than carried forward -
    // `ensureRequiredEnvVars` treats it the same way. Not
    // `parseEnvValue`: the value is written back to the new .env as it was
    // (quotes and an inline comment included), so compose reads the new file
    // as it read the old one.
    const re = new RegExp(`^[ \t]*(?:export[ \t]+)?${key}=(.*)$`, "gm");
    let value: string | null = null;
    for (const m of existingEnv.matchAll(re)) {
      value = m[1].trim();
    }
    if (value === null) return null;
    return stripMatchingQuotes(value) === "" ? null : value;
  };

  const envLines: string[] = [`PGAI_TAG=${imageTag}`];
  const registry = readRaw("PGAI_REGISTRY");
  if (registry) envLines.push(`PGAI_REGISTRY=${registry}`);
  const grafanaPassword = readRaw("GF_SECURITY_ADMIN_PASSWORD");
  if (grafanaPassword) envLines.push(`GF_SECURITY_ADMIN_PASSWORD=${grafanaPassword}`);
  const replicatorPassword = readRaw("REPLICATOR_PASSWORD");
  envLines.push(
    `REPLICATOR_PASSWORD=${replicatorPassword || crypto.randomBytes(32).toString("hex")}`,
  );
  // pgai-mon's bearer token: carried over when present, minted when not.
  // Rotating it on every re-install would force every consumer to be
  // recreated for nothing.
  const monToken = readRaw(PGAI_MON_TOKEN_KEY);
  envLines.push(`${PGAI_MON_TOKEN_KEY}=${monToken ? stripMatchingQuotes(monToken) : crypto.randomBytes(32).toString("hex")}`);
  const monReadToken = readRaw(PGAI_MON_READ_TOKEN_KEY);
  envLines.push(`${PGAI_MON_READ_TOKEN_KEY}=${monReadToken ? stripMatchingQuotes(monReadToken) : crypto.randomBytes(32).toString("hex")}`);
  const dbToken = readRaw("PGAI_SUPABASE_DB_TOKEN");
  if (dbToken !== null) envLines.push(`PGAI_SUPABASE_DB_TOKEN=${dbToken}`);
  const dbTokenSecret = readRaw(PGAI_SUPABASE_DB_TOKEN_SECRET_KEY);
  envLines.push(`${PGAI_SUPABASE_DB_TOKEN_SECRET_KEY}=${dbTokenSecret ?? crypto.randomBytes(32).toString("hex")}`);
  // The monitoring instance id. It reaches this process as --instance-id or
  // PGAI_INSTANCE_ID and was written nowhere on the box, so a service started
  // by compose could not see it: the systemd unit the AWS install writes is a
  // bare `up -d` with no Environment=. Compose reads .env by itself, which is
  // why it belongs here. Carried over when this run does not supply one.
  // See postgresai#366.
  const instanceIdValue = instanceId?.trim() || readRaw("PGAI_INSTANCE_ID");
  if (instanceIdValue) {
    envLines.push(`PGAI_INSTANCE_ID=${stripMatchingQuotes(instanceIdValue)}`);
  }

  // Who the instance-jobs container runs as. It bind-mounts .pgwatch-config,
  // which this command keeps at 0600, so it has to be that file's OWNER -- not
  // whoever ran this command. Those differ under sudo, which the Terraform
  // box's own documented commands use; writeEnvFile stats the file for the same
  // reason. postgresai#366.
  // `??` would collapse the two non-owner cases, and they differ: a MISSING
  // file falls back to this process (it will create the file as this owner
  // moments later), while a file that exists but is not a regular file gets NO
  // key -- compose then falls back to the image's unprivileged user and fails
  // loudly, instead of being told to run as the root that owns the stray
  // directory Docker created.
  const owner = statOwner(credentialFile);
  const credentialOwner = owner === undefined ? processOwner() : owner;
  if (credentialOwner) envLines.push(`INSTANCE_JOBS_USER=${credentialOwner}`);

  // Whether the instance-jobs container exists at all. Compose reads this key
  // from .env itself, so writing it here is what makes every later `up -d`,
  // `pull` and `down` cover the service -- no `--profile` argument anywhere.
  // Merged, never replaced: a run that asks for nothing re-emits what was
  // there. postgresai#381.
  const existingProfiles = readRaw("COMPOSE_PROFILES");
  const composeProfiles = composeProfilesValue(
    composeProfilesValue(
      existingProfiles === null ? null : stripMatchingQuotes(existingProfiles),
      instanceJobs,
    ),
    demo,
    DEMO_PROFILE,
  );
  if (composeProfiles) envLines.push(`COMPOSE_PROFILES=${composeProfiles}`);

  // Grafana in or out: compose reads GRAFANA_SCALE from .env on every `up`,
  // so later commands keep the choice without a flag.
  const grafanaScale = grafana === false ? "0" : grafana === true ? null : readRaw(GRAFANA_SCALE_KEY);
  if (grafanaScale !== null) envLines.push(`${GRAFANA_SCALE_KEY}=${grafanaScale}`);

  // Preserve everything this command does not own, verbatim and in order.
  const preservedKeys: string[] = [];
  for (const line of existingEnv.split(/\r?\n/)) {
    if (!line.trim()) continue;
    // Recognise `export KEY=` too, or a managed key written that way is
    // re-appended after the minted one - and compose reads the last assignment.
    const m = line.match(/^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=/);
    if (m) {
      if (LOCAL_INSTALL_MANAGED_ENV_KEYS.includes(m[1]) || OLD_STACK_ENV_KEYS.includes(m[1])) continue;
      preservedKeys.push(m[1]);
    }
    envLines.push(line);
  }

  return { content: envLines.join("\n") + "\n", preservedKeys };
}

// Helper functions for spawning processes - use Node.js child_process for compatibility
async function execFilePromise(
  file: string,
  args: string[],
  options: { cwd?: string; env?: NodeJS.ProcessEnv } = {},
): Promise<{ stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    childProcess.execFile(file, args, options, (error, stdout, stderr) => {
      if (error) {
        const err = error as Error & { code: number };
        err.code = typeof error.code === "number" ? error.code : 1;
        reject(err);
      } else {
        resolve({ stdout, stderr });
      }
    });
  });
}

function spawnSync(cmd: string, args: string[], options?: { stdio?: "pipe" | "ignore" | "inherit"; encoding?: string; env?: Record<string, string | undefined>; cwd?: string }): { status: number | null; stdout: string; stderr: string } {
  const result = childProcess.spawnSync(cmd, args, {
    stdio: options?.stdio === "inherit" ? "inherit" : "pipe",
    env: options?.env as NodeJS.ProcessEnv,
    cwd: options?.cwd,
    encoding: "utf8",
  });
  return {
    status: result.status,
    stdout: typeof result.stdout === "string" ? result.stdout : "",
    stderr: typeof result.stderr === "string" ? result.stderr : "",
  };
}

function spawn(cmd: string, args: string[], options?: { stdio?: "pipe" | "ignore" | "inherit"; env?: Record<string, string | undefined>; cwd?: string; detached?: boolean }): { on: (event: string, cb: (code: number | null, signal?: string) => void) => void; unref: () => void; kill: (signal: NodeJS.Signals) => void; pid?: number } {
  const proc = childProcess.spawn(cmd, args, {
    stdio: options?.stdio ?? "pipe",
    env: options?.env as NodeJS.ProcessEnv,
    cwd: options?.cwd,
    detached: options?.detached,
  });

  return {
    on(event: string, cb: (code: number | null, signal?: string) => void) {
      if (event === "close" || event === "exit") {
        proc.on(event, (code, signal) => cb(code, signal ?? undefined));
      } else if (event === "error") {
        proc.on("error", (err) => cb(null, String(err)));
      }
      return this;
    },
    unref() {
      proc.unref();
    },
    kill(signal: NodeJS.Signals) {
      proc.kill(signal);
    },
    pid: proc.pid,
  };
}

// Simple readline-like interface for prompts using Bun
async function question(prompt: string): Promise<string> {
  return new Promise((resolve) => {
    getReadline().question(prompt, (answer) => {
      resolve(answer);
    });
  });
}

/** question() for a secret: what is typed is not echoed. */
async function questionHidden(prompt: string): Promise<string> {
  closeReadline();
  // The reader owns the terminal (no echo) before the prompt invites typing.
  const hidden = createInterface({ input: process.stdin, output: new Writable({ write: (_chunk, _encoding, done) => done() }), terminal: true });
  process.stdout.write(prompt);
  return new Promise((resolve) => {
    hidden.question("", (answer) => {
      hidden.close();
      process.stdout.write("\n");
      resolve(answer);
    });
  });
}

function expandHomePath(p: string): string {
  const s = (p || "").trim();
  if (!s) return s;
  if (s === "~") return os.homedir();
  if (s.startsWith("~/") || s.startsWith("~\\")) {
    return path.join(os.homedir(), s.slice(2));
  }
  return s;
}

function createTtySpinner(
  enabled: boolean,
  initialText: string
): { update: (text: string) => void; stop: (finalText?: string) => void } {
  if (!enabled) {
    return {
      update: () => {},
      stop: () => {},
    };
  }

  const frames = ["|", "/", "-", "\\"];
  const startTs = Date.now();
  let text = initialText;
  let frameIdx = 0;
  let stopped = false;

  const render = (): void => {
    if (stopped) return;
    const elapsedSec = ((Date.now() - startTs) / 1000).toFixed(1);
    const frame = frames[frameIdx % frames.length] ?? frames[0] ?? "⠿";
    frameIdx += 1;
    process.stdout.write(`\r\x1b[2K${frame} ${text} (${elapsedSec}s)`);
  };

  const timer = setInterval(render, 120);
  render(); // immediate feedback

  return {
    update: (t: string) => {
      text = t;
      render();
    },
    stop: (finalText?: string) => {
      if (stopped) return;
      // Set flag first so any queued render() calls exit early.
      // JavaScript is single-threaded, so this is safe: queued callbacks
      // run after stop() returns and will see stopped=true immediately.
      stopped = true;
      clearInterval(timer);
      process.stdout.write("\r\x1b[2K");
      if (finalText && finalText.trim()) {
        process.stdout.write(finalText);
      }
      process.stdout.write("\n");
    },
  };
}

// ============================================================================
// Checkup command helpers
// ============================================================================

interface CheckupOptions {
  checkId: string;
  nodeName: string;
  output?: string;
  upload?: boolean;
  project?: string;
  json?: boolean;
  markdown?: boolean;
}

interface UploadConfig {
  apiKey: string;
  apiBaseUrl: string;
  project: string;
}

interface UploadSummary {
  project: string;
  reportId: number;
  uploaded: Array<{ checkId: string; filename: string; chunkId: number }>;
}

/**
 * Prepare and validate output directory for checkup reports.
 * @returns Output path if valid, null if should exit with error
 */
function prepareOutputDirectory(outputOpt: string | undefined): string | null | undefined {
  if (!outputOpt) return undefined;

  const outputDir = expandHomePath(outputOpt);
  const outputPath = path.isAbsolute(outputDir) ? outputDir : path.resolve(process.cwd(), outputDir);

  if (!fs.existsSync(outputPath)) {
    try {
      fs.mkdirSync(outputPath, { recursive: true });
    } catch (e) {
      const errAny = e as any;
      const code = typeof errAny?.code === "string" ? errAny.code : "";
      const msg = errAny instanceof Error ? errAny.message : String(errAny);
      if (code === "EACCES" || code === "EPERM" || code === "ENOENT") {
        console.error(`Error: Failed to create output directory: ${outputPath}`);
        console.error(`Reason: ${msg}`);
        console.error("Tip: choose a writable path, e.g. --output ./reports or --output ~/reports");
        return null; // Signal to exit
      }
      throw e;
    }
  }
  return outputPath;
}

/**
 * Prepare upload configuration for checkup reports.
 * @returns Upload config if valid, null if should exit, undefined if upload not needed
 */
function prepareUploadConfig(
  opts: CheckupOptions,
  rootOpts: CliOptions,
  shouldUpload: boolean,
  uploadExplicitlyRequested: boolean
): { config: UploadConfig; projectWasGenerated: boolean } | null | undefined {
  if (!shouldUpload) return undefined;

  const { apiKey } = getConfig(rootOpts);
  if (!apiKey) {
    if (uploadExplicitlyRequested) {
      console.error("Error: API key is required for upload");
      console.error("Tip: run 'postgresai auth' or pass --api-key / set PGAI_API_KEY");
      return null; // Signal to exit
    }
    // No credentials and upload not explicitly requested: fall back to
    // local-only mode, but say so prominently — skipping the upload silently
    // hides the fact that results never reach the Console.
    console.error("Notice: no API key configured — results will NOT be uploaded to PostgresAI.");
    console.error("        To upload: run 'postgresai auth login' or pass --api-key / set PGAI_API_KEY.");
    console.error("        To run locally without this notice, pass --no-upload.");
    return undefined; // Skip upload, run checks locally
  }

  const cfg = config.readConfig();
  const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
  // A global token reaches many orgs, so a stored defaultProject is ambiguous:
  // reusing it under --org B would reuse a name minted under --org A. The login
  // path already deletes it for that reason; don't read it back or write a new
  // one here, or checkup silently re-acquires exactly what login cleared.
  const isGlobal = config.isGlobalTokenValue(apiKey);
  let project = ((opts.project || (isGlobal ? undefined : cfg.defaultProject)) || "").trim();
  let projectWasGenerated = false;

  if (!project) {
    project = `project_${crypto.randomBytes(6).toString("hex")}`;
    projectWasGenerated = true;
    if (!isGlobal) {
      try {
        config.writeConfig({ defaultProject: project });
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        console.error(`Warning: Failed to save generated default project: ${message}`);
      }
    }
  }

  return {
    config: { apiKey, apiBaseUrl, project },
    projectWasGenerated,
  };
}

/**
 * Upload checkup reports to PostgresAI API.
 */
async function uploadCheckupReports(
  uploadCfg: UploadConfig,
  reports: Record<string, any>,
  spinner: ReturnType<typeof createTtySpinner>,
  logUpload: (msg: string) => void
): Promise<UploadSummary> {
  spinner.update("Creating remote checkup report");
  const created = await withRetry(
    () => createCheckupReport({
      apiKey: uploadCfg.apiKey,
      apiBaseUrl: uploadCfg.apiBaseUrl,
      project: uploadCfg.project,
    }),
    { maxAttempts: 3 },
    (attempt, err, delayMs) => {
      const errMsg = err instanceof Error ? err.message : String(err);
      logUpload(`[Retry ${attempt}/3] createCheckupReport failed: ${errMsg}, retrying in ${delayMs}ms...`);
    }
  );

  const reportId = created.reportId;

  const uploaded: Array<{ checkId: string; filename: string; chunkId: number }> = [];
  for (const [checkId, report] of Object.entries(reports)) {
    spinner.update(`Uploading ${checkId}.json`);
    const jsonText = JSON.stringify(report, null, 2);
    const r = await withRetry(
      () => uploadCheckupReportJson({
        apiKey: uploadCfg.apiKey,
        apiBaseUrl: uploadCfg.apiBaseUrl,
        reportId,
        filename: `${checkId}.json`,
        checkId,
        jsonText,
      }),
      { maxAttempts: 3 },
      (attempt, err, delayMs) => {
        const errMsg = err instanceof Error ? err.message : String(err);
        logUpload(`[Retry ${attempt}/3] Upload ${checkId}.json failed: ${errMsg}, retrying in ${delayMs}ms...`);
      }
    );
    uploaded.push({ checkId, filename: `${checkId}.json`, chunkId: r.reportChunkId });
  }

  return { project: uploadCfg.project, reportId, uploaded };
}

/**
 * Write checkup reports to files.
 */
function writeReportFiles(reports: Record<string, any>, outputPath: string): void {
  for (const [checkId, report] of Object.entries(reports)) {
    const filePath = path.join(outputPath, `${checkId}.json`);
    fs.writeFileSync(filePath, JSON.stringify(report, null, 2), "utf8");
    const title = report.checkTitle || checkId;
    console.log(`✓ ${checkId} ${title}: ${filePath}`);
  }
}

/**
 * Print upload summary to console.
 */
function printUploadSummary(
  summary: UploadSummary,
  projectWasGenerated: boolean,
  useStderr: boolean,
  reports: Record<string, any>
): void {
  const out = useStderr ? console.error : console.log;
  out("\nCheckup report uploaded");
  out("======================\n");
  if (projectWasGenerated) {
    out(`Project: ${summary.project} (generated and saved as default)`);
  } else {
    out(`Project: ${summary.project}`);
  }
  out(`Report ID: ${summary.reportId}`);
  out("View in Console: console.postgres.ai → Checkup → checkup reports");
  out("");

  // Show check summaries (filter out generic info messages)
  const summaries = [];
  let skippedCount = 0;

  for (const item of summary.uploaded) {
    const report = reports[item.checkId];
    if (report) {
      const { status, message } = generateCheckSummary(item.checkId, report);
      const title = report.checkTitle || item.checkId;

      // Show if: warning/ok status, or info with concrete data (contains numbers or version info)
      const isSignificant = status !== 'info' || /\d/.test(message) || message.includes('PostgreSQL') || message.includes('Version');

      if (isSignificant) {
        summaries.push({ checkId: item.checkId, title, status, message });
      } else {
        skippedCount++;
      }
    }
  }

  // Print significant checks
  for (const { checkId, title, message } of summaries) {
    out(`  ${checkId} (${title}): ${message}`);
  }

  // Show count of other checks
  if (skippedCount > 0) {
    out(`  ${skippedCount} other check${skippedCount > 1 ? 's' : ''} completed`);
  }
}

// ============================================================================
// CLI configuration
// ============================================================================

/**
 * CLI configuration options
 */
interface CliOptions {
  apiKey?: string;
  apiBaseUrl?: string;
  uiBaseUrl?: string;
  storageBaseUrl?: string;
}

/**
 * Configuration result
 */
interface ConfigResult {
  apiKey: string;
}

/**
 * Path resolution result
 */
interface PathResolution {
  fs: typeof fs;
  path: typeof path;
  projectDir: string;
  composeFile: string;
  instancesFile: string;
}

function getDefaultMonitoringProjectDir(): string {
  const override = process.env.PGAI_PROJECT_DIR;
  if (override && override.trim()) return override.trim();
  // Keep monitoring project next to user-level config (~/.config/postgresai)
  return path.join(config.getConfigDir(), "monitoring");
}

async function downloadText(url: string): Promise<string> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15_000);
  try {
    const response = await fetch(url, { signal: controller.signal });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} for ${url}`);
    }
    return await response.text();
  } finally {
    clearTimeout(timeout);
  }
}

/**
 * Candidate git refs to fetch the version-coupled docker-compose.yml from, in
 * priority order: explicit override (PGAI_PROJECT_REF), the CLI's own version
 * (tag with and without the `v` prefix), then `main` as the final fallback so
 * a version whose tag is not (yet) published on GitLab still gets a working
 * compose instead of nothing. Shared by the green-field bootstrap
 * (ensureDefaultMonitoringProject) and the non-git upgrade refresh
 * (refreshBundledComposeIfStale) so the two paths can never drift apart.
 */
function composeRefCandidates(): string[] {
  return [
    process.env.PGAI_PROJECT_REF,
    pkg.version,
    `v${pkg.version}`,
    "main",
  ].filter((v): v is string => Boolean(v && v.trim()));
}

async function ensureDefaultMonitoringProject(): Promise<PathResolution> {
  const projectDir = getDefaultMonitoringProjectDir();
  const composeFile = path.resolve(projectDir, "docker-compose.yml");
  const instancesFile = path.resolve(projectDir, "instances.yml");

  if (!fs.existsSync(projectDir)) {
    fs.mkdirSync(projectDir, { recursive: true, mode: 0o700 });
  }

  if (!fs.existsSync(composeFile)) {
    const refs = composeRefCandidates();

    let lastErr: unknown;
    for (const ref of refs) {
      const url = `https://gitlab.com/postgres-ai/postgres_ai/-/raw/${encodeURIComponent(ref)}/docker-compose.yml`;
      try {
        const text = await downloadText(url);
        fs.writeFileSync(composeFile, text, { encoding: "utf8", mode: 0o600 });
        break;
      } catch (err) {
        lastErr = err;
      }
    }

    if (!fs.existsSync(composeFile)) {
      const msg = lastErr instanceof Error ? lastErr.message : String(lastErr);
      throw new Error(`Failed to bootstrap docker-compose.yml: ${msg}`);
    }
  }

  ensureHostMetricsDir(projectDir);

  // Ensure instances.yml exists as a FILE (avoid Docker creating a directory).
  // Docker bind-mounts create missing paths as directories; replace if so.
  if (fs.existsSync(instancesFile) && fs.lstatSync(instancesFile).isDirectory()) {
    fs.rmSync(instancesFile, { recursive: true, force: true });
  }
  if (!fs.existsSync(instancesFile)) {
    const header =
      "# PostgreSQL instances to monitor\n" +
      "# Add your instances using: pgai mon targets add <connection-string> <name>\n\n";
    fs.writeFileSync(instancesFile, header, { encoding: "utf8", mode: 0o600 });
  }

  // Ensure .pgwatch-config exists as a FILE for reporter (may remain empty)
  const pgwatchConfig = path.resolve(projectDir, ".pgwatch-config");
  if (!fs.existsSync(pgwatchConfig)) {
    fs.writeFileSync(pgwatchConfig, "", { encoding: "utf8", mode: 0o600 });
  }

  // Ensure .env exists and has PGAI_TAG (compose requires it)
  const envFile = path.resolve(projectDir, ".env");
  if (!fs.existsSync(envFile)) {
    const envText = `PGAI_TAG=${pkg.version}\n# PGAI_REGISTRY=registry.gitlab.com/postgres-ai/postgres_ai\n`;
    fs.writeFileSync(envFile, envText, { encoding: "utf8", mode: 0o600 });
  }

  return { fs, path, projectDir, composeFile, instancesFile };
}

/**
 * Sanitize a PGAI_TAG value before it is interpolated into the compose backup
 * filename (`docker-compose.yml.bak-<tag>-<hash8>`). The value flows straight
 * into a filename via path.resolve, so it is quote-stripped and validated
 * against a conservative charset: a malformed or hostile tag (e.g.
 * `../../../tmp/x`, or one carrying a path separator) is rejected to null so it
 * can never escape projectDir or otherwise poison the backup path. Callers fall
 * back to a timestamp suffix when this returns null.
 *
 * Applied centrally to BOTH tag sources — the .env read (readDeployedTag) and
 * the OLD tag passed in by callers that rewrite .env first (e.g. local-install)
 * — so neither path can bypass the validation.
 */
function sanitizeTagForBackup(tag: string | null | undefined): string | null {
  if (tag == null) return null;
  const stripped = stripMatchingQuotes(tag);
  return /^[A-Za-z0-9._-]{1,64}$/.test(stripped) ? stripped : null;
}

/**
 * Read the deployed PGAI_TAG out of a project's .env (returns null if absent or
 * if the value fails {@link sanitizeTagForBackup}). Used only to compute the
 * compose backup file suffix; callers fall back to a timestamp when this is null.
 */
function readDeployedTag(projectDir: string): string | null {
  const envFile = path.resolve(projectDir, ".env");
  if (!fs.existsSync(envFile)) return null;
  const m = fs.readFileSync(envFile, "utf8").match(/^PGAI_TAG=(.+)$/m);
  return m ? sanitizeTagForBackup(m[1]) : null;
}

/**
 * Validate that a freshly fetched payload is genuinely a postgres_ai
 * docker-compose.yml, NOT an HTML login/captcha/proxy/maintenance page that a
 * 200 response can still carry. `downloadText` only checks `response.ok`, so a
 * non-compose 200 body would otherwise silently clobber a working compose with
 * junk — strictly worse than keeping the stale-but-valid one.
 *
 * Requires:
 *   - non-empty, and not an obvious HTML document (<!DOCTYPE / <html ...);
 *   - parseable YAML resolving to an object;
 *   - a `services` map that contains the keystone `pgai-mon` service. A
 *     compose without it is the old stack's (or not ours), and installing it
 *     would undo the switch this refresh exists to deliver.
 */
function isValidComposeYaml(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  // Cheap early reject for HTML error/login/proxy pages served with a 200.
  if (/^<(?:!doctype|html|\?xml)\b/i.test(trimmed)) return false;

  let doc: unknown;
  try {
    doc = yaml.load(trimmed);
  } catch {
    return false;
  }
  if (!doc || typeof doc !== "object") return false;
  const services = (doc as { services?: unknown }).services;
  if (!services || typeof services !== "object") return false;
  return Object.prototype.hasOwnProperty.call(services, PGAI_MON_SERVICE);
}

/**
 * Fetch the target docker-compose.yml for a given list of candidate refs.
 *
 * Test-only seam (PGAI_COMPOSE_SOURCE): when NODE_ENV === "test" AND the var is
 * set to a local file path, the compose is read from disk instead of fetched
 * over the network — keeping the refresh hermetically testable offline without
 * exposing a local-file→compose injection surface in a normal user environment.
 * The production path (GitLab raw fetch) is otherwise unchanged.
 *
 * Returns null if nothing could be obtained.
 */
async function fetchTargetCompose(refs: string[]): Promise<string | null> {
  const localSource = process.env.PGAI_COMPOSE_SOURCE;
  if (process.env.NODE_ENV === "test" && localSource && localSource.trim()) {
    try {
      return fs.readFileSync(localSource.trim(), "utf8");
    } catch {
      return null;
    }
  }

  for (const ref of refs) {
    const url = `https://gitlab.com/postgres-ai/postgres_ai/-/raw/${encodeURIComponent(ref)}/docker-compose.yml`;
    try {
      return await downloadText(url);
    } catch {
      // try next ref
    }
  }
  return null;
}

/**
 * Compare two compose documents ignoring trailing-whitespace-only differences,
 * so a lone trailing-newline delta doesn't trigger needless churn + a backup.
 */
function composeContentEqual(a: string, b: string): boolean {
  return a.replace(/\s+$/, "") === b.replace(/\s+$/, "");
}

/**
 * Refresh the bundled, CLI-owned docker-compose.yml for NON-GIT installs when it
 * is stale relative to the target stack version (the CLI's own pkg.version).
 *
 * Why this exists: docker-compose.yml is a version-coupled static asset: the
 * services, their wiring and their `.env` variables change with the stack
 * version (the switch from pgwatch + VictoriaMetrics to pgai-mon replaced most
 * of them). `mon update` already refreshes the compose for git checkouts via
 * `git pull`, and green-field installs fetch it once via
 * ensureDefaultMonitoringProject(). But npx / global-npm upgrades are non-git and
 * only advance PGAI_TAG — leaving the OLD compose in place, which then runs
 * images of the new version against the old wiring.
 *
 * Contract:
 *   - No-op for git checkouts (.git present) — they refresh via `git pull`.
 *   - No-op when there is no deployed compose yet (bootstrap path handles it).
 *   - No-op when the deployed compose content already matches the target.
 *   - No-op (treated exactly like a fetch failure) when the fetched payload does
 *     not validate as a real compose — keep the existing compose, no backup,
 *     warn, return false. Prevents an HTML/proxy 200 body from clobbering a
 *     working compose with junk.
 *   - Backs up the prior compose before overwriting and NEVER overwrites an
 *     existing backup, so the first/pristine compose is always preserved across
 *     repeated runs (the backup name is uniquified by old-content hash).
 *   - Touches ONLY docker-compose.yml. Never .env / instances.yml / .pgwatch-config.
 *   - Best-effort: a fetch/validation failure warns and keeps the existing
 *     compose (the upgrade still proceeds) — we must not turn a metrics-only
 *     outage into a hard CLI failure.
 *
 * @param projectDir monitoring project directory.
 * @param oldTag the PGAI_TAG of the *deployed* (pre-upgrade) compose, used to
 *   label the backup. Callers that rewrite .env's PGAI_TAG before this runs
 *   (e.g. local-install) MUST pass the captured OLD tag here so the backup
 *   reflects the OLD version. When omitted, it is read from the project's .env.
 * @returns true if the compose was refreshed, false otherwise.
 */
async function refreshBundledComposeIfStale(projectDir: string, oldTag?: string | null): Promise<boolean> {
  return (await refreshBundledCompose(projectDir, oldTag)) === "refreshed";
}

/**
 * refreshBundledComposeIfStale, saying what happened: "failed" when no valid
 * compose could be fetched (the existing one is kept), "skipped" when this
 * install's compose is not the CLI's to refresh (a git checkout, a pre-baked
 * image, nothing deployed yet).
 */
async function refreshBundledCompose(
  projectDir: string,
  oldTag?: string | null,
): Promise<"refreshed" | "current" | "skipped" | "failed"> {
  // Git checkouts manage docker-compose.yml via the repo itself (`git pull`).
  if (fs.existsSync(path.resolve(projectDir, ".git"))) return "skipped";
  // A pre-baked monitoring image already carries the compose for exactly this
  // version (platform-all#980): its deploy sets this to skip the fetch, so a
  // slow or unreachable gitlab.com cannot stall the install.
  if (process.env.PGAI_SKIP_COMPOSE_REFRESH === "1") return "skipped";

  const composeFile = path.resolve(projectDir, "docker-compose.yml");
  // Nothing deployed yet -> the green-field bootstrap path handles fetching it.
  if (!fs.existsSync(composeFile)) return "skipped";

  // Same candidate refs as the green-field bootstrap — including the final
  // `main` fallback, so a non-git upgrade to a version whose tag is not (yet)
  // published still refreshes the compose instead of silently keeping a stale
  // one (the exact failure this function exists to prevent).
  const refs = composeRefCandidates();

  const fetched = await fetchTargetCompose(refs);
  // Validate BEFORE doing anything destructive: an empty body, a fetch failure,
  // or a non-compose 200 (HTML login/proxy/maintenance page) are all treated
  // identically — keep the existing compose, write no backup, warn, no-op.
  if (!fetched || !isValidComposeYaml(fetched)) {
    console.error(`⚠ Could not refresh docker-compose.yml to ${pkg.version} (no valid compose was retrieved).`);
    console.error("  Keeping the existing compose. If dashboards are blank after upgrade, re-run this command once network is available.");
    return "failed";
  }

  // Compare on-disk CONTENT against the freshly fetched target (whitespace-only
  // diffs ignored). This is correct regardless of when PGAI_TAG was rewritten in
  // .env (local-install rewrites it before this runs), so we never rely on a
  // possibly-stale tag heuristic.
  const existing = fs.readFileSync(composeFile, "utf8");
  if (composeContentEqual(existing, fetched)) return "current";

  // Label the backup with the OLD (deployed) tag. Callers that already rewrote
  // .env pass it in (raw); otherwise read it from .env. Sanitize centrally so the
  // caller-supplied oldTag (e.g. local-install's previousTag) cannot bypass the
  // filename validation — a hostile/malformed tag falls back to the timestamp.
  const deployedTag = sanitizeTagForBackup(oldTag ?? readDeployedTag(projectDir));
  const tagPart = deployedTag ?? new Date().toISOString().replace(/[:.]/g, "-");
  // Uniquify with a short hash of the OLD content so repeated runs (e.g.
  // update-config, where PGAI_TAG never advances) cannot overwrite the first,
  // pristine backup. Always preserve the original compose.
  const oldHash = crypto.createHash("sha256").update(existing).digest("hex").slice(0, 8);
  const backup = path.resolve(projectDir, `docker-compose.yml.bak-${tagPart}-${oldHash}`);
  let backupName: string | null = null;
  try {
    // "wx" => fail if the backup already exists, so we never clobber a prior
    // backup. If this exact old content was already backed up, that's fine —
    // the pristine copy is already on disk under the same name.
    fs.writeFileSync(backup, existing, { encoding: "utf8", mode: 0o600, flag: "wx" });
    backupName = path.basename(backup);
  } catch (err) {
    const e = err as NodeJS.ErrnoException;
    if (e && e.code === "EEXIST") {
      // Identical old content already backed up under this name — keep it.
      backupName = path.basename(backup);
    }
    // Any other error: non-fatal, proceed with the refresh even without a backup.
  }
  fs.writeFileSync(composeFile, fetched, { encoding: "utf8", mode: 0o600 });
  const backupNote = backupName ? ` (backup: ${backupName})` : "";
  console.log(`✓ Refreshed docker-compose.yml to ${pkg.version}${backupNote}`);
  return "refreshed";
}

/**
 * Get configuration from various sources
 * @param opts - Command line options
 * @returns Configuration object
 */
function getConfig(opts: CliOptions): ConfigResult {
  // Priority order:
  // 1. Command line option (--api-key)
  // 2. Environment variable (PGAI_API_KEY)
  // 3. User-level config file (~/.config/postgresai/config.json)
  // 4. Legacy project-local config (.pgwatch-config)

  let apiKey = opts.apiKey || process.env.PGAI_API_KEY || "";

  // Try config file if not provided via CLI or env
  if (!apiKey) {
    const fileConfig = config.readConfig();
    if (!apiKey) apiKey = fileConfig.apiKey || "";
  }

  return { apiKey };
}

// Human-friendly output helper: YAML for TTY by default, JSON when --json or non-TTY
function printResult(result: unknown, json?: boolean): void {
  if (typeof result === "string") {
    process.stdout.write(result);
    if (!/\n$/.test(result)) console.log();
    return;
  }
  if (json || !process.stdout.isTTY) {
    console.log(JSON.stringify(result, null, 2));
  } else {
    let text = yaml.dump(result as any);
    if (Array.isArray(result)) {
      text = text.replace(/\n- /g, "\n\n- ");
    }
    console.log(text);
  }
}

const program = new Command();

program
  .name("postgres-ai")
  .description("PostgresAI CLI")
  .version(pkg.version)
  .option("--api-key <key>", "API key (overrides PGAI_API_KEY)")
  .option(
    "--api-base-url <url>",
    "API base URL for backend RPC (overrides PGAI_API_BASE_URL)"
  )
  .option(
    "--ui-base-url <url>",
    "UI base URL for browser routes (overrides PGAI_UI_BASE_URL)"
  )
  .option(
    "--storage-base-url <url>",
    "Storage base URL for file uploads (overrides PGAI_STORAGE_BASE_URL)"
  );

// After Commander errors (e.g. an unknown command), reprint the full help
// text to stderr so the error line is followed by the available commands and
// options instead of a bare error line. (The no-arg form shows the whole help
// screen; pass a string here instead to show a short one-line hint.)
program.showHelpAfterError();

// `pgai mon deploy` with JSON output: stderr is its event stream, one JSON event a
// line (lib/json-stderr.ts). Commander's own errors (a missing URL, an option
// without its value, an unknown option, at the root too) come before any
// action, so the run is told from argv. The error is one event; an unknown
// option is named without its value (--password=..., -psecret), since a log
// collector keeps the event. The help after it is for a person. Set before any
// subcommand: they all share this.
program.configureOutput({
  outputError: (text, write) => (jsonConnectArgv()
    ? writeEvent({ event: "log", level: "error", message: text.trim().replace(/^(error: unknown option ')(--[^=]*|-[^-])[\s\S]*'(?=\n\(Did you mean [^\n]*\)$|$)/, "$1$2'") })
    : write(text)),
  writeErr: (text) => void (jsonConnectArgv() || process.stderr.write(text)),
});

/**
 * Commander's split of argv for one command (its parseOptions): its options
 * and their values come out wherever they are; the other tokens are operands
 * up to the first unknown option, `unknown` from it on. --json counts only as
 * an option, not as another option's value (`--wait --json`); nothing after
 * "--" is an option.
 */
function splitArgv(options: readonly Option[], argv: string[]): { operands: string[]; unknown: string[]; json: boolean } {
  const operands: string[] = [];
  const unknown: string[] = [];
  let dest = operands;
  let json = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--") {
      // Keep the separator while descending into subcommands, so --json after it stays an operand.
      dest.push(...argv.slice(i));
      break;
    }
    const option = options.find((o) => o.long === arg || o.short === arg);
    if (option) {
      if (option.required) i++;
      else if (option.long === "--json") json = true;
      continue;
    }
    // With its value in the same token: --api-key=k.
    if (options.some((o) => o.required && arg.startsWith(`${o.long}=`))) continue;
    if (dest === operands && arg.length > 1 && arg.startsWith("-")) dest = unknown;
    dest.push(arg);
  }
  return { operands, unknown, json };
}

/**
 * What argv asks for, as Commander reads it: the root's options first, then
 * the command, its first operand, reads the rest with its own options. An
 * unknown option before the command fails at the root (`--org acme mon deploy`,
 * `--org status mon deploy`); the run is mon deploy when `mon deploy` follows it.
 */
function argvRun(argv = process.argv.slice(2)): { command?: Command; json: boolean } {
  let parsed = splitArgv(program.options, argv);
  let command = program.commands.find((c) => c.name() === parsed.operands[0]);
  let rest = [...parsed.operands.slice(1), ...parsed.unknown];
  if (parsed.operands.length === 0) {
    const end = parsed.unknown.indexOf("--");
    const beforeEnd = parsed.unknown.slice(0, end < 0 ? undefined : end);
    const at = beforeEnd.findIndex((arg, i) => arg === "mon" && beforeEnd[i + 1] === "deploy");
    if (at >= 0) [command, rest] = [program.commands.find((c) => c.name() === "mon"), parsed.unknown.slice(at + 1)];
  }
  while (command) {
    parsed = splitArgv(command.options, rest);
    const child = command.commands.find((c) => c.name() === parsed.operands[0]);
    if (!child) return { command, json: parsed.json };
    command = child;
    rest = [...parsed.operands.slice(1), ...parsed.unknown];
  }
  return { command, json: false };
}

/** `pgai mon deploy` or `pgai dblab deploy` with JSON output: stderr is its event stream (JSON lines only). */
function jsonConnect(command: Command | undefined, json?: boolean): boolean {
  return command?.name() === "deploy" && (command.parent === mon || command.parent?.name() === "dblab") && jsonOutput(json);
}

/** jsonConnect from argv: before Commander has parsed it (its errors). */
function jsonConnectArgv(): boolean {
  const run = argvRun();
  return jsonConnect(run.command, run.json);
}

/**
 * Add the org selector to an org-scoped command (postgresai #327). Applied per
 * registration, not as a root option: `auth`, `mcp`, `prepare-db` and the local
 * `mon` commands are not org-scoped, and offering them a --org they would
 * ignore invites the wrong assumption. Rationale for two flags: lib/org-scope.ts.
 */
// Both exported for the drift guard in test/org-scope-wire.test.ts: it checks
// every registered command carries the selector, and walks the real tree to
// catch a command nobody registered — how `issues files download` was missed.
export const ORG_SCOPED_COMMANDS = new Set<Command>();
export { program };

function withOrgOptions(command: Command): Command {
  ORG_SCOPED_COMMANDS.add(command);
  return command
    .option("--org <alias>", `organization alias (or ${ORG_ENV}); required with a global token`)
    .option("--org-id <id>", `organization id (or ${ORG_ID_ENV}); alternative to --org`);
}

// From its first hook on, console.error and console.warn of such a run are JSON
// events too: a config warning, the org check, a check's error, the --debug log.
let restoreConsole: (() => void) | undefined;
program.hook("preAction", (_thisCommand, actionCommand) => {
  if (jsonConnect(actionCommand, actionCommand.opts().json)) restoreConsole = jsonConsole();
});
program.hook("postAction", () => {
  restoreConsole?.();
  restoreConsole = undefined;
});

// Resolve the org once per invocation and stash it for the HTTP layer, so the
// guard holds for every org-scoped command rather than only the ones somebody
// remembered to wire. Emitting the header is the lib layer's job (see
// lib/org-scope.ts); both halves must hold for the org to reach the wire.
program.hook("preAction", (_thisCommand, actionCommand) => {
  // Not at a terminal, pgai init only points to pgai mon deploy: no org needed for that.
  const initPointsToConnect = actionCommand.parent === program && actionCommand.name() === "init" && !interactive(actionCommand.opts().json);
  // checkup --no-upload runs offline: nothing goes to the API, so no org is needed.
  const offlineCheckup = actionCommand.parent === program && actionCommand.name() === "checkup" && actionCommand.opts().upload === false;
  // cliffs --db or --fixture runs offline: nothing goes to the API, so no org is needed.
  const directCliffs =
    (actionCommand.name() === "cliffs" || actionCommand.parent?.name() === "cliffs") &&
    Boolean(
      actionCommand.opts().db ||
        actionCommand.parent?.opts().db ||
        actionCommand.opts().fixture ||
        actionCommand.parent?.opts().fixture ||
        actionCommand.opts().listFixtures,
    );
  // Local SQL goes directly to pgai-mon, using the project token rather than the platform API.
  const localSql = actionCommand.parent?.name() === "mon" && actionCommand.name() === "sql" && actionCommand.opts().local === true;
  // DBLab 5 verbs aimed at an engine directly (or a local probe / dry-run deploy) never reach the Platform: no org needed.
  // Only skip when an engine target is EXPLICITLY selected (--engine-url or DBLAB_ENGINE_URL) — NEVER merely
  // because --project is absent, because .dblab/config.json can supply {"project": "..."} for Cloud proxy.
  // Platform-only `joe` subcommands (e.g. `joe result`, `joe hypo`, `joe activity`, `joe terminate`, `joe describe`)
  // ALWAYS talk to the Platform and must NEVER bypass the org check even when DBLAB_ENGINE_URL is set.
  const JOE_V5_SUBCOMMANDS = new Set(["plan", "explain", "exec", "reset"]);
  const v5Opts = actionCommand.opts<{ engineUrl?: string; project?: string; instanceId?: string }>();
  const isJoeV5Capable = actionCommand.parent === joe && JOE_V5_SUBCOMMANDS.has(actionCommand.name());
  const explicitEngineTarget = Boolean(v5Opts.engineUrl?.trim() || process.env.DBLAB_ENGINE_URL?.trim());
  const localProbe = actionCommand.parent === dblab && actionCommand.name() === "probe" && !v5Opts.project;
  const dryRunDeploy = actionCommand.parent === dblab && actionCommand.name() === "deploy" && actionCommand.opts().dryRun === true;
  const v5EngineDirect =
    dryRunDeploy ||
    localProbe ||
    (!v5Opts.project && !v5Opts.instanceId && explicitEngineTarget &&
      (isV5Command(actionCommand) || isJoeV5Capable));
  if (!ORG_SCOPED_COMMANDS.has(actionCommand) || initPointsToConnect || offlineCheckup || directCliffs || localSql || v5EngineDirect) {
    setActiveOrgScope(undefined);
    return;
  }

  const parentOrg = actionCommand.parent?.opts<OrgOptions>() ?? {};
  const childOrg = actionCommand.opts<OrgOptions>();
  const opts: OrgOptions = {
    org: childOrg.org ?? parentOrg.org,
    orgId: childOrg.orgId ?? parentOrg.orgId,
  };
  // For `pgai mon dashboard "<console-url>"`, infer --org from the URL ONLY when
  // no explicit flag or env org selector (--org/--org-id/PGAI_ORG/PGAI_ORG_ID) was given.
  if (
    actionCommand.parent?.name() === "mon" &&
    actionCommand.name() === "dashboard" &&
    opts.org === undefined &&
    opts.orgId === undefined &&
    !process.env[ORG_ENV]?.trim() &&
    !process.env[ORG_ID_ENV]?.trim() &&
    typeof actionCommand.args[0] === "string"
  ) {
    const parsed = parseDashboardUrl(actionCommand.args[0]);
    if (parsed?.org) opts.org = parsed.org;
  }
  const { apiKey } = getConfig(program.opts<CliOptions>());

  try {
    setActiveOrgScope(requireOrgScope(opts, apiKey));
  } catch (err) {
    if (err instanceof OrgScopeError) {
      console.error(err.message);
      process.exit(1);
    }
    throw err;
  }
});

// Intentionally not registered in ORG_SCOPED_COMMANDS: skills are entirely local.
registerSkillsCommand(program);

program
  .command("set-default-project <project>")
  .description("store default project for checkup uploads")
  .action(async (project: string) => {
    const value = (project || "").trim();
    if (!value) {
      console.error("Error: project is required");
      process.exitCode = 1;
      return;
    }
    config.writeConfig({ defaultProject: value });
    console.log(`Default project saved: ${value}`);
  });

program
  .command("set-storage-url <url>")
  .description("store storage base URL for file uploads")
  .action(async (url: string) => {
    const value = (url || "").trim();
    if (!value) {
      console.error("Error: url is required");
      process.exitCode = 1;
      return;
    }
    try {
      const { normalizeBaseUrl } = await import("../lib/util");
      const normalized = normalizeBaseUrl(value);
      config.writeConfig({ storageBaseUrl: normalized });
      console.log(`Storage URL saved: ${normalized}`);
    } catch {
      console.error(`Error: invalid URL: ${value}`);
      process.exitCode = 1;
    }
  });

program
  .command("prepare-db [conn]")
  .description("prepare database for monitoring: create monitoring user, required view(s), and grant permissions (idempotent)")
  .option("--db-url <url>", "PostgreSQL connection URL (admin) to run the setup against (deprecated; pass it as positional arg, or PGAI_DB_URL)")
  .option("-h, --host <host>", "PostgreSQL host (psql-like)")
  .option("-p, --port <port>", "PostgreSQL port (psql-like)")
  .option("-U, --username <username>", "PostgreSQL user (psql-like)")
  .option("-d, --dbname <dbname>", "PostgreSQL database name (psql-like)")
  .option("--admin-password <password>", "Admin connection password (otherwise uses PGPASSWORD if set)")
  .option("--monitoring-user <name>", "Monitoring role name to create/update", DEFAULT_MONITORING_USER)
  .option("--password <password>", "Monitoring role password (overrides PGAI_MON_PASSWORD)")
  .option("--skip-optional-permissions", "Skip optional permissions (RDS/self-managed extras)", false)
  .option("--provider <provider>", "Database provider: generic (alias: self-managed), supabase or clickhouse. Affects which steps are executed.")
  .option("--verify", "Verify that monitoring role/permissions are in place (no changes)", false)
  .option("--reset-password", "Reset monitoring role password only (no other changes)", false)
  .option("--print-sql", "Print SQL plan and exit (no changes applied)", false)
  .option("--print-password", "Print generated monitoring password (DANGEROUS in CI logs)", false)
  .option("--supabase", "Use Supabase Management API instead of direct PostgreSQL connection", false)
  .option("--supabase-access-token <token>", "Supabase Management API access token (or SUPABASE_ACCESS_TOKEN env)")
  .option("--supabase-project-ref <ref>", "Supabase project reference (or SUPABASE_PROJECT_REF env)")
  .option("--json", "Output result as JSON (machine-readable)", false)
  .addHelpText(
    "after",
    [
      "",
      "Examples:",
      "  postgresai prepare-db postgresql://admin@host:5432/dbname",
      "  postgresai prepare-db \"dbname=dbname host=host user=admin\"",
      "  postgresai prepare-db -h host -p 5432 -U admin -d dbname",
      "",
      "Admin password:",
      "  --admin-password <password>   or  PGPASSWORD=... (libpq standard)",
      "",
      "Monitoring password:",
      "  --password <password>         or  PGAI_MON_PASSWORD=...  (sets it, also on an existing role)",
      "  Otherwise an existing role keeps its password and a new role gets a generated one",
      "  (--reset-password generates a new one for an existing role).",
      "  A generated password is printed only on a TTY (also with --json).",
      "  To print it in non-interactive mode: --print-password",
      "",
      "SSL connection (sslmode=prefer behavior):",
      "  Tries SSL first, falls back to non-SSL if server doesn't support it.",
      "  To force SSL: PGSSLMODE=require or ?sslmode=require in URL",
      "  To disable SSL: PGSSLMODE=disable or ?sslmode=disable in URL",
      "  sslmode in the URL wins over PGSSLMODE (as in libpq)",
      "",
      "Environment variables (libpq standard):",
      "  PGHOST, PGPORT, PGUSER, PGDATABASE  — connection defaults",
      "  PGPASSWORD                          — admin password",
      "  PGAI_DB_URL                         — admin connection URL, when none is given (keeps it out of argv)",
      "  PGSSLMODE                           — SSL mode (disable, require, verify-full)",
      "  PGAI_MON_PASSWORD                   — monitoring password",
      "",
      "Inspect SQL without applying changes:",
      "  postgresai prepare-db <conn> --print-sql",
      "",
      "Verify setup (no changes):",
      "  postgresai prepare-db <conn> --verify",
      "",
      "Reset monitoring password only:",
      "  postgresai prepare-db <conn> --reset-password --password '...'",
      "",
      "Offline SQL plan (no DB connection):",
      "  postgresai prepare-db --print-sql",
      "",
      "Supabase mode (use Management API instead of direct connection):",
      "  postgresai prepare-db --supabase --supabase-project-ref <ref>",
      "  SUPABASE_ACCESS_TOKEN=... postgresai prepare-db --supabase --supabase-project-ref <ref>",
      "",
      "  Generate a token at: https://supabase.com/dashboard/account/tokens",
      "  Find your project ref in: https://supabase.com/dashboard/project/<ref>",
      "",
      "Provider-specific behavior (for direct connections):",
      "  --provider supabase    Skip role creation (create user in Supabase dashboard)",
      "                         Skip ALTER USER (restricted by Supabase)",
    ].join("\n")
  )
  .action(async (conn: string | undefined, opts: {
    dbUrl?: string;
    host?: string;
    port?: string;
    username?: string;
    dbname?: string;
    adminPassword?: string;
    monitoringUser: string;
    password?: string;
    skipOptionalPermissions?: boolean;
    provider?: string;
    verify?: boolean;
    resetPassword?: boolean;
    printSql?: boolean;
    printPassword?: boolean;
    supabase?: boolean;
    supabaseAccessToken?: string;
    supabaseProjectRef?: string;
    json?: boolean;
  }, cmd: Command) => {
    // JSON output helper
    const jsonOutput = opts.json;
    const outputJson = (data: Record<string, unknown>) => {
      console.log(JSON.stringify(data, null, 2));
    };
    const outputError = (error: {
      message: string;
      step?: string;
      code?: string;
      detail?: string;
      hint?: string;
      httpStatus?: number;
    }) => {
      if (jsonOutput) {
        outputJson({
          success: false,
          mode: opts.supabase ? "supabase" : "direct",
          error,
        });
      } else {
        console.error(`Error: prepare-db${opts.supabase ? " (Supabase)" : ""}: ${error.message}`);
        if (error.step) console.error(`  Step: ${error.step}`);
        if (error.code) console.error(`  Code: ${error.code}`);
        if (error.detail) console.error(`  Detail: ${error.detail}`);
        if (error.hint) console.error(`  Hint: ${error.hint}`);
        if (error.httpStatus) console.error(`  HTTP Status: ${error.httpStatus}`);
      }
      process.exitCode = 1;
    };
    if (opts.verify && opts.resetPassword) {
      outputError({ message: "Provide only one of --verify or --reset-password" });
      return;
    }
    if (opts.verify && opts.printSql) {
      outputError({ message: "--verify cannot be combined with --print-sql" });
      return;
    }

    // Automation passes the admin URL (and its password) here, not in argv,
    // where `ps` and the sudo log would show it. Any connection flag wins;
    // --print-sql stays the offline plan.
    if (!conn && !opts.dbUrl && !opts.host && !opts.port && !opts.username && !opts.dbname && !opts.supabase && !opts.printSql) {
      conn = process.env.PGAI_DB_URL || undefined;
    }

    const shouldPrintSql = !!opts.printSql;

    const { provider, detected } = resolveProvider(opts.provider, conn ?? opts.dbUrl ?? opts.host ?? process.env.PGHOST);
    const note = opts.json ? console.error : console.log;
    if (detected) note("Provider: clickhouse (detected from host)");
    const keptPasswordNote =
      `Monitoring role ${opts.monitoringUser} exists: its password is kept as is (if it has none, set one with --reset-password).`;
    // Set when this run created the role with a generated password, a later step
    // failed and the role could not be dropped: the error then carries the password (#529).
    let leftNewRolePassword: string | undefined;
    // Applies the plan. When this run created the role with a generated password and a
    // later step fails, nobody has that password: drop the role so a re-run starts clean.
    const applyDroppingNewRole = async <T>(
      apply: () => Promise<T>,
      dbClient: { query: (sql: string) => Promise<unknown> },
      createdNewRole: boolean,
      password: string,
    ): Promise<T> => {
      try {
        return await apply();
      } catch (err) {
        const failedStep = (err instanceof Error ? err.message : String(err)).match(/Failed at step "([^"]+)":/i)?.[1];
        // Steps run in plan order with 01.role first: a later failed step means it was applied.
        if (createdNewRole && failedStep && failedStep !== "01.role") {
          if (await dropMonitoringRole(dbClient, opts.monitoringUser)) {
            note(`The new role ${opts.monitoringUser} was dropped again: re-run prepare-db.`);
          } else {
            leftNewRolePassword = password;
            console.error(`⚠ Could not drop the new role ${opts.monitoringUser}: it keeps the generated password.`);
          }
        }
        throw err;
      }
    };
    // Without the 01.role step (a provider that manages users) this run sets no password and creates no role.
    const hasRoleStep = (plan: InitPlan): boolean => plan.steps.some((s) => s.name === "01.role");
    const leftPasswordFields = () =>
      leftNewRolePassword ? { generatedPassword: leftNewRolePassword, passwordChanged: true } : {};

    // Validate provider and warn if unknown
    const providerWarning = validateProvider(provider);
    if (providerWarning) {
      console.warn(`⚠ ${providerWarning}`);
    }

    // ClickHouse Managed Postgres hands us a superuser connection; say exactly what this run
    // grants before using it. Derived from the plan steps that will actually run, so it is
    // accurate under --skip-optional-permissions and silent on --reset-password (grants nothing).
    const announceScope = (plan: InitPlan) => {
      if (provider === "clickhouse" && !opts.verify && !opts.resetPassword) note(describeInitScope(plan));
    };


    // Offline mode: allow printing SQL without providing/using an admin connection.
    // Useful for audits/reviews; caller can provide -d/PGDATABASE.
    if (!conn && !opts.dbUrl && !opts.host && !opts.port && !opts.username && !opts.adminPassword) {
      if (shouldPrintSql) {
        const database = (opts.dbname ?? process.env.PGDATABASE ?? "postgres").trim();
        const includeOptionalPermissions = !opts.skipOptionalPermissions;

        // Use explicit password/env if provided; otherwise use a placeholder.
        // Printed SQL always redacts secrets.
        const monPassword =
          (opts.password ?? process.env.PGAI_MON_PASSWORD ?? "<redacted>").toString();

        const plan = await buildInitPlan({
          database,
          monitoringUser: opts.monitoringUser,
          monitoringPassword: monPassword,
          includeOptionalPermissions,
          provider,
        });

        announceScope(plan);
        console.log("\n--- SQL plan (offline; not connected) ---");
        console.log(`-- database: ${database}`);
        console.log(`-- monitoring user: ${opts.monitoringUser}`);
        console.log(`-- provider: ${provider}`);
        console.log(`-- optional permissions: ${includeOptionalPermissions ? "enabled" : "skipped"}`);
        console.log(renderInitPlanSql(plan));
        console.log("\n--- end SQL plan ---\n");
        console.log("Note: passwords are redacted in the printed SQL output.");
        return;
      }
    }

    // Supabase mode: use Supabase Management API instead of direct PG connection
    if (opts.supabase) {
      let supabaseConfig;
      try {
        // Try to extract project ref from connection URL if provided
        let projectRef = opts.supabaseProjectRef;
        if (!projectRef && conn) {
          projectRef = extractProjectRefFromUrl(conn);
        }
        supabaseConfig = resolveSupabaseConfig({
          accessToken: opts.supabaseAccessToken,
          projectRef,
        });
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        outputError({ message: msg });
        return;
      }

      const includeOptionalPermissions = !opts.skipOptionalPermissions;

      if (!jsonOutput) {
        console.log(`Supabase mode: project ref ${supabaseConfig.projectRef}`);
        console.log(`Monitoring user: ${opts.monitoringUser}`);
        console.log(`Optional permissions: ${includeOptionalPermissions ? "enabled" : "skipped"}`);
      }

      const supabaseClient = new SupabaseClient(supabaseConfig);

      // Fetch database URL for JSON output (best-effort, errors return null)
      let databaseUrl: string | null = null;
      if (jsonOutput) {
        databaseUrl = await fetchPoolerDatabaseUrl(supabaseConfig, opts.monitoringUser);
      }

      try {
        // Get current database name
        const database = await supabaseClient.getCurrentDatabase();
        if (!database) {
          throw new Error("Failed to resolve current database name");
        }
        if (!jsonOutput) {
          console.log(`Database: ${database}`);
        }

        if (opts.verify) {
          const v = await verifyInitSetupViaSupabase({
            client: supabaseClient,
            database,
            monitoringUser: opts.monitoringUser,
            includeOptionalPermissions,
          });
          const legacyFailures = await legacyHelperWarnings(supabaseClient);
          if (legacyFailures.length > 0) {
            v.missingRequired.push(...legacyFailures);
            v.ok = false;
          }
          if (v.ok) {
            if (jsonOutput) {
              const result: Record<string, unknown> = {
                success: true,
                mode: "supabase",
                action: "verify",
                database,
                monitoringUser: opts.monitoringUser,
                verified: true,
                missingOptional: v.missingOptional,
              };
              if (databaseUrl) {
                result.databaseUrl = databaseUrl;
              }
              outputJson(result);
            } else {
              console.log("✓ prepare-db verify: OK");
              if (v.missingOptional.length > 0) {
                console.error("⚠ Optional items missing:");
                for (const m of v.missingOptional) console.error(`- ${m}`);
              }
            }
            return;
          }
          if (jsonOutput) {
            const result: Record<string, unknown> = {
              success: false,
              mode: "supabase",
              action: "verify",
              database,
              monitoringUser: opts.monitoringUser,
              verified: false,
              missingRequired: v.missingRequired,
              missingOptional: v.missingOptional,
            };
            if (databaseUrl) {
              result.databaseUrl = databaseUrl;
            }
            outputJson(result);
          } else {
            console.error("✗ prepare-db verify failed: missing required items");
            for (const m of v.missingRequired) console.error(`- ${m}`);
            if (v.missingOptional.length > 0) {
              console.error("Optional items missing:");
              for (const m of v.missingOptional) console.error(`- ${m}`);
            }
          }
          process.exitCode = 1;
          return;
        }

        let monPassword: string;
        let passwordGenerated = false;
        let keepExistingPassword = false;
        try {
          const resolved = await resolvePrepareDbPassword({
            passwordFlag: opts.password,
            passwordEnv: process.env.PGAI_MON_PASSWORD,
            monitoringUser: opts.monitoringUser,
            resetPassword: opts.resetPassword,
            printSql: shouldPrintSql,
            roleExists: () => monitoringRoleExists(supabaseClient, opts.monitoringUser),
          });
          monPassword = resolved.password;
          passwordGenerated = resolved.generated;
          keepExistingPassword = resolved.keepExistingPassword;
          if (keepExistingPassword && !shouldPrintSql) note(keptPasswordNote);
          if (resolved.generated) {
            // Never in non-TTY output (JSON included) unless --print-password (#529).
            const canPrint = process.stdout.isTTY || !!opts.printPassword;
            if (canPrint) {
              if (!jsonOutput) {
                const shellSafe = monPassword.replace(/'/g, "'\\''");
                console.error("");
                console.error(`Generated monitoring password for ${opts.monitoringUser} (copy/paste):`);
                console.error(`PGAI_MON_PASSWORD='${shellSafe}'`);
                console.error("");
                console.log("Store it securely (or rerun with --password / PGAI_MON_PASSWORD to set your own).");
              }
              // For JSON mode, password will be included in the success output below
            } else if (jsonOutput) {
              outputError({
                message: `Monitoring password was auto-generated for ${opts.monitoringUser} but not printed in non-interactive mode. ` +
                  "Provide it with --password or PGAI_MON_PASSWORD, or (NOT recommended) pass --print-password.",
              });
              return;
            } else {
              console.error(
                [
                  `✗ Monitoring password was auto-generated for ${opts.monitoringUser} but not printed in non-interactive mode.`,
                  "",
                  "Provide it explicitly:",
                  "  --password <password>   or   PGAI_MON_PASSWORD=...",
                  "",
                  "Or (NOT recommended) print the generated password:",
                  "  --print-password",
                ].join("\n")
              );
              process.exitCode = 1;
              return;
            }
          }
        } catch (e) {
          const msg = e instanceof Error ? e.message : String(e);
          outputError({ message: msg });
          return;
        }

        // A generated password for a role this run creates (not a reset of an existing one).
        const createsNewRole = passwordGenerated && !opts.resetPassword;
        const scramSetting = await supabaseClient.query("select current_setting('scram_iterations', true) as iterations");
        const plan = await buildInitPlan({
          database,
          monitoringUser: opts.monitoringUser,
          monitoringPassword: monPassword,
          iterations: Number(scramSetting.rows[0]?.iterations),
          includeOptionalPermissions,
          keepExistingPassword,
          roleExpectation: keepExistingPassword ? "exists" : createsNewRole ? "new" : undefined,
        });

        // For Supabase mode, skip RDS and self-managed steps (they don't apply)
        const supabaseApplicableSteps = plan.steps.filter(
          (s) => s.name !== "03.optional_rds" && s.name !== "04.optional_self_managed"
        );

        const effectivePlan = opts.resetPassword
          ? { ...plan, steps: supabaseApplicableSteps.filter((s) => s.name === "01.role") }
          : { ...plan, steps: supabaseApplicableSteps };

        if (shouldPrintSql) {
          console.log("\n--- SQL plan ---");
          console.log(renderInitPlanSql(effectivePlan));
          console.log("\n--- end SQL plan ---\n");
          console.log("Note: passwords are redacted in the printed SQL output.");
          return;
        }

        const { applied, skippedOptional } = await applyDroppingNewRole(
          () => applyInitPlanViaSupabase({ client: supabaseClient, plan: effectivePlan }),
          supabaseClient, createsNewRole && hasRoleStep(effectivePlan), monPassword,
        );
        const legacyWarnings = await legacyHelperWarnings(supabaseClient);

        if (jsonOutput) {
          const result: Record<string, unknown> = {
            success: true,
            mode: "supabase",
            action: opts.resetPassword ? "reset-password" : "apply",
            database,
            monitoringUser: opts.monitoringUser,
            applied,
            skippedOptional,
            warnings: [
              ...(skippedOptional.length > 0
                ? ["Some optional steps were skipped (not supported or insufficient privileges)"]
                : []),
              ...legacyWarnings,
            ],
          };
          result.passwordChanged = !keepExistingPassword && hasRoleStep(effectivePlan);
          // No role step (provider manages users): the password was never set.
          if (passwordGenerated && hasRoleStep(effectivePlan)) {
            result.generatedPassword = monPassword;
          }
          if (databaseUrl) {
            result.databaseUrl = databaseUrl;
          }
          outputJson(result);
        } else {
          console.log(opts.resetPassword ? "✓ prepare-db password reset completed" : "✓ prepare-db completed");
          if (skippedOptional.length > 0) {
            console.error("⚠ Some optional steps were skipped (not supported or insufficient privileges):");
            for (const s of skippedOptional) console.error(`- ${s}`);
          }
          for (const w of legacyWarnings) console.error(`⚠ ${w}`);
          if (process.stdout.isTTY) {
            console.log(`Applied ${applied.length} steps`);
          }
        }
      } catch (error) {
        const errAny = error as PgCompatibleError;
        let message = "";
        if (error instanceof Error && error.message) {
          message = error.message;
        } else if (errAny && typeof errAny === "object" && typeof errAny.message === "string" && errAny.message) {
          message = errAny.message;
        } else {
          message = String(error);
        }
        if (!message || message === "[object Object]") {
          message = "Unknown error";
        }

        // Surface step name if this was a plan step failure
        const stepMatch = typeof message === "string" ? message.match(/Failed at step "([^"]+)":/i) : null;
        const failedStep = stepMatch?.[1];

        // Build error object for JSON output
        const errorObj: {
          message: string;
          step?: string;
          code?: string;
          detail?: string;
          hint?: string;
          httpStatus?: number;
        } = { message };

        if (failedStep) errorObj.step = failedStep;
        if (errAny && typeof errAny === "object") {
          if (typeof errAny.code === "string" && errAny.code) errorObj.code = errAny.code;
          if (typeof errAny.detail === "string" && errAny.detail) errorObj.detail = errAny.detail;
          if (typeof errAny.hint === "string" && errAny.hint) errorObj.hint = errAny.hint;
          if (typeof errAny.httpStatus === "number") errorObj.httpStatus = errAny.httpStatus;
        }

        if (jsonOutput) {
          outputJson({
            success: false,
            mode: "supabase",
            error: errorObj,
            ...leftPasswordFields(),
          });
          process.exitCode = 1;
        } else {
          console.error(`Error: prepare-db (Supabase): ${message}`);

          if (failedStep) {
            console.error(`  Step: ${failedStep}`);
          }

          // Surface PostgreSQL-compatible error details
          if (errAny && typeof errAny === "object") {
            if (typeof errAny.code === "string" && errAny.code) {
              console.error(`  Code: ${errAny.code}`);
            }
            if (typeof errAny.detail === "string" && errAny.detail) {
              console.error(`  Detail: ${terminalDiagnosticLine(errAny.detail)}`);
            }
            if (typeof errAny.hint === "string" && errAny.hint) {
              console.error(`  Hint: ${terminalDiagnosticLine(errAny.hint)}`);
            }
            if (typeof errAny.httpStatus === "number") {
              console.error(`  HTTP Status: ${errAny.httpStatus}`);
            }
          }

          // Provide context hints for common errors
          if (errAny && typeof errAny === "object" && typeof errAny.code === "string") {
            for (const line of prepareDbPrivilegeAdvice(errAny.code, failedStep, message, true)) {
              console.error(`  ${line}`);
            }
            // Schema already exists (42P06) or other duplicate object errors
            if (errAny.code === "42P06" || (message.includes("already exists") && failedStep === "03.permissions")) {
              console.error("  Hint: postgres_ai schema or objects already exist from a previous setup.");
              console.error("  Fix: run 'postgresai unprepare-db <connection>' first to clean up, then retry prepare-db.");
            }
          }
          if (errAny && typeof errAny === "object" && typeof errAny.httpStatus === "number") {
            if (errAny.httpStatus === 401) {
              console.error("  Hint: invalid or expired access token; generate a new one at https://supabase.com/dashboard/account/tokens");
            }
            if (errAny.httpStatus === 403) {
              console.error("  Hint: access denied; check your token permissions and project access");
            }
            if (errAny.httpStatus === 404) {
              console.error("  Hint: project not found; verify the project reference is correct");
            }
            if (errAny.httpStatus === 429) {
              console.error("  Hint: rate limited; wait a moment and try again");
            }
          }
          process.exitCode = 1;
        }
      }
      return;
    }

    let adminConn;
    try {
      adminConn = resolveAdminConnection({
        conn,
        dbUrlFlag: opts.dbUrl,
        // Allow libpq standard env vars as implicit defaults (common UX).
        host: opts.host ?? process.env.PGHOST,
        port: opts.port ?? process.env.PGPORT,
        username: opts.username ?? process.env.PGUSER,
        dbname: opts.dbname ?? process.env.PGDATABASE,
        adminPassword: opts.adminPassword,
        envPassword: process.env.PGPASSWORD,
      });
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (jsonOutput) {
        outputError({ message: msg });
      } else {
        console.error(`Error: prepare-db: ${msg}`);
        // When connection details are missing, show full init help (options + examples).
        if (typeof msg === "string" && msg.startsWith("Connection is required.")) {
          console.error("");
          cmd.outputHelp({ error: true });
        }
        process.exitCode = 1;
      }
      return;
    }

    const includeOptionalPermissions = !opts.skipOptionalPermissions;

    if (!jsonOutput) {
      console.log(`Connecting to: ${adminConn.display}`);
      console.log(`Monitoring user: ${opts.monitoringUser}`);
      console.log(`Optional permissions: ${includeOptionalPermissions ? "enabled" : "skipped"}`);
    }

    // Use native pg client instead of requiring psql to be installed
    let client: Client | undefined;
    try {
      const connResult = await connectWithSslFallback(Client, adminConn);
      client = connResult.client;

      const dbRes = await client.query("select current_database() as db");
      const database = dbRes.rows?.[0]?.db;
      if (typeof database !== "string" || !database) {
        throw new Error("Failed to resolve current database name");
      }

      if (opts.verify) {
        const v = await verifyInitSetup({
          client,
          database,
          monitoringUser: opts.monitoringUser,
          includeOptionalPermissions,
          provider,
        });
        const legacyFailures = await legacyHelperWarnings(client);
        if (legacyFailures.length > 0) {
          v.missingRequired.push(...legacyFailures);
          v.ok = false;
        }
        if (v.ok) {
          if (jsonOutput) {
            outputJson({
              success: true,
              mode: "direct",
              action: "verify",
              database,
              monitoringUser: opts.monitoringUser,
              provider: opts.provider ?? (detected ? provider : undefined),
              verified: true,
              missingOptional: v.missingOptional,
            });
          } else {
            console.log(`✓ prepare-db verify: OK${opts.provider || detected ? ` (provider: ${provider})` : ""}`);
            if (v.missingOptional.length > 0) {
              console.error("⚠ Optional items missing:");
              for (const m of v.missingOptional) console.error(`- ${m}`);
            }
          }
          return;
        }
        if (jsonOutput) {
          outputJson({
            success: false,
            mode: "direct",
            action: "verify",
            database,
            monitoringUser: opts.monitoringUser,
            verified: false,
            missingRequired: v.missingRequired,
            missingOptional: v.missingOptional,
          });
        } else {
          console.error("✗ prepare-db verify failed: missing required items");
          for (const m of v.missingRequired) console.error(`- ${m}`);
          if (v.missingOptional.length > 0) {
            console.error("Optional items missing:");
            for (const m of v.missingOptional) console.error(`- ${m}`);
          }
        }
        process.exitCode = 1;
        return;
      }

      let monPassword: string;
      let passwordGenerated = false;
      let keepExistingPassword = false;
      try {
        const adminClient = client;
        const resolved = await resolvePrepareDbPassword({
          passwordFlag: opts.password,
          passwordEnv: process.env.PGAI_MON_PASSWORD,
          monitoringUser: opts.monitoringUser,
          resetPassword: opts.resetPassword,
          printSql: shouldPrintSql,
          roleExists: () => monitoringRoleExists(adminClient, opts.monitoringUser),
        });
        monPassword = resolved.password;
        passwordGenerated = resolved.generated;
        keepExistingPassword = resolved.keepExistingPassword;
        if (keepExistingPassword && !shouldPrintSql) note(keptPasswordNote);
        if (resolved.generated) {
          // Never in non-TTY output (JSON included) unless --print-password (#529).
          const canPrint = process.stdout.isTTY || !!opts.printPassword;
          if (canPrint) {
            if (!jsonOutput) {
              // Print secrets to stderr to reduce the chance they end up in piped stdout logs.
              const shellSafe = monPassword.replace(/'/g, "'\\''");
              console.error("");
              console.error(`Generated monitoring password for ${opts.monitoringUser} (copy/paste):`);
              // Quote for shell copy/paste safety.
              console.error(`PGAI_MON_PASSWORD='${shellSafe}'`);
              console.error("");
              console.log("Store it securely (or rerun with --password / PGAI_MON_PASSWORD to set your own).");
            }
            // For JSON mode, password will be included in the success output below
          } else if (jsonOutput) {
            outputError({
              message: `Monitoring password was auto-generated for ${opts.monitoringUser} but not printed in non-interactive mode. ` +
                "Provide it with --password or PGAI_MON_PASSWORD, or (NOT recommended) pass --print-password.",
            });
            return;
          } else {
            console.error(
              [
                `✗ Monitoring password was auto-generated for ${opts.monitoringUser} but not printed in non-interactive mode.`,
                "",
                "Provide it explicitly:",
                "  --password <password>   or   PGAI_MON_PASSWORD=...",
                "",
                "Or (NOT recommended) print the generated password:",
                "  --print-password",
              ].join("\n")
            );
            process.exitCode = 1;
            return;
          }
        }
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        outputError({ message: msg });
        return;
      }

      // A generated password for a role this run creates (not a reset of an existing one).
      const createsNewRole = passwordGenerated && !opts.resetPassword;
      const scramSetting = await client.query("select current_setting('scram_iterations', true) as iterations");
      const plan = await buildInitPlan({
        database,
        monitoringUser: opts.monitoringUser,
        monitoringPassword: monPassword,
        iterations: Number(scramSetting.rows[0]?.iterations),
        includeOptionalPermissions,
        provider,
        keepExistingPassword,
        roleExpectation: keepExistingPassword ? "exists" : createsNewRole ? "new" : undefined,
      });

      // For reset-password, we only want the role step. But if provider skips role creation,
      // reset-password doesn't make sense - warn the user.
      const effectivePlan = opts.resetPassword
        ? { ...plan, steps: plan.steps.filter((s) => s.name === "01.role") }
        : plan;

      if (opts.resetPassword && effectivePlan.steps.length === 0) {
        console.error(`✗ --reset-password not supported for provider "${provider}" (role creation is skipped)`);
        process.exitCode = 1;
        return;
      }
      announceScope(effectivePlan);

      if (shouldPrintSql) {
        console.log("\n--- SQL plan ---");
        console.log(renderInitPlanSql(effectivePlan));
        console.log("\n--- end SQL plan ---\n");
              console.log("Note: passwords are redacted in the printed SQL output.");
        return;
      }

      const planClient = client;
      const { applied, skippedOptional } = await applyDroppingNewRole(
        () => applyInitPlan({ client: planClient, plan: effectivePlan }),
        planClient, createsNewRole && hasRoleStep(effectivePlan), monPassword,
      );
      const legacyWarnings = await legacyHelperWarnings(client);

      if (jsonOutput) {
        const result: Record<string, unknown> = {
          success: true,
          mode: "direct",
          action: opts.resetPassword ? "reset-password" : "apply",
          database,
          monitoringUser: opts.monitoringUser,
          applied,
          skippedOptional,
          warnings: [
            ...(skippedOptional.length > 0
              ? ["Some optional steps were skipped (not supported or insufficient privileges)"]
              : []),
            ...legacyWarnings,
          ],
        };
        result.passwordChanged = !keepExistingPassword && hasRoleStep(effectivePlan);
        // No role step (provider manages users): the password was never set.
        if (passwordGenerated && hasRoleStep(effectivePlan)) {
          result.generatedPassword = monPassword;
        }
        outputJson(result);
      } else {
        console.log(opts.resetPassword ? "✓ prepare-db password reset completed" : "✓ prepare-db completed");
        if (skippedOptional.length > 0) {
          console.error("⚠ Some optional steps were skipped (not supported or insufficient privileges):");
          for (const s of skippedOptional) console.error(`- ${s}`);
        }
        for (const w of legacyWarnings) console.error(`⚠ ${w}`);
        // Keep output compact but still useful
        if (process.stdout.isTTY) {
          console.log(`Applied ${applied.length} steps`);
        }
      }
    } catch (error) {
      const errAny = error as any;
      let message = "";
      if (error instanceof Error && error.message) {
        message = error.message;
      } else if (errAny && typeof errAny === "object" && typeof errAny.message === "string" && errAny.message) {
        message = errAny.message;
      } else {
        message = String(error);
      }
      if (!message || message === "[object Object]") {
        message = "Unknown error";
      }

      // If this was a plan step failure, surface the step name explicitly to help users diagnose quickly.
      const stepMatch =
        typeof message === "string" ? message.match(/Failed at step "([^"]+)":/i) : null;
      const failedStep = stepMatch?.[1];

      // A failed step leaves the legacy helper in place: name it. Never mask the original error.
      const legacyWarnings = failedStep && client
        ? await legacyHelperWarnings(client).catch(() => [] as string[])
        : [];

      // Build error object for JSON output
      const errorObj: {
        message: string;
        step?: string;
        code?: string;
        detail?: string;
        hint?: string;
      } = { message };

      if (failedStep) errorObj.step = failedStep;
      if (errAny && typeof errAny === "object") {
        if (typeof errAny.code === "string" && errAny.code) errorObj.code = errAny.code;
        if (typeof errAny.detail === "string" && errAny.detail) errorObj.detail = errAny.detail;
        if (typeof errAny.hint === "string" && errAny.hint) errorObj.hint = errAny.hint;
      }

      if (jsonOutput) {
        outputJson({
          success: false,
          mode: "direct",
          error: errorObj,
          ...(legacyWarnings.length > 0 ? { warnings: legacyWarnings } : {}),
          ...leftPasswordFields(),
        });
        process.exitCode = 1;
      } else {
        console.error(`Error: prepare-db: ${message}`);
        if (failedStep) {
          console.error(`  Step: ${failedStep}`);
        }
        if (errAny && typeof errAny === "object") {
          if (typeof errAny.code === "string" && errAny.code) {
            console.error(`  Code: ${errAny.code}`);
          }
          if (typeof errAny.detail === "string" && errAny.detail) {
            console.error(`  Detail: ${terminalDiagnosticLine(errAny.detail)}`);
          }
          if (typeof errAny.hint === "string" && errAny.hint) {
            console.error(`  Hint: ${terminalDiagnosticLine(errAny.hint)}`);
          }
        }
        for (const w of legacyWarnings) console.error(`⚠ ${w}`);
        if (errAny && typeof errAny === "object" && typeof errAny.code === "string") {
          for (const line of prepareDbPrivilegeAdvice(errAny.code, failedStep, message, false)) {
            console.error(`  ${line}`);
          }
          // Schema already exists (42P06) or other duplicate object errors
          if (errAny.code === "42P06" || (message.includes("already exists") && failedStep === "03.permissions")) {
            console.error("  Hint: postgres_ai schema or objects already exist from a previous setup.");
            console.error("  Fix: run 'postgresai unprepare-db <connection>' first to clean up, then retry prepare-db.");
          }
          if (errAny.code === "ECONNREFUSED") {
            console.error("  Hint: check host/port and ensure Postgres is reachable from this machine");
          }
          if (errAny.code === "ENOTFOUND") {
            console.error("  Hint: DNS resolution failed; double-check the host name");
          }
          if (errAny.code === "ETIMEDOUT") {
            console.error("  Hint: connection timed out; check network/firewall rules");
          }
        }
        process.exitCode = 1;
      }
    } finally {
      if (client) {
        try {
          await client.end();
        } catch {
          // ignore
        }
      }
    }
  });

program
  .command("unprepare-db [conn]")
  .description("remove monitoring setup: drop monitoring user and views, revoke permissions, preserve schema")
  .option("--db-url <url>", "PostgreSQL connection URL (admin) (deprecated; pass it as positional arg)")
  .option("-h, --host <host>", "PostgreSQL host (psql-like)")
  .option("-p, --port <port>", "PostgreSQL port (psql-like)")
  .option("-U, --username <username>", "PostgreSQL user (psql-like)")
  .option("-d, --dbname <dbname>", "PostgreSQL database name (psql-like)")
  .option("--admin-password <password>", "Admin connection password (otherwise uses PGPASSWORD if set)")
  .option("--monitoring-user <name>", "Monitoring role name to remove", DEFAULT_MONITORING_USER)
  .option("--keep-role", "Keep the monitoring role (only revoke permissions and drop objects)", false)
  .option("--provider <provider>", "Database provider: generic (alias: self-managed), supabase or clickhouse. Affects which steps are executed.")
  .option("--print-sql", "Print SQL plan and exit (no changes applied)", false)
  .option("--force", "Skip confirmation prompt", false)
  .option("--json", "Output result as JSON (machine-readable)", false)
  .addHelpText(
    "after",
    [
      "",
      "Examples:",
      "  postgresai unprepare-db postgresql://admin@host:5432/dbname",
      "  postgresai unprepare-db \"dbname=dbname host=host user=admin\"",
      "  postgresai unprepare-db -h host -p 5432 -U admin -d dbname",
      "",
      "Admin password:",
      "  --admin-password <password>   or  PGPASSWORD=... (libpq standard)",
      "",
      "Keep role but remove objects/permissions:",
      "  postgresai unprepare-db <conn> --keep-role",
      "",
      "Inspect SQL without applying changes:",
      "  postgresai unprepare-db <conn> --print-sql",
      "",
      "Offline SQL plan (no DB connection):",
      "  postgresai unprepare-db --print-sql",
      "",
      "Skip confirmation prompt:",
      "  postgresai unprepare-db <conn> --force",
    ].join("\n")
  )
  .action(async (conn: string | undefined, opts: {
    dbUrl?: string;
    host?: string;
    port?: string;
    username?: string;
    dbname?: string;
    adminPassword?: string;
    monitoringUser: string;
    keepRole?: boolean;
    provider?: string;
    printSql?: boolean;
    force?: boolean;
    json?: boolean;
  }, cmd: Command) => {
    // JSON output helper
    const jsonOutput = opts.json;
    const outputJson = (data: Record<string, unknown>) => {
      console.log(JSON.stringify(data, null, 2));
    };
    const outputError = (error: {
      message: string;
      step?: string;
      code?: string;
      detail?: string;
      hint?: string;
    }) => {
      if (jsonOutput) {
        outputJson({
          success: false,
          error,
        });
      } else {
        console.error(`Error: unprepare-db: ${error.message}`);
        if (error.step) console.error(`  Step: ${error.step}`);
        if (error.code) console.error(`  Code: ${error.code}`);
        if (error.detail) console.error(`  Detail: ${error.detail}`);
        if (error.hint) console.error(`  Hint: ${error.hint}`);
      }
      process.exitCode = 1;
    };

    const shouldPrintSql = !!opts.printSql;
    const dropRole = !opts.keepRole;

    const { provider, detected } = resolveProvider(opts.provider, conn ?? opts.dbUrl ?? opts.host ?? process.env.PGHOST);
    const note = opts.json ? console.error : console.log;
    if (detected) note("Provider: clickhouse (detected from host)");

    // Validate provider and warn if unknown
    const providerWarning = validateProvider(provider);
    if (providerWarning) {
      console.warn(`⚠ ${providerWarning}`);
    }

    // Offline mode: allow printing SQL without providing/using an admin connection.
    if (!conn && !opts.dbUrl && !opts.host && !opts.port && !opts.username && !opts.adminPassword) {
      if (shouldPrintSql) {
        const database = (opts.dbname ?? process.env.PGDATABASE ?? "postgres").trim();

        const plan = await buildUninitPlan({
          database,
          monitoringUser: opts.monitoringUser,
          dropRole,
          provider,
        });

        console.log("\n--- SQL plan (offline; not connected) ---");
        console.log(`-- database: ${database}`);
        console.log(`-- monitoring user: ${opts.monitoringUser}`);
        console.log(`-- provider: ${provider}`);
        console.log(`-- drop role: ${dropRole}`);
        console.log("-- Run the complete plan in one session. For psql, use -v ON_ERROR_STOP=1.");
        console.log("begin;");
        for (const step of plan.steps) {
          console.log(`\n-- ${step.name}`);
          console.log(step.sql);
        }
        console.log("commit;");
        console.log("\n--- end SQL plan ---\n");
        return;
      }
    }

    let adminConn;
    try {
      adminConn = resolveAdminConnection({
        conn,
        dbUrlFlag: opts.dbUrl,
        host: opts.host ?? process.env.PGHOST,
        port: opts.port ?? process.env.PGPORT,
        username: opts.username ?? process.env.PGUSER,
        dbname: opts.dbname ?? process.env.PGDATABASE,
        adminPassword: opts.adminPassword,
        envPassword: process.env.PGPASSWORD,
      });
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (jsonOutput) {
        outputError({ message: msg });
      } else {
        console.error(`Error: unprepare-db: ${msg}`);
        if (typeof msg === "string" && msg.startsWith("Connection is required.")) {
          console.error("");
          cmd.outputHelp({ error: true });
        }
        process.exitCode = 1;
      }
      return;
    }

    if (!jsonOutput) {
      console.log(`Connecting to: ${adminConn.display}`);
      console.log(`Monitoring user: ${opts.monitoringUser}`);
      console.log(`Drop role: ${dropRole}`);
    }

    // Confirmation prompt (unless --force or --json)
    if (!opts.force && !jsonOutput && !shouldPrintSql) {
      const answer = await new Promise<string>((resolve) => {
        const readline = getReadline();
        readline.question(
          `This will remove the monitoring setup for user "${opts.monitoringUser}"${dropRole ? " and drop the role" : ""}. Continue? [y/N] `,
          (ans) => resolve(ans.trim().toLowerCase())
        );
      });
      if (answer !== "y" && answer !== "yes") {
        console.log("Aborted.");
        return;
      }
    }

    let client: Client | undefined;
    try {
      const connResult = await connectWithSslFallback(Client, adminConn);
      client = connResult.client;

      const dbRes = await client.query("select current_database() as db");
      const database = dbRes.rows?.[0]?.db;
      if (typeof database !== "string" || !database) {
        throw new Error("Failed to resolve current database name");
      }

      const plan = await buildUninitPlan({
        database,
        monitoringUser: opts.monitoringUser,
        dropRole,
        provider,
      });

      if (shouldPrintSql) {
        console.log("\n--- SQL plan ---");
        console.log("-- Run the complete plan in one session. For psql, use -v ON_ERROR_STOP=1.");
        console.log("begin;");
        for (const step of plan.steps) {
          console.log(`\n-- ${step.name}`);
          console.log(step.sql);
        }
        console.log("commit;");
        console.log("\n--- end SQL plan ---\n");
        return;
      }

      const { applied, errors, warnings } = await applyUninitPlan({ client, plan });
      // Grants left on the kept role make the cleanup incomplete.
      const success = errors.length === 0 && warnings.length === 0;

      if (jsonOutput) {
        outputJson({
          success,
          action: "unprepare",
          database,
          monitoringUser: opts.monitoringUser,
          dropRole,
          applied,
          errors,
          warnings,
        });
      } else if (success) {
        console.log("✓ unprepare-db completed");
        console.log(`Applied ${applied.length} steps`);
      } else {
        console.error(errors.length > 0 ? "⚠ unprepare-db completed with errors" : "⚠ unprepare-db completed, but grants are left on the role");
        console.log(`Applied ${applied.length} steps`);
        if (errors.length > 0) {
          console.error("Errors:");
          for (const err of errors) {
            console.error(`  - ${err}`);
          }
        }
        if (warnings.length > 0) {
          console.error("Warnings:");
          for (const w of warnings) {
            console.error(`  - ${w}`);
          }
        }
      }
      if (!success) {
        process.exitCode = 1;
      }
    } catch (error) {
      const errAny = error as any;
      let message = "";
      if (error instanceof Error && error.message) {
        message = error.message;
      } else if (errAny && typeof errAny === "object" && typeof errAny.message === "string" && errAny.message) {
        message = errAny.message;
      } else {
        message = String(error);
      }
      if (!message || message === "[object Object]") {
        message = "Unknown error";
      }

      const errorObj: {
        message: string;
        code?: string;
        detail?: string;
        hint?: string;
      } = { message };

      if (errAny && typeof errAny === "object") {
        if (typeof errAny.code === "string" && errAny.code) errorObj.code = errAny.code;
        if (typeof errAny.detail === "string" && errAny.detail) errorObj.detail = errAny.detail;
        if (typeof errAny.hint === "string" && errAny.hint) errorObj.hint = errAny.hint;
      }

      if (jsonOutput) {
        outputJson({
          success: false,
          error: errorObj,
        });
        process.exitCode = 1;
      } else {
        console.error(`Error: unprepare-db: ${message}`);
        if (errAny && typeof errAny === "object") {
          if (typeof errAny.code === "string" && errAny.code) {
            console.error(`  Code: ${errAny.code}`);
          }
          if (typeof errAny.detail === "string" && errAny.detail) {
            console.error(`  Detail: ${errAny.detail}`);
          }
          if (typeof errAny.hint === "string" && errAny.hint) {
            console.error(`  Hint: ${errAny.hint}`);
          }
        }
        if (errAny && typeof errAny === "object" && typeof errAny.code === "string") {
          if (errAny.code === "42501") {
            console.error("  Context: dropping roles/objects requires sufficient privileges");
            console.error("  Fix: connect as a superuser (or a role with appropriate DROP privileges)");
          }
          if (errAny.code === "ECONNREFUSED") {
            console.error("  Hint: check host/port and ensure Postgres is reachable from this machine");
          }
          if (errAny.code === "ENOTFOUND") {
            console.error("  Hint: DNS resolution failed; double-check the host name");
          }
          if (errAny.code === "ETIMEDOUT") {
            console.error("  Hint: connection timed out; check network/firewall rules");
          }
        }
        process.exitCode = 1;
      }
    } finally {
      if (client) {
        try {
          await client.end();
        } catch {
          // ignore
        }
      }
      closeReadline();
    }
  });

withOrgOptions(program.command("checkup [checkIdOrConn] [conn]"))
  .description("generate health check reports directly from PostgreSQL (express mode)")
  .option("--check-id <id>", `specific check to run (see list below), or ALL`)
  .option("--node-name <name>", "node name for reports", "node-01")
  .option("--output <path>", "output directory for JSON files")
  .option("--upload", "upload JSON results to PostgresAI (requires API key)")
  .option("--no-upload", "disable upload to PostgresAI")
  .option(
    "--project <project>",
    "project name or ID for remote upload (used with --upload; defaults to config defaultProject; auto-generated on first run)"
  )
  .option("--json", "output JSON to stdout")
  // Removed: checkup reports are JSON only. Kept hidden so an old script gets
  // a clear error instead of "unknown option".
  .addOption(new Option("--markdown").hideHelp())
  .addHelpText(
    "after",
    [
      "",
      "Available checks:",
      ...Object.entries(CHECK_INFO).map(([id, title]) => `  ${id}: ${title}`),
      "",
      "Examples:",
      "  postgresai checkup postgresql://user:pass@host:5432/db",
      "  postgresai checkup H002 postgresql://user:pass@host:5432/db",
      "  postgresai checkup postgresql://user:pass@host:5432/db --check-id H002",
      "  postgresai checkup postgresql://user:pass@host:5432/db --output ./reports",
      "  postgresai checkup postgresql://user:pass@host:5432/db --no-upload --json",
      "",
      "Exit codes:",
      "  0  all checks completed (findings do not change the exit code)",
      "  1  error: bad arguments, connection, permissions or upload failed, or",
      "     some checks failed (partial results).",
      "  With --json, when the output directory, API key, connection, permissions,",
      "  check ID or upload fails before any report, stdout gets",
      "  {\"success\": false, \"error\": {...}}. Argument and organization errors",
      "  print to stderr only.",
    ].join("\n")
  )
  .action(async (checkIdOrConn: string | undefined, connArg: string | undefined, opts: CheckupOptions, cmd: Command) => {
    // Support both syntaxes:
    //   pgai checkup postgresql://...              -> run ALL checks
    //   pgai checkup H002 postgresql://...         -> run specific check (positional)
    //   pgai checkup --check-id H002 postgresql:// -> run specific check (option)
    if (opts.markdown) {
      console.error("Error: --markdown is no longer available: checkup reports are JSON.");
      console.error("Use --json to print them, or --output <dir> to save them.");
      console.error("Uploaded reports appear in the PostgresAI Console.");
      process.exitCode = 1;
      return;
    }

    const checkIdPattern = /^[A-Z]\d{3}$/i;
    let conn: string | undefined;
    let checkId: string;

    if (!checkIdOrConn) {
      cmd.outputHelp();
      process.exitCode = 1;
      return;
    }

    if (checkIdPattern.test(checkIdOrConn)) {
      // First arg is a check ID
      checkId = checkIdOrConn.toUpperCase();
      conn = connArg;
      if (!conn) {
        console.error(`Error: Connection string required when specifying check ID "${checkId}"`);
        console.error(`\nUsage: postgresai checkup ${checkId} postgresql://user@host:5432/dbname\n`);
        process.exitCode = 1;
        return;
      }
    } else {
      // First arg is the connection string
      conn = checkIdOrConn;
      checkId = opts.checkId?.toUpperCase() || "ALL";
    }

    if (!conn) {
      cmd.outputHelp();
      process.exitCode = 1;
      return;
    }

    const shouldPrintJson = !!opts.json;
    // With --json, a failed run still prints one JSON object on stdout:
    // this error object, unless the reports are already there.
    let reportsOnStdout = false;
    const jsonFailure = async (message: string): Promise<void> => {
      if (!shouldPrintJson || reportsOnStdout) return;
      try {
        await writeStdout(JSON.stringify({ success: false, error: { message } }, null, 2) + "\n");
      } catch (err) {
        if (!isEpipe(err)) throw err;
      }
    };
    const uploadExplicitlyRequested = opts.upload === true;
    const uploadExplicitlyDisabled = opts.upload === false;
    let shouldUpload = !uploadExplicitlyDisabled;

    // Preflight: validate/create output directory BEFORE connecting / running checks.
    const outputPath = prepareOutputDirectory(opts.output);
    if (outputPath === null) {
      await jsonFailure(`Failed to create output directory: ${opts.output}`);
      process.exitCode = 1;
      return;
    }

    // Preflight: validate upload flags/credentials BEFORE connecting / running checks.
    const rootOpts = program.opts() as CliOptions;
    const uploadResult = prepareUploadConfig(opts, rootOpts, shouldUpload, uploadExplicitlyRequested);
    if (uploadResult === null) {
      await jsonFailure("API key is required for upload");
      process.exitCode = 1;
      return;
    }
    const uploadCfg = uploadResult?.config;
    const projectWasGenerated = uploadResult?.projectWasGenerated ?? false;
    shouldUpload = !!uploadCfg;

    // Preflight: validate the configured API key with a cheap authenticated
    // call BEFORE connecting / running checks, so an invalid or expired token
    // fails in seconds instead of after minutes of wasted work (previously the
    // upload at the very end of the run was the first authenticated call).
    // Only a definitive 401 stops the run; a 403 (the probe hits the list
    // endpoint, a different authz surface than the upload RPC) or a transient
    // pre-flight failure (network error, timeout, 5xx) warns and continues —
    // the upload may still succeed.
    if (uploadCfg) {
      const verification = await verifyApiKey({
        apiKey: uploadCfg.apiKey,
        apiBaseUrl: uploadCfg.apiBaseUrl,
      });
      if (verification.status === "invalid") {
        console.error(`Error: the configured API key was rejected by the PostgresAI API (HTTP ${verification.statusCode})`);
        console.error("Tip: run 'postgresai auth login' to re-authenticate, or pass a valid --api-key / set PGAI_API_KEY");
        console.error("Tip: pass --no-upload to run checks locally without uploading");
        await jsonFailure(`the configured API key was rejected by the PostgresAI API (HTTP ${verification.statusCode})`);
        process.exitCode = 1;
        return;
      }
      if (verification.status === "unknown") {
        console.error(`Warning: could not verify API key before running checks (${verification.detail}); continuing — upload will still be attempted`);
      }
    }

    // Connect and run checks
    const adminConn = resolveAdminConnection({
      conn,
      envPassword: process.env.PGPASSWORD,
    });
    let client: Client | undefined;
    // Show spinner when output is to TTY (not redirected) and not in JSON mode
    const spinnerEnabled = !!process.stdout.isTTY && !shouldPrintJson;
    const spinner = createTtySpinner(spinnerEnabled, "Connecting to Postgres");

    try {
      spinner.update("Connecting to Postgres");
      // A TLS warning on a line of its own: the spinner's line is cleared first (it redraws below).
      const connResult = await connectWithSslFallback(Client, adminConn, false, (message) => {
        if (spinnerEnabled) process.stdout.write("\r\x1b[2K");
        console.error(message);
      });
      client = connResult.client as Client;

      // Preflight: verify the connected user has sufficient permissions.
      // Defense in depth: an unexpected pre-flight failure (e.g. a raising
      // catalog function on an exotic setup) must not kill the whole checkup —
      // warn on stderr and continue. Missing *required* permissions still halt.
      spinner.update("Checking database permissions");
      try {
        const permCheck = await checkCurrentUserPermissions(client);
        const permMessages = formatPermissionCheckMessages(permCheck);

        for (const w of permMessages.warnings) {
          console.error(w);
        }

        if (permMessages.failed) {
          spinner.stop();
          for (const e of permMessages.errors) {
            console.error(e);
          }
          await jsonFailure(permMessages.errors.join("\n") || "insufficient database permissions");
          process.exitCode = 1;
          return;
        }
      } catch (permErr) {
        const msg = permErr instanceof Error ? permErr.message : String(permErr);
        console.error(
          `Warning: could not verify database permissions (${msg}); continuing with checkup. ` +
            `If checks fail, run 'postgresai prepare-db' or see 'postgresai checkup --help'.`
        );
      }

      // Generate reports
      let reports: Record<string, any>;
      // Checks whose generator threw (ALL mode only). The run continues with
      // the remaining checks; a non-empty list marks the run as PARTIAL:
      // completed reports are still written/uploaded, but the exit code is
      // non-zero so automation notices. A total failure (every check failed)
      // still throws out of generateAllReports and hard-fails the run.
      const failedChecks: Array<{ checkId: string; checkTitle: string; error: Error }> = [];
      if (checkId === "ALL") {
        reports = await generateAllReports(
          client,
          opts.nodeName,
          (p) => {
            spinner.update(`Running ${p.checkId}: ${p.checkTitle} (${p.index}/${p.total})`);
          },
          (failure) => {
            failedChecks.push(failure);
            console.error(
              `Warning: check ${failure.checkId} (${failure.checkTitle}) failed: ${failure.error.message} — continuing with remaining checks`
            );
          }
        );
      } else {
        const generator = REPORT_GENERATORS[checkId];
        if (!generator) {
          spinner.stop();
          // Check if it's a valid check ID from the dictionary (just not implemented in express mode)
          const dictEntry = getCheckupEntry(checkId);
          if (dictEntry) {
            console.error(`Check ${checkId} (${dictEntry.title}) is not yet available in express mode.`);
            console.error(`Express-mode checks: ${Object.keys(CHECK_INFO).join(", ")}`);
            await jsonFailure(`Check ${checkId} (${dictEntry.title}) is not yet available in express mode`);
          } else {
            console.error(`Unknown check ID: ${checkId}`);
            console.error(`See 'postgresai checkup --help' for available checks.`);
            await jsonFailure(`Unknown check ID: ${checkId}`);
          }
          process.exitCode = 1;
          return;
        }
        spinner.update(`Running ${checkId}: ${CHECK_INFO[checkId] || checkId}`);
        reports = { [checkId]: withCheckSummary(await generator(client, opts.nodeName)) };
      }

      // Upload to PostgresAI API (if configured)
      let uploadSummary: UploadSummary | undefined;
      if (uploadCfg) {
        const logUpload = (msg: string): void => {
          (shouldPrintJson ? console.error : console.log)(msg);
        };
        uploadSummary = await uploadCheckupReports(uploadCfg, reports, spinner, logUpload);
      }

      spinner.stop();

      // Write to files (if output path specified)
      if (outputPath) {
        writeReportFiles(reports, outputPath);
      }

      // Print upload summary
      if (uploadSummary) {
        printUploadSummary(uploadSummary, projectWasGenerated, shouldPrintJson, reports);
      }

      // Output JSON to stdout (unless --output is specified, in which case files are written instead)
      if (shouldPrintJson && !outputPath) {
        // Await the flush: a natural exit can drop a queued stdout tail (#355).
        try {
          reportsOnStdout = true;
          await writeStdout(JSON.stringify(reports, null, 2) + "\n");
        } catch (err) {
          // The reader closed early (`| head`): not an error for a CLI.
          if (isEpipe(err)) return;
          throw err;
        }
      }

      // If no output was produced, show summary
      const hadOutput = shouldPrintJson || outputPath || uploadSummary;
      if (!hadOutput) {
        const checkCount = Object.keys(reports).length;
        console.log(`Checkup completed: ${checkCount} check${checkCount > 1 ? 's' : ''}\n`);

        // Collect and filter summaries
        const summaries = [];
        let skippedCount = 0;

        for (const [checkId, report] of Object.entries(reports)) {
          const { status, message } = generateCheckSummary(checkId, report);
          const title = report.checkTitle || checkId;

          // Show if: warning/ok status, or info with concrete data (contains numbers or version info)
          const isSignificant = status !== 'info' || /\d/.test(message) || message.includes('PostgreSQL') || message.includes('Version');

          if (isSignificant) {
            summaries.push({ checkId, title, status, message });
          } else {
            skippedCount++;
          }
        }

        // Print significant checks
        for (const { checkId, title, message } of summaries) {
          console.log(`  ${checkId} (${title}): ${message}`);
        }

        // Show count of other checks
        if (skippedCount > 0) {
          console.log(`  ${skippedCount} other check${skippedCount > 1 ? 's' : ''} completed`);
        }

        console.log('\nFor details:');
        console.log('  --json          Output JSON');
        console.log('  --output <dir>  Save to directory');
      }

      // Partial failure: some checks failed but others completed (their
      // reports were written/uploaded above). Summarize what is missing and
      // exit non-zero so scripts and CI notice the run was incomplete.
      if (failedChecks.length > 0) {
        const ids = failedChecks.map((f) => f.checkId).join(", ");
        console.error(
          `Warning: ${failedChecks.length} of ${failedChecks.length + Object.keys(reports).length} checks failed (${ids}); results are partial`
        );
        process.exitCode = 1;
      }
    } catch (error) {
      if (error instanceof RpcError) {
        const lines = formatRpcErrorForDisplay(error);
        for (const line of lines) {
          console.error(line);
        }
        await jsonFailure(lines.join("\n"));
      } else {
        const message = error instanceof Error ? error.message : String(error);
        console.error(`Error: ${message}`);
        await jsonFailure(message);
      }
      process.exitCode = 1;
    } finally {
      // Always stop spinner to prevent interval leak (idempotent - safe to call multiple times)
      spinner.stop();
      if (client) {
        await client.end();
      }
    }
  });

/**
 * Stub function for not implemented commands
 */
const stub = (name: string) => async (): Promise<void> => {
  // Temporary stubs until Node parity is implemented
  console.error(`${name}: not implemented in Node CLI yet; use bash CLI for now`);
  process.exitCode = 2;
};

/**
 * Resolve project paths
 */
function resolvePaths(): PathResolution {
  const startDir = process.cwd();
  let currentDir = startDir;

  while (true) {
    const composeFile = path.resolve(currentDir, "docker-compose.yml");
    if (fs.existsSync(composeFile)) {
      const instancesFile = path.resolve(currentDir, "instances.yml");
      return { fs, path, projectDir: currentDir, composeFile, instancesFile };
    }

    const parentDir = path.dirname(currentDir);
    if (parentDir === currentDir) break;
    currentDir = parentDir;
  }

  throw new Error(
    `docker-compose.yml not found. Run monitoring commands from the PostgresAI project directory or one of its subdirectories (starting search from ${startDir}).`
  );
}

async function resolveOrInitPaths(): Promise<PathResolution> {
  let paths: PathResolution;
  try {
    paths = resolvePaths();
  } catch {
    return ensureDefaultMonitoringProject();
  }
  ensureHostMetricsDir(paths.projectDir);
  return paths;
}

// Created before any `docker compose up`, which would otherwise create the
// bind-mount source itself, owned by root. Best effort: every command resolves
// paths, and a read-only one must work in a directory it cannot write.
// addHostMetrics creates it for real (0700: it holds the ClickHouse API key).
function ensureHostMetricsDir(projectDir: string): void {
  try {
    fs.mkdirSync(path.join(projectDir, "host-metrics"), { recursive: true, mode: 0o700 });
  } catch {
    // ignored, see above
  }
}

/**
 * Check if Docker daemon is running
 */
function isDockerRunning(): boolean {
  try {
    // Note: timeout is supported by Bun but not in @types/bun
    const result = spawnSync("docker", ["info"], { stdio: "pipe", timeout: 5000, env: { ...process.env, PGAI_DB_URL: undefined } } as Parameters<typeof spawnSync>[2]);
    return result.status === 0;
  } catch {
    return false;
  }
}

/**
 * Get docker compose command.
 * Prefer "docker compose" (V2 plugin) over legacy "docker-compose" (V1 standalone)
 * because docker-compose V1 (<=1.29) is incompatible with modern Docker engines
 * (KeyError: 'ContainerConfig' on container recreation).
 */
function getComposeCmd(): string[] | null {
  const tryCmd = (cmd: string, args: string[]): boolean =>
    spawnSync(cmd, args, { stdio: "ignore", timeout: 5000, env: { ...process.env, PGAI_DB_URL: undefined } } as Parameters<typeof spawnSync>[2]).status === 0;
  if (tryCmd("docker", ["compose", "version"])) return ["docker", "compose"];
  if (tryCmd("docker-compose", ["version"])) return ["docker-compose"];
  return null;
}

/**
 * This install's containers, by compose service: found by the compose project
 * label, so another install on the same host (the old stack beside this one,
 * or a second project) is never seen. `all` lists stopped containers too.
 * Null when docker could not tell.
 */
function projectContainers(projectDir: string, all = false): Map<string, string> | null {
  try {
    const result = spawnSync("docker", projectPsArgs(projectName(projectDir), all), {
      stdio: "pipe", encoding: "utf8", timeout: 10000,
    } as Parameters<typeof spawnSync>[2]);
    return result.status === 0 ? parseProjectPs(String(result.stdout ?? "")) : null;
  } catch {
    return null;
  }
}

/**
 * Check if this install's monitoring services are running: this stack's, or
 * the old pgwatch + VictoriaMetrics stack's in the same compose project (an
 * install that has not been updated yet). `containers` are service names.
 */
function checkRunningContainers(projectDir: string): { running: boolean; containers: string[] } {
  const services = [...(projectContainers(projectDir)?.keys() ?? [])];
  return { running: services.length > 0, containers: services };
}

/** Grafana's host port: GRAFANA_PORT, read as compose reads it (the environment, else .env). */
function grafanaPort(projectDir: string): number {
  return hostPort(process.env.GRAFANA_PORT ?? readEnvValue(projectDir, "GRAFANA_PORT"), DEFAULT_GRAFANA_PORT);
}

/** Grafana's address on this host. */
function grafanaUrl(projectDir: string): string {
  return `http://localhost:${grafanaPort(projectDir)}`;
}

/** This install's pgai-mon: PGAI_MON_URL when set, else 127.0.0.1 and PGAI_MON_PORT (8765). */
function localPgaiMonUrl(projectDir: string): string {
  if (process.env.PGAI_MON_URL) return process.env.PGAI_MON_URL;
  const port = hostPort(process.env.PGAI_MON_PORT ?? readEnvValue(projectDir, "PGAI_MON_PORT"), DEFAULT_PGAI_MON_PORT);
  return port === DEFAULT_PGAI_MON_PORT ? PGAI_MON_URL : `http://127.0.0.1:${port}`;
}

/** Parsed result of v1.monitoring_instance_register. */
interface MonitoringRegistration {
  instanceId?: string;
  projectId?: number;
  projectName?: string;
  created?: boolean;
}

/**
 * Register the monitoring instance with the API.
 *
 * Two modes (issue platform-all#311):
 * - With `instanceId` (console-provisioned installs; passed via
 *   `--instance-id` / PGAI_INSTANCE_ID, wired from the provisioning flow
 *   through SI/ansible): the platform ADOPTS the existing provisioned
 *   instance instead of self-registering a duplicate under an auto-created
 *   "postgres-ai-monitoring" project. The returned project_name is what the
 *   reporter must upload to, so callers should await the result and persist
 *   it. One automatic retry, since a lost adoption splits the health matrix
 *   across two projects.
 * - Without it: legacy self-registration by project name.
 *
 * Never throws — registration is best-effort; returns null on failure.
 */
async function registerMonitoringInstance(
  apiKey: string,
  projectName: string | undefined,
  opts?: {
    apiBaseUrl?: string;
    debug?: boolean;
    instanceId?: string;
    retries?: number;
    retryDelayMs?: number;
    /** Bound on each attempt. Tests pass a small value, as with retryDelayMs. */
    timeoutMs?: number;
    orgScope?: OrgScope;
  }
): Promise<MonitoringRegistration | null> {
  const { apiBaseUrl } = resolveBaseUrls(opts);
  const url = `${apiBaseUrl}/rpc/monitoring_instance_register`;
  const debug = opts?.debug;
  const instanceId = opts?.instanceId;
  const retries = opts?.retries ?? (instanceId ? 1 : 0);
  // Brief backoff before a retry so a transient 5xx / connection blip gets a
  // moment to recover; skipped before the first attempt. Tests pass 0.
  const retryDelayMs = opts?.retryDelayMs ?? 400;

  // Omit project_name entirely when empty: the adopt path (instance_id present)
  // relies on the platform returning the real project, and a nameless legacy
  // self-registration is rejected by v1.monitoring_instance_register (PT400).
  const hasProjectName = !!(projectName && projectName.trim());

  if (debug) {
    console.error(`\nDebug: Registering monitoring instance...`);
    console.error(`Debug: POST ${url}`);
    console.error(
      `Debug: ${hasProjectName ? `project_name=${projectName}` : "project_name=(omitted)"}${instanceId ? ` instance_id=${instanceId}` : ""}`
    );
  }

  const requestBody: Record<string, string> = {
    api_token: apiKey,
  };
  if (hasProjectName) {
    requestBody.project_name = projectName as string;
  }
  if (instanceId) {
    requestBody.instance_id = instanceId;
  }

  for (let attempt = 0; attempt <= retries; attempt++) {
    if (attempt > 0 && retryDelayMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, retryDelayMs));
    }
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          // monitoring_instance_register calls api_token_check, which under a
          // global token resolves the org from these headers -- the token in
          // the body carries none.
          ...orgScopeHeaders(opts?.orgScope),
        },
        body: JSON.stringify(requestBody),
        // Bounded, because this is now awaited: a platform that accepts the
        // connection and never answers would otherwise block local-install
        // forever, after the services are already up. An AbortError lands in
        // the catch below and is treated like any other failure -- best-effort.
        // The shared helper rather than a second mechanism: it already floors
        // and caps the value, and lib/joe.ts and lib/dblab.ts use it.
        signal: requestTimeoutSignal(opts?.timeoutMs).signal,
      });
      const body = await res.text().catch(() => "");
      if (!res.ok) {
        if (debug) {
          console.error(`Debug: Monitoring registration failed: HTTP ${res.status}`);
          console.error(`Debug: Response: ${body}`);
        }
        // Retry only transient 5xx; a 4xx is deterministic (bad instance_id,
        // conflict, auth) and would just fail again.
        if (res.status < 500) {
          return null;
        }
        continue;
      }
      if (debug) {
        console.error(`Debug: Monitoring registration response: ${body}`);
      }
      try {
        const parsed = JSON.parse(body) as {
          instance_id?: unknown;
          project_id?: unknown;
          project_name?: unknown;
          created?: unknown;
        };
        // Runtime-check each field: the `as` cast above is compile-time only,
        // and a spoofed/older platform could return mistyped values. In
        // particular `project_id` must be a real number before we trust it
        // over the (string) project_name in the persistence decision below.
        return {
          instanceId: typeof parsed.instance_id === "string" ? parsed.instance_id : undefined,
          projectId: typeof parsed.project_id === "number" ? parsed.project_id : undefined,
          projectName: typeof parsed.project_name === "string" ? parsed.project_name : undefined,
          created: typeof parsed.created === "boolean" ? parsed.created : undefined,
        };
      } catch {
        return {};
      }
    } catch (err) {
      if (debug) {
        console.error(`Debug: Monitoring registration error: ${(err as Error).message}`);
      }
    }
  }
  return null;
}

const INSTANCE_ID_RE = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/;

/**
 * Decide what to persist as `.pgwatch-config`'s `instance_id`, or `null` when
 * there is nothing usable.
 *
 * This is the only place the id is written where the instance-jobs container
 * can read it: that container bind-mounts `.pgwatch-config` and idles until the
 * id is there. Before this, a SELF-REGISTRATION discarded the id the platform
 * returned, and only an install given `--instance-id` ever persisted one — so
 * the ordinary path for an instance that was not provisioned through the
 * console left the container with no identity, permanently.
 *
 * - The platform's returned id wins. It is authoritative: on adoption it is
 *   the row we adopted, and on self-registration it is the row just created,
 *   which the caller could not have known.
 * - Falls back to the id this run asked to adopt, for a platform that accepts
 *   the adoption without echoing it back.
 * - Must look like a uuid. The value is written verbatim into a `key=value`
 *   file, so anything carrying `\r`, `\n` or `=` could inject further config
 *   keys (CWE-93/74) — the same reason PROJECT_NAME_RE exists below. Over a
 *   trusted first-party endpoint this should never fire.
 */
function instanceIdToPersist(
  reg: MonitoringRegistration | null,
  requestedId?: string,
): string | null {
  for (const candidate of [reg?.instanceId, requestedId]) {
    const value = candidate?.trim();
    if (value && INSTANCE_ID_RE.test(value)) return value;
  }
  return null;
}

/**
 * Classify how `mon local-install` should register the monitoring instance,
 * given the raw `--project` value and the resolved instance id.
 *
 * - With an instance id: ADOPT the provisioned instance. No project name is
 *   required (the platform returns the real project); a provided name is
 *   normalized and carried through for messaging/fallback.
 * - No instance id and no project name: ERROR. The hardcoded
 *   "postgres-ai-monitoring" default was removed, and a nameless legacy
 *   self-registration is rejected by v1.monitoring_instance_register (PT400).
 * - No instance id but a project name: legacy SELF-REGISTER.
 *
 * Pure (no I/O) so the decision is unit-testable independently of the large
 * install command. `projectName` is the trimmed value, or undefined when empty.
 */
type MonRegistrationPlan =
  | { kind: "adopt"; projectName: string | undefined }
  | { kind: "self-register"; projectName: string }
  | { kind: "error-missing-project"; projectName: undefined };

function planMonitoringRegistration(args: {
  project?: string;
  instanceId?: string;
}): MonRegistrationPlan {
  const projectName = args.project?.trim() || undefined;
  if (args.instanceId) {
    return { kind: "adopt", projectName };
  }
  if (!projectName) {
    return { kind: "error-missing-project", projectName: undefined };
  }
  return { kind: "self-register", projectName };
}

/**
 * Decide what to persist as `.pgwatch-config`'s `project_name` from an
 * adoption response, or `null` if the response carries no usable project.
 *
 * Pure (no I/O) so the branch logic is unit-testable.
 *
 * - Prefers the numeric `project_id`: `checkup_report_create` resolves
 *   "project" as id-or-name, and the id survives project renames (a name
 *   match would miss after a rename and silently re-create the old name as a
 *   fresh project). `project_id === 0` is still a valid id and is honored.
 * - Falls back to `project_name`, but only when it's a safe single-line token.
 *   The value is server-supplied and written verbatim into a `key=value`
 *   config file; a name containing `\r`, `\n`, or `=` could inject extra
 *   config keys (config-file injection, CWE-93/74). Reject those rather than
 *   risk it — over a trusted first-party endpoint this should never fire.
 */
const PROJECT_NAME_RE = /^[A-Za-z0-9._-]+$/;
function resolveAdoptedProject(reg: MonitoringRegistration | null): string | null {
  if (!reg) return null;
  if (typeof reg.projectId === "number" && Number.isFinite(reg.projectId)) {
    return String(reg.projectId);
  }
  if (typeof reg.projectName === "string" && PROJECT_NAME_RE.test(reg.projectName)) {
    return reg.projectName;
  }
  return null;
}

/**
 * Update .pgwatch-config file with key=value pairs.
 * Preserves existing values not being updated.
 */
export function updatePgwatchConfig(configPath: string, updates: Record<string, string>): void {
  let lines: string[] = [];

  // Read existing config if it exists
  if (fs.existsSync(configPath)) {
    const stats = fs.statSync(configPath);
    // Refuse anything that is not a regular file, rather than only skipping the
    // READ of one. The old `!isDirectory()` guard let a FIFO through and
    // readFileSync blocked forever; narrowing it to isFile() alone would only
    // have moved the hang to the write, which blocks on a FIFO just the same
    // (verified).
    //
    // Every caller IN THIS FILE catches: persistInstanceId (warns, so the
    // install finishes) and applyProjectName / applyApiKey (report and stop,
    // both before `docker compose up`). The old code threw EISDIR here for a
    // directory anyway, and hung forever for a FIFO. See #366.
    if (!stats.isFile()) {
      throw new Error(
        `${configPath} exists but is not a regular file; refusing to write through it`
      );
    }
    {
      // Strip every leading BOM before matching. A BOM'd first line fails
      // `startsWith(key + "=")`, so a rewrite APPENDS a duplicate instead of
      // replacing it.
      //
      // At exactly ONE BOM that duplicate splits the readers -- the Go loader
      // strips one BOM and takes the first (stale) line, while the reporter's
      // anchored grep skips the BOM'd line and takes the new one: a silent,
      // permanent PT401 backoff on a rotated token. At two or more, both
      // readers skip the BOM'd line and agree, so there is no split; the stale
      // duplicate is merely invisible. Stripping all of them is what lets the
      // rewrite match, so the dedupe filter below can drop the stale line and
      // the file comes back normalised.
      const content = fs.readFileSync(configPath, "utf8").replace(/^\uFEFF+/, "");
      lines = content.split(/\r?\n/).filter(l => l.trim() !== "");
    }
  }

  // Update or add each key
  for (const [key, value] of Object.entries(updates)) {
    const existingIndex = lines.findIndex(l => l.startsWith(key + "="));
    if (existingIndex >= 0) {
      lines[existingIndex] = `${key}=${value}`;
      // Drop any later duplicate of the same key. Leaving it made the readers
      // disagree: the reporter greps `| head -n 1` and would use the line we
      // just rewrote, while a shell-convention last-wins reader would use the
      // stale one below it -- so the reporter uploaded fine while instance-jobs
      // polled with an old token. Appending a key is a documented step, so the
      // duplicate can be there in a file this function did not create.
      lines = lines.filter((l, i) => i === existingIndex || !l.startsWith(key + "="));
    } else {
      lines.push(`${key}=${value}`);
    }
  }

  fs.writeFileSync(configPath, lines.join("\n") + "\n", { encoding: "utf8", mode: 0o600 });
  // `mode` only applies on creation, and this file holds api_key -- readConfig()
  // parses it back out. Best-effort, like writeConfig: never fail a write that
  // already succeeded.
  try {
    fs.chmodSync(configPath, 0o600);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(`Warning: could not restrict permissions on ${configPath}: ${message}`);
  }
}

/**
 * Record the API key and base in `.pgwatch-config`, where the reporter reads them.
 * False when it could not be written, having already said why. See #366.
 */
function applyApiKey(projectDir: string, apiKey: string, opts?: CliOptions): boolean {
  const configPath = path.resolve(projectDir, ".pgwatch-config");
  try {
    // Keep reporter compatibility (docker-compose mounts .pgwatch-config)
    updatePgwatchConfig(configPath, { api_key: apiKey, api_url: resolveBaseUrls(opts).apiBaseUrl });
  } catch (err) {
    console.error(`✗ ${err instanceof Error ? err.message : String(err)}`);
    return false;
  }
  console.log("✓ API key saved\n");
  return true;
}

interface SqlOptions extends OrgOptions {
  local?: boolean;
  instance?: string;
  project?: string;
  timeout?: string;
  json?: boolean;
}

/** "90s", "4m", "1h10m" — for telling a human how long they are waiting. */
function formatSeconds(total: number): string {
  const s = Math.max(0, Math.round(total));
  if (s < 90) return `${s}s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  const rem = m % 60;
  return rem ? `${h}h${rem}m` : `${h}h`;
}

/**
 * Seconds from a duration like `60s`, `5m`, `1h`, or a bare number of seconds.
 * Null when it is not one, so the caller can say which flag was wrong.
 */
function parseDurationSeconds(v: string): number | null {
  const m = /^(\d+)(s|m|h)?$/.exec(v.trim());
  if (!m) return null;
  const n = parseInt(m[1], 10);
  if (!Number.isFinite(n)) return null;
  return n * (m[2] === "h" ? 3600 : m[2] === "m" ? 60 : 1);
}

/**
 * The instance id this box was registered as, from `.pgwatch-config`.
 *
 * Makes `pgai mon sql` work with no flags when run on a monitoring box, which is
 * where it is most useful. Returns null off-box rather than guessing.
 */
function readInstanceIdFromProject(): string | null {
  try {
    const { projectDir } = resolvePaths();
    const configPath = path.resolve(projectDir, ".pgwatch-config");
    if (!fs.existsSync(configPath)) return null;
    const line = fs
      .readFileSync(configPath, "utf8")
      .replace(/^\uFEFF+/, "")
      .split(/\r?\n/)
      .find((l) => l.startsWith("instance_id="));
    const value = line?.slice("instance_id=".length).trim();
    return value && INSTANCE_ID_RE.test(value) ? value : null;
  } catch {
    return null;
  }
}

/**
 * Record `--project` in `.pgwatch-config`, where the reporter reads it.
 *
 * False when it could not be written, having already said why; the caller
 * stops, since this runs before anything is started. Extracted so a test can
 * drive it -- inline in the action it was only reachable by grepping the
 * source. See #366.
 */
function applyProjectName(projectDir: string, project: string): boolean {
  const configPath = path.resolve(projectDir, ".pgwatch-config");
  try {
    updatePgwatchConfig(configPath, { project_name: project });
  } catch (err) {
    console.error(`✗ ${err instanceof Error ? err.message : String(err)}`);
    return false;
  }
  console.log(`Using project name: ${project}\n`);
  return true;
}

/**
 * Write the monitoring instance id where the instance-jobs container reads it.
 *
 * `.pgwatch-config` rather than `.env`, for three reasons: it is the file that
 * container already bind-mounts read-only, its loader re-reads it on every tick
 * so an id written after `docker compose up` is picked up without a restart,
 * and `.env` is rebuilt from an allowlist on every re-install while this file
 * is merged key by key.
 *
 * Silent when there is nothing usable to write -- reporting that is the
 * caller's job, because only the caller knows whether a missing id is fatal.
 *
 * Best-effort, like the rest of the post-`up` steps: the services are already
 * running by the time this is reached, so a config the process cannot write
 * (EACCES, or a `.pgwatch-config` Docker created as a directory) must not take
 * the install down with an unhandled rejection. Returns whether the id landed.
 */
function persistInstanceId(
  projectDir: string,
  reg: MonitoringRegistration | null,
  requestedId: string | undefined,
  alsoWrite: Record<string, string> = {},
): boolean {
  const instanceId = instanceIdToPersist(reg, requestedId);
  const updates = { ...alsoWrite, ...(instanceId ? { instance_id: instanceId } : {}) };
  if (Object.keys(updates).length === 0) return false;
  const configPath = path.resolve(projectDir, ".pgwatch-config");
  try {
    updatePgwatchConfig(configPath, updates);
    return instanceId != null;
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(`Warning: could not record the monitoring instance id in ${configPath}: ${message}`);
    return false;
  }
}

/**
 * Adopt a console-provisioned monitoring instance, persist what came back, and
 * report which of those happened.
 *
 * Extracted for the same reason as its self-registration sibling: while this
 * lived inline, the only possible coverage was grepping the source for the
 * calls, and a mutation that left the calls in place but unreachable (`if (0)`)
 * went green. A structural assertion cannot see dead code; this can.
 *
 * The id and the adopted project go out in ONE write. Two calls meant two
 * read-modify-write+chmod cycles and, worse, the second was unguarded: an
 * unwritable config threw straight past the first call's catch and took the
 * install down with an unhandled rejection after the services were already up.
 */
async function adoptAndPersist(
  projectDir: string,
  apiKey: string,
  projectName: string | undefined,
  instanceId: string,
  opts: { apiBaseUrl?: string; debug?: boolean; orgScope?: OrgScope },
  register: typeof registerMonitoringInstance = registerMonitoringInstance,
): Promise<MonitoringRegistration | null> {
  const reg = await register(apiKey, projectName, {
    orgScope: opts.orgScope,
    apiBaseUrl: opts.apiBaseUrl,
    debug: opts.debug,
    instanceId,
  });
  const adoptedProject = resolveAdoptedProject(reg);
  const persisted = persistInstanceId(projectDir, reg, instanceId, {
    // Point the reporter at the adopted instance's project so checkup uploads
    // land next to the rest of this instance's health data.
    ...(adoptedProject != null ? { project_name: adoptedProject } : {}),
  });
  if (!persisted) {
    console.error(
      `⚠ Adopted instance ${instanceId} but could not record it in .pgwatch-config — ` +
        `instance jobs will idle until that file is writable and local-install is re-run\n`
    );
  }

  if (adoptedProject != null) {
    // `created` distinguishes a fresh self-registration from adopting an
    // existing provisioned row; with an instance_id we expect adoption.
    const verb = reg?.created ? "Registered" : "Adopted";
    console.log(`✓ ${verb} monitoring instance (project: ${adoptedProject})\n`);
  } else if (reg) {
    // Request succeeded but carried no usable project field — don't claim
    // adoption, but don't report a hard failure either (no re-run needed).
    console.error(
      `⚠ Adopted provisioned instance ${instanceId} but the platform returned no project` +
        (projectName
          ? ` — reports will use project '${projectName}'`
          : ` — reports will have no project until 'postgresai mon local-install' is re-run with --project <name>`)
    );
  } else {
    console.error(
      `⚠ Could not adopt provisioned instance ${instanceId}` +
        (projectName
          ? ` — reports will use project '${projectName}' until 'postgresai mon local-install' is re-run`
          : ` — reports will have no project until 'postgresai mon local-install' is re-run with --project <name>`)
    );
  }
  return reg;
}

/**
 * Self-register this monitoring instance, persist the id the platform mints,
 * and say which of those happened.
 *
 * Extracted from the local-install action so the step that carried the bug can
 * be driven directly by a test: the defect was never in the helpers, it was
 * that this sequence did not run, and a 600-line command action gave the tests
 * nothing to hold onto. `register` is injectable for that reason.
 *
 * The reporting is not decoration. Registration is best-effort and returns
 * `null` on failure, so without it a self-registering box printed a clean
 * "Local install completed!" over a container that would idle forever.
 */
async function selfRegisterAndPersist(
  projectDir: string,
  apiKey: string,
  // `string | undefined` to match registerMonitoringInstance: a nameless
  // self-registration is rejected on the branch above, but the type does not
  // know that, and inventing a non-null assertion here would hide it if that
  // guard were ever removed.
  projectName: string | undefined,
  opts: { apiBaseUrl?: string; debug?: boolean; orgScope?: OrgScope },
  register: typeof registerMonitoringInstance = registerMonitoringInstance,
): Promise<MonitoringRegistration | null> {
  const reg = await register(apiKey, projectName, {
    apiBaseUrl: opts.apiBaseUrl,
    debug: opts.debug,
    orgScope: opts.orgScope,
  });
  const persisted = persistInstanceId(projectDir, reg, undefined);
  if (persisted) {
    console.log(`✓ Registered monitoring instance (project: ${projectName})\n`);
    return reg;
  }

  // The remediation differs by case, so do not collapse them. When the id was
  // minted and only the write failed, re-running with --project would register
  // a SECOND instance and split the health matrix across two rows for one box;
  // --instance-id takes the adopt branch instead, which is safe to repeat.
  const minted = reg?.instanceId?.trim();
  if (minted) {
    console.error(
      `⚠ Registered monitoring instance ${minted} but could not record it in .pgwatch-config — ` +
        `instance jobs will idle. Add 'instance_id=${minted}' to that file, or re-run with ` +
        `--instance-id ${minted} (which adopts it rather than registering a second one)\n`
    );
  } else {
    const reRun = projectName
      ? `'postgresai mon local-install --project ${projectName}'`
      : "'postgresai mon local-install --project <name>'";
    console.error(
      `⚠ Could not register this monitoring instance — instance jobs will idle until ` +
        `${reRun} is re-run\n`
    );
  }
  // The provisioning flow drives local-install and reads the exit status, not
  // the console: exiting 0 here reported a working box that has no identity.
  // The nameless-self-registration branch already exits 1 for the same reason.
  process.exitCode = 1;
  return reg;
}

/**
 * Make a target change take effect. pgai-mon watches instances.yml and reloads
 * it by itself, so nothing is regenerated and no collector is restarted.
 *
 * The reporter runs once a day after its first run. A restart runs it again
 * after its initial delay and readiness wait, so a new target gets its first
 * report then, not the next day. Not on remove: discovery sees a removed node
 * for 3 h more, so a run then would report it again. Only a RUNNING reporter
 * is restarted: `compose restart` would start it on a stopped stack.
 */
async function applyMonitoringTargetsConfig(projectDir: string, restartReporter = false): Promise<void> {
  console.log("✓ Saved; pgai-mon reloads instances.yml by itself");
  if (!restartReporter) return;
  if ((await composeServiceRunning(projectDir, "postgres-reports")) !== true) return;
  if ((await runCompose(["restart", "postgres-reports"])) !== 0) {
    console.error("⚠ Could not restart postgres-reports; the target's first report comes with its next daily run");
  }
}

/** The Grafana admin password saved in .pgwatch-config, or "" when there is none. */
function savedGrafanaPassword(projectDir: string): string {
  const cfgPath = path.resolve(projectDir, ".pgwatch-config");
  try {
    if (!fs.statSync(cfgPath).isFile()) return "";
    const match = fs.readFileSync(cfgPath, "utf8").match(/^grafana_password=([^\r\n]+)/m);
    return match ? match[1].trim() : "";
  } catch (err) {
    if (process.env.DEBUG && (err as NodeJS.ErrnoException)?.code !== "ENOENT") {
      console.warn(`Warning: Could not read Grafana password from config: ${err instanceof Error ? err.message : String(err)}`);
    }
    return "";
  }
}

/** Compose subcommands that create containers, and so use the values they interpolate. */
const COMPOSE_CREATING_COMMANDS = ["up", "run", "create"];

/**
 * The environment of every `docker compose` call on the stack's compose file.
 *
 * The file requires GF_SECURITY_ADMIN_PASSWORD (`${...:?}`) and compose
 * interpolates it for every subcommand, `ps` and `down` included, so a call
 * without it fails before doing anything. The password lives in
 * .pgwatch-config, not in .env: it is put in the environment here, from
 * `grafanaPassword` when given, else from that file.
 *
 * With no password anywhere, subcommands that create nothing (`ps`, `logs`,
 * `stop`, `down`, ...) get a placeholder: they use no value, and a stack must
 * stay inspectable and stoppable. `up` gets none and fails with compose's own
 * message rather than start Grafana with a known password.
 *
 * `extraEnv` is applied last: compose reads its own variables
 * (COMPOSE_PROFILES, ...) from the environment in preference to `.env`, which
 * is how a caller addresses a service whose profile is not listed in the file.
 */
function composeEnv(
  projectDir: string,
  args: string[],
  grafanaPassword?: string,
  extraEnv?: Record<string, string>,
): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...process.env };
  const password = grafanaPassword || savedGrafanaPassword(projectDir);
  if (password) {
    env.GF_SECURITY_ADMIN_PASSWORD = password;
  } else if (
    !env.GF_SECURITY_ADMIN_PASSWORD &&
    !readEnvValue(projectDir, "GF_SECURITY_ADMIN_PASSWORD") &&
    !COMPOSE_CREATING_COMMANDS.includes(args[0] ?? "")
  ) {
    env.GF_SECURITY_ADMIN_PASSWORD = "unused";
  }
  if (extraEnv) Object.assign(env, extraEnv);
  return env;
}

/**
 * Generate and save the Grafana password when compose has none to interpolate
 * (an install made before the compose file required one, or a directory this
 * CLI has just bootstrapped). Quiet when one is already set.
 */
async function ensureComposeGrafanaPassword(projectDir: string): Promise<void> {
  if (savedGrafanaPassword(projectDir)) return;
  if (process.env.GF_SECURITY_ADMIN_PASSWORD || readEnvValue(projectDir, "GF_SECURITY_ADMIN_PASSWORD")) return;
  await ensureGrafanaPassword(path.resolve(projectDir, ".pgwatch-config"));
}

/**
 * Run docker compose command
 */
async function runCompose(
  args: string[],
  grafanaPassword?: string,
  extraEnv?: Record<string, string>,
): Promise<number> {
  let composeFile: string;
  let projectDir: string;
  try {
    ({ composeFile, projectDir } = await resolveOrInitPaths());
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    console.error(message);
    process.exitCode = 1;
    return 1;
  }

  // Check if Docker daemon is running
  if (!isDockerRunning()) {
    console.error("Docker is not running. Please start Docker and try again");
    process.exitCode = 1;
    return 1;
  }

  const cmd = getComposeCmd();
  if (!cmd) {
    console.error("docker compose not found (need docker-compose or docker compose)");
    process.exitCode = 1;
    return 1;
  }

  const env = composeEnv(projectDir, args, grafanaPassword, extraEnv);

  return new Promise<number>((resolve) => {
    const child = spawn(cmd[0], [...cmd.slice(1), "-f", composeFile, ...args], {
      stdio: "inherit",
      env: env,
      cwd: projectDir
    });
    let stopped = false;
    const watch = args[0] === "up" && args.includes("-d")
      ? watchRestartLoops(projectDir, () => {
          stopped = true;
          child.kill("SIGTERM");
        })
      : null;
    // A signal leaves code null: that is a failure, not success. Compose
    // stopped by the watcher exits 130, the code of a run the user cancelled:
    // this run failed.
    child.on("close", (code) => {
      if (watch) clearInterval(watch);
      resolve(stopped ? 1 : (code ?? 1));
    });
  });
}

/** Services the last `up -d` stopped waiting for, with why: read by reportFailedServices. */
const restartLoopReasons = new Map<string, string>();

/**
 * While `up -d` runs: compose waits for health without end on a container
 * in a restart loop, because each restart sets its health back to
 * "starting". Poll restart counts every 5 s and call `stop` once a
 * container restarted RESTART_LOOP_LIMIT times since this `up` began.
 * Killing compose leaves the containers as they are.
 */
function watchRestartLoops(projectDir: string, stop: () => void): ReturnType<typeof setInterval> {
  restartLoopReasons.clear();
  const started = Date.now();
  let baseline: Record<string, number> | null = null;
  const timer = setInterval(() => {
    try {
      const ps = composeCapture(projectDir, ["ps", "-a", "--format", "json"]);
      if (!ps || ps.status !== 0) return;
      const containers = parseComposePs(ps.stdout).filter((e) => e.ID);
      if (containers.length === 0) return;
      const r = spawnSync("docker", ["inspect", "-f", "{{.Id}} {{.RestartCount}}", ...containers.map((c) => c.ID as string)], {
        stdio: "pipe", encoding: "utf8", timeout: 10000,
      } as Parameters<typeof spawnSync>[2]);
      // Some ids may be gone (exit non-zero): use the lines that came back.
      const counts = new Map<string, number>();
      for (const line of String(r.stdout ?? "").split("\n")) {
        const [id, n] = line.trim().split(" ");
        if (id && /^\d+$/.test(n ?? "")) counts.set(id, Number(n));
      }
      const now = containers.flatMap((c) => {
        const id = [...counts.keys()].find((full) => full.startsWith(c.ID as string));
        return id ? [{ id, service: c.Service, restarts: counts.get(id) as number }] : [];
      });
      if (baseline === null) {
        baseline = Object.fromEntries(now.map((c) => [c.id, c.restarts]));
        return;
      }
      const loops = restartLoops(baseline, now);
      if (loops.length === 0) return;
      const seconds = Math.round((Date.now() - started) / 1000);
      for (const l of loops) restartLoopReasons.set(l.service, `keeps restarting (${l.restarts} restarts in ${seconds} s)`);
      clearInterval(timer);
      stop();
    } catch {
      // A poll that fails must never fail the install: skip it.
    }
  }, 5000);
  return timer;
}

/** The project's docker-compose.yml as text, or null when it cannot be read. */
function readComposeText(projectDir: string): string | null {
  try {
    return fs.readFileSync(path.resolve(projectDir, "docker-compose.yml"), "utf8");
  } catch {
    return null;
  }
}

/** A first query over the collected metrics, as shown after an install. */
const FIRST_QUERY_HINT =
  'postgresai mon sql --local "select metric, count(*) from series group by 1 order by 2 desc limit 10"';

/** The old stack's volumes that exist in this project (all of them when docker cannot tell). */
/** The install's compose project name, read as compose reads it. */
function projectName(projectDir: string): string {
  return composeProjectName(
    path.basename(projectDir),
    process.env.COMPOSE_PROJECT_NAME ?? readEnvValue(projectDir, "COMPOSE_PROJECT_NAME"),
  );
}

async function existingOldStackVolumes(projectDir: string): Promise<string[]> {
  const candidates = oldStackVolumeNames(projectName(projectDir));
  try {
    const { stdout } = await execFilePromise("docker", ["volume", "ls", "-q"]);
    const present = new Set(stdout.split(/\s+/).filter(Boolean));
    return candidates.filter((v) => present.has(v));
  } catch {
    return candidates;
  }
}

/**
 * Switch an install whose compose file was the old stack's to pgai-mon, once
 * the new compose file is in place. `oldCompose` is the old file's text; its
 * containers are removed (removeOldStackContainers), their volumes stay. The
 * new stack is started only when the old one
 * was running: `mon stop && mon update` leaves a stopped box stopped. Prints
 * what happened and how to remove the old volumes. False when a step failed.
 */
async function switchFromOldStack(
  projectDir: string,
  oldCompose: string,
  oldRunning: boolean | null,
  oldTag: string | null,
): Promise<boolean> {
  if (!(await removeOldStackContainers(projectDir, oldCompose))) return false;

  let ok = true;
  if (oldRunning === true) {
    console.log("\nStarting pgai-mon and the rest of the stack...");
    if ((await runCompose(["up", "-d", "--remove-orphans"])) !== 0) {
      console.error("✗ The new stack did not start. See the error above, then run 'postgresai mon start'.");
      // The old containers are gone by now, so say how to get them back.
      console.error("  To go back to the old stack instead (its volumes are untouched):");
      for (const step of wayBackSteps(projectDir, oldCompose, oldTag)) console.error(`    ${step}`);
      ok = false;
    }
  } else {
    console.log(oldRunning === false
      ? "\n(the old stack was not running, so the new one was not started: 'postgresai mon start' starts it)"
      : "\n(could not tell whether the old stack was running, so the new one was not started: run 'postgresai mon start')");
  }
  console.log(`\n${stackSwitchNotice(await existingOldStackVolumes(projectDir))}`);
  if (ok) console.log(wayBackNotice(projectDir, oldCompose, oldTag));
  const bindNotice = switchedGrafanaBindNotice(projectDir);
  if (bindNotice) console.log(bindNotice);
  const store = storeNotice(effectiveStore(process.env, (k) => readEnvValue(projectDir, k)));
  if (store) console.log(store);
  return ok;
}

/**
 * The commands that bring the old stack back. `envBackup` is the copy of the
 * old .env, when this run rewrote the file (`mon local-install` drops the old
 * stack's keys, which the old compose file requires).
 */
function wayBackSteps(projectDir: string, oldCompose: string, oldTag: string | null, envBackup: string | null = null): string[] {
  const envFile = path.resolve(projectDir, ".env");
  return [
    "postgresai mon stop",
    // The volume holds the new stack's Grafana provisioning. The old stack's
    // config-init adds its files and removes none, and Grafana refuses two
    // default datasources: it would restart forever.
    `docker volume rm ${projectName(projectDir)}_postgres_ai_configs   # the old stack fills it again`,
    `cp ${oldComposeBackup(projectDir, oldCompose)} ${path.resolve(projectDir, "docker-compose.yml")}`,
    envBackup ? `cp ${envBackup} ${envFile}` : `set PGAI_TAG=${oldTag ?? "<the old version>"} in ${envFile}`,
    `cd ${projectDir} && docker compose up -d`,
  ];
}

/** What a finished switch prints about the way back to the old stack. */
function wayBackNotice(projectDir: string, oldCompose: string, oldTag: string | null, envBackup: string | null = null): string {
  return [
    "To go back to the old stack (while its volumes exist):",
    ...wayBackSteps(projectDir, oldCompose, oldTag, envBackup).map((step) => `  ${step}`),
  ].join("\n");
}

/**
 * Keeps the old stack's .env beside the compose backup, before `mon
 * local-install` rewrites the file. The first copy stays: a re-run after a
 * failed switch reads a .env that is rewritten already.
 */
function backupOldStackEnv(projectDir: string, oldEnv: string, oldTag: string | null): string {
  const backup = path.resolve(projectDir, `.env.bak-${oldTag ?? "old-stack"}`);
  try {
    fs.writeFileSync(backup, oldEnv, { encoding: "utf8", mode: 0o600, flag: "wx" });
  } catch {
    // it exists already, or the directory is read-only: the path is what the operator looks for
  }
  return backup;
}

/**
 * grafanaBindNotice for this install, read as compose reads it (the
 * environment, else .env); null when Grafana is left out of the stack.
 */
function switchedGrafanaBindNotice(projectDir: string): string | null {
  if (!grafanaEnabled(process.env[GRAFANA_SCALE_KEY] ?? readEnvValue(projectDir, GRAFANA_SCALE_KEY))) return null;
  return grafanaBindNotice(process.env.GRAFANA_BIND_HOST ?? readEnvValue(projectDir, "GRAFANA_BIND_HOST"), grafanaPort(projectDir));
}

/**
 * The file that holds the old stack's compose text: the backup the refresh
 * made (docker-compose.yml.bak-<tag>-<hash>), or one written now when there is
 * none (a git checkout, where `git pull` replaced the file).
 */
function oldComposeBackup(projectDir: string, oldCompose: string): string {
  const hash = crypto.createHash("sha256").update(oldCompose).digest("hex").slice(0, 8);
  try {
    const found = fs.readdirSync(projectDir).find((f) => f.startsWith("docker-compose.yml.bak-") && f.endsWith(`-${hash}`));
    if (found) return path.resolve(projectDir, found);
  } catch {
    // unreadable directory: fall through and write one
  }
  const backup = path.resolve(projectDir, `docker-compose.yml.bak-old-stack-${hash}`);
  try {
    fs.writeFileSync(backup, oldCompose, { encoding: "utf8", mode: 0o600 });
  } catch {
    // the path is still what the operator needs to look for
  }
  return backup;
}

/**
 * Remove the old stack's containers through its own compose text (`down`
 * without `-v`, every old profile active), so nothing depends on the new file
 * naming the project the same way, and their volumes stay. False, having said
 * why, when that failed.
 */
async function removeOldStackContainers(projectDir: string, oldCompose: string): Promise<boolean> {
  const cmd = getComposeCmd();
  if (!cmd) {
    console.error("✗ docker compose not found: the old stack's containers were not removed");
    return false;
  }
  console.log("\nRemoving the old stack's containers (pgwatch, VictoriaMetrics; their volumes are kept)...");
  // In the project directory, so compose names the project as it did when the
  // old stack ran, and reads the same .env.
  const oldFile = path.resolve(projectDir, `.docker-compose.old-stack.${process.pid}.yml`);
  fs.writeFileSync(oldFile, oldCompose, { encoding: "utf8", mode: 0o600 });
  let downCode: number;
  try {
    const down = spawnSync(cmd[0], [...cmd.slice(1), "-f", oldFile, "down", "--remove-orphans"], {
      cwd: projectDir,
      // The old file declares Grafana's VM_AUTH_* as required, and `down`
      // interpolates it too; `mon local-install` has dropped them from .env
      // by now. `down` uses no value, so any will do.
      env: composeEnv(projectDir, ["down"], undefined, {
        COMPOSE_PROFILES: OLD_STACK_PROFILES.join(","),
        VM_AUTH_USERNAME: "unused",
        VM_AUTH_PASSWORD: "unused",
      }),
      stdio: "inherit",
    });
    downCode = down.status ?? 1;
  } finally {
    fs.rmSync(oldFile, { force: true });
  }
  if (downCode !== 0) {
    console.error("✗ Could not remove the old stack's containers. Remove them, then start the stack:");
    console.error(`  cd ${projectDir}`);
    console.error(
      `  COMPOSE_PROFILES=${OLD_STACK_PROFILES.join(",")} VM_AUTH_USERNAME=unused VM_AUTH_PASSWORD=unused ` +
        `docker compose -f ${oldComposeBackup(projectDir, oldCompose)} down --remove-orphans`,
    );
    console.error("  postgresai mon start");
    return false;
  }
  return true;
}

/**
 * Refresh docker-compose.yml with `refresh`, noting whether it was the old
 * stack's before. `switchFrom` is the old file's text when this refresh
 * replaced the old stack's compose with pgai-mon's; `ok` is false (having said
 * why) when the file is still the old stack's, which this CLI cannot drive.
 * A switch moves PGAI_TAG to `tag`.
 */
async function refreshStackCompose(
  projectDir: string,
  refresh: () => Promise<unknown>,
  tag: string = pkg.version,
): Promise<{ ok: boolean; switchFrom: string | null; oldRunning: boolean | null; oldTag: string | null }> {
  const before = readComposeText(projectDir);
  const wasOld = composeDefinesService(before, OLD_STACK_KEYSTONE);
  // Asked now: once the file is replaced, compose no longer knows the service.
  const oldRunning = wasOld ? await composeServiceRunning(projectDir, OLD_STACK_KEYSTONE) : null;
  const oldTag = wasOld ? (readEnvValue(projectDir, "PGAI_TAG") ?? null) : null;
  await refresh();
  if (!wasOld) return { ok: true, switchFrom: null, oldRunning, oldTag };
  if (!composeDefinesService(readComposeText(projectDir), PGAI_MON_SERVICE)) {
    console.error("✗ docker-compose.yml is still the old pgwatch + VictoriaMetrics stack's; this CLI runs pgai-mon.");
    console.error("  The old stack was left as it is. Re-run this command once the new compose file can be fetched.");
    return { ok: false, switchFrom: null, oldRunning, oldTag };
  }
  // The old stack's tag names no pgai-mon image (pgai-mon did not exist then):
  // the new compose file runs this CLI's version, as `mon local-install` sets it.
  if (oldTag !== tag) {
    setEnvValues(projectDir, { PGAI_TAG: tag });
    console.log(`PGAI_TAG in .env: ${oldTag ?? "(unset)"} -> ${tag} (the pgai-mon stack's images)`);
  }
  return { ok: true, switchFrom: before, oldRunning, oldTag };
}

/**
 * The COMPOSE_PROFILES in effect for the stack, read the way compose reads it:
 * the process environment wins over `.env`.
 *
 * Worth knowing when a box behaves unexpectedly: `runCompose` spawns compose
 * with `{...process.env}`, so an operator who has COMPOSE_PROFILES exported
 * changes what EVERY `mon` command sees, not just this read. That is compose's
 * own precedence rule and this function follows it.
 *
 * Deliberately does NOT bootstrap a project directory the way
 * `resolveOrInitPaths` does — this answers a question (`mon health`), and
 * downloading a compose file to answer it would be a side effect nobody asked
 * for. A missing directory or file simply means "no profiles".
 */
/** The stack directory `mon health` looks at: the resolved one, else the default. */
function healthProjectDir(): string {
  try {
    return resolvePaths().projectDir;
  } catch {
    return getDefaultMonitoringProjectDir();
  }
}

export function readComposeProfiles(knownProjectDir?: string): string | null {
  const fromProcess = process.env.COMPOSE_PROFILES;
  if (fromProcess !== undefined && fromProcess.trim() !== "") return fromProcess;

  let projectDir: string;
  if (knownProjectDir) {
    projectDir = knownProjectDir;
  } else {
    try {
      ({ projectDir } = resolvePaths());
    } catch {
      projectDir = getDefaultMonitoringProjectDir();
    }
  }

  const envFile = path.resolve(projectDir, ".env");
  let content: string;
  try {
    content = fs.readFileSync(envFile, "utf8");
  } catch (err) {
    // "No such file" is a real answer: no .env, no profiles. Anything else
    // means we could not tell, and answering "no profiles" would make
    // `mon health` print a green `- not enabled` for a container it never
    // looked for -- silently green is the one direction a health check must
    // not fail in. Say so instead.
    if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
      console.error(
        `⚠ Could not read ${envFile}: ${err instanceof Error ? err.message : String(err)}`,
      );
      console.error("  Treating the instance-jobs profile as disabled; if it is in fact enabled,");
      console.error("  an absent container will be reported as '- not enabled' rather than a fault.");
    }
    return null;
  }

  // Last assignment wins, as compose does; tolerate `export `/indentation,
  // quotes and an inline comment, with the one parser `targets add` uses.
  return parseEnvValue(content, "COMPOSE_PROFILES") ?? null;
}

/**
 * What `docker inspect` says about the instance-jobs container.
 *
 * `unknown` is not `absent`. `docker inspect` exits 1 for a missing container
 * AND for a dead daemon or a permission error, and reading the second as the
 * first is how "nothing to remove" gets printed over a container that is still
 * polling.
 */
export type InstanceJobsContainerState = "running" | "stopped" | "absent" | "unknown";

/**
 * The verdict for a disable, from the state before the removal and after it.
 *
 * Pure so the wording can be asserted, because the wording is the point. The
 * removal is the one destructive thing this command does, and its two outcomes
 * -- "ended a live collection channel" and "there was nothing there" -- used to
 * print the identical `✓`. `docker rm --force` exits 0 either way, so the exit
 * code cannot tell them apart; the state observed BEFORE the removal can.
 *
 * A container still present afterwards is a failure even at exit code 0: the
 * profile is off in `.env` and something is still running against it.
 */
export function instanceJobsRemovalOutcome(
  before: InstanceJobsContainerState,
  after: InstanceJobsContainerState,
  removeExitCode: number,
): { ok: boolean; message: string } {
  if (before === "unknown" || after === "unknown") {
    return {
      ok: false,
      message:
        "✗ Could not determine whether the instance-jobs container is present.\n" +
        "  The profile is off in .env, but a container left behind keeps polling.",
    };
  }
  if (before === "absent") {
    return { ok: true, message: "✓ instance-jobs is disabled (no container was present)" };
  }
  if (removeExitCode !== 0 || after !== "absent") {
    return {
      ok: false,
      message:
        "✗ Could not remove the instance-jobs container.\n" +
        "  The profile is off in .env, but the container is still there and still polling. To retry:\n" +
        `  COMPOSE_PROFILES=${INSTANCE_JOBS_PROFILE} docker compose rm -sf ${INSTANCE_JOBS_PROFILE}`,
    };
  }
  // Not a `✓`: a tick reads as "as intended", and this just ended collection on
  // a machine that was doing it.
  return before === "running"
    ? {
        ok: true,
        message:
          "⚠ instance-jobs was RUNNING and has been removed — outbound collection on this machine is now OFF",
      }
    : { ok: true, message: "✓ instance-jobs container removed (it was not running)" };
}

/**
 * Why the scoped `up` for instance-jobs must be skipped, or null to go ahead.
 *
 * The whole point is the direction of the `null` case. A scoped `up` against a
 * STOPPED project does not fail -- compose creates the network and volumes and
 * starts the container alone -- so `mon stop && mon update` would leave a box
 * the operator believes is stopped with one process polling. "Could not tell"
 * therefore declines too: an unstarted container is a visible fault in
 * `mon health`, a wrongly-started one is invisible. postgresai#381.
 */
export function instanceJobsStartSkipReason(storeRunning: boolean | null): string | null {
  if (storeRunning === true) return null;
  return storeRunning === false
    ? "the stack is not running, so instance-jobs was not started - it comes up with the rest on `mon start`"
    : "could not tell whether the stack is running, so instance-jobs was not started - run `mon start`, then `mon health`";
}

/**
 * Is a compose service's container running, as far as compose can tell?
 *
 * `null` means "could not tell" and is deliberately distinct from `false`:
 * the caller acts on the two differently.
 */
async function composeServiceRunning(
  projectDir: string,
  service: string,
): Promise<boolean | null> {
  const composeCmd = getComposeCmd();
  if (!composeCmd) return null;
  try {
    const { stdout } = await execFilePromise(
      composeCmd[0],
      [...composeCmd.slice(1), "-f", path.resolve(projectDir, "docker-compose.yml"), "ps", "-q", service],
      // Match runCompose: older compose versions resolved .env from the CWD.
      { cwd: projectDir, env: composeEnv(projectDir, ["ps"]) },
    );
    return stdout.trim().length > 0;
  } catch {
    return null;
  }
}

/** Does instances.yml monitor the bundled demo database (a target on host target-db)? */
export function instancesUseDemoTarget(instancesPath: string): boolean {
  try {
    if (!fs.statSync(instancesPath).isFile()) return false;
    return loadInstances(instancesPath).some((instance) => {
      try {
        return new URL(String(instance.conn_str ?? "")).hostname === "target-db";
      } catch {
        return false;
      }
    });
  } catch {
    return false;
  }
}

/**
 * Remove the demo database containers an older version started on every
 * install. They have no profile there, so a stack that now runs without the
 * demo profile would keep them forever (`restart: unless-stopped`), and `down`
 * does not reliably remove containers of an inactive profile. Through compose,
 * so only THIS project's containers go (the container names are global);
 * their volumes are kept.
 */
async function removeDemoContainers(projectDir: string): Promise<void> {
  const cmd = getComposeCmd();
  if (!cmd) return;
  const ps = spawnSync(
    cmd[0],
    [...cmd.slice(1), "-f", path.resolve(projectDir, "docker-compose.yml"), "ps", "-a", "--format", "{{.Service}}"],
    { cwd: projectDir, env: composeEnv(projectDir, ["ps"], undefined, { COMPOSE_PROFILES: DEMO_PROFILE }), stdio: "pipe", encoding: "utf8", timeout: 15000 } as Parameters<typeof spawnSync>[2],
  );
  const present = String(ps.stdout ?? "").split(/\s+/).filter((s) => s === "target-db" || s === "target-standby");
  if (ps.status !== 0 || present.length === 0) return;
  console.log(`Removing the demo database (containers ${present.join(", ")}): this install monitors your own database. Its data volumes are kept.`);
  await runCompose(["rm", "-f", "-s", ...present], undefined, { COMPOSE_PROFILES: DEMO_PROFILE });
}

/**
 * Keep the demo profile in step with what the stack monitors, for stacks
 * installed before the profile existed: one that monitors the demo database
 * gets the profile, one that does not loses the old demo containers. An
 * explicit demo profile in .env is left alone.
 */
async function syncDemoProfile(projectDir: string, instancesPath: string): Promise<void> {
  const current = readEnvValue(projectDir, "COMPOSE_PROFILES") ?? null;
  if (profileEnabled(current, DEMO_PROFILE)) return;
  if (instancesUseDemoTarget(instancesPath)) {
    setEnvValues(projectDir, { COMPOSE_PROFILES: composeProfilesValue(current, true, DEMO_PROFILE) });
    console.log(`Kept the demo database running: instances.yml monitors it (added '${DEMO_PROFILE}' to COMPOSE_PROFILES in .env)`);
    return;
  }
  await removeDemoContainers(projectDir);
}

/**
 * The Grafana admin password from .pgwatch-config, generated and saved there
 * (0600) when absent. Every `mon` command reads it from that file.
 */
async function ensureGrafanaPassword(cfgPath: string): Promise<string> {
  let grafanaPassword = "";
  try {
    if (fs.existsSync(cfgPath)) {
      const stats = fs.statSync(cfgPath);
      if (!stats.isDirectory()) {
        const content = fs.readFileSync(cfgPath, "utf8");
        const match = content.match(/^grafana_password=([^\r\n]+)/m);
        if (match) {
          grafanaPassword = match[1].trim();
        }
      }
    }

    if (!grafanaPassword) {
      console.log("Generating secure Grafana password...");
      grafanaPassword = crypto.randomBytes(12).toString("base64");

      let configContent = "";
      if (fs.existsSync(cfgPath)) {
        const stats = fs.statSync(cfgPath);
        if (!stats.isDirectory()) {
          configContent = fs.readFileSync(cfgPath, "utf8");
        }
      }

      const lines = configContent.split(/\r?\n/).filter((l) => !/^grafana_password=/.test(l));
      lines.push(`grafana_password=${grafanaPassword}`);
      // Same file as the api_key writer: once `mon local-install` has run
      // it carries the credential, so it must not be left at umask default.
      fs.writeFileSync(cfgPath, lines.filter(Boolean).join("\n") + "\n", {
        encoding: "utf8",
        mode: 0o600,
      });
      try {
        fs.chmodSync(cfgPath, 0o600);
      } catch {
        /* best-effort hardening; the file is already written */
      }
    }

    console.log("✓ Grafana password configured\n");
  } catch (error) {
    // No well-known fallback: Grafana does not start without a password.
    throw new Error(`Could not save the Grafana password to ${cfgPath}: ${error instanceof Error ? error.message : String(error)}`);
  }
  return grafanaPassword;
}

/**
 * Why `--prestart` must not run here, or null. A configured stack runs the
 * reporter, or is the old stack's pgwatch (--prestart starts neither), and a
 * marker means a prestart already finished. A partly started prestart
 * (Grafana up, no marker) may be retried: its `up -d` is idempotent.
 */
function prestartRefusal(projectDir: string): string | null {
  for (const marker of [PRESTARTED_MARKER, PRESTARTED_DONE_MARKER]) {
    if (fs.existsSync(path.join(projectDir, marker))) {
      return "This stack was already started with --prestart";
    }
  }
  const { containers } = checkRunningContainers(projectDir);
  const configured = containers.filter((c) => c.startsWith("pgwatch") || c === "postgres-reports");
  if (configured.length > 0) {
    return `A configured monitoring stack is already running (${configured.join(", ")}); --prestart is only for a fresh box`;
  }
  return null;
}

/** The services of this project that are running, from one `compose ps`. */
function runningComposeServices(projectDir: string): string[] {
  const cmd = getComposeCmd();
  if (!cmd) return [];
  const ps = spawnSync(
    cmd[0],
    [...cmd.slice(1), "-f", path.resolve(projectDir, "docker-compose.yml"), "ps", "--status", "running", "--services"],
    { cwd: projectDir, env: composeEnv(projectDir, ["ps"]), stdio: "pipe", encoding: "utf8", timeout: 15000 } as Parameters<typeof spawnSync>[2],
  );
  return ps.status === 0 ? String(ps.stdout ?? "").split(/\s+/).filter(Boolean) : [];
}

/** `docker compose` in the project directory with output captured; null without compose. */
function composeCapture(projectDir: string, args: string[]): { status: number | null; stdout: string } | null {
  const cmd = getComposeCmd();
  if (!cmd) return null;
  const r = spawnSync(
    cmd[0],
    [...cmd.slice(1), "-f", path.resolve(projectDir, "docker-compose.yml"), ...args],
    { cwd: projectDir, env: composeEnv(projectDir, args), stdio: "pipe", encoding: "utf8", timeout: 15000 } as Parameters<typeof spawnSync>[2],
  );
  return { status: r.status, stdout: String(r.stdout ?? "") };
}

/**
 * The stack's services that are not running and healthy ("pgai-mon:
 * restarting", "postgres-reports: created", ...); empty when all are. The
 * expected set is what compose would start (profiles from .env), without
 * Grafana under GRAFANA_SCALE=0. Null when compose cannot tell.
 */
function stackProblemsNow(projectDir: string): string[] | null {
  const config = composeCapture(projectDir, ["config", "--services"]);
  if (!config || config.status !== 0) return null;
  let expected = config.stdout.split(/\s+/).filter(Boolean);
  if (expected.length === 0) return null;
  if (!grafanaEnabled(readEnvValue(projectDir, GRAFANA_SCALE_KEY))) expected = expected.filter((s) => s !== "grafana");
  const ps = composeCapture(projectDir, ["ps", "-a", "--format", "json"]);
  if (!ps || ps.status !== 0) return null;
  return stackProblems(expected, parseComposePs(ps.stdout));
}

/**
 * After a failed `up`: name each service whose container failed (unhealthy,
 * restarting, exited non-zero) and print its last 20 log lines.
 */
function reportFailedServices(projectDir: string): void {
  const ps = composeCapture(projectDir, ["ps", "-a", "--format", "json"]);
  const states = ps && ps.status === 0 ? parseComposePs(ps.stdout) : [];
  // A container in a restart loop is "running" most of the time, so name
  // the ones the `up` watcher caught even when they look fine right now.
  const services = new Set([...restartLoopReasons.keys(), ...failedServices(states)]);
  for (const service of services) {
    const why = restartLoopReasons.get(service)
      ?? stackProblems([service], states).map((p) => p.slice(service.length + 2)).join(", ");
    console.error(`\n✗ Service ${service} failed (${why}). Its last 20 log lines:`);
    const logs = composeCapture(projectDir, ["logs", "--tail", "20", "--no-color", service]);
    const text = logs && logs.status === 0 ? logs.stdout.trimEnd() : "";
    console.error(text ? text : "(no log output)");
  }
}

/**
 * `mon local-install --prestart`: the boot-time half of an install on a
 * pre-baked image. Starts storage, Grafana and self-monitoring with this box's
 * own secrets, binds every published port to 127.0.0.1 until the deploy says
 * otherwise, and adds no target and calls no API. `--continue-prestarted` does
 * the rest when the deploy arrives.
 */
async function runPrestart(projectDir: string, instancesPath: string, imageTag: string): Promise<void> {
  console.log("Prestart: starting the monitoring infrastructure without a target\n");

  // The bake leaves only docker-compose.yml. Create the bind-mount sources as
  // files now, or compose creates them as root-owned directories.
  if (!fs.existsSync(instancesPath)) {
    fs.writeFileSync(instancesPath, "# PostgreSQL instances to monitor\n# Add your instances using: postgres-ai mon targets add\n\n", "utf8");
  }
  const cfgPath = path.resolve(projectDir, ".pgwatch-config");
  if (!fs.existsSync(cfgPath)) {
    fs.writeFileSync(cfgPath, "", { encoding: "utf8", mode: 0o600 });
  }
  for (const file of [instancesPath, cfgPath]) {
    if (!fs.statSync(file).isFile()) {
      console.error(`✗ ${file} is not a regular file; remove it and re-run`);
      process.exitCode = 1;
      return;
    }
  }

  const binds: Record<string, string> = {};
  for (const key of ["BIND_HOST", "GRAFANA_BIND_HOST"]) {
    if (readEnvValue(projectDir, key) === undefined) binds[key] = "127.0.0.1:";
  }
  if (Object.keys(binds).length > 0) setEnvValues(projectDir, binds);

  const grafanaPassword = await ensureGrafanaPassword(cfgPath);

  await runCompose(["rm", "-f", "-s", "config-init"]);
  const code = await runCompose(["up", "-d", ...PRESTART_SERVICES], grafanaPassword);
  if (code !== 0) {
    console.error("✗ The monitoring infrastructure did not start");
    process.exitCode = code;
    return;
  }

  fs.writeFileSync(path.join(projectDir, PRESTARTED_MARKER), `${imageTag} ${new Date().toISOString()}\n`, {
    encoding: "utf8",
    mode: 0o600,
  });
  console.log("✓ Monitoring infrastructure started; finish with 'postgresai mon local-install --continue-prestarted --db-url <url> --api-key <key>'\n");
}

/**
 * Make the running stack match what `.env` now says about the instance-jobs
 * profile.
 *
 * `undefined` = this run expressed no opinion, so nothing happens.
 *
 * Enabling is a SCOPED `up -d --no-deps instance-jobs`, never a full `up -d`:
 * a whole-stack up recreates grafana (its admin password is re-randomised on
 * every install, so the container env differs and datasource ids renumber) and
 * strips the RDS CA-bundle override mount from a running collector. `--no-deps`
 * stops compose bringing this service's dependencies up alongside it, which is
 * `pgai-mon` -- recreating the metric store on every run is the same hazard
 * one service along.
 *
 * It is guarded on the stack ACTUALLY RUNNING. A scoped `up` against a stopped
 * project does not fail: compose creates the network and the volumes and
 * starts this container on its own, so `mon stop && mon update` would leave a
 * box the operator believes is stopped with one container polling -- exactly
 * the state this whole mechanism exists to make visible. "Could not tell" is
 * treated as "do not start": an unstarted container is a visible fault in
 * `mon health`, a wrongly-started one is invisible.
 *
 * Disabling removes the container, because nothing in the normal flow does it
 * once the profile is gone. Measured on compose v5.1.3 / engine 29.4.3:
 * `up -d --force-recreate` with the profile off leaves the container running.
 * Naming the service explicitly is what reliably reaches it, and
 * COMPOSE_PROFILES goes in the child environment so that call does not depend
 * on what `.env` says by then -- this command has just taken the profile out
 * of it.
 *
 * DO NOT rely on `down` / `down --remove-orphans` to reach a profile-gated
 * container. Two reviewers observed it BOTH reaching and not reaching one, on
 * the same engine and compose versions, with the profile absent from `.env`
 * and from the environment alike; across a dozen-plus runs each the variable
 * was never isolated. The force-remove does not depend on which way it goes,
 * which is the point of doing it explicitly.
 *
 * Going through compose rather than `docker rm -f` keeps the removal scoped to
 * THIS project: another project on the same host (the old stack, whose
 * container IS named `instance-jobs`) keeps its container.
 */
async function applyInstanceJobsProfile(projectDir: string, enabled?: boolean): Promise<boolean> {
  if (enabled === undefined) return true;

  if (enabled) {
    const skip = instanceJobsStartSkipReason(
      await composeServiceRunning(projectDir, PGAI_MON_SERVICE),
    );
    if (skip) {
      console.log(`\n(${skip})`);
      return true;
    }

    console.log("\nStarting the instance-jobs container (compose profile enabled)...");
    const code = await runCompose(["up", "-d", "--no-deps", INSTANCE_JOBS_PROFILE]);
    if (code !== 0) {
      console.error("✗ Could not start the instance-jobs container.");
      console.error("  The channel is enabled in .env but nothing is polling. To retry:");
      console.error(`  docker compose up -d --no-deps ${INSTANCE_JOBS_PROFILE}`);
      return false;
    }
    console.log("✓ instance-jobs is running");
    return true;
  }

  // PROBE FIRST. This is the only moment at which "we are about to end a live
  // collection channel" is distinguishable from "there was nothing here", and
  // the removal itself cannot tell us: `docker rm --force` exits 0 whether it
  // removed a container or found none. Observed at the wire:
  //   docker rm --force <existing> -> stdout=[<name>] stderr=[]                   rc=0
  //   docker rm --force <missing>  -> stdout=[]       stderr=[No such container]  rc=0
  const before = await inspectInstanceJobsState(projectDir);
  if (before === "absent" || before === "unknown") {
    const verdict = instanceJobsRemovalOutcome(before, before, 0);
    (verdict.ok ? console.log : console.error)(`\n${verdict.message}`);
    return verdict.ok;
  }

  // `rm -sf` stops first, so a running container is covered. Through compose
  // rather than `docker rm` so the removal is scoped to THIS project;
  // COMPOSE_PROFILES is in the child environment because compose resolves the
  // service name only while its profile is active, and `.env` no longer lists
  // it by the time we get here.
  const code = await runCompose(
    ["rm", "-sf", INSTANCE_JOBS_PROFILE],
    undefined,
    { COMPOSE_PROFILES: INSTANCE_JOBS_PROFILE },
  );
  const verdict = instanceJobsRemovalOutcome(before, await inspectInstanceJobsState(projectDir), code);
  (verdict.ok ? console.log : console.error)(`\n${verdict.message}`);
  return verdict.ok;
}

/**
 * The state of this project's instance-jobs container, found by its compose
 * labels (projectContainers): the container has no fixed name.
 *
 * A failed listing is `unknown`, never `absent`. A container that vanishes
 * between the listing and `docker inspect` is `absent`; a dead daemon there is
 * `unknown`. The two are separated on the error text -- and `execFile`'s error
 * does NOT carry a `.stderr` property, it folds the child's stderr into
 * `.message` ("Command failed: ... error: no such object: ..."), which is why
 * this matches there.
 */
async function inspectInstanceJobsState(projectDir: string): Promise<InstanceJobsContainerState> {
  const containers = projectContainers(projectDir, true);
  if (containers === null) return "unknown";
  const id = containers.get(INSTANCE_JOBS_PROFILE);
  if (id === undefined) return "absent";
  if (!id) return "unknown";
  try {
    const { stdout } = await execFilePromise("docker", ["inspect", "-f", "{{.State.Running}}", id]);
    return stdout.trim() === "true" ? "running" : "stopped";
  } catch (error) {
    const text = error instanceof Error ? error.message : String(error);
    return /no such (object|container)/i.test(text) ? "absent" : "unknown";
  }
}

/** Opens a page in the default browser; the caller has printed the URL, for when none opens. */
function openInBrowser(url: string): void {
  const openCommand = process.platform === "darwin" ? "open" :
                     process.platform === "win32" ? "start" :
                     "xdg-open";
  // A missing/unspawnable opener (e.g. no xdg-open on a minimal Linux, or
  // "start" being a cmd.exe builtin rather than an executable on Windows)
  // emits an async "error" event; without a handler it would crash the
  // process. Swallow it: the URL is already printed for manual use.
  const browserProcess = spawn(openCommand, [url], { detached: true, stdio: "ignore" });
  browserProcess.on("error", () => {
    // Ignore: fall back to the printed URL
  });
  browserProcess.unref();
}

// ---- pgai mon deploy / mon instances list / watch / delete (postgres-ai/internal#354) ----
// The surface pgai dblab deploy shares (lib/deploy-surface, postgresai#412): JSON
// with --json (status, dashboard_url, next); exit codes 0 ready or in progress,
// 1 failed, 3 action required (pgai init: 130 when cancelled at a prompt).
const CONNECT_EXIT: Record<Status, number> = DEPLOY_EXIT;

function cloudApi(debug?: boolean) {
  const rootOpts = program.opts<CliOptions>();
  const { apiKey } = getConfig(rootOpts);
  const urls = resolveBaseUrls(rootOpts, config.readConfig());
  return { apiKey, apiBaseUrl: urls.apiBaseUrl, ...platformDeps({ apiKey, ...urls, orgScope: getActiveOrgScope(), debug }) };
}

/** `done`: mon deploy's event stream ends with a done event (the outcome, for an agent reading stderr alone). */
function emitConnect(result: ConnectResult, json?: boolean, done = false): void {
  // For a person, the SQL goes out as it is (YAML would fold it, and it must run in psql).
  if (!jsonOutput(json)) {
    // At a terminal: a few sentences (lib/connect resultLines); a refusal or a failure is its one line on stderr.
    if (result.sql) console.log(`${result.sql}\n`);
    const lines = resultLines(result);
    const out = result.status === "failed" || result.status === "action_required" ? console.error : console.log;
    for (const line of lines) out(line);
  } else {
    printResult(result, json);
    if (done) writeEvent({ event: "done", status: result.status, ...(result.id ? { id: result.id } : {}), next: result.next });
  }
  process.exitCode = CONNECT_EXIT[result.status];
}

/** An error in mon deploy's options, before the run starts: with JSON output, an error event and no done event (exit 1). */
function optionError(result: ConnectResult, json?: boolean): void {
  if (jsonOutput(json)) console.error(result.next);
  emitConnect(result, json);
}

/** An error of mon instances list / status / delete, in the same shape as a mon deploy result. */
function failCloud(err: unknown, json?: boolean): void {
  printResult({ status: "failed", next: errorText(err) }, json);
  process.exitCode = 1;
}

/** Signs in through the browser when interactive; otherwise says how. */
function signedIn(opts: { yes?: boolean; json?: boolean }): boolean {
  if (cloudApi().apiKey) return true;
  if (process.stdin.isTTY && process.stdout.isTTY && !opts.yes && !opts.json) {
    childProcess.spawnSync(process.execPath, [process.argv[1]!, "auth", "login"], { stdio: "inherit" });
  }
  return !!cloudApi().apiKey;
}

type ConnectOpts = {
  provider?: string; clickhouseKey?: string; selfHosted?: boolean; resetPassword?: boolean; wait?: string | boolean; coupon?: string;
  monitoringUser?: string; yes?: boolean; json?: boolean; debug?: boolean; dbUrl?: string; name?: string; cloud?: string; location?: string; vcpus?: string;
  plan?: string; supabaseProject?: string; pgMonitor?: boolean; confirmSslEnforcement?: boolean; ipFirst?: boolean; ipAllowed?: boolean;
  privatelink?: boolean; vpceService?: string; hostStats?: boolean; hostStatsRole?: string; awsProfile?: string; aws?: boolean; terraform?: boolean;
};

/** Ctrl-C while deploy waits for the box: stop watching, the deploy goes on (exit 130). */
function detachOnCtrlC(resume: string, view?: StepView): () => void {
  const onSigint = (): void => {
    view?.stop();
    console.error(`\nStopped watching. The deploy continues on PostgresAI.\nResume: ${resume}`);
    process.exit(130);
  };
  process.once("SIGINT", onSigint);
  return () => process.removeListener("SIGINT", onSigint);
}

async function runConnect(urlArg: string | undefined, opts: ConnectOpts) {
  // What --provider names, when it is one.
  const explicit = providerArg(opts.provider);
  // --provider supabase (or --supabase-project) without a URL: the project is picked from the org's list (postgresai#438).
  const projectMode = !urlArg?.trim() && !opts.dbUrl?.trim() && (explicit === "supabase" || (!explicit && !!opts.supabaseProject?.trim()));
  // --ip-first without a URL: fetch and print the shared monitoring machine allowlist without connecting to a DB.
  const ipFirstNoUrl = !!opts.ipFirst && !opts.selfHosted && !urlArg?.trim() && !opts.dbUrl?.trim() && !projectMode;
  let url = "";
  if (!projectMode && !ipFirstNoUrl) {
    try {
      url = databaseUrlArg(urlArg, opts.dbUrl, "pgai mon deploy");
    } catch (err) {
      return optionError({ status: "failed", provider: "self-managed", name: "", next: errorText(err) }, opts.json);
    }
  }
  // With JSON output, stderr is the event stream: every line of it is a JSON event
  // (console.error and console.warn too, since the preAction hook).
  const json = jsonOutput(opts.json);
  const name = projectMode || ipFirstNoUrl ? "" : (() => { try { return databaseName(url); } catch { return ""; } })();
  if (!projectMode && !ipFirstNoUrl && (!name || !/^postgres(ql)?:\/\//.test(url))) {
    return optionError({ status: "failed", provider: "self-managed", name, next: "Pass a URL: pgai mon deploy postgresql://user:password@host:5432/dbname" }, opts.json);
  }
  // Else the host's provider.
  const provider = projectMode ? "supabase" : ipFirstNoUrl ? (PROVIDERS.find((p) => p === explicit) ?? "self-managed") : PROVIDERS.find((p) => p === explicit) ?? detectCloudProvider(url);
  let plan: "startup" | "growth" | "scale" | undefined;
  try {
    plan = planArg(opts.plan);
  } catch (err) {
    return optionError({ status: "failed", provider, name, next: errorText(err) }, opts.json);
  }
  let minutes: number;
  try {
    minutes = waitMinutes(opts.wait, 20);
  } catch (err) {
    return optionError({ status: "failed", provider, name, next: errorText(err) }, opts.json);
  }
  let vcpus: number | undefined;
  try {
    vcpus = vcpusArg(opts.vcpus);
  } catch (err) {
    return optionError({ status: "failed", provider, name, next: errorText(err) }, opts.json);
  }
  // The step view, once shown: a refusal must stop it, or it redraws over the reason and keeps the process alive.
  let shownView: (() => StepView | undefined) | undefined;
  try {
    if (!opts.selfHosted && !signedIn(opts)) {
      return emitConnect({ status: "action_required", provider, name, next: "Sign in: pgai auth login (agents: set PGAI_API_KEY), then re-run" }, opts.json, true);
    }
    const api = cloudApi(opts.debug);
    let shownName = name;
    // A person at a terminal gets the step view on stderr (after the price); piped, a line per step; --json, JSON events.
    const tty = !json && !!process.stderr.isTTY && !process.env.CI && process.env.TERM !== "dumb";
    let createdId: string | undefined;
    let stopping = false;
    // An RDS over PrivateLink (postgresai#454), said before the price: its steps start with the customer's stack.
    let privateLink = false;
    const steps = stepProgress({
      json, tty, makeView: (shared) => new StepView(`Deploying monitoring for ${shownName || "the Supabase project"}`,
        privateLink ? PRIVATELINK_STEPS : monitoringSteps(provider, shared), true),
      writeLine: (line) => console.error(line), writeEvent, onId: (id) => { createdId = id; },
    });
    shownView = () => steps.view() as StepView | undefined;
    // Ctrl-C: once the box is requested, stop watching (it goes on); before that, cancel the run
    // so its lock is released and a role it created is dropped. A second Ctrl-C ends it at once.
    const resume = (): void => {
      steps.view()?.stop();
      console.error(`\nStopped watching. The deploy continues on PostgresAI.\nResume: pgai mon instances watch ${createdId}`);
      process.exit(130);
    };
    // The box request is sent once the "provisioning" step starts.
    let requested = false;
    // It got no answer, and deploy is looking for the box (postgresai#443).
    let looking = false;
    const onSigint = (): void => {
      if (createdId) return resume();
      if (stopping) {
        steps.view()?.stop();
        if (requested) console.error("\nQuit. The monitoring box may exist: pgai mon instances list");
        process.exit(130);
      }
      stopping = true;
      const reply = looking
        ? "Stopping: PostgresAI may still create the monitoring box; deploy stops at its next check (Ctrl-C again to quit now)."
        : requested
        ? "Stopping: the monitoring box is already requested; deploy stops watching when the request ends (Ctrl-C again to quit now)."
        : "Cancelling: nothing has been created yet (Ctrl-C again to quit now).";
      // Through the step view, if shown: else it draws over the reply.
      const view = steps.view();
      if (view) view.log(reply);
      else console.error(`\n${reply}`);
    };
    process.on("SIGINT", onSigint);
    let result: ConnectResult;
    try {
      // RDS over PrivateLink (postgresai#454): the printed SQL ran, with this password and nonce.
      // Only for an RDS: a value left in the shell from one resume never stops another database's deploy.
      const resumed = provider === "rds" && process.env.PGAI_MON_NONCE ? { nonce: process.env.PGAI_MON_NONCE, monitoringPassword: process.env.PGAI_MON_PASSWORD } : {};
      result = await connect(url, { ...opts, ...resumed, plan, vcpus, waitMs: minutes * 60_000 }, {
        ...api,
        selfHosted: async (monitoringUrl, env) => {
          // A child `mon local-install`: the URL, API key and ClickHouse key ride in its
          // environment (never argv), and its output goes to stderr, so stdout is the result.
          const scope = getActiveOrgScope();
          const org = scope?.alias ? ["--org", scope.alias] : scope?.id ? ["--org-id", String(scope.id)] : [];
          // Registering the stack needs a project name: the database's name, as a token.
          const project = name.replace(/[^A-Za-z0-9._-]+/g, "-");
          const status = await runChild(process.execPath, [process.argv[1]!, "mon", "local-install", "-y", ...org, "--project", project],
            { ...process.env, ...env, PGAI_DB_URL: monitoringUrl, PGAI_API_BASE_URL: api.apiBaseUrl, ...(api.apiKey ? { PGAI_API_KEY: api.apiKey } : {}) }, json, "mon local-install");
          if (status !== 0) throw new Error("mon local-install failed (see above)");
        },
        localStackRunning: () => checkRunningContainers(healthProjectDir()).running,
        dashboardUrl: () => grafanaUrl(healthProjectDir()),
        // A billed box: asked only of a person at a terminal (else --yes).
        confirm: async (q) => {
          if (!interactive(opts.json)) return false;
          steps.view()?.stop();
          // Ctrl-C / Ctrl-D at the prompt ends the process: cancelled, as at init's prompts.
          process.exitCode = 130;
          try {
            const answer = await question(q);
            return /^(y|yes)$/i.test(answer.trim());
          } finally {
            process.exitCode = undefined;
            // An open prompt would take the first Ctrl-C while deploy waits for the box.
            closeReadline();
            steps.reset();
          }
        },
        // The database server's vCPUs, when --vcpus was not given: Enter skips (no AAS).
        askVcpus: async (q) => {
          if (!interactive(opts.json)) return undefined;
          steps.view()?.stop();
          process.exitCode = 130;
          try {
            for (let tries = 0; tries < 3; tries++) {
              const answer = (await question(q)).trim();
              if (!answer) return undefined;
              try {
                return vcpusArg(answer);
              } catch (err) {
                console.error(errorText(err));
              }
            }
            return undefined;
          } finally {
            process.exitCode = undefined;
            closeReadline();
            steps.reset();
          }
        },
        // A line from a person at a terminal (RDS over PrivateLink: a profile, the stack's output, Enter
        // once the SQL ran), with the lines it is about shown first, over a stopped step view.
        ...(interactive(opts.json) ? { ask: async (q: string, lines: string[] = []) => {
          steps.view()?.stop();
          for (const line of lines) console.error(terminalText(line));
          process.exitCode = 130;
          try {
            return await question(q);
          } finally {
            process.exitCode = undefined;
            closeReadline();
            steps.reset();
          }
        } } : {}),
        // platform-all#987: the box's IP is reserved; a person at a terminal continues once the
        // database allows it, or stops (it stays reserved). Elsewhere the result carries step allow_ip.
        ...(interactive(opts.json) ? { allowIp: async (lines: string[]) => {
          steps.view()?.stop();
          console.error("");
          for (const line of lines) console.error(terminalText(line));
          process.exitCode = 130;
          try {
            for (let tries = 0; tries < 3; tries++) {
              const answer = (await question("[Enter] continue / [s]top: ")).trim().toLowerCase();
              if (answer === "" || answer === "c" || answer === "continue") return "continue" as const;
              if (answer === "s" || answer === "stop") return "stop" as const;
            }
            return "stop" as const;
          } finally {
            process.exitCode = undefined;
            closeReadline();
            steps.reset();
          }
        } } : {}),
        // --provider supabase without --supabase-project: a person at a terminal picks the project
        // (elsewhere the result carries the list).
        ...(interactive(opts.json) ? { chooseSupabaseProject: async (projects: SupabaseProject[], org: string) => {
          steps.view()?.stop();
          const selectable = projects.filter((x) => x.selectable);
          // Names come from Supabase: shown without escape sequences, like every platform text.
          console.error(terminalText(`\nProjects in the Supabase organization "${org}":`));
          for (const line of supabaseProjectRows(projects, true)) console.error(terminalText(line));
          if (!selectable.length) {
            steps.reset();
            return undefined;
          }
          process.exitCode = 130;
          try {
            for (let tries = 0; tries < 3; tries++) {
              const answer = (await question(`Project to monitor (1-${selectable.length}, Enter to cancel): `)).trim();
              if (!answer) return undefined;
              const i = Number(answer);
              if (Number.isInteger(i) && i >= 1 && i <= selectable.length) return selectable[i - 1]!.ref;
              console.error(`Type a number from 1 to ${selectable.length}.`);
            }
            return undefined;
          } finally {
            process.exitCode = undefined;
            closeReadline();
            steps.reset();
          }
        } } : {}),
        // Where the box runs, for a person at a terminal without --yes (A17, platform-all#972):
        // deploy where shown, or pick another cloud and location (elsewhere the result carries the choices).
        ...(interactive(opts.json) ? { choosePlace: async (options: DeployOptions, name: string) => {
          steps.view()?.stop();
          process.exitCode = 130;
          try {
            return await pickPlace(options, name, question, (line) => console.error(line));
          } finally {
            process.exitCode = undefined;
            closeReadline();
            steps.reset();
          }
        } } : {}),
        // Supabase's consent page, for a person at a terminal (the link is printed too).
        // Only where a browser can open (not an SSH session to a server, say).
        ...(interactive(opts.json) && canOpenBrowser() ? { openUrl: openInBrowser } : {}),
        progress: (e) => {
          if (e.event === "provisioning") requested = true;
          if (e.message === STILL_CREATING) looking = true;
          // The look found the box: its states replace the "still creating" note.
          if (e.event === "box") looking = false;
          // Supabase without a URL: the project picked names the step view.
          if (e.project) shownName = terminalText(e.project);
          if (e.location_reason === "privatelink") privateLink = true;
          steps.progress(e);
        },
        aborted: () => stopping,
      });
    } catch (err) {
      if (err instanceof CancelledError) {
        steps.view()?.stop();
        console.error(err.message);
        process.exitCode = 130;
        return;
      }
      throw err;
    } finally {
      process.removeListener("SIGINT", onSigint);
    }
    // Ctrl-C while the box was requested: connect returned at once; the deploy goes on.
    // The self-managed path returns the box before any event names it.
    if (stopping && !createdId && result.status === "in_progress") createdId = result.id;
    if (stopping && createdId) return resume();
    const view = steps.view();
    if (view) {
      // The "still creating" note must not outlive the look for the box.
      if (result.next === NOT_CONFIRMED) view.setNote(`not confirmed after ${LOOKUP_MS / 60_000} min`);
      else if (result.next === STOPPED_LOOKING) view.setNote("stopped watching");
      // A box found by the look and already active or failed sends no new box state.
      else if (looking) view.setNote("");
      const end = stepViewEnd(result);
      if (end === "complete") view.complete();
      else if (end === "fail") view.fail();
      view.stop();
    }
    emitConnect(result, opts.json, true);
  } catch (err) {
    const view = shownView?.();
    if (view) {
      view.fail();
      view.stop();
    }
    emitConnect({ status: "failed", provider, name, next: errorText(err) }, opts.json, true);
  }
}

function cliffsErrorExitCode(err: unknown): number {
  if (
    err &&
    typeof err === "object" &&
    "exitCode" in err &&
    typeof (err as { exitCode?: unknown }).exitCode === "number"
  ) {
    return (err as { exitCode: number }).exitCode;
  }
  return 1;
}

// Monitoring services management
const cliffsCmd = withOrgOptions(program.command("cliffs"))
  .enablePositionalOptions()
  .description("evaluate version-aware Postgres Walls & Performance Cliffs (monitoring v4/v3 or direct --db)")
  .option("--project <id|alias>", "project id, alias, or name to query via Console monitoring (v4 DuckDB or v3 VictoriaMetrics)")
  .option("--instance <uuid>", "monitoring instance uuid (instead of --project)")
  .option("--db <url>", "connect directly to Postgres (zero-setup instant structural & proximity audit)")
  .option("--fixture <name>", "evaluate a built-in v4 monitoring fixture dataset (use --list-fixtures to see all)")
  .option("--list-fixtures", "list all built-in v4 monitoring fixture datasets")
  .option("--days <n>", "days of monitoring history to fetch for forecasting (default: 30)", "30")
  .option("--since <YYYY-MM-DD>", "pin forecast baseline date (ignore history before this date)")
  .option("--as-of <time>", "anchor monitoring queries to a past ISO-8601 time (no offset = UTC) or Unix epoch seconds/ms (for historical snapshots)")
  .option("--platform <type>", "cloud platform ceiling (aws_rds|aws_aurora|gcp_cloudsql|supabase|azure_flex|self_hosted)")
  .option("--storage-limit-gib <n>", "override hard storage ceiling in GiB")
  .option("--all", "include SAFE and UNKNOWN items in table output")
  .option("--json", "output canonical cliffs-and-walls/v1 JSON")
  .action(async (opts: {
    project?: string;
    instance?: string;
    db?: string;
    fixture?: string;
    listFixtures?: boolean;
    days?: string;
    since?: string;
    asOf?: string;
    platform?: string;
    storageLimitGib?: string;
    all?: boolean;
    json?: boolean;
  }) => {
    try {
      const {
        collectDirectCliffsReport,
        collectMonitoringCliffsReport,
        evaluateCliffsAndWalls,
        getCliffsFixture,
        listCliffsFixtures,
        parseAsOfTimestamp,
        renderCliffsReport,
        withCliAbortSignal,
      } = await import("../lib/cliffs");
      if (opts.listFixtures) {
        const fixtures = listCliffsFixtures();
        if (opts.json) {
          console.log(JSON.stringify(fixtures, null, 2));
        } else {
          for (const f of fixtures) {
            console.log(`${f.name}\n  ${f.description}\n`);
          }
        }
        return;
      }

      const VALID_CLIFFS_PLATFORMS = new Set<CloudPlatform>([
        "aws_rds",
        "aws_aurora",
        "gcp_cloudsql",
        "supabase",
        "azure_flex",
        "self_hosted",
      ]);
      if (opts.platform && !VALID_CLIFFS_PLATFORMS.has(opts.platform as CloudPlatform)) {
        console.error(
          `Invalid --platform '${opts.platform}'. Expected one of: ${[...VALID_CLIFFS_PLATFORMS].join(", ")}`,
        );
        process.exitCode = 1;
        return;
      }
      const parsedLimitGib = opts.storageLimitGib ? Number(opts.storageLimitGib) : null;
      if (opts.storageLimitGib && (!Number.isFinite(parsedLimitGib) || (parsedLimitGib ?? 0) <= 0)) {
        console.error(`Invalid --storage-limit-gib '${opts.storageLimitGib}'. Expected a positive number.`);
        process.exitCode = 1;
        return;
      }
      const storageLimitOverrideBytes = parsedLimitGib ? parsedLimitGib * 1024 ** 3 : null;
      const sinceTs = opts.since ? Date.parse(opts.since) : null;
      if (opts.since && (!sinceTs || !Number.isFinite(sinceTs))) {
        console.error(`Invalid --since date '${opts.since}'. Expected ISO date like 2026-11-15.`);
        process.exitCode = 1;
        return;
      }
      const asOfMs = opts.asOf ? parseAsOfTimestamp(opts.asOf) : null;
      if (opts.asOf && asOfMs === null) {
        console.error(
          `Invalid --as-of '${opts.asOf}'. Expected a past ISO-8601 time (e.g. 2026-12-09T20:16:00Z; no offset = UTC) or Unix epoch seconds/ms.`,
        );
        process.exitCode = 1;
        return;
      }
      const platform = opts.platform as CloudPlatform | undefined;

      let report: MonitoringCliffsReport;
      if (opts.fixture) {
        const fx = getCliffsFixture(opts.fixture);
        if (!fx) {
          console.error(
            `Unknown fixture '${opts.fixture}'. Available: ${listCliffsFixtures().map((f) => f.name).join(", ")}`,
          );
          process.exitCode = 1;
          return;
        }
        report = evaluateCliffsAndWalls({
          ...fx.input,
          ...(platform ? { platform } : {}),
          ...(storageLimitOverrideBytes ? { storage_limit_override_bytes: storageLimitOverrideBytes } : {}),
          ...(sinceTs && Number.isFinite(sinceTs) ? { since_ts: sinceTs } : {}),
        });
      } else if (opts.db) {
        report = await collectDirectCliffsReport({
          connectionString: opts.db,
          platform,
          storageLimitOverrideBytes,
        });
      } else {
        const rootOpts = program.opts<CliOptions>();
        const cfg = config.readConfig();
        const { apiKey } = getConfig(rootOpts);
        if (!apiKey) {
          console.error("Pass --db <postgres://...> for direct mode, or run 'pgai auth' for Console monitoring mode.");
          process.exitCode = 1;
          return;
        }
        const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
        const instanceId = opts.instance || (!opts.project ? (readInstanceIdFromProject() ?? undefined) : undefined);
        if (!opts.project && !instanceId) {
          console.error("Pass --project <id|alias>, --instance <uuid>, or --db <postgres://...>.");
          process.exitCode = 1;
          return;
        }
        report = await withCliAbortSignal((signal) =>
          collectMonitoringCliffsReport({
            apiKey,
            apiBaseUrl,
            project: opts.project,
            instanceId,
            orgId: configOrgIdForBody(apiKey, cfg.orgId),
            historyDays: Number(opts.days ?? 30) || 30,
            sinceTs,
            asOf: asOfMs,
            platform,
            storageLimitOverrideBytes,
            includeConePoints: Boolean(opts.json),
            signal,
          }),
        );
      }

      if (report.warnings && report.warnings.length > 0) {
        for (const w of report.warnings) {
          console.error(`Warning: ${w}`);
        }
      }

      if (opts.json) {
        console.log(JSON.stringify(report, null, 2));
      } else {
        console.log(renderCliffsReport(report, { includeSafe: Boolean(opts.all) }));
      }
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = cliffsErrorExitCode(err);
    }
  });

withOrgOptions(cliffsCmd.command("inspect"))
  .description("inspect a specific wall or performance cliff in detail (e.g., W1_total_storage, C1_lockmanager_fastpath)")
  .argument("<id>", "wall or cliff id (e.g., W1_total_storage, W5_multixact_members, C1_lockmanager_fastpath)")
  .option("--project <id|alias>", "project id, alias, or name")
  .option("--instance <uuid>", "monitoring instance uuid")
  .option("--db <url>", "direct Postgres connection URL")
  .option("--fixture <name>", "evaluate a built-in v4 monitoring fixture dataset")
  .option("--days <n>", "days of monitoring history (default: 30)", "30")
  .option("--as-of <time>", "anchor monitoring queries to a past ISO-8601 time (no offset = UTC) or Unix epoch seconds/ms (for historical snapshots)")
  .option("--platform <type>", "cloud platform ceiling")
  .option("--json", "output JSON")
  .action(async (id: string, opts: {
    project?: string;
    instance?: string;
    db?: string;
    fixture?: string;
    days?: string;
    asOf?: string;
    platform?: string;
    json?: boolean;
  }) => {
    try {
      const {
        collectDirectCliffsReport,
        collectMonitoringCliffsReport,
        evaluateCliffsAndWalls,
        getCliffsFixture,
        parseAsOfTimestamp,
        renderCliffInspect,
        withCliAbortSignal,
      } = await import("../lib/cliffs");
      const VALID_CLIFFS_PLATFORMS = new Set<CloudPlatform>([
        "aws_rds",
        "aws_aurora",
        "gcp_cloudsql",
        "supabase",
        "azure_flex",
        "self_hosted",
      ]);
      const parentOpts = cliffsCmd.opts();
      const rawPlatform = opts.platform || parentOpts.platform;
      if (rawPlatform && !VALID_CLIFFS_PLATFORMS.has(rawPlatform as CloudPlatform)) {
        console.error(
          `Invalid --platform '${rawPlatform}'. Expected one of: ${[...VALID_CLIFFS_PLATFORMS].join(", ")}`,
        );
        process.exitCode = 1;
        return;
      }
      const rawAsOf = opts.asOf || parentOpts.asOf;
      const asOfMs = rawAsOf ? parseAsOfTimestamp(rawAsOf) : null;
      if (rawAsOf && asOfMs === null) {
        console.error(
          `Invalid --as-of '${rawAsOf}'. Expected a past ISO-8601 time (e.g. 2026-12-09T20:16:00Z; no offset = UTC) or Unix epoch seconds/ms.`,
        );
        process.exitCode = 1;
        return;
      }
      const platform = rawPlatform as CloudPlatform | undefined;
      const dbUrl = opts.db || parentOpts.db;
      const fixtureName = opts.fixture || parentOpts.fixture;
      const project = opts.project || parentOpts.project;
      const explicitInstance = opts.instance || parentOpts.instance;
      const daysVal = Number(opts.days ?? parentOpts.days ?? 30) || 30;
      const jsonOut = Boolean(opts.json || parentOpts.json);
      let report: MonitoringCliffsReport;
      if (fixtureName) {
        const fx = getCliffsFixture(fixtureName);
        if (!fx) {
          console.error(`Unknown fixture '${fixtureName}'.`);
          process.exitCode = 1;
          return;
        }
        report = evaluateCliffsAndWalls({
          ...fx.input,
          ...(platform ? { platform } : {}),
        });
      } else if (dbUrl) {
        report = await collectDirectCliffsReport({ connectionString: dbUrl, platform });
      } else {
        const rootOpts = program.opts<CliOptions>();
        const cfg = config.readConfig();
        const { apiKey } = getConfig(rootOpts);
        if (!apiKey) {
          console.error("Pass --db <postgres://...> or run 'pgai auth'.");
          process.exitCode = 1;
          return;
        }
        const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
        const instanceId = explicitInstance || (!project ? (readInstanceIdFromProject() ?? undefined) : undefined);
        if (!project && !instanceId) {
          console.error("Pass --project <id|alias>, --instance <uuid>, or --db <postgres://...>.");
          process.exitCode = 1;
          return;
        }
        report = await withCliAbortSignal((signal) =>
          collectMonitoringCliffsReport({
            apiKey,
            apiBaseUrl,
            project,
            instanceId,
            orgId: configOrgIdForBody(apiKey, cfg.orgId),
            historyDays: daysVal,
            asOf: asOfMs,
            platform,
            includeConePoints: true,
            signal,
          }),
        );
      }
      if (report.warnings && report.warnings.length > 0) {
        for (const w of report.warnings) {
          console.error(`Warning: ${w}`);
        }
      }
      const needle = id.trim().toLowerCase();
      const exactMatch = report.items.find((i) => i.id.toLowerCase() === needle);
      const prefixMatches = exactMatch
        ? [exactMatch]
        : report.items.filter((i) => i.id.toLowerCase().startsWith(`${needle}_`));
      const item =
        exactMatch ??
        (prefixMatches.length === 1
          ? prefixMatches[0]
          : undefined);
      if (!item) {
        const candidates = prefixMatches.length > 1 ? prefixMatches : report.items;
        console.error(
          prefixMatches.length > 1
            ? `Ambiguous wall/cliff '${id}'. Matches: ${candidates.map((i) => i.id).join(", ")}`
            : `Unknown wall/cliff '${id}'. Available: ${candidates.map((i) => i.id).join(", ")}`,
        );
        process.exitCode = 1;
        return;
      }
      if (jsonOut) {
        const snapshot =
          report.is_historical_snapshot || report.warnings
            ? { data_as_of_ms: report.data_as_of_ms, is_historical_snapshot: report.is_historical_snapshot, snapshot_note: report.snapshot_note, warnings: report.warnings }
            : {};
        console.log(JSON.stringify({ ...item, ...snapshot }, null, 2));
      } else {
        if (report.is_historical_snapshot && report.snapshot_note) {
          console.log(report.snapshot_note);
        }
        console.log(renderCliffInspect(item));
      }
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = cliffsErrorExitCode(err);
    }
  });

withOrgOptions(cliffsCmd.command("simulate"))
  .description("simulate how upgrading Postgres major version changes active walls and cliffs")
  .requiredOption("--upgrade-to <pgMajor>", "target Postgres major version (e.g., 18 or 19)")
  .option("--project <id|alias>", "project id, alias, or name")
  .option("--instance <uuid>", "monitoring instance uuid")
  .option("--db <url>", "direct Postgres connection URL")
  .option("--fixture <name>", "evaluate a built-in v4 monitoring fixture dataset")
  .option("--since <YYYY-MM-DD>", "ignore monitoring samples before this date (manual baseline override)")
  .option("--as-of <time>", "anchor monitoring queries to a past ISO-8601 time (no offset = UTC) or Unix epoch seconds/ms (for historical snapshots)")
  .option("--json", "output JSON")
  .action(async (opts: {
    upgradeTo: string;
    project?: string;
    instance?: string;
    db?: string;
    fixture?: string;
    since?: string;
    asOf?: string;
    json?: boolean;
  }) => {
    try {
      const {
        collectDirectCliffsReport,
        collectMonitoringCliffsReport,
        evaluateCliffsAndWalls,
        getCliffsFixture,
        parseAsOfTimestamp,
        renderUpgradeSimulation,
        simulateUpgrade,
        withCliAbortSignal,
      } = await import("../lib/cliffs");
      const targetPg = Number(opts.upgradeTo.replace(/^pg/i, ""));
      if (!Number.isInteger(targetPg) || targetPg < 14 || targetPg > 25) {
        console.error(`Invalid --upgrade-to '${opts.upgradeTo}'. Expected an integer PG major version like 18 or 19.`);
        process.exitCode = 1;
        return;
      }
      const parentOpts = cliffsCmd.opts();
      const dbUrl = opts.db || parentOpts.db;
      const fixtureName = opts.fixture || parentOpts.fixture;
      const sinceRaw = opts.since || parentOpts.since;
      const rawAsOf = opts.asOf || parentOpts.asOf;
      const project = opts.project || parentOpts.project;
      const explicitInstance = opts.instance || parentOpts.instance;
      const jsonOut = Boolean(opts.json || parentOpts.json);
      const sinceTs = sinceRaw ? Date.parse(sinceRaw) : null;
      if (sinceRaw && (!sinceTs || !Number.isFinite(sinceTs))) {
        console.error(`Invalid --since date '${sinceRaw}'. Expected ISO date like 2026-11-15.`);
        process.exitCode = 1;
        return;
      }
      const asOfMs = rawAsOf ? parseAsOfTimestamp(rawAsOf) : null;
      if (rawAsOf && asOfMs === null) {
        console.error(
          `Invalid --as-of '${rawAsOf}'. Expected a past ISO-8601 time (e.g. 2026-12-09T20:16:00Z; no offset = UTC) or Unix epoch seconds/ms.`,
        );
        process.exitCode = 1;
        return;
      }
      let report: MonitoringCliffsReport;
      if (fixtureName) {
        const fx = getCliffsFixture(fixtureName);
        if (!fx) {
          console.error(`Unknown fixture '${fixtureName}'.`);
          process.exitCode = 1;
          return;
        }
        report = evaluateCliffsAndWalls({ ...fx.input, since_ts: sinceTs });
      } else if (dbUrl) {
        report = await collectDirectCliffsReport({ connectionString: dbUrl });
      } else {
        const rootOpts = program.opts<CliOptions>();
        const cfg = config.readConfig();
        const { apiKey } = getConfig(rootOpts);
        if (!apiKey) {
          console.error("Pass --db <postgres://...>, --fixture <name>, or run 'pgai auth'.");
          process.exitCode = 1;
          return;
        }
        const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
        const instanceId = explicitInstance || (!project ? (readInstanceIdFromProject() ?? undefined) : undefined);
        if (!project && !instanceId) {
          console.error("Pass --project <id|alias>, --instance <uuid>, or --db <postgres://...>.");
          process.exitCode = 1;
          return;
        }
        report = await withCliAbortSignal((signal) =>
          collectMonitoringCliffsReport({
            apiKey,
            apiBaseUrl,
            project,
            instanceId,
            orgId: configOrgIdForBody(apiKey, cfg.orgId),
            historyDays: 7,
            sinceTs,
            asOf: asOfMs,
            signal,
          }),
        );
      }
      if (report.warnings && report.warnings.length > 0) {
        for (const w of report.warnings) {
          console.error(`Warning: ${w}`);
        }
      }
      const sim = simulateUpgrade(report.items, report.target.pg_major, targetPg);
      if (jsonOut) {
        const snapshot =
          report.is_historical_snapshot || report.warnings
            ? { data_as_of_ms: report.data_as_of_ms, is_historical_snapshot: report.is_historical_snapshot, snapshot_note: report.snapshot_note, warnings: report.warnings }
            : {};
        console.log(JSON.stringify({ ...sim, ...snapshot }, null, 2));
      } else {
        if (report.is_historical_snapshot && report.snapshot_note) {
          console.log(report.snapshot_note);
        }
        console.log(renderUpgradeSimulation(sim));
      }
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = cliffsErrorExitCode(err);
    }
  });

const mon = program.command("mon").description("monitoring services management");

sharedDeployOptions(withOrgOptions(mon.command("deploy")), 20, "instance name (default: host[:port]/database)",
  "the box's region on its cloud (default: the database's region when that cloud has it; see below)",
  "where the monitoring box runs: aws or hetzner (default: the database's cloud, else aws)")
  .description("deploy PostgresAI Cloud monitoring for a database: prepare it, start monitoring (shared machine for Starter/14-day free trial, or a dedicated Scale box), print Database health and dashboards")
  .option("--plan <plan>", "monitoring plan: starter ($16/mo), growth ($128/mo, shared machine), or scale ($512/mo, dedicated box) — all include a 14-day free trial with no card required; not yet supported for AWS PrivateLink")
  .option("--provider <provider>", "generic (direct PostgreSQL URL; alias: self-managed) | clickhouse | rds | supabase (default: detected from the host)")
  .option("--clickhouse-key <id:secret>", "ClickHouse Cloud API key (Basic Service API Reader) for CPU, memory and disk; or CLICKHOUSE_KEY_ID + CLICKHOUSE_KEY_SECRET")
  .option("--self-hosted", "run the monitoring stack on this machine (mon local-install) instead of PostgresAI Cloud")
  .option("--reset-password", "the monitoring role exists and its password is lost: set a new one (admin URL; refused while another database on the server is monitored)")
  .option("--monitoring-user <name>", "monitoring role to create or use (not over AWS PrivateLink, which uses postgres_ai_mon)", DEFAULT_MONITORING_USER)
  .option("--coupon <code>", "promotion code for the organization's monitoring subscription (applies when it is first created)")
  .option("--vcpus <n>", "vCPUs of the database server; without it there is no AAS (database load) data (asked at a terminal; Supabase: from the project's compute size)")
  .option("--supabase-project <name|project-id>", "the Supabase project to monitor (its exact name, or its project ID), instead of a URL; implies --provider supabase")
  .option("--pg-monitor", "Supabase: opt out of Database Token Access and create a least-privilege postgres_ai_mon role (requires full Supabase OAuth access)")
  .option("--confirm-ssl-enforcement", "Supabase: confirm enabling project-wide SSL enforcement for Database Token Access")
  .option("--ip-first", "reserve the monitoring box's IP and stop before the box: the IP is kept for a week, so you can allow it on the database and continue the deploy afterwards with --ip-allowed (PostgresAI Cloud only); on the shared monitoring machine, prints the fixed IPv4/IPv6 allowlist without requiring a URL")
  .option("--ip-allowed", "the database now allows the reserved IP: create the box with it")
  .option("--privatelink", "RDS: monitor over AWS PrivateLink (the instance is not publicly accessible; default: decided from AWS or public DNS)")
  .option("--no-privatelink", "RDS: monitor directly (the instance is publicly accessible)")
  .option("--vpce-service <name>", "RDS over PrivateLink: the stack's VpceServiceName output, when this machine can't read it from AWS")
  .option("--host-stats", "RDS over PrivateLink: also host CPU, memory, disk and IOPS, through a read-only role the stack creates")
  .option("--host-stats-role <arn>", "RDS over PrivateLink: the stack's HostStatsRoleArn output, when not read from AWS (implies --host-stats)")
  .option("--aws-profile <name>", "RDS: the aws CLI profile that reads the instance and its stack, read-only (default: the aws CLI's own)")
  .option("--no-aws", "RDS: do not use the aws CLI on this machine")
  .option("--terraform", "RDS over PrivateLink: write the stack as a Terraform module (./postgresai-privatelink-<instance>/) instead of the CloudFormation link")
  .addHelpText("after", [
    "",
    "Steps (each skipped when already done; safe to re-run): sign in, prepare the database",
    "(an admin URL creates the postgres_ai_mon role; otherwise the SQL is printed), start",
    "monitoring, wait, print Database health (health_url) and dashboards (console_url on the",
    "shared machine; Grafana dashboard_url on a dedicated box). The first checkup runs at",
    "first_checkup_eta at the earliest (3 minutes after it is ready), once every target has",
    "data (at most 30 minutes).",
    "",
    "Shared monitoring machine (Starter / 14-day free trial): new organizations start with a",
    "14-day free trial on the Starter plan (no card required) on PostgresAI's shared monitoring",
    "machine, with native Console dashboards (console_url) and fixed IPv4/IPv6 egress addresses.",
    "TLS is required on the shared machine (use sslmode=require or verify-full; sslmode=disable,",
    "allow, and prefer are rejected). Run `pgai mon deploy --ip-first` (with or without a URL)",
    "to print the shared allowlist (step \"allow_shared\"; exits 0 without a URL, exit 3 with a URL)",
    "before connecting. Pass --plan scale to deploy a dedicated monitoring box instead (not yet",
    "supported for AWS PrivateLink).",
    "",
    "Where a dedicated box runs (--plan scale or Scale orgs): the platform decides, as the console does, and deploy prints it before the",
    "price (\"Monitoring box: AWS, us-east-2 (same region as your database)\"). Without --cloud and",
    "--location: the database's cloud and region (a Supabase project's region, an RDS, Aurora, EC2,",
    "Neon or Supabase pooler host), else AWS us-east-1. --location is a region of that cloud; a cloud",
    "that is not available, or a location it does not have, is refused before anything is created.",
    "Without --yes, deploy asks before it creates a box in PostgresAI Cloud, free or billed: \"Deploy",
    "<db> here? [y]es / [c]hoose another location / [N]o\" (with --cloud/--location: \"Deploy <db> on",
    "<cloud>, <location>? [y/N]\"). Not at a terminal (piped, --json, agents) it stops (exit 3) with the",
    "place, the price and the choices (\"choices\" in the JSON result): re-run with --yes, and with",
    "--cloud/--location to pick another place.",
    "",
    "Network: the database must be reachable from this machine (except for --ip-first, Supabase, or",
    "AWS PrivateLink). On the shared machine, allow the fixed IPv4/IPv6 addresses shown by --ip-first",
    "(step \"allow_shared\") and connect over TLS (sslmode=require or verify-full). For a dedicated",
    "box, the box connects from its own static IP,",
    "shown before the box is created when PostgresAI can't reach the database the way an IP allowlist",
    "refuses (timeout, refused, no pg_hba.conf entry), or with --ip-first: deploy then stops at the",
    "IP (\"step\":\"allow_ip\" with ip, cidr, host, port, reserved_until; exit 3 when not at a terminal).",
    "Allow it on the database, then re-run with --ip-allowed (at a terminal: Enter). The IP is held",
    "7 days and stays the box's for its life. If the box still can't connect, it waits up to",
    "90 minutes, then is removed and the IP kept: allow it and re-run with --ip-allowed.",
    "",
    "Amazon RDS that is not publicly accessible: over AWS PrivateLink (nothing becomes public, no",
    "port is opened). Run deploy anywhere (where it can't reach the database, it saves the setup SQL",
    "to run where the database is reachable, and the box checks it). It reads the instance",
    "with the aws CLI when it can (read-only: the profile it uses is printed; --aws-profile picks one,",
    "--no-aws skips it), else asks public DNS; --privatelink / --no-privatelink decide instead. Then:",
    "the price, a CloudFormation link that creates the stack in your AWS account (filled in with what",
    "AWS said; --terraform writes the same as Terraform), the monitoring role, and the box on AWS in the",
    "RDS's region. At a terminal deploy waits up to 30 minutes for the stack (any name: it is found by",
    "its RDS; with several, you pick one), or without AWS asks for its VpceServiceName;",
    "elsewhere it stops (exit 3, \"step\":\"privatelink_stack\" with cfn_url): create the stack,",
    "then re-run (with --vpce-service <VpceServiceName> when AWS is not read here). When the URL's",
    "user can't create the role, or this machine can't reach the database, the SQL and credentials",
    "are written locally with 0600 permissions (\"step\":\"prepare_db\" with sql_file, env_file,",
    "nonce; no secrets on stdout): run sql_file as the master user in that database, then re-run",
    "pgai mon deploy (env_file is loaded automatically, or pass PGAI_MON_PASSWORD and PGAI_MON_NONCE). Aurora and RDS Proxy: not over PrivateLink.",
    "Any database can also be monitored from this machine with --self-hosted.",
    "",
    "Billing is per Postgres cluster observed: another database in a cluster the organization already",
    "monitors is included. Once the URL is checked, deploy shows the price (or \"free (N of M free slots)\"). A billed",
    "box is provisioned only when accepted: at the prompt above, or with --yes. With no payment method",
    "it stops (exit 3) and names the console page to add one. --coupon applies a promotion code.",
    "",
    "Supabase: defaults to Supabase Database Token Access (minimal read-only OAuth app; no database",
    "role created and no Secrets:read scope). Requires Postgres 17.6.1.081+ and project-wide SSL",
    "enforcement (pass --confirm-ssl-enforcement for non-interactive runs, or --pg-monitor to use the",
    "least-privilege postgres_ai_mon role instead with zero table-data access and SSL unchanged).",
    "The first time, the organization connects Supabase: deploy opens the consent page in the browser",
    "(the link is printed too, to open it elsewhere; \"auth_url\" in the JSON event) and waits for the",
    "approval, up to 10 minutes. With --wait 0, and for agents, it stops there (exit 3) with the link in \"next\".",
    "No URL needed: pgai mon deploy --provider supabase lists the projects of the connected",
    "Supabase organization to pick one at a terminal; --supabase-project <name|project-id> picks it",
    "for agents and scripts. Without either, and not at a terminal, it stops (exit 3) with the list",
    "(\"projects\" in the JSON result). Paused and not-ready projects are listed but can't be",
    "picked; an already-monitored one returns its monitoring.",
    "",
    "Exit codes: 0 ready (or in progress with --no-wait), 1 failed, 3 action required (see",
    "\"next\"), also when the wait ends before the box is ready.",
    "",
    "JSON output (--json): stdout is the result; stderr is one JSON event a",
    "line: the steps, and {\"event\":\"log\",\"level\":\"error\"|\"warn\"|\"info\"|\"debug\",\"message\":...}",
    "for any other text (an error, a warning, --debug); \"source\":\"mon local-install\" for that",
    "child's lines (the logins it prints are masked: pgai mon show-grafana-credentials shows them).",
    "The last event of a run is {\"event\":\"done\",\"status\":...,\"next\":...}; not after Ctrl-C (exit 130)",
    "or an error in the options or --org before the run starts (an error event, exit 1).",
    "",
    "Environment: PGAI_API_KEY (instead of signing in), PGAI_MON_PASSWORD (the password of",
    "postgres_ai_mon when the role already exists; it is checked, never changed; not needed",
    "for another database on a server PostgresAI already monitors for the org, with",
    "sslmode=require or verify-* in the URL: PostgresAI fills in the password it keeps, over TLS only),",
    "PGPASSWORD (the password for a URL without one),",
    "CLICKHOUSE_KEY_ID + CLICKHOUSE_KEY_SECRET (instead of --clickhouse-key),",
    "PGAI_MON_NONCE (RDS over PrivateLink: with PGAI_MON_PASSWORD, overrides the saved env_file; see above).",
    "",
    "Examples:",
    "  pgai mon deploy --ip-first",
    "  pgai mon deploy 'postgresql://postgres:<password>@<host>:5432/postgres?sslmode=require'",
    "  pgai mon deploy '<url>' --plan scale --cloud hetzner --location nbg1",
    "  pgai mon deploy 'postgresql://postgres:<password>@<host>.pg.clickhouse.cloud:5432/postgres?sslmode=require'",
    "  CLICKHOUSE_KEY_ID=... CLICKHOUSE_KEY_SECRET=... pgai mon deploy '<url>'",
    "  pgai mon deploy --provider supabase",
    "  pgai mon deploy --supabase-project <name|project-id> --yes --json",
    "  pgai mon deploy 'postgresql://postgres@db.<project-ref>.supabase.co:5432/postgres'",
    "  pgai mon deploy '<url>' --self-hosted",
    "  pgai mon deploy 'postgresql://postgres:<password>@<instance>.<id>.<region>.rds.amazonaws.com:5432/app'",
    "  pgai mon deploy '<rds-url>' --yes --json --vpce-service com.amazonaws.vpce.<region>.vpce-svc-<id>",
  ].join("\n"))
  .action((urlArg: string | undefined, opts: ConnectOpts, cmd: Command) => {
    // The URL is the argument or --db-url (not needed for a Supabase project, postgresai#438,
    // or for --ip-first to print the shared monitoring machine allowlist):
    // without any, Commander's own error for a missing argument.
    const supabase = providerArg(opts.provider) === "supabase" || (!opts.provider && !!opts.supabaseProject?.trim());
    const ipFirstNoUrl = !!opts.ipFirst && !opts.selfHosted && !supabase;
    if (!urlArg?.trim() && !opts.dbUrl?.trim() && !supabase && !ipFirstNoUrl) {
      return cmd.error("error: missing required argument 'database-url' (or --provider supabase to pick a Supabase project)");
    }
    return runConnect(urlArg, opts);
  });

const interactive = (json?: boolean) => !!process.stdin.isTTY && !!process.stdout.isTTY && !json;

/** JSON output: the rule both deploy commands follow (lib/deploy-surface). */
function jsonOutput(json?: boolean): boolean {
  return deployJsonOutput(json);
}

withOrgOptions(program.command("init"))
  .description("first run for a person at a terminal: sign in, ask for the database URL, then pgai mon deploy")
  .option("--json", "JSON output (init is interactive: prints the pgai mon deploy command to use instead)")
  .action(async (opts: { json?: boolean } & OrgOptions) => {
    const authState = await ensureInitAuth(interactive(opts.json), {
      signedIn: () => !!cloudApi().apiKey,
      login: () => runAuthLogin({ continueAfterLogin: true }),
    });
    if (authState === "non-interactive") {
      return emitConnect({ status: "action_required", provider: "self-managed", name: "", next: "pgai init is for a person at a terminal; agents and scripts: pgai mon deploy <database-url>" }, opts.json);
    }
    if (authState !== "ready") return emitConnect({ status: "action_required", provider: "self-managed", name: "", next: "Sign in: pgai auth login, then re-run pgai init" });
    // Login can introduce a global token; enforce org selection again with the new credential.
    try {
      setActiveOrgScope(requireOrgScope(opts, cloudApi().apiKey));
    } catch (err) {
      if (!(err instanceof OrgScopeError)) throw err;
      return emitConnect({ status: "action_required", provider: "self-managed", name: "", next: `${err.message}\nRe-run: pgai init --org <alias> (pgai orgs lists them)` });
    }
    process.exitCode = 130; // Ctrl-C / Ctrl-D at a prompt; runConnect sets the real code
    // The URL carries the admin password: not shown, as the key (deploy prints it masked).
    const url = (await questionHidden("Database URL (postgresql://...; not shown): ")).trim();
    const needsKey = !!parseUrl(url) && detectCloudProvider(url) === "clickhouse" && !parseClickhouseKey(undefined, process.env);
    const clickhouseKey = needsKey ? (await questionHidden("ClickHouse Cloud API key <key-id>:<key-secret> for CPU, memory and disk (not shown; Enter to skip): ")).trim() : "";
    // An open prompt would take the first Ctrl-C while deploy waits for the box.
    closeReadline();
    await runConnect(url, { clickhouseKey: clickhouseKey || undefined });
  });

// Tests shorten the poll; people never need to.
const monPollMs = (): number => {
  const v = Number.parseInt(process.env.PGAI_DEPLOY_POLL_MS ?? "", 10);
  return Number.isFinite(v) && v > 0 ? v : 15_000;
};

const monInstances = mon.command("instances").description("monitoring instances in PostgresAI Cloud (pgai mon deploy)");

withOrgOptions(monInstances.command("list"))
  .description("list the organization's monitoring instances")
  .option("--json", "JSON output")
  .option("--debug", "print HTTP requests (secrets masked)")
  .action(async (opts: { json?: boolean; debug?: boolean }) => {
    try {
      printResult(await listInstances(cloudApi(opts.debug)), opts.json);
    } catch (err) {
      failCloud(err, opts.json);
    }
  });

withOrgOptions(monInstances.command("watch <id-or-name>"))
  .alias("status")
  .description("follow a monitoring instance until it is ready (or failed), then show it with the next action")
  .option("--wait <minutes>", "how long to follow it (0 = show it now)", "20")
  .option("--no-wait", "show it now (the same as --wait 0)")
  .option("--json", "JSON output: one result on stdout, progress on stderr")
  .option("--debug", "print HTTP requests (secrets masked)")
  .action(async (ref: string, opts: { wait?: string | boolean; json?: boolean; debug?: boolean }) => {
    try {
      const deadline = Date.now() + waitMinutes(opts.wait, 20) * 60_000;
      const api = cloudApi(opts.debug);
      let row = await findInstance(api, ref);
      const undetach = detachOnCtrlC(`pgai mon instances watch ${row.id}`);
      try {
        row = await waitForInstance(api, row, { deadline, pollMs: monPollMs(),
          onState: (status) => { if (!jsonOutput(opts.json)) console.error(`Monitoring box: ${boxWords(status)}`); } });
      } finally {
        undetach();
      }
      // A PrivateLink box (postgresai#454): no public IP, and one not ready says why before what to do.
      emitConnect(await instanceResult(api, row), opts.json);
    } catch (err) {
      failCloud(err, opts.json);
    }
  });

withOrgOptions(monInstances.command("delete <id-or-name>"))
  .description("stop monitoring a database and delete its monitoring box")
  .option("-y, --yes", "do not ask for confirmation")
  .option("--json", "JSON output")
  .option("--debug", "print HTTP requests (secrets masked)")
  .action(async (ref: string, opts: { yes?: boolean; json?: boolean; debug?: boolean }) => {
    try {
      const api = cloudApi(opts.debug);
      const row = await findInstance(api, ref, { live: true });
      if (!opts.yes && !(interactive(opts.json) && /^y/i.test(await question(`Stop monitoring ${row.name} and delete its monitoring box? (y/N): `)))) {
        return emitConnect(deleteNotConfirmed(row), opts.json);
      }
      emitConnect(await deleteInstance(api, row), opts.json);
    } catch (err) {
      failCloud(err, opts.json);
    }
  });

withOrgOptions(monInstances.command("set <id-or-name>"))
  .description("change a monitoring instance: the database server's vCPUs, which AAS (database load) needs")
  .requiredOption("--vcpus <n>", "vCPUs of the database server (1 to 1024)")
  .option("--json", "JSON output (the default when stdout is not a terminal)")
  .option("--debug", "print HTTP requests (secrets masked)")
  .action(async (ref: string, opts: { vcpus: string; json?: boolean; debug?: boolean }) => {
    const json = deployJsonOutput(opts.json);
    try {
      const vcpus = vcpusArg(opts.vcpus)!;
      const r = await setInstanceVcpus(cloudApi(opts.debug), ref, vcpus);
      if (r.status === "action_required") {
        printResult(r, json);
        process.exitCode = DEPLOY_EXIT.action_required;
        return;
      }
      if (json || !("vcpus" in r)) printResult(r, true);
      else console.log(`${r.name}: ${r.vcpus} vCPUs${r.changed ? ` (was ${r.previous_vcpus ?? "not set"})` : ""}. ${r.next}.`);
    } catch (err) {
      failCloud(err, json);
    }
  });

// `help` is intentionally NOT the default command: making it default causes
// Commander to route any unmatched token (e.g. `pgai sdfasdf`) to this action
// as an excess positional argument, producing a misleading "too many arguments
// for 'help'" error. With no default command, Commander instead emits its
// standard `error: unknown command '<x>'` on stderr and exits non-zero. The
// bare-`pgai` nicety (show help, exit 0) is preserved explicitly at the parse
// entrypoint below.
program.command("help").description("show help").action(() => {
  program.outputHelp();
});

mon
  .command("local-install")
  .description("install local monitoring stack (generate config, start services)")
  .addHelpText(
    "after",
    [
      "",
      "Networking:",
      "  Compose enables IPv6 on the project's default network so containers can",
      "  reach IPv6-only databases (e.g. Supabase free-tier db.<ref>.supabase.co).",
      "  Override on hosts whose Docker daemon cannot create an IPv6 network:",
      "      PGAI_ENABLE_IPV6=false   (accepted: true|false|yes|no, lowercase)",
      "",
    ].join("\n"),
  )
  .option("--demo", "demo mode with sample database", false)
  .option("--api-key <key>", "Postgres AI API key for automated report uploads")
  // Plain options, deliberately NOT withOrgOptions: that would demand an org for
  // `--demo` and for the no-API-key install, neither of which registers
  // anything. The requirement is enforced where registration actually happens.
  .option("--org <alias>", `organization alias (or ${ORG_ENV}); required to register with a global token`)
  .option("--org-id <id>", `organization id (or ${ORG_ID_ENV}); alternative to --org`)
  .option("--db-url <url>", "PostgreSQL connection URL to monitor (or PGAI_DB_URL)")
  .option("--password-url <url>", "HTTP(S) URL returning ephemeral DB password (or PGAI_PASSWORD_URL)")
  .option("--tag <tag>", "Docker image tag to use (e.g., 0.14.0, 0.14.0-dev.33)")
  .option("--project <name>", "Docker Compose project name (default: postgres_ai)")
  .option(
    "--instance-id <uuid>",
    "adopt a console-provisioned monitoring instance instead of self-registering a new one (set automatically by the provisioning flow; PGAI_INSTANCE_ID env also works)"
  )
  .option(
    "--vcpus <n>",
    "source DB vCPU count used for AAS zone thresholds (PGAI_VCPUS env also works). Omit or 0 = unknown: the platform keeps the value it stamped at provision time. An explicit non-zero value overwrites the stored one; changing it re-arms the AAS backfill."
  )
  // Declared before --no-instance-jobs on purpose: commander only forces the
  // default to `true` when the negated form is declared ALONE. Declaring the
  // positive one first keeps the default `undefined`, which is what "this run
  // expresses no opinion, leave .env alone" needs.
  .option(
    "--instance-jobs",
    "enable the instance-jobs compose profile (outbound collection channel; PGAI_INSTANCE_JOBS env also works). Writes COMPOSE_PROFILES into the stack .env, so every later mon command covers the container"
  )
  .option("--no-instance-jobs", "disable the instance-jobs compose profile and remove its container")
  // Positive form first, as for --instance-jobs: no flag leaves .env alone.
  .option("--grafana", "run Grafana (the default); undoes an earlier --no-grafana")
  .option("--no-grafana", "leave Grafana out of the stack (writes GRAFANA_SCALE=0 into .env; pgai-mon, the reporter and instance-jobs do not need it)")
  // Run by the image's first-boot unit and the deploy (postgres_ai-ansible#43).
  // Visible on purpose: the image bake reads this help to learn that the CLI
  // can prestart (images/bake.yml), so hiding them turns the feature off.
  .option(
    "--prestart",
    "for PostgresAI-managed images only: at first boot, start storage, Grafana and self-monitoring with fresh secrets, ports on 127.0.0.1, no target, no API calls",
    false,
  )
  .option(
    "--continue-prestarted",
    "for PostgresAI-managed images only: finish an install on a stack started by --prestart, recreating only what changed",
    false,
  )
  .option("-y, --yes", "accept all defaults and skip interactive prompts", false)
  .action(async (opts: { demo: boolean; apiKey?: string; dbUrl?: string; passwordUrl?: string; tag?: string; project?: string; instanceId?: string; vcpus?: string; instanceJobs?: boolean; grafana?: boolean; prestart: boolean; continuePrestarted: boolean; yes: boolean; org?: string; orgId?: string }) => {
    // Get apiKey from global program options (--api-key is defined globally)
    // This is needed because Commander.js routes --api-key to the global option, not the subcommand's option
    const globalOpts = program.opts<CliOptions>();
    // `pgai mon deploy --self-hosted` passes the monitoring URL and key here, never
    // in argv. PGAI_API_KEY alone (agents export it) must not reach --demo.
    let apiKey = opts.apiKey || globalOpts.apiKey || (process.env.PGAI_DB_URL ? process.env.PGAI_API_KEY : undefined);
    opts.dbUrl ??= process.env.PGAI_DB_URL;

    console.log("\n=================================");
    console.log("  PostgresAI monitoring local install");
    console.log("=================================\n");
    console.log("This will install, configure, and start the monitoring system\n");

    // Ensure we have a project directory with docker-compose.yml even if running from elsewhere
    const { projectDir, instancesFile: instancesPath } = await resolveOrInitPaths();
    console.log(`Project directory: ${projectDir}\n`);

    // --prestart is checked before anything is written: a refused run changes nothing.
    if (opts.prestart) {
      const identity = opts.instanceId || process.env.PGAI_INSTANCE_ID || opts.instanceJobs !== undefined
        || (process.env.PGAI_INSTANCE_JOBS ?? "").trim() !== "" || opts.project;
      if (opts.demo || opts.dbUrl || apiKey || opts.continuePrestarted || identity) {
        console.error("✗ --prestart starts the stack without a target or an identity: it cannot be combined with --demo, --db-url, --api-key, --instance-id, --project, --instance-jobs or --continue-prestarted (or PGAI_INSTANCE_ID / PGAI_INSTANCE_JOBS)");
        process.exitCode = 1;
        return;
      }
      const refusal = prestartRefusal(projectDir);
      if (refusal) {
        console.error(`✗ ${refusal}. Nothing was changed.`);
        process.exitCode = 1;
        return;
      }
    }

    // An install still on the old pgwatch + VictoriaMetrics stack. A running
    // one is switched by `mon update`, which keeps it up; this command would
    // rewrite .env under it. A stopped one is switched by this run.
    const oldCompose = readComposeText(projectDir);
    const fromOldStack = composeDefinesService(oldCompose, OLD_STACK_KEYSTONE);
    if (fromOldStack && (await composeServiceRunning(projectDir, OLD_STACK_KEYSTONE)) === true) {
      console.error("✗ The old pgwatch + VictoriaMetrics stack is running here. Switch it to pgai-mon with");
      console.error("  'postgresai mon update', or stop it first ('postgresai mon stop'). Nothing was changed.");
      process.exitCode = 1;
      return;
    }

    // Save project name to .pgwatch-config if provided (used by reporter container)
    if (opts.project && !applyProjectName(projectDir, opts.project)) {
      process.exitCode = 1;
      return;
    }

    // Update .env with custom tag if provided
    const envFile = path.resolve(projectDir, ".env");

    // Build .env content. Managed keys are rewritten; every other key/comment
    // the operator (or ansible) put there is preserved - see buildLocalInstallEnv.
    // Note: PGAI_TAG is intentionally NOT preserved - the CLI version should always match Docker images.
    const existingEnv = fs.existsSync(envFile) ? fs.readFileSync(envFile, "utf8") : "";

    // Capture the OLD (deployed) tag BEFORE we rewrite PGAI_TAG below, so the
    // compose-refresh backup is labeled with the version being upgraded FROM.
    const previousTagMatch = existingEnv.match(/^PGAI_TAG=(.+)$/m);
    const previousTag: string | null = previousTagMatch ? previousTagMatch[1].trim() : null;

    // Priority: CLI --tag flag > package version
    // Note: We intentionally do NOT use process.env.PGAI_TAG here because Bun auto-loads .env files,
    // which would cause stale .env values to override the CLI version. The CLI version should always
    // match the Docker images. Users can override with --tag if needed.
    const imageTag = opts.tag || pkg.version;

    // Does this run want the outbound collection channel? postgresai#381.
    const instanceJobsRequest = resolveInstanceJobsRequest(
      opts.instanceJobs,
      process.env.PGAI_INSTANCE_JOBS,
    );
    if (instanceJobsRequest.error) {
      console.error(`✗ ${instanceJobsRequest.error}`);
      process.exitCode = 1;
      return;
    }
    const instanceJobs = instanceJobsRequest.enabled;

    const { content: envContent, preservedKeys } = buildLocalInstallEnv(
      existingEnv,
      imageTag,
      opts.instanceId || process.env.PGAI_INSTANCE_ID || null,
      path.resolve(projectDir, ".pgwatch-config"),
      instanceJobs,
      opts.demo ? true : undefined,
      opts.grafana,
    );
    const oldEnvBackup = fromOldStack ? backupOldStackEnv(projectDir, existingEnv, previousTag) : null;
    writeEnvFile(envFile, envContent);
    const grafanaOn = grafanaEnabled(parseEnvValue(envContent, GRAFANA_SCALE_KEY));
    if (preservedKeys.length > 0) {
      console.log(`Preserved existing .env settings: ${preservedKeys.join(", ")}\n`);
    }

    // Non-git upgrade safety: bring the CLI-owned compose up to the target version,
    // which is what switches an old pgwatch + VictoriaMetrics install to pgai-mon.
    // Compares deployed compose CONTENT against the target, so it's correct even
    // though PGAI_TAG was just rewritten above. No-op for git checkouts / when current.
    // Pass the OLD tag (captured before the .env rewrite) so the backup is labeled
    // with the version we're upgrading FROM, not the new one.
    await refreshBundledComposeIfStale(projectDir, previousTag);
    // The old stack's compose text when this run switches the install.
    let switchedFrom: string | null = null;
    if (fromOldStack) {
      if (!composeDefinesService(readComposeText(projectDir), PGAI_MON_SERVICE)) {
        console.error("✗ docker-compose.yml is still the old pgwatch + VictoriaMetrics stack's; this CLI runs pgai-mon.");
        console.error("  Re-run this command once the new compose file can be fetched.");
        process.exitCode = 1;
        return;
      }
      switchedFrom = oldCompose;
    }

    if (opts.tag) {
      console.log(`Using image tag: ${imageTag}\n`);
    }

    // Validate conflicting options
    if (opts.demo && opts.dbUrl) {
      console.error("⚠ Both --demo and --db-url provided. Demo mode includes its own database.");
      console.error("⚠ The --db-url will be ignored in demo mode.\n");
      opts.dbUrl = undefined;
    }

    if (opts.demo && apiKey) {
      console.error("✗ Cannot use --api-key with --demo mode");
      console.error("✗ Demo mode is for testing only and does not support API key integration");
      console.error("\nUse demo mode without API key: postgres-ai mon local-install --demo");
      console.error("Or use production mode with API key: postgres-ai mon local-install --api-key=your_key");
      process.exitCode = 1;
      return;
    }

    if (opts.prestart) {
      await runPrestart(projectDir, instancesPath, imageTag);
      return;
    }

    // A stack started by --prestart is taken as it is; any other running
    // stack still refuses, so a plain re-run never reconfigures a live box.
    const onPrestarted = opts.continuePrestarted && fs.existsSync(path.join(projectDir, PRESTARTED_MARKER));
    if (opts.continuePrestarted && !onPrestarted) {
      console.log("(this stack was not started with --prestart: installing as usual)\n");
    }

    // Check if containers are already running. A stack with a service
    // missing, stopped, restarting or unhealthy is installed over instead, so
    // a re-run recovers a failed install.
    const { running, containers } = checkRunningContainers(projectDir);
    // A Grafana that --grafana turns on is missing until the scoped `up`
    // below starts it: that is no reason to recreate every other container.
    const problems = (running && !onPrestarted ? stackProblemsNow(projectDir) : null)
      ?.filter((p) => !(opts.grafana === true && p === "grafana: missing")) ?? null;
    if (problems && problems.length > 0) {
      console.log(`Monitoring services are not all running and healthy (${problems.join(", ")}): installing over them\n`);
    } else if (running && !onPrestarted) {
      console.error(`⚠ Monitoring services are already running: ${containers.join(", ")}`);
      if (opts.grafana === undefined) console.log("Use 'postgres-ai mon restart' to restart them\n");
      // This path returns without any `up`, so a profile change written to
      // .env moments ago would never reach the stack -- which is how a
      // re-deploy over a running box silently leaves the channel off.
      if (!(await applyInstanceJobsProfile(projectDir, instanceJobs))) process.exitCode = 1;
      // The same for --grafana / --no-grafana: GRAFANA_SCALE is in .env by
      // now, and `up` scales the service to it (removing the container at 0).
      if (opts.grafana !== undefined) {
        await ensureComposeGrafanaPassword(projectDir);
        if ((await runCompose(["up", "-d", "--no-deps", "grafana"])) !== 0) {
          console.error(`✗ Could not ${opts.grafana ? "start" : "remove"} Grafana`);
          process.exitCode = 1;
        } else {
          console.log(opts.grafana ? "✓ Grafana is running" : "✓ Grafana is removed (GRAFANA_SCALE=0 in .env)");
        }
      }
      return;
    }

    // Step 1: API key configuration (only in production mode)
    if (!opts.demo) {
      console.log("Step 1: Postgres AI API Configuration (Optional)");
      console.log("An API key enables automatic upload of PostgreSQL reports to Postgres AI\n");

      if (apiKey) {
        console.log("Using API key provided via --api-key parameter");
        config.writeConfig({ apiKey });
        if (!applyApiKey(projectDir, apiKey, globalOpts)) {
          process.exitCode = 1;
          return;
        }
      } else if (opts.yes) {
        // Auto-yes mode without API key - skip API key setup
        console.log("Auto-yes mode: no API key provided, skipping API key setup");
        console.error("⚠ Reports will be generated locally only");
        console.log("You can add an API key later with: postgres-ai add-key <api_key>\n");
      } else {
        const answer = await question("Do you have a Postgres AI API key? (Y/n): ");
        const proceedWithApiKey = !answer || answer.toLowerCase() === "y";

        if (proceedWithApiKey) {
          while (true) {
            const inputApiKey = await question("Enter your Postgres AI API key: ");
            const trimmedKey = inputApiKey.trim();

            if (trimmedKey) {
              config.writeConfig({ apiKey: trimmedKey });
              if (!applyApiKey(projectDir, trimmedKey, globalOpts)) {
                process.exitCode = 1;
                return;
              }
              apiKey = trimmedKey;  // Update for later use in registerMonitoringInstance
              break;
            }

            console.error("⚠ API key cannot be empty");
            const retry = await question("Try again or skip API key setup, retry? (Y/n): ");
            if (retry.toLowerCase() === "n") {
              console.error("⚠ Skipping API key setup - reports will be generated locally only");
              console.log("You can add an API key later with: postgres-ai add-key <api_key>\n");
              break;
            }
          }
        } else {
          console.error("⚠ Skipping API key setup - reports will be generated locally only");
          console.log("You can add an API key later with: postgres-ai add-key <api_key>\n");
        }
      }
    } else {
      console.log("Step 1: Demo mode - API key configuration skipped");
      console.log("Demo mode is for testing only and does not support API key integration\n");
    }

    // Step 2: Add PostgreSQL instance (if not demo mode)
    if (!opts.demo) {
      console.log("Step 2: Add PostgreSQL Instance to Monitor\n");

      // Clear instances.yml in production mode (start fresh)
      const { instancesFile: instancesPath, projectDir } = await resolveOrInitPaths();
      const emptyInstancesContent = "# PostgreSQL instances to monitor\n# Add your instances using: postgres-ai mon targets add\n\n";
      fs.writeFileSync(instancesPath, emptyInstancesContent, "utf8");
      console.log(`Instances file: ${instancesPath}`);
      console.log(`Project directory: ${projectDir}\n`);

      if (opts.dbUrl) {
        console.log("Using database URL provided via --db-url parameter");
        console.log(`Adding PostgreSQL instance from: ${maskConnectionString(opts.dbUrl)}\n`);

        // Same path as `mon targets add`, so ClickHouse host metrics are set up too;
        // the stack is started below, so nothing is applied here.
        const connStr = opts.dbUrl;
        const passwordUrl = (opts.passwordUrl ?? process.env.PGAI_PASSWORD_URL ?? "").trim() || undefined;
        const saved = await addTarget(instancesPath, projectDir, connStr, undefined, process.env, { apply: false, passwordUrl });
        if (!saved) {
          console.error("✗ The monitoring target was not saved");
          process.exitCode = 1;
          return;
        }
        console.log();

        if (passwordUrl) {
          console.log("Skipping pre-start connection test (ephemeral password will be fetched from password_url once instance-jobs starts)\n");
        } else {
          // Test connection
          console.log("Testing connection to the added instance...");
          {
            let testClient: InstanceType<typeof Client> | null = null;
            try {
              const testUrl = testConnectionUrl(connStr, saved);
              warnIfLaxSslmode(testUrl);
              warnIfTransactionPoolerPort(testUrl);
              testClient = new Client(buildClientConfig(testUrl, { connectionTimeoutMillis: 10000 }));
              await testClient.connect();
              const result = await testClient.query("select version();");
              console.log("✓ Connection successful");
              console.log(`${result.rows[0].version}\n`);
            } catch (error) {
              const message = error instanceof Error ? error.message : String(error);
              console.error(`✗ Connection failed: ${message}\n`);
            } finally {
              if (testClient) await testClient.end();
            }
          }
        }
      } else if (opts.yes) {
        // Auto-yes mode without database URL - skip database setup
        console.log("Auto-yes mode: no database URL provided, skipping database setup");
        console.error("⚠ No PostgreSQL instance added");
        console.log("You can add one later with: postgres-ai mon targets add\n");
      } else {
        console.log("You need to add at least one PostgreSQL instance to monitor");
        const answer = await question("Do you want to add a PostgreSQL instance now? (Y/n): ");
        const proceedWithInstance = !answer || answer.toLowerCase() === "y";

        if (proceedWithInstance) {
          console.log("\nYou can provide either:");
          console.log("  1. A full connection string: postgresql://user:pass@host:port/database");
          console.log("  2. Press Enter to skip for now\n");

          const connStr = await question("Enter connection string (or press Enter to skip): ");

          if (connStr.trim()) {
            const saved = await addTarget(instancesPath, projectDir, connStr, undefined, process.env, { apply: false });
            if (!saved) {
              console.error("✗ The monitoring target was not saved");
              process.exitCode = 1;
              return;
            }
            console.log();

            // Test connection
            console.log("Testing connection to the added instance...");
            {
              let testClient: InstanceType<typeof Client> | null = null;
              try {
                const testUrl = testConnectionUrl(connStr, saved);
                warnIfLaxSslmode(testUrl);
                warnIfTransactionPoolerPort(testUrl);
                testClient = new Client(buildClientConfig(testUrl, { connectionTimeoutMillis: 10000 }));
                await testClient.connect();
                const result = await testClient.query("select version();");
                console.log("✓ Connection successful");
                console.log(`${result.rows[0].version}\n`);
              } catch (error) {
                const message = error instanceof Error ? error.message : String(error);
                console.error(`✗ Connection failed: ${message}\n`);
              } finally {
                if (testClient) await testClient.end();
              }
            }
          } else {
            console.error("⚠ No PostgreSQL instance added - you can add one later with: postgres-ai mon targets add\n");
          }
        } else {
          console.error("⚠ No PostgreSQL instance added - you can add one later with: postgres-ai mon targets add\n");
        }
      }
    } else {
      // Demo mode: configure instances.yml from the bundled demo template.
      //
      // Side effects:
      //   - Writes instancesPath (instances.yml next to docker-compose.yml)
      //   - If Docker previously bind-mounted instances.yml as a directory, removes it first.
      //
      // Failure modes:
      //   - Exits with code 1 if instances.demo.yml is not found in any candidate path.
      //     This is fatal because starting without a target produces empty dashboards that
      //     look like a bug rather than a misconfiguration.
      //
      // Template search order (import.meta.url is resolved at runtime, not baked in at build):
      //   1. npm layout:  dist/bin/../../instances.demo.yml  →  package-root/instances.demo.yml
      //   2. dev layout:  cli/bin/../../../instances.demo.yml →  repo-root/instances.demo.yml
      console.log("Step 2: Demo mode enabled - using included demo PostgreSQL database");
      const currentDir = path.dirname(fileURLToPath(import.meta.url));
      const demoCandidates = [
        path.resolve(currentDir, "..", "..", path.basename(buildInputs.demoInstances)), // npm: dist/bin -> package root
        path.resolve(currentDir, "..", "..", "..", buildInputs.demoInstances),         // dev: cli/bin -> repo root
      ];
      const demoSrc = demoCandidates.find(p => fs.existsSync(p));
      if (demoSrc) {
        // Remove directory artifact left by Docker bind-mounts before copying
        if (fs.existsSync(instancesPath) && fs.lstatSync(instancesPath).isDirectory()) {
          fs.rmSync(instancesPath, { recursive: true, force: true });
        }
        fs.copyFileSync(demoSrc, instancesPath);
        console.log("✓ Demo monitoring target configured\n");
      } else {
        console.error(`Error: instances.demo.yml not found — cannot configure demo target.\nSearched: ${demoCandidates.join(", ")}\n`);
        process.exit(1);
      }
    }

    // Step 3: Ensure Grafana password is configured. pgai-mon reads
    // instances.yml itself: there is no generated configuration to update.
    if (grafanaOn) console.log("Step 3: Configuring Grafana security...");
    const cfgPath = path.resolve(projectDir, ".pgwatch-config");
    const grafanaPassword = await ensureGrafanaPassword(cfgPath);

    // Step 4: Start services
    // Remove stopped containers left by "run --rm" dependencies (e.g. config-init)
    // to avoid docker-compose v1 'ContainerConfig' error on recreation.
    // Best-effort: ignore exit code — container may not exist, failure here is non-fatal.
    if (!opts.demo) {
      // A non-demo install: the demo database is not part of it.
      const profiles = readEnvValue(projectDir, "COMPOSE_PROFILES") ?? null;
      if (profileEnabled(profiles, DEMO_PROFILE)) {
        setEnvValues(projectDir, { COMPOSE_PROFILES: composeProfilesValue(profiles, false, DEMO_PROFILE) });
      }
      await removeDemoContainers(projectDir);
    }
    // The old stack's stopped containers go before the new stack starts;
    // their volumes stay.
    if (switchedFrom !== null && !(await removeOldStackContainers(projectDir, switchedFrom))) {
      process.exitCode = 1;
      return;
    }
    await runCompose(["rm", "-f", "-s", "config-init"]);
    let code2: number;
    if (onPrestarted) {
      // Plain `up -d` recreates only the services whose config changed (Grafana
      // for OAuth, pgai-mon for its store or binds) and creates the ones
      // --prestart left out. The target readers load their sources at start,
      // so any of them already running (a re-run) is recreated explicitly.
      console.log("Step 4: Applying the configuration to the prestarted stack...");
      // Readers already running (a re-run) are recreated first, so the plain
      // `up -d` after it finds them current instead of recreating them twice.
      const readersRunning = runningComposeServices(projectDir).filter((s) => TARGET_READER_SERVICES.includes(s));
      code2 = readersRunning.length > 0
        ? await runCompose(["up", "-d", "--force-recreate", "--no-deps", ...readersRunning], grafanaPassword)
        : 0;
      if (code2 === 0) code2 = await runCompose(["up", "-d"], grafanaPassword);
      // Configured now: a later run over this stack refuses again, as on any running stack.
      if (code2 === 0) {
        fs.renameSync(path.join(projectDir, PRESTARTED_MARKER), path.join(projectDir, PRESTARTED_DONE_MARKER));
      }
    } else {
      console.log("Step 4: Starting monitoring services...");
      code2 = await runCompose(["up", "-d", "--force-recreate", "--remove-orphans"], grafanaPassword);
    }
    if (code2 !== 0) {
      reportFailedServices(projectDir);
      process.exitCode = code2;
      return;
    }
    console.log("✓ Services started\n");

    // The whole-stack `up` above already covers the profile via .env, so this
    // is a no-op when the container came up. It is here for the two cases it
    // is not: a DISABLE, where the `up` above leaves the container running and
    // nothing else removes it; and a stack whose compose predates the service,
    // where the scoped up fails loudly instead of leaving the operator
    // believing the channel is on. postgresai#381.
    const instanceJobsApplied = await applyInstanceJobsProfile(projectDir, instanceJobs);
    if (!instanceJobsApplied) process.exitCode = 1;

    // Register monitoring instance with API (only if API key is configured).
    // Console-provisioned installs pass --instance-id (or PGAI_INSTANCE_ID):
    // the platform then ADOPTS the provisioned instance and tells us its real
    // project, which the reporter must upload to. Self-registration takes the
    // other branch. BOTH are awaited and persist the instance id -- the
    // container has no identity without it (issue platform-all#311).
    if (apiKey && !opts.demo) {
      // Registration calls monitoring_instance_register -> api_token_check, so a
      // global token needs an org. The token travels in the BODY here, carrying
      // none, and this used to fail with a hint naming flags the command did not
      // have -- fire-and-forget, so silently.
      let regOrgScope: OrgScope | undefined;
      if (config.isGlobalTokenValue(apiKey)) {
        try {
          const scope = resolveOrgScope({ org: opts.org, orgId: opts.orgId });
          if (scope.source === "none") {
            console.error(
              "✗ Registering this monitoring instance needs an organization: the API key is a global token."
            );
            console.error("  Pass --org <alias> or --org-id <id> (or set PGAI_ORG / PGAI_ORG_ID).");
            console.error("  Run 'pgai orgs' to list the organizations this token can reach.");
            process.exitCode = 1;
            return;
          }
          regOrgScope = scope;
        } catch (err) {
          console.error(err instanceof OrgScopeError ? err.message : String(err));
          process.exitCode = 1;
          return;
        }
      }

      const instanceId = opts.instanceId || process.env.PGAI_INSTANCE_ID;
      const plan = planMonitoringRegistration({ project: opts.project, instanceId });
      const projectName = plan.projectName;
      // `instanceId` truthy ⟺ plan.kind === "adopt"; branch on it directly so
      // TypeScript narrows instanceId to a defined string in the adopt path.
      if (instanceId) {
        const reg = await adoptAndPersist(
          projectDir,
          apiKey,
          projectName,
          instanceId,
          {
            orgScope: regOrgScope,
            apiBaseUrl: globalOpts.apiBaseUrl,
            debug: !!process.env.DEBUG,
          },
        );

        // Best-effort: arm hands-off AAS auto-collection for this adopted
        // instance. Mints a Grafana Viewer SA on the LOCAL Grafana, resolves
        // the datasource id + (cluster, node_name) labels from the pgwatch
        // config we wrote, and hands the platform a finished token via the
        // API-token RPC (v1.monitoring_instance_aas_register). Never fatal —
        // it can be enabled later by re-running local-install.
        // Skipped when adoption itself failed (reg === null): arming an
        // instance the platform did not acknowledge would hand out a Grafana
        // token for a registration that never happened. An unknown vcpus does
        // NOT skip arming (#683) — the RPC accepts 0 and keeps its own value.
        // A pgai-mon stack has no PromQL datasource for the pull path, so it is
        // armed for the instance job channel instead -- no Grafana involved --
        // and only when the instance-jobs runner is on to answer those jobs.
        const aasArming = aasArmingPath(
          readComposeText(projectDir),
          instanceJobsProfileEnabled(readComposeProfiles(projectDir)),
        );
        if ("skip" in aasArming) {
          console.error(`⚠ ${aasArming.skip}\n`);
        } else if (aasArming.path === "pull" && !grafanaOn) {
          console.error(
            "⚠ Skipping AAS auto-collection arming: it needs the local Grafana, and this stack runs without it (--no-grafana)\n"
          );
        } else if (reg === null) {
          console.error(
            "⚠ Skipping AAS auto-collection arming because instance adoption failed; it can be enabled later by re-running 'postgresai mon local-install'\n"
          );
        } else {
          const aas = await registerAasCollection(apiKey, instanceId, {
            orgScope: regOrgScope,
            grafanaPassword,
            grafanaUrl: grafanaUrl(projectDir),
            instancesPath,
            vcpus: parseVcpus(opts.vcpus ?? process.env.PGAI_VCPUS),
            path: aasArming.path,
            apiBaseUrl: globalOpts.apiBaseUrl,
            debug: !!process.env.DEBUG,
          });
          if (aas.ok) {
            // Not a bare "registered": the platform's reply says whether anything
            // can actually collect yet (#348). Most often it cannot, because
            // nothing on the generic path knows the source DB's vCPU count.
            console.log(`✓ ${aasSuccessMessage(aas)}\n`);
          } else {
            console.error(
              `⚠ AAS auto-collection not registered (${aas.reason}); it can be enabled later by re-running 'postgresai mon local-install'\n`
            );
          }
        }
      } else if (plan.kind === "error-missing-project") {
        // Legacy self-registration (no --instance-id) now requires a project
        // name: the hardcoded "postgres-ai-monitoring" default was removed, and
        // v1.monitoring_instance_register raises PT400 for a nameless legacy
        // registration. Console-provisioned installs should adopt with
        // --instance-id instead.
        console.error(
          "✗ A project name is required for self-registration (the 'postgres-ai-monitoring' default was removed). " +
            "Re-run with --project <name>, or adopt a console-provisioned instance with --instance-id <uuid>."
        );
        process.exitCode = 1;
      } else {
        // AWAITED, not fire-and-forget: the platform returns the id of the row
        // it just created, and that id exists nowhere else. Discarding it left
        // the instance-jobs container with no identity on every self-registered
        // box. registerMonitoringInstance never throws -- it returns null on
        // failure -- so awaiting cannot fail the install.
        await selfRegisterAndPersist(
          projectDir,
          apiKey,
          projectName,
          {
            apiBaseUrl: globalOpts.apiBaseUrl,
            debug: !!process.env.DEBUG,
            orgScope: regOrgScope,
          },
        );
      }
    }

    // Final summary. The instance-jobs step can have failed above without
    // aborting the install -- registration matters more than the channel and
    // must still run -- so the banner must not then claim an unqualified
    // success. The exit code is already 1; say why in the text too.
    console.log("=================================");
    console.log(
      instanceJobsApplied
        ? "  Local install completed!"
        : "  Local install completed WITH ONE FAILURE",
    );
    console.log("=================================\n");
    if (!instanceJobsApplied) {
      console.log(
        instanceJobs
          ? "✗ The instance-jobs container did not start. Everything below is running; the outbound\n" +
              "  collection channel is not. See the error above, then `postgres-ai mon health`.\n"
          : "✗ The instance-jobs container could not be removed. Everything below is running, and so\n" +
              "  is a container that keeps polling. See the error above.\n",
      );
    }

    console.log("What's running:");
    if (opts.demo) {
      console.log("  ✅ Demo PostgreSQL database (monitoring target)");
    }
    console.log("  ✅ pgai-mon: metrics collection, storage and SQL");
    if (grafanaOn) console.log("  ✅ Grafana dashboards (with secure password)");
    console.log("  ✅ Automated report generation (every 24h)\n");
    if (!grafanaOn) console.log("Grafana is left out (GRAFANA_SCALE=0 in .env); 'postgresai mon local-install --grafana' adds it back.\n");
    const store = storeNotice(effectiveStore(process.env, (k) => readEnvValue(projectDir, k)));
    if (store) console.log(`${store}\n`);
    if (switchedFrom !== null) {
      console.log(`${stackSwitchNotice(await existingOldStackVolumes(projectDir))}\n`);
      console.log(`${wayBackNotice(projectDir, switchedFrom, previousTag, oldEnvBackup)}\n`);
      const bindNotice = switchedGrafanaBindNotice(projectDir);
      if (bindNotice) console.log(`${bindNotice}\n`);
    }

    if (!opts.demo) {
      console.log("Next steps:");
      console.log("  • Add more PostgreSQL instances: postgres-ai mon targets add");
      console.log("  • View configured instances: postgres-ai mon targets list");
      console.log("  • Check service health: postgres-ai mon health");
      console.log(`  • Query the collected metrics: ${FIRST_QUERY_HINT}\n`);
    } else {
      console.log("Demo mode next steps:");
      if (grafanaOn) console.log(`  • Explore Grafana dashboards at ${grafanaUrl(projectDir)}`);
      // target-db publishes no port: it is reachable inside the compose network only.
      // Its container is named by compose: <project>-target-db-1.
      console.log(`  • Connect to the demo database: docker exec -it ${projectName(projectDir)}-target-db-1 psql -U postgres target_database`);
      console.log("  • Generate some load on the demo database to see metrics");
      console.log(`  • Query the collected metrics: ${FIRST_QUERY_HINT}\n`);
    }

    if (grafanaOn) {
      console.log("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
      console.log("🚀 MAIN ACCESS POINT - Start here:");
      console.log(`   Grafana Dashboard: ${grafanaUrl(projectDir)}`);
      console.log(`   Login: monitor / ${grafanaPassword}`);
      console.log("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    }
  });

mon
  .command("start")
  .description("start monitoring services")
  .action(async () => {
    const { projectDir, instancesFile } = await resolveOrInitPaths();
    // What the compose file requires before any compose call can run: a
    // directory this command has just bootstrapped, or an install from before
    // these were required, has neither.
    // An old-stack install is left as it is: 'mon update' switches it.
    if (!composeDefinesService(readComposeText(projectDir), OLD_STACK_KEYSTONE)) {
      const added = ensureRequiredEnvVars(projectDir);
      if (added.length > 0) console.log(`Added missing .env keys: ${added.join(", ")}`);
      await ensureComposeGrafanaPassword(projectDir);
    }
    // Already running only when every service is running and healthy; anything
    // missing, stopped, restarting or unhealthy gets the (idempotent) `up -d`.
    const { running, containers } = checkRunningContainers(projectDir);
    if (running) {
      const problems = stackProblemsNow(projectDir);
      if (problems && problems.length > 0) {
        console.log(`Not all services are running and healthy (${problems.join(", ")}): starting the stack`);
      } else {
        console.log(`Monitoring services are already running: ${containers.join(", ")}`);
        console.log("Use 'postgres-ai mon restart' to restart them");
        return;
      }
    }

    await syncDemoProfile(projectDir, instancesFile);
    const code = await runCompose(["up", "-d"]);
    if (code !== 0) {
      reportFailedServices(projectDir);
      process.exitCode = code;
    }
  });

/**
 * Volumes `mon clean` removes when left by installs under older compose
 * project names ("monitoring", "postgres_ai_configs"): the old stack's and
 * pgai-mon's. The current project's own volumes go with `down -v`.
 */
export const CLEAN_ORPHAN_VOLUMES = [
  "monitoring_grafana_data",
  "monitoring_pgai_mon_data",
  "monitoring_postgres_ai_configs",
  "monitoring_sink_postgres_data",
  "monitoring_target_db_data",
  "monitoring_victoria_metrics_data",
  "postgres_ai_configs_grafana_data",
  "postgres_ai_configs_pgai_mon_data",
  "postgres_ai_configs_sink_postgres_data",
  "postgres_ai_configs_target_db_data",
  "postgres_ai_configs_victoria_metrics_data",
  "postgres_ai_configs_postgres_ai_configs",
];

/** Delay before retrying network cleanup (allows container network disconnections to complete) */
const NETWORK_CLEANUP_DELAY_MS = 2000;

/**
 * Remove this project's containers that `docker compose down` might miss.
 * Found by the compose project label, never by name: another install on the
 * same host (the old stack beside this one) keeps its containers. The old
 * stack's containers of THIS project carry its label, so they go too.
 */
async function removeOrphanedContainers(projectDir: string): Promise<void> {
  try {
    const { stdout } = await execFilePromise("docker", [
      "ps", "-aq", "--filter", `label=com.docker.compose.project=${projectName(projectDir)}`,
    ]);
    const ids = stdout.split(/\s+/).filter(Boolean);
    if (ids.length > 0) await execFilePromise("docker", ["rm", "-f", ...ids]);
  } catch {
    // Nothing to remove, or docker cannot tell: compose's own error is printed.
  }
}

mon
  .command("stop")
  .description("stop monitoring services")
  .action(async () => {
    // Multi-stage cleanup strategy for reliable shutdown in CI environments:
    // Stage 1: Standard compose down with orphan removal
    // Stage 2: Force remove any orphaned containers, then retry compose down
    // Stage 3: Force remove the Docker network directly
    // This handles edge cases where containers are slow to disconnect from networks.
    const projectDir = healthProjectDir();
    let code = await runCompose(["down", "--remove-orphans"]);

    // Stage 2: If initial cleanup fails, try removing orphaned containers first
    if (code !== 0) {
      await removeOrphanedContainers(projectDir);
      // Wait a moment for container network disconnections to complete
      await new Promise(resolve => setTimeout(resolve, NETWORK_CLEANUP_DELAY_MS));
      // Retry compose down
      code = await runCompose(["down", "--remove-orphans"]);
    }

    // Final cleanup: force remove the network if it still exists
    if (code !== 0) {
      try {
        const { stdout } = await execFilePromise("docker", [
          "network", "ls", "-q", "--filter", `label=com.docker.compose.project=${projectName(projectDir)}`,
        ]);
        const ids = stdout.split(/\s+/).filter(Boolean);
        if (ids.length > 0) {
          await execFilePromise("docker", ["network", "rm", ...ids]);
          code = 0;
        }
      } catch {
        // Network doesn't exist or couldn't be removed, ignore
      }
    }

    if (code !== 0) process.exitCode = code;
  });

mon
  .command("restart [service]")
  .description("restart all monitoring services or specific service")
  .action(async (service?: string) => {
    // One service is re-created, so that changed settings in .env (a port
    // binding, an image tag) take effect: `compose restart` re-runs the
    // container as it was created. `--no-deps` leaves the other services alone.
    const args = service ? ["up", "-d", "--force-recreate", "--no-deps", service] : ["restart"];
    const code = await runCompose(args);
    if (code !== 0) process.exitCode = code;
  });

mon
  .command("status")
  .description("show monitoring services status")
  .action(async () => {
    const code = await runCompose(["ps"]);
    if (code !== 0) process.exitCode = code;
  });

mon
  .command("logs [service]")
  .option("-f, --follow", "follow logs", false)
  .option("--tail <lines>", "number of lines to show from the end of logs", "all")
  .description("show logs for all or specific monitoring service")
  .action(async (service: string | undefined, opts: { follow: boolean; tail: string }) => {
    const args: string[] = ["logs"];
    if (opts.follow) args.push("-f");
    if (opts.tail) args.push("--tail", opts.tail);
    if (service) args.push(service);
    const code = await runCompose(args);
    if (code !== 0) process.exitCode = code;
  });
export type MonitoringService = {
  name: string;
  /** The compose service: its container is found by the project's labels, not by a name. */
  service: string;
  /** Skipped when its container is absent, for a service behind a compose profile. */
  optional?: boolean;
  /** Read .State.Health.Status too, for a container that reports a real verdict. */
  readHealth?: boolean;
  /** What an absent container is called when it is NOT optional. */
  absentLabel?: string;
};

/**
 * Decide one service's line in `mon health`, given what `docker inspect` said.
 *
 * Split out of the command so it can be tested: the long-standing services
 * keep the status-only check they have always had, and the two new behaviours
 * (a profile-gated service that is simply absent, and a container whose own
 * healthcheck has a verdict) are pinned rather than assumed.
 *
 * `starting` is NOT a failure: Docker reports it until the first probe fires,
 * so treating it as unhealthy would make `mon health` red for the container's
 * whole start period after every `mon up`.
 */
export function judgeServiceHealth(
  service: MonitoringService,
  present: boolean,
  status: string,
  health: string,
): { ok: boolean; mark: string; label: string } {
  if (!present) {
    return service.optional
      ? { ok: true, mark: "-", label: "not enabled" }
      : { ok: false, mark: "✗", label: service.absentLabel ?? "unreachable" };
  }
  if (status !== "running") {
    return { ok: false, mark: "✗", label: `unhealthy (status: ${status})` };
  }
  if (service.readHealth && health && health !== "healthy" && health !== "starting") {
    return { ok: false, mark: "✗", label: `unhealthy (${health})` };
  }
  return { ok: true, mark: "✓", label: "healthy" };
}

/**
 * The services `mon health` reports on. A factory rather than a literal inside
 * the command, so the list itself -- not just the per-service decision -- can be
 * asserted: which entry is profile-gated, and which reads its own healthcheck.
 *
 * `instanceJobsEnabled` is whether the compose profile is on for this stack.
 * With it on, an absent container is a FAULT rather than `- not enabled`:
 * `mon stop` deletes that container and `mon start` used to leave it deleted,
 * which is the most likely way the channel stops, and a health line that calls
 * it "not enabled" is blind to exactly that. postgresai#381.
 */
export function monitoringHealthServices(instanceJobsEnabled = false, demoEnabled = false, grafanaOn = true): MonitoringService[] {
  return [
    // GRAFANA_SCALE=0 (--no-grafana): an absent Grafana is "not enabled".
    { name: "Grafana", service: "grafana", ...(grafanaOn ? {} : { optional: true }) },
    { name: "pgai-mon", service: PGAI_MON_SERVICE },
    // The demo database runs only with the demo profile; without it, an
    // absent target-db is "not enabled", not a fault.
    { name: "Demo DB", service: "target-db", ...(demoEnabled ? {} : { optional: true }) },
    // The monitoring host's own exporters, for the self-monitoring dashboard.
    { name: "Host metrics (node-exporter)", service: "self-node-exporter" },
    { name: "Container metrics (cAdvisor)", service: "self-cadvisor" },
    // Profile-gated and self-reporting; see judgeServiceHealth. The ones above
    // stay on the status-only check. postgresai#366.
    {
      name: "Instance jobs",
      service: "instance-jobs",
      optional: !instanceJobsEnabled,
      readHealth: true,
      absentLabel: "enabled but not running",
    },
  ];
}

mon
  .command("health")
  .description("health check for monitoring services")
  .option("--wait <seconds>", "wait time in seconds for services to become healthy", parseInt, 0)
  .action(async (opts: { wait: number }) => {
    const profiles = readComposeProfiles();
    const projectDir = healthProjectDir();
    const services = monitoringHealthServices(
      instanceJobsProfileEnabled(profiles),
      profileEnabled(profiles, DEMO_PROFILE),
      grafanaEnabled(readEnvValue(projectDir, GRAFANA_SCALE_KEY)),
    );
    // Read from .env only, sent as a header only, never printed.
    const monToken = readEnvValue(projectDir, PGAI_MON_TOKEN_KEY) || undefined;
    const monUrl = localPgaiMonUrl(projectDir);

    const waitTime = opts.wait || 0;
    const maxAttempts = waitTime > 0 ? Math.ceil(waitTime / 5) : 1;

    console.log("Checking service health...\n");

    let allHealthy = false;
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      if (attempt > 1) {
        console.log(`Retrying (attempt ${attempt}/${maxAttempts})...\n`);
        await new Promise(resolve => setTimeout(resolve, 5000));
      }

      allHealthy = true;
      // This project's containers, stopped ones included; null: docker could not tell.
      const containers = projectContainers(projectDir, true);
      for (const service of services) {
        try {
          const id = containers?.get(service.service) || "";
          const result = id ? spawnSync("docker", ["inspect", "-f", "{{.State.Status}}", id], { stdio: "pipe" }) : null;
          const present = result !== null && result.status === 0;
          const health = present && service.readHealth
            ? (spawnSync("docker", ["inspect", "-f", "{{if .State.Health}}{{.State.Health.Status}}{{end}}", id], { stdio: "pipe" }).stdout || "").trim()
            : "";
          const verdict = judgeServiceHealth(service, present, String(result?.stdout || "").trim(), health);
          console.log(`${verdict.mark} ${service.name}: ${verdict.label}`);
          if (!verdict.ok) allHealthy = false;
        } catch (error) {
          console.log(`✗ ${service.name}: unreachable`);
          allHealthy = false;
        }
      }
      const mon = await probePgaiMon(monUrl, monToken);
      for (const line of mon.lines) console.log(line);
      if (!mon.ok) allHealthy = false;

      if (allHealthy) {
        break;
      }
    }

    console.log("");
    if (allHealthy) {
      console.log("All services are healthy");
    } else {
      console.log("Some services are unhealthy");
      process.exitCode = 1;
    }
  });
mon
  .command("config")
  .description("show monitoring services configuration")
  .action(async () => {
    let projectDir: string;
    let composeFile: string;
    let instancesFile: string;
    try {
      ({ projectDir, composeFile, instancesFile } = await resolveOrInitPaths());
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error(message);
      process.exitCode = 1;
      return;
    }
    console.log(`Project Directory: ${projectDir}`);
    console.log(`Docker Compose File: ${composeFile}`);
    console.log(`Instances File: ${instancesFile}`);
    if (fs.existsSync(instancesFile) && !fs.lstatSync(instancesFile).isDirectory()) {
      console.log("\nInstances configuration:\n");
      const text = fs.readFileSync(instancesFile, "utf8");
      process.stdout.write(text);
      if (!/\n$/.test(text)) console.log();
    }
  });
mon
  .command("update-config")
  .description("apply monitoring services configuration (migrate .env, refresh the compose file)")
  .action(async () => {
    let projectDir: string;
    try {
      ({ projectDir } = await resolveOrInitPaths());
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error(message);
      process.exitCode = 1;
      return;
    }

    // Migrate .env first: append any required keys introduced by newer stack
    // versions (PGAI_MON_TOKEN with pgai-mon), so the next `up` does not fail
    // on a missing variable.
    const added = ensureRequiredEnvVars(projectDir);
    if (added.length > 0) {
      console.log(`Added missing .env keys for this stack version: ${added.join(", ")}`);
      console.log("(existing values were preserved; missing keys filled with safe defaults)\n");
    }
    await ensureComposeGrafanaPassword(projectDir);

    // Non-git installs: refresh the CLI-owned compose so it matches the target
    // stack version. No-op for git checkouts and when the compose already
    // matches. pgai-mon reloads instances.yml by itself, so there is nothing to
    // generate here.
    const stack = await refreshStackCompose(projectDir, () => refreshBundledComposeIfStale(projectDir));
    if (!stack.ok) {
      process.exitCode = 1;
      return;
    }
    if (stack.switchFrom !== null && !(await switchFromOldStack(projectDir, stack.switchFrom, stack.oldRunning, stack.oldTag))) {
      process.exitCode = 1;
    }
  });
mon
  .command("update")
  .description("update the monitoring stack to this CLI's version (migrate .env, pull images, re-create what changed)")
  .option("--tag <tag>", `image tag to run (default: this CLI's version, ${pkg.version}); docker-compose.yml still moves to this CLI's version`)
  .option("--grafana", "run Grafana again after an earlier --no-grafana")
  .option("--no-grafana", "leave Grafana out of the stack (writes GRAFANA_SCALE=0 into .env)")
  .action(async (opts: { tag?: string; grafana?: boolean }) => {
    // The tag goes into .env as a line of its own: Docker's tag grammar.
    if (opts.tag !== undefined && !/^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$/.test(opts.tag)) {
      console.error(`✗ --tag ${JSON.stringify(opts.tag)} is not a Docker image tag`);
      process.exitCode = 1;
      return;
    }
    const tag = opts.tag ?? pkg.version;
    console.log("Updating PostgresAI monitoring stack...\n");

    try {
      let projectDir: string;
      let instancesFile: string;
      try {
        ({ projectDir, instancesFile } = await resolveOrInitPaths());
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        console.error(message);
        process.exitCode = 1;
        return;
      }

      // Before the first compose call: the compose file requires it.
      await ensureComposeGrafanaPassword(projectDir);

      // The demo database moved behind a compose profile: keep it on a stack
      // that monitors it, and remove the old containers from one that does not.
      await syncDemoProfile(projectDir, instancesFile);

      // Step 1: migrate .env so newer stack versions that require additional
      // env vars (PGAI_MON_TOKEN with pgai-mon) don't make `docker compose up`
      // fail for users who installed before those vars existed. Purely
      // additive: existing values are kept.
      if (opts.grafana !== undefined) {
        setEnvValues(projectDir, { [GRAFANA_SCALE_KEY]: opts.grafana ? null : "0" });
        console.log(opts.grafana ? "Grafana: on (GRAFANA_SCALE removed from .env)" : "Grafana: left out (GRAFANA_SCALE=0 in .env)");
      }
      console.log("Checking .env for newly-required keys...");
      const added = ensureRequiredEnvVars(projectDir);
      if (added.length > 0) {
        console.log(`✓ Added missing .env keys: ${added.join(", ")}`);
        console.log("  (existing values preserved; missing keys filled with safe defaults)");
      } else {
        console.log("✓ .env is up to date");
      }
      console.log();

      // What a failed pull puts back.
      const isGit = fs.existsSync(path.resolve(projectDir, ".git"));
      const composeBefore = readComposeText(projectDir);
      const tagBefore = readEnvValue(projectDir, "PGAI_TAG") ?? null;

      // Step 2: refresh repo if this is a git-based deployment. Some users
      // upgrade purely via `npm install -g postgresai@latest` and don't have a
      // git checkout - in that case we skip git operations and still do the
      // env migration + docker pull.
      // "skipped": a git checkout or PGAI_SKIP_COMPOSE_REFRESH=1, whose
      // compose file is not this CLI's version.
      // (Set in the callback below: the cast keeps TS from narrowing it.)
      let composeState = "skipped" as Awaited<ReturnType<typeof refreshBundledCompose>>;
      const stack = await refreshStackCompose(projectDir, async () => {
        if (isGit) {
          console.log("Fetching latest changes...");
          await execFilePromise("git", ["fetch", "origin"]);

          const { stdout: branch } = await execFilePromise("git", ["rev-parse", "--abbrev-ref", "HEAD"]);
          const currentBranch = branch.trim();
          console.log(`Current branch: ${currentBranch}`);

          console.log("Pulling latest changes...");
          const { stdout: pullOut } = await execFilePromise("git", ["pull", "origin", currentBranch]);
          console.log(pullOut);
        } else {
          // npx / global-npm installs are non-git: `git pull` can't refresh the
          // compose, so bring the CLI-owned docker-compose.yml up to the target
          // version in place (with a backup). This is what switches an old
          // pgwatch + VictoriaMetrics install to pgai-mon. The helper logs only
          // when it actually refreshes/warns, so don't pre-announce a refresh
          // that may turn out to be a no-op.
          console.log("(not a git checkout — checking bundled docker-compose.yml)");
          composeState = await refreshBundledCompose(projectDir);
        }
      }, tag);
      if (!stack.ok) {
        process.exitCode = 1;
        return;
      }

      // Step 3: the images of `tag`, as `mon local-install` sets them (a
      // switch has done it already). Not over a compose file of an older
      // version: new images against old wiring.
      if (stack.switchFrom === null) {
        if (composeState === "failed") {
          console.error(`\n✗ PGAI_TAG stays ${tagBefore ?? "(unset)"}: the docker-compose.yml of ${pkg.version} could not be fetched, so nothing was pulled.`);
          console.error("  Re-run 'postgresai mon update' once gitlab.com is reachable.");
          process.exitCode = 1;
          return;
        }
        if (composeState === "skipped" && opts.tag === undefined) {
          if (tagBefore !== tag) {
            const why = isGit ? "a git checkout" : "PGAI_SKIP_COMPOSE_REFRESH=1";
            console.log(`PGAI_TAG stays ${tagBefore ?? "(unset)"}: docker-compose.yml here is not refreshed by this CLI (${why}), so it may not be ${pkg.version}'s. Give --tag <tag> to change the tag.`);
          }
        } else if (tagBefore !== tag) {
          setEnvValues(projectDir, { PGAI_TAG: tag });
          console.log(`PGAI_TAG in .env: ${tagBefore ?? "(unset)"} -> ${tag}`);
        }
      }

      // Step 4: pull new images.
      console.log("\nUpdating Docker images...");
      const code = await runCompose(["pull"]);

      if (code === 0 && stack.switchFrom !== null) {
        // The switch starts the whole stack when the old one ran, which
        // covers the instance-jobs profile through .env.
        if (!(await switchFromOldStack(projectDir, stack.switchFrom, stack.oldRunning, stack.oldTag))) {
          process.exitCode = 1;
          return;
        }
        console.log("\n✓ Update completed successfully");
      } else if (code === 0) {
        // Step 5: run the pulled images. `up -d` re-creates only the services
        // whose image or settings changed (a changed GRAFANA_SCALE scales
        // Grafana, a profile in COMPOSE_PROFILES starts its service); volumes
        // are kept. `mon restart` (`compose restart`) would re-run the old
        // containers, and `mon start` leaves a running stack alone.
        // A stopped stack stays stopped: `mon stop && mon update` is how an
        // operator updates without starting anything.
        const effectiveTag = process.env.PGAI_TAG || readEnvValue(projectDir, "PGAI_TAG") || tag;
        const running = await composeServiceRunning(projectDir, PGAI_MON_SERVICE);
        if (running === true) {
          console.log("\nRe-creating the services that changed, and those that depend on them (data volumes are kept)...");
          if ((await runCompose(["up", "-d"])) !== 0) {
            reportFailedServices(projectDir);
            console.error(`\n✗ The images were pulled, but the stack did not start on the new images (PGAI_TAG=${effectiveTag}).`);
            console.error("  Fix the cause above, then re-run 'postgresai mon update'.");
            process.exitCode = 1;
            return;
          }
          console.log(`\n✓ Update completed successfully. The stack runs PGAI_TAG=${effectiveTag}`);
        } else {
          console.log(`\n✓ Images pulled (PGAI_TAG=${effectiveTag})`);
          if (running === false) {
            console.log("The stack is not running: 'postgresai mon start' starts it on the new images");
            if (opts.grafana !== undefined) console.log("(the stack is not running, so Grafana was left as it is: 'postgresai mon start' applies the setting)");
          } else {
            console.log("Could not tell whether the stack is running, so nothing was re-created.");
            console.log("To run the new images: postgresai mon stop && postgresai mon start (data volumes are kept)");
          }
        }
      } else {
        console.error("\n✗ Docker image update failed");
        const tagNow = readEnvValue(projectDir, "PGAI_TAG") ?? null;
        if (tagNow !== tagBefore) {
          // As compose reads it: an exported PGAI_TAG wins over .env.
          const pulled = process.env.PGAI_TAG || tagNow;
          console.error(`  The pull used PGAI_TAG=${pulled}${pulled === pkg.version ? " (this CLI's version)" : ""}: if no image has that tag, ${opts.tag === undefined ? "upgrade the CLI to a released version" : "give a released one with --tag"}.`);
        }
        // Back to the compose file and tag the running containers were made
        // from (the CLI owns the file on a non-git install), so the next run
        // retries. The old stack the switch would have replaced still runs.
        if (stack.switchFrom !== null && !isGit) {
          fs.writeFileSync(path.resolve(projectDir, "docker-compose.yml"), stack.switchFrom, { encoding: "utf8", mode: 0o600 });
          // The old file with the new tag would name images the old stack never had.
          if (stack.oldTag !== null) setEnvValues(projectDir, { PGAI_TAG: stack.oldTag });
          console.error(`  The old stack was left running; its docker-compose.yml and PGAI_TAG${stack.oldTag !== null ? `=${stack.oldTag}` : ""} were put back.`);
          console.error("  Re-run 'postgresai mon update' to switch once the images can be pulled.");
        } else if (stack.switchFrom === null) {
          const putBack: string[] = [];
          if (!isGit && composeBefore !== null && readComposeText(projectDir) !== composeBefore) {
            fs.writeFileSync(path.resolve(projectDir, "docker-compose.yml"), composeBefore, { encoding: "utf8", mode: 0o600 });
            putBack.push("docker-compose.yml");
          }
          if (tagNow !== tagBefore) {
            setEnvValues(projectDir, { PGAI_TAG: tagBefore });
            putBack.push(`PGAI_TAG${tagBefore !== null ? `=${tagBefore}` : ""}`);
          }
          if (putBack.length > 0) {
            console.error(`  No container was re-created; ${putBack.join(" and ")} ${putBack.length > 1 ? "were" : "was"} put back.`);
            console.error("  Re-run 'postgresai mon update' once the images can be pulled.");
          }
        }
        process.exitCode = 1;
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error(`Update failed: ${message}`);
      process.exitCode = 1;
    }
  });
mon
  .command("reset [service]")
  .description("reset all or specific monitoring service")
  .action(async (service?: string) => {
    try {
      if (service) {
        // Reset specific service
        console.log(`\nThis will stop '${service}', remove its container and start a new one.`);
        console.log("Data in named volumes (pgai_mon_data, grafana_data, ...) is kept; 'postgresai mon reset' without a service removes it.\n");

        const answer = await question("Continue? (y/N): ");
        if (answer.toLowerCase() !== "y") {
          console.log("Cancelled");
          return;
        }

        console.log(`\nStopping ${service}...`);
        await runCompose(["stop", service]);

        console.log(`Removing the ${service} container...`);
        await runCompose(["rm", "-f", "-v", service]);

        console.log(`Restarting ${service}...`);
        const code = await runCompose(["up", "-d", service]);

        if (code === 0) {
          console.log(`\n✓ Service '${service}' has been reset`);
        } else {
          console.error(`\n✗ Failed to restart '${service}'`);
          process.exitCode = 1;
        }
      } else {
        // Reset all services
        console.log("\nThis will stop all services and remove all data!");
        console.log("Volumes, networks, and containers will be deleted.\n");

        const answer = await question("Continue? (y/N): ");
        if (answer.toLowerCase() !== "y") {
          console.log("Cancelled");
          return;
        }

        console.log("\nStopping services and removing data...");
        const downCode = await runCompose(["down", "-v"]);

        if (downCode === 0) {
          console.log("✓ Environment reset completed - all containers and data removed");
        } else {
          console.error("✗ Reset failed");
          process.exitCode = 1;
        }
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error(`Reset failed: ${message}`);
      process.exitCode = 1;
    }
  });
mon
  .command("clean")
  .description("cleanup monitoring services artifacts (stops services and removes volumes)")
  .option("--keep-volumes", "keep data volumes (only stop and remove containers)")
  .action(async (options: { keepVolumes?: boolean }) => {
    console.log("Cleaning up monitoring services...\n");

    try {
      const project = projectName(healthProjectDir());
      // First, use docker-compose down to properly stop and remove containers/volumes
      const downArgs = options.keepVolumes ? ["down"] : ["down", "-v"];
      console.log(options.keepVolumes
        ? "Stopping and removing containers (keeping volumes)..."
        : "Stopping and removing containers and volumes...");

      const downCode = await runCompose(downArgs);
      if (downCode === 0) {
        console.log("✓ Monitoring services stopped and removed");
      } else {
        console.error("⚠ Could not stop services (may not be running)");
      }

      // Remove any orphaned containers that docker compose down missed
      await removeOrphanedContainers(healthProjectDir());
      console.log("✓ Removed orphaned containers");

      // Remove orphaned volumes from previous installs with different project names
      if (!options.keepVolumes) {
        const { stdout: existingVolumes } = await execFilePromise("docker", ["volume", "ls", "-q"]);
        const volumeList = existingVolumes.trim().split('\n').filter(Boolean);
        const { remove: orphanedVolumes, kept } = cleanOrphanVolumes(
          project, volumeList, CLEAN_ORPHAN_VOLUMES);
        if (kept.length > 0) {
          console.log(`Kept ${kept.join(", ")}: this custom project does not own historical volumes from 'monitoring' or 'postgres_ai_configs'. To remove them on purpose: docker volume rm ${kept.join(" ")}`);
        }

        if (orphanedVolumes.length > 0) {
          let removedCount = 0;
          for (const vol of orphanedVolumes) {
            try {
              await execFilePromise("docker", ["volume", "rm", vol]);
              removedCount++;
            } catch {
              // Volume might be in use, skip silently
            }
          }
          if (removedCount > 0) {
            console.log(`✓ Removed ${removedCount} orphaned volume(s) from previous installs`);
          }
        }
      }

      await execFilePromise("docker", [
        "network", "prune", "-f", "--filter", `label=com.docker.compose.project=${project}`,
      ]);
      console.log("✓ Removed this project's unused networks");

      // Dangling images only: untagged layers that no container uses, of no install.
      await execFilePromise("docker", ["image", "prune", "-f"]);
      console.log("✓ Removed dangling images");

      console.log("\n✓ Cleanup completed - ready for fresh install");
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error(`Error during cleanup: ${message}`);
      process.exitCode = 1;
    }
  });
mon
  .command("shell <service>")
  .description("open shell to monitoring service")
  .action(async (service: string) => {
    const code = await runCompose(["exec", service, "/bin/sh"]);
    if (code !== 0) process.exitCode = code;
  });
mon
  .command("check")
  .description("monitoring services system readiness check")
  .action(async () => {
    const code = await runCompose(["ps"]);
    if (code !== 0) process.exitCode = code;
  });

const CONN_STR_FORMAT = "Invalid connection string format: use postgresql://user:password@host[:port]/database";

/** `<host>-<db>` for a postgres:// URL with user:password@host[:port]/db, else why it is refused. */
function defaultTargetName(connStr: string, { allowPasswordless = false }: { allowPasswordless?: boolean } = {}): { name: string } | { error: string } {
  if (!/^postgres(ql)?:\/\//.test(connStr)) return { error: CONN_STR_FORMAT };
  // WHATWG drops a tab, a newline and a trailing CR; pgx refuses the URL.
  if (/[\x00-\x1f\x7f]/.test(connStr)) return { error: "Invalid connection string format: remove the control character (such as a CR from a CRLF file), or percent-encode it" };
  // The user info ends at the last '@', for WHATWG and pgx (Go's net/url) alike,
  // if no '/', '?' or '#' comes before it. A raw one in the password ends the
  // host early, and part of the password would be read as the host; an '@' in
  // the database name or the query moves the last '@' past one. Both are
  // refused, as is any other character pgx refuses, or a '%' without two hex
  // digits: no part of the password ends up in the name.
  const at = connStr.lastIndexOf("@");
  if (at < 0) return { error: CONN_STR_FORMAT };
  if (!/^(?:[A-Za-z0-9\-._~!$&'()*+,;=:@]|%[0-9A-Fa-f]{2})*$/.test(connStr.slice(connStr.indexOf("//") + 2, at))) {
    return { error: "Invalid connection string format: percent-encode the user name and the password (all but ASCII letters, digits, '-', '.', '_' and '~'), and an '@' in the database name or the query" };
  }
  let url: URL;
  try {
    url = new URL(connStr);
  } catch {
    return { error: CONN_STR_FORMAT };
  }
  if (!url.username) return { error: CONN_STR_FORMAT };
  // user:password encoded as one unit is all user name to WHATWG and pgx, and
  // decodes to user:password: it would be printed as the user.
  if (/%3a/i.test(url.username)) return { error: "Invalid connection string format: percent-encode the user name and the password one at a time, with a raw ':' between them" };
  if (!allowPasswordless && !url.password) return { error: "Invalid connection string format: put the password in the URL: postgresql://user:password@host[:port]/database" };
  // An IPv6 host has no name form.
  if (url.hostname.includes(":")) return { error: "Invalid connection string format: an IPv6 address is not supported as the host; use a host name" };
  const db = url.pathname.slice(1);
  if (!db) return { error: CONN_STR_FORMAT };
  return { name: `${url.hostname}-${db}`.replace(/[^a-zA-Z0-9-]/g, "-") };
}

/** The last assignment of `key` in .env content, as compose reads it: unquoted, without an inline comment (" #"; a tab before "#" is part of the value). */
function parseEnvValue(content: string, key: string): string | undefined {
  const last = [...content.matchAll(new RegExp(`^[ \\t]*(?:export[ \\t]+)?${key}=(.*)$`, "gm"))].at(-1);
  if (!last) return undefined;
  const raw = last[1].trim();
  const quoted = raw.match(/^"((?:\\.|[^"\\])*)"/)?.[1]?.replace(/\\(["\\])/g, "$1") ?? raw.match(/^'([^']*)'/)?.[1];
  return quoted ?? raw.replace(/ #.*$/, "").trimEnd();
}

/** The last assignment of `key` in the project's .env, as compose reads it. */
function readEnvValue(projectDir: string, key: string): string | undefined {
  const envFile = path.resolve(projectDir, ".env");
  if (!fs.existsSync(envFile)) return undefined;
  return parseEnvValue(fs.readFileSync(envFile, "utf8"), key);
}

/** Is the Supabase relay on (PGAI_SUPABASE_HOST_METRICS is true in the environment, else in .env)? An exported empty value counts as set, as compose reads it. */
function supabaseHostMetricsOn(projectDir: string, env: NodeJS.ProcessEnv): boolean {
  return /^\s*true\s*$/i.test(env.PGAI_SUPABASE_HOST_METRICS ?? readEnvValue(projectDir, "PGAI_SUPABASE_HOST_METRICS") ?? "");
}

// A Supabase target's name is part of its scrape file's name.
const SUPABASE_TARGET_NAME_RE = /^[A-Za-z0-9_-]+$/;
const SUPABASE_TARGET_NAME_ERROR = "Host metrics: a Supabase target name may use only letters, digits, '_' and '-' while PGAI_SUPABASE_HOST_METRICS is true. Choose another name.";

/** Sets keys in the project's .env (null deletes them), keeping every other line. */
function setEnvValues(projectDir: string, values: Record<string, string | null>): void {
  const envFile = path.resolve(projectDir, ".env");
  let content = fs.existsSync(envFile) ? fs.readFileSync(envFile, "utf8") : "";
  for (const [key, value] of Object.entries(values)) {
    const line = `^[ \\t]*(?:export[ \\t]+)?${key}=.*(?:\\n|$)`;
    if (value === null) content = content.replace(new RegExp(line, "gm"), "");
    else if (new RegExp(line, "m").test(content)) content = content.replace(new RegExp(line, "gm"), `${key}=${value}\n`);
    else content += `${content && !content.endsWith("\n") ? "\n" : ""}${key}=${value}\n`;
  }
  writeEnvFile(envFile, content);
}

type RdsHostStatsKey = "RDS_DB_INSTANCE_IDENTIFIER" | "AWS_REGION" | "PGAI_CLUSTER" | "PGAI_NODE_NAME";

/**
 * Writes the RDS host metrics settings to .env (null clears them). pgai-mon
 * polls RDS with them, read from its environment, and a running container
 * keeps the environment it started with: when a value changed, a running
 * pgai-mon is recreated with these values, passed explicitly because an
 * exported variable would win over .env. Returns false when that failed.
 */
async function setRdsHostStats(projectDir: string, values: Record<RdsHostStatsKey, string | null>): Promise<boolean> {
  const changed = Object.entries(values).some(([key, value]) => (readEnvValue(projectDir, key) ?? null) !== value);
  setEnvValues(projectDir, values);
  if (!changed) return true;
  const running = await composeServiceRunning(projectDir, PGAI_MON_SERVICE);
  if (running === null) {
    console.error(`If pgai-mon is running, recreate it so it reads the new RDS settings: docker compose up -d --no-deps ${PGAI_MON_SERVICE}`);
    return true;
  }
  if (!running) return true;
  const env = Object.fromEntries(Object.entries(values).map(([key, value]) => [key, value ?? ""]));
  if (await runCompose(["up", "-d", "--no-deps", PGAI_MON_SERVICE], undefined, env) === 0) return true;
  console.error(`Recreating pgai-mon failed. Run: docker compose up -d --no-deps ${PGAI_MON_SERVICE}`);
  return false;
}

/**
 * Copies the target's cluster/node_name into what pgai-mon reads for its host
 * metrics: the ClickHouse and Supabase scrape files in host-metrics/ (it
 * reloads them when they change), and .env for RDS. Returns false when host
 * metrics failed.
 */
async function setUpHostMetrics(projectDir: string, instance: Instance, connStr: string, env: NodeJS.ProcessEnv): Promise<boolean> {
  const name = instance.name;
  const cluster = instance.custom_tags?.cluster ?? "default";
  const nodeName = instance.custom_tags?.node_name ?? name;
  try {
    if (detectProvider(connStr) === "clickhouse") {
      console.log(await addHostMetrics({ projectDir, name, conn: connStr, env, cluster, nodeName }));
      return true;
    }
    const projectRef = extractProjectRefFromUrl(connStr);
    if (projectRef) {
      const on = supabaseHostMetricsOn(projectDir, env);
      if (on && !SUPABASE_TARGET_NAME_RE.test(name)) throw new Error(SUPABASE_TARGET_NAME_ERROR);
      const dir = hostMetricsDir(projectDir);
      const file = `supabase-${name}.yml`;
      const stale = fs.readdirSync(dir).filter((f) => /^supabase-.*\.yml$/.test(f) && !(on && f === file));
      for (const f of stale) fs.rmSync(path.join(dir, f), { force: true });
      if (on) writeScrapeFile(dir, file, renderSupabaseScrapeConfig({ projectRef: projectRef.toLowerCase(), cluster, nodeName }));
      else if (stale.length === 0) return true;
      console.log(on ? "Host metrics: Supabase, relayed by instance-jobs (scraped every 60s)" : "Host metrics: Supabase relay job removed (PGAI_SUPABASE_HOST_METRICS is not true)");
      if (on && !instanceJobsProfileEnabled(env.COMPOSE_PROFILES ?? readEnvValue(projectDir, "COMPOSE_PROFILES"))) {
        console.error("Host metrics: the relay runs in instance-jobs, which is not enabled. Enable it with 'postgresai mon local-install --instance-jobs'.");
      }
      return true;
    }
    const rds = rdsInstance(new URL(connStr).hostname);
    if (rds === null) {
      console.log("Host metrics: add the RDS instance endpoint (<instance>.<id>.<region>.rds.amazonaws.com) to collect them; a cluster, reader or proxy endpoint names no instance");
    } else if (rds) {
      if (![cluster, nodeName].every((v) => /^[\w.@:\/-]+$/.test(v))) throw new Error(`Host metrics: cluster '${cluster}' or node_name '${nodeName}' cannot be written to .env; set PGAI_CLUSTER and PGAI_NODE_NAME there yourself.`);
      if (!(await setRdsHostStats(projectDir, { RDS_DB_INSTANCE_IDENTIFIER: rds.id, AWS_REGION: rds.region, PGAI_CLUSTER: cluster, PGAI_NODE_NAME: nodeName }))) return false;
      console.log(`Host metrics: pgai-mon polls RDS instance ${rds.id} (${rds.region}) with the instance's AWS credentials`);
    }
    return true;
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    return false;
  }
}

// targets add takes a postgres:// URL only; anything else (even "region=west") is a name.
const looksLikeConnStr = (value: string): boolean => /^postgres(ql)?:\/\//i.test(value);
// With PGAI_DB_URL set, the lone argument is a name only if it is plain: any
// other string may be a mistyped connection string, and would print its password.
const isPlainTargetName = (value: string): boolean => /^[A-Za-z0-9._=-]+$/.test(value) && !/(password|pwd)\s*=/i.test(value);

/**
 * Returns the connection string saved in `file`, or false if the Postgres target is not saved (host metrics may still have failed).
 * `verifyTls` replaces both TLS checks: the full login check for channel_binding=require, and the handshake-only probe of a new URL without TLS parameters.
 */
export async function addTarget(
  file: string, projectDir: string, connStr: string | undefined, name: string | undefined,
  env: NodeJS.ProcessEnv, { apply = true, verifyTls, cluster, passwordUrl }: { apply?: boolean; verifyTls?: (url: string) => Promise<void>; cluster?: string; passwordUrl?: string } = {},
): Promise<string | false> {
  if (!connStr) {
    console.error("Connection string required: postgresql://user:pass@host:port/db");
    process.exitCode = 1;
    return false;
  }
  const effectivePasswordUrl = (passwordUrl ?? env.PGAI_PASSWORD_URL ?? "").trim() || undefined;
  let existingWithPasswordUrl = false;
  try {
    const existingList = loadInstances(file);
    existingWithPasswordUrl = existingList.some(
      (i) => i.conn_str === connStr && Boolean(i.password_url) && (!name || !name.trim() || i.name === name.trim()),
    );
  } catch {
    // Parse errors are surfaced in the main try block below.
  }
  const channelBinding = splitChannelBinding(connStr);
  const defaultName = defaultTargetName(channelBinding.uri, {
    allowPasswordless: Boolean(effectivePasswordUrl) || existingWithPasswordUrl,
  });
  if ("error" in defaultName) {
    console.error(defaultName.error);
    process.exitCode = 1;
    return false;
  }
  try {
    const collector = await collectorConnection(connStr, verifyTls);
    connStr = collector.url;
    if (collector.note) console.error(`${channelBinding.value === "require" ? "Warning" : "Note"}: ${collector.note}`);
    if (channelBinding.value === "require" && caNote(connStr)) console.error(`Note: ${caNote(connStr)}`);
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exitCode = 1;
    return false;
  }
  const instanceName = name && name.trim() ? name.trim() : defaultName.name;
  // Refused before the target is saved: the name cannot be changed by a re-run.
  if (detectProvider(connStr) !== "clickhouse" && extractProjectRefFromUrl(connStr) && supabaseHostMetricsOn(projectDir, env) && !SUPABASE_TARGET_NAME_RE.test(instanceName)) {
    console.error(SUPABASE_TARGET_NAME_ERROR);
    process.exitCode = 1;
    return false;
  }

  try {
    const instances = loadInstances(file);
    const existing = instances.find((instance) => instance.name === instanceName);
    if (cluster !== undefined && !cluster.trim()) {
      throw new Error("Cluster name must not be empty");
    }
    if (existing && cluster !== undefined && existing.custom_tags?.cluster !== cluster) {
      throw new Error("Target already exists with a different cluster; edit custom_tags.cluster in instances.yml");
    }
    // A retry with the URL a new target was saved from keeps that target.
    const verified = withVerifyFull(connStr);
    if (existing && verified !== undefined && existing.conn_str === verified) {
      connStr = verified;
    } else if (!existing) {
      const target = await newTargetUrl(connStr, verifyTls);
      connStr = target.url;
      if (target.warning) console.error(`Warning: ${target.warning}`);
    }
    const instance = existing?.conn_str === connStr ? existing : buildInstance(instanceName, connStr, effectivePasswordUrl);
    if (cluster !== undefined) instance.custom_tags = { ...instance.custom_tags, cluster };
    if (existing && existing.conn_str === connStr) {
      if (effectivePasswordUrl && existing.password_url !== effectivePasswordUrl) {
        existing.password_url = effectivePasswordUrl;
        removeInstanceFromFile(file, instanceName);
        addInstanceToFile(file, existing);
        console.log(`Monitoring target '${instanceName}' updated`);
      } else {
        console.log(`Monitoring target '${instanceName}' already exists`);
      }
    } else {
      addInstanceToFile(file, instance);
      console.log(`Monitoring target '${instanceName}' added`);
      const clusterName = instance.custom_tags?.cluster ?? "default";
      const others = instances.filter((target) =>
        target.name !== instanceName && (target.custom_tags?.cluster ?? "default") === clusterName);
      if (!existing && others.length > 0) {
        const names = others.slice(0, 3).map((target) => `'${target.name}'`).join(", ");
        const more = others.length > 3 ? ` and ${others.length - 3} more` : "";
        console.log(`Note: cluster '${clusterName}' already has target${others.length > 1 ? "s" : ""} ${names}${more}. Reports treat the targets of one cluster as one primary and its standbys. If this server is not part of that replication cluster, add it with --cluster <name>.`);
      }
    }
    if (!(await setUpHostMetrics(projectDir, instance, connStr, env))) {
      process.exitCode = 1;
      console.error("The Postgres target was added; host metrics were not. Fix the error above and re-run this command.");
      return connStr;
    }

    if (apply) await applyMonitoringTargetsConfig(projectDir, true);
    return connStr;
  } catch (err) {
    // Surface InstancesParseError as-is so we don't silently overwrite a
    // corrupted file (which could discard several targets, including the
    // credentials in their conn_str values).
    const message = err instanceof Error ? err.message : String(err);
    console.error(message);
    process.exitCode = 1;
    return false;
  }
}

// Shared monitoring machine (#1378): the tenant manager, a host service run by systemd.
const tenants = mon
  .command("tenants")
  .description("shared monitoring machine: run the tenant manager (PostgresAI-operated hosts only)");

tenants
  .command("run")
  .description("sync the platform's desired tenant set and run every tenant on this machine (runs until stopped)")
  .requiredOption("--config <file>", "the shared host's config (YAML)", "/etc/pgai/shared-host.yml")
  .option("--recover", "first start on a replacement machine: rebuild the journal from the platform and take each active tenant's store over once (only after the old machine is terminated)")
  .action(async (opts: { config: string; recover?: boolean }) => {
    const { loadConfig, TenantManager } = await import("../lib/tenants/manager");
    const m = new TenantManager(loadConfig(opts.config), { recover: !!opts.recover });
    await m.run();
  });

// Monitoring targets (databases to monitor)
const targets = mon.command("targets").description("manage databases to monitor");

targets
  .command("list")
  .description("list monitoring target databases")
  .action(async () => {
    const { instancesFile: instancesPath, projectDir } = await resolveOrInitPaths();
    if (!fs.existsSync(instancesPath) || fs.lstatSync(instancesPath).isDirectory()) {
      console.error(`instances.yml not found in ${projectDir}`);
      process.exitCode = 1;
      return;
    }

    let instances: Instance[];
    try {
      instances = loadInstances(instancesPath);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`Error parsing instances.yml: ${message}`);
      process.exitCode = 1;
      return;
    }

    // Filter out disabled instances (e.g., demo placeholders)
    const filtered = instances.filter((inst) => inst.name && inst.is_enabled !== false);

    if (filtered.length === 0) {
      console.log("No monitoring targets configured");
      console.log("");
      console.log("To add a monitoring target:");
      console.log("  postgres-ai mon targets add <connection-string> <name>");
      console.log("");
      console.log("Example:");
      console.log("  postgres-ai mon targets add 'postgresql://user:pass@host:5432/db' my-db");
      return;
    }

    for (const inst of filtered) {
      console.log(`Target: ${inst.name}`);
    }
  });
targets
  .command("add [connStr] [name]")
  .description("add monitoring target database")
  .option("--cluster <name>", "cluster label for this target (default: default)")
  .option("--name <name>", "explicit target name (supports spaces and Unicode with PGAI_DB_URL)")
  .option("--password-url <url>", "HTTP(S) URL returning ephemeral DB password (or PGAI_PASSWORD_URL)")
  .addHelpText("after", `
ClickHouse host metrics (non-interactive):
  export CLICKHOUSE_ORG_ID='<org-id>' CLICKHOUSE_KEY_ID='<key-id>' CLICKHOUSE_KEY_SECRET='<secret>'
  postgres-ai mon targets add 'postgresql://user:pass@host.pg.clickhouse.cloud:5432/db' my-db
Use an organization API key with the Basic Service API Reader role; an Admin key is not needed.
Writes instances.yml, host-metrics/clickhouse-my-db.yml and
host-metrics/clickhouse-my-db.secret (the key secret, mode 0600).
Re-running with the same name and connection string is safe; retry after fixing credentials or service state.

Supabase: with PGAI_SUPABASE_HOST_METRICS=true (environment or .env), writes host-metrics/supabase-<name>.yml.
RDS instance endpoint: writes RDS_DB_INSTANCE_IDENTIFIER, AWS_REGION, PGAI_CLUSTER and PGAI_NODE_NAME to .env; pgai-mon polls RDS with them.
pgai-mon reloads instances.yml and the host-metrics files by itself: nothing is restarted.

Environment:
  PGAI_DB_URL  the connection string, unless a postgres:// or postgresql:// URL is given
               (keeps the password out of argv). The only argument is then the name, of
               ASCII letters, digits, '.', '_', '=' and '-', with no password= or pwd=;
               anything else is refused. For existing names with spaces or Unicode,
               pass an explicit --name "Production DB". Set it for this command only:
                 PGAI_DB_URL='postgresql://user:pass@host:5432/db' postgres-ai mon targets add my-db
               Under sudo, pass it on stdin: sudo logs a variable kept with --preserve-env.
                 printf '%s\\n' "$URL" | sudo sh -c \\
                   'IFS= read -r PGAI_DB_URL; export PGAI_DB_URL; exec postgres-ai mon targets add my-db'
               sudo I/O logging (log_input in sudoers) records stdin: then read it from a
               file of mode 0600 in the root shell.
                 sudo sh -c \\
                   'IFS= read -r PGAI_DB_URL < /path/to/db-url; export PGAI_DB_URL; exec postgres-ai mon targets add my-db'
`)
  .action(async (connStr: string | undefined, name: string | undefined, options: { name?: string; cluster?: string; passwordUrl?: string }) => {
    const { instancesFile: file, projectDir } = await resolveOrInitPaths();
    // Automation passes the URL here, not in argv, where `ps` and the sudo
    // log would show the password. A connection string in argv still wins.
    const envUrl = process.env.PGAI_DB_URL || undefined;
    delete process.env.PGAI_DB_URL; // not for docker and compose
    const envPasswordUrl = process.env.PGAI_PASSWORD_URL?.trim() || undefined;
    delete process.env.PGAI_PASSWORD_URL;
    const passwordUrl = options.passwordUrl?.trim() || envPasswordUrl;
    if (options.name !== undefined) {
      if (name !== undefined || (connStr !== undefined && !looksLikeConnStr(connStr))) {
        console.error("--name cannot be combined with a positional target name");
        process.exitCode = 1;
        return;
      }
      name = options.name;
    }
    if (envUrl && (name === undefined || (options.name !== undefined && connStr === undefined)) && (connStr === undefined || !looksLikeConnStr(connStr))) {
      // Trimmed, and a blank argument is no name, as in `targets add <url> <name>`.
      const arg = connStr?.trim();
      if (options.name === undefined && arg && !isPlainTargetName(arg)) {
        console.error("PGAI_DB_URL is set: pass only the target name (ASCII letters, digits, '.', '_', '=', '-'; no password= or pwd=)");
        process.exitCode = 1;
        return;
      }
      if (options.name === undefined) name = arg;
      connStr = envUrl;
      // PGAI_DB_URL is the admin URL for prepare-db: show whose URL is saved,
      // once it is accepted (a refused one may hold the password in the user).
      let user = "";
      if (!("error" in defaultTargetName(splitChannelBinding(envUrl).uri, { allowPasswordless: Boolean(passwordUrl) }))) {
        try {
          user = decodeURIComponent(new URL(envUrl).username);
        } catch {
          user = new URL(envUrl).username;
        }
      }
      console.error(`Using PGAI_DB_URL${user ? ` (user ${user})` : ""}`);
    }
    await addTarget(file, projectDir, connStr, name, process.env, { cluster: options.cluster, passwordUrl });
  });
targets
  .command("remove <name>")
  .description("remove monitoring target database")
  .action(async (name: string) => {
    const { instancesFile: file, projectDir } = await resolveOrInitPaths();
    if (!fs.existsSync(file) || fs.lstatSync(file).isDirectory()) {
      console.error("instances.yml not found");
      process.exitCode = 1;
      return;
    }

    try {
      const target = loadInstances(file).find((instance) => instance.name === name);
      const removed = removeInstanceFromFile(file, name);
      if (!removed) {
        console.error(`Monitoring target '${name}' not found`);
        process.exitCode = 1;
        return;
      }
      console.log(`Monitoring target '${name}' removed`);
      // pgai-mon stops scraping a host-metrics file once it is gone.
      removeHostMetrics(projectDir, name);
      const supabaseFile = path.join(projectDir, "host-metrics", `supabase-${name}.yml`);
      if (SUPABASE_TARGET_NAME_RE.test(name) && fs.existsSync(supabaseFile)) fs.rmSync(supabaseFile);
      let rds: ReturnType<typeof rdsInstance>;
      try {
        rds = rdsInstance(new URL(target?.conn_str ?? "").hostname);
      } catch {
        // Not a URL: no RDS endpoint to look for.
      }
      if (rds && readEnvValue(projectDir, "RDS_DB_INSTANCE_IDENTIFIER") === rds.id) {
        if (!(await setRdsHostStats(projectDir, { RDS_DB_INSTANCE_IDENTIFIER: null, AWS_REGION: null, PGAI_CLUSTER: null, PGAI_NODE_NAME: null }))) process.exitCode = 1;
        console.log(`Host metrics: pgai-mon no longer polls RDS instance ${rds.id} (removed from .env)`);
      }

      await applyMonitoringTargetsConfig(projectDir);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`Error processing instances.yml: ${message}`);
      process.exitCode = 1;
    }
  });
targets
  .command("test <name>")
  .description("test monitoring target database connectivity")
  .action(async (name: string) => {
    const { projectDir, instancesFile: instancesPath } = await resolveOrInitPaths();
    if (!fs.existsSync(instancesPath) || fs.lstatSync(instancesPath).isDirectory()) {
      console.error("instances.yml not found");
      process.exitCode = 1;
      return;
    }

    let instances: Instance[];
    try {
      instances = loadInstances(instancesPath);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`Error parsing instances.yml: ${message}`);
      process.exitCode = 1;
      return;
    }
    const instance = instances.find((inst) => inst.name === name);

    if (!instance) {
      console.error(`Monitoring target '${name}' not found`);
      process.exitCode = 1;
      return;
    }

    if (!instance.conn_str) {
      console.error(`Connection string not found for monitoring target '${name}'`);
      process.exitCode = 1;
      return;
    }

    console.log(`Testing connection to monitoring target '${name}'...`);

    warnIfLaxSslmode(instance.conn_str);
    warnIfTransactionPoolerPort(instance.conn_str);
    const client = new Client(buildClientConfig(instance.conn_str, { connectionTimeoutMillis: 10000 }));

    try {
      try {
        await client.connect();
        const result = await client.query('select version();');
        console.log(`✓ Connection successful`);
        console.log(result.rows[0].version);
      } finally {
        await client.end();
      }
    } catch (error) {
      // pgai-mon is asked only for a name that does not resolve here; the
      // judge leaves every other error as it was. Token as in `mon health`.
      let collector: unknown;
      if (isNameResolutionError(error)) {
        const monToken = readEnvValue(projectDir, PGAI_MON_TOKEN_KEY) || undefined;
        collector = (await probePgaiMon(localPgaiMonUrl(projectDir), monToken)).collector;
      }
      const verdict = judgeTargetTestFailure(name, error, collector);
      for (const line of verdict.lines) (verdict.ok ? console.log : console.error)(line);
      if (!verdict.ok) process.exitCode = 1;
    }
  });

// Authentication and API key management

const auth = program.command("auth").description("authentication and API key management");

type AuthLoginOptions = { setKey?: string; port?: number; debug?: boolean; continueAfterLogin?: boolean };

async function runAuthLogin(opts: AuthLoginOptions) {
    // If --set-key is provided, store it directly without OAuth
    if (opts.setKey) {
      const trimmedKey = opts.setKey.trim();
      if (!trimmedKey) {
        console.error("Error: API key cannot be empty");
        process.exitCode = 1;
        return;
      }

      // Read existing config to check for defaultProject before updating
      const existingConfig = config.readConfig();
      const existingProject = existingConfig.defaultProject;

      config.writeConfig({ apiKey: trimmedKey });

      if (config.isGlobalTokenValue(trimmedKey)) {
        // A global token selects its org per command, so no stored org or
        // project can apply to it. writeConfig merges, so both must go
        // explicitly or a leftover would silently re-scope later commands.
        config.deleteConfigKeys(["orgId", "defaultProject"]);
        console.log(`API key saved to ${config.getConfigPath()}`);
        console.log("Scope: all organizations you belong to (global token)");
        console.log("\nOrg-specific commands need --org <alias> or --org-id <id> (or PGAI_ORG).");
        console.log("Run 'pgai orgs' to list the organizations this token can reach.");
        return;
      }

      // When API key is set directly, only clear orgId (org selection may differ).
      // Preserve defaultProject to avoid orphaning historical reports.
      // If the new key lacks access to the project, upload will fail with a clear error.
      config.deleteConfigKeys(["orgId"]);

      console.log(`API key saved to ${config.getConfigPath()}`);
      if (existingProject) {
        console.log(`Note: Your default project "${existingProject}" has been preserved.`);
        console.log(`      If this key belongs to a different account, use --project to specify a new one.`);
      }
      return;
    }

    // Otherwise, proceed with OAuth flow
    console.log("Starting authentication flow...\n");

    // Generate PKCE parameters
    const params = pkce.generatePKCEParams();

    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiBaseUrl, uiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

    if (opts.debug) {
      console.error(`Debug: Resolved API base URL: ${apiBaseUrl}`);
      console.error(`Debug: Resolved UI base URL: ${uiBaseUrl}`);
    }

    try {
      // Step 1: Start local callback server FIRST to get actual port
      console.log("Starting local callback server...");
      const requestedPort = opts.port || 0; // 0 = OS assigns available port
      const callbackServer = authServer.createCallbackServer(requestedPort, params.state, 120000); // 2 minute timeout

      // Wait for server to start and get the actual port
      const actualPort = await callbackServer.ready;
      // Use 127.0.0.1 to match the server bind address (avoids IPv6 issues on some hosts)
      const redirectUri = `http://127.0.0.1:${actualPort}/callback`;

      console.log(`Callback server listening on port ${actualPort}`);

      // Step 2: Initialize OAuth session on backend
      console.log("Initializing authentication session...");
      const initData = JSON.stringify({
        client_type: "cli",
        state: params.state,
        code_challenge: params.codeChallenge,
        code_challenge_method: params.codeChallengeMethod,
        redirect_uri: redirectUri,
      });

      // Build init URL by appending to the API base path (keep /api/general)
      const initUrl = new URL(`${apiBaseUrl}/rpc/oauth_init`);

      if (opts.debug) {
        console.error(`Debug: Trying to POST to: ${initUrl.toString()}`);
        console.error(`Debug: Request data: ${initData}`);
      }

      // Step 2: Initialize OAuth session on backend using fetch
      let initResponse: Response;
      try {
        initResponse = await fetch(initUrl.toString(), {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: initData,
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        console.error(`Failed to connect to API: ${message}`);
        callbackServer.server.stop();
        process.exit(1);
        return;
      }

      if (!initResponse.ok) {
        const data = await initResponse.text();
        console.error(`Failed to initialize auth session: ${initResponse.status}`);

        // Check if response is HTML (common for 404 pages)
        if (data.trim().startsWith("<!") || data.trim().startsWith("<html")) {
          console.error("Error: Received HTML response instead of JSON. This usually means:");
          console.error("  1. The API endpoint URL is incorrect");
          console.error("  2. The endpoint does not exist (404)");
          console.error(`\nAPI URL attempted: ${initUrl.toString()}`);
          console.error("\nPlease verify the --api-base-url parameter.");
        } else {
          console.error(data);
        }

        callbackServer.server.stop();
        process.exit(1);
        return;
      }

      // Step 3: Open browser
      // Pass api_url so UI calls oauth_approve on the same backend where oauth_init created the session
      const authUrl = `${uiBaseUrl}/cli/auth?state=${encodeURIComponent(params.state)}&code_challenge=${encodeURIComponent(params.codeChallenge)}&code_challenge_method=S256&redirect_uri=${encodeURIComponent(redirectUri)}&api_url=${encodeURIComponent(apiBaseUrl)}`;

      if (opts.debug) {
        console.error(`Debug: Auth URL: ${authUrl}`);
      }

      console.log(`\nOpening browser for authentication...`);
      console.log(`If browser does not open automatically, visit:\n${authUrl}\n`);

      openInBrowser(authUrl);

      // Step 4: Wait for callback
      console.log("Waiting for authorization...");
      console.log("(Press Ctrl+C to cancel)\n");

      // Handle Ctrl+C gracefully
      const cancelHandler = () => {
        console.log("\n\nAuthentication cancelled by user.");
        callbackServer.server.stop();
        process.exit(130); // Standard exit code for SIGINT
      };
      process.on("SIGINT", cancelHandler);

      try {
        const { code } = await callbackServer.promise;

        // Remove the cancel handler after successful auth
        process.off("SIGINT", cancelHandler);

        // Step 5: Exchange code for token using fetch
        console.log("\nExchanging authorization code for API token...");
        const exchangeData = JSON.stringify({
          authorization_code: code,
          code_verifier: params.codeVerifier,
          state: params.state,
        });
        const exchangeUrl = new URL(`${apiBaseUrl}/rpc/oauth_token_exchange`);

        let exchangeResponse: Response;
        try {
          exchangeResponse = await fetch(exchangeUrl.toString(), {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: exchangeData,
          });
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          console.error(`Exchange request failed: ${message}`);
          process.exit(1);
          return;
        }

        const exchangeBody = await exchangeResponse.text();

        if (!exchangeResponse.ok) {
          console.error(`Failed to exchange code for token: ${exchangeResponse.status}`);

          // Check if response is HTML (common for 404 pages)
          if (exchangeBody.trim().startsWith("<!") || exchangeBody.trim().startsWith("<html")) {
            console.error("Error: Received HTML response instead of JSON. This usually means:");
            console.error("  1. The API endpoint URL is incorrect");
            console.error("  2. The endpoint does not exist (404)");
            console.error(`\nAPI URL attempted: ${exchangeUrl.toString()}`);
            console.error("\nPlease verify the --api-base-url parameter.");
          } else {
            console.error(exchangeBody);
          }

          process.exit(1);
          return;
        }

        try {
          const result = JSON.parse(exchangeBody);
          const apiToken = result.api_token || result?.[0]?.result?.api_token; // There is a bug with PostgREST Caching that may return an array, not single object, it's a workaround to support both cases.
          const orgId = result.org_id || result?.[0]?.result?.org_id; // There is a bug with PostgREST Caching that may return an array, not single object, it's a workaround to support both cases.

          // Guard: a 200 response with valid JSON may still lack the API token
          // or the org id (e.g. an error object returned with 200, or a response
          // schema change). config.writeConfig merges new values over the existing
          // config and JSON.stringify drops undefined keys, so writing an undefined
          // apiKey/orgId would silently wipe the user's existing credentials — and
          // an undefined orgId is also treated as an "org change", spuriously
          // clearing defaultProject. Fail loudly and leave the existing config
          // untouched when either field is missing.
          const tokenValid = typeof apiToken === "string" && apiToken.length > 0;
          // A GLOBAL token legitimately has no org: it reaches every org the
          // user belongs to, and each request names one. So org_id is only
          // required for the per-org kind. Detect from the token itself rather
          // than the response's `kind` field, so this keeps working against a
          // backend that predates that field.
          const isGlobal = config.isGlobalTokenValue(apiToken);
          const orgIdValid = isGlobal || (orgId !== undefined && orgId !== null && orgId !== "");
          if (!tokenValid || !orgIdValid) {
            const missingField = !tokenValid ? "an API token" : "an organization ID";
            console.error(`Authentication failed: server response did not include ${missingField}.`);
            console.error("Your existing configuration has been left unchanged.");
            if (opts.debug) {
              console.error(`Debug: exchange response body: ${exchangeBody}`);
            }
            process.exit(1);
            return;
          }

          // Step 6: Save token to config
          // Check if org changed to decide whether to preserve defaultProject
          const existingConfig = config.readConfig();
          const existingOrgId = existingConfig.orgId;
          const existingProject = existingConfig.defaultProject;

          if (isGlobal) {
            config.writeConfig({
              apiKey: apiToken,
              baseUrl: apiBaseUrl,
            });

            // writeConfig MERGES over the existing file, so a leftover orgId
            // from a previous per-org login would survive and silently re-scope
            // every command to an organization the user did not name. Nothing
            // sticky belongs to a global token; delete both.
            config.deleteConfigKeys(["orgId", "defaultProject"]);

            console.log("\nAuthentication successful!");
            console.log(`API key saved to: ${config.getConfigPath()}`);
            console.log("Scope: all organizations you belong to (global token)");
            if (existingOrgId != null || existingProject) {
              console.log(
                "\nNote: the previously stored organization and default project have been cleared —"
              );
              console.log("      a global token selects its organization per command.");
            }
            console.log("\nOrg-specific commands now need an organization:");
            console.log("  pgai issues list --org <alias>       # or --org-id <id>");
            console.log("  PGAI_ORG=<alias> pgai issues list    # for scripts and agents");
            console.log("\nRun 'pgai orgs' to list the organizations this token can reach.");
            if (opts.continueAfterLogin) return;
            process.exit(0);
          }

          const orgChanged = existingOrgId != null && existingOrgId !== orgId;

          config.writeConfig({
            apiKey: apiToken,
            baseUrl: apiBaseUrl,
            orgId: orgId,
          });

          // Only clear defaultProject if org actually changed
          if (orgChanged && existingProject) {
            config.deleteConfigKeys(["defaultProject"]);
            console.log(`\nNote: Organization changed (${existingOrgId} → ${orgId}).`);
            console.log(`      Default project "${existingProject}" has been cleared.`);
          }

          console.log("\nAuthentication successful!");
          console.log(`API key saved to: ${config.getConfigPath()}`);
          console.log(`Organization ID: ${orgId}`);
          if (!orgChanged && existingProject) {
            console.log(`Default project: ${existingProject} (preserved)`);
          }
          console.log(`\nYou can now use the CLI without specifying an API key.`);
          if (opts.continueAfterLogin) return;
          process.exit(0);
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          console.error(`Failed to parse response: ${message}`);
          process.exit(1);
        }

      } catch (err) {
        // Remove the cancel handler in error case too
        process.off("SIGINT", cancelHandler);

        const message = err instanceof Error ? err.message : String(err);

        // Provide more helpful error messages
        if (message.includes("timeout")) {
          console.error(`\nAuthentication timed out.`);
          console.error(`This usually means you closed the browser window without completing authentication.`);
          console.error(`Please try again and complete the authentication flow.`);
        } else {
          console.error(`\nAuthentication failed: ${message}`);
        }

        process.exit(1);
      }

    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`Authentication error: ${message}`);
      process.exit(1);
    }
}

function configureLoginCommand(command: Command): Command {
  return command
    .description("authenticate via browser (OAuth) or store API key directly")
    .option("--set-key <key>", "store API key directly without OAuth flow")
    .option("--port <port>", "local callback server port (default: random)", parseInt)
    .option("--debug", "enable debug output");
}

configureLoginCommand(auth.command("login", { isDefault: true }))
  .action(runAuthLogin);

configureLoginCommand(program.command("login"))
  .action(runAuthLogin);

auth
  .command("show-key")
  .description("show API key (masked)")
  .action(async () => {
    const cfg = config.readConfig();
    if (!cfg.apiKey) {
      console.log("No API key configured");
      console.log(`\nTo authenticate, run: pgai auth`);
      return;
    }
    console.log(`Current API key: ${maskSecret(cfg.apiKey)}`);
    if (config.isGlobalToken(cfg)) {
      console.log("Scope: all organizations you belong to (global token)");
      console.log("       org-specific commands need --org / --org-id (or PGAI_ORG)");
    } else if (cfg.orgId) {
      console.log(`Organization ID: ${cfg.orgId}`);
    }
    console.log(`Config location: ${config.getConfigPath()}`);
  });

auth
  .command("remove-key")
  .description("remove API key")
  .action(async () => {
    // Check both new config and legacy config
    const newConfigPath = config.getConfigPath();
    const hasNewConfig = fs.existsSync(newConfigPath);
    let legacyPath: string;
    try {
      const { projectDir } = await resolveOrInitPaths();
      legacyPath = path.resolve(projectDir, ".pgwatch-config");
    } catch {
      legacyPath = path.resolve(process.cwd(), ".pgwatch-config");
    }
    const hasLegacyConfig = fs.existsSync(legacyPath) && fs.statSync(legacyPath).isFile();

    if (!hasNewConfig && !hasLegacyConfig) {
      console.log("No API key configured");
      return;
    }

    // Remove from new config
    if (hasNewConfig) {
      config.deleteConfigKeys(["apiKey", "orgId"]);
    }

    // Remove from legacy config
    if (hasLegacyConfig) {
      try {
        const content = fs.readFileSync(legacyPath, "utf8");
        const filtered = content
          .split(/\r?\n/)
          .filter((l) => !/^api_key=/.test(l))
          .join("\n")
          .replace(/\n+$/g, "\n");
        fs.writeFileSync(legacyPath, filtered, "utf8");
      } catch (err) {
        // If we can't read/write the legacy config, just skip it
        console.warn(`Warning: Could not update legacy config: ${err instanceof Error ? err.message : String(err)}`);
      }
    }

    console.log("API key removed");
    console.log(`\nTo authenticate again, run: pgai auth`);
  });
mon
  .command("generate-grafana-password")
  .description("generate Grafana password for monitoring services")
  .action(async () => {
    const { projectDir } = await resolveOrInitPaths();
    const cfgPath = path.resolve(projectDir, ".pgwatch-config");

    try {
      // As ensureGrafanaPassword generates it: no external tool needed.
      const newPassword = crypto.randomBytes(12).toString("base64");

      // Grafana reads GF_SECURITY_ADMIN_PASSWORD only when it creates its
      // database, so a running Grafana is told directly. The password goes on
      // stdin, not argv. A failure here leaves the saved password as it was.
      // This project's running Grafana, by its compose labels (no fixed name).
      const container = projectContainers(projectDir)?.get("grafana") || "";
      const running = container !== "";
      if (running) {
        const applied = childProcess.spawnSync(
          "docker",
          ["exec", "-i", container, "grafana", "cli", "admin", "reset-admin-password", "--password-from-stdin"],
          { input: `${newPassword}\n`, encoding: "utf8" },
        );
        if (applied.status !== 0) {
          const detail = String(applied.stderr || applied.stdout || "").trim().split(/\r?\n/).slice(-3).join("\n");
          console.error(`Failed to set the password in Grafana; the saved password is unchanged.${detail ? `\n${detail}` : ""}`);
          process.exitCode = 1;
          return;
        }
      }

      // Read existing config
      let configContent = "";
      if (fs.existsSync(cfgPath)) {
        const stats = fs.statSync(cfgPath);
        if (stats.isDirectory()) {
          console.error(".pgwatch-config is a directory, expected a file. Skipping read.");
        } else {
          configContent = fs.readFileSync(cfgPath, "utf8");
        }
      }

      // Update or add grafana_password
      const lines = configContent.split(/\r?\n/).filter((l) => !/^grafana_password=/.test(l));
      lines.push(`grafana_password=${newPassword}`);

      // Write back
      // Same file as the api_key writer above: once `mon local-install` has run
      // it carries the credential, so it must not be left at umask default.
      fs.writeFileSync(cfgPath, lines.filter(Boolean).join("\n") + "\n", {
        encoding: "utf8",
        mode: 0o600,
      });
      try {
        fs.chmodSync(cfgPath, 0o600);
      } catch {
        /* best-effort hardening; the file is already written */
      }

      console.log("✓ New Grafana password generated and saved");
      console.log("\nNew credentials:");
      console.log(`  URL:      ${grafanaUrl(projectDir)}`);
      console.log("  Username: monitor");
      console.log(`  Password: ${newPassword}`);
      if (running) {
        console.log("\nGrafana is running and now uses this password.");
      } else {
        console.log("\nGrafana is not running. A new install starts with this password;");
        console.log("an existing one keeps its old password until you start it and run this command again.");
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error(`Failed to generate password: ${message}`);
      process.exitCode = 1;
    }
  });
mon
  .command("show-grafana-credentials")
  .description("show Grafana credentials for monitoring services")
  .action(async () => {
    const { projectDir } = await resolveOrInitPaths();
    const cfgPath = path.resolve(projectDir, ".pgwatch-config");
    if (!fs.existsSync(cfgPath)) {
      console.error("Configuration file not found. Run 'postgres-ai mon local-install' first.");
      process.exitCode = 1;
      return;
    }

    const stats = fs.statSync(cfgPath);
    if (stats.isDirectory()) {
      console.error(".pgwatch-config is a directory, expected a file. Cannot read credentials.");
      process.exitCode = 1;
      return;
    }

    const content = fs.readFileSync(cfgPath, "utf8");
    const lines = content.split(/\r?\n/);
    let password = "";
    for (const line of lines) {
      const m = line.match(/^grafana_password=(.+)$/);
      if (m) {
        password = m[1].trim();
        break;
      }
    }
    if (!password) {
      console.error("Grafana password not found in configuration");
      process.exitCode = 1;
      return;
    }
    console.log("\nGrafana credentials:");
    console.log(`  URL:      ${grafanaUrl(projectDir)}`);
    console.log("  Username: monitor");
    console.log(`  Password: ${password}`);

    // pgai-mon's token is never printed: say where it is.
    if (readEnvValue(projectDir, PGAI_MON_TOKEN_KEY)) {
      console.log(`\npgai-mon bearer token: ${PGAI_MON_TOKEN_KEY} in ${path.resolve(projectDir, ".env")}`);
    }
    console.log("");
  });

/**
 * Interpret escape sequences in a string (e.g., \n -> newline)
 * Note: In regex, to match literal backslash-n, we need \\n in the pattern
 * which requires \\\\n in the JavaScript string literal
 */
function interpretEscapes(str: string): string {
  // First handle double backslashes by temporarily replacing them
  // Then handle other escapes, then restore double backslashes as single
  return str
    .replace(/\\\\/g, '\x00') // Temporarily mark double backslashes
    .replace(/\\n/g, '\n') // Match literal backslash-n (\\\\n in JS string -> \\n in regex -> matches \n)
    .replace(/\\t/g, '\t')
    .replace(/\\r/g, '\r')
    .replace(/\\"/g, '"')
    .replace(/\\'/g, "'")
    .replace(/\x00/g, '\\'); // Restore double backslashes as single
}

// Issues management
const orgsCommand = program
  .command("orgs")
  .description("list organizations this credential can reach")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (opts: { debug?: boolean; json?: boolean }) => {
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      // Deliberately takes NO --org: this is the discovery call you make in
      // order to choose one, so it must answer before an org is selected. The
      // backend authenticates it via api_token_principal for the same reason.
      const orgs = await listOrgs({ apiKey, apiBaseUrl, debug: !!opts.debug });
      if (!Array.isArray(orgs) || orgs.length === 0) {
        console.error("This credential cannot reach any organization.");
        process.exitCode = 1;
        return;
      }
      printResult(orgs, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });


orgsCommand.command("create")
  .description("create an organization (requires a global user token; no org selection needed)")
  .requiredOption("--name <name>", "organization display name")
  .option("--alias <alias>", "unique organization alias (default: generated from name)")
  .option("--json", "output the created organization as JSON")
  .addHelpText("after", "\nExample: pgai orgs create --name 'My team' --alias my-team --json\nGet a global user token with 'pgai auth login': choose 'All my organizations (global token)'\n(preselected when you have no organization yet), or create one at\nhttps://console.postgres.ai/profile/global-tokens and run 'pgai auth --set-key <token>'.")
  .action(async (opts: {name: string; alias?: string; json?: boolean}) => {
    try {
      const rootOpts = program.opts<CliOptions>();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) throw new Error("API key is required. Run 'pgai auth login' first or set --api-key.");
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, config.readConfig());
      const result = await createOrg({apiKey, apiBaseUrl, name: opts.name, alias: opts.alias});
      // The parent `orgs` also defines --json and Commander hands it the flag
      // even when it follows `create`, so read both.
      printResult(result, opts.json || orgsCommand.opts<{json?: boolean}>().json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

/**
 * `mon sql --local`: the query goes straight to this install's pgai-mon. The
 * token is read from the project's .env and sent as a header only.
 */
async function runMonSqlLocal(query: string, opts: SqlOptions): Promise<void> {
  try {
    if (opts.instance || opts.project) {
      console.error("--local queries this box's pgai-mon: it takes no --instance or --project.");
      process.exitCode = 1;
      return;
    }
    const timeoutS = opts.timeout ? parseDurationSeconds(opts.timeout) : 120;
    if (timeoutS === null || timeoutS < 1) {
      console.error(`Invalid --timeout ${opts.timeout}: expected a duration like 60s or 2m.`);
      process.exitCode = 1;
      return;
    }
    // The project around the working directory, else the default install's.
    const projectDir = healthProjectDir();
    const token = readEnvValue(projectDir, PGAI_MON_TOKEN_KEY);
    if (!token) {
      console.error(`No PGAI_MON_TOKEN in ${path.join(projectDir, ".env")}: is this a monitoring install? ('postgresai mon local-install' writes it)`);
      process.exitCode = 1;
      return;
    }
    const result = await runLocalSql(localPgaiMonUrl(projectDir), token, query, timeoutS * 1000);
    console.log(opts.json ? sqlJson(result) : renderSql(result));
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exitCode = 1;
  }
}

withOrgOptions(mon.command("sql"))
  .description("run a read-only SQL query on a monitoring instance's own metric store (pgai-mon)")
  .argument("<query>", "one read-only SQL statement over pgai-mon's views (see its /schema)")
  .option("--instance <uuid>", "monitoring instance id (default: this box's .pgwatch-config); not with --project")
  .option("--project <id|alias>", "the project's monitoring instance, by project id, alias or name; not with --instance")
  .option("--timeout <duration>", "how long to wait for an answer (default: sized from the instance's poll pacing; 11m if the platform does not report it)")
  .option("--json", "output the raw result payload")
  .option("--local", "query this box's pgai-mon directly (127.0.0.1:8765, or PGAI_MON_PORT from the install's .env; token from the same .env); no API key needed")
  .addHelpText("after", `
Example:
  pgai mon sql --project my-db "select metric, count(*) from series group by 1 order by 2 desc limit 10"
  pgai mon sql --local "select metric, count(*) from series group by 1 order by 2 desc limit 10"
`)
  .action(async (query: string, opts: SqlOptions) => {
    if (opts.local) {
      await runMonSqlLocal(query, opts);
      return;
    }
    // The job id once there is one, so an error before the slow-answer line
    // still names the job (postgresai!479 REV).
    let queuedJobId: string | null = null;
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        console.error("On the monitoring box itself, 'pgai mon sql --local' queries pgai-mon directly without one.");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      if (opts.instance && opts.project) {
        console.error("Pass --instance or --project, not both.");
        process.exitCode = 1;
        return;
      }
      const instanceId =
        opts.instance ||
        (opts.project
          ? await resolveMonitoringInstanceId({
              apiKey,
              apiBaseUrl,
              project: opts.project,
              orgId: configOrgIdForBody(apiKey, cfg.orgId),
            })
          : readInstanceIdFromProject());
      if (!instanceId) {
        console.error("No monitoring instance. Pass --project <id|alias> or --instance <uuid>, or run this on a box whose");
        console.error(".pgwatch-config has an instance_id (written by 'pgai mon local-install').");
        process.exitCode = 1;
        return;
      }

      // 11m, not 60s. The first answer cannot arrive before the instance's
      // next poll, and `app.settings.instance_job_poll_idle_ms` defaults to
      // 600000 -- ten minutes. A 60s default therefore timed out on a
      // perfectly healthy box every time outside a rig tuned down for testing.
      const explicitTimeoutS = opts.timeout ? parseDurationSeconds(opts.timeout) : null;
      if (opts.timeout && (explicitTimeoutS === null || explicitTimeoutS < 1)) {
        console.error(`Invalid --timeout ${opts.timeout}: expected a duration like 60s or 2m.`);
        process.exitCode = 1;
        return;
      }

      const { jobId, firstAnswerEstimateS } = await enqueueQuery(apiKey, { instanceId, query }, { apiBaseUrl });
      queuedJobId = jobId;

      // Size the wait from what the server SAID rather than from a constant
      // that is only right for one configuration. The estimate is the
      // instance's poll pacing; jitter is +/-20%, and the job still has to run,
      // so wait comfortably past it. Absent -- an older platform, or one that
      // does not send it -- falls back to the default, never to zero.
      const timeoutS =
        explicitTimeoutS ??
        queryTimeoutSeconds(firstAnswerEstimateS);

      // One line, not three: the id makes the answer recoverable if the user
      // interrupts, and the pacing is why the wait is long. Both on stderr so
      // --json stdout stays machine-readable. Only once the answer is slow: on
      // a held (long-poll) channel it usually arrives in about a second, and
      // "polls roughly every 30s" is then simply untrue (platform-all#933).
      const announce = () =>
        console.error(
          firstAnswerEstimateS === null
            ? `Queued as job ${jobId}; waiting up to ${formatSeconds(timeoutS)} for the instance's next poll.`
            : `Queued as job ${jobId}; this instance polls roughly every ${formatSeconds(firstAnswerEstimateS)} ` +
                `(jittered, so sometimes longer). Waiting up to ${formatSeconds(timeoutS)}.`,
        );

      const res = await awaitQueryResult(apiKey, jobId, {
        apiBaseUrl,
        timeoutMs: timeoutS * 1000,
        onSlow: announce,
      });

      if (!isTerminal(res.status)) {
        // Not lost, just not arrived — and WHICH of the two situations it is
        // decides what to do. The poll already knows.
        console.error(`Timed out after ${timeoutS}s. Job ${jobId} is still ${res.status}.`);
        console.error(
          res.status === "queued"
            ? "Nothing has claimed it: check the instance-jobs container is running on that instance " +
                "(`postgresai mon health`; it is behind a compose profile, enabled with " +
                "`mon local-install --instance-jobs`), or wait — a first collection can queue " +
                "~20 periods ahead of it."
            : "The instance is working on it — wait, or re-run with a longer --timeout.",
        );
        process.exitCode = 1;
        return;
      }
      if (res.status !== "done" || res.outcome !== "ok") {
        // Verbatim: the box's own words about what went wrong are the useful
        // part, and paraphrasing them loses the store's error text.
        console.error(queryFailureMessage(res));
        process.exitCode = 1;
        return;
      }
      if (!res.result) {
        console.error("The job finished but carried no result.");
        process.exitCode = 1;
        return;
      }
      if (opts.json) {
        console.log(sqlJson(res.result));
        return;
      }
      console.log(renderSql(res.result));
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      if (queuedJobId) console.error(`Job ${queuedJobId} was queued; it was not re-sent.`);
      process.exitCode = 1;
    }
  });

withOrgOptions(mon.command("dashboard"))
  .description("inspect a Monitoring v4 dashboard or panel (cached time-series + filled DuckDB SQL) from a Console URL or flags")
  .argument("[url]", "Console dashboard URL (carries org, instance, dashboard uid, from/to, var-*, and optional panel=<id>)")
  .option("--instance <uuid>", "monitoring instance UUID (overrides URL)")
  .option("--project <id|alias>", "project id, alias or name (when no URL or --instance is passed)")
  .option("--uid <uid>", "dashboard UID (default: first dashboard; overrides URL)")
  .option("--panel <id>", "numeric panel ID to focus on (default: first 12 panels; overrides URL)", (v) => (/^\d+$/.test(v) ? Number(v) : NaN))
  .option("--from <time>", "start time: ISO UTC, epoch ms/s, or relative like now-6h (default: now-6h; overrides URL)")
  .option("--to <time>", "end time: ISO UTC, epoch ms/s, or relative like now or now-1h (default: now; overrides URL)")
  .option("--var <key=value>", "dashboard filter variable (overrides URL var; repeatable for multi-value)", (val: string, prev: string[] = []) => [...prev, val], [] as string[])
  .option("--no-sql", "omit filled DuckDB SQL from output")
  .option("--raw", "include all series, rows, and un-downsampled points (default caps: 8 series, 20/15 table rows)")
  .option("--timeout <duration>", "wait budget for uncached panels (default: 90s; max: 1800s)")
  .option("--json", "output structured JSON instead of Markdown")
  .addHelpText("after", `
Examples:
  pgai mon dashboard "https://console.postgres.ai/acme/monitoring/instances/<uuid>/dashboards/node-overview?from=now-6h&to=now&panel=14"
  pgai mon dashboard --org acme --project my-db --uid node-overview --panel 14 --from now-1h --to now
`)
  .action(async (urlArg: string | undefined, opts: OrgOptions & {
    instance?: string;
    project?: string;
    uid?: string;
    panel?: number;
    from?: string;
    to?: string;
    var?: string[];
    sql?: boolean;
    raw?: boolean;
    timeout?: string;
    json?: boolean;
  }) => {
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      const parsed = urlArg ? parseDashboardUrl(urlArg) : null;
      if (urlArg && !parsed) {
        console.error(`Invalid PostgresAI Console dashboard URL: ${urlArg}`);
        process.exitCode = 1;
        return;
      }

      if (opts.instance && opts.project) {
        console.error("Pass --instance or --project, not both.");
        process.exitCode = 1;
        return;
      }

      const instanceId =
        opts.instance ||
        parsed?.instanceId ||
        (opts.project
          ? await resolveMonitoringInstanceId({
              apiKey,
              apiBaseUrl,
              project: opts.project,
              orgId: configOrgIdForBody(apiKey, cfg.orgId),
            })
          : readInstanceIdFromProject());
      if (!instanceId) {
        console.error("No monitoring instance. Pass a Console dashboard URL, --instance <uuid>, or --project <id|alias>.");
        process.exitCode = 1;
        return;
      }

      const vars: Record<string, string | string[]> = { ...(parsed?.vars ?? {}) };
      const flagVars: Record<string, string[]> = Object.create(null);
      for (const entry of opts.var ?? []) {
        const eq = entry.indexOf("=");
        if (eq <= 0) {
          console.error(`Invalid --var "${entry}": expected key=value.`);
          process.exitCode = 1;
          return;
        }
        const k = entry.slice(0, eq).trim();
        const v = entry.slice(eq + 1);
        if (!isValidDashboardVarName(k)) {
          console.error(`Invalid --var name "${k}": expected letters, digits, and underscores.`);
          process.exitCode = 1;
          return;
        }
        if (!Object.prototype.hasOwnProperty.call(flagVars, k)) flagVars[k] = [];
        flagVars[k]!.push(v);
      }
      for (const [k, list] of Object.entries(flagVars)) {
        vars[k] = list.length === 1 ? list[0]! : list;
      }

      const panelId = opts.panel !== undefined ? opts.panel : parsed?.panelId;
      if (panelId !== undefined && (!Number.isSafeInteger(panelId) || panelId < 0)) {
        console.error(`Invalid --panel value: expected a non-negative integer.`);
        process.exitCode = 1;
        return;
      }

      const timeoutS = opts.timeout ? parseDurationSeconds(opts.timeout) : 90;
      if (timeoutS === null || timeoutS < 1 || timeoutS > 1800) {
        console.error(`Invalid --timeout ${opts.timeout}: expected a duration between 1s and 1800s (e.g. 60s or 2m).`);
        process.exitCode = 1;
        return;
      }

      const result = await fetchMonitoringDashboard({
        apiKey,
        apiBaseUrl,
        org: orgLabelFromScope(getActiveOrgScope()),
        instanceId,
        uid: opts.uid ?? parsed?.uid,
        panelId,
        from: opts.from ?? parsed?.from,
        to: opts.to ?? parsed?.to,
        vars,
        includeSql: opts.sql !== false,
        raw: !!opts.raw,
        timeoutMs: timeoutS * 1000,
      });

      if (opts.json) {
        console.log(JSON.stringify(result, null, 2));
      } else {
        console.log(formatDashboardMarkdown(result));
      }
      if (result.incomplete) {
        process.exitCode = 1;
      }
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

// Kept so a script that still calls it fails with a pointer, not "unknown command".
program
  .command("promql", { hidden: true })
  .description("removed: use 'pgai mon sql'")
  .allowUnknownOption()
  .allowExcessArguments()
  .action(() => {
    console.error("pgai promql was removed with VictoriaMetrics: query the metric store with 'pgai mon sql' instead (see 'pgai mon sql --help').");
    process.exitCode = 1;
  });

const issues = program.command("issues").description("issues management");

withOrgOptions(issues.command("list"))
  .description("list issues")
  .option("--status <status>", "filter by status: open (default), closed, or all")
  .option("--limit <n>", `max number of issues to return (default: ${DEFAULT_ISSUES_LIMIT}; the API returns at most ${MAX_ISSUES_PER_REQUEST})`, parseInt)
  .option("--offset <n>", "number of issues to skip (default: 0)", parseInt)
  .option("--hidden-only", "list only hidden issues (PostgresAI staff)")
  .option("--priority <list>", "only issues with any of these P labels, e.g. P1 or P1,P2 (each row's priority is its most urgent P label)")
  .option("--updated-after <time>", "only issues updated after this ISO date or time, e.g. 2026-11-01T09:00:00Z; no offset = UTC. Not for watching: a newly published issue keeps its creation time, and new comments do not change updated_at")
  .option("--sort <order>", "id (default: newest created first) or updated (last updated first)")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (opts: OrgOptions & { status?: string; limit?: number; offset?: number; hiddenOnly?: boolean; priority?: string; updatedAfter?: string; sort?: string; debug?: boolean; json?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Fetching issues...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      // The preAction hook already resolved the org selection and exited on
      // failure, so consume the stashed scope rather than re-resolving it here
      // (a second resolveOrgScope pass is redundant work and a second code path
      // that would have to stay behavior-identical). Mirrors `issues create`.
      const orgScope = getActiveOrgScope() ?? { source: "token" };
      // Under a global token the org lives in the request headers, not in a
      // client-side filter; the stored orgId (if any) belongs to a per-org
      // token and must not leak into a global-token request.
      const orgId = configOrgIdForBody(apiKey, cfg.orgId);

      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      // Open issues are the ones a user acts on, so they are the default;
      // closed ones show only on an explicit --status closed|all (#367).
      const statusArg = (opts.status ?? "open").trim().toLowerCase();
      let statusFilter: "open" | "closed" | undefined;
      if (statusArg === "open" || statusArg === "closed") {
        statusFilter = statusArg;
      } else if (statusArg !== "all") {
        spinner.stop();
        console.error("--status must be open, closed, or all");
        process.exitCode = 1;
        return;
      }

      // List filters (#543). Checked before any request, so a typo never
      // lists everything.
      let priorities: IssuePriority[] | undefined;
      let updatedAfter: string | undefined;
      let sort: IssuesSort | undefined;
      try {
        if (opts.priority !== undefined) priorities = parseIssuePriorities(opts.priority);
        if (opts.updatedAfter !== undefined) updatedAfter = parseUpdatedAfter(opts.updatedAfter, "updated-after");
        if (opts.sort !== undefined) sort = parseIssuesSort(opts.sort);
      } catch (err) {
        spinner.stop();
        console.error(`--${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
        return;
      }

      const page = await fetchIssuesPage({
        apiKey,
        apiBaseUrl,
        orgId,
        orgScope,
        status: statusFilter,
        limit: opts.limit,
        offset: opts.offset,
        hiddenOnly: !!opts.hiddenOnly,
        priorities,
        updatedAfter,
        sort,
        debug: !!opts.debug,
      });
      spinner.stop();
      const result = page.items;
      // Same row shape as list_issues: label names and the priority read
      // from them (#543); presentIssue keeps the status word and is_hidden rule.
      const trimmed = Array.isArray(result) ? result.map(presentIssueListItem) : result;
      printResult(trimmed, opts.json);
      // Where this page sits in the whole list, on every call: stdout stays
      // the bare array, and an agent reading both streams learns whether it
      // has everything.
      const summary = issuesPageSummary({
        shown: Array.isArray(result) ? result.length : 0,
        offset: page.offset,
        total: page.total,
        status: statusFilter,
        hiddenOnly: !!opts.hiddenOnly,
        priorities,
        updatedAfter,
      });
      if (summary) console.error(summary);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(issues.command("view <issueId>"))
  .description("view issue details and comments")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (issueId: string, opts: { debug?: boolean; json?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Fetching issue...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }

      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      const issue = await fetchIssue({ apiKey, apiBaseUrl, issueId, debug: !!opts.debug });
      if (!issue) {
        spinner.stop();
        console.error("Issue not found");
        process.exitCode = 1;
        return;
      }

      spinner.update("Fetching comments...");
      // "Seen by" (platform-all #1085): opening the issue here records the
      // token owner, via CLI, or via AI agent when an agent runs the CLI
      // (cliViewVia); seen_by is omitted when the platform has no such rpc
      // yet. recordIssueView never rejects, so it runs alongside.
      const [comments, seenBy] = await Promise.all([
        fetchIssueComments({ apiKey, apiBaseUrl, issueId, debug: !!opts.debug }),
        recordIssueView({ apiKey, apiBaseUrl, issueId, via: cliViewVia(), debug: !!opts.debug }),
      ]);
      spinner.stop();
      const combined = { issue: { ...presentIssue(issue), ...(seenBy ? { seen_by: seenBy } : {}) }, comments };
      printResult(combined, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(issues.command("post-comment <issueId> <content>"))
  .description("post a new comment to an issue")
  .option("--parent <uuid>", "parent comment id")
  .option(
    "--attach <path>",
    "attach a file (uploads to storage and appends a markdown link; repeatable)",
    (value: string, previous: string[]) => {
      previous.push(value);
      return previous;
    },
    [] as string[]
  )
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (issueId: string, content: string, opts: { parent?: string; attach?: string[]; debug?: boolean; json?: boolean }) => {
    // Interpret escape sequences in content (e.g., \n -> newline)
    if (opts.debug) {
      // eslint-disable-next-line no-console
      console.error(`Debug: Original content: ${JSON.stringify(content)}`);
    }
    content = interpretEscapes(content);
    if (opts.debug) {
      // eslint-disable-next-line no-console
      console.error(`Debug: Interpreted content: ${JSON.stringify(content)}`);
    }

    const attachPaths = Array.isArray(opts.attach) ? opts.attach : [];
    const spinner = createTtySpinner(
      process.stdout.isTTY ?? false,
      attachPaths.length > 0 ? "Uploading attachments..." : "Posting comment..."
    );
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl, storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      let augmentedContent = content;
      if (attachPaths.length > 0) {
        const uploaded = await uploadAttachments({
          apiKey,
          storageBaseUrl,
          attachmentPaths: attachPaths,
          debug: !!opts.debug,
        });
        augmentedContent = appendAttachmentsToContent(content, uploaded);
        spinner.update("Posting comment...");
      }

      const result = await createIssueComment({
        apiKey,
        apiBaseUrl,
        issueId,
        content: augmentedContent,
        parentCommentId: opts.parent,
        debug: !!opts.debug,
      });
      spinner.stop();
      printResult(result, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(issues.command("create <title>"))
  .description("create a new issue")
  .option("--project-id <id>", "project id", (v) => parseInt(v, 10))
  .option("--description <text>", "issue description (use \\n for newlines)")
  .option(
    "--label <label>",
    "issue label (repeatable)",
    (value: string, previous: string[]) => {
      previous.push(value);
      return previous;
    },
    [] as string[]
  )
  .option(
    "--attach <path>",
    "attach a file (uploads to storage and appends a markdown link to the description; repeatable)",
    (value: string, previous: string[]) => {
      previous.push(value);
      return previous;
    },
    [] as string[]
  )
  .option("--hidden", "create as a hidden issue (PostgresAI staff)")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (rawTitle: string, opts: { orgId?: number; projectId?: number; description?: string; label?: string[]; attach?: string[]; hidden?: boolean; debug?: boolean; json?: boolean }) => {
    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiKey } = getConfig(rootOpts);
    if (!apiKey) {
      console.error("API key is required. Run 'pgai auth' first or set --api-key.");
      process.exitCode = 1;
      return;
    }

    const title = interpretEscapes(String(rawTitle || "").trim());
    if (!title) {
      console.error("title is required");
      process.exitCode = 1;
      return;
    }

    const { apiBaseUrl, storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);

    // v1.issue_create takes org_id as a parameter (and checks it against the
    // resolved token org), so this is one of the few commands that needs a
    // NUMERIC id rather than just the header. --org <alias> is resolved through
    // orgs_list; the preAction hook has already guaranteed a selection exists
    // when the credential is a global token.
    let orgId: number | undefined;
    try {
      orgId = await resolveOrgIdForBody({
        scope: getActiveOrgScope() ?? { source: "token" },
        apiKey,
        apiBaseUrl,
        fallbackOrgId: cfg.orgId,
        debug: !!opts.debug,
      });
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
      return;
    }
    if (typeof orgId !== "number") {
      console.error("org_id is required. Either pass --org/--org-id or run 'pgai auth' to store it in config.");
      process.exitCode = 1;
      return;
    }

    const description = opts.description !== undefined ? interpretEscapes(String(opts.description)) : undefined;
    const labels = Array.isArray(opts.label) && opts.label.length > 0 ? opts.label.map(String) : undefined;
    const projectId = typeof opts.projectId === "number" && !Number.isNaN(opts.projectId) ? opts.projectId : undefined;
    const attachPaths = Array.isArray(opts.attach) ? opts.attach : [];

    const spinner = createTtySpinner(
      process.stdout.isTTY ?? false,
      attachPaths.length > 0 ? "Uploading attachments..." : "Creating issue..."
    );
    try {
      const { apiBaseUrl, storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      let augmentedDescription = description;
      if (attachPaths.length > 0) {
        const uploaded = await uploadAttachments({
          apiKey,
          storageBaseUrl,
          attachmentPaths: attachPaths,
          debug: !!opts.debug,
        });
        augmentedDescription = appendAttachmentsToContent(description ?? "", uploaded);
        spinner.update("Creating issue...");
      }

      const result = await createIssue({
        apiKey,
        apiBaseUrl,
        title,
        orgId,
        description: augmentedDescription,
        projectId,
        labels,
        hidden: opts.hidden === true,
        debug: !!opts.debug,
      });
      spinner.stop();
      printResult(result, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(issues.command("update <issueId>"))
  .description("update an existing issue (title/description/status/labels)")
  .option("--title <text>", "new title (use \\n for newlines)")
  .option("--description <text>", "new description (use \\n for newlines)")
  .option("--status <value>", "status: open|closed|0|1")
  .option(
    "--label <label>",
    "set labels (repeatable). If provided, replaces existing labels.",
    (value: string, previous: string[]) => {
      previous.push(value);
      return previous;
    },
    [] as string[]
  )
  .option("--clear-labels", "set labels to an empty list")
  .option(
    "--attach <path>",
    "attach a file (uploads and appends a markdown link to --description; if --description is omitted the existing description is fetched and appended to; repeatable)",
    (value: string, previous: string[]) => {
      previous.push(value);
      return previous;
    },
    [] as string[]
  )
  .option("--hidden", "hide the issue (PostgresAI staff)")
  .option("--no-hidden", "unhide the issue (PostgresAI staff)")
  .option(
    "--notify",
    "with --no-hidden: send the new-issue email and Slack post; only the first time the issue becomes visible (PostgresAI staff)"
  )
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (issueId: string, opts: { title?: string; description?: string; status?: string; label?: string[]; clearLabels?: boolean; attach?: string[]; hidden?: boolean; notify?: boolean; debug?: boolean; json?: boolean }) => {
    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiKey } = getConfig(rootOpts);
    if (!apiKey) {
      console.error("API key is required. Run 'pgai auth' first or set --api-key.");
      process.exitCode = 1;
      return;
    }

    const { apiBaseUrl, storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);

    if (opts.notify && opts.hidden !== false) {
      console.error("--notify works only with --no-hidden (it notifies when the issue becomes visible)");
      process.exitCode = 1;
      return;
    }

    const title = opts.title !== undefined ? interpretEscapes(String(opts.title)) : undefined;
    let description = opts.description !== undefined ? interpretEscapes(String(opts.description)) : undefined;

    let status: number | undefined = undefined;
    if (opts.status !== undefined) {
      const raw = String(opts.status).trim().toLowerCase();
      if (raw === "open") status = 0;
      else if (raw === "closed") status = 1;
      else {
        const n = Number(raw);
        if (!Number.isFinite(n)) {
          console.error("status must be open|closed|0|1");
          process.exitCode = 1;
          return;
        }
        status = n;
      }
      if (status !== 0 && status !== 1) {
        console.error("status must be 0 (open) or 1 (closed)");
        process.exitCode = 1;
        return;
      }
    }

    let labels: string[] | undefined = undefined;
    if (opts.clearLabels) {
      labels = [];
    } else if (Array.isArray(opts.label) && opts.label.length > 0) {
      labels = opts.label.map(String);
    }

    const attachPaths = Array.isArray(opts.attach) ? opts.attach : [];
    const spinner = createTtySpinner(
      process.stdout.isTTY ?? false,
      attachPaths.length > 0 ? "Uploading attachments..." : "Updating issue..."
    );
    try {
      // A notify the platform would refuse is refused before any upload, so
      // nothing is left behind.
      if (opts.notify && attachPaths.length > 0) {
        await checkNotifyPossible({ apiKey, apiBaseUrl, issueId, debug: !!opts.debug });
      }
      if (attachPaths.length > 0) {
        // If the caller did not supply a new description, fetch the existing one
        // and append to it. This makes "add a screenshot to issue X" a one-step
        // operation rather than forcing the caller to copy-paste the existing
        // description first. Small race window if someone else updates
        // concurrently, which is acceptable for an interactive CLI / agent.
        if (description === undefined) {
          const existing = await fetchIssue({ apiKey, apiBaseUrl, issueId, debug: !!opts.debug });
          if (!existing) {
            spinner.stop();
            console.error(`Issue not found: ${issueId}`);
            process.exitCode = 1;
            return;
          }
          description = (existing as { description?: string | null }).description ?? "";
        }
        const uploaded = await uploadAttachments({
          apiKey,
          storageBaseUrl,
          attachmentPaths: attachPaths,
          debug: !!opts.debug,
        });
        description = appendAttachmentsToContent(description ?? "", uploaded);
        spinner.update("Updating issue...");
      }

      const result = await updateIssue({
        apiKey,
        apiBaseUrl,
        issueId,
        title,
        description,
        status,
        labels,
        // Commander leaves this undefined unless --hidden/--no-hidden was given,
        // so an update that does not mention it never touches p_is_hidden.
        hidden: typeof opts.hidden === "boolean" ? opts.hidden : undefined,
        notify: opts.notify === true,
        debug: !!opts.debug,
      });
      spinner.stop();
      printResult(result, opts.json);
      // On stderr, so --json and piped stdout stay the raw result (which also
      // carries `notify`).
      if (result.notify) {
        console.error(describeNotifyOutcome(result.notify));
      }
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(issues.command("update-comment <commentId> <content>"))
  .description("update an existing issue comment")
  .option(
    "--attach <path>",
    "attach a file (uploads and appends a markdown link to <content>; repeatable)",
    (value: string, previous: string[]) => {
      previous.push(value);
      return previous;
    },
    [] as string[]
  )
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (commentId: string, content: string, opts: { attach?: string[]; debug?: boolean; json?: boolean }) => {
    if (opts.debug) {
      // eslint-disable-next-line no-console
      console.error(`Debug: Original content: ${JSON.stringify(content)}`);
    }
    content = interpretEscapes(content);
    if (opts.debug) {
      // eslint-disable-next-line no-console
      console.error(`Debug: Interpreted content: ${JSON.stringify(content)}`);
    }

    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiKey } = getConfig(rootOpts);
    if (!apiKey) {
      console.error("API key is required. Run 'pgai auth' first or set --api-key.");
      process.exitCode = 1;
      return;
    }

    const attachPaths = Array.isArray(opts.attach) ? opts.attach : [];
    const spinner = createTtySpinner(
      process.stdout.isTTY ?? false,
      attachPaths.length > 0 ? "Uploading attachments..." : "Updating comment..."
    );
    try {
      const { apiBaseUrl, storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      let augmentedContent = content;
      if (attachPaths.length > 0) {
        const uploaded = await uploadAttachments({
          apiKey,
          storageBaseUrl,
          attachmentPaths: attachPaths,
          debug: !!opts.debug,
        });
        augmentedContent = appendAttachmentsToContent(content, uploaded);
        spinner.update("Updating comment...");
      }

      const result = await updateIssueComment({
        apiKey,
        apiBaseUrl,
        commentId,
        content: augmentedContent,
        debug: !!opts.debug,
      });
      spinner.stop();
      printResult(result, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

// File upload/download (subcommands of issues)
const issueFiles = issues.command("files").description("upload and download files for issues");

withOrgOptions(issueFiles.command("upload <path>"))
  .description("upload a file to storage and get a markdown link")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (filePath: string, opts: { debug?: boolean; json?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Uploading file...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }

      const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      const result = await uploadFile({
        apiKey,
        storageBaseUrl,
        filePath,
        debug: !!opts.debug,
      });
      spinner.stop();

      if (opts.json) {
        printResult(result, true);
      } else {
        const md = buildMarkdownLink(result.url, storageBaseUrl, result.metadata.originalName);
        const displayUrl = result.url.startsWith("/") ? `${storageBaseUrl}${result.url}` : `${storageBaseUrl}/${result.url}`;
        console.log(`URL: ${displayUrl}`);
        console.log(`File: ${result.metadata.originalName}`);
        console.log(`Size: ${result.metadata.size} bytes`);
        console.log(`Type: ${result.metadata.mimeType}`);
        console.log(`Markdown: ${md}`);
      }
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

// Org-scoped for the same reason `upload` is: downloadFile authenticates with
// the access token, which under a global token carries no org, so the storage
// request needs the selector too. The MCP download_file tool already requires
// org_id -- without this the same operation was org-scoped on one surface and
// unscoped on the other.
withOrgOptions(issueFiles.command("download <url>"))
  .description("download a file from storage")
  .option("-o, --output <path>", "output file path (default: derive from URL)")
  .option("--debug", "enable debug output")
  .action(async (fileUrl: string, opts: { output?: string; debug?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Downloading file...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }

      const { storageBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      const result = await downloadFile({
        apiKey,
        storageBaseUrl,
        fileUrl,
        outputPath: opts.output,
        debug: !!opts.debug,
      });
      spinner.stop();
      console.log(`Saved: ${result.savedTo}`);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

// Action Items management (subcommands of issues)
withOrgOptions(issues.command("action-items <issueId>"))
  .description("list action items for an issue")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (issueId: string, opts: { debug?: boolean; json?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Fetching action items...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }

      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      const result = await fetchActionItems({ apiKey, apiBaseUrl, issueId, debug: !!opts.debug });
      spinner.stop();
      printResult(result, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(issues.command("view-action-item <actionItemIds...>"))
  .description("view action item(s) with all details (supports multiple IDs)")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (actionItemIds: string[], opts: { debug?: boolean; json?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Fetching action item(s)...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }

      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      const result = await fetchActionItem({ apiKey, apiBaseUrl, actionItemIds, debug: !!opts.debug });
      if (result.length === 0) {
        spinner.stop();
        console.error("Action item(s) not found");
        process.exitCode = 1;
        return;
      }
      spinner.stop();
      printResult(result, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(issues.command("create-action-item <issueId> <title>"))
  .description("create a new action item for an issue")
  .option("--description <text>", "detailed description (use \\n for newlines)")
  .option("--sql-action <sql>", "SQL command to execute")
  .option("--config <json>", "config change as JSON: {\"parameter\":\"...\",\"value\":\"...\"} (repeatable)", (value: string, previous: ConfigChange[]) => {
    try {
      previous.push(JSON.parse(value) as ConfigChange);
    } catch {
      console.error(`Invalid JSON for --config: ${value}`);
      process.exit(1);
    }
    return previous;
  }, [] as ConfigChange[])
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (issueId: string, rawTitle: string, opts: { description?: string; sqlAction?: string; config?: ConfigChange[]; debug?: boolean; json?: boolean }) => {
    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiKey } = getConfig(rootOpts);
    if (!apiKey) {
      console.error("API key is required. Run 'pgai auth' first or set --api-key.");
      process.exitCode = 1;
      return;
    }

    const title = interpretEscapes(String(rawTitle || "").trim());
    if (!title) {
      console.error("title is required");
      process.exitCode = 1;
      return;
    }

    const description = opts.description !== undefined ? interpretEscapes(String(opts.description)) : undefined;
    const sqlAction = opts.sqlAction;
    const configs = Array.isArray(opts.config) && opts.config.length > 0 ? opts.config : undefined;

    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Creating action item...");
    try {
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
      const result = await createActionItem({
        apiKey,
        apiBaseUrl,
        issueId,
        title,
        description,
        sqlAction,
        configs,
        debug: !!opts.debug,
      });
      spinner.stop();
      printResult({ id: result }, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(issues.command("update-action-item <actionItemId>"))
  .description("update an action item (title, description, status, sql_action, configs)")
  .option("--title <text>", "new title (use \\n for newlines)")
  .option("--description <text>", "new description (use \\n for newlines)")
  .option("--done", "mark as done")
  .option("--not-done", "mark as not done")
  .option("--status <value>", "status: waiting_for_approval|approved|rejected")
  .option("--status-reason <text>", "reason for status change")
  .option("--sql-action <sql>", "SQL command (use empty string to clear)")
  .option("--config <json>", "config change as JSON (repeatable, replaces all configs)", (value: string, previous: ConfigChange[]) => {
    try {
      previous.push(JSON.parse(value) as ConfigChange);
    } catch {
      console.error(`Invalid JSON for --config: ${value}`);
      process.exit(1);
    }
    return previous;
  }, [] as ConfigChange[])
  .option("--clear-configs", "clear all config changes")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (actionItemId: string, opts: { title?: string; description?: string; done?: boolean; notDone?: boolean; status?: string; statusReason?: string; sqlAction?: string; config?: ConfigChange[]; clearConfigs?: boolean; debug?: boolean; json?: boolean }) => {
    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiKey } = getConfig(rootOpts);
    if (!apiKey) {
      console.error("API key is required. Run 'pgai auth' first or set --api-key.");
      process.exitCode = 1;
      return;
    }

    const title = opts.title !== undefined ? interpretEscapes(String(opts.title)) : undefined;
    const description = opts.description !== undefined ? interpretEscapes(String(opts.description)) : undefined;

    let isDone: boolean | undefined = undefined;
    if (opts.done) isDone = true;
    else if (opts.notDone) isDone = false;

    let status: string | undefined = undefined;
    if (opts.status !== undefined) {
      const validStatuses = ["waiting_for_approval", "approved", "rejected"];
      if (!validStatuses.includes(opts.status)) {
        console.error(`status must be one of: ${validStatuses.join(", ")}`);
        process.exitCode = 1;
        return;
      }
      status = opts.status;
    }

    const statusReason = opts.statusReason;
    const sqlAction = opts.sqlAction;

    let configs: ConfigChange[] | undefined = undefined;
    if (opts.clearConfigs) {
      configs = [];
    } else if (Array.isArray(opts.config) && opts.config.length > 0) {
      configs = opts.config;
    }

    // Check that at least one update field is provided
    if (title === undefined && description === undefined &&
        isDone === undefined && status === undefined && statusReason === undefined &&
        sqlAction === undefined && configs === undefined) {
      console.error("At least one update option is required");
      process.exitCode = 1;
      return;
    }

    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Updating action item...");
    try {
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
      await updateActionItem({
        apiKey,
        apiBaseUrl,
        actionItemId,
        title,
        description,
        isDone,
        status,
        statusReason,
        sqlAction,
        configs,
        debug: !!opts.debug,
      });
      spinner.stop();
      printResult({ success: true }, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

// Reports management
const reports = program.command("reports").description("checkup reports and Database health collections");

withOrgOptions(reports.command("list"))
  .description("list checkup reports and Database health collections, most recently added first")
  .option("--project-id <id>", "filter by project id", (v: string) => parseInt(v, 10))
  .addOption(new Option("--kind <kind>", "only checkup reports or only Database health collections").choices(["checkup", "health"]))
  .addOption(new Option("--status <status>", "filter by status (e.g., completed; Database health collections have none)").hideHelp())
  .option("--limit <n>", "max number of reports to return (default: 20, max: 100)", (v: string) => { const n = parseInt(v, 10); return Number.isNaN(n) ? 20 : Math.max(1, Math.min(n, 100)); })
  .option("--before <date>", "show reports from before this date; a Database health collection counts by its period, not by the time shown (YYYY-MM-DD, DD.MM.YYYY, etc.)")
  .option("--all", "fetch all reports (paginated automatically)")
  .addOption(new Option("--debug", "enable debug output").hideHelp())
  .option("--json", "output raw JSON")
  .action(async (opts: { projectId?: number; kind?: ReportKind; status?: string; limit?: number; before?: string; all?: boolean; debug?: boolean; json?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Fetching reports...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      if (opts.all && opts.before) {
        spinner.stop();
        console.error("--all and --before cannot be used together");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      let result;
      if (opts.all) {
        result = await fetchAllReports({
          apiKey,
          apiBaseUrl,
          projectId: opts.projectId,
          status: opts.status,
          kind: opts.kind,
          limit: opts.limit,
          debug: !!opts.debug,
        });
      } else {
        result = await fetchReports({
          apiKey,
          apiBaseUrl,
          projectId: opts.projectId,
          status: opts.status,
          kind: opts.kind,
          limit: opts.limit,
          beforeDate: opts.before ? parseFlexibleDate(opts.before) : undefined,
          debug: !!opts.debug,
        });
      }
      spinner.stop();
      // #504: a person at a terminal reads one block per report with the time
      // that is true for health rows too; --json and piped output stay raw rows.
      if (!opts.json && process.stdout.isTTY) {
        console.log(formatReportsForTerminal(result));
      } else {
        printResult(result, opts.json);
      }
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

// Markdown exists only where the legacy postgres-checkup tool uploaded it; say
// so instead of printing nothing when --type md finds none.
function warnNoMarkdown(type: string | undefined, count: number): void {
  if (type === "md" && count === 0) {
    console.error("No markdown files: checkup reports are JSON. Markdown exists only for reports uploaded by the legacy postgres-checkup tool.");
  }
}

withOrgOptions(reports.command("files [reportId]"))
  .description("list files of a checkup report (metadata only, no content)")
  .addOption(new Option("--type <type>", "file type: json (default), md (uploaded by the legacy postgres-checkup tool)").choices(["json", "md"]))
  .option("--check-id <id>", "filter by check ID (e.g., H002)")
  .addOption(new Option("--debug", "enable debug output").hideHelp())
  .option("--json", "output raw JSON")
  .action(async (reportId: string | undefined, opts: { type?: "json" | "md"; checkId?: string; debug?: boolean; json?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Fetching report files...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      let numericId: number | undefined;
      if (reportId !== undefined) {
        numericId = parseInt(reportId, 10);
        if (isNaN(numericId)) {
          spinner.stop();
          console.error("reportId must be a number");
          process.exitCode = 1;
          return;
        }
      }
      if (numericId === undefined && !opts.checkId) {
        spinner.stop();
        console.error("Either reportId or --check-id is required");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      const result = await fetchReportFiles({
        apiKey,
        apiBaseUrl,
        reportId: numericId,
        type: opts.type ?? "json",
        checkId: opts.checkId,
        debug: !!opts.debug,
      });
      spinner.stop();
      warnNoMarkdown(opts.type, result.length);
      printResult(result, opts.json);
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(reports.command("data [reportId]"))
  .description("get checkup report file data (includes content)")
  .addOption(new Option("--type <type>", "file type: json (default), md (uploaded by the legacy postgres-checkup tool)").choices(["json", "md"]))
  .option("--check-id <id>", "filter by check ID (e.g., H002)")
  .option("--formatted", "render md files with ANSI styling in a terminal (experimental); JSON is indented in a terminal anyway")
  .option("-o, --output <dir>", "save files to directory (uses original filenames)")
  .addOption(new Option("--debug", "enable debug output").hideHelp())
  .option("--json", "print files and metadata as one JSON array (for scripts / jq)")
  .action(async (reportId: string | undefined, opts: { type?: "json" | "md"; checkId?: string; formatted?: boolean; output?: string; debug?: boolean; json?: boolean }) => {
    const spinner = createTtySpinner(process.stdout.isTTY ?? false, "Fetching report data...");
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        spinner.stop();
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      let numericId: number | undefined;
      if (reportId !== undefined) {
        numericId = parseInt(reportId, 10);
        if (isNaN(numericId)) {
          spinner.stop();
          console.error("reportId must be a number");
          process.exitCode = 1;
          return;
        }
      }
      if (numericId === undefined && !opts.checkId) {
        spinner.stop();
        console.error("Either reportId or --check-id is required");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

      // Checkup reports are JSON; markdown exists only where the legacy
      // postgres-checkup tool uploaded it (--type md).
      const result = await fetchReportFileData({
        apiKey,
        apiBaseUrl,
        reportId: numericId,
        type: opts.type ?? "json",
        checkId: opts.checkId,
        debug: !!opts.debug,
      });
      spinner.stop();
      warnNoMarkdown(opts.type, result.length);

      if (opts.output) {
        const dir = path.resolve(opts.output);
        fs.mkdirSync(dir, { recursive: true });
        for (const f of result) {
          const safeName = path.basename(f.filename);
          const filePath = path.join(dir, safeName);
          const content = f.type === "json"
            ? JSON.stringify(tryParseJson(f.data), null, 2)
            : f.data;
          fs.writeFileSync(filePath, content, "utf-8");
          console.log(filePath);
        }
      } else if (opts.json) {
        const processed = result.map((f) => ({
          ...f,
          data: f.type === "json" ? tryParseJson(f.data) : f.data,
        }));
        printResult(processed, true);
      } else if (opts.formatted && process.stdout.isTTY) {
        for (const f of result) {
          if (result.length > 1) {
            console.log(`\x1b[1m--- ${f.filename} (${f.check_id}, ${f.type}) ---\x1b[0m`);
          }
          if (f.type === "md") {
            console.log(renderMarkdownForTerminal(f.data));
          } else if (f.type === "json") {
            const parsed = tryParseJson(f.data);
            console.log(typeof parsed === "string" ? parsed : JSON.stringify(parsed, null, 2));
          } else {
            console.log(f.data);
          }
        }
      } else {
        // In a terminal JSON is indented to be read; piped it stays as stored.
        const pretty = process.stdout.isTTY ?? false;
        for (const f of result) {
          if (result.length > 1) {
            console.log(`--- ${f.filename} (${f.check_id}, ${f.type}) ---`);
          }
          const parsed = pretty && f.type === "json" ? tryParseJson(f.data) : f.data;
          console.log(typeof parsed === "string" ? parsed : JSON.stringify(parsed, null, 2));
        }
      }
    } catch (err) {
      spinner.stop();
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

function tryParseJson(s: string): unknown {
  try { return JSON.parse(s); } catch { return s; }
}

// ---------------------------------------------------------------------------
// Joe command surface (Joe API v2 CLI v1, issue #438). Every verb builds the
// RAW command text Joe's /webui/command dispatches (`plan <sql>`, `\d users`),
// runs it via the synchronous `v1.joe_command_run`, and polls
// `v1.joe_command_output` until `ok`/`error` within the one-shot budget.
// `--project` accepts a numeric id OR an alias/name/label. The backend rpcs
// are mocked in tests.
// ---------------------------------------------------------------------------

interface JoeCliOpts {
  project?: string;
  instanceId?: string;
  budget?: number;
  variant?: string;
  debug?: boolean;
  json?: boolean;
  llm?: boolean;
  // DBLab 5 embedded-Joe route (lib/dblab-v5-commands): any of these sends the
  // verb to the engine API instead of the Platform Joe rpcs.
  engineUrl?: string;
  token?: string;
  clone?: string;
  session?: string;
  passes?: string;
  nonInteractive?: boolean;
}

async function readStdinText(): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) {
    if (typeof chunk === "string") {
      chunks.push(Buffer.from(chunk, "utf8"));
    } else if (Buffer.isBuffer(chunk)) {
      chunks.push(chunk);
    } else {
      chunks.push(Buffer.from(chunk as Uint8Array));
    }
  }
  return Buffer.concat(chunks).toString("utf8");
}

function readArgOrFile(value: string, label: string): string {
  if (value.startsWith("@")) {
    const filePath = value.slice(1);
    if (!filePath) {
      throw new Error(`${label}: expected file path after '@'`);
    }
    if (filePath === "-") {
      throw new Error(`${label}: '-' stdin is not supported for @file; pass a file path`);
    }
    return fs.readFileSync(filePath, "utf8");
  }
  return value;
}

function printJoeOutcome(
  outcome: ExecuteJoeOutcome,
  opts: { json?: boolean; llm?: boolean },
  budgetMs?: number
): void {
  const json = !!opts.json;
  const llm = !!opts.llm;
  // The expiry hint reports the ACTUAL effective budget, which the run reports
  // because it is not always the caller's: an enqueued command gets the window
  // the platform holds its slot for. `budgetMs` is the fallback for a caller
  // that built an outcome without it.
  const effectiveBudgetMs = Number.isFinite(outcome.budgetMs)
    ? outcome.budgetMs
    : typeof budgetMs === "number" && Number.isFinite(budgetMs)
      ? budgetMs
      : DEFAULT_BUDGET_MS;
  const budgetSeconds = Math.round(effectiveBudgetMs / 1000);
  // One-shot budget reached before a terminal state — hand back a resume handle.
  // This is expected (a cold clone), NOT a failure: exit 0.
  if (outcome.budgetExpired) {
    if (json) {
      console.log(
        JSON.stringify(
          {
            command_id: outcome.commandId,
            status: outcome.status,
            budget_expired: true,
            resume: `pgai joe result ${outcome.commandId}`,
          },
          null,
          2
        )
      );
    } else {
      console.log(
        `started ${outcome.commandId} · ${outcome.status} · budget ${budgetSeconds}s reached — resume:  pgai joe result ${outcome.commandId}`
      );
    }
    return;
  }

  const output = outcome.output;
  if (outcome.status === "ok") {
    if (!output) {
      console.error(`command ${outcome.commandId} ok but output is empty`);
      process.exitCode = 1;
      return;
    }
    if (json) {
      console.log(JSON.stringify(withJoePlanInsights(output), null, 2));
    } else if (llm) {
      const markdown = formatJoeOutputForLLM(output);
      console.log(markdown ?? formatJoeOutput(output));
    } else {
      console.log(`command ${outcome.commandId} · ok`);
      // The Console permalink sits right under the header (#1171).
      const link = formatJoeConsoleLine(output);
      if (link) console.log(link);
      const body = formatJoeOutput(output);
      if (body) console.log(body);
    }
    return;
  }

  // Terminal error.
  if (json && output) console.log(JSON.stringify(withJoePlanInsights(output), null, 2));
  console.error(`command ${outcome.commandId} error: ${output?.error ?? "command failed"}`);
  // On the error's own stream, so stdout stays results-only. With --json the
  // link is already in the object on stdout.
  const errLink = json ? null : formatJoeConsoleLine(output);
  if (errLink) console.error(errLink);
  process.exitCode = 1;
}

async function runJoeCli(
  command: JoeCommand,
  arg: string | null,
  opts: JoeCliOpts
): Promise<void> {
  if ((command === "plan" || command === "explain" || command === "exec" || command === "reset") && wantsV5Route(opts)) {
    await runJoeV5(command, arg, opts as JoeV5Opts, v5Deps);
    return;
  }
  try {
    if (opts.json && opts.llm) {
      throw new Error("Choose either --json or --llm, not both.");
    }
    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiKey } = getConfig(rootOpts);
    if (!apiKey) {
      console.error("API key is required. Run 'pgai auth' first or set --api-key.");
      process.exitCode = 1;
      return;
    }
    const projectRef = (opts.project ?? cfg.defaultProject ?? "").toString().trim();
    const instanceRef = (opts.instanceId ?? "").toString().trim();
    if (!projectRef && !instanceRef) {
      console.error(
        "Specify --project <id|alias> or --instance-id <id>."
      );
      process.exitCode = 1;
      return;
    }
    const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
    if (typeof opts.budget === "number" && (!Number.isFinite(opts.budget) || opts.budget < 0)) {
      throw new Error("--budget must be a non-negative number of seconds");
    }
    const budgetMs = typeof opts.budget === "number" ? opts.budget * 1000 : undefined;

    const outcome = await executeJoeCommand({
      apiKey,
      apiBaseUrl,
      command,
      project: projectRef || undefined,
      instanceId: instanceRef || undefined,
      input: { arg, variant: opts.variant ?? null },
      orgId: configOrgIdForBody(apiKey, cfg.orgId),
      budgetMs,
      debug: !!opts.debug,
    });

    printJoeOutcome(outcome, { json: !!opts.json, llm: !!opts.llm }, budgetMs);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(message);
    process.exitCode = 1;
  }
}

/** Attach the shared Joe options (--instance-id / --project / --budget / --debug / --json). */
function withJoeOptions(cmd: import("commander").Command): import("commander").Command {
  return cmd
    .option(
      "--instance-id <id>",
      "target the Joe instance id directly (skips --project resolution); required unless --project is given"
    )
    .option("--project <id|alias>", "target project by numeric id OR alias/name; required unless --instance-id is given")
    .option("--budget <seconds>", "one-shot poll budget in seconds (default 25)", (v) => parseFloat(v))
    .option("--debug", "enable debug output")
    .option("--json", "output raw JSON");
}

// Offline local EXPLAIN plan analyzer (no auth, no network calls).
const planCmd = program
  .command("plan")
  .description("offline PostgreSQL EXPLAIN plan analysis (pgprism — no login or network)");

planCmd
  .command("analyze [file]")
  .description("analyze a PostgreSQL EXPLAIN or EXPLAIN ANALYZE plan from a file or stdin (offline)")
  .option("--json", "output structured JSON insights")
  .option("--llm", "output LLM-friendly Markdown summary")
  .action(async (file: string | undefined, opts: { json?: boolean; llm?: boolean }) => {
    try {
      if (opts.json && opts.llm) {
        throw new Error("Choose either --json or --llm, not both.");
      }
      let raw: string;
      if (file !== undefined && file !== "-") {
        raw = fs.readFileSync(file, "utf8");
      } else if (file === undefined && process.stdin.isTTY) {
        throw new Error(
          "Provide a plan file path or pipe EXPLAIN output on stdin (e.g. pgai plan analyze plan.json, or psql ... | pgai plan analyze -)."
        );
      } else {
        raw = await readStdinText();
      }
      if (!raw.trim()) {
        throw new Error("Plan input is empty");
      }
      if (opts.json) {
        console.log(JSON.stringify(analyzeExplainPlan(raw), null, 2));
      } else if (opts.llm) {
        console.log(formatPlanForLLM(raw));
      } else {
        console.log(formatPlanInsightsText(raw));
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

/** DBLab 5 engine route for plan/explain/exec/reset (embedded Joe; lib/dblab-v5-commands). */
function withJoeV5Options(cmd: import("commander").Command): import("commander").Command {
  return cmd
    .option("--engine-url <url>", "DBLab 5: talk to the engine's embedded Joe directly (or DBLAB_ENGINE_URL)")
    .option("--token <token>", "DBLab 5: engine verification token (prefer DBLAB_TOKEN)")
    .option("--clone <id>", "DBLab 5: run on this clone (default: the one bound to this git branch)")
    .option("--session <id>", "DBLab 5: Joe session (default: 'pgai joe switch')")
    .option("--non-interactive", "DBLab 5: never prompt; JSON envelope and contract exit codes");
}

const joe = program
  .command("joe")
  .description(
    "Joe — plan/EXPLAIN/exec queries on ephemeral DBLab clones. " +
      "All subcommands except 'result' and 'add-query' require --project <id|alias> or --instance-id <id>; " +
      "'add-query' requires --project; 'result' requires neither. " +
      "DBLab 5 embedded Joe: --engine-url <url> (or DBLAB_ENGINE_URL) on plan/explain/exec/reset, plus sessions, " +
      "switch, history; 'format' works offline."
  );

withJoeV5Options(withJoeOptions(
withOrgOptions(joe.command("plan <sql>"))
    .description("plan a query (EXPLAIN, plan-only — no execution; the fast/safe default)")
    .option("--llm", "output LLM-friendly Markdown summary (pgprism)")
    .option("--passes <n>", "DBLab 5: run N times and report the last (warm cache), 1-10")
)).action(async (sql: string, opts: JoeCliOpts) => {
  await runJoeCli("plan", sql, opts);
});

withJoeV5Options(withJoeOptions(
withOrgOptions(joe.command("explain <sql>"))
    .description("EXPLAIN + EXPLAIN ANALYZE a query (EXECUTES on the ephemeral clone)")
    .option("--llm", "output LLM-friendly Markdown summary (pgprism)")
    .option("--passes <n>", "DBLab 5: run N times and report the last (warm cache), 1-10")
)).action(async (sql: string, opts: JoeCliOpts) => {
  await runJoeCli("explain", sql, opts);
});

withJoeV5Options(withJoeOptions(
withOrgOptions(joe.command("exec <sql>"))
    .description("run arbitrary DDL/DML on the clone (e.g. create index, analyze)")
)).action(async (sql: string, opts: JoeCliOpts) => {
  await runJoeCli("exec", sql, opts);
});

withJoeOptions(
withOrgOptions(joe.command("hypo <args>"))
    .description("HypoPG hypothetical indexes (e.g. `hypo create index on users (email)`, `hypo desc`, `hypo reset`)")
).action(async (args: string, opts: JoeCliOpts) => {
  await runJoeCli("hypo", args, opts);
});

withJoeOptions(
withOrgOptions(joe.command("activity"))
    .description("running-activity snapshot (pg_stat_activity) on the clone")
).action(async (opts: JoeCliOpts) => {
  await runJoeCli("activity", null, opts);
});

withJoeOptions(
withOrgOptions(joe.command("terminate <pid>"))
    .description("pg_terminate_backend(pid) on the clone")
).action(async (pid: string, opts: JoeCliOpts) => {
  // The bare-positive-integer pid guard lives in buildJoeCommandText, which
  // runs before any network call — a mistyped pid never reaches an rpc.
  await runJoeCli("terminate", pid, opts);
});

withJoeV5Options(withJoeOptions(
withOrgOptions(joe.command("reset"))
    .description("reset/recreate the session's thin clone")
)).action(async (opts: JoeCliOpts) => {
  await runJoeCli("reset", null, opts);
});

withJoeOptions(
withOrgOptions(joe.command("describe <object>"))
    .description("\\d-family schema/relation/index metadata")
    .option("--variant <variant>", "\\d-family variant (e.g. \\d+, \\di, \\dt)")
).action(async (object: string, opts: JoeCliOpts) => {
  await runJoeCli("describe", object, opts);
});

// Resume / inspect a previously started command by id (the budget-expiry
// resume handle printed by the one-shot verbs).
withOrgOptions(joe.command("result <commandId>"))
  .description("fetch a Joe command's output by id (resume a budget-expired one-shot)")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .option("--llm", "output LLM-friendly Markdown summary (pgprism)")
  .action(async (commandId: string, opts: { debug?: boolean; json?: boolean; llm?: boolean }) => {
    try {
      if (opts.json && opts.llm) {
        throw new Error("Choose either --json or --llm, not both.");
      }
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
      const output = await getCommandOutput({ apiKey, apiBaseUrl, commandId, debug: !!opts.debug });
      if (opts.json) {
        console.log(JSON.stringify(withJoePlanInsights(output), null, 2));
        // Same exit contract as the human output and the one-shot path
        // (printJoeOutcome): only `ok` is a result — scripts consuming --json
        // must not proceed on `pending`/`error`.
        if (output.status !== "ok") {
          process.exitCode = 1;
        }
        return;
      }
      if (output.status === "ok") {
        if (opts.llm) {
          const markdown = formatJoeOutputForLLM(output);
          console.log(markdown ?? formatJoeOutput(output));
          return;
        }
        console.log(`command ${output.command_id} · ok`);
        const link = formatJoeConsoleLine(output);
        if (link) console.log(link);
        const body = formatJoeOutput(output);
        if (body) console.log(body);
      } else if (output.status === "error") {
        console.error(`command ${output.command_id} error: ${output.error ?? "command failed"}`);
        const errLink = formatJoeConsoleLine(output);
        if (errLink) console.error(errLink);
        process.exitCode = 1;
      } else {
        console.error(`command ${output.command_id} · ${output.status} — result is not ready`);
        process.exitCode = 1;
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

withOrgOptions(joe.command("add-query"))
  .description("upload a query, optional EXPLAIN/ANALYZE plan, stats, and table context to Console")
  .requiredOption("--query <sql|@file>", "SQL query text or @file path")
  .option("--plan <plan|@file>", "EXPLAIN / EXPLAIN ANALYZE output (JSON or text) or @file path")
  .option("--stats <text|@file>", "optional execution stats or context text, or @file path")
  .option("--pg-version <ver>", "optional PostgreSQL version (e.g. 16.4)")
  .option("--tables-json <json|@file>", "table metadata JSON array or raw \\d+ output, or @file path")
  .option("--comment <text>", "optional comment")
  .option("--project <id|alias>", "target project by numeric id or alias/name")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(
    async (opts: {
      query: string;
      plan?: string;
      stats?: string;
      pgVersion?: string;
      tablesJson?: string;
      comment?: string;
      project?: string;
      debug?: boolean;
      json?: boolean;
    }) => {
      try {
        const rootOpts = program.opts<CliOptions>();
        const cfg = config.readConfig();
        const { apiKey } = getConfig(rootOpts);
        if (!apiKey) {
          console.error("API key is required. Run 'pgai auth' first or set --api-key.");
          process.exitCode = 1;
          return;
        }
        const projectRef = (opts.project ?? cfg.defaultProject ?? "").toString().trim();
        if (!projectRef) {
          console.error("Specify --project <id|alias>.");
          process.exitCode = 1;
          return;
        }
        const query = readArgOrFile(opts.query, "--query");
        const plan = opts.plan !== undefined ? readArgOrFile(opts.plan, "--plan") : undefined;
        const stats = opts.stats !== undefined ? readArgOrFile(opts.stats, "--stats") : undefined;
        const tables = opts.tablesJson !== undefined ? readArgOrFile(opts.tablesJson, "--tables-json") : undefined;
        const { apiBaseUrl, uiBaseUrl } = resolveBaseUrls(rootOpts, cfg);

        const result = await addJoeQuery({
          apiKey,
          apiBaseUrl,
          uiBaseUrl,
          project: projectRef,
          query,
          plan,
          stats,
          comment: opts.comment,
          pgVersion: opts.pgVersion,
          tables,
          orgId: configOrgIdForBody(apiKey, cfg.orgId),
          orgScope: getActiveOrgScope(),
          debug: !!opts.debug,
        });

        if (opts.json) {
          console.log(JSON.stringify(result, null, 2));
        } else {
          console.log(`added command ${result.command_id}`);
          const linkLine = result.command_link
            ? formatJoeConsoleLine({ console_url: result.command_link } as JoeCommandOutput)
            : null;
          if (linkLine) console.log(linkLine);
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        console.error(message);
        process.exitCode = 1;
      }
    }
  );

// Org-level discovery — a general postgresai command, NOT a Joe endpoint.
withOrgOptions(program.command("projects"))
  .description("list the org's projects (shows which have Joe ready) — org-level, not a Joe endpoint")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (opts: { debug?: boolean; json?: boolean }) => {
    try {
      const rootOpts = program.opts<CliOptions>();
      const cfg = config.readConfig();
      const { apiKey } = getConfig(rootOpts);
      if (!apiKey) {
        console.error("API key is required. Run 'pgai auth' first or set --api-key.");
        process.exitCode = 1;
        return;
      }
      const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
      const projects = await listProjects({
        apiKey,
        apiBaseUrl,
        orgId: configOrgIdForBody(apiKey, cfg.orgId),
        debug: !!opts.debug,
      });
      if (opts.json) {
        console.log(JSON.stringify(projects, null, 2));
      } else {
        console.log(formatProjectsTable(projects));
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(message);
      process.exitCode = 1;
    }
  });

// ============================================================================
// DBLab companion command surface (Joe API v2 · SPEC §8)
//
// `pgai dblab clone|branch|snapshot …` proxy the SAME Platform DBLab API the
// Console already drives (v1.dblab_api_call). Every verb is `--project
// <id|alias>` scoped: the project's single DBLab instance is resolved via the
// projects listing, then the verb is proxied. The DESTRUCTIVE verbs — the HTTP
// DELETEs: clone destroy, branch delete, snapshot destroy — require the access
// token's OWNER to hold the Admin or AllFeaturesUser role in the token org
// (the same role gate as the joe verbs); clone reset is a POST and is NOT
// gated. Read/list/create verbs stay at plain org-token level. All enforced
// backend-side — a PT403 surfaces here as an HTTP 403.
// ============================================================================

interface DblabCmdOpts {
  project?: string;
  debug?: boolean;
  json?: boolean;
}

/**
 * Resolve the shared inputs every DBLab verb needs: the api key, the api base
 * url, and the project's single DBLab `instance_id`. Throws (caught by each
 * action → exit 1) when the api key or `--project` is missing, or when no DBLab
 * instance can be resolved for the project.
 */
async function resolveDblabTarget(
  project: string | undefined,
  debug: boolean
): Promise<{ apiKey: string; apiBaseUrl: string; orgId?: number; instanceId: string }> {
  const rootOpts = program.opts<CliOptions>();
  const cfg = config.readConfig();
  const { apiKey } = getConfig(rootOpts);
  if (!apiKey) {
    throw new Error("API key is required. Run 'pgai auth' first or set --api-key.");
  }
  const ref = (project ?? "").trim();
  if (!ref) {
    throw new Error("--project <id|alias> is required");
  }
  const { apiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
  const orgId = configOrgIdForBody(apiKey, cfg.orgId);
  const instanceId = await resolveDblabInstanceId({ apiKey, apiBaseUrl, project: ref, orgId, debug });
  return { apiKey, apiBaseUrl, orgId, instanceId };
}

const dblab = program
  .command("dblab")
  .description("DBLab: deploy in PostgresAI cloud, and thin-clone / branch / snapshot management");

// ---- deploy / instances (platform-all#876) ----------------------------------

const deployDeps: DeployCliDeps = {
  resolveApi: (debug: boolean) => {
    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiKey } = getConfig(rootOpts);
    if (!apiKey) throw new Error("API key is required. Run 'pgai auth' first or set --api-key.");
    return { apiKey, apiBaseUrl: resolveBaseUrls(rootOpts, cfg).apiBaseUrl, debug };
  },
  withOrgOptions,
  printResult,
  uiBaseUrl: () => resolveBaseUrls(program.opts<CliOptions>(), config.readConfig()).uiBaseUrl,
};
registerDblabDeployCommands(dblab, deployDeps);
// The card a deploy needs, readable without deploying (postgresai#462).
registerBillingCommands(program, deployDeps);
// pgTrue article verification (`pgai pgtrue` / `pgai true`).
registerPgtrueCommands(program, deployDeps);
// Thin Forge Private Beta API client (postgresai#609).
registerForgeCommands(program, deployDeps);

// ---- clone ----------------------------------------------------------------

const clone = dblab.command("clone").description("DBLab thin-clone management (proxies the Platform DBLab API)");

withOrgOptions(clone.command("create"))
  .description("create a thin clone of the project's database")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--branch <branch>", "branch to clone from")
  .option("--snapshot <id>", "snapshot id to clone from")
  .option("--id <id>", "clone id (DBLab generates one when omitted)")
  .option("--db-user <user>", "clone DB user (required; set its password in PGAI_CLONE_DB_PASSWORD)")
  .option("--protected", "protect the clone from auto-deletion")
  .option("--subclones <count>", "pre-create N PG18 subclones inside the new clone (1..64)")
  .option("--savepoint <name>", "create an initial savepoint after the clone is ready")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (opts: DblabCmdOpts & { branch?: string; snapshot?: string; id?: string; dbUser?: string; protected?: boolean; subclones?: string; savepoint?: string }) => {
    try {
      const dbPassword = process.env.PGAI_CLONE_DB_PASSWORD;
      // The engine refuses a clone without both, so say it here rather than after a round trip.
      if (!opts.dbUser && !dbPassword) {
        throw new Error("A clone needs a DB user and password: pass --db-user <user> and set PGAI_CLONE_DB_PASSWORD.");
      }
      if ((opts.dbUser && !dbPassword) || (!opts.dbUser && dbPassword)) {
        throw new Error("--db-user and PGAI_CLONE_DB_PASSWORD must be provided together");
      }
      // Validate phase-2 flags before any network call so invalid input fails fast.
      const subclones = opts.subclones !== undefined ? parseSubcloneCount(opts.subclones) : undefined;
      const savepoint = opts.savepoint !== undefined ? validateSavepointName(opts.savepoint) : undefined;
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const envPollMs = process.env.PGAI_CLONE_POLL_INTERVAL_MS ? Number(process.env.PGAI_CLONE_POLL_INTERVAL_MS) : undefined;
      const pollIntervalMs = envPollMs && Number.isFinite(envPollMs) && envPollMs > 0 ? envPollMs : undefined;
      const result = await createCloneWithExtras({
        apiKey, apiBaseUrl, instanceId,
        cloneId: opts.id,
        branch: opts.branch,
        snapshotId: opts.snapshot,
        dbUser: opts.dbUser,
        dbPassword,
        isProtected: !!opts.protected,
        subclones,
        savepoint,
        pollIntervalMs,
        debug: !!opts.debug,
      });
      printResult(result, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(clone.command("list"))
  .description("list the project's thin clones")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (opts: DblabCmdOpts) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await listClones({ apiKey, apiBaseUrl, instanceId, debug: !!opts.debug });
      printResult(result, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(clone.command("status <cloneId>"))
  .description("show a clone's status")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (cloneId: string, opts: DblabCmdOpts) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await getClone({ apiKey, apiBaseUrl, instanceId, cloneId, debug: !!opts.debug });
      printResult(result, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(clone.command("reset <cloneId>"))
  .description("reset a clone to a pristine snapshot")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--snapshot <id>", "snapshot id to reset to (default: latest)")
  .option("--latest", "reset to the latest snapshot")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (cloneId: string, opts: DblabCmdOpts & { snapshot?: string; latest?: boolean }) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await resetClone({
        apiKey, apiBaseUrl, instanceId, cloneId,
        snapshotId: opts.snapshot,
        latest: opts.latest,
        debug: !!opts.debug,
      });
      printResult(result ?? { reset: true, cloneId }, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(clone.command("destroy <cloneId>"))
  .description("destroy a clone (requires the Admin or AllFeaturesUser role)")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (cloneId: string, opts: DblabCmdOpts) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await destroyClone({ apiKey, apiBaseUrl, instanceId, cloneId, debug: !!opts.debug });
      printResult(result ?? { destroyed: true, cloneId }, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

// ---- branch ---------------------------------------------------------------

const branch = dblab.command("branch").description("DBLab branch management (proxies the Platform DBLab API)");

withOrgOptions(branch.command("list"))
  .description("list the project's branches")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (opts: DblabCmdOpts) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await listBranches({ apiKey, apiBaseUrl, instanceId, debug: !!opts.debug });
      printResult(result, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(branch.command("create <name>"))
  .description("create a branch")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--snapshot <id>", "snapshot id to base the branch on")
  .option("--base-branch <branch>", "parent branch to fork from")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (name: string, opts: DblabCmdOpts & { snapshot?: string; baseBranch?: string }) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await createBranch({
        apiKey, apiBaseUrl, instanceId,
        branchName: name,
        baseBranch: opts.baseBranch,
        snapshotId: opts.snapshot,
        debug: !!opts.debug,
      });
      printResult(result, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(branch.command("delete <name>"))
  .description("delete a branch (requires the Admin or AllFeaturesUser role)")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (name: string, opts: DblabCmdOpts) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await deleteBranch({ apiKey, apiBaseUrl, instanceId, branchName: name, debug: !!opts.debug });
      printResult(result ?? { deleted: true, branch: name }, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(branch.command("log <name>"))
  .description("show a branch's snapshot log")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (name: string, opts: DblabCmdOpts) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await branchLog({ apiKey, apiBaseUrl, instanceId, branchName: name, debug: !!opts.debug });
      printResult(result, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

// ---- snapshot -------------------------------------------------------------

const snapshot = dblab.command("snapshot").description("DBLab snapshot management (proxies the Platform DBLab API)");

withOrgOptions(snapshot.command("list"))
  .description("list the project's snapshots")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--branch <branch>", "filter by branch")
  .option("--dataset <dataset>", "filter by dataset")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (opts: DblabCmdOpts & { branch?: string; dataset?: string }) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await listSnapshots({
        apiKey, apiBaseUrl, instanceId,
        branchName: opts.branch,
        dataset: opts.dataset,
        debug: !!opts.debug,
      });
      printResult(result, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(snapshot.command("create"))
  .description("create a snapshot from a clone")
  .requiredOption("--project <id|alias>", "project id or alias")
  .requiredOption("--clone <id>", "clone id to snapshot")
  .option("--message <message>", "snapshot message")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (opts: DblabCmdOpts & { clone?: string; message?: string }) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await createSnapshot({
        apiKey, apiBaseUrl, instanceId,
        cloneId: opts.clone as string,
        message: opts.message,
        debug: !!opts.debug,
      });
      printResult(result, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

withOrgOptions(snapshot.command("destroy <snapshotId>"))
  .description("destroy a snapshot (requires the Admin or AllFeaturesUser role)")
  .requiredOption("--project <id|alias>", "project id or alias")
  .option("--force", "force-delete even when dependent clones exist")
  .option("--debug", "enable debug output")
  .option("--json", "output raw JSON")
  .action(async (snapshotId: string, opts: DblabCmdOpts & { force?: boolean }) => {
    try {
      const { apiKey, apiBaseUrl, instanceId } = await resolveDblabTarget(opts.project, !!opts.debug);
      const result = await destroySnapshot({
        apiKey, apiBaseUrl, instanceId, snapshotId,
        force: !!opts.force,
        debug: !!opts.debug,
      });
      printResult(result ?? { destroyed: true, snapshot: snapshotId }, opts.json);
    } catch (err) {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    }
  });

// ---- DBLab 5: probe, savepoints, diff, verify, branch bindings, embedded Joe
// (database-lab#823/#824/#825; lib/dblab-v5-commands). Direct engine via
// --engine-url / DBLAB_ENGINE_URL, or the Cloud proxy via --project.

const v5Deps: V5CliDeps = {
  withOrgOptions,
  resolveCloud: (debug: boolean, cmdOpts?: { org?: string; orgId?: string | number }) => {
    void debug;
    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiKey } = getConfig(rootOpts);
    if (!apiKey) throw new Error("API key is required for --project. Run 'pgai auth' first or set --api-key (or use --engine-url).");
    setActiveOrgScope(requireOrgScope({ org: cmdOpts?.org, orgId: cmdOpts?.orgId }, apiKey));
    return { apiKey, apiBaseUrl: resolveBaseUrls(rootOpts, cfg).apiBaseUrl, orgId: configOrgIdForBody(apiKey, cfg.orgId) };
  },
};
registerDblabV5Commands(dblab, joe, v5Deps);

// MCP server
const mcp = program.command("mcp").description("MCP server integration");

mcp
  .command("start")
  .description("start MCP stdio server")
  .option("--surface <surface>", "tools to expose: monitoring/pgai (issues, reports, deploy), dblab (18 DBLab + Joe tools), all", "pgai")
  .option("--debug", "enable debug output")
  .action(async (opts: { debug?: boolean; surface: string }) => {
    const rootOpts = program.opts<CliOptions>();
    const surface = normalizeMcpSurface(opts.surface);
    if (!surface) {
      console.error(`--surface must be one of: all, dblab, monitoring (or ${MCP_SURFACES.join(", ")})`);
      process.exitCode = 1;
      return;
    }
    await startMcpServer(rootOpts, { debug: !!opts.debug, surface });
  });

mcp
  .command("serve")
  .description("serve the DBLab + Joe tools over Streamable HTTP behind OAuth bearer tokens (for cloud agents)")
  .option("--host <host>", "listen address", "127.0.0.1")
  .option("--port <port>", "listen port", "8787")
  .option("--surface <surface>", "MCP tool surface (dblab)", "dblab")
  .option("--resource-url <url>", "public URL of the /mcp endpoint (default: http://<host>:<port>/mcp)")
  .option("--auth-server <url...>", "OAuth authorization server issuer URL(s) (default: the API base URL)")
  .option("--allowed-origin <origin...>", "browser Origins allowed to call the endpoint")
  .option("--debug", "enable debug output")
  .addHelpText("after", [
    "",
    "Bearer tokens are checked against PostgresAI: a PostgresAI access token works as is.",
    "Put TLS in front (a reverse proxy) before exposing it beyond localhost.",
  ].join("\n"))
  .action(async (opts: {
    host: string; port: string; surface?: string; resourceUrl?: string; authServer?: string[]; allowedOrigin?: string[]; debug?: boolean;
  }) => {
    const surface = normalizeMcpSurface(opts.surface ?? "dblab");
    if (surface !== "dblab") {
      console.error(`mcp serve only supports --surface dblab (got ${JSON.stringify(opts.surface)})`);
      process.exitCode = 1;
      return;
    }
    const rootOpts = program.opts<CliOptions>();
    const cfg = config.readConfig();
    const { apiBaseUrl, uiBaseUrl } = resolveBaseUrls(rootOpts, cfg);
    const port = Number.parseInt(opts.port, 10);
    if (!Number.isInteger(port) || port < 1 || port > 65535 || String(port) !== opts.port.trim()) {
      console.error("--port must be 1..65535");
      process.exitCode = 1;
      return;
    }
    const resourceUrl = opts.resourceUrl ?? `http://${formatHostForUrl(opts.host)}:${port}/mcp`;
    const verifyToken = platformTokenVerifier({
      check: createPlatformApiKeyChecker({
        verify: (token) => listProjects({ apiKey: token, apiBaseUrl, debug: !!opts.debug }),
      }),
    });
    const handler = createMcpHttpHandler({
      verifyToken,
      resourceUrl,
      authorizationServers: opts.authServer?.length ? opts.authServer : [apiBaseUrl],
      allowedOrigins: opts.allowedOrigin,
      uiBaseUrl,
      backendFor: (t) => createPlatformBackend({ apiKey: String(t.extra?.apiKey ?? ""), apiBaseUrl, debug: !!opts.debug }),
    });
    await serveMcpHttp(handler, { host: opts.host, port });
    console.error(`MCP (Streamable HTTP) on ${resourceUrl}; metadata: ${protectedResourceMetadataUrl(resourceUrl)}`);
  });

registerMcpInstall(mcp, { question });

// Only parse argv when run as the CLI entrypoint (npx / `bun postgres-ai.ts`).
// When the module is imported (e.g. unit tests exercising the exported helpers),
// skip the auto-parse so importing doesn't kick off the whole command tree.
// `import.meta.main` is honored both under bun and in the node-targeted build.
if (import.meta.main) {
  // Before any request: Node's 250 ms per-address connect cutoff fails every
  // call on a slow link (#421).
  raiseConnectAttemptTimeout();
  // Bare `pgai` (no args at all): keep the long-standing nicety of showing help
  // and exiting 0. Without a default `help` command, Commander would otherwise
  // print help to stderr and exit 1 here. Unknown commands still flow through
  // parseAsync, where Commander emits `error: unknown command '<x>'` on stderr
  // and exits non-zero (see the `help` command and showHelpAfterError above).
  if (process.argv.length <= 2) {
    program.outputHelp();
    closeReadline();
  } else {
    program.parseAsync(process.argv).finally(() => {
      closeReadline();
    });
  }
}

// Exported for unit tests (the CLI surface above is unaffected; these are the
// same functions used by the `mon` commands).
export { refreshBundledComposeIfStale, readDeployedTag, isValidComposeYaml };
export { buildLocalInstallEnv, LOCAL_INSTALL_MANAGED_ENV_KEYS };
export { registerMonitoringInstance, resolveAdoptedProject, type MonitoringRegistration };
export { planMonitoringRegistration, type MonRegistrationPlan };
export { instanceIdToPersist, persistInstanceId, selfRegisterAndPersist, adoptAndPersist, statOwner, applyProjectName, applyApiKey };
