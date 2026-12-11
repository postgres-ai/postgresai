/**
 * Source probe and deploy auto-config for DBLab 5 (A1, database-lab#823).
 *
 * `probeSourceDatabase` looks at a source Postgres in under 10 seconds and
 * reports what a DBLab deploy needs to know: version, collation/glibc, the
 * extensions, the size, column names that look like PII, the provider, the
 * recommended provisioning mode, a cost estimate, and a DBLab config preview.
 *
 * Two ways in:
 *  - direct: a read-only pg connection (the `SourceConnector` seam, so unit
 *    tests run against a fake), every query tagged `/* probe:<name> *\/` and
 *    individually fault-tolerant — a permission error on one costs a warning,
 *    not the probe;
 *  - engine: `POST <engine>/admin/probe-source` (the engine's own probe,
 *    models.ProposedConfig) when the source is reachable only from the engine.
 *
 * `deployDblab` turns a probe into a deploy plan and enforces the
 * non-interactive contract (./dblab-exit-codes): a dry run launches nothing;
 * a run that needs billing or credential approval and has no human returns
 * code 3 with the exact Console URL and launches nothing.
 *
 * Nothing here ever echoes the source password: the report carries host,
 * port, database and user only; the config preview references PGPASSWORD.
 */

import { Client } from "pg";
import * as yaml from "js-yaml";
import {
  EXIT_FAILURE,
  EXIT_HUMAN_ACTION_REQUIRED,
  EXIT_OK,
  EXIT_VALIDATION_OR_COMPAT,
  isNonInteractive,
  makeEnvelope,
  type InteractivityProbe,
  type ResultEnvelope,
} from "./dblab-exit-codes";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export const PROBE_PROVIDERS = ["supabase", "rds", "aurora", "cloudsql", "self-managed"] as const;
export type ProbeProvider = (typeof PROBE_PROVIDERS)[number];

/** Providers `pgai dblab deploy --provider` accepts. */
export const DEPLOY_PROVIDERS = ["supabase", "rds", "aurora", "self-managed"] as const;
export type DeployProvider = (typeof DEPLOY_PROVIDERS)[number];

export const DEPLOY_ARCHES = ["amd64", "arm64"] as const;
export type DeployArch = (typeof DEPLOY_ARCHES)[number];

export type ProvisioningMode = "physical" | "logical";

export const PII_KINDS = ["password", "token", "card", "ssn", "email", "phone", "dob", "address"] as const;
export type PiiKind = (typeof PII_KINDS)[number];

export interface PiiHint {
  schema: string;
  table: string;
  column: string;
  data_type: string;
  kind: PiiKind;
}

export interface ProbeExtension {
  name: string;
  version: string;
}

export interface SourceEndpoint {
  host: string;
  port: number;
  dbname: string;
  username: string;
}

export interface ProbeReport {
  source: SourceEndpoint;
  via: "direct" | "engine";
  pg_major: number | null;
  pg_minor: number | null;
  full_version: string | null;
  glibc_version: string | null;
  collation_version: string | null;
  collation_provider: "libc" | "icu" | "builtin" | null;
  extensions: ProbeExtension[];
  estimated_size_bytes: number | null;
  pii_hints: PiiHint[];
  recommended_mode: ProvisioningMode;
  recommended_mode_reason: string;
  provider_detected: ProbeProvider;
  estimated_monthly_usd: number;
  estimate_basis: string;
  config_preview: Record<string, unknown>;
  config_preview_yaml: string;
  duration_ms: number;
  warnings: string[];
}

/** The seam between the probe and Postgres. Rows are plain objects. */
export interface SourceConnector {
  query(sql: string, params?: unknown[]): Promise<Record<string, unknown>[]>;
  close(): Promise<void>;
}

export type ConnectorFactory = (dsn: string, timeoutMs: number) => Promise<SourceConnector>;

/** `models.ProposedConfig` from the engine's `POST /admin/probe-source`. */
export interface EngineProposedConfig {
  source?: { host?: string; port?: number; username?: string; dbname?: string };
  detectedProvider?: string;
  dockerImage?: string;
  dockerTag?: string;
  resolvedImage?: string;
  pgMajorVersion?: number;
  collationVersion?: string;
  databases?: string[];
  sharedBuffers?: string;
  memoryProbed?: boolean;
  sharedPreloadLibraries?: string;
  queryTuning?: Record<string, string>;
}

export type EngineProbe = (req: { url: string; password: string }) => Promise<EngineProposedConfig>;

export interface ProbeOptions {
  /** Overall deadline; the A1 contract is "under 10 seconds". */
  timeoutMs?: number;
  connector?: ConnectorFactory;
  /** Probe through the engine instead of connecting directly. */
  engineProbe?: EngineProbe;
  pricing?: PricingTable;
  /** Override the detected provider (e.g. `--provider rds`). */
  provider?: ProbeProvider;
  /** Environment variables (e.g. PGPASSWORD, PGUSER) when omitted from the DSN. */
  env?: Record<string, string | undefined>;
  now?: () => number;
}

export const PROBE_TIMEOUT_MS = 10_000;

/** Oldest major a DBLab 5 deploy accepts (code 2 below it). */
export const MIN_PG_MAJOR = 12;
/** Newest major with a published DBLab image; newer only warns. */
export const MAX_KNOWN_PG_MAJOR = 18;

// ---------------------------------------------------------------------------
// DSN parsing (no password in anything returned)
// ---------------------------------------------------------------------------

export interface ParsedDsn {
  endpoint: SourceEndpoint;
  password: string;
  /** The DSN with the password removed (for the engine probe's `url`). */
  urlWithoutPassword: string;
}

export function parseDsn(dsn: string, env: Record<string, string | undefined> = process.env): ParsedDsn {
  let u: URL;
  try {
    u = new URL(dsn);
  } catch {
    throw new Error("the source must be a postgresql:// URL");
  }
  if (u.protocol !== "postgresql:" && u.protocol !== "postgres:") {
    throw new Error("the source must be a postgresql:// URL");
  }
  const password = u.password ? decodeURIComponent(u.password) : env.PGPASSWORD ?? "";
  const endpoint: SourceEndpoint = {
    host: u.hostname,
    port: u.port ? Number(u.port) : 5432,
    dbname: decodeURIComponent(u.pathname.replace(/^\//, "")) || "postgres",
    username: decodeURIComponent(u.username) || env.PGUSER || "postgres",
  };
  const stripped = new URL(u.toString());
  stripped.password = "";
  return { endpoint, password, urlWithoutPassword: stripped.toString() };
}

// ---------------------------------------------------------------------------
// Pure classifiers (exported for tests)
// ---------------------------------------------------------------------------

/**
 * PII kinds by column name, most specific first: `email_address` is an email,
 * `password_reset_token` a password. Names are split on `_`, `-`, and
 * camelCase, then matched as whole words or word pairs.
 */
const PII_RULES: Array<{ kind: PiiKind; re: RegExp }> = [
  { kind: "password", re: /_(password|passwd|pwd|pass_?hash|password_?hash|encrypted_?password|pin_?code)_/ },
  { kind: "token", re: /_(token|api_?key|secret|secret_?key|access_?key|refresh_?token|auth_?token|session_?token|private_?key|otp)_/ },
  { kind: "card", re: /_(card_?(number|num|no)|cc_?(number|num|no)|credit_?card|pan|cvv|cvc|iban)_/ },
  { kind: "ssn", re: /_(ssn|social_?security(_?number)?|national_?id|tax_?id|passport(_?number)?|sin|nino|tin)_/ },
  { kind: "email", re: /_(e_?mail|email_?address)_/ },
  { kind: "phone", re: /_(phone(_?number)?|mobile(_?number)?|msisdn|cell_?phone|telephone|tel|fax)_/ },
  { kind: "dob", re: /_(dob|date_?of_?birth|birth_?date|birthdate|birthday|born_?on)_/ },
  { kind: "address", re: /_(address(_?line_?\d)?|street(_?address)?|postal_?code|postcode|zip(_?code)?|ip_?address|billing_?address|shipping_?address)_/ },
];

export function normalizeColumnName(name: string): string {
  return (
    "_" +
    name
      .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "") +
    "_"
  );
}

export function classifyPiiColumn(name: string): PiiKind | null {
  const n = normalizeColumnName(name);
  for (const rule of PII_RULES) {
    if (rule.re.test(n)) return rule.kind;
  }
  return null;
}

/** Server-side prefilter: any column whose name could be PII (classified in TS). */
export const PII_PREFILTER_REGEX =
  "(pass|pwd|token|secret|key|card|cc_|cvv|cvc|iban|pan|ssn|social|national|tax|passport|sin|nino|tin|mail|phone|mobile|msisdn|tel|fax|dob|birth|born|address|street|postal|postcode|zip|otp|pin)";

export interface ProviderSignals {
  host: string;
  settings: string[];
  extensions: string[];
  hasAuroraVersionFn?: boolean;
  roles?: string[];
}

export function detectProvider(s: ProviderSignals): ProbeProvider {
  const host = s.host.toLowerCase().replace(/\.$/, "");
  const settings = s.settings.map((x) => x.toLowerCase());
  const exts = new Set(s.extensions.map((x) => x.toLowerCase()));
  const roles = new Set((s.roles ?? []).map((x) => x.toLowerCase()));
  if (host.endsWith(".supabase.co") || host.endsWith(".supabase.com") || exts.has("supabase_vault") ||
      settings.some((x) => x.startsWith("supautils.")) || roles.has("supabase_admin")) {
    return "supabase";
  }
  if (s.hasAuroraVersionFn || settings.some((x) => x.startsWith("aurora_") || x.startsWith("apg_")) ||
      (host.endsWith(".rds.amazonaws.com") && /\.cluster-(ro-)?[a-z0-9]+\./.test(host))) {
    return "aurora";
  }
  if (host.endsWith(".rds.amazonaws.com") || settings.some((x) => x.startsWith("rds.")) || roles.has("rdsadmin")) {
    return "rds";
  }
  if (settings.some((x) => x.startsWith("cloudsql.")) || roles.has("cloudsqlsuperuser") || host.endsWith(".cloudsql.goog")) {
    return "cloudsql";
  }
  return "self-managed";
}

/** server_version_num → { major, minor }; 9.6 → major 9 (unsupported anyway). */
export function parseServerVersionNum(num: number): { major: number; minor: number } {
  if (num >= 100000) return { major: Math.floor(num / 10000), minor: num % 10000 };
  return { major: Math.floor(num / 10000), minor: num % 100 };
}

/** A libc collation version is the glibc version that wrote it (e.g. "2.31"). */
export function glibcFromCollation(provider: string | null, collversion: string | null): string | null {
  if (!collversion) return null;
  if (provider && provider !== "libc" && provider !== "c") return null;
  return /^\d+\.\d+$/.test(collversion.trim()) ? collversion.trim() : null;
}

const GiB = 1024 ** 3;

/** Physical is only possible with replication / file access, i.e. self-managed; there it pays off when big. */
export const PHYSICAL_RECOMMENDED_MIN_BYTES = 200 * GiB;

export function recommendMode(provider: ProbeProvider, sizeBytes: number | null): { mode: ProvisioningMode; reason: string } {
  if (provider !== "self-managed") {
    return {
      mode: "logical",
      reason: `${provider} gives no physical replication or file access; DBLab provisions it by logical dump/restore`,
    };
  }
  if (sizeBytes !== null && sizeBytes >= PHYSICAL_RECOMMENDED_MIN_BYTES) {
    return {
      mode: "physical",
      reason: `${formatBytes(sizeBytes)} is large enough that a physical copy (pg_basebackup / WAL-G / pgBackRest) beats dump/restore; needs replication access`,
    };
  }
  return {
    mode: "logical",
    reason: sizeBytes === null
      ? "size unknown; logical dump/restore needs no replication access"
      : `${formatBytes(sizeBytes)} restores quickly by dump/restore and needs no replication access`,
  };
}

export interface PricingTable {
  /** Monthly compute by size, USD. */
  compute: Record<"S" | "M" | "L", number>;
  /** Monthly disk, USD per GiB. */
  diskPerGib: number;
  /** arm64 servers cost this fraction of amd64. */
  arm64Factor: number;
}

/**
 * Default ESTIMATE pricing for the probe's "what would this cost" line. Not a
 * quote: the deploy prints the platform's own price before anyone is billed.
 */
export const DEFAULT_PRICING: PricingTable = {
  compute: { S: 49, M: 99, L: 199 },
  diskPerGib: 0.1,
  arm64Factor: 0.8,
};

export interface CostEstimate {
  size: "S" | "M" | "L";
  disk_gib: number;
  monthly_usd: number;
  basis: string;
}

export function estimateMonthlyUsd(
  sizeBytes: number | null,
  mode: ProvisioningMode,
  arch: DeployArch = "amd64",
  pricing: PricingTable = DEFAULT_PRICING
): CostEstimate {
  const gib = sizeBytes === null ? 0 : sizeBytes / GiB;
  // Logical restores rebuild indexes and keep snapshots: more headroom.
  const headroom = mode === "logical" ? 1.5 : 1.3;
  const disk = Math.max(50, Math.ceil((gib * headroom) / 10) * 10);
  const size: "S" | "M" | "L" = gib <= 100 ? "S" : gib <= 1000 ? "M" : "L";
  const compute = pricing.compute[size] * (arch === "arm64" ? pricing.arm64Factor : 1);
  const monthly = Math.round((compute + disk * pricing.diskPerGib) * 100) / 100;
  return {
    size,
    disk_gib: disk,
    monthly_usd: monthly,
    basis: `estimate: size ${size} (${arch}) $${compute.toFixed(2)} + ${disk} GiB disk × $${pricing.diskPerGib}/GiB; the deploy shows the platform's price before billing`,
  };
}

export function formatBytes(n: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
  let v = n;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${i === 0 ? v : v.toFixed(2)} ${units[i]}`;
}

/** Preload libraries a DBLab clone wants, plus what the source already uses and the image ships. */
const DBLAB_PRELOAD_BASE = ["pg_stat_statements", "auto_explain", "logerrors", "pg_stat_kcache"];
const PRELOAD_EXTENSIONS = new Set(["pg_stat_statements", "pg_stat_kcache", "pg_cron", "timescaledb", "pg_wait_sampling", "pg_hint_plan", "pgaudit", "pg_qualstats"]);

function shellQuote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

export function buildConfigPreview(input: {
  source: SourceEndpoint;
  pgMajor: number | null;
  mode: ProvisioningMode;
  provider: ProbeProvider;
  extensions: string[];
  arch?: DeployArch;
  sharedBuffers?: string;
  dockerImage?: string;
}): Record<string, unknown> {
  const major = input.pgMajor ?? MAX_KNOWN_PG_MAJOR;
  const preload = [...DBLAB_PRELOAD_BASE];
  for (const e of input.extensions) {
    if (PRELOAD_EXTENSIONS.has(e) && !preload.includes(e)) preload.push(e);
  }
  const connection = {
    dbname: input.source.dbname,
    host: input.source.host,
    port: input.source.port,
    username: input.source.username,
    password: "${PGPASSWORD}",
  };
  const retrieval =
    input.mode === "logical"
      ? {
          refresh: { timetable: "0 0 * * 0" },
          jobs: ["logicalDump", "logicalRestore", "logicalSnapshot"],
          spec: {
            logicalDump: {
              options: {
                source: { type: "remote", connection },
                databases: { [input.source.dbname]: {} },
                parallelJobs: 4,
                ...(input.provider === "rds" || input.provider === "aurora" ? { customOptions: ["--no-privileges", "--no-owner"] } : {}),
              },
            },
            logicalRestore: { options: { parallelJobs: 4, forceInit: false } },
            logicalSnapshot: { options: { dataPatching: { queryPreprocessing: { queryPath: "" } } } },
          },
        }
      : {
          refresh: { timetable: "0 0 * * 0" },
          jobs: ["physicalRestore", "physicalSnapshot"],
          spec: {
            physicalRestore: {
              options: {
                tool: "customTool",
                sync: { enabled: true },
                customTool: {
                  command: `pg_basebackup -X stream -D /var/lib/dblab/dblab_pool/data -h ${shellQuote(input.source.host)} -p ${input.source.port} -U ${shellQuote(input.source.username)}`,
                  restore_command: "",
                },
              },
            },
            physicalSnapshot: { options: { skipStartSnapshot: false } },
          },
        };
  return {
    databaseContainer: {
      dockerImage: input.dockerImage ?? `postgresai/extended-postgres:${major}`,
      platform: `linux/${input.arch ?? "amd64"}`,
    },
    databaseConfigs: {
      configs: {
        shared_buffers: input.sharedBuffers ?? "1GB",
        shared_preload_libraries: preload.join(","),
      },
    },
    retrieval,
    cloning: { accessHost: "localhost", maxIdleMinutes: 120 },
  };
}

// ---------------------------------------------------------------------------
// pg connector
// ---------------------------------------------------------------------------

export function applyEnvPassword(dsn: string, env: Record<string, string | undefined> = process.env): string {
  const pw = env.PGPASSWORD;
  if (!pw) return dsn;
  let u: URL;
  try {
    u = new URL(dsn);
  } catch {
    return dsn;
  }
  if ((u.protocol !== "postgresql:" && u.protocol !== "postgres:") || u.password) return dsn;
  if (!u.username) u.username = encodeURIComponent(env.PGUSER || "postgres");
  u.password = encodeURIComponent(pw);
  return u.toString();
}

export const pgConnector: ConnectorFactory = async (dsn, timeoutMs) => {
  const effectiveDsn = applyEnvPassword(dsn);
  const client = new Client({
    connectionString: effectiveDsn,
    connectionTimeoutMillis: timeoutMs,
    statement_timeout: Math.max(1000, Math.floor(timeoutMs / 2)),
    query_timeout: timeoutMs,
    application_name: "pgai-dblab-probe",
  });
  client.on("error", () => {
    // Prevent an unhandled 'error' event on a terminated backend from crashing the process.
  });
  await client.connect();
  // Read-only, whatever the user's role could otherwise do.
  await client.query("set default_transaction_read_only = on");
  return {
    query: async (sql, params) => (await client.query(sql, params as unknown[] | undefined)).rows,
    close: async () => {
      await client.end().catch(() => undefined);
    },
  };
};

function withDeadline<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${what} did not finish within ${ms} ms`)), ms);
  });
  return Promise.race([p, deadline]).finally(() => clearTimeout(timer));
}

export const PROBE_SQL = {
  version: "/* probe:version */ select current_setting('server_version_num')::int as num, version() as full_version",
  collation:
    "/* probe:collation */ select datcollversion as collversion, datlocprovider::text as provider from pg_database where datname = current_database()",
  collationLegacy: "/* probe:collation_legacy */ select null::text as collversion, 'libc'::text as provider",
  extensions: "/* probe:extensions */ select extname as name, extversion as version from pg_extension order by extname",
  size: "/* probe:size */ select pg_database_size(current_database())::bigint as bytes",
  settings:
    "/* probe:settings */ select name from pg_settings where name ~ '^(rds|aurora|apg|cloudsql|supautils)[._]'",
  aurora: "/* probe:aurora */ select exists (select 1 from pg_proc where proname = 'aurora_version') as present",
  roles:
    "/* probe:roles */ select rolname from pg_roles where rolname in ('supabase_admin', 'rdsadmin', 'cloudsqlsuperuser')",
  pii:
    "/* probe:pii */ select n.nspname as schema, c.relname as table, a.attname as column, format_type(a.atttypid, a.atttypmod) as data_type " +
    "from pg_attribute a join pg_class c on c.oid = a.attrelid join pg_namespace n on n.oid = c.relnamespace " +
    "where c.relkind in ('r', 'p') and a.attnum > 0 and not a.attisdropped " +
    "and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast') and n.nspname !~ '^pg_temp' " +
    "and a.attname ~* $1 order by 1, 2, a.attnum limit 2000",
} as const;

/** Max PII hints reported (the rest are counted in a warning). */
export const MAX_PII_HINTS = 200;

// ---------------------------------------------------------------------------
// probeSourceDatabase
// ---------------------------------------------------------------------------

export async function probeSourceDatabase(dsn: string, opts: ProbeOptions = {}): Promise<ProbeReport> {
  const timeoutMs = opts.timeoutMs ?? PROBE_TIMEOUT_MS;
  const now = opts.now ?? Date.now;
  const started = now();
  const env = opts.env ?? process.env;
  const parsed = parseDsn(dsn, env);
  const directDsn = applyEnvPassword(dsn, env);
  const run = opts.engineProbe ? probeViaEngine(parsed, opts) : probeDirect(directDsn, parsed, opts, timeoutMs);
  const report = await withDeadline(run, timeoutMs, "source probe");
  report.duration_ms = Math.max(0, now() - started);
  return report;
}

function finishReport(
  base: Omit<ProbeReport, "recommended_mode" | "recommended_mode_reason" | "estimated_monthly_usd" | "estimate_basis" | "config_preview" | "config_preview_yaml" | "duration_ms">,
  opts: ProbeOptions,
  extra: { sharedBuffers?: string; dockerImage?: string } = {}
): ProbeReport {
  const { mode, reason } = recommendMode(base.provider_detected, base.estimated_size_bytes);
  const cost = estimateMonthlyUsd(base.estimated_size_bytes, mode, "amd64", opts.pricing);
  if (base.pg_major !== null && base.pg_major < MIN_PG_MAJOR) {
    base.warnings.push(`Postgres ${base.pg_major} is older than ${MIN_PG_MAJOR}, the oldest a DBLab 5 deploy supports`);
  } else if (base.pg_major !== null && base.pg_major > MAX_KNOWN_PG_MAJOR) {
    base.warnings.push(`Postgres ${base.pg_major} is newer than the newest known DBLab image (${MAX_KNOWN_PG_MAJOR}); check image availability`);
  }
  if (base.glibc_version) {
    base.warnings.push(`source collations were written by glibc ${base.glibc_version}: the DBLab image must use the same glibc, or text indexes need REINDEX`);
  }
  if (base.pii_hints.length > 0) {
    base.warnings.push(`${base.pii_hints.length} column(s) look like PII: plan masking before giving clones to developers`);
  }
  const preview = buildConfigPreview({
    source: base.source,
    pgMajor: base.pg_major,
    mode,
    provider: base.provider_detected,
    extensions: base.extensions.map((e) => e.name),
    sharedBuffers: extra.sharedBuffers,
    dockerImage: extra.dockerImage,
  });
  return {
    ...base,
    recommended_mode: mode,
    recommended_mode_reason: reason,
    estimated_monthly_usd: cost.monthly_usd,
    estimate_basis: cost.basis,
    config_preview: preview,
    config_preview_yaml: yaml.dump(preview, { lineWidth: 120, noRefs: true }),
    duration_ms: 0,
  };
}

async function probeDirect(dsn: string, parsed: ParsedDsn, opts: ProbeOptions, timeoutMs: number): Promise<ProbeReport> {
  const factory = opts.connector ?? pgConnector;
  const conn = await factory(dsn, timeoutMs);
  const warnings: string[] = [];
  const tryQuery = async (name: string, sql: string, params?: unknown[]): Promise<Record<string, unknown>[] | null> => {
    try {
      return await conn.query(sql, params);
    } catch (err) {
      warnings.push(`${name}: ${err instanceof Error ? err.message : String(err)}`);
      return null;
    }
  };
  try {
    // The version is the one query the probe cannot do without.
    const versionRows = await conn.query(PROBE_SQL.version);
    const num = Number(versionRows[0]?.num);
    const { major, minor } = Number.isFinite(num) ? parseServerVersionNum(num) : { major: NaN, minor: NaN };
    const pgMajor = Number.isFinite(major) ? major : null;
    const fullVersion = (versionRows[0]?.full_version as string | undefined) ?? null;

    const [collRows, extRows, sizeRows, settingRows, auroraRows, roleRows, piiRows] = await Promise.all([
      pgMajor !== null && pgMajor >= 15 ? tryQuery("collation", PROBE_SQL.collation) : tryQuery("collation", PROBE_SQL.collationLegacy),
      tryQuery("extensions", PROBE_SQL.extensions),
      tryQuery("size", PROBE_SQL.size),
      tryQuery("settings", PROBE_SQL.settings),
      tryQuery("aurora", PROBE_SQL.aurora),
      tryQuery("roles", PROBE_SQL.roles),
      tryQuery("pii", PROBE_SQL.pii, [PII_PREFILTER_REGEX]),
    ]);

    const collversion = (collRows?.[0]?.collversion as string | null | undefined) ?? null;
    const rawProvider = (collRows?.[0]?.provider as string | null | undefined) ?? null;
    const collationProvider: ProbeReport["collation_provider"] =
      rawProvider === "i" || rawProvider === "icu" ? "icu"
        : rawProvider === "b" || rawProvider === "builtin" ? "builtin"
          : rawProvider === "c" || rawProvider === "libc" ? "libc" : null;
    const extensions: ProbeExtension[] = (extRows ?? []).map((r) => ({ name: String(r.name), version: String(r.version ?? "") }));
    const sizeRaw = sizeRows?.[0]?.bytes;
    const size = sizeRaw === undefined || sizeRaw === null ? null : Number(sizeRaw);

    const hints: PiiHint[] = [];
    let piiTotal = 0;
    for (const r of piiRows ?? []) {
      const kind = classifyPiiColumn(String(r.column));
      if (!kind) continue;
      piiTotal++;
      if (hints.length < MAX_PII_HINTS) {
        hints.push({ schema: String(r.schema), table: String(r.table), column: String(r.column), data_type: String(r.data_type ?? ""), kind });
      }
    }
    if (piiTotal > hints.length) warnings.push(`pii: ${piiTotal - hints.length} more PII-like column(s) not listed`);

    const detected = detectProvider({
      host: parsed.endpoint.host,
      settings: (settingRows ?? []).map((r) => String(r.name)),
      extensions: extensions.map((e) => e.name),
      hasAuroraVersionFn: auroraRows?.[0]?.present === true,
      roles: (roleRows ?? []).map((r) => String(r.rolname)),
    });
    const provider = opts.provider ?? detected;
    if (opts.provider && opts.provider !== detected) {
      warnings.push(`--provider ${opts.provider} overrides the detected provider (${detected})`);
    }

    return finishReport(
      {
        source: parsed.endpoint,
        via: "direct",
        pg_major: pgMajor,
        pg_minor: Number.isFinite(minor) ? minor : null,
        full_version: fullVersion,
        glibc_version: glibcFromCollation(collationProvider, collversion),
        collation_version: collversion,
        collation_provider: collationProvider,
        extensions,
        estimated_size_bytes: size !== null && Number.isFinite(size) ? size : null,
        pii_hints: hints,
        provider_detected: provider,
        warnings,
      },
      opts
    );
  } finally {
    await conn.close();
  }
}

function engineProvider(p: string | undefined): ProbeProvider {
  const v = (p ?? "").toLowerCase();
  if ((PROBE_PROVIDERS as readonly string[]).includes(v)) return v as ProbeProvider;
  return "self-managed";
}

async function probeViaEngine(parsed: ParsedDsn, opts: ProbeOptions): Promise<ProbeReport> {
  const proposed = await opts.engineProbe!({ url: parsed.urlWithoutPassword, password: parsed.password });
  const detected = engineProvider(proposed.detectedProvider);
  const provider = opts.provider ?? detected;
  const warnings = ["engine probe: extensions, size and PII hints are not reported by /admin/probe-source; run the probe directly for them"];
  const collversion = proposed.collationVersion || null;
  const preload = (proposed.sharedPreloadLibraries ?? "").split(",").map((s) => s.trim()).filter(Boolean);
  return finishReport(
    {
      source: {
        host: proposed.source?.host ?? parsed.endpoint.host,
        port: proposed.source?.port ?? parsed.endpoint.port,
        dbname: proposed.source?.dbname ?? parsed.endpoint.dbname,
        username: proposed.source?.username ?? parsed.endpoint.username,
      },
      via: "engine",
      pg_major: proposed.pgMajorVersion ?? null,
      pg_minor: null,
      full_version: null,
      glibc_version: glibcFromCollation("libc", collversion),
      collation_version: collversion,
      collation_provider: null,
      extensions: preload.map((name) => ({ name, version: "" })),
      estimated_size_bytes: null,
      pii_hints: [],
      provider_detected: provider,
      warnings,
    },
    opts,
    { sharedBuffers: proposed.sharedBuffers || undefined, dockerImage: proposed.resolvedImage || undefined }
  );
}

/** Human rendering of a probe report (TTY). */
export function formatProbeReport(r: ProbeReport): string {
  const lines: string[] = [];
  lines.push(`Source: ${r.source.username}@${r.source.host}:${r.source.port}/${r.source.dbname} (via ${r.via}, ${r.duration_ms} ms)`);
  lines.push(`Provider: ${r.provider_detected}`);
  lines.push(`Postgres: ${r.pg_major ?? "?"}${r.pg_minor !== null ? `.${r.pg_minor}` : ""}${r.full_version ? ` — ${r.full_version}` : ""}`);
  lines.push(`Collation: ${r.collation_version ?? "n/a"}${r.collation_provider ? ` (${r.collation_provider})` : ""}${r.glibc_version ? `, glibc ${r.glibc_version}` : ""}`);
  lines.push(`Size: ${r.estimated_size_bytes === null ? "unknown" : formatBytes(r.estimated_size_bytes)}`);
  lines.push(`Extensions (${r.extensions.length}): ${r.extensions.map((e) => (e.version ? `${e.name} ${e.version}` : e.name)).join(", ") || "none"}`);
  lines.push(`Recommended mode: ${r.recommended_mode} — ${r.recommended_mode_reason}`);
  lines.push(`Estimated cost: ~$${r.estimated_monthly_usd.toFixed(2)}/month (${r.estimate_basis})`);
  if (r.pii_hints.length > 0) {
    lines.push(`PII hints (${r.pii_hints.length}):`);
    for (const h of r.pii_hints.slice(0, 20)) lines.push(`  ${h.kind.padEnd(8)} ${h.schema}.${h.table}.${h.column} (${h.data_type})`);
    if (r.pii_hints.length > 20) lines.push(`  … ${r.pii_hints.length - 20} more (use --json)`);
  }
  lines.push("", "DBLab config preview:", r.config_preview_yaml.trimEnd());
  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// deployDblab — plan + non-interactive contract
// ---------------------------------------------------------------------------

export interface DeployDblabOptions {
  provider?: string;
  dsn?: string;
  region?: string;
  arch?: string;
  dryRun?: boolean;
  json?: boolean;
  yes?: boolean;
  nonInteractive?: boolean;
  /** Console base URL, e.g. https://console.postgres.ai */
  consoleUrl?: string;
  orgAlias?: string | null;
  probe?: InteractivityProbe;
  env?: Record<string, string | undefined>;
}

export interface DeployPlan {
  provider: DeployProvider;
  region: string | null;
  arch: DeployArch;
  mode: ProvisioningMode;
  size: "S" | "M" | "L";
  disk_gib: number;
  estimated_monthly_usd: number;
  estimate_basis: string;
  source: SourceEndpoint;
  pg_major: number | null;
  config_preview: Record<string, unknown>;
}

export interface DeployResult {
  launched: boolean;
  dry_run: boolean;
  plan?: DeployPlan;
  probe?: ProbeReport;
  instance?: unknown;
}

export interface DeployDblabDeps {
  probe?: (dsn: string, provider?: ProbeProvider) => Promise<ProbeReport>;
  /** Whether the org can be billed (a card on file). */
  billing?: () => Promise<{ has_payment_method: boolean; org_alias?: string | null }>;
  /** Ask the human (interactive only). Never called non-interactively. */
  confirm?: (question: string) => Promise<boolean>;
  /** Actually launch. Never called on a dry run or a refusal. */
  launch?: (plan: DeployPlan) => Promise<unknown>;
}

const REGION_RE = /^[a-z]{2,}[a-z0-9]*(-[a-z0-9]+)*$/;

export function consoleDeployUrl(consoleUrl: string | undefined, orgAlias: string | null | undefined, q: Record<string, string | undefined>): string {
  const ui = (consoleUrl ?? "https://console.postgres.ai").replace(/\/+$/, "");
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(q)) if (v) params.set(k, v);
  const qs = params.toString();
  return `${ui}/${orgAlias ? `${orgAlias}/` : ""}instances/deploy${qs ? `?${qs}` : ""}`;
}

export function consoleBillingUrl(consoleUrl: string | undefined, orgAlias: string | null | undefined): string {
  const ui = (consoleUrl ?? "https://console.postgres.ai").replace(/\/+$/, "");
  return `${ui}/${orgAlias ? `${orgAlias}/` : ""}billing`;
}

function normalizeDeployProvider(p: string | undefined): DeployProvider | undefined {
  if (p === undefined) return undefined;
  const v = p.trim().toLowerCase();
  if (v === "generic") return "self-managed";
  if ((DEPLOY_PROVIDERS as readonly string[]).includes(v)) return v as DeployProvider;
  return undefined;
}

/**
 * Plan (and, with deps.launch, perform) a DBLab deploy under the v5 contract.
 * Order matters: validate (2) → probe (1 on failure) → dry run (0) →
 * credentials (3) → billing (3) → approval (3, or ask a human) → launch (0).
 * Every refusal returns before `launch` is reached.
 */
export async function deployDblab(opts: DeployDblabOptions, deps: DeployDblabDeps = {}): Promise<ResultEnvelope<DeployResult>> {
  const env = opts.env ?? process.env;
  const nonInteractive = isNonInteractive(opts, opts.probe ?? { env });
  const warnings: string[] = [];

  // 1. Validation — code 2, nothing contacted.
  const provider = normalizeDeployProvider(opts.provider);
  if (opts.provider !== undefined && !provider) {
    return makeEnvelope({ code: EXIT_VALIDATION_OR_COMPAT, error: { message: `--provider must be one of: ${DEPLOY_PROVIDERS.join(", ")}`, reason: "invalid_provider" } });
  }
  const arch = (opts.arch ?? "amd64").trim().toLowerCase();
  if (!(DEPLOY_ARCHES as readonly string[]).includes(arch)) {
    return makeEnvelope({ code: EXIT_VALIDATION_OR_COMPAT, error: { message: `--arch must be one of: ${DEPLOY_ARCHES.join(", ")}`, reason: "invalid_arch" } });
  }
  const region = opts.region?.trim() || null;
  if (region !== null && !REGION_RE.test(region)) {
    return makeEnvelope({ code: EXIT_VALIDATION_OR_COMPAT, error: { message: `--region "${region}" is not a region/location name (e.g. fsn1, nbg1, hel1, us-east-1, eu-central-1)`, reason: "invalid_region" } });
  }
  const dsn = opts.dsn?.trim();
  if (!dsn) {
    return makeEnvelope({ code: EXIT_VALIDATION_OR_COMPAT, error: { message: "--dsn postgresql://user@host:5432/db is required", reason: "missing_dsn" } });
  }
  let parsed: ParsedDsn;
  try {
    parsed = parseDsn(dsn, env);
  } catch (err) {
    return makeEnvelope({ code: EXIT_VALIDATION_OR_COMPAT, error: { message: (err as Error).message, reason: "invalid_dsn" } });
  }

  const deployUrl = (reason?: string) =>
    consoleDeployUrl(opts.consoleUrl, opts.orgAlias, { source: provider, region: region ?? undefined, arch, reason });

  // 2. Credentials: the platform needs the password to provision; no password anywhere → the Console
  //    connects the account (code 3, before any probe). A dry run probes locally, where ~/.pgpass may serve.
  if (!parsed.password && !opts.dryRun) {
    return makeEnvelope({
      code: EXIT_HUMAN_ACTION_REQUIRED,
      action_required_url: deployUrl("credentials"),
      error: { message: "The source URL has no password and PGPASSWORD is not set. Add it, or finish in the Console.", reason: "credentials_required" },
      data: { launched: false, dry_run: !!opts.dryRun },
    });
  }

  // 3. Probe.
  let report: ProbeReport;
  try {
    report = deps.probe ? await deps.probe(dsn, provider) : await probeSourceDatabase(dsn, { provider, env });
  } catch (err) {
    return makeEnvelope({ code: EXIT_FAILURE, error: { message: `source probe failed: ${(err as Error).message}`, reason: "probe_failed" } });
  }
  warnings.push(...report.warnings);
  if (report.pg_major !== null && report.pg_major < MIN_PG_MAJOR) {
    return makeEnvelope({
      code: EXIT_VALIDATION_OR_COMPAT,
      error: { message: `Postgres ${report.pg_major} is not supported (minimum ${MIN_PG_MAJOR})`, reason: "unsupported_pg_major" },
      data: { launched: false, dry_run: !!opts.dryRun, probe: report },
      warnings,
    });
  }
  const effectiveProvider: DeployProvider =
    provider ?? (report.provider_detected === "cloudsql" ? "self-managed" : report.provider_detected);
  if (!provider && report.provider_detected === "cloudsql") {
    warnings.push("Cloud SQL deploys as self-managed (logical); pass --provider to be explicit");
  }
  const cost = estimateMonthlyUsd(report.estimated_size_bytes, report.recommended_mode, arch as DeployArch);
  const plan: DeployPlan = {
    provider: effectiveProvider,
    region,
    arch: arch as DeployArch,
    mode: report.recommended_mode,
    size: cost.size,
    disk_gib: cost.disk_gib,
    estimated_monthly_usd: cost.monthly_usd,
    estimate_basis: cost.basis,
    source: report.source,
    pg_major: report.pg_major,
    config_preview: buildConfigPreview({
      source: report.source,
      pgMajor: report.pg_major,
      mode: report.recommended_mode,
      provider: report.provider_detected,
      extensions: report.extensions.map((e) => e.name),
      arch: arch as DeployArch,
    }),
  };

  // 4. Dry run: the plan, nothing launched, nothing billed.
  if (opts.dryRun) {
    return makeEnvelope({ code: EXIT_OK, data: { launched: false, dry_run: true, plan, probe: report }, warnings });
  }

  // 5. Billing.
  if (deps.billing) {
    const b = await deps.billing();
    if (!b.has_payment_method) {
      return makeEnvelope({
        code: EXIT_HUMAN_ACTION_REQUIRED,
        action_required_url: consoleBillingUrl(opts.consoleUrl, b.org_alias ?? opts.orgAlias),
        error: { message: "No payment method on file: add a card in the Console, then re-run.", reason: "billing_required" },
        data: { launched: false, dry_run: false, plan },
        warnings,
      });
    }
  }

  // 6. Approval of the monthly cost.
  if (!opts.yes) {
    if (nonInteractive || !deps.confirm) {
      return makeEnvelope({
        code: EXIT_HUMAN_ACTION_REQUIRED,
        action_required_url: deployUrl("approve"),
        error: {
          message: `Deploying bills ~$${plan.estimated_monthly_usd.toFixed(2)}/month (estimate). Re-run with --yes, or approve in the Console.`,
          reason: "billing_approval_required",
        },
        data: { launched: false, dry_run: false, plan },
        warnings,
      });
    }
    const ok = await deps.confirm(`Deploy DBLab (${plan.provider}, ${plan.size}, ~$${plan.estimated_monthly_usd.toFixed(2)}/month)? [y/N] `);
    if (!ok) {
      return makeEnvelope({
        code: EXIT_HUMAN_ACTION_REQUIRED,
        action_required_url: deployUrl("approve"),
        error: { message: "Cancelled: nothing was launched.", reason: "cancelled" },
        data: { launched: false, dry_run: false, plan },
        warnings,
      });
    }
  }

  // 7. Launch.
  if (!deps.launch) {
    return makeEnvelope({ code: EXIT_FAILURE, error: { message: "no launcher configured", reason: "no_launcher" }, data: { launched: false, dry_run: false, plan }, warnings });
  }
  try {
    const instance = await deps.launch(plan);
    return makeEnvelope({ code: EXIT_OK, data: { launched: true, dry_run: false, plan, instance }, warnings });
  } catch (err) {
    return makeEnvelope({ code: EXIT_FAILURE, error: { message: (err as Error).message, reason: "launch_failed" }, data: { launched: false, dry_run: false, plan }, warnings });
  }
}
