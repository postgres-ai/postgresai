/**
 * Shared machine tenant manager (#1378): the per-tenant files.
 *
 * Each tenant is one compose project (`pgai-t<uid>`) with two services, pgai-mon and
 * instance-jobs, on its own Docker network. Its config and token files live on the root
 * disk (survive a stop); its data directory lives on the local NVMe (lost on a stop, which
 * is fine: S3 holds everything committed).
 */
import * as yaml from "js-yaml";
import { compactGraceSeconds } from "./plan";
import { supabaseScrapeJob } from "../host-metrics";

export interface HostSettings {
  registry: string; // e.g. postgresai
  bucket: string;
  region: string;
  /** Base URL of the credentials endpoint as containers reach it, e.g. http://169.254.170.2 */
  credsUrl: string;
  /** Platform API base URL (PostgREST), as instance-jobs and the reporter call it. */
  apiBaseUrl: string;
  /** Root of tenants' config/token files (root disk). */
  configRoot: string;
  /** Root of tenants' data directories (local NVMe). */
  dataRoot: string;
  /** Development only: a non-AWS S3 endpoint (MinIO). */
  s3Endpoint?: string;
  /** Preview platforms behind Cloudflare Access. */
  cfAccessClientId?: string;
  cfAccessClientSecret?: string;
}

export interface TenantSpec {
  tenantId: string;
  uid: number; // 70000 + uid_number
  version: string;
  retentionDays: number;
  takeover: boolean;
  rds: { region: string; instance_id: string } | null;
  /** The customer's cluster name (labels reports and charts); the tenant id when absent. */
  cluster?: string | null;
  /**
   * Supabase Database Token Access (#1421): the secret pgai-mon and the tenant's instance-jobs
   * share for the token relay. Set: the relay is on and pgai-mon fetches its password from it.
   */
  dbTokenSecret?: string | null;
  /**
   * Supabase host metrics through the token relay (platform-all#1455): the project ref, when the
   * platform turned them on for this tenant. Needs dbTokenSecret (the relay holds the token).
   */
  supabaseHostMetricsRef?: string | null;
}

/** Host metrics are on when the platform asked for them and the token relay runs. */
export const hostMetricsOn = (t: TenantSpec) => !!(t.dbTokenSecret && t.supabaseHostMetricsRef && /^[a-z]{20}$/.test(t.supabaseHostMetricsRef));

/** The tenant's token relay, as its pgai-mon reaches it on the tenant network (instance-jobs). */
export const DB_TOKEN_URL = "http://instance-jobs:9188/supabase/db-token";

/** The cluster label: the customer's name made label-safe, else t-<tenant id prefix>. */
export const clusterLabel = (tenantId: string, name?: string | null) =>
  (name ?? "").replace(/[^A-Za-z0-9_.-]/g, "-").slice(0, 63) || `t-${tenantId.slice(0, 8)}`;

export const UID_BASE = 70000;

/**
 * One checkup report run (the VM box's postgres-reports.sh loop, once): the
 * pgai-mon read token and the box token are read from their files here, and
 * when REPORT_FIRST=1 it waits for initial settings/db_stats samples via
 * reporter.wait_ready (up to 5 min) and passes --use-current-time (the first
 * report's window ends now; later ones are hour-aligned). Doubled dollars
 * escape compose interpolation.
 */
export const REPORT_SCRIPT = [
  "cfg=/app/.pgwatch-config",
  'export PGAI_MON_TOKEN="$$(cat /run/pgai/mon-read.token)"',
  // the API token goes to the reporter in its environment, never in argv (ps shows argv to the whole host)
  'export PGAI_API_TOKEN="$$(sed -n "s/^api_key=//p" "$$cfg" | head -n 1)"',
  'project="$$(sed -n "s/^project_name=//p" "$$cfg" | head -n 1)"',
  'first=""; if [ "$${REPORT_FIRST:-0}" = 1 ]; then first=--use-current-time; python -m reporter.wait_ready "$$PGAI_MON_URL" /app/instances.yml 300 15 || true; fi',
  // it writes per-query files into the working directory: /tmp, the container's one writable place
  'cd /tmp',
  'exec python -m reporter.postgres_reports --mon-url "$$PGAI_MON_URL" --output /tmp/reports.json $$first --api-url "$$REPORTER_API_URL" --project-name "$$project"',
].join("; ");

export const projectName = (uid: number) => `pgai-t${uid}`;
export const configDir = (h: HostSettings, uid: number) => `${h.configRoot}/t${uid}`;
export const dataDir = (h: HostSettings, uid: number) => `${h.dataRoot}/t${uid}`;

/** pgai-mon's config for one tenant. */
export function pgaiMonConfig(h: HostSettings, t: TenantSpec): string {
  const cfg = {
    store_dir: `s3://${h.bucket}/tenants/${t.tenantId}`,
    store: {
      retention_days: t.retentionDays,
      texts_retention_days: t.retentionDays,
      compact_grace_s: compactGraceSeconds(t.tenantId),
      s3: { local_dir: "/var/lib/pgai-mon", takeover: t.takeover },
    },
    metrics_yml: "/etc/pgai-mon/metrics.yml",
    macros_sql: "/usr/share/pgai-mon/macros.sql",
    preset: "full",
    sources_file: "/etc/pgai-mon/instances.yml",
    restart_on_replaced_files: false,
    collector: { schedule_seed: t.tenantId },
    http: { listen: "0.0.0.0:8765", max_concurrent: 1, s3: { cache_gb: 0.5, mirror_mb: 256 } },
    // Host metrics from the tenant's own instance-jobs relay (platform-all#1455); the host_*
    // rules run only when something is scraped.
    ...(hostMetricsOn(t)
      ? { scrape: { jobs: [supabaseScrapeJob({ projectRef: t.supabaseHostMetricsRef!, cluster: clusterLabel(t.tenantId, t.cluster), nodeName: "primary" })] } }
      : {}),
  };
  return `# Generated by the tenant manager (#1378). Do not edit.\n${yaml.dump(cfg, { lineWidth: 200 })}`;
}

/**
 * A frozen tenant's reader: the same store, read-only (no collection, no
 * writes, no lease), at the tenant's own version, so the Console's queries
 * still answer while the tenant is frozen.
 */
export function pgaiMonReaderConfig(h: HostSettings, t: TenantSpec): string {
  const cfg = {
    store_dir: `s3://${h.bucket}/tenants/${t.tenantId}`,
    read_only: true,
    store: { retention_days: t.retentionDays, texts_retention_days: t.retentionDays },
    metrics_yml: "/etc/pgai-mon/metrics.yml",
    macros_sql: "/usr/share/pgai-mon/macros.sql",
    restart_on_replaced_files: false,
    http: { listen: "0.0.0.0:8765", max_concurrent: 1, s3: { cache_gb: 0.25, mirror_mb: 64 } },
  };
  return `# Generated by the tenant manager (#1378). Do not edit.\n${yaml.dump(cfg, { lineWidth: 200 })}`;
}

/** The compose file of one tenant. */
export function composeFile(h: HostSettings, t: TenantSpec): string {
  const cdir = configDir(h, t.uid);
  const user = `${t.uid}:${t.uid}`;
  const s3Env: Record<string, string> = {
    AWS_REGION: h.region,
    AWS_CONTAINER_CREDENTIALS_FULL_URI: `${h.credsUrl}/s3`,
    AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE: "/run/pgai/creds.token",
    AWS_EC2_METADATA_DISABLED: "true",
  };
  if (h.s3Endpoint) {
    s3Env.AWS_ENDPOINT = h.s3Endpoint;
    if (h.s3Endpoint.startsWith("http://")) s3Env.AWS_ALLOW_HTTP = "true";
  }
  const rdsEnv: Record<string, string> = t.rds
    ? {
        RDS_DB_INSTANCE_IDENTIFIER: t.rds.instance_id,
        PGAI_CLUSTER: clusterLabel(t.tenantId, t.cluster),
        PGAI_NODE_NAME: "primary",
        PGAI_MON_RDS_REGION: t.rds.region,
        PGAI_MON_RDS_CREDENTIALS_FULL_URI: `${h.credsUrl}/rds`,
        PGAI_MON_RDS_CREDENTIALS_TOKEN_FILE: "/run/pgai/creds.token",
      }
    : {};
  const common = {
    user,
    restart: "no",
    pids_limit: 256,
    cap_drop: ["ALL"],
    security_opt: ["no-new-privileges:true"],
    logging: { driver: "json-file", options: { "max-size": "10m", "max-file": "3" } },
    labels: { "ai.postgres.tenant": t.tenantId },
  };
  const cfEnv: Record<string, string> = h.cfAccessClientId
    ? { CF_ACCESS_CLIENT_ID: h.cfAccessClientId, CF_ACCESS_CLIENT_SECRET: h.cfAccessClientSecret ?? "" }
    : {};
  const doc = {
    name: projectName(t.uid),
    services: {
      "pgai-mon": {
        ...common,
        image: `${h.registry}/pgai-mon:${t.version}`,
        cpus: 1.0,
        mem_limit: "512m",
        stop_grace_period: "60s",
        environment: {
          HOME: "/var/lib/pgai-mon",
          PGAI_MON_TOKEN_FILE: "/run/pgai/mon.token",
          PGAI_MON_READ_TOKEN_FILE: "/run/pgai/mon-read.token",
          PGAI_MON_MIN_SSLMODE: "require",
          ...s3Env,
          ...rdsEnv,
          ...(t.dbTokenSecret ? { PGAI_SUPABASE_DB_TOKEN_SECRET: t.dbTokenSecret } : {}),
        },
        volumes: [
          `${dataDir(h, t.uid)}:/var/lib/pgai-mon`,
          `${cdir}/pgai-mon.yml:/etc/pgai-mon/pgai-mon.yml:ro`,
          `${cdir}/instances.yml:/etc/pgai-mon/instances.yml:ro`,
          `${cdir}/mon.token:/run/pgai/mon.token:ro`,
          `${cdir}/mon-read.token:/run/pgai/mon-read.token:ro`,
          `${cdir}/creds.token:/run/pgai/creds.token:ro`,
        ],
      },
      "instance-jobs": {
        ...common,
        image: `${h.registry}/instance-jobs:${t.version}`,
        cpus: 0.1,
        mem_limit: "256m",
        read_only: true,
        tmpfs: ["/tmp:noexec,nosuid,nodev,size=16m"],
        environment: {
          PGAI_MON_URL: "http://pgai-mon:8765",
          PGAI_MON_TOKEN_FILE: "/run/pgai/mon-read.token",
          ...cfEnv,
          ...(t.dbTokenSecret ? { PGAI_SUPABASE_DB_TOKEN: "true", PGAI_SUPABASE_DB_TOKEN_SECRET: t.dbTokenSecret } : {}),
          ...(hostMetricsOn(t) ? { PGAI_SUPABASE_HOST_METRICS: "true" } : {}),
        },
        volumes: [`${cdir}/pgwatch-config:/app/.pgwatch-config:ro`, `${cdir}/mon-read.token:/run/pgai/mon-read.token:ro`],
        depends_on: ["pgai-mon"],
      },
      // A frozen tenant's read-only store, under the name instance-jobs calls:
      // started (with instance-jobs) only while the Console has jobs for it.
      "pgai-mon-reader": {
        ...common,
        profiles: ["reader"],
        image: `${h.registry}/pgai-mon:${t.version}`,
        cpus: 0.5,
        mem_limit: "384m",
        read_only: true,
        // HOME is where DuckDB installs and loads its extensions (icu, ...): it must allow exec
        // (Docker mounts a tmpfs noexec unless told exec) and be owned by the tenant uid (otherwise
        // Docker creates /home/pgai as 0755 root:root and the tenant gets Permission denied creating
        // /home/pgai/.duckdb, #578), unlike /tmp (the writer's HOME is its data directory).
        tmpfs: [
          "/tmp:noexec,nosuid,nodev,size=128m",
          `/home/pgai:exec,nosuid,nodev,size=64m,uid=${t.uid},gid=${t.uid},mode=0700`,
        ],
        environment: {
          HOME: "/home/pgai",
          PGAI_MON_TOKEN_FILE: "/run/pgai/mon.token",
          PGAI_MON_READ_TOKEN_FILE: "/run/pgai/mon-read.token",
          ...s3Env,
        },
        volumes: [
          `${cdir}/reader.yml:/etc/pgai-mon/pgai-mon.yml:ro`,
          `${cdir}/mon.token:/run/pgai/mon.token:ro`,
          `${cdir}/mon-read.token:/run/pgai/mon-read.token:ro`,
          `${cdir}/creds.token:/run/pgai/creds.token:ro`,
        ],
        networks: { default: { aliases: ["pgai-mon"] } },
      },
      // The daily checkup report: run once by the tenant manager (compose run),
      // never started by up. Its tokens are read from the files at run time, so
      // neither is ever in this file or in the container's environment.
      "postgres-reports": {
        ...common,
        profiles: ["report"],
        image: `${h.registry}/reporter:${t.version}`,
        cpus: 1.0,
        mem_limit: "1536m",
        read_only: true,
        tmpfs: ["/tmp:noexec,nosuid,nodev,size=256m"],
        working_dir: "/app",
        environment: {
          HOME: "/tmp",
          // the reporter module lives in /app; the script runs from /tmp (writable)
          PYTHONPATH: "/app",
          PYTHONDONTWRITEBYTECODE: "1",
          PGAI_MON_URL: "http://pgai-mon:8765",
          REPORTER_SOURCES_PATH: "/app/instances.yml",
          REPORTER_API_URL: h.apiBaseUrl,
          // the reporter reads the database with the token from the same relay (#1421)
          ...(t.dbTokenSecret ? { PGAI_SUPABASE_DB_TOKEN_SECRET: t.dbTokenSecret } : {}),
          ...cfEnv,
        },
        volumes: [
          `${cdir}/pgwatch-config:/app/.pgwatch-config:ro`,
          `${cdir}/instances.yml:/app/instances.yml:ro`,
          `${cdir}/mon-read.token:/run/pgai/mon-read.token:ro`,
        ],
        entrypoint: ["sh", "-c", REPORT_SCRIPT],
      },
    },
    // IPv6 from the host's ULA pool with NAT66: Supabase direct hosts are IPv6-only (REV ansible !81)
    networks: { default: { name: projectName(t.uid), enable_ipv6: true } },
  };
  return `# Generated by the tenant manager (#1378). Do not edit.\n${yaml.dump(doc, { lineWidth: 200 })}`;
}

/**
 * instance-jobs' config: the tenant's own instance-scoped token, never an org token. With
 * Supabase Database Token Access (#1421) also the instance secret its token relay sends.
 */
export function pgwatchConfig(h: HostSettings, tenantId: string, boxToken: string, project: string, instanceSecret?: string | null): string {
  const secret = instanceSecret ? `instance_secret=${instanceSecret}\n` : "";
  return `api_key=${boxToken}\ninstance_id=${tenantId}\napi_base_url=${h.apiBaseUrl}\nproject_name=${project}\n${secret}`;
}

/** pgai-mon's sources file from the tenant's DB URLs (primary first). */
export function instancesYaml(tenantId: string, dbUrls: string[], clusterName?: string | null, passwordUrl?: string | null): string {
  const cluster = clusterLabel(tenantId, clusterName);
  const sources = dbUrls.map((url, i) => ({
    name: i === 0 ? cluster : `${cluster}-${i}`,
    conn_str: url,
    preset_metrics: "full",
    is_enabled: true,
    ...(passwordUrl ? { password_url: passwordUrl } : {}),
    group: "default",
    custom_tags: { env: "production", cluster, node_name: i === 0 ? "primary" : `replica-${i}` },
  }));
  return yaml.dump(sources, { lineWidth: 400 });
}
