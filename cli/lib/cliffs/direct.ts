/**
 * Direct-to-Postgres Cliffs & Walls collector (`npx pgai cliffs --db postgres://...`).
 *
 * Runs zero-setup instant structural & proximity assessment directly against any
 * PostgreSQL instance (PG14–PG19) using our embedded read-only SQL metrics.
 */

import { Client } from "pg";
import { getMetricSql } from "../metrics-loader";
import { buildClientConfig } from "../instances";
import {
  evaluateCliffsAndWalls,
  SHARE_UPDATE_EXCLUSIVE_CONFLICTS,
  type CliffsEvaluationInput,
  type Int4HeadroomEntry,
} from "./evaluator";
import { parsePgMajor } from "./catalog";
import type { CliffsReport, CloudPlatform } from "./types";

export interface DirectPgClientLike {
  connect(): Promise<void>;
  query(sql: string): Promise<{ rows?: unknown[] }>;
  end(): Promise<void>;
}

export interface DirectCliffsOptions {
  connectionString: string;
  platform?: CloudPlatform;
  storageLimitOverrideBytes?: number | null;
  statementTimeoutMs?: number;
  /** Optional pg.Client factory hook for deterministic unit tests. */
  createClient?: () => DirectPgClientLike;
}

function num(v: unknown): number | null {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function parseSettingBytes(setting: string | undefined, unit: string | undefined): number | undefined {
  if (!setting) return undefined;
  const n = Number(setting);
  if (!Number.isFinite(n)) return undefined;
  if (n < 0) return n; // Preserve PostgreSQL sentinel values like -1 (unlimited) without unit scaling
  switch (unit) {
    case "8kB":
      return n * 8192;
    case "kB":
      return n * 1024;
    case "MB":
      return n * 1024 * 1024;
    case "GB":
      return n * 1024 * 1024 * 1024;
    case "B":
    default:
      return n;
  }
}

function parseSettingMs(setting: string | undefined, unit: string | undefined): number | undefined {
  if (!setting) return undefined;
  const n = Number(setting);
  if (!Number.isFinite(n)) return undefined;
  switch (unit) {
    case "s":
      return n * 1000;
    case "min":
      return n * 60_000;
    case "ms":
    default:
      return n;
  }
}

function detectPlatform(
  connectionString: string,
  roles: string[],
  hasAuroraProc = false,
): CloudPlatform {
  const lower = connectionString.toLowerCase();
  if (hasAuroraProc) return "aws_aurora";
  if (lower.includes(".rds.amazonaws.com") || roles.includes("rdsadmin")) {
    if (lower.includes(".cluster-") || lower.includes(".cluster-ro-")) return "aws_aurora";
    return "aws_rds";
  }
  if (lower.includes("supabase.co") || lower.includes("supabase.com") || roles.includes("supabase_admin")) {
    return "supabase";
  }
  if (roles.includes("cloudsqladmin")) return "gcp_cloudsql";
  if (lower.includes(".postgres.database.azure.com") || roles.includes("azure_pg_admin")) {
    return "azure_flex";
  }
  return "self_hosted";
}

const clientTxQueues = new WeakMap<Client, Promise<void>>();

// Serialize transaction blocks per pg.Client so concurrent Promise.all callers
// never interleave BEGIN / SET LOCAL / COMMIT on the same connection.
async function withClientTxLock<T>(client: Client, fn: () => Promise<T>): Promise<T> {
  const prev = clientTxQueues.get(client) ?? Promise.resolve();
  let release!: () => void;
  const next = new Promise<void>((resolve) => {
    release = resolve;
  });
  clientTxQueues.set(client, prev.then(() => next));
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

// Execute each query inside a transaction-scoped read-only block with SET LOCAL
// so session state never leaks across transaction-mode poolers (PgBouncer / Supabase / PgCat).
async function safeQuery(
  client: Client,
  sql: string,
  opts: { lockTimeout?: boolean; statementTimeoutMs?: number } = { lockTimeout: true },
): Promise<Record<string, unknown>[] | null> {
  return withClientTxLock(client, async () => {
    try {
      const rawTimeout = opts.statementTimeoutMs;
      const stmtMs = Number.isFinite(rawTimeout)
        ? Math.max(1_000, Math.min(120_000, Math.round(rawTimeout!)))
        : 15_000;
      await client.query("begin read only");
      await client.query(
        (opts.lockTimeout ?? true)
          ? `set local search_path = pg_catalog; set local statement_timeout = '${stmtMs}ms'; set local lock_timeout = '500ms'`
          : `set local search_path = pg_catalog; set local statement_timeout = '${stmtMs}ms'`,
      );
      const res = await client.query(sql);
      await client.query("commit");
      return (res.rows as Record<string, unknown>[]) ?? [];
    } catch {
      await client.query("rollback").catch(() => {});
      return null;
    }
  });
}

async function runEmbeddedMetric(
  client: Client,
  metricName: string,
  pgMajor: number,
  statementTimeoutMs?: number,
): Promise<Record<string, unknown>[] | null> {
  try {
    const sql = getMetricSql(metricName, pgMajor);
    if (!sql) return null;
    return await safeQuery(client, sql, { lockTimeout: true, statementTimeoutMs });
  } catch {
    return null;
  }
}

/**
 * Connect directly to Postgres, collect all Cliffs & Walls metrics read-only,
 * and return the canonical CliffsReport.
 */
export async function collectDirectCliffsReport(
  opts: DirectCliffsOptions,
): Promise<CliffsReport> {
  const statementTimeoutMs = opts.statementTimeoutMs ?? 15_000;
  // Do NOT pass statement_timeout as a startup parameter — PgBouncer, Supabase
  // pooler, and RDS Proxy reject startup options. Applied via SET LOCAL instead.
  const client = (opts.createClient
    ? opts.createClient()
    : new Client(buildClientConfig(opts.connectionString, {
        connectionTimeoutMillis: 15_000,
      }))) as Client;

  await client.connect();
  try {
    // Each query runs in its own BEGIN READ ONLY + SET LOCAL transaction (pooler-safe).
    const verRows = (await safeQuery(
      client,
      "select current_setting('server_version') as server_version, current_setting('server_version_num')::int as server_version_num, current_database() as db",
      { lockTimeout: false, statementTimeoutMs },
    )) ?? [];
    const pgVersion = String(verRows[0]?.server_version ?? "16.0");
    const pgMajor = parsePgMajor(verRows[0]?.server_version_num as number | string | undefined ?? pgVersion);
    const database = String(verRows[0]?.db ?? "");

    // Detect platform from roles + Aurora catalog functions (works behind custom DNS / PgBouncer)
    const [roleRows, auroraRows] = await Promise.all([
      safeQuery(
        client,
        "select rolname from pg_roles where rolname in ('rdsadmin', 'cloudsqladmin', 'supabase_admin', 'azure_pg_admin')",
        { lockTimeout: false, statementTimeoutMs },
      ),
      safeQuery(
        client,
        "select 1 as is_aurora from pg_proc where proname in ('aurora_version', 'aurora_stat_file') limit 1",
        { lockTimeout: false, statementTimeoutMs },
      ),
    ]);
    const roles = (roleRows ?? []).map((r) => String(r.rolname));
    const hasAuroraProc = (auroraRows ?? []).length > 0;
    const platform = opts.platform ?? detectPlatform(opts.connectionString, roles, hasAuroraProc);

    const q = (sql: string, lockTimeout = true) =>
      safeQuery(client, sql, { lockTimeout, statementTimeoutMs });
    const runMetric = (metricName: string) =>
      runEmbeddedMetric(client, metricName, pgMajor, statementTimeoutMs);

    // Read server settings without SET LOCAL lock_timeout so C11 sees the real server lock_timeout
    const settingRows = (await q(
      `select name, setting, unit from pg_settings where name in (
        'max_connections', 'reserved_connections', 'superuser_reserved_connections',
        'max_locks_per_transaction', 'max_prepared_transactions',
        'shared_buffers', 'work_mem',
        'autovacuum_freeze_max_age', 'autovacuum_multixact_freeze_max_age',
        'vacuum_failsafe_age', 'vacuum_multixact_failsafe_age',
        'lock_timeout', 'deadlock_timeout', 'max_slot_wal_keep_size',
        'autovacuum_max_workers'
      )`,
      false,
    )) ?? [];
    const settingMap = new Map<string, { setting: string; unit?: string }>();
    for (const r of settingRows) {
      settingMap.set(String(r.name), {
        setting: String(r.setting ?? ""),
        unit: r.unit ? String(r.unit) : undefined,
      });
    }
    const getSetNum = (name: string) => num(settingMap.get(name)?.setting);
    const getSetBytes = (name: string) =>
      parseSettingBytes(settingMap.get(name)?.setting, settingMap.get(name)?.unit);
    const getSetMs = (name: string) =>
      parseSettingMs(settingMap.get(name)?.setting, settingMap.get(name)?.unit);

    // Run embedded metrics (serialized per-client inside BEGIN READ ONLY transactions)
    const [
      dbSizeRows,
      wrapRows,
      mxSizeRows,
      int4Rows,
      fpRows,
      subtransRows,
      notifyRows,
      schemaRows,
      invalidIdxRows,
      unusedIdxRows,
      redundantIdxRows,
      tableBloatRows,
      btreeBloatRows,
      slruRows,
      walSizeRows,
      slotRows,
      avWorkerRows,
      avBlockedRows,
      avQueueRows,
      vacProgRows,
      lockWaitsRows,
      actRows,
      replRows,
      relSizeRows,
      topOffendersRows,
    ] = await Promise.all([
      q("select sum(pg_database_size(oid))::float8 as total_bytes from pg_database where has_database_privilege(oid, 'CONNECT')"),
      runMetric("pg_database_wraparound"),
      runMetric("multixact_size"),
      runMetric("pg_int4_headroom"),
      runMetric("pg_fastpath_pressure"),
      pgMajor >= 16 ? runMetric("pg_subtrans_overflow") : Promise.resolve([]),
      runMetric("pg_notify_queue"),
      runMetric("pg_schema_limits"),
      runMetric("pg_invalid_indexes"),
      runMetric("unused_indexes"),
      runMetric("redundant_indexes"),
      runMetric("pg_table_bloat"),
      runMetric("pg_btree_bloat"),
      runMetric("pg_stat_slru"),
      runMetric("pg_wal_size"),
      runMetric("replication_slots"),
      runMetric("pg_autovacuum_worker_snapshot"),
      runMetric("pg_autovacuum_blocked"),
      runMetric("pg_autovacuum_queue"),
      runMetric("pg_vacuum_progress"),
      runMetric("lock_waits"),
      q(
        `select
          count(*) filter (where backend_type = 'client backend')::int as total_conn,
          count(*) filter (where backend_type = 'client backend' and state = 'active')::int as active_conn,
          count(*) filter (where backend_type = 'client backend' and state = 'idle in transaction')::int as idle_in_tx,
          coalesce(max(extract(epoch from (now() - xact_start))) filter (where xact_start is not null and backend_type = 'client backend'), 0)::float8 as longest_tx_s,
          count(*) filter (where wait_event = 'LockManager')::int as w_lockmanager,
          count(*) filter (where wait_event in ('SubtransSLRU', 'SubtransControlLock', 'SubtransBuffer'))::int as w_subtrans,
          count(*) filter (where wait_event in ('SInvalRead', 'SInvalWrite'))::int as w_sinval,
          count(*) filter (where wait_event like 'MultiXact%')::int as w_multixact,
          count(*) filter (where wait_event in ('NotifyQueue', 'NotifyQueueTail', 'NotifySLRU'))::int as w_notify,
          count(*) filter (where wait_event_type = 'LWLock' and wait_event in ('WALInsert', 'WALWrite', 'WALBufMapping'))::int as w_wal_insert,
          count(*) filter (where wait_event_type = 'Lock' and wait_event = 'relation')::int as w_lock_rel,
          count(*) filter (where wait_event in ('OidGen', 'OidGenLock'))::int as w_oid_gen
        from pg_stat_activity`,
      ),
      q(
        `select
          coalesce(max(pg_wal_lsn_diff(
            case when pg_is_in_recovery() then pg_last_wal_receive_lsn() else pg_current_wal_lsn() end,
            replay_lsn
          )), 0)::float8 as max_lag_bytes,
          coalesce(max(extract(epoch from replay_lag)), 0)::float8 as max_lag_s,
          count(*)::int as replica_count
        from pg_stat_replication`,
      ),
      q(
        `with top_rel as materialized (
          select c.oid, n.nspname || '.' || c.relname as name
          from pg_class c join pg_namespace n on n.oid = c.relnamespace
          where c.relkind in ('r','m')
            and c.relpersistence <> 't'
            and n.nspname !~ '^pg_(catalog|toast|temp_)'
            and n.nspname <> 'information_schema'
            and not exists (select 1 from pg_locks l where l.relation = c.oid and l.mode = 'AccessExclusiveLock')
          order by c.relpages desc limit 1
        ),
        top_uuid as materialized (
          select i.indexrelid, tn.nspname || '.' || ic.relname as name
          from pg_index i
          join pg_class ic on ic.oid = i.indexrelid and ic.relpersistence <> 't'
          join pg_am am on am.oid = ic.relam and am.amname = 'btree'
          join pg_class tc on tc.oid = i.indrelid and tc.relpersistence <> 't'
          join pg_namespace tn on tn.oid = tc.relnamespace
          join pg_attribute a on a.attrelid = i.indrelid and a.attnum = i.indkey[0]
          where i.indisvalid
            and i.indkey[0] > 0
            and tn.nspname !~ '^pg_(catalog|toast|temp_)'
            and tn.nspname <> 'information_schema'
            and a.atttypid = 'uuid'::regtype
            and not exists (select 1 from pg_locks l where l.relation = i.indexrelid and l.mode = 'AccessExclusiveLock')
          order by ic.relpages desc limit 1
        )
        select
          (select json_build_object('name', name, 'bytes', pg_relation_size(oid)::int8) from top_rel) as largest_rel,
          (select json_build_object('name', name, 'bytes', pg_relation_size(indexrelid)::int8) from top_uuid) as largest_uuid_idx`,
      ),
      // Top named offenders for surgical inspect/remediation output
      q(
        `select
          (select coalesce(json_agg(t), '[]'::json) from (
            select n.nspname || '.' || c.relname as table, count(*)::int as indexes
            from pg_index i
            join pg_class c on c.oid = i.indrelid and c.relpersistence <> 't'
            join pg_namespace n on n.oid = c.relnamespace
            where n.nspname !~ '^pg_(catalog|toast|temp_)' and n.nspname <> 'information_schema'
            group by 1 order by 2 desc limit 5
          ) t) as top_indexed_tables,
          (select coalesce(json_agg(t), '[]'::json) from (
            select tn.nspname || '.' || ic.relname as index_name, tn.nspname || '.' || tc.relname as table, pg_relation_size(i.indexrelid)::int8 as bytes
            from (
              select i.indexrelid, i.indrelid, ic.relname, ic.relpages
              from pg_index i
              join pg_class ic on ic.oid = i.indexrelid and ic.relpersistence <> 't'
              join pg_am am on am.oid = ic.relam and am.amname = 'btree'
              join pg_class tc on tc.oid = i.indrelid and tc.relpersistence <> 't'
              join pg_namespace tn on tn.oid = tc.relnamespace
              join pg_attribute a on a.attrelid = i.indrelid and a.attnum = i.indkey[0]
              where i.indisvalid
                and i.indkey[0] > 0
                and tn.nspname !~ '^pg_(catalog|toast|temp_)'
                and tn.nspname <> 'information_schema'
                and a.atttypid = 'uuid'::regtype
                and not exists (select 1 from pg_locks l where l.relation = i.indexrelid and l.mode = 'AccessExclusiveLock')
              order by ic.relpages desc
              limit 25
            ) i
            join pg_class ic on ic.oid = i.indexrelid
            join pg_class tc on tc.oid = i.indrelid
            join pg_namespace tn on tn.oid = tc.relnamespace
            order by 3 desc limit 5
          ) t) as top_uuid_indexes,
          (select coalesce(json_agg(t), '[]'::json) from (
            select n.nspname || '.' || c.relname as table,
                   max(a.attnum)::int as max_attnum,
                   count(*) filter (where a.attisdropped)::int as dropped_cols
            from pg_attribute a
            join pg_class c on c.oid = a.attrelid and c.relkind in ('r','m') and c.relpersistence <> 't'
            join pg_namespace n on n.oid = c.relnamespace
            where a.attnum > 0 and n.nspname !~ '^pg_(catalog|toast|temp_)' and n.nspname <> 'information_schema'
            group by 1 order by 2 desc limit 5
          ) t) as top_wide_tables,
          (select coalesce(json_agg(t), '[]'::json) from (
            select n.nspname || '.' || c.relname as table, pg_total_relation_size(c.oid)::int8 as total_bytes
            from (
              select c.oid, c.relname, c.relnamespace
              from pg_class c join pg_namespace n on n.oid = c.relnamespace
              where c.relkind in ('r','m')
                and c.relpersistence <> 't'
                and n.nspname !~ '^pg_(catalog|toast|temp_)'
                and n.nspname <> 'information_schema'
                and not exists (select 1 from pg_locks l where l.relation = c.oid and l.mode = 'AccessExclusiveLock')
              order by c.relpages desc
              limit 25
            ) c
            join pg_namespace n on n.oid = c.relnamespace
            order by 2 desc limit 5
          ) t) as top_largest_tables`,
      ),
    ]);

    // Parse largest rel / idx (JSON object avoids delimiter collisions on relation names)
    const parseTaggedSize = (raw: unknown): { name: string | null; bytes: number | null } => {
      if (!raw || typeof raw !== "object") return { name: null, bytes: null };
      const obj = raw as { name?: unknown; bytes?: unknown };
      return {
        name: typeof obj.name === "string" && obj.name ? obj.name : null,
        bytes: num(obj.bytes),
      };
    };
    const largestRel = parseTaggedSize(relSizeRows?.[0]?.largest_rel);
    const largestUuidIdx = parseTaggedSize(relSizeRows?.[0]?.largest_uuid_idx);

    // Parse wraparound
    let maxXidAge: number | null = null;
    let maxXidDb: string | null = null;
    let maxMxidAge: number | null = null;
    for (const r of wrapRows ?? []) {
      const xa = num(r.age_datfrozenxid);
      if (xa !== null && (maxXidAge === null || xa > maxXidAge)) {
        maxXidAge = xa;
        maxXidDb = String(r.tag_datname ?? r.datname ?? "");
      }
      const ma = num(r.age_datminmxid);
      if (ma !== null && (maxMxidAge === null || ma > maxMxidAge)) {
        maxMxidAge = ma;
      }
    }

    // Parse int4 headroom (undefined on query failure so W3 reports unknown, not safe)
    const topInt4: Int4HeadroomEntry[] | undefined =
      int4Rows === null
        ? undefined
        : int4Rows.map((r) => ({
            schema: String(r.tag_schema ?? ""),
            sequence: String(r.tag_sequence ?? ""),
            table: String(r.tag_table ?? ""),
            column: String(r.tag_column ?? ""),
            col_type: String(r.tag_col_type ?? ""),
            last_value: num(r.last_value) ?? 0,
            max_value: num(r.max_value) ?? 2_147_483_647,
            used_pct: num(r.used_pct) ?? 0,
          }));

    // Parse SLRU hit ratios (require >= 1,000 total reads so cold-start dev instances don't false-positive)
    const slruHit = (nameNeedle: string): number | null => {
      if (slruRows === null) return null;
      let hits = 0;
      let reads = 0;
      let found = false;
      for (const r of slruRows) {
        const n = String(r.tag_name ?? r.name ?? "").toLowerCase();
        if (n.includes(nameNeedle)) {
          found = true;
          hits += num(r.blks_hit) ?? 0;
          reads += num(r.blks_read) ?? 0;
        }
      }
      if (!found) return null;
      if (reads < 1000) return 100;
      const total = hits + reads;
      return total > 0 ? (100 * hits) / total : 100;
    };

    const sumBytes = (rows: Record<string, unknown>[] | null, keys: string[]): number | null => {
      if (rows === null) return null;
      if (rows.length === 0) return 0;
      let total = 0;
      for (const r of rows) {
        for (const k of keys) {
          const v = num(r[k]);
          if (v !== null) {
            total += v;
            break;
          }
        }
      }
      return total;
    };

    const act = actRows?.[0] ?? {};
    const fp = fpRows?.[0] ?? {};
    const subx = subtransRows?.[0] ?? {};
    const notif = notifyRows?.[0] ?? {};
    const sch = schemaRows?.[0] ?? {};
    const mx = mxSizeRows?.[0] ?? {};
    const repl = replRows?.[0] ?? {};
    const avw = avWorkerRows?.[0] ?? {};

    const inactiveSlots = slotRows === null ? null : slotRows.filter((r) => num(r.non_active_int) === 1).length;
    const maxSlotLag = slotRows === null ? null : slotRows.reduce((m, r) => Math.max(m, num(r.restart_lsn_lag_b) ?? 0), 0);
    const hasReplicas = (num(repl.replica_count) ?? 0) > 0;

    // C10 blocked autovacuum workers (dedup by worker_pid) & max wait seconds
    let avBlockedCount: number | null = null;
    let avBlockedMaxWaitSec: number | null = null;
    if (avBlockedRows !== null) {
      const byPid = new Map<string, number>();
      for (const r of avBlockedRows) {
        const waitSec = num(r.wait_seconds) ?? 0;
        const pid = String(r.tag_worker_pid ?? r.worker_pid ?? "").trim() || `__row_${byPid.size}`;
        const prev = byPid.get(pid);
        if (prev === undefined || waitSec > prev) byPid.set(pid, waitSec);
      }
      avBlockedCount = byPid.size;
      avBlockedMaxWaitSec = byPid.size > 0 ? Math.max(...byPid.values()) : 0;
    }

    // C10 autovacuum overdue factor filtered to tables with n_dead_tup >= 50,000
    let avMaxOverdueFactor: number | null = null;
    if (avQueueRows !== null) {
      for (const r of avQueueRows) {
        const dead = num(r.n_dead_tup);
        const factor = num(r.autovacuum_overdue_factor);
        if (dead !== null && dead >= 50_000 && factor !== null) {
          avMaxOverdueFactor = avMaxOverdueFactor === null ? factor : Math.max(avMaxOverdueFactor, factor);
        }
      }
    }

    // C10 active aggressive autovacuum runtime (hours)
    let aggrActiveHours: number | null = null;
    if (vacProgRows !== null) {
      const nowSec = Date.now() / 1000;
      for (const r of vacProgRows) {
        if (String(r.tag_vacuum_mode ?? "") !== "aggressive_autovacuum") continue;
        const qStart = num(r.query_start);
        if (qStart === null) continue;
        const hrs = Math.max(0, (nowSec - qStart) / 3600);
        aggrActiveHours = aggrActiveHours === null ? hrs : Math.max(aggrActiveHours, hrs);
      }
    }

    // C11 active DDL/REINDEX waits blocked behind autovacuum ShareUpdateExclusiveLock (usename is NULL/empty)
    let ddlBlockedActiveMs: number | null = null;
    let ddlBlockedActiveMode: string | null = null;
    if (lockWaitsRows !== null) {
      let bestMs = -1;
      let bestMode: string | null = null;
      for (const r of lockWaitsRows) {
        const blockerMode = String(r.blocker_mode ?? "");
        const blockerUser = String(r.tag_blocker_user ?? r.blocker_user ?? "").trim();
        const blockedMode = String(r.blocked_mode ?? "");
        const blockedMs = num(r.blocked_ms);
        if (
          blockerMode !== "ShareUpdateExclusiveLock" ||
          blockerUser !== "" ||
          !SHARE_UPDATE_EXCLUSIVE_CONFLICTS.has(blockedMode) ||
          blockedMs === null
        ) {
          continue;
        }
        if (blockedMs > bestMs) {
          bestMs = blockedMs;
          bestMode = blockedMode;
        }
      }
      if (bestMs >= 0) {
        ddlBlockedActiveMs = bestMs;
        ddlBlockedActiveMode = bestMode;
      } else {
        ddlBlockedActiveMs = 0;
      }
    }

    // Exclude active concurrent builds (build_in_progress=true) and '$other$' tail sentinel
    const realInvalidIdxRows =
      invalidIdxRows === null
        ? null
        : invalidIdxRows.filter((r) => {
            const schema = String(r.tag_schema_name ?? r.schemaname ?? "").trim();
            const idx = String(r.tag_index_name ?? r.indexname ?? "").trim();
            const building = r.build_in_progress === true || r.build_in_progress === "true" || r.build_in_progress === "t";
            return !building && schema !== "$other$" && idx !== "$other$";
          });

    const evalInput: CliffsEvaluationInput = {
      source: "direct_postgres",
      database,
      pg_version: pgVersion,
      platform,
      storage_limit_override_bytes: opts.storageLimitOverrideBytes,
      settings: {
        max_connections: getSetNum("max_connections") ?? undefined,
        reserved_connections: getSetNum("reserved_connections") ?? undefined,
        superuser_reserved_connections: getSetNum("superuser_reserved_connections") ?? undefined,
        max_locks_per_transaction: getSetNum("max_locks_per_transaction") ?? undefined,
        max_prepared_transactions: getSetNum("max_prepared_transactions") ?? undefined,
        shared_buffers_bytes: getSetBytes("shared_buffers"),
        work_mem_bytes: getSetBytes("work_mem"),
        autovacuum_freeze_max_age: getSetNum("autovacuum_freeze_max_age") ?? undefined,
        autovacuum_multixact_freeze_max_age: getSetNum("autovacuum_multixact_freeze_max_age") ?? undefined,
        vacuum_failsafe_age: getSetNum("vacuum_failsafe_age") ?? undefined,
        vacuum_multixact_failsafe_age: getSetNum("vacuum_multixact_failsafe_age") ?? undefined,
        lock_timeout_ms: getSetMs("lock_timeout"),
        deadlock_timeout_ms: getSetMs("deadlock_timeout"),
        max_slot_wal_keep_size_bytes: getSetBytes("max_slot_wal_keep_size"),
      },
      snapshots: {
        total_db_bytes: num(dbSizeRows?.[0]?.total_bytes),
        table_bloat_bytes: sumBytes(tableBloatRows, ["extra_size", "bloat_size", "bloat_bytes"]),
        index_bloat_bytes: sumBytes(btreeBloatRows, ["extra_size", "bloat_size", "bloat_bytes"]),
        unused_indexes_bytes: sumBytes(unusedIdxRows, ["index_size_bytes", "size_bytes", "pg_relation_size"]),
        redundant_indexes_bytes: sumBytes(redundantIdxRows, ["index_size_bytes", "size_bytes", "redundant_size_bytes"]),
        invalid_indexes_count: realInvalidIdxRows === null ? null : realInvalidIdxRows.length,
        invalid_indexes_bytes: sumBytes(realInvalidIdxRows, ["index_size_bytes", "size_bytes"]),

        largest_relation_bytes: largestRel.bytes,
        largest_relation_name: largestRel.name,
        uuid_index_count: num(sch.uuid_index_count),
        largest_uuid_index_bytes: largestUuidIdx.bytes ?? num(sch.largest_uuid_index_bytes),
        largest_uuid_index_name: largestUuidIdx.name,

        top_int4_headroom: topInt4,

        max_xid_age: maxXidAge,
        max_xid_db: maxXidDb,
        max_mxid_age: maxMxidAge,
        multixact_members_bytes: num(mx.members_bytes),
        multixact_offsets_bytes: num(mx.offsets_bytes),

        total_connections: num(act.total_conn),
        active_connections: num(act.active_conn),
        idle_in_tx_connections: num(act.idle_in_tx),
        longest_tx_seconds: num(act.longest_tx_s),

        total_locks: num(fp.total_locks),
        non_fastpath_rel_locks: num(fp.non_fastpath_rel_locks),
        max_indexes_per_table: num(fp.max_indexes_per_table),
        tables_gte_14_indexes: num(fp.tables_gte_14_indexes),
        tables_gte_50_indexes: num(fp.tables_gte_50_indexes),
        max_partitions_per_table: num(fp.max_partitions_per_table),

        pg_wal_bytes: num(walSizeRows?.[0]?.bytes),
        inactive_replication_slots: inactiveSlots,
        max_slot_wal_lag_bytes: maxSlotLag,

        max_table_attnum: num(sch.max_table_attnum),
        tables_gte_800_cols: num(sch.tables_gte_800_cols),
        catalog_dead_tuples: num(sch.catalog_dead_tuples),
        max_toast_size_bytes: num(sch.max_toast_size_bytes),
        max_toast_reltuples: num(sch.max_toast_reltuples),
        tables_gte_500gib: num(sch.tables_gte_500gib),

        wait_lockmanager_aas: num(act.w_lockmanager),
        wait_subtrans_aas: num(act.w_subtrans),
        wait_sinval_aas: num(act.w_sinval),
        wait_multixact_slru_aas: num(act.w_multixact),
        wait_notify_aas: num(act.w_notify),
        wait_wal_insert_aas: num(act.w_wal_insert),
        wait_lock_relation_aas: num(act.w_lock_rel),
        wait_oid_gen_aas: num(act.w_oid_gen),

        subtrans_overflowed_backends: num(subx.overflowed_backends),
        subtrans_max_count: num(subx.max_subxact_count),
        subtrans_slru_hit_ratio: slruHit("subtrans"),
        multixact_slru_hit_ratio: slruHit("multixact"),

        notify_queue_usage_ratio: num(notif.queue_usage_ratio),
        notify_waiters: num(notif.notify_waiters),

        max_replay_lag_bytes: hasReplicas ? num(repl.max_lag_bytes) : null,
        max_replay_lag_seconds: hasReplicas ? num(repl.max_lag_s) : null,

        autovacuum_active_workers: num(avw.active_workers),
        autovacuum_max_workers: num(avw.max_workers) ?? getSetNum("autovacuum_max_workers"),
        autovacuum_blocked_count: avBlockedCount,
        autovacuum_blocked_max_wait_sec: avBlockedMaxWaitSec,
        autovacuum_max_overdue_factor: avMaxOverdueFactor,
        aggressive_autovacuum_active_hours: aggrActiveHours,
        autovacuum_ddl_blocked_active_ms: ddlBlockedActiveMs,
        autovacuum_ddl_blocked_active_mode: ddlBlockedActiveMode,
      },
    };

    const report = evaluateCliffsAndWalls(evalInput);

    // Attach surgical named offender lists to item evidence
    const off = topOffendersRows?.[0] ?? {};
    for (const item of report.items) {
      if (item.id === "C1_lockmanager_fastpath" && off.top_indexed_tables) {
        item.evidence.top_indexed_tables = off.top_indexed_tables;
      } else if (item.id === "C4_uuidv4_ram_cliff" && off.top_uuid_indexes) {
        item.evidence.top_uuid_indexes = off.top_uuid_indexes;
      } else if (item.id === "W10_schema_columns_toast" && off.top_wide_tables) {
        item.evidence.top_wide_tables = off.top_wide_tables;
      } else if ((item.id === "W2_table_size_32tb" || item.id === "C9_replica_apply_saturation") && off.top_largest_tables) {
        item.evidence.top_largest_tables = off.top_largest_tables;
      } else if (item.id === "C14_invalid_indexes_hot" && realInvalidIdxRows && realInvalidIdxRows.length > 0) {
        const qIdent = (id: string) => `"${id.replace(/"/g, '""')}"`;
        item.evidence.invalid_indexes = realInvalidIdxRows
          .slice(0, 10)
          .map((r) => {
            const schema = String(r.tag_schema_name ?? r.schemaname ?? "").trim();
            const index = String(r.tag_index_name ?? r.indexname ?? "").trim();
            if (!schema || !index || schema === "$other$" || index === "$other$") return null;
            return {
              schema,
              index,
              drop_sql: `DROP INDEX CONCURRENTLY IF EXISTS ${qIdent(schema)}.${qIdent(index)};`,
            };
          })
          .filter((x): x is { schema: string; index: string; drop_sql: string } => x !== null);
      }
    }

    return report;
  } finally {
    await client.end().catch(() => {});
  }
}
