/**
 * Version-aware PostgreSQL Walls & Performance Cliffs catalog (PG14–PG19)
 * and upgrade simulator.
 */

import type {
  CliffAssessmentItem,
  CloudPlatform,
  ItemCategory,
  PredictabilityClass,
  UpgradeSimulationDiff,
  UpgradeSimulationReport,
  VersionInsight,
  WallOrCliffKind,
} from "./types";

export const GIB = 1024 ** 3;
export const TIB = 1024 ** 4;
export const INT4_MAX = 2_147_483_647;
export const XID_STOP_LIMIT = 2_144_483_647;
export const RELATION_MAX_BYTES = 32 * TIB; // 8 KiB * (2^32 - 2)
export const MULTIXACT_MEMBERS_MAX_BYTES = 20 * GIB; // ~2^32 members * 5 bytes
export const SUBTRANS_CACHE_LIMIT = 64; // PGPROC_MAX_CACHED_SUBXIDS
export const SINVAL_MAX_MESSAGES = 4_096;
export const MAX_COLUMNS_PER_TABLE = 1_600;
export const TOAST_OID_MAX = 4_294_967_295; // 2^32 - 1 chunk_id OIDs per table

export interface CatalogMeta {
  id: string;
  title: string;
  kind: WallOrCliffKind;
  category: ItemCategory;
  predictability_class: PredictabilityClass;
  unit: string;
  buildVersionInsight: (pgMajor: number, maxLocksPerTx?: number) => VersionInsight;
}

/**
 * Fast-path relation lock slots per backend:
 *   - PG14–17: hardcoded 16 slots
 *   - PG18+: dynamic OID-hashed groups: 16 * (nextpow2(max_locks_per_transaction) / 16)
 *            (default 64 slots at max_locks_per_transaction = 64)
 */
export function getFastPathSlots(pgMajor: number, maxLocksPerTx = 64): number {
  if (pgMajor < 18) return 16;
  const clamped = Math.max(16, Math.min(16_384, maxLocksPerTx));
  let pow2 = 16;
  while (pow2 < clamped) pow2 *= 2;
  return pow2;
}

/**
 * XID warning threshold remaining before forced read-only shutdown:
 *   - PG14–18: 40M remaining
 *   - PG19+: raised to 100M remaining
 */
export function getXidWarnRemaining(pgMajor: number): number {
  return pgMajor >= 19 ? 100_000_000 : 40_000_000;
}

/**
 * Parse major and optional minor version from strings like "17.5", "16.9", or numeric server_version_num.
 */
function parsePgMajorMinor(versionStr: string | number | null | undefined): { major: number; minor: number | null } {
  if (typeof versionStr === "number" && Number.isFinite(versionStr)) {
    if (versionStr >= 100_000) {
      return { major: Math.floor(versionStr / 10_000), minor: versionStr % 100 };
    }
    return { major: Math.floor(versionStr), minor: null };
  }
  const s = String(versionStr ?? "").trim();
  const match = s.match(/(\d+)(?:\.(\d+))?/);
  if (!match) return { major: 16, minor: null };
  const major = Number(match[1]);
  if (major >= 100_000) {
    return { major: Math.floor(major / 10_000), minor: major % 100 };
  }
  const minor = match[2] !== undefined ? Number(match[2]) : null;
  return { major, minor };
}

/**
 * Cloud / managed Postgres hard storage ceilings (bytes).
 * Returns null for self_hosted unless host disk size is supplied.
 */
export function getPlatformStorageLimitBytes(
  platform: CloudPlatform,
  hostDiskSizeBytes?: number | null,
  pgVersion?: string | number | null,
): { limitBytes: number | null; label: string } {
  switch (platform) {
    case "aws_rds":
      return { limitBytes: 64 * TIB, label: "AWS RDS 64 TiB EBS storage ceiling" };
    case "aws_aurora": {
      const { major, minor } = parsePgMajorMinor(pgVersion);
      const supports256 =
        pgVersion !== undefined &&
        pgVersion !== null &&
        (major >= 18 ||
          (major === 17 && minor !== null && minor >= 5) ||
          (major === 16 && minor !== null && minor >= 9) ||
          (major === 15 && minor !== null && minor >= 13));
      return supports256
        ? { limitBytes: 256 * TIB, label: "Amazon Aurora 256 TiB storage ceiling" }
        : { limitBytes: 128 * TIB, label: "Amazon Aurora 128 TiB storage ceiling" };
    }
    case "gcp_cloudsql":
      return { limitBytes: 64 * TIB, label: "Google Cloud SQL 64 TiB storage ceiling" };
    case "supabase":
      return { limitBytes: 64 * TIB, label: "Supabase 64 TiB disk ceiling (gp3; 60 TiB on io2)" };
    case "azure_flex":
      return { limitBytes: 32 * TIB, label: "Azure Flexible Server 32 TiB (64 TiB on SSD v2) ceiling" };
    case "self_hosted":
    default:
      return {
        limitBytes: hostDiskSizeBytes && hostDiskSizeBytes > 0 ? hostDiskSizeBytes : null,
        label: hostDiskSizeBytes ? "Host filesystem capacity" : "Host disk capacity (unknown)",
      };
  }
}

export function parsePgMajor(versionStr: string | number | null | undefined): number {
  if (typeof versionStr === "number" && Number.isFinite(versionStr)) {
    if (versionStr >= 100_000) return Math.floor(versionStr / 10_000);
    return Math.floor(versionStr);
  }
  const s = String(versionStr ?? "").trim();
  const numMatch = s.match(/(\d+)(?:\.\d+)?/);
  if (!numMatch) return 16;
  const n = Number(numMatch[1]);
  return n >= 100_000 ? Math.floor(n / 10_000) : n;
}

/**
 * Deterministically infer cloud Postgres platform from monitoring signals:
 *  1. `host_instance_info{engine=...}` (authoritative from rds-host-stats)
 *  2. Provider-exclusive GUC prefixes in `pgwatch_settings_configured`
 *  3. Managed endpoint hostname hints (`node_name` / `cluster_name`)
 * Falls back safely to `self_hosted` (zero false positives).
 */
export function detectCloudPlatformFromSignals(signals: {
  instanceEngines?: string[];
  settingNames?: string[];
  hostHints?: Array<string | null | undefined>;
}): CloudPlatform {
  const engines = (signals.instanceEngines ?? []).map((e) => e.trim().toLowerCase());
  if (engines.some((e) => e.startsWith("aurora"))) return "aws_aurora";
  if (engines.some((e) => e === "postgres" || e === "postgresql")) return "aws_rds";

  const settings = (signals.settingNames ?? []).map((s) => s.trim().toLowerCase());
  if (settings.some((s) => s.startsWith("aurora_") || s.startsWith("apg_"))) return "aws_aurora";
  if (settings.some((s) => s.startsWith("rds."))) return "aws_rds";
  if (settings.some((s) => s.startsWith("cloudsql."))) return "gcp_cloudsql";
  if (settings.some((s) => s.startsWith("azure."))) return "azure_flex";

  for (const raw of signals.hostHints ?? []) {
    if (!raw) continue;
    const h = raw.toLowerCase();
    if (/cluster-(?:ro-)?[a-z0-9]+[.-].*[.-]rds[.-]amazonaws[.-]com\b/.test(h)) return "aws_aurora";
    if (/[.-]rds[.-]amazonaws[.-]com\b/.test(h)) return "aws_rds";
    if (/\bsupabase[.-](?:co|com)\b/.test(h)) return "supabase";
    if (/[.-]postgres[.-]database[.-]azure[.-]com\b/.test(h)) return "azure_flex";
    if (/[.-]sql[.-]goog\b/.test(h)) return "gcp_cloudsql";
  }

  return "self_hosted";
}

export const CATALOG: Record<string, CatalogMeta> = {
  W1_total_storage: {
    id: "W1_total_storage",
    title: "Total storage ceiling",
    kind: "wall",
    category: "storage",
    predictability_class: "A",
    unit: "bytes",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "Total storage is capped by cloud block storage (e.g., 64 TiB on RDS/Cloud SQL) or host disk.",
      resolved_in_pg: null,
      upgrade_diffs: {
        19: "PG19 adds native REPACK (CONCURRENTLY) to reclaim bloat without external trigger overhead (still requires temporary free disk headroom).",
      },
    }),
  },
  W2_table_size_32tb: {
    id: "W2_table_size_32tb",
    title: "Single relation 32 TiB wall",
    kind: "wall",
    category: "storage",
    predictability_class: "A",
    unit: "bytes",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "Individual tables/indexes/TOAST forks cap at 32 TiB (8 KiB pages × 2^32 - 2 blocks).",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  W3_int4_pk_sequence: {
    id: "W3_int4_pk_sequence",
    title: "4-byte integer (int4) PK & sequence exhaustion",
    kind: "wall",
    category: "counters",
    predictability_class: "A",
    unit: "percent",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "4-byte integer columns overflow at 2,147,483,647 (even if backed by an int8 sequence).",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  W4_xid_wraparound: {
    id: "W4_xid_wraparound",
    title: "Transaction ID (XID) wraparound wall",
    kind: "wall",
    category: "counters",
    predictability_class: "A",
    unit: "xids",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 19
          ? "PG19 raises xidWarnLimit to 100M remaining before forced shutdown; eager freezing (PG18+) and failsafe (PG14+) active."
          : pgMajor >= 18
            ? "PG18 eager freezing reduces freeze spikes; xidWarnLimit triggers at 40M remaining."
            : "xidStopLimit halts writes at ~2.144B age; vacuum_failsafe_age (1.6B) skips index vacuuming.",
      resolved_in_pg: null,
      upgrade_diffs: {
        18: "PG18 adds eager freezing to spread freeze I/O and prevent sudden anti-wraparound bursts.",
        19: "PG19 raises XID warning threshold from 40M to 100M remaining for earlier operational runway.",
      },
    }),
  },
  W5_multixact_members: {
    id: "W5_multixact_members",
    title: "MultiXact members & offset exhaustion wall",
    kind: "wall",
    category: "counters",
    predictability_class: "A",
    unit: "bytes",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 19
          ? "PG19 widens MultiXactOffset to 64-bit, eliminating the 4B member-space exhaustion wall. Note: 32-bit MultiXactId counter wraparound (2^31) still applies."
          : "Pre-PG19 caps MultiXact members at ~2^32 (~20 GiB). Critical blind spot: vacuum_multixact_failsafe_age checks offset age only, not member space.",
      resolved_in_pg: 19,
      upgrade_diffs: {
        17: "PG17 adds SLRU bank partitioning (reduces SLRU lock contention, does NOT remove the 4B member wall).",
        18: "PG18 adds configurable multixact_member_buffers/multixact_offset_buffers (does NOT remove the 4B member wall).",
        19: "PG19 eliminates the 32-bit MultiXact member exhaustion wall via 64-bit MultiXactOffset (32-bit MultiXactId wraparound still remains).",
      },
    }),
  },
  W6_max_connections: {
    id: "W6_max_connections",
    title: "Connection ceiling (max_connections)",
    kind: "wall",
    category: "locks",
    predictability_class: "B",
    unit: "connections",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 16
          ? "Ordinary roles are capped at max_connections - reserved_connections - superuser_reserved_connections."
          : "Ordinary roles are capped at max_connections - superuser_reserved_connections.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  W7_lock_table_capacity: {
    id: "W7_lock_table_capacity",
    title: "Heavyweight lock table exhaustion",
    kind: "wall",
    category: "locks",
    predictability_class: "B",
    unit: "locks",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        "Shared lock table capacity is roughly max_locks_per_transaction × (max_connections + max_prepared_transactions).",
      resolved_in_pg: null,
      upgrade_diffs: {
        18: "PG18 expands fast-path lock slots (default 64), reducing spills into the shared heavyweight lock table.",
      },
    }),
  },
  W8_oid_catalog_churn: {
    id: "W8_oid_catalog_churn",
    title: "Global OID & system catalog churn wall",
    kind: "wall",
    category: "schema",
    predictability_class: "C",
    unit: "dead_tuples",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "Temp table churn burns global 32-bit OIDs (~6 per CREATE TEMP TABLE) and bloats pg_class/pg_attribute/pg_depend.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  W9_wal_slot_disk: {
    id: "W9_wal_slot_disk",
    title: "WAL & replication slot disk exhaustion",
    kind: "wall",
    category: "replication",
    predictability_class: "A",
    unit: "bytes",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "Inactive or lagging replication slots and failing archive_command retain pg_wal until disk fills (unless max_slot_wal_keep_size is set).",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  W10_schema_columns_toast: {
    id: "W10_schema_columns_toast",
    title: "Table column limit (1,600)",
    kind: "wall",
    category: "schema",
    predictability_class: "D",
    unit: "columns",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "Dropped columns still count toward the 1,600-column limit until the table is rewritten.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  W11_toast_oid_exhaustion: {
    id: "W11_toast_oid_exhaustion",
    title: "TOAST OID exhaustion per relation (2^32 chunk_ids)",
    kind: "wall",
    category: "counters",
    predictability_class: "A",
    unit: "toast_oids",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        "Each out-of-line TOAST value consumes one 32-bit chunk_id OID (max ~4.29B per table). Past ~1B–3B entries, GetNewOidWithIndex() causes severe LWLock:OidGen collision storms and 'still searching for an unused OID' stalls. Monitored via TOAST pg_class.reltuples (~2 KiB chunks) as a conservative upper-bound proxy.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },

  // --- Performance Cliffs ---

  C1_lockmanager_fastpath: {
    id: "C1_lockmanager_fastpath",
    title: "LWLock:LockManager fast-path overflow cliff",
    kind: "cliff",
    category: "locks",
    predictability_class: "D",
    unit: "slots",
    buildVersionInsight: (pgMajor, maxLocksPerTx = 64) => {
      const slots = getFastPathSlots(pgMajor, maxLocksPerTx);
      return {
        pg_major: pgMajor,
        current_behavior:
          pgMajor >= 18
            ? `PG${pgMajor} provides ${slots} fast-path slots per backend (dynamic OID-hashed groups from max_locks_per_transaction=${maxLocksPerTx}).`
            : `PG${pgMajor} is hardcoded to 16 fast-path slots per backend. Queries touching >16 relations/indexes/partitions spill to LWLock:LockManager.`,
        resolved_in_pg: null,
        upgrade_diffs: {
          18: `PG18 raises fast-path slots from 16 to ${getFastPathSlots(18, maxLocksPerTx)} (default 64), eliminating most index-count LockManager cliffs.`,
          19: "PG19 adds pg_stat_lock (fastpath_exceeded) for exact overflow observability.",
        },
      };
    },
  },
  C2_temp_file_spilling: {
    id: "C2_temp_file_spilling",
    title: "Temp file spilling cliff (work_mem)",
    kind: "cliff",
    category: "io",
    predictability_class: "B",
    unit: "bytes/sec",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "Sorts and hashes exceeding work_mem spill to disk (IO:BufFileWrite/Read), spiking latency and disk I/O.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  C3_subtrans_slru: {
    id: "C3_subtrans_slru",
    title: "LWLock:SubtransSLRU & >64 subtransaction overflow",
    kind: "cliff",
    category: "slru",
    predictability_class: "C",
    unit: "subxids",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 18
          ? "64-subxid PGPROC cache limit still exists, but PG17 SLRU banks + PG18 configurable subtransaction_buffers reduce contention."
          : pgMajor >= 17
            ? "64-subxid PGPROC cache limit still exists; PG17 SLRU bank partitioning reduces lock contention."
            : "Hardcoded 64-subxid cache + monolithic SubtransControlLock; >64 savepoints + long TX can drop throughput by up to 95%.",
      resolved_in_pg: null,
      upgrade_diffs: {
        16: "PG16 adds pg_stat_get_backend_subxact() for direct subtransaction overflow detection.",
        17: "PG17 partitions SubtransSLRU into lock banks to reduce contention.",
        18: "PG18 allows tuning subtransaction_buffers beyond the legacy 1 MiB default.",
      },
    }),
  },
  C4_uuidv4_ram_cliff: {
    id: "C4_uuidv4_ram_cliff",
    title: "Random-key (UUIDv4) index outgrowing RAM cliff",
    kind: "cliff",
    category: "memory",
    predictability_class: "B",
    unit: "bytes",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 18
          ? "Once a random-key (UUIDv4) B-tree exceeds shared_buffers/RAM, client backends do ~0.93 reads+evictions/row and standby replay slows 5.55x. PG18 provides native uuidv7(). Note: UUID-typed indexes may already store time-ordered UUIDv7 keys, which avoid random-key fragmentation."
          : "Once a random-key (UUIDv4) B-tree exceeds shared_buffers/RAM, insert throughput drops ~30-40%, FPI spikes per checkpoint, and standby replay slows 5.55x. Note: UUID-typed indexes storing time-ordered UUIDv7/ULID values avoid this cliff.",
      resolved_in_pg: null,
      upgrade_diffs: {
        18: "PG18 introduces built-in uuidv7() for time-ordered UUID keys with ~90% leaf density and minimal FPI.",
      },
    }),
  },
  C5_notify_global_lock: {
    id: "C5_notify_global_lock",
    title: "LISTEN/NOTIFY global commit-lock & queue cliff",
    kind: "cliff",
    category: "locks",
    predictability_class: "C",
    unit: "ratio",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 19
          ? "PG19 improves NOTIFY queue handling, but commit-order global serialization still limits high-concurrency NOTIFY throughput."
          : "PreCommit_Notify() takes a global exclusive lock during commit, serializing all NOTIFY writers (~2,000/s ceiling).",
      resolved_in_pg: null,
      upgrade_diffs: {
        19: "PG19 reduces NOTIFY overhead, though high-throughput pub/sub still belongs off LISTEN/NOTIFY.",
      },
    }),
  },
  C6_sinval_queue_wrap: {
    id: "C6_sinval_queue_wrap",
    title: "LWLock:SInvalWrite/Read queue wrap cliff",
    kind: "cliff",
    category: "locks",
    predictability_class: "C",
    unit: "waiters",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        "Shared invalidation queue is fixed at 4,096 messages (SIG_THRESHOLD = 2,048). DDL/ANALYZE/temp-table bursts + long TX force full relcache rebuild storms.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  C7_multixact_slru: {
    id: "C7_multixact_slru",
    title: "MultiXact SLRU contention cliff (FKs & row locks)",
    kind: "cliff",
    category: "slru",
    predictability_class: "C",
    unit: "percent",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 18
          ? "PG17 SLRU banks + PG18 configurable multixact_offset_buffers/multixact_member_buffers help absorb FK lock concurrency."
          : "Fixed legacy SLRU cache rings thrash under concurrent FK FOR KEY SHARE locks on hot parent rows.",
      resolved_in_pg: null,
      upgrade_diffs: {
        17: "PG17 adds SLRU bank partitioning for MultiXact caches.",
        18: "PG18 makes multixact_offset_buffers and multixact_member_buffers configurable.",
      },
    }),
  },
  C8_disk_io_saturation: {
    id: "C8_disk_io_saturation",
    title: "Disk I/O (IOPS & throughput) saturation cliff",
    kind: "cliff",
    category: "io",
    predictability_class: "B",
    unit: "percent",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "Latency climbs non-linearly once sustained disk IOPS or throughput exceeds ~75-80% of provisioned limits.",
      resolved_in_pg: null,
      upgrade_diffs: {
        18: "PG18 adds asynchronous I/O (AIO / io_uring), improving read concurrency on high-latency cloud disks.",
      },
    }),
  },
  C9_replica_apply_saturation: {
    id: "C9_replica_apply_saturation",
    title: "Single-threaded replica WAL apply & large DROP stall",
    kind: "cliff",
    category: "replication",
    predictability_class: "B",
    unit: "bytes",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        "Standby WAL replay is single-threaded across PG14–19. Sustained write bursts or multi-TiB DROP TABLE extent unlinking stall replay for seconds to minutes.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  C10_autovacuum_saturation: {
    id: "C10_autovacuum_saturation",
    title: "Autovacuum worker & throughput saturation cliff",
    kind: "cliff",
    category: "maintenance",
    predictability_class: "B",
    unit: "percent",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 18
          ? "PG18 introduces autovacuum_worker_slots as a restart-time ceiling so autovacuum_max_workers can be adjusted online via reload up to autovacuum_worker_slots."
          : "All autovacuum workers saturated or blocked causes runaway dead tuples, bloat, and XID age growth.",
      resolved_in_pg: null,
      upgrade_diffs: {
        18: "PG18 introduces autovacuum_worker_slots as a restart-time ceiling so autovacuum_max_workers can be adjusted online via reload up to autovacuum_worker_slots.",
      },
    }),
  },
  C11_lock_timeout_pileup: {
    id: "C11_lock_timeout_pileup",
    title: "lock_timeout / deadlock_timeout & ACCESS EXCLUSIVE pileup",
    kind: "cliff",
    category: "locks",
    predictability_class: "D",
    unit: "ms",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        "When 0 < lock_timeout <= deadlock_timeout, DDL aborts before canceling regular autovacuum (PG14–19). Blocked ACCESS EXCLUSIVE waiters cause O(T^2) OLTP stalls.",
      resolved_in_pg: null,
      upgrade_diffs: {
        19: "PG19 native REPACK (CONCURRENTLY) avoids pg_repack's hardcoded 1s lock_timeout autovacuum cancellation failure.",
      },
    }),
  },
  C12_memory_buffer_eviction: {
    id: "C12_memory_buffer_eviction",
    title: "Buffer eviction & work_mem OOM cliff",
    kind: "cliff",
    category: "memory",
    predictability_class: "B",
    unit: "percent",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior:
        pgMajor >= 16
          ? "PG16+ pg_stat_io exposes client backend evictions directly; high active_backends × work_mem risks Linux OOM killer."
          : "Working set exceeding shared_buffers/RAM or excessive active_backends × work_mem causes severe latency and OOM risk.",
      resolved_in_pg: null,
      upgrade_diffs: {
        16: "PG16 adds pg_stat_io to distinguish client backend evictions from bgwriter activity.",
      },
    }),
  },
  C13_wal_insert_checkpoint: {
    id: "C13_wal_insert_checkpoint",
    title: "WALInsert lock & checkpoint storm cliff",
    kind: "cliff",
    category: "io",
    predictability_class: "C",
    unit: "ratio",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "8 static WALInsert locks (NUM_XLOGINSERT_LOCKS = 8) and frequent requested checkpoints create write-path stalls and FPI storms.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
  C14_invalid_indexes_hot: {
    id: "C14_invalid_indexes_hot",
    title: "Invalid indexes blocking HOT updates",
    kind: "cliff",
    category: "maintenance",
    predictability_class: "D",
    unit: "count",
    buildVersionInsight: (pgMajor) => ({
      pg_major: pgMajor,
      current_behavior: "Invalid indexes (indisvalid=false) are still maintained on every write and completely block HOT updates on indexed columns.",
      resolved_in_pg: null,
      upgrade_diffs: {},
    }),
  },
};

/**
 * Simulate how upgrading from `currentPgMajor` to `targetPgMajor` changes the
 * active Walls & Cliffs landscape.
 */
export function simulateUpgrade(
  items: CliffAssessmentItem[],
  currentPgMajor: number,
  targetPgMajor: number,
): UpgradeSimulationReport {
  const diffs: UpgradeSimulationDiff[] = [];

  for (const item of items) {
    const resolvedIn = item.version_insight.resolved_in_pg;
    if (resolvedIn !== null && currentPgMajor < resolvedIn && targetPgMajor >= resolvedIn) {
      diffs.push({
        id: item.id,
        title: item.title,
        kind: item.kind,
        current_status: item.status,
        impact: "eliminated",
        explanation:
          item.version_insight.upgrade_diffs[resolvedIn] ??
          `Resolved in Postgres ${resolvedIn}.`,
      });
      continue;
    }

    const applicableNotes = Object.entries(item.version_insight.upgrade_diffs)
      .map(([v, text]) => [Number(v), text] as const)
      .filter(([v]) => v > currentPgMajor && v <= targetPgMajor)
      .sort((a, b) => a[0] - b[0]);

    if (applicableNotes.length > 0) {
      diffs.push({
        id: item.id,
        title: item.title,
        kind: item.kind,
        current_status: item.status,
        impact: "improved",
        explanation: applicableNotes.map(([, text]) => text).join(" "),
      });
    }
  }

  return {
    from_pg_major: currentPgMajor,
    to_pg_major: targetPgMajor,
    eliminated_count: diffs.filter((d) => d.impact === "eliminated").length,
    improved_count: diffs.filter((d) => d.impact === "improved").length,
    diffs,
  };
}
