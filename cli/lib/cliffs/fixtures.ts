/**
 * Deterministic v4 monitoring fixture datasets covering EVERY Wall (W1-W11)
 * and EVERY Performance Cliff (C1-C14).
 *
 * Used to test and preview Cliffs & Walls identically across:
 *   - `npx pgai cliffs --fixture <name>` (CLI)
 *   - `cliffs.test.ts` (exhaustive 25/25 unit coverage)
 *   - Console UI in `platform-all` (preview / verification)
 */

import { GIB, TIB } from "./catalog";
import type { CliffsEvaluationInput } from "./evaluator";
import type { TimeSeriesPoint } from "./types";

const DAY_MS = 86_400_000;
const ANCHOR_TS = Math.floor(Date.now() / DAY_MS) * DAY_MS;

function dailySeries(days: number, startVal: number, stepPerDay: number, wobble = 0): TimeSeriesPoint[] {
  return Array.from({ length: days }, (_, i) => {
    const ts = ANCHOR_TS - (days - 1 - i) * DAY_MS;
    const wave = wobble ? Math.sin((i * 2 * Math.PI) / 7) * wobble + Math.sin(i * 2.3) * wobble * 0.45 : 0;
    return { ts, value: Math.max(0, startVal + i * stepPerDay + wave) };
  });
}

function dailyGrowthSeries(days: number, startVal: number, meanStepPerDay: number, dailyVol: number): TimeSeriesPoint[] {
  const pts: TimeSeriesPoint[] = [];
  let v = startVal;
  for (let i = 0; i < days; i++) {
    const ts = ANCHOR_TS - (days - 1 - i) * DAY_MS;
    if (i > 0) {
      const jitter = (Math.sin(i * 1.7) * 0.6 + Math.cos(i * 2.9) * 0.4) * dailyVol;
      v = Math.max(0, v + meanStepPerDay + jitter);
    }
    pts.push({ ts, value: v });
  }
  return pts;
}

export interface CliffsFixtureMeta {
  name: string;
  description: string;
  input: CliffsEvaluationInput;
}

export const CLIFFS_FIXTURES: Record<string, CliffsFixtureMeta> = {
  "rds-pg17-pressure": {
    name: "rds-pg17-pressure",
    description:
      "High-growth AWS RDS PG17.6 cluster hitting 64 TiB storage (with 6.7 TiB Buy Runway), int4 PK exhaustion, MultiXact member blind spot, PG17 16-slot LockManager cliff, SubtransSLRU, UUIDv4 RAM cliff, lock_timeout tie-breaker, and invalid indexes.",
    input: {
      source: "monitoring_v4",
      project: "prod-main",
      instance_id: "00000000-0000-4000-8000-000000000001",
      database: "app",
      pg_version: "17.6",
      platform: "aws_rds",
      include_cone_points: true,
      settings: {
        max_connections: 500,
        reserved_connections: 10,
        superuser_reserved_connections: 3,
        max_locks_per_transaction: 64,
        max_prepared_transactions: 0,
        shared_buffers_bytes: 32 * GIB,
        work_mem_bytes: 64 * 1024 ** 2,
        autovacuum_freeze_max_age: 200_000_000,
        autovacuum_multixact_freeze_max_age: 400_000_000,
        vacuum_failsafe_age: 1_600_000_000,
        lock_timeout_ms: 1000,
        deadlock_timeout_ms: 1000,
        max_slot_wal_keep_size_bytes: 50 * GIB,
        vcpus: 16,
      },
      snapshots: {
        total_db_bytes: 48 * TIB,
        pg_wal_bytes: 200 * GIB,
        host_disk_size_bytes: 64 * TIB,
        host_disk_free_bytes: 15.8 * TIB,
        host_memory_total_bytes: 128 * GIB,
        host_swap_used_bytes: 0,
        table_bloat_bytes: 4.0 * TIB,
        index_bloat_bytes: 1.1 * TIB,
        unused_indexes_bytes: 1.5 * TIB,
        redundant_indexes_bytes: 0.4 * TIB,
        invalid_indexes_count: 2,
        invalid_indexes_bytes: 80 * GIB,
        largest_relation_bytes: 14.0 * TIB,
        largest_relation_name: "public.events",
        uuid_index_count: 3,
        largest_uuid_index_bytes: 90 * GIB,
        largest_uuid_index_name: "public.events_pkey",
        top_int4_headroom: [
          {
            schema: "public",
            sequence: "orders_id_seq",
            table: "public.orders",
            column: "id",
            col_type: "int4",
            last_value: 1_700_000_000,
            max_value: 2_147_483_647,
            used_pct: 79.16,
          },
        ],
        max_xid_age: 420_000_000,
        max_xid_db: "app",
        max_mxid_age: 20_000_000,
        multixact_members_bytes: 4.5 * GIB,
        multixact_offsets_bytes: 180 * 1024 ** 2,
        xmin_horizon_age_tx: 12_000_000,
        total_connections: 380,
        active_connections: 42,
        idle_in_tx_connections: 3,
        longest_tx_seconds: 600,
        total_locks: 3_200,
        non_fastpath_rel_locks: 35,
        max_indexes_per_table: 20,
        tables_gte_14_indexes: 3,
        tables_gte_50_indexes: 0,
        max_partitions_per_table: 24,
        inactive_replication_slots: 0,
        max_slot_wal_lag_bytes: 1.2 * GIB,
        max_table_attnum: 145,
        tables_gte_800_cols: 0,
        catalog_dead_tuples: 42_000,
        tables_gte_500gib: 2,
        wait_lockmanager_aas: 0.35,
        wait_subtrans_aas: 0.15,
        wait_sinval_aas: 0.02,
        wait_multixact_slru_aas: 0.1,
        wait_wal_insert_aas: 0.12,
        wait_lock_relation_aas: 0.25,
        subtrans_overflowed_backends: 2,
        subtrans_max_count: 64,
        subtrans_slru_hit_ratio: 91.5,
        multixact_slru_hit_ratio: 98.4,
        notify_queue_usage_ratio: 0.01,
        notify_waiters: 0,
        temp_bytes_per_sec: 12 * 1024 ** 2,
        disk_iops_utilization_pct: 58.2,
        disk_throughput_utilization_pct: 49.0,
        max_replay_lag_bytes: 120 * 1024 ** 2,
        max_replay_lag_seconds: 1.4,
        autovacuum_active_workers: 3,
        autovacuum_max_workers: 6,
        autovacuum_blocked_count: 0,
        checkpoint_requested_ratio: 0.08,
        client_backend_evictions_rate: 640,
      },
      series: {
        total_db_bytes: dailyGrowthSeries(45, 41.8 * TIB, 0.14 * TIB, 0.12 * TIB),
        largest_relation_bytes: dailyGrowthSeries(45, 11.8 * TIB, 0.05 * TIB, 0.04 * TIB),
        top_int4_used_pct: dailyGrowthSeries(45, 62.0, 0.38, 0.24),
        max_xid_age: dailySeries(45, 180_000_000, 5_400_000, 4_000_000),
        multixact_members_bytes: dailyGrowthSeries(45, 1.5 * GIB, 0.068 * GIB, 0.045 * GIB),
        total_connections_daily_max: dailySeries(45, 330, 1.1, 8),
        largest_uuid_index_bytes: dailyGrowthSeries(45, 72 * GIB, 0.4 * GIB, 0.3 * GIB),
        wait_lockmanager_aas_daily_peak: dailySeries(45, 1.2, 0.06, 0.45),
        wait_subtrans_aas_daily_peak: dailySeries(45, 0.5, 0.04, 0.25),
        wait_sinval_aas_daily_peak: dailySeries(45, 0.08, 0.0, 0.03),
      },
    },
  },

  "lock-and-slru-storm": {
    name: "lock-and-slru-storm",
    description:
      "Concurrency & lock contention incident on PG16.8: max_connections, heavyweight lock table, LockManager firing, SubtransSLRU firing, NOTIFY global lock firing, SInval queue wrap firing, MultiXact SLRU critical, and WALInsert lock storm.",
    input: {
      source: "monitoring_v4",
      project: "payments-core",
      instance_id: "00000000-0000-4000-8000-000000000002",
      database: "payments",
      pg_version: "16.8",
      platform: "aws_rds",
      include_cone_points: true,
      settings: {
        max_connections: 500,
        reserved_connections: 10,
        superuser_reserved_connections: 3,
        max_locks_per_transaction: 64,
        max_prepared_transactions: 0,
        shared_buffers_bytes: 64 * GIB,
        work_mem_bytes: 32 * 1024 ** 2,
        lock_timeout_ms: 2000,
        deadlock_timeout_ms: 1000,
      },
      snapshots: {
        total_db_bytes: 8 * TIB,
        host_disk_size_bytes: 64 * TIB,
        host_memory_total_bytes: 256 * GIB,
        total_connections: 465,
        active_connections: 140,
        idle_in_tx_connections: 24,
        longest_tx_seconds: 1450,
        total_locks: 22_000,
        non_fastpath_rel_locks: 410,
        max_indexes_per_table: 26,
        tables_gte_14_indexes: 5,
        max_partitions_per_table: 96,
        catalog_dead_tuples: 1_850_000,
        wait_lockmanager_aas: 3.4,
        wait_subtrans_aas: 2.1,
        wait_sinval_aas: 1.45,
        wait_multixact_slru_aas: 1.6,
        wait_notify_aas: 1.2,
        wait_wal_insert_aas: 2.4,
        wait_lock_relation_aas: 2.8,
        subtrans_overflowed_backends: 5,
        subtrans_max_count: 64,
        subtrans_slru_hit_ratio: 74.2,
        multixact_slru_hit_ratio: 84.1,
        notify_queue_usage_ratio: 0.62,
        notify_waiters: 9,
        checkpoint_requested_ratio: 0.64,
        uuid_index_count: 0,
        invalid_indexes_count: 0,
      },
      series: {
        total_connections_daily_max: dailySeries(30, 380, 2.9, 6),
      },
    },
  },

  "storage-wal-replica-crisis": {
    name: "storage-wal-replica-crisis",
    description:
      "Storage, XID wraparound, WAL slot retention, disk I/O, temp spilling, autovacuum saturation, and single-threaded replica apply lag on GCP Cloud SQL PG17.4.",
    input: {
      source: "monitoring_v4",
      project: "analytics-oltp",
      instance_id: "00000000-0000-4000-8000-000000000003",
      database: "warehouse",
      pg_version: "17.4",
      platform: "gcp_cloudsql",
      include_cone_points: true,
      settings: {
        max_connections: 400,
        reserved_connections: 5,
        superuser_reserved_connections: 3,
        max_locks_per_transaction: 64,
        shared_buffers_bytes: 32 * GIB,
        work_mem_bytes: 16 * 1024 ** 2,
        autovacuum_freeze_max_age: 200_000_000,
        vacuum_failsafe_age: 1_600_000_000,
        max_slot_wal_keep_size_bytes: -1,
        lock_timeout_ms: 0,
        deadlock_timeout_ms: 1000,
      },
      snapshots: {
        total_db_bytes: 58.2 * TIB,
        pg_wal_bytes: 420 * GIB,
        host_disk_size_bytes: 64 * TIB,
        host_disk_free_bytes: 5.3 * TIB,
        host_memory_total_bytes: 128 * GIB,
        table_bloat_bytes: 7.5 * TIB,
        unused_indexes_bytes: 2.2 * TIB,
        largest_relation_bytes: 26.5 * TIB,
        largest_relation_name: "public.raw_events",
        max_xid_age: 1_720_000_000,
        max_xid_db: "warehouse",
        xmin_horizon_age_tx: 185_000_000,
        xmin_blocker_summary: "inactive slot 'debezium_old' holding xmin for 19h",
        inactive_replication_slots: 1,
        max_slot_wal_lag_bytes: 145 * GIB,
        archive_wal_files_behind: 380,
        tables_gte_500gib: 4,
        temp_bytes_per_sec: 260 * 1024 ** 2,
        disk_iops_utilization_pct: 92.4,
        disk_throughput_utilization_pct: 88.1,
        disk_read_latency_ms: 18.4,
        disk_write_latency_ms: 24.1,
        max_replay_lag_bytes: 6.4 * GIB,
        max_replay_lag_seconds: 95,
        autovacuum_active_workers: 6,
        autovacuum_max_workers: 6,
        autovacuum_blocked_count: 2,
        autovacuum_max_overdue_factor: 11.5,
        uuid_index_count: 0,
        invalid_indexes_count: 1,
        invalid_indexes_bytes: 12 * GIB,
      },
      series: {
        total_db_bytes: dailyGrowthSeries(35, 51.0 * TIB, 0.21 * TIB, 0.14 * TIB),
        largest_relation_bytes: dailyGrowthSeries(35, 22.0 * TIB, 0.13 * TIB, 0.08 * TIB),
        max_xid_age: dailyGrowthSeries(35, 900_000_000, 24_000_000, 12_000_000),
        pg_wal_bytes: dailyGrowthSeries(35, 60 * GIB, 10.5 * GIB, 6 * GIB),
        disk_iops_utilization_pct_daily_max: dailySeries(35, 68, 0.72, 2.8),
        max_replay_lag_bytes_daily_max: dailySeries(35, 1.2 * GIB, 0.15 * GIB, 0.1 * GIB),
        autovacuum_workers_pct_daily_max: dailySeries(35, 60, 1.15, 2),
      },
    },
  },

  "schema-memory-traps": {
    name: "schema-memory-traps",
    description:
      "Schema, OID churn, 1,600-column limit, UUIDv4 RAM pressure, work_mem OOM cliff, and invalid indexes on Supabase PG18.2.",
    input: {
      source: "monitoring_v4",
      project: "saas-multi-tenant",
      instance_id: "00000000-0000-4000-8000-000000000004",
      database: "postgres",
      pg_version: "18.2",
      platform: "supabase",
      include_cone_points: true,
      settings: {
        max_connections: 300,
        reserved_connections: 10,
        superuser_reserved_connections: 3,
        max_locks_per_transaction: 64,
        shared_buffers_bytes: 16 * GIB,
        work_mem_bytes: 128 * 1024 ** 2,
        lock_timeout_ms: 3000,
        deadlock_timeout_ms: 1000,
      },
      snapshots: {
        total_db_bytes: 12 * TIB,
        host_memory_total_bytes: 64 * GIB,
        host_swap_used_bytes: 1.2 * GIB,
        catalog_dead_tuples: 6_200_000,
        max_table_attnum: 1_340,
        tables_gte_800_cols: 2,
        max_toast_size_bytes: 4.2 * TIB,
        max_toast_reltuples: 1_850_000_000,
        wait_oid_gen_aas: 0.35,
        uuid_index_count: 7,
        largest_uuid_index_bytes: 52 * GIB,
        largest_uuid_index_name: "public.documents_pkey",
        invalid_indexes_count: 4,
        invalid_indexes_bytes: 28 * GIB,
        total_connections: 185,
        client_backend_evictions_rate: 1_240,
      },
      series: {
        largest_uuid_index_bytes: dailySeries(30, 41 * GIB, 0.37 * GIB, 0.2 * GIB),
        max_toast_reltuples: dailySeries(30, 1_400_000_000, 15_000_000, 3_000_000),
      },
    },
  },

  "pg19-upgraded-clean": {
    name: "pg19-upgraded-clean",
    description:
      "Healthy PostgreSQL 19.0 cluster after upgrade: MultiXact member wall eliminated (64-bit MultiXactOffset), 64 fast-path slots, 100M XID warn limit, zero armed triggers.",
    input: {
      source: "monitoring_v4",
      project: "prod-pg19",
      instance_id: "00000000-0000-4000-8000-000000000005",
      database: "app",
      pg_version: "19.0",
      platform: "aws_rds",
      include_cone_points: true,
      settings: {
        max_connections: 500,
        reserved_connections: 10,
        superuser_reserved_connections: 3,
        max_locks_per_transaction: 64,
        shared_buffers_bytes: 32 * GIB,
        work_mem_bytes: 32 * 1024 ** 2,
        lock_timeout_ms: 2500,
        deadlock_timeout_ms: 1000,
        max_slot_wal_keep_size_bytes: 100 * GIB,
      },
      snapshots: {
        total_db_bytes: 18 * TIB,
        pg_wal_bytes: 40 * GIB,
        host_disk_size_bytes: 64 * TIB,
        host_disk_free_bytes: 45 * TIB,
        host_memory_total_bytes: 128 * GIB,
        host_swap_used_bytes: 0,
        largest_relation_bytes: 3.1 * TIB,
        largest_relation_name: "public.events_2026_12",
        uuid_index_count: 0,
        top_int4_headroom: [],
        max_xid_age: 140_000_000,
        max_xid_db: "app",
        multixact_members_bytes: 1.8 * GIB,
        total_connections: 190,
        total_locks: 850,
        non_fastpath_rel_locks: 0,
        max_indexes_per_table: 20,
        max_partitions_per_table: 12,
        inactive_replication_slots: 0,
        max_table_attnum: 64,
        catalog_dead_tuples: 4_500,
        tables_gte_500gib: 0,
        wait_lockmanager_aas: 0,
        wait_subtrans_aas: 0,
        wait_sinval_aas: 0,
        wait_multixact_slru_aas: 0,
        wait_wal_insert_aas: 0.05,
        subtrans_overflowed_backends: 0,
        subtrans_max_count: 2,
        subtrans_slru_hit_ratio: 100,
        multixact_slru_hit_ratio: 99.8,
        notify_queue_usage_ratio: 0,
        notify_waiters: 0,
        temp_bytes_per_sec: 512 * 1024,
        disk_iops_utilization_pct: 28.4,
        max_replay_lag_bytes: 8 * 1024 ** 2,
        max_replay_lag_seconds: 0.2,
        autovacuum_active_workers: 1,
        autovacuum_max_workers: 6,
        autovacuum_blocked_count: 0,
        checkpoint_requested_ratio: 0.02,
        invalid_indexes_count: 0,
      },
      series: {
        total_db_bytes: dailyGrowthSeries(45, 16.5 * TIB, 0.033 * TIB, 0.03 * TIB),
      },
    },
  },

  "early-history-4d": {
    name: "early-history-4d",
    description:
      "Newly onboarded cluster with only 4 days of v4 history: proves honest minimum-window forecast gating (no fake calendar dates) while still surfacing instant Class C/D risks.",
    input: {
      source: "monitoring_v4",
      project: "staging-new",
      instance_id: "00000000-0000-4000-8000-000000000006",
      database: "app",
      pg_version: "17.6",
      platform: "aws_rds",
      settings: {
        max_connections: 300,
        lock_timeout_ms: 1000,
        deadlock_timeout_ms: 1000,
      },
      snapshots: {
        total_db_bytes: 28 * TIB,
        max_indexes_per_table: 19,
        non_fastpath_rel_locks: 12,
        invalid_indexes_count: 1,
        invalid_indexes_bytes: 4 * GIB,
      },
      series: {
        total_db_bytes: dailySeries(5, 27.2 * TIB, 0.2 * TIB),
      },
    },
  },
};

export function listCliffsFixtures(): Array<{ name: string; description: string }> {
  return Object.values(CLIFFS_FIXTURES).map(({ name, description }) => ({ name, description }));
}

export function getCliffsFixture(name: string): CliffsFixtureMeta | null {
  return CLIFFS_FIXTURES[name] ?? null;
}
