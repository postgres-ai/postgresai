import { describe, expect, test } from "bun:test";
import {
  TIB,
  GIB,
  evaluateCliffsAndWalls,
  forecastTimeToLimit,
  getFastPathSlots,
  getPlatformStorageLimitBytes,
  getXidWarnRemaining,
  renderCliffInspect,
  renderCliffsReport,
  renderUpgradeSimulation,
  simulateReclaimRunwayDays,
  simulateUpgrade,
  type CliffsEvaluationInput,
  type TimeSeriesPoint,
} from "../lib/cliffs";

const DAY_MS = 86_400_000;
const BASE_TS = Date.UTC(2026, 10, 1);

function makeDailySeries(values: number[]): TimeSeriesPoint[] {
  return values.map((value, idx) => ({ ts: BASE_TS + idx * DAY_MS, value }));
}

describe("Cliffs & Walls v2 forecasting engine", () => {
  test("forecasts steady linear growth with valid p10 <= p50 <= p90 cone", () => {
    // 20 days growing 100 GiB/day from 40 TiB toward 64 TiB (24 TiB = 24,576 GiB left -> ~226 days from day 19)
    const values = Array.from({ length: 20 }, (_, i) => 40 * TIB + i * 100 * GIB + (i % 2 === 0 ? 5 * GIB : -5 * GIB));
    const res = forecastTimeToLimit(makeDailySeries(values), {
      limit: 64 * TIB,
      aggregation: "last",
      includeConePoints: true,
    });

    expect(res.data_quality).toBe("medium");
    expect(res.changepoint_detected).toBe(false);
    expect(res.days_to_limit_p50).not.toBeNull();
    expect(res.days_to_limit_p50!).toBeGreaterThan(200);
    expect(res.days_to_limit_p50!).toBeLessThan(260);
    expect(res.days_to_limit_p10!).toBeLessThanOrEqual(res.days_to_limit_p50!);
    expect(res.days_to_limit_p90!).toBeGreaterThanOrEqual(res.days_to_limit_p50!);
    expect(res.projected_points?.length).toBeGreaterThan(5);
  });

  test("detects changepoint / vacuum freeze reset and fits post-reset regime only", () => {
    // Days 0..9: grows 10M/day up to 190M, then drops to 20M (vacuum freeze), then grows 20M/day for 10 days
    const before = Array.from({ length: 10 }, (_, i) => 100e6 + i * 10e6);
    const after = Array.from({ length: 10 }, (_, i) => 20e6 + i * 20e6);
    const res = forecastTimeToLimit(makeDailySeries([...before, ...after]), {
      limit: 2_144_483_647,
      aggregation: "last",
    });

    expect(res.changepoint_detected).toBe(true);
    expect(res.regime_days).toBe(9);
    expect(res.slope_per_day!).toBeGreaterThan(18e6);
    expect(res.slope_per_day!).toBeLessThan(22e6);
  });

  test("applies weekly seasonality when >=28 days of history exist", () => {
    const values = Array.from({ length: 35 }, (_, i) => {
      const dowBump = i % 7 === 1 || i % 7 === 2 ? 40 : -15; // weekday load vs weekend
      return 1000 + i * 20 + dowBump;
    });
    const res = forecastTimeToLimit(makeDailySeries(values), {
      limit: 3000,
      aggregation: "max",
    });

    expect(res.data_quality).toBe("high");
    expect(res.seasonal_adjusted).toBe(true);
    expect(res.slope_per_day!).toBeGreaterThan(17);
    expect(res.slope_per_day!).toBeLessThan(23);
  });

  test("refuses to emit fake crossing date when history < 7 days", () => {
    const values = [100, 120, 140, 160, 180];
    const res = forecastTimeToLimit(makeDailySeries(values), { limit: 1000 });
    expect(res.data_quality).toBe("insufficient");
    expect(res.days_to_limit_p50).toBeNull();
    expect(res.breach_date_p50).toBeNull();
  });

  test("returns null crossing date on flat or declining series", () => {
    const values = Array.from({ length: 14 }, (_, i) => 500 - i * 5);
    const res = forecastTimeToLimit(makeDailySeries(values), { limit: 1000 });
    expect(res.days_to_limit_p50).toBeNull();
  });

  test("simulates extra runway days from reclaimed bloat/indexes", () => {
    expect(simulateReclaimRunwayDays(5 * TIB, 100 * GIB)).toBe(51);
    expect(simulateReclaimRunwayDays(5 * TIB, 0)).toBeNull();
  });
});

describe("Cliffs & Walls v2 version-aware catalog & evaluator", () => {
  test("computes version-aware fast-path slots and XID warn limits", () => {
    expect(getFastPathSlots(17, 64)).toBe(16);
    expect(getFastPathSlots(17, 256)).toBe(16);
    expect(getFastPathSlots(18, 64)).toBe(64);
    expect(getFastPathSlots(18, 200)).toBe(256);

    expect(getXidWarnRemaining(18)).toBe(40_000_000);
    expect(getXidWarnRemaining(19)).toBe(100_000_000);

    expect(getPlatformStorageLimitBytes("aws_rds").limitBytes).toBe(64 * TIB);
    expect(getPlatformStorageLimitBytes("supabase").limitBytes).toBe(60 * TIB);
    expect(getPlatformStorageLimitBytes("azure_flex").limitBytes).toBe(32 * TIB);
  });

  const baseInput: CliffsEvaluationInput = {
    source: "monitoring_v4",
    project: "prod-main",
    pg_version: "17.6",
    platform: "aws_rds",
    settings: {
      max_connections: 500,
      reserved_connections: 10,
      superuser_reserved_connections: 3,
      max_locks_per_transaction: 64,
      lock_timeout_ms: 1000,
      deadlock_timeout_ms: 1000,
      shared_buffers_bytes: 32 * GIB,
      work_mem_bytes: 64 * 1024 ** 2,
    },
    snapshots: {
      total_db_bytes: 48 * TIB,
      pg_wal_bytes: 200 * GIB,
      table_bloat_bytes: 4 * TIB,
      unused_indexes_bytes: 1.5 * TIB,
      invalid_indexes_count: 2,
      invalid_indexes_bytes: 80 * GIB,
      largest_relation_bytes: 14 * TIB,
      largest_relation_name: "public.events",
      uuid_index_count: 1,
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
      max_xid_age: 450_000_000,
      max_xid_db: "app",
      max_mxid_age: 20_000_000,
      multixact_members_bytes: 1.5 * GIB,
      total_connections: 380,
      max_indexes_per_table: 20,
      tables_gte_14_indexes: 3,
      non_fastpath_rel_locks: 35,
      subtrans_overflowed_backends: 2,
      subtrans_max_count: 64,
      longest_tx_seconds: 600,
      subtrans_slru_hit_ratio: 91.5,
      tables_gte_500gib: 2,
      host_memory_total_bytes: 128 * GIB,
    },
    series: {
      total_db_bytes: makeDailySeries(
        Array.from({ length: 20 }, (_, i) => 46 * TIB + i * 100 * GIB),
      ),
    },
  };

  test("evaluates PG17 RDS cluster with Buy Runway, MultiXact blind spot, LockManager, Subtrans, and lock_timeout hazard", () => {
    const report = evaluateCliffsAndWalls(baseInput);
    expect(report.schema_version).toBe("cliffs-and-walls/v1");
    expect(report.target.pg_major).toBe(17);

    const byId = new Map(report.items.map((i) => [i.id, i]));

    // W1: Total storage has reclaim simulation buying extra runway
    const w1 = byId.get("W1_total_storage")!;
    expect(w1.status).toBe("critical");
    expect(w1.reclaim_simulation).not.toBeNull();
    expect(w1.reclaim_simulation!.total_reclaimable_bytes).toBe(5.5 * TIB + 80 * GIB);
    expect(w1.reclaim_simulation!.extra_runway_days_p50!).toBeGreaterThan(40);

    // W3: int4 PK at 79% -> critical
    expect(byId.get("W3_int4_pk_sequence")!.status).toBe("critical");

    // W5: MultiXact members at 1.5 GiB on PG17 -> warning + failsafe blind spot precursor
    const w5 = byId.get("W5_multixact_members")!;
    expect(w5.status).toBe("warning");
    expect(w5.precursors.some((p) => p.name.includes("blind spot"))).toBe(true);

    // C1: 20 indexes + table (21 locks) > 16 PG17 slots -> armed
    expect(byId.get("C1_lockmanager_fastpath")!.status).toBe("armed");

    // C3: >64 subxids + 600s long TX -> armed
    expect(byId.get("C3_subtrans_slru")!.status).toBe("armed");

    // C11: lock_timeout == deadlock_timeout (1000ms) -> armed
    expect(byId.get("C11_lock_timeout_pileup")!.status).toBe("armed");

    // C14: 2 invalid indexes -> warning
    expect(byId.get("C14_invalid_indexes_hot")!.status).toBe("warning");

    // Upgrade simulation PG17 -> PG19
    const sim = simulateUpgrade(report.items, 17, 19);
    expect(sim.eliminated_count).toBeGreaterThanOrEqual(1);
    expect(sim.diffs.find((d) => d.id === "W5_multixact_members")?.impact).toBe("eliminated");
    expect(sim.diffs.find((d) => d.id === "C1_lockmanager_fastpath")?.impact).toBe("improved");

    // Renderers produce clean readable output
    expect(renderCliffsReport(report)).toContain("W1_total_storage");
    expect(renderCliffInspect(w1)).toContain("Buy Runway Simulation");
    expect(renderUpgradeSimulation(sim)).toContain("ELIMINATED");
  });

  test("same cluster on PG19 eliminates W5 MultiXact wall and expands C1 fast-path slots to 64", () => {
    const pg19Report = evaluateCliffsAndWalls({ ...baseInput, pg_version: "19.0" });
    const byId = new Map(pg19Report.items.map((i) => [i.id, i]));

    expect(byId.get("W5_multixact_members")!.status).toBe("safe");
    expect(byId.get("C1_lockmanager_fastpath")!.limit_value).toBe(64);
    expect(byId.get("C1_lockmanager_fastpath")!.status).toBe("watch"); // 21 <= 64 slots, only non_fastpath_rel_locks=35 watches
  });

  test("v4 fixture suite covers all 11 Walls (W1-W11) and all 14 Cliffs (C1-C14) in active non-safe states", async () => {
    const { CATALOG, CLIFFS_FIXTURES } = await import("../lib/cliffs");
    const activeIds = new Set<string>();
    for (const fx of Object.values(CLIFFS_FIXTURES)) {
      const rep = evaluateCliffsAndWalls(fx.input);
      for (const item of rep.items) {
        if (item.status !== "safe" && item.status !== "unknown") {
          activeIds.add(item.id);
        }
      }
    }
    const allCatalogIds = Object.keys(CATALOG);
    expect(allCatalogIds.length).toBe(25);
    const missing = allCatalogIds.filter((id) => !activeIds.has(id));
    expect(missing).toEqual([]);
  });

  test("Class B weekly-cyclic peak series does not falsely reset regime on weekend dips", () => {
    const start = Date.UTC(2026, 9, 1);
    const pts = [];
    for (let d = 0; d < 28; d++) {
      const isWeekend = d % 7 === 5 || d % 7 === 6;
      const base = 40 + d * 1.2;
      pts.push({ ts: start + d * 86_400_000, value: isWeekend ? base * 0.55 : base });
    }
    const res = forecastTimeToLimit(pts, { limit: 100, aggregation: "max" });
    expect(res.changepoint_detected).toBe(false);
    expect(res.regime_days).toBeGreaterThanOrEqual(25);
    expect(res.data_quality).toBe("medium");
    expect(res.days_to_limit_p50).not.toBeNull();
  });

  test("custom soft_limit_value matches forecast softLimit (W5 = 1 GiB) and invalid indexes join Buy Runway", () => {
    const rep = evaluateCliffsAndWalls({
      ...baseInput,
      snapshots: {
        ...baseInput.snapshots,
        invalid_indexes_bytes: 2 * 1024 ** 3,
      },
    });
    const w5 = rep.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5.soft_limit_value).toBe(1024 ** 3);
    const w1 = rep.items.find((i) => i.id === "W1_total_storage")!;
    expect(w1.reclaim_simulation?.options.some((o) => o.id === "drop_invalid_indexes")).toBe(true);
  });
});
