import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  TIB,
  GIB,
  CLIFFS_FIXTURES,
  evaluateCliffsAndWalls,
  forecastTimeToLimit,
  detectCloudPlatformFromSignals,
  getFastPathSlots,
  getPlatformStorageLimitBytes,
  getXidWarnRemaining,
  isCalendarCapped,
  isRunwaySuppressedByCap,
  renderCliffInspect,
  renderCliffsReport,
  renderUpgradeSimulation,
  simulateReclaimRunwayDays,
  simulateUpgrade,
  type CliffAssessmentItem,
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

  test("keeps early forecast and full observed history when a 31-day series accelerates in the last 5 days", () => {
    // 26 days steady (+50/day) through idx 26, then 4 days accelerated (+300/day) -> 5-point (4d) post-shift regime
    const values = Array.from({ length: 31 }, (_, i) =>
      i <= 26 ? 10_000 + i * 50 : 10_000 + 26 * 50 + (i - 26) * 300,
    );

    const res = forecastTimeToLimit(makeDailySeries(values), {
      limit: 20_000,
      aggregation: "last",
      minDaysForForecast: 14,
      includeConePoints: true,
    });

    expect(res.data_quality).toBe("early");
    expect(res.days_to_limit_p50).not.toBeNull();
    expect(res.days_to_limit_p50!).toBeGreaterThan(0);
    expect(res.changepoint_detected).toBe(true);
    expect(res.observed_points).toHaveLength(31);
    expect(res.observed_points!.slice(0, 26).every((p) => p.fitted === undefined)).toBe(true);
    expect(res.observed_points!.slice(26).every((p) => typeof p.fitted === "number")).toBe(true);
  });

  test("still returns insufficient for a brand-new 4-day series and for a real downward step-reset 4 days ago", () => {
    const brandNew = forecastTimeToLimit(
      makeDailySeries([10_000, 10_300, 10_600, 10_900, 11_200]),
      {
        limit: 20_000,
        aggregation: "last",
        minDaysForForecast: 14,
        includeConePoints: true,
      },
    );
    expect(brandNew.data_quality).toBe("insufficient");
    expect(brandNew.days_to_limit_p50).toBeNull();

    const beforeReset = Array.from({ length: 26 }, (_, i) => 10_000 + i * 50);
    const afterReset = Array.from({ length: 5 }, (_, i) => 4_000 + i * 50);
    const stepReset = forecastTimeToLimit(makeDailySeries([...beforeReset, ...afterReset]), {
      limit: 20_000,
      aggregation: "last",
      minDaysForForecast: 14,
      includeConePoints: true,
    });
    expect(stepReset.changepoint_detected).toBe(true);
    expect(stepReset.data_quality).toBe("insufficient");
    expect(stepReset.days_to_limit_p50).toBeNull();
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
    expect(getPlatformStorageLimitBytes("supabase").limitBytes).toBe(64 * TIB);
    expect(getPlatformStorageLimitBytes("azure_flex").limitBytes).toBe(32 * TIB);
    expect(getPlatformStorageLimitBytes("aws_aurora", null, "17.4").limitBytes).toBe(128 * TIB);
    expect(getPlatformStorageLimitBytes("aws_aurora", null, "17.5").limitBytes).toBe(256 * TIB);
    expect(getPlatformStorageLimitBytes("aws_aurora", null, "16.8").limitBytes).toBe(128 * TIB);
    expect(getPlatformStorageLimitBytes("aws_aurora", null, "16.9").limitBytes).toBe(256 * TIB);
    expect(getPlatformStorageLimitBytes("aws_aurora", null, "15.12").limitBytes).toBe(128 * TIB);
    expect(getPlatformStorageLimitBytes("aws_aurora", null, "15.13").limitBytes).toBe(256 * TIB);
    expect(getPlatformStorageLimitBytes("aws_aurora", null, "18.0").limitBytes).toBe(256 * TIB);
    expect(getPlatformStorageLimitBytes("aws_aurora").limitBytes).toBe(128 * TIB);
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
      multixact_members_bytes: 4.5 * GIB,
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

    // W5: MultiXact members at 4.5 GiB on PG17 -> warning + failsafe blind spot precursor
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
    expect(renderCliffInspect(w1)).toContain("Buy runway simulation");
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

  test("custom soft_limit_value matches forecast softLimit (W5 = 2 GiB) and invalid indexes join Buy Runway", () => {
    const rep = evaluateCliffsAndWalls({
      ...baseInput,
      snapshots: {
        ...baseInput.snapshots,
        invalid_indexes_bytes: 2 * 1024 ** 3,
      },
    });
    const w5 = rep.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5.soft_limit_value).toBe(2 * 1024 ** 3);
    const w1 = rep.items.find((i) => i.id === "W1_total_storage")!;
    expect(w1.reclaim_simulation?.options.some((o) => o.id === "drop_invalid_indexes")).toBe(true);
  });

  test("hourly fast-burn mode forecasts rapid WAL fill within 6+ hours without waiting 7 days", () => {
    const HOUR_MS = 3_600_000;
    // 12 hourly samples growing 4 GiB/hour from 10 GiB toward 100 GiB -> 46 GiB left (~11.5h = 0.5d)
    const hourlyPts: TimeSeriesPoint[] = Array.from({ length: 12 }, (_, h) => ({
      ts: BASE_TS + h * HOUR_MS,
      value: (10 + h * 4) * GIB + (h % 2 === 0 ? 0.2 * GIB : -0.2 * GIB),
    }));
    const res = forecastTimeToLimit(hourlyPts, {
      limit: 100 * GIB,
      aggregation: "max",
      granularity: "auto",
      minHoursForForecast: 6,
      minDaysForForecast: 3,
      includeConePoints: true,
    });
    expect(res.granularity).toBe("hourly");
    expect(res.model_name).toBe("hourly_burn");
    expect(res.data_quality).toBe("early");
    expect(res.days_to_limit_p50).not.toBeNull();
    expect(res.days_to_limit_p50!).toBeGreaterThan(0.3);
    expect(res.days_to_limit_p50!).toBeLessThan(0.8);
    expect(res.days_to_limit_p10!).toBeLessThanOrEqual(res.days_to_limit_p50!);
  });

  test("BIC two-sided changepoint detects sudden upward growth acceleration", () => {
    // 20 days flat at 10 TiB (+5 GiB/day), then 10 days jumping +200 GiB/day
    const flat = Array.from({ length: 20 }, (_, i) => 10 * TIB + i * 5 * GIB);
    const base = flat[flat.length - 1];
    const surge = Array.from({ length: 10 }, (_, i) => base + (i + 1) * 200 * GIB);
    const res = forecastTimeToLimit(makeDailySeries([...flat, ...surge]), {
      limit: 64 * TIB,
      aggregation: "last",
      minDaysForForecast: 7,
    });
    expect(res.changepoint_detected).toBe(true);
    expect(res.slope_per_day!).toBeGreaterThan(180 * GIB);
    expect(res.slope_per_day!).toBeLessThan(220 * GIB);
    expect(res.confidence_note).toContain("growth acceleration");
  });

  test("enforces per-check minimum data windows and drops linear multi-year forecasts on queueing cliffs", () => {
    // 10 days of daily history: enough for W4 (7d) and W9 (3d), NOT enough for W1 (14d) or W6 (21d)
    const rep = evaluateCliffsAndWalls({
      ...baseInput,
      snapshots: {
        ...baseInput.snapshots,
        host_disk_free_bytes: 500 * GIB,
      },
      series: {
        total_db_bytes: makeDailySeries(Array.from({ length: 11 }, (_, i) => 40 * TIB + i * 100 * GIB)),
        max_xid_age: makeDailySeries(Array.from({ length: 11 }, (_, i) => 200e6 + i * 15e6)),
        total_connections_daily_max: makeDailySeries(Array.from({ length: 15 }, (_, i) => 200 + i * 5)),
        pg_wal_bytes: makeDailySeries(Array.from({ length: 5 }, (_, i) => 10 * GIB + i * 5 * GIB)),
        temp_bytes_per_sec_daily_max: makeDailySeries(Array.from({ length: 30 }, (_, i) => 10e6 + i * 1e6)),
        max_replay_lag_bytes_daily_max: makeDailySeries(Array.from({ length: 30 }, (_, i) => 100e6 + i * 50e6)),
        autovacuum_workers_pct_daily_max: makeDailySeries(Array.from({ length: 30 }, (_, i) => 40 + i)),
      },
    });
    const byId = new Map(rep.items.map((i) => [i.id, i]));
    expect(byId.get("W1_total_storage")!.forecast!.data_quality).toBe("insufficient");
    expect(byId.get("W1_total_storage")!.forecast!.min_days_required).toBe(14);
    expect(byId.get("W6_max_connections")!.forecast!.data_quality).toBe("insufficient");
    expect(byId.get("W6_max_connections")!.forecast!.min_days_required).toBe(28);
    expect(byId.get("W4_xid_wraparound")!.forecast!.data_quality).toBe("early");
    expect(byId.get("W9_wal_slot_disk")!.forecast!.data_quality).toBe("early");
    // Bursty / queueing cliffs never emit fake linear multi-year dates
    expect(byId.get("C2_temp_file_spilling")!.forecast).toBeNull();
    expect(byId.get("C9_replica_apply_saturation")!.forecast).toBeNull();
    expect(byId.get("C10_autovacuum_saturation")!.forecast).toBeNull();
  });

  test("weekly peak envelope restores weekday peak lift so Sunday samples do not under-predict Monday breaches", () => {
    // 35 days starting Sunday (2026-11-01 is a Sunday): Mondays +60 above mean, Sundays -40 below mean
    const values = Array.from({ length: 35 }, (_, i) => {
      const dow = new Date(BASE_TS + i * DAY_MS).getUTCDay();
      const bump = dow === 1 ? 60 : dow === 0 ? -40 : 0;
      return 200 + i * 2 + bump;
    });
    // Last sample (idx 34) is Saturday (bump = 0), trend level ~268; Monday peak lift is ~+57 -> peak envelope ~325
    const res = forecastTimeToLimit(makeDailySeries(values), {
      limit: 400,
      aggregation: "max",
      minDaysForForecast: 21,
    });
    expect(res.seasonal_adjusted).toBe(true);
    expect(res.model_name).toBe("ar1_trend");
    // Without peak restoration: (400 - 268) / 2 = 66d; with Monday peak lift (~57): ~(400 - 325) / 2 = ~38d
    expect(res.days_to_limit_p50!).toBeLessThan(48);
  });

  test("projected cone points match printed p10/p50/p90 crossing dates (exact unified model)", () => {
    // 30 days growing ~200 GiB/day with realistic volatility toward 64 TiB (~90d runway)
    const values = Array.from({ length: 30 }, (_, i) =>
      40 * TIB + i * 200 * GIB + (i % 3 === 0 ? 120 * GIB : -60 * GIB),
    );
    const limit = 64 * TIB;
    const res = forecastTimeToLimit(makeDailySeries(values), {
      limit,
      aggregation: "last",
      minDaysForForecast: 14,
      includeConePoints: true,
      coneHorizonDays: 180,
    });
    expect(res.model_name).toBe("drift_rw");
    expect(res.days_to_limit_p50).not.toBeNull();
    expect(res.days_to_limit_p10).not.toBeNull();
    // Cone p90 (upper value curve) should cross `limit` right around days_to_limit_p10
    const pts = res.projected_points!;
    const lastTs = BASE_TS + 29 * DAY_MS;
    const firstCrossP90 = pts.find((p) => p.p90 >= limit);
    expect(firstCrossP90).toBeDefined();
    const crossDays = Math.round((firstCrossP90!.ts - lastTs) / DAY_MS);
    expect(Math.abs(crossDays - res.days_to_limit_p10!)).toBeLessThanOrEqual(12);
  });

  test("version accuracy: C10 attributes autovacuum_worker_slots to PG18 and W5 keeps 32-bit MultiXactId caveat on PG19", () => {
    const pg17 = evaluateCliffsAndWalls({ ...baseInput, pg_version: "17.6" });
    const c10 = pg17.items.find((i) => i.id === "C10_autovacuum_saturation")!;
    expect(c10.version_insight.upgrade_diffs[18]).toContain("autovacuum_worker_slots");
    expect(c10.version_insight.upgrade_diffs[17]).toBeUndefined();

    const pg19 = evaluateCliffsAndWalls({ ...baseInput, pg_version: "19.0" });
    const w5 = pg19.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5.version_insight.current_behavior).toContain("32-bit MultiXactId");
  });

  test("C1 falls back to safe when wait_lockmanager_aas is 0 and pg_fastpath_pressure is absent", () => {
    const rep = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: { max_locks_per_transaction: 64 },
      snapshots: {
        wait_lockmanager_aas: 0,
      },
    });
    const c1 = rep.items.find((i) => i.id === "C1_lockmanager_fastpath")!;
    expect(c1.status).toBe("safe");
  });

  test("weekly peak envelope already at or above limit returns days_to_limit_p50 === 0", () => {
    // 35 days where Mondays already hit 410 against limit 400 while Saturday is 340
    const values = Array.from({ length: 35 }, (_, i) => {
      const dow = new Date(BASE_TS + i * DAY_MS).getUTCDay();
      const bump = dow === 1 ? 75 : dow === 0 ? -30 : 0;
      return 300 + i * 1.2 + bump;
    });
    const res = forecastTimeToLimit(makeDailySeries(values), {
      limit: 400,
      aggregation: "max",
      minDaysForForecast: 21,
    });
    expect(res.days_to_limit_p50).toBe(0);
    expect(res.days_to_limit_p10).toBe(0);
    expect(res.days_to_limit_p90).toBe(0);
  });

  test("detectCloudPlatformFromSignals infers Aurora, RDS, Cloud SQL, Azure, Supabase, and self_hosted accurately", () => {
    expect(detectCloudPlatformFromSignals({ instanceEngines: ["aurora-postgresql"] })).toBe("aws_aurora");
    expect(detectCloudPlatformFromSignals({ instanceEngines: ["postgres"] })).toBe("aws_rds");
    expect(detectCloudPlatformFromSignals({ settingNames: ["apg_plan_mgmt.capture_plan_baselines"] })).toBe("aws_aurora");
    expect(detectCloudPlatformFromSignals({ settingNames: ["rds.force_ssl"] })).toBe("aws_rds");
    expect(detectCloudPlatformFromSignals({ settingNames: ["cloudsql.iam_authentication"] })).toBe("gcp_cloudsql");
    expect(detectCloudPlatformFromSignals({ settingNames: ["azure.extensions"] })).toBe("azure_flex");
    expect(detectCloudPlatformFromSignals({ hostHints: ["db.xyz.supabase.co"] })).toBe("supabase");
    expect(detectCloudPlatformFromSignals({ hostHints: ["195-201-20-247-15432-illdb"] })).toBe("self_hosted");
  });

  test("W1 reports actual database size when host disk ceiling is unknown and renderers polish BREACHED / future upgrades", () => {
    const rep = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "19.0",
      platform: "self_hosted",
      settings: {},
      snapshots: {
        total_db_bytes: 120 * GIB,
        pg_wal_bytes: 2 * GIB,
      },
    });
    const w1 = rep.items.find((i) => i.id === "W1_total_storage")!;
    expect(w1.status).toBe("unknown");
    expect(w1.summary).toContain("122.0 GiB");
    expect(w1.summary).toContain("host disk ceiling unknown");

    // PG19 inspect should NOT list past PG17/18 upgrades under "Upgrade impact:"
    const w5 = rep.items.find((i) => i.id === "W5_multixact_members")!;
    expect(renderCliffInspect(w5)).not.toContain("Upgrade impact:");
  });

  test("emits observed daily peak AAS series without vCPUs and names WALInsert/WALWrite/WALBufMapping in the C13 summary", () => {
    const rep = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      include_cone_points: true,
      settings: {},
      snapshots: {
        wait_wal_insert_aas: 2.5,
      },
      series: {
        wait_wal_insert_aas_daily_peak: makeDailySeries([0.4, 1.2, 2.5]),
      },
    });
    const c13 = rep.items.find((i) => i.id === "C13_wal_insert_checkpoint")!;
    expect(c13.status).toBe("firing");
    expect(c13.summary).toContain("LWLock:WALInsert/WALWrite/WALBufMapping peak AAS=2.50");
    expect(c13.forecast_unit).toBe("AAS");
    expect(c13.forecast_current_value).toBe(2.5);
    expect(c13.forecast_limit_value).toBeNull();
    expect(c13.forecast_soft_limit_value).toBeNull();
    expect(c13.forecast).not.toBeNull();
    expect(c13.forecast!.data_quality).toBe("insufficient");
    expect(c13.forecast!.days_to_limit_p50).toBeNull();
    expect(c13.forecast!.observed_points).toHaveLength(3);
    expect(c13.forecast!.projected_points).toEqual([]);
    expect(c13.forecast!.confidence_note).toContain("vCPU count unavailable");
  });

  test("W5 failsafeBlindSpot requires known max_mxid_age and does not trigger when max_mxid_age is null", () => {
    const missingMxid = evaluateCliffsAndWalls({
      ...baseInput,
      snapshots: {
        ...baseInput.snapshots,
        multixact_members_bytes: 4.5 * GIB,
        max_mxid_age: null,
      },
    });
    const w5Null = missingMxid.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5Null.precursors).toEqual([]);
    expect(w5Null.summary).not.toContain("Failsafe blind spot");

    const highMxid = evaluateCliffsAndWalls({
      ...baseInput,
      snapshots: {
        ...baseInput.snapshots,
        multixact_members_bytes: 4.5 * GIB,
        max_mxid_age: 500_000_000,
      },
    });
    const w5High = highMxid.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5High.precursors).toEqual([]);
    expect(w5High.summary).not.toContain("Failsafe blind spot");

    // PG19 eliminates member-space exhaustion but still warns/criticals on 32-bit MXID age
    const pg19Warn = evaluateCliffsAndWalls({
      ...baseInput,
      pg_version: "19.0",
      snapshots: {
        ...baseInput.snapshots,
        max_mxid_age: 1_200_000_000,
      },
    });
    const w5Pg19Warn = pg19Warn.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5Pg19Warn.status).toBe("warning");
    expect(w5Pg19Warn.evidence.max_mxid_age).toBe(1_200_000_000);
    expect(w5Pg19Warn.summary).toContain("1200M");

    const pg19Crit = evaluateCliffsAndWalls({
      ...baseInput,
      pg_version: "19.0",
      snapshots: {
        ...baseInput.snapshots,
        max_mxid_age: 1_700_000_000,
      },
    });
    const w5Pg19Crit = pg19Crit.items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5Pg19Crit.status).toBe("critical");
    expect(w5Pg19Crit.evidence.max_mxid_age).toBe(1_700_000_000);
    expect(w5Pg19Crit.summary).toContain("1700M");
  });

  test("W11 escalates status from forecast runway while preserving OidGenLock critical and static 100M/1B/3B floors", () => {
    const evalW11 = (snapshots: CliffsEvaluationInput["snapshots"], toastSeries?: number[]) => {
      const rep = evaluateCliffsAndWalls({
        source: "monitoring_v4",
        pg_version: "17.6",
        platform: "self_hosted",
        settings: {},
        snapshots,
        series: toastSeries ? { max_toast_reltuples: makeDailySeries(toastSeries) } : undefined,
      });
      return rep.items.find((i) => i.id === "W11_toast_oid_exhaustion")!;
    };

    // Static floors without series are preserved
    expect(evalW11({ max_toast_reltuples: 50_000_000 }).status).toBe("safe");
    expect(evalW11({ max_toast_reltuples: 150_000_000 }).status).toBe("watch");
    expect(evalW11({ max_toast_reltuples: 1_200_000_000 }).status).toBe("warning");
    expect(evalW11({ max_toast_reltuples: 3_100_000_000 }).status).toBe("critical");
    expect(evalW11({ max_toast_reltuples: 50_000_000, wait_oid_gen_aas: 0.6 }).status).toBe("critical");

    // 900M (<1B static watch) growing +40M/day -> ~85d runway -> escalates to warning
    const warnSeries = Array.from({ length: 20 }, (_, i) => 140_000_000 + i * 40_000_000);
    const w11Warn = evalW11({ max_toast_reltuples: 900_000_000 }, warnSeries);
    expect(w11Warn.forecast!.days_to_limit_p50!).toBeLessThanOrEqual(90);
    expect(w11Warn.status).toBe("warning");

    // 2B (<3B static warning) growing +100M/day -> ~23d runway -> escalates to critical
    const critSeries = Array.from({ length: 20 }, (_, i) => 100_000_000 + i * 100_000_000);
    const w11Crit = evalW11({ max_toast_reltuples: 2_000_000_000 }, critSeries);
    expect(w11Crit.forecast!.days_to_limit_p50!).toBeLessThanOrEqual(30);
    expect(w11Crit.status).toBe("critical");

    // 3.9B (<98% static critical) growing +100M/day -> ~4d runway -> escalates to firing
    const fireSeries = Array.from({ length: 20 }, (_, i) => 2_000_000_000 + i * 100_000_000);
    const w11Fire = evalW11({ max_toast_reltuples: 3_900_000_000 }, fireSeries);
    expect(w11Fire.forecast!.days_to_limit_p50!).toBeLessThanOrEqual(7);
    expect(w11Fire.status).toBe("firing");
  });
});

describe("Cliffs & Walls v3 Smart Forecast, rules, and CLI renderer parity", () => {
  test("isCalendarCapped enforces the 120d imminent floor vs 121d cap boundary on W9", () => {
    expect(isCalendarCapped(120, 40)).toBe(false);
    expect(isCalendarCapped(121, 40)).toBe(true);
    expect(isCalendarCapped(180, 180)).toBe(false);
    expect(isCalendarCapped(181, 180)).toBe(true);

    const runBoundary = (targetDays: number) => {
      const slope = (80 * GIB) / targetDays;
      return evaluateCliffsAndWalls({
        source: "monitoring_v4",
        pg_version: "17.6",
        platform: "self_hosted",
        settings: {},
        snapshots: {
          pg_wal_bytes: 20 * GIB,
          host_disk_free_bytes: 80 * GIB,
          inactive_replication_slots: 0,
          max_slot_wal_lag_bytes: 0,
        },
        series: {
          pg_wal_bytes: Array.from({ length: 11 }, (_, d) => ({
            ts: BASE_TS + d * DAY_MS,
            value: 20 * GIB - (10 - d) * slope,
          })),
        },
      });
    };

    const rep120 = runBoundary(120);
    const w9_120 = rep120.items.find((i) => i.id === "W9_wal_slot_disk")!;
    expect(w9_120.forecast?.horizon_cap_days).toBe(40);
    expect(w9_120.forecast?.days_to_limit_p50).toBe(120);
    expect(w9_120.forecast?.calendar_capped).toBe(false);
    expect(isRunwaySuppressedByCap(w9_120.forecast)).toBe(false);
    expect(w9_120.forecast?.breach_date_p50).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    expect(w9_120.status).toBe("warning");
    expect(rep120.summary.soonest_breach_id).toBe("W9_wal_slot_disk");

    const rep121 = runBoundary(121);
    const w9_121 = rep121.items.find((i) => i.id === "W9_wal_slot_disk")!;
    expect(w9_121.forecast?.horizon_cap_days).toBe(40);
    expect(w9_121.forecast?.days_to_limit_p50).toBe(121);
    expect(w9_121.forecast?.calendar_capped).toBe(true);
    expect(isRunwaySuppressedByCap(w9_121.forecast)).toBe(true);
    expect(w9_121.forecast?.breach_date_p50).toBeNull();
    expect(w9_121.status).toBe("safe");
    expect(rep121.summary.soonest_breach_id).toBeNull();
  });

  test("wide_cone_suppressed suppresses p10 date and blocks p10 escalation on noisy series", () => {
    const vals = Array.from({ length: 65 }, (_, i) => Math.max(1, 20 + i * 0.4 + (i % 2 === 0 ? 10 : -10)));
    const lastVal = vals[vals.length - 1];
    const rep = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: {},
      snapshots: {
        top_int4_headroom: [
          {
            schema: "public",
            sequence: "synth_events_id_seq",
            table: "public.synth_events",
            column: "id",
            col_type: "int4",
            last_value: Math.round((lastVal / 100) * 2_147_483_647),
            max_value: 2_147_483_647,
            used_pct: lastVal,
          },
        ],
      },
      series: { top_int4_used_pct: makeDailySeries(vals) },
    });
    const w3 = rep.items.find((i) => i.id === "W3_int4_pk_sequence")!;
    expect(w3.forecast?.data_quality).toBe("high");
    expect(w3.forecast?.calendar_capped).toBe(false);
    expect(w3.forecast?.wide_cone_suppressed).toBe(true);
    expect(w3.forecast?.p10_suppressed).toBe(true);
    expect(w3.forecast?.breach_date_p10).toBeNull();
    expect(w3.status).toBe("warning");
  });

  test("weekly_peak_envelope handles periodic_load (W6/C8) with 28d minimum and horizon caps", () => {
    const monTs = Date.UTC(2026, 0, 5);
    const dowWave = [-120, 60, 85, 100, 80, 45, -110];
    const pts28 = Array.from({ length: 28 }, (_, d) => {
      const ts = monTs + d * DAY_MS;
      return { ts, value: 450 + 4 * d + dowWave[new Date(ts).getUTCDay()] };
    });
    const res = forecastTimeToLimit(pts28, {
      limit: 1000,
      aggregation: "max",
      metricClass: "periodic_load",
      checkId: "W6",
      minDaysForForecast: 28,
      includeConePoints: true,
    });
    expect(res.model_name).toBe("weekly_peak_envelope");
    expect(res.metric_class).toBe("periodic_load");
    expect(res.data_quality).toBe("medium");
    expect(res.seasonal_adjusted).toBe(true);
    expect(res.wide_cone_suppressed).toBe(false);

    const ptsShort = pts28.slice(0, 25);
    const resShort = forecastTimeToLimit(ptsShort, {
      limit: 1000,
      aggregation: "max",
      metricClass: "periodic_load",
      checkId: "C8",
      minDaysForForecast: 28,
    });
    expect(resShort.model_name).toBe("weekly_peak_envelope");
    expect(resShort.data_quality).toBe("insufficient");
  });

  test("W4 sawtooth_cycle detects bounded freeze cadence <7d and adds Aggressive freeze cadence precursor", () => {
    const sawPts = makeDailySeries(Array.from({ length: 30 }, (_, d) => 50_000_000 + (d % 5) * 37_500_000));
    const rep = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: { autovacuum_freeze_max_age: 200_000_000, vacuum_failsafe_age: 1_600_000_000 },
      snapshots: { max_xid_age: 162_500_000, max_xid_db: "synth_app" },
      series: { max_xid_age: sawPts },
    });
    const w4 = rep.items.find((i) => i.id === "W4_xid_wraparound")!;
    expect(w4.forecast?.model_name).toBe("sawtooth_cycle");
    expect(w4.forecast?.freeze_gap_days).toBe(5);
    expect(w4.forecast?.days_to_limit_p50).toBeNull();
    expect(w4.status).toBe("watch");
    const prec = w4.precursors.find((p) => p.name === "Aggressive freeze cadence");
    expect(prec).toBeDefined();
    expect(prec!.triggered).toBe(true);
    expect(prec!.current).toBe("5d");
    expect(prec!.threshold).toBe("<7d");
  });

  test("W1 distinguishes 2-drop rate_ensemble from 3+ drop retention_envelope and creeping_retention", () => {
    // 2-drop manual cleanup -> rate_ensemble
    const twoDrop: number[] = [];
    let y2 = 10 * TIB;
    for (let d = 0; d < 90; d++) {
      if (d === 30 || d === 60) y2 -= 1.5 * TIB;
      else if (d > 0) y2 += 50 * GIB;
      twoDrop.push(y2);
    }
    const resTwo = forecastTimeToLimit(makeDailySeries(twoDrop), {
      limit: 32 * TIB,
      aggregation: "last",
      metricClass: "cumulative_storage",
      checkId: "W1",
      minDaysForForecast: 14,
    });
    expect(resTwo.model_name).toBe("rate_ensemble");

    // 3+ drop flat retention -> retention_envelope
    const flatRet = Array.from({ length: 40 }, (_, d) => (d % 2 === 0 ? 10 * TIB : 10.5 * TIB));
    const resFlat = forecastTimeToLimit(makeDailySeries(flatRet), {
      limit: 32 * TIB,
      aggregation: "last",
      metricClass: "cumulative_storage",
      checkId: "W1",
      minDaysForForecast: 14,
    });
    expect(resFlat.model_name).toBe("retention_envelope");
    expect(resFlat.days_to_limit_p50).toBeNull();

    // 5-drop creeping retention -> creeping_retention
    const creep: number[] = [];
    let yc = 10 * TIB;
    for (let d = 0; d < 75; d++) {
      if (d > 0 && d % 14 === 0) yc -= 500 * GIB;
      else if (d > 0) yc += (60 + (((d * 13) % 5) - 2)) * GIB;
      creep.push(yc);
    }
    const resCreep = forecastTimeToLimit(makeDailySeries(creep), {
      limit: 18 * TIB,
      aggregation: "last",
      metricClass: "cumulative_storage",
      checkId: "W1",
      minDaysForForecast: 14,
      includeConePoints: true,
    });
    expect(resCreep.model_name).toBe("creeping_retention");
    expect(resCreep.days_to_limit_p50).not.toBeNull();
  });

  test("enforces PG>=16 reserved_connections guard, W9 null max_slot_wal_keep_size guard, and W5 PG19 unmeasured unknown", () => {
    // PG15 ignores reserved_connections; PG16 subtracts it
    const pg15 = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "15.10",
      platform: "self_hosted",
      settings: { max_connections: 100, reserved_connections: 10, superuser_reserved_connections: 3 },
      snapshots: { total_connections: 50 },
    }).items.find((i) => i.id === "W6_max_connections")!;
    expect(pg15.limit_value).toBe(97);

    const pg16 = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "16.9",
      platform: "self_hosted",
      settings: { max_connections: 100, reserved_connections: 10, superuser_reserved_connections: 3 },
      snapshots: { total_connections: 50 },
    }).items.find((i) => i.id === "W6_max_connections")!;
    expect(pg16.limit_value).toBe(87);

    // W9 omitted max_slot_wal_keep_size stays "unknown" and does not trigger unlimited guard
    const w9Null = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: {},
      snapshots: { pg_wal_bytes: 5 * GIB, host_disk_free_bytes: 200 * GIB, inactive_replication_slots: 1, max_slot_wal_lag_bytes: 2 * GIB },
    }).items.find((i) => i.id === "W9_wal_slot_disk")!;
    const guardPrec = w9Null.precursors.find((p) => p.name === "max_slot_wal_keep_size guard")!;
    expect(guardPrec.current).toBe("unknown");
    expect(guardPrec.triggered).toBe(false);

    // W5 on PG19 with both members and mxid age unmeasured reports "unknown"
    const w5Pg19Unmeasured = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "19.0",
      platform: "self_hosted",
      settings: {},
      snapshots: {},
    }).items.find((i) => i.id === "W5_multixact_members")!;
    expect(w5Pg19Unmeasured.status).toBe("unknown");
  });

  test("C10 evaluates blocked wait, overdue factor, and 7d aggressive autovacuum tiers", () => {
    const evalC10 = (snapshots: CliffsEvaluationInput["snapshots"]) =>
      evaluateCliffsAndWalls({
        source: "monitoring_v4",
        pg_version: "17.6",
        platform: "self_hosted",
        settings: {},
        snapshots: {
          autovacuum_active_workers: 1,
          autovacuum_max_workers: 6,
          autovacuum_blocked_count: 0,
          autovacuum_max_overdue_factor: 1.0,
          ...snapshots,
        },
      }).items.find((i) => i.id === "C10_autovacuum_saturation")!;

    expect(evalC10({ aggressive_autovacuum_7d_hours: 7 }).status).toBe("watch");
    expect(evalC10({ aggressive_autovacuum_7d_hours: 26 }).status).toBe("warning");
    expect(evalC10({ autovacuum_max_overdue_factor: 6.0 }).status).toBe("warning");
    const crit = evalC10({
      aggressive_autovacuum_7d_hours: 52,
      aggressive_autovacuum_max_run_hours: 14,
      aggressive_autovacuum_phase3_share: 0.72,
    });
    expect(crit.status).toBe("critical");
    expect(crit.precursors.some((p) => p.name === "Aggressive autovacuum (7d)" && p.triggered)).toBe(true);
    expect(crit.precursors.some((p) => p.name === "Phase 3 index-vacuum share" && p.triggered)).toBe(true);
    expect(
      evalC10({ autovacuum_blocked_count: 1, autovacuum_blocked_max_wait_sec: 360 }).status,
    ).toBe("firing");
  });

  test("C11 fires on active autovacuum-blocked DDL/REINDEX and formats waits >=120m as hours (e.g. 17.7h)", () => {
    // 63,720,000 ms = 1062m = 17.7h
    const longActive = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: { lock_timeout_ms: 2500, deadlock_timeout_ms: 1000 },
      snapshots: {
        autovacuum_ddl_blocked_active_ms: 63_720_000,
        autovacuum_ddl_blocked_active_mode: "AccessExclusiveLock",
      },
    }).items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(longActive.status).toBe("firing");
    expect(longActive.summary).toContain("17.7h");
    expect(longActive.summary).not.toContain("1062m");
    const prec = longActive.precursors.find((p) => p.name === "Autovacuum-blocked DDL/REINDEX wait")!;
    expect(prec.current).toBe("17.7h");

    // 7,200,000 ms = 120m -> 2.0h; 720,000 ms = 12m -> 12m
    const exact120m = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: { lock_timeout_ms: 2500, deadlock_timeout_ms: 1000 },
      snapshots: { autovacuum_ddl_blocked_max_7d_ms: 7_200_000 },
    }).items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(exact120m.status).toBe("watch");
    expect(exact120m.summary).toContain("2.0h");

    const short12m = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: { lock_timeout_ms: 2500, deadlock_timeout_ms: 1000 },
      snapshots: {
        autovacuum_ddl_blocked_active_ms: 720_000,
        autovacuum_ddl_blocked_active_mode: "ShareLock",
      },
    }).items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(short12m.status).toBe("firing");
    expect(short12m.summary).toContain("12m");

    // Missing lock_timeout/deadlock_timeout render as "n/a", never "n/ams"
    const nullTimeouts7d = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: {},
      snapshots: { autovacuum_ddl_blocked_max_7d_ms: 900_000 },
    }).items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(nullTimeouts7d.status).toBe("watch");
    expect(nullTimeouts7d.summary).toContain("lock_timeout=n/a, deadlock_timeout=n/a");
    expect(nullTimeouts7d.summary).not.toContain("n/ams");

    // Non-conflicting RowExclusiveLock does not fire
    const rowExcl = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "self_hosted",
      settings: { lock_timeout_ms: 2500, deadlock_timeout_ms: 1000 },
      snapshots: {
        autovacuum_ddl_blocked_active_ms: 900_000,
        autovacuum_ddl_blocked_active_mode: "RowExclusiveLock",
      },
    }).items.find((i) => i.id === "C11_lock_timeout_pileup")!;
    expect(rowExcl.status).toBe("safe");
  });

  test("render.ts suppresses capped dates, hides p10 with wide-cone note, and prints model_badge on inspect", () => {
    const baseItem = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "aws_rds",
      settings: {},
      snapshots: { total_db_bytes: 20 * TIB },
    }).items.find((i) => i.id === "W1_total_storage")!;

    const cappedItem: CliffAssessmentItem = {
      ...baseItem,
      status: "watch",
      forecast: {
        history_days: 260,
        regime_days: 260,
        sample_count: 260,
        granularity: "daily",
        model_name: "rate_ensemble",
        metric_class: "cumulative_wall",
        horizon_cap_days: 900,
        calendar_capped: true,
        wide_cone_suppressed: false,
        p10_suppressed: true,
        model_badge: "Smart forecast",
        model_explanation: "Blends recent and full-history growth.",
        changepoint_detected: false,
        changepoint_date: null,
        seasonal_adjusted: false,
        data_quality: "high",
        slope_per_day: 20 * GIB,
        days_to_limit_p10: 1400,
        days_to_limit_p50: 2100,
        days_to_limit_p90: 2900,
        breach_date_p10: null,
        breach_date_p50: null,
        breach_date_p90: null,
        days_to_soft_limit_p50: 950,
        soft_breach_date_p50: null,
        confidence_note: "Projected breach exceeds the 900d horizon cap.",
      },
    };
    const cappedReport = evaluateCliffsAndWalls({
      source: "monitoring_v4",
      pg_version: "17.6",
      platform: "aws_rds",
      settings: {},
      snapshots: { total_db_bytes: 20 * TIB },
    });
    cappedReport.items = [cappedItem];
    const tableOut = renderCliffsReport(cappedReport, { includeSafe: true });
    expect(tableOut).toContain("Long runway (>2y)");
    expect(tableOut).not.toContain("2100d");

    const cappedInspect = renderCliffInspect(cappedItem);
    expect(cappedInspect).toContain("Model: Smart forecast — Blends recent and full-history growth.");
    expect(cappedInspect).toContain("Hard wall crossing: Long runway (>2y)");
    expect(cappedInspect).toContain("Action threshold (start work): Long runway (>2y)");
    expect(cappedInspect).not.toContain("~950d");
    expect(cappedInspect).not.toContain("p10=");
    expect(cappedInspect).not.toContain("null");

    // Soft threshold inside horizon cap (132d <= 154d) displays concrete ~132d even when hard wall is capped
    const softInsideCapItem: CliffAssessmentItem = {
      ...cappedItem,
      forecast: {
        ...cappedItem.forecast!,
        horizon_cap_days: 154,
        calendar_capped: true,
        days_to_limit_p50: 420,
        days_to_soft_limit_p50: 132,
        soft_breach_date_p50: null,
      },
    };
    const softInsideOut = renderCliffInspect(softInsideCapItem);
    expect(softInsideOut).toContain("Hard wall crossing: Beyond 5m window");
    expect(softInsideOut).toContain("Action threshold (start work): ~132d");
    expect(softInsideOut).not.toContain("Action threshold (start work): Beyond 5m window");

    // Duplicate explanation equal to confidence_note is omitted on the Model: line
    const dupExplainItem: CliffAssessmentItem = {
      ...cappedItem,
      forecast: {
        ...cappedItem.forecast!,
        model_explanation: "Steady pace across 44 days of history",
        confidence_note: "Steady pace across 44 days of history",
      },
    };
    const dupOut = renderCliffInspect(dupExplainItem);
    expect(dupOut).toContain("  Model: Smart forecast\n");
    expect(dupOut).not.toContain("Model: Smart forecast — Steady pace");

    const wideConeItem: CliffAssessmentItem = {
      ...baseItem,
      status: "warning",
      forecast: {
        ...cappedItem.forecast!,
        horizon_cap_days: 365,
        calendar_capped: false,
        wide_cone_suppressed: true,
        p10_suppressed: true,
        days_to_limit_p10: 22,
        days_to_limit_p50: 110,
        days_to_limit_p90: 320,
        breach_date_p10: null,
        breach_date_p50: "2027-04-01",
        breach_date_p90: "2027-10-28",
        days_to_soft_limit_p50: 45,
        soft_breach_date_p50: "2027-01-26",
        model_badge: "Weekly peak envelope",
        model_explanation: "Tracks weekly peak load across 4+ full weeks.",
      },
    };
    const wideTable = renderCliffsReport({ ...cappedReport, items: [wideConeItem] }, { includeSafe: true });
    expect(wideTable).toContain("~110d");
    expect(wideTable).not.toContain("22–320d");

    const wideInspect = renderCliffInspect(wideConeItem);
    expect(wideInspect).toContain("Model: Weekly peak envelope");
    expect(wideInspect).toContain("p50=110d (2027-04-01)");
    expect(wideInspect).not.toContain("p10=");
    expect(wideInspect).toContain("Earliest (p10) date hidden: uncertainty band is too wide for a reliable early bound.");
  });

  test("calendar_capped forecasts never leak calendar dates in breach_date_* or compound_growth", () => {
    for (const fxName of ["rds-pg17-pressure", "pg19-upgraded-clean"] as const) {
      const rep = evaluateCliffsAndWalls(CLIFFS_FIXTURES[fxName].input);
      const cappedItems = rep.items.filter((i) => i.forecast?.calendar_capped === true);
      expect(cappedItems.length).toBeGreaterThan(0);
      for (const item of cappedItems) {
        const f = item.forecast!;
        expect(f.breach_date_p10).toBeNull();
        expect(f.breach_date_p50).toBeNull();
        expect(f.breach_date_p90).toBeNull();
        expect(f.soft_breach_date_p50).toBeNull();
        if (f.compound_growth) {
          expect(f.compound_growth.breach_date).toBeNull();
          expect(f.compound_growth.days_to_limit).toBeNull();
        }
      }
    }

    // Main forecastTimeToLimit cumulative_wall path (non-W1/W2): compound_growth retains rate/doubling
    // while nulling breach_date and days_to_limit when calendar_capped === true
    const expSeries = makeDailySeries(
      Array.from({ length: 60 }, (_, d) => Math.round(200_000_000 * Math.pow(1.004, d))),
    );
    const cappedMain = forecastTimeToLimit(expSeries, {
      limit: 2 ** 31,
      aggregation: "last",
      metricClass: "cumulative_wall",
      checkId: "W3",
      minDaysForForecast: 14,
    });
    expect(cappedMain.model_name).toBe("drift_rw");
    expect(cappedMain.calendar_capped).toBe(true);
    expect(cappedMain.breach_date_p50).toBeNull();
    expect(cappedMain.compound_growth).not.toBeNull();
    expect(cappedMain.compound_growth!.daily_growth_pct).toBeGreaterThan(0);
    expect(cappedMain.compound_growth!.doubling_days).toBeGreaterThan(0);
    expect(cappedMain.compound_growth!.breach_date).toBeNull();
    expect(cappedMain.compound_growth!.days_to_limit).toBeNull();
  });

  test("rate_ensemble eliminates MC zero-floor/half-normal bias and emits smooth early W1 cone knots", () => {
    const deltas = [
      1.1, 0.8, 0.9, -0.7, -1.0, -0.8, 1.3, 1.0, 0.7, -1.1,
      -0.8, 0.6, 1.2, 0.8, -0.9, -1.2, -0.6, 0.9, 1.1, 0.6,
      -1.0, -0.8, 0.5, 1.1, 0.9, -0.8, -1.1, 0.7, 1.0, 0.8,
      -0.9, -0.9, 0.6, 1.1, 0.7, -1.0, -0.7, 0.8, 0.9, -0.9,
      -0.6, 0.8, 0.9, 0.5,
    ];
    const values: number[] = [6 * TIB];
    for (const d of deltas) {
      values.push(Math.max(1.5 * TIB, values[values.length - 1] + (d - 0.07) * 1.4 * TIB));
    }
    const res = forecastTimeToLimit(makeDailySeries(values), {
      limit: 64 * TIB,
      aggregation: "last",
      metricClass: "cumulative_storage",
      checkId: "W1",
      minDaysForForecast: 14,
      includeConePoints: true,
    });
    expect(res.model_name).toBe("rate_ensemble");
    expect(res.slope_per_day!).toBeGreaterThan(150 * GIB);
    const yNow = values[values.length - 1];
    const endTs = BASE_TS + (values.length - 1) * DAY_MS;
    const earlyOffsets = res.projected_points!.slice(0, 5).map((p) => Math.round((p.ts - endTs) / DAY_MS));
    expect(earlyOffsets).toEqual([0, 5, 10, 15, 20]);
    const proj90 = res.projected_points!.find((p) => Math.round((p.ts - endTs) / DAY_MS) >= 90)!;
    const d90 = Math.round((proj90.ts - endTs) / DAY_MS);
    const ratio90 = (proj90.p50 - yNow) / Math.max(1, res.slope_per_day! * d90);
    expect(ratio90).toBeGreaterThan(0.75);
    expect(ratio90).toBeLessThan(1.3);
  });

  test("Newey-West multi-lag variance guards mean-reverting flat whipsaw as stationary Steady usage", () => {
    const vals: number[] = [4.6 * TIB];
    for (let i = 1; i < 45; i++) {
      let d = 0.02 * TIB;
      if (i === 11) d = -1.6 * TIB;
      else if (i === 26) d = -1.7 * TIB;
      else if (i % 4 === 0) d = 0.72 * TIB;
      else if (i % 4 === 2) d = -0.58 * TIB;
      vals.push(Math.round(Math.max(1.2 * TIB, vals[i - 1] + d)));
    }
    const res = forecastTimeToLimit(makeDailySeries(vals), {
      limit: 16 * TIB,
      aggregation: "last",
      metricClass: "cumulative_storage",
      checkId: "W1",
      minDaysForForecast: 14,
      includeConePoints: true,
    });
    expect(res.model_name).toBe("rate_ensemble");
    expect(res.model_badge).toBe("Steady usage");
    expect(res.slope_per_day).toBe(0);
    expect(res.days_to_limit_p50).toBeNull();
    expect(res.wide_cone_suppressed).toBe(false);
    const endTs = BASE_TS + (vals.length - 1) * DAY_MS;
    const p90 = res.projected_points!.find((p) => Math.round((p.ts - endTs) / DAY_MS) >= 90)!;
    expect(p90.p90 - p90.p10).toBeLessThan(6 * TIB);
    expect(p90.p10).toBeGreaterThan(1 * TIB);
  });

  test("slow-growth noisy MC p50 stays within 15% of linear (limit - current)/slope", () => {
    const noise = [
      140, 120, 90, -110, -130, -90, 150, 110, 80, -120,
      -100, 70, 130, 95, -105, -135, -75, 115, 125, 85,
      -115, -95, 65, 125, 105, -95, -125, 85, 115, 95,
      -105, -100, 75, 125, 85, -110, -80, 95, 105, -100,
      -70, 95, 105, 60,
    ];
    const meanN = noise.reduce((a, b) => a + b, 0) / noise.length;
    const values: number[] = [10 * TIB];
    for (const n of noise) {
      values.push(values[values.length - 1] + (20 + 1.4 * (n - meanN)) * GIB);
    }
    const yNow = values[values.length - 1];
    const limit = 24 * TIB;
    const res = forecastTimeToLimit(makeDailySeries(values), {
      limit,
      aggregation: "last",
      metricClass: "cumulative_storage",
      checkId: "W1",
      minDaysForForecast: 14,
      includeConePoints: true,
    });
    expect(res.model_name).toBe("rate_ensemble");
    expect(res.days_to_limit_p50).not.toBeNull();
    const linearDays = (limit - yNow) / res.slope_per_day!;
    const relErr = Math.abs(res.days_to_limit_p50! - linearDays) / linearDays;
    expect(relErr).toBeLessThan(0.15);
  });

  test("cli/bin/postgres-ai.ts and cli/lib/mcp-server.ts contain zero static value imports of cliffs", () => {
    const transpiler = new Bun.Transpiler({ loader: "ts" });
    for (const rel of ["../bin/postgres-ai.ts", "../lib/mcp-server.ts"]) {
      const fullPath = resolve(import.meta.dir, rel);
      const src = readFileSync(fullPath, "utf8").replace(/^#!.*\n/, "");
      const staticCliffs = transpiler
        .scanImports(src)
        .filter((i) => i.path.includes("cliffs") && i.kind === "import-statement");
      expect({ file: rel, staticCliffs }).toEqual({ file: rel, staticCliffs: [] });
    }
  });
});
