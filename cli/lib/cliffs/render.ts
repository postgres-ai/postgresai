/**
 * Clean, scannable terminal renderers for `npx pgai cliffs`.
 */

import type {
  CliffAssessmentItem,
  CliffsReport,
  ItemStatus,
  UpgradeSimulationReport,
} from "./types";
import { isRunwaySuppressedByCap } from "./evaluator";
import { isCalendarCapped } from "./forecast";
import { formatUtcTimestamp, type MonitoringCliffsReport } from "./monitoring";

const WIDE_CONE_SUPPRESSED_NOTE =
  "Earliest (p10) date hidden: uncertainty band is too wide for a reliable early bound.";

function formatCappedRunway(horizonCapDays: number | null | undefined): string {
  const days = horizonCapDays ?? 30;
  if (days >= 730) return `Long runway (>${Math.floor(days / 365)}y)`;
  if (days >= 365) return "Long runway (>1y)";
  if (days >= 60) return `Beyond ${Math.floor(days / 30)}m window`;
  if (days < 2) return `Beyond ${Math.max(1, Math.floor(days * 24))}h window`;
  return `Beyond ${Math.max(1, Math.floor(days))}d window`;
}

function pad(s: string, width: number): string {
  return s.length >= width ? s : s + " ".repeat(width - s.length);
}

const STATUS_BADGE: Record<ItemStatus, string> = {
  firing: "FIRING  ",
  critical: "CRITICAL",
  armed: "ARMED   ",
  warning: "WARNING ",
  watch: "WATCH   ",
  safe: "SAFE    ",
  unknown: "UNKNOWN ",
};

function formatRunway(item: CliffAssessmentItem): string {
  const f = item.forecast;
  if (!f) {
    if (item.predictability_class === "C") {
      const trig = item.precursors.filter((p) => p.triggered).length;
      return trig > 0 ? `${trig} trigger(s) active` : "trigger-based";
    }
    if (item.predictability_class === "D") return "instant rule";
    return "no history";
  }
  if (f.days_to_limit_p50 === 0) return "BREACHED";
  if (f.days_to_limit_p50 === null) {
    if (f.data_quality === "insufficient") {
      const req = f.min_days_required ?? 7;
      if (f.granularity === "hourly" || req < 1) {
        return `<${Math.max(1, Math.round(req * 24))}h data`;
      }
      return `<${req}d data (${f.regime_days}d)`;
    }
    if (f.model_name === "sawtooth_cycle") return "bounded freeze cycle";
    return "flat/declining";
  }
  if (isRunwaySuppressedByCap(f)) return formatCappedRunway(f.horizon_cap_days);
  if (f.days_to_limit_p50 >= 3650) return ">10y";
  if (f.days_to_limit_p50 < 2) {
    const hrs = Math.max(1, Math.round(f.days_to_limit_p50 * 24));
    return `~${hrs}h (${f.days_to_limit_p50}d)`;
  }
  if (f.p10_suppressed || f.wide_cone_suppressed) {
    return `~${f.days_to_limit_p50}d`;
  }
  const range =
    f.days_to_limit_p10 !== null && f.days_to_limit_p90 !== null && f.days_to_limit_p10 !== f.days_to_limit_p90
      ? ` (${f.days_to_limit_p10}–${f.days_to_limit_p90}d)`
      : f.days_to_limit_p10 !== null && f.days_to_limit_p10 !== f.days_to_limit_p50
        ? ` (>=${f.days_to_limit_p10}d)`
        : "";
  return `~${f.days_to_limit_p50}d${range}`;
}

export function renderCliffsReport(
  report: CliffsReport | MonitoringCliffsReport,
  opts?: { includeSafe?: boolean },
): string {
  const lines: string[] = [];
  const t = report.target;
  const s = report.summary;
  const monReport = report as MonitoringCliffsReport;

  lines.push(
    `Cliffs & Walls  |  Postgres ${t.pg_version}  |  Platform: ${t.platform}  |  Source: ${report.source} (${t.history_days}d history)`,
  );
  if (monReport.is_historical_snapshot && (monReport.snapshot_note || monReport.data_as_of_ms)) {
    lines.push(
      monReport.snapshot_note ??
        `Historical snapshot · last scrape ${formatUtcTimestamp(monReport.data_as_of_ms!)}`,
    );
  }
  lines.push(
    `Summary: ${s.firing} firing · ${s.critical} critical · ${s.armed} armed · ${s.warning} warning · ${s.watch} watch · ${s.safe} safe · ${s.unknown} unknown`,
  );
  if (s.soonest_breach_id && s.soonest_breach_days_p50 !== null) {
    const eta =
      s.soonest_breach_days_p50 <= 0
        ? "BREACHED"
        : `in ~${s.soonest_breach_days_p50} days (p50)`;
    lines.push(`Soonest projected limit: ${s.soonest_breach_id} ${eta}`);
  }
  lines.push("");

  const visible = opts?.includeSafe
    ? report.items
    : report.items.filter((i) => i.status !== "safe" && i.status !== "unknown");

  if (visible.length === 0) {
    if (s.safe === 0 && s.unknown === report.items.length) {
      lines.push("No metrics collected yet (all items UNKNOWN). Check monitoring access or pass --all.");
    } else {
      lines.push("All measured walls and cliffs are currently SAFE. Pass --all to view every item.");
    }
    return lines.join("\n");
  }

  const rows = visible.map((i) => [
    STATUS_BADGE[i.status],
    i.kind === "wall" ? "WALL " : "CLIFF",
    i.predictability_class,
    i.id,
    i.utilization_pct !== null ? `${i.utilization_pct.toFixed(1)}%` : "—",
    formatRunway(i),
    i.title,
  ]);

  const wId = Math.max(4, ...rows.map((r) => r[3].length));
  const wUtil = Math.max(5, ...rows.map((r) => r[4].length));
  const wRun = Math.max(12, ...rows.map((r) => r[5].length));

  lines.push(
    `${pad("STATUS", 8)}  ${pad("KIND", 5)}  CLS  ${pad("ID", wId)}  ${pad("USED", wUtil)}  ${pad("RUNWAY / STATE", wRun)}  TITLE`,
  );
  lines.push("-".repeat(8 + 2 + 5 + 2 + 3 + 2 + wId + 2 + wUtil + 2 + wRun + 2 + 28));
  for (const r of rows) {
    lines.push(
      `${r[0]}  ${r[1]}  ${r[2]}    ${pad(r[3], wId)}  ${pad(r[4], wUtil)}  ${pad(r[5], wRun)}  ${r[6]}`,
    );
  }

  lines.push("");
  lines.push("Inspect any item:  pgai cliffs inspect <ID> [--project <id> | --db <url>]");
  lines.push("Simulate upgrade:  pgai cliffs simulate --upgrade-to 19 [--project <id> | --db <url>]");
  return lines.join("\n");
}

export function renderCliffInspect(item: CliffAssessmentItem): string {
  const lines: string[] = [];
  lines.push(`${item.id} — ${item.title}`);
  lines.push(
    `Status: ${item.status.toUpperCase()}  |  Kind: ${item.kind.toUpperCase()}  |  Class: ${item.predictability_class}  |  Category: ${item.category}`,
  );
  lines.push("");
  lines.push(item.summary);

  if (item.forecast) {
    const f = item.forecast;
    const capped = isRunwaySuppressedByCap(f);
    const hideP10 = Boolean(f.p10_suppressed || f.wide_cone_suppressed);
    lines.push("");
    lines.push("Forecast:");
    const sampleUnit = f.granularity === "hourly" ? "hourly samples" : "daily samples";
    lines.push(`  Data quality: ${f.data_quality} (${f.regime_days}d regime, ${f.sample_count} ${sampleUnit})`);
    const badge = f.model_badge?.trim();
    if (badge) {
      const explanation = f.model_explanation?.trim();
      const note = f.confidence_note?.trim();
      const showExplanation = Boolean(explanation && explanation !== note);
      lines.push(`  Model: ${badge}${showExplanation ? ` — ${explanation}` : ""}`);
    }
    if (f.days_to_limit_p50 !== null) {
      const crossingLabel = item.kind === "cliff" ? "Cliff threshold crossing" : "Hard wall crossing";
      if (f.days_to_limit_p50 <= 0) {
        lines.push(`  ${crossingLabel}: BREACHED (${f.breach_date_p50 ?? "now"})`);
      } else if (capped) {
        lines.push(`  ${crossingLabel}: ${formatCappedRunway(f.horizon_cap_days)}`);
      } else if (hideP10) {
        const p50Part = f.breach_date_p50
          ? `p50=${f.days_to_limit_p50}d (${f.breach_date_p50})`
          : `p50=${f.days_to_limit_p50}d`;
        const p90Part =
          f.days_to_limit_p90 !== null
            ? ` · p90=${f.days_to_limit_p90}d (${f.breach_date_p90 ?? "n/a"})`
            : "";
        lines.push(`  ${crossingLabel}: ${p50Part}${p90Part}`);
      } else {
        lines.push(
          `  ${crossingLabel}: p10=${f.days_to_limit_p10 ?? "n/a"}d (${f.breach_date_p10 ?? "n/a"}) · p50=${f.days_to_limit_p50}d (${f.breach_date_p50 ?? "n/a"}) · p90=${f.days_to_limit_p90 ?? "n/a"}d (${f.breach_date_p90 ?? "n/a"})`,
        );
      }
    }
    if (f.days_to_soft_limit_p50 !== null) {
      const softCapped = isCalendarCapped(f.days_to_soft_limit_p50, f.horizon_cap_days);
      const softText =
        f.days_to_soft_limit_p50 === 0
          ? "ALREADY CROSSED"
          : softCapped
            ? formatCappedRunway(f.horizon_cap_days)
            : f.soft_breach_date_p50
              ? `~${f.days_to_soft_limit_p50}d (${f.soft_breach_date_p50})`
              : `~${f.days_to_soft_limit_p50}d`;
      lines.push(`  Action threshold (start work): ${softText}`);
    }
    if (f.changepoint_detected && f.changepoint_date) {
      lines.push(`  Changepoint detected: ${f.changepoint_date} (fitting active regime only)`);
    }
    if (f.wide_cone_suppressed) {
      lines.push(`  Note: ${WIDE_CONE_SUPPRESSED_NOTE}`);
    }
    lines.push(`  Note: ${f.confidence_note}`);
  }

  if (item.precursors.length > 0) {
    lines.push("");
    lines.push("Precursors:");
    for (const p of item.precursors) {
      const mark = p.triggered ? "[TRIGGERED]" : "[ok]       ";
      lines.push(`  ${mark} ${p.name}: ${p.current} (threshold: ${p.threshold})${p.detail ? ` — ${p.detail}` : ""}`);
    }
  }

  if (item.reclaim_simulation) {
    const sim = item.reclaim_simulation;
    lines.push("");
    lines.push(
      `Buy runway simulation (total reclaimable: ${(sim.total_reclaimable_bytes / 1024 ** 3).toFixed(1)} GiB${sim.extra_runway_days_p50 ? `, +${sim.extra_runway_days_p50} days p50` : ""}):`,
    );
    for (const o of sim.options) {
      lines.push(
        `  - ${o.label}${o.extra_runway_days_p50 ? ` -> +${o.extra_runway_days_p50}d runway` : ""}`,
      );
    }
  }

  lines.push("");
  lines.push(`Postgres ${item.version_insight.pg_major} behavior:`);
  lines.push(`  ${item.version_insight.current_behavior}`);
  const upgrades = Object.entries(item.version_insight.upgrade_diffs).filter(
    ([v]) => Number(v) > item.version_insight.pg_major,
  );
  if (upgrades.length > 0) {
    lines.push("  Upgrade impact:");
    for (const [v, text] of upgrades) {
      lines.push(`    PG${v}: ${text}`);
    }
  }

  if (item.remediation.length > 0) {
    lines.push("");
    lines.push("Mitigation:");
    for (const step of item.remediation) {
      lines.push(`  - ${step}`);
    }
  }

  // Show named offender lists when present in evidence
  const offenderKeys = [
    ["top_indexed_tables", "Top indexed tables"],
    ["top_uuid_indexes", "Top UUID B-tree indexes"],
    ["top_wide_tables", "Widest tables (max attnum / dropped cols)"],
    ["top_largest_tables", "Largest tables"],
    ["top_sequences", "Top 4-byte sequences / columns"],
    ["invalid_indexes", "Invalid indexes"],
  ] as const;
  for (const [key, heading] of offenderKeys) {
    const arr = item.evidence[key];
    if (Array.isArray(arr) && arr.length > 0) {
      lines.push("");
      lines.push(`${heading}:`);
      for (const entry of arr.slice(0, 5)) {
        lines.push(`  - ${JSON.stringify(entry)}`);
      }
    }
  }

  return lines.join("\n");
}

export function renderUpgradeSimulation(sim: UpgradeSimulationReport): string {
  const lines: string[] = [];
  lines.push(`Upgrade simulation: Postgres ${sim.from_pg_major} -> Postgres ${sim.to_pg_major}`);
  const itemWord = sim.eliminated_count === 1 ? "wall or cliff" : "walls and cliffs";
  lines.push(`Impact: ${sim.eliminated_count} ${itemWord} eliminated · ${sim.improved_count} improved`);
  lines.push("");
  if (sim.diffs.length === 0) {
    lines.push("No cataloged walls or cliffs change between these versions.");
    return lines.join("\n");
  }
  for (const d of sim.diffs) {
    lines.push(`[${d.impact.toUpperCase()}] ${d.id} (${d.current_status}) — ${d.title}`);
    lines.push(`  ${d.explanation}`);
  }
  return lines.join("\n");
}
