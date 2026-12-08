/**
 * Shared machine tenant manager (#1378): when each tenant's daily checkup
 * report runs. A seeded minute of the day per tenant spreads the reports over
 * the day; the first one waits 3 minutes after the tenant started (matching
 * dedicated VM boxes' REPORTER_INITIAL_DELAY_SECONDS=180; REPORT_SCRIPT then
 * polls reporter.wait_ready for initial samples).
 * Pure: the manager runs what this picks, a few at a time.
 */
import { createHash } from "node:crypto";

export const FIRST_REPORT_AFTER_MS = 3 * 60_000;
const DAY_MS = 86_400_000;

/** The tenant's minute of the day (UTC), from its id. */
export const reportMinute = (tenantId: string): number =>
  createHash("sha256").update(tenantId).digest().readUInt32BE(0) % 1440;

/** Whether a tenant's report is due now. */
export function reportDue(o: { tenantId: string; startedAt: string | null | undefined; lastReportAt: string | null | undefined; now: number }): boolean {
  const started = o.startedAt ? Date.parse(o.startedAt) : NaN;
  if (!Number.isFinite(started) || o.now - started < FIRST_REPORT_AFTER_MS) return false;
  if (!o.lastReportAt) return true;
  const last = Date.parse(o.lastReportAt);
  // today's slot, or yesterday's before today's minute comes
  const dayStart = Math.floor(o.now / DAY_MS) * DAY_MS;
  let slot = dayStart + reportMinute(o.tenantId) * 60_000;
  if (slot > o.now) slot -= DAY_MS;
  return last < slot;
}
