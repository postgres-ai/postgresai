import { describe, expect, test } from "bun:test";
import * as yaml from "js-yaml";
import { FIRST_REPORT_AFTER_MS, reportDue, reportMinute } from "../lib/tenants/reports";
import { composeFile, REPORT_SCRIPT } from "../lib/tenants/template";

const t = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0";

describe("daily checkup reports", () => {
  test("the first report waits 3 minutes (matching VM boxes), then runs", () => {
    expect(FIRST_REPORT_AFTER_MS).toBe(3 * 60_000);
    const started = Date.parse("2026-12-04T10:00:00Z");
    const startedAt = new Date(started).toISOString();
    expect(reportDue({ tenantId: t, startedAt, lastReportAt: null, now: started + FIRST_REPORT_AFTER_MS - 1 })).toBe(false);
    expect(reportDue({ tenantId: t, startedAt, lastReportAt: null, now: started + FIRST_REPORT_AFTER_MS })).toBe(true);
    expect(reportDue({ tenantId: t, startedAt: null, lastReportAt: null, now: started })).toBe(false);
  });

  test("then once a day at the tenant's own minute", () => {
    const slot = Date.parse("2026-12-05T00:00:00Z") + reportMinute(t) * 60_000;
    const startedAt = "2026-12-01T00:00:00Z";
    const yesterday = new Date(slot - 86_400_000 + 1000).toISOString();
    expect(reportDue({ tenantId: t, startedAt, lastReportAt: yesterday, now: slot - 1000 })).toBe(false);
    expect(reportDue({ tenantId: t, startedAt, lastReportAt: yesterday, now: slot + 1000 })).toBe(true);
    expect(reportDue({ tenantId: t, startedAt, lastReportAt: new Date(slot + 2000).toISOString(), now: slot + 60_000 })).toBe(false);
  });

  test("tenants spread over the day", () => {
    const minutes = new Set(Array.from({ length: 50 }, (_, i) => reportMinute(`tenant-${i}`)));
    expect(minutes.size).toBeGreaterThan(40);
  });

  test("the reporter gets its API token in the environment, never in argv, waits for data on first run, and runs from writable /tmp (found by stories S8/S11)", () => {
    expect(REPORT_SCRIPT).not.toContain("--token");
    expect(REPORT_SCRIPT).toContain("export PGAI_API_TOKEN=");
    expect(REPORT_SCRIPT).toContain("python -m reporter.wait_ready");
    expect(REPORT_SCRIPT).toContain("cd /tmp; exec python -m reporter.postgres_reports");
  });

  test("the reporter never starts with up, runs as the tenant, and reads its tokens from files at run time", () => {
    const h = { registry: "r", bucket: "b", region: "us-east-1", credsUrl: "http://169.254.170.2", apiBaseUrl: "https://api.example", configRoot: "/etc/pgai/tenants", dataRoot: "/data" };
    const d = yaml.load(composeFile(h, { tenantId: t, uid: 70001, version: "4.0.0", retentionDays: 14, takeover: false, rds: null })) as any;
    const r = d.services["postgres-reports"];
    expect(r.profiles).toEqual(["report"]);
    expect(r.user).toBe("70001:70001");
    expect(r.read_only).toBe(true);
    expect(r.image).toBe("r/reporter:4.0.0");
    expect(JSON.stringify(r.environment)).not.toMatch(/api_key|TOKEN/);
    expect(r.entrypoint).toEqual(["sh", "-c", REPORT_SCRIPT]);
    expect(REPORT_SCRIPT).toContain("cat /run/pgai/mon-read.token");
    expect(REPORT_SCRIPT).toContain("s/^api_key=//p");
  });
});
