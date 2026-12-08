import { afterEach, describe, expect, test } from "bun:test";
import {
  fetchMonitoringDashboard,
  formatDashboardMarkdown,
  parseDashboardUrl,
  resolveDashboardTime,
} from "../lib/mon-dashboard";

const origFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = origFetch;
});

describe("parseDashboardUrl", () => {
  test("parses org, instance UUID, uid, from/to, vars, and panel id", () => {
    const url =
      "https://console.postgres.ai/acme/monitoring/instances/01a251ed-1423-7946-a3f0-4eb0e76b44d1/dashboards/node-overview?from=1733610000000&to=1733620800000&var-node_name=pg-01&var-db_name=app&var-db_name=billing&panel=14";
    const parsed = parseDashboardUrl(url);
    expect(parsed).toEqual({
      org: "acme",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "node-overview",
      from: "1733610000000",
      to: "1733620800000",
      panelId: 14,
      vars: { node_name: ["pg-01"], db_name: ["app", "billing"] },
    });
  });

  test("rejects non-dashboard URLs, invalid UUIDs, malformed escapes, and ignores prototype var keys", () => {
    expect(parseDashboardUrl("https://console.postgres.ai/acme/issues/123")).toBeNull();
    expect(parseDashboardUrl("https://console.postgres.ai/acme/monitoring/instances/not-a-uuid/dashboards/d1")).toBeNull();
    expect(parseDashboardUrl("https://console.postgres.ai/%E0%A4%A/monitoring/instances/01a251ed-1423-7946-a3f0-4eb0e76b44d1/dashboards/d1")).toBeNull();
    expect(parseDashboardUrl("not a url")).toBeNull();
    const safe = parseDashboardUrl("https://console.postgres.ai/acme/monitoring/instances/01a251ed-1423-7946-a3f0-4eb0e76b44d1/dashboards/d1?from=&to=&var-__proto__=x&var-constructor=y&var-node_name=pg1");
    expect(safe?.from).toBeUndefined();
    expect(safe?.to).toBeUndefined();
    expect(safe?.vars).toEqual({ node_name: ["pg1"] });
  });
});

describe("resolveDashboardTime", () => {
  test("resolves relative times pinned to minute, epoch ms, and ISO strings", () => {
    const anchor = Date.parse("2026-12-07T20:20:45.123Z");
    const anchorMin = Date.parse("2026-12-07T20:20:00.000Z");
    expect(resolveDashboardTime("now", "now", anchor)).toBe(anchorMin);
    expect(resolveDashboardTime("now-6h", "now-6h", anchor)).toBe(anchorMin - 6 * 3_600_000);
    expect(resolveDashboardTime("1733610000000", "now", anchor)).toBe(1733610000000);
    expect(resolveDashboardTime("2026-12-07T14:20:00Z", "now", anchor)).toBe(Date.parse("2026-12-07T14:20:00Z"));
  });

  test("throws on invalid timestamp strings", () => {
    expect(() => resolveDashboardTime("yesterday", "now", Date.now())).toThrow("Invalid timestamp");
  });
});

describe("fetchMonitoringDashboard & formatDashboardMarkdown", () => {
  test("returns cached panel digest + filled SQL without polling when cache hits", async () => {
    const calls: string[] = [];
    const seenHeaders: Record<string, string>[] = [];
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const u = String(input);
      const rpc = u.split("/rpc/")[1]!;
      calls.push(rpc);
      seenHeaders.push((init?.headers ?? {}) as Record<string, string>);

      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            version: "4.0.0-rc.3",
            defaults: { cluster_name: "prod", node_name: "pg-01" },
            dashboards: [{ uid: "node-overview", title: "01. Node Overview" }],
            dashboard: {
              uid: "node-overview",
              title: "01. Node Overview",
              layout: {
                panels: [
                  {
                    id: 14,
                    type: "timeseries",
                    title: "Non-idle Sessions",
                    targets: [{ refId: "A", format: "timeseries" }],
                  },
                  {
                    id: 18,
                    type: "timeseries",
                    title: "TPS",
                    targets: [{ refId: "A", format: "timeseries" }],
                  },
                ],
              },
            },
          }),
          { status: 200 },
        );
      }

      if (rpc === "monitoring_dashboard_enqueue") {
        return new Response(
          JSON.stringify({
            job_id: null,
            kind: null,
            keys: [],
            cached: {
              "p14.A": {
                outcome: "ok",
                columns: ["state", "__t", "__v"],
                rows: [
                  ["active", [1733610000000, 1733613600000, 1733617200000], [1, 14, 2]],
                ],
              },
            },
          }),
          { status: 200 },
        );
      }

      if (rpc === "monitoring_dashboard_sql") {
        return new Response(
          JSON.stringify({
            uid: "node-overview",
            version: "4.0.0-rc.3",
            sql: {
              "p14.A": "SELECT time, value, state FROM pgai_samples('pg_stat_activity_count') WHERE state <> 'idle'",
            },
          }),
          { status: 200 },
        );
      }

      return new Response("unexpected", { status: 500 });
    }) as typeof fetch;

    const res = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      org: "acme",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "node-overview",
      panelId: 14,
      from: "1733610000000",
      to: "1733620800000",
    });

    expect(calls).toEqual([
      "monitoring_dashboard_get",
      "monitoring_dashboard_enqueue",
      "monitoring_dashboard_sql",
    ]);
    for (const h of seenHeaders) {
      expect(h["x-pgai-include-hidden"]).toBe("true");
    }
    expect(res.cache_hits).toBe(1);
    expect(res.live_queries).toBe(0);
    expect(res.panels.length).toBe(1);
    expect(res.panels[0]!.series[0]!.peak).toBe(14);
    expect(res.panels[0]!.series[0]!.peak_ts).toBe(new Date(1733613600000).toISOString());
    expect(res.panels[0]!.sql?.["p14.A"]).toContain("pg_stat_activity_count");
    expect(res.siblings.map((s) => s.id)).toEqual([14, 18]);

    const md = formatDashboardMarkdown(res);
    expect(md).toContain("# Node Overview (node-overview)");
    expect(md).toContain("## Panel 14: Non-idle Sessions");
    expect(md).toContain("pg_stat_activity_count");
    expect(md).toContain("18: TPS");
  });

  test("polls monitoring_dashboard_result on cache miss and ignores missing monitoring_dashboard_sql on older platform", async () => {
    let pollCount = 0;
    globalThis.fetch = (async (input: string | URL | Request) => {
      const rpc = String(input).split("/rpc/")[1]!;
      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            dashboards: [{ uid: "node-overview", title: "Node Overview" }],
            dashboard: {
              uid: "node-overview",
              title: "Node Overview",
              layout: {
                panels: [{ id: 18, type: "timeseries", title: "TPS", targets: [{ refId: "A" }] }],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        return new Response(
          JSON.stringify({ job_id: "job-1", kind: "sql_batch", keys: ["p18.A"], cached: {} }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_result") {
        pollCount++;
        return new Response(
          JSON.stringify({
            job_id: "job-1",
            status: "done",
            keys: ["p18.A"],
            results: {
              "p18.A": {
                outcome: "ok",
                columns: ["__t", "__v"],
                rows: [[[1733610000000, 1733613600000], [3.5, 4.2]]],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_sql") {
        return new Response(JSON.stringify({ message: "Not Found" }), { status: 404 });
      }
      return new Response("unexpected", { status: 500 });
    }) as typeof fetch;

    const res = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "node-overview",
      panelId: 18,
      from: "1733610000000",
      to: "1733620800000",
    });

    expect(pollCount).toBe(1);
    expect(res.live_queries).toBe(1);
    expect(res.panels[0]!.series[0]!.peak).toBe(4.2);
    expect(res.panels[0]!.sql).toBeUndefined();
  });

  test("skips null metric points (never coerces to 0) and stops immediately on failed job", async () => {
    let enqueueCalls = 0;
    globalThis.fetch = (async (input: string | URL | Request) => {
      const rpc = String(input).split("/rpc/")[1]!;
      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            dashboards: [{ uid: "node-overview", title: "Node Overview" }],
            dashboard: {
              uid: "node-overview",
              title: "Node Overview",
              layout: {
                panels: [
                  { id: 14, type: "timeseries", title: "Sessions", targets: [{ refId: "A" }] },
                  { id: 18, type: "timeseries", title: "TPS", targets: [{ refId: "A" }] },
                ],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        enqueueCalls++;
        return new Response(
          JSON.stringify({
            job_id: "job-fail",
            kind: "sql_batch",
            keys: ["p18.A"],
            cached: {
              "p14.A": {
                outcome: "ok",
                columns: ["state", "__t", "__v"],
                rows: [["active", [1733610000000, 1733613600000, 1733617200000], [null, 5, 9]]],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_result") {
        return new Response(
          JSON.stringify({ job_id: "job-fail", status: "failed", keys: ["p18.A"], results: {} }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ message: "Not Found" }), { status: 404 });
    }) as typeof fetch;

    const res = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "node-overview",
      from: "1733610000000",
      to: "1733620800000",
    });

    expect(enqueueCalls).toBe(1);
    const p14 = res.panels.find((p) => p.id === 14)!;
    expect(p14.series[0]!.points).toBe(2);
    expect(p14.series[0]!.min).toBe(5);
    const p18 = res.panels.find((p) => p.id === 18)!;
    expect(p18.errors?.[0]?.message).toContain("failed");
  });

  test("unwraps __series names (ignoring __sid) and aligns multi-series peak timestamps cleanly", async () => {
    const ts = Array.from({ length: 20 }, (_, i) => 1733610000000 + i * 600_000);
    globalThis.fetch = (async (input: string | URL | Request) => {
      const rpc = String(input).split("/rpc/")[1]!;
      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            dashboards: [{ uid: "node-overview", title: "Node Overview" }],
            dashboard: {
              uid: "node-overview",
              title: "Node Overview",
              layout: { panels: [{ id: 4, type: "timeseries", title: "Sessions", targets: [{ refId: "A" }] }] },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        return new Response(
          JSON.stringify({
            job_id: null,
            kind: null,
            keys: [],
            cached: {
              "p4.A": {
                outcome: "ok",
                columns: ["__series", "__sid", "__t", "__v"],
                rows: [
                  ["idle", "01", ts, ts.map((_, i) => (i === 3 ? 25 : 20))],
                  ["active", "02", ts, ts.map((_, i) => (i === 11 ? 12 : 2))],
                ],
              },
            },
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ message: "Not Found" }), { status: 404 });
    }) as typeof fetch;

    const res = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "node-overview",
      panelId: 4,
      from: String(ts[0]),
      to: String(ts[ts.length - 1]),
    });

    expect(res.panels[0]!.series.map((s) => s.name)).toEqual(["idle", "active"]);
    const md = formatDashboardMarkdown(res);
    expect(md).not.toContain("__series=");
    expect(md).not.toContain("__sid=");
    // At active's peak (index 11), both idle and active have concrete values (no spurious "—").
    const peakLine = md.split("\n").find((l) => l.includes("| 12.00 |")) ?? "";
    expect(peakLine).toContain("| 20.00 | 12.00 |");
  });
});
