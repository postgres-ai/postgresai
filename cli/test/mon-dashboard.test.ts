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
  test("resolves relative times pinned to minute, epoch ms/s, ISO Z, and zone-less UTC strings", () => {
    const anchor = Date.parse("2026-12-07T20:20:45.123Z");
    const anchorMin = Date.parse("2026-12-07T20:20:00.000Z");
    expect(resolveDashboardTime("now", "now", anchor)).toBe(anchorMin);
    expect(resolveDashboardTime("now-6h", "now-6h", anchor)).toBe(anchorMin - 6 * 3_600_000);
    expect(resolveDashboardTime("1733610000000", "now", anchor)).toBe(1733610000000);
    expect(resolveDashboardTime("1733610000", "now", anchor)).toBe(1733610000000);
    expect(resolveDashboardTime("2026-12-07T14:20:00Z", "now", anchor)).toBe(Date.parse("2026-12-07T14:20:00Z"));
    expect(resolveDashboardTime("2026-12-07 10:00", "now", anchor)).toBe(Date.UTC(2026, 11, 7, 10, 0, 0));
    expect(resolveDashboardTime("2026-12-07T10:00:30", "now", anchor)).toBe(Date.UTC(2026, 11, 7, 10, 0, 30));
  });

  test("throws on invalid timestamp strings and invalid calendar dates", () => {
    expect(() => resolveDashboardTime("yesterday", "now", Date.now())).toThrow("Invalid timestamp");
    expect(() => resolveDashboardTime("2026-02-30 10:00", "now", Date.now())).toThrow("Invalid timestamp");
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

  test("skips null metric points (never coerces to 0) and continues remaining pending keys after a failed job", async () => {
    let enqueueCalls = 0;
    const enqueueKeySets: string[][] = [];
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const rpc = String(input).split("/rpc/")[1]!;
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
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
                  { id: 20, type: "timeseries", title: "WAL", targets: [{ refId: "A" }] },
                ],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        enqueueCalls++;
        enqueueKeySets.push(body.p_keys as string[]);
        if (enqueueCalls === 1) {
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
        return new Response(
          JSON.stringify({
            job_id: null,
            kind: null,
            keys: [],
            cached: {
              "p20.A": {
                outcome: "ok",
                columns: ["__t", "__v"],
                rows: [[[1733610000000, 1733613600000], [2, 7]]],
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

    expect(enqueueCalls).toBe(2);
    expect(enqueueKeySets).toEqual([["p14.A", "p18.A", "p20.A"], ["p20.A"]]);
    expect(res.incomplete).toBe(true);
    const p14 = res.panels.find((p) => p.id === 14)!;
    expect(p14.series[0]!.points).toBe(2);
    expect(p14.series[0]!.min).toBe(5);
    const p18 = res.panels.find((p) => p.id === 18)!;
    expect(p18.errors?.[0]?.message).toBe("Dashboard job failed");
    expect(p18.errors?.[0]?.error_class).toBe("failed");
    const p20 = res.panels.find((p) => p.id === 20)!;
    expect(p20.series[0]!.peak).toBe(7);
  });

  test("resolves All query variables via v.<name> option lists (and keeps [$__all] only with allValue)", async () => {
    const sentEnqueues: { keys: string[]; vars: Record<string, unknown> }[] = [];
    let enqueueCalls = 0;

    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const rpc = String(input).split("/rpc/")[1]!;
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (rpc === "monitoring_dashboard_get") {
        const uid = body.p_uid;
        if (uid === "d1-all") {
          return new Response(
            JSON.stringify({
              available: true,
              defaults: { cluster_name: "c1", node_name: "n1" },
              dashboards: [{ uid: "d1-all", title: "D1" }],
              dashboard: {
                uid: "d1-all",
                title: "D1",
                variables: [
                  { name: "cluster_name", type: "query", multi: false, includeAll: false },
                  { name: "node_name", type: "query", multi: false, includeAll: false, depends: ["cluster_name"] },
                  { name: "db_name", type: "query", multi: true, includeAll: true, depends: ["cluster_name", "node_name"] },
                  { name: "optional_box", type: "textbox", multi: false, includeAll: false },
                ],
                layout: {
                  panels: [
                    {
                      id: 14,
                      type: "timeseries",
                      title: "Sessions",
                      targets: [{ refId: "A", vars: ["cluster_name", "node_name", "db_name"] }],
                    },
                  ],
                },
              },
            }),
            { status: 200 },
          );
        }
        if (uid === "d13-allval") {
          return new Response(
            JSON.stringify({
              available: true,
              defaults: { cluster_name: "c1", node_name: "n1" },
              dashboards: [{ uid: "d13-allval", title: "D13" }],
              dashboard: {
                uid: "d13-allval",
                title: "D13",
                variables: [
                  { name: "cluster_name", type: "query", multi: false, includeAll: false },
                  { name: "node_name", type: "query", multi: false, includeAll: false },
                  { name: "db_name", type: "query", multi: true, includeAll: true, allValue: ".*" },
                ],
                layout: {
                  panels: [
                    {
                      id: 2,
                      type: "timeseries",
                      title: "DB Activity",
                      targets: [{ refId: "A", vars: ["cluster_name", "node_name", "db_name"] }],
                    },
                  ],
                },
              },
            }),
            { status: 200 },
          );
        }
        return new Response(
          JSON.stringify({
            available: true,
            defaults: { cluster_name: "c1", node_name: "n1" },
            dashboards: [{ uid: "d3-req", title: "D3" }],
            dashboard: {
              uid: "d3-req",
              title: "D3",
              variables: [
                { name: "cluster_name", type: "query", multi: false, includeAll: false },
                { name: "node_name", type: "query", multi: false, includeAll: false },
                { name: "query_id", type: "textbox", multi: false, includeAll: false },
              ],
              layout: {
                panels: [
                  {
                    id: 1,
                    type: "timeseries",
                    title: "Single Query",
                    targets: [{ refId: "A", vars: ["cluster_name", "node_name", "query_id"] }],
                  },
                ],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        enqueueCalls++;
        const keys = (body.p_keys as string[]) ?? [];
        const vars = (body.p_vars as Record<string, unknown>) ?? {};
        sentEnqueues.push({ keys, vars });
        const cached: Record<string, unknown> = {};
        for (const k of keys) {
          if (k === "v.db_name") {
            cached[k] = { outcome: "ok", columns: ["value"], rows: [["app_prod"], ["analytics"]] };
          } else if (k === "v.node_name") {
            cached[k] = vars.cluster_name === "other-cluster"
              ? { outcome: "ok", columns: ["value"], rows: [] }
              : { outcome: "ok", columns: ["value"], rows: [["n1"]] };
          } else {
            cached[k] = { outcome: "ok", columns: ["__t", "__v"], rows: [[[1733610000000], [1]]] };
          }
        }
        return new Response(
          JSON.stringify({ job_id: null, kind: null, keys: [], cached }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ message: "Not Found" }), { status: 404 });
    }) as typeof fetch;

    // 1. Missing includeAll query variable without allValue (D1 db_name) -> queries v.db_name
    //    and sends explicit option list ["app_prod","analytics"] (never literal "$__all").
    await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d1-all",
      panelId: 14,
      from: "1733610000000",
      to: "1733620800000",
    });
    expect(sentEnqueues[0]).toEqual({ keys: ["v.db_name"], vars: { cluster_name: "c1", node_name: "n1" } });
    expect(sentEnqueues[1]).toEqual({
      keys: ["p14.A"],
      vars: { cluster_name: "c1", node_name: "n1", db_name: ["app_prod", "analytics"] },
    });

    // 2. Explicit "$__all" from Console URL on variable without allValue -> also expands via v.db_name.
    sentEnqueues.length = 0;
    await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d1-all",
      panelId: 14,
      vars: { db_name: ["$__all"] },
      from: "1733610000000",
      to: "1733620800000",
    });
    expect(sentEnqueues[0]?.keys).toEqual(["v.db_name"]);
    expect(sentEnqueues[1]?.vars.db_name).toEqual(["app_prod", "analytics"]);

    // 3. includeAll variable WITH allValue (D13 db_name: ".*") -> sends ["$__all"] directly (no v.db_name RPC).
    sentEnqueues.length = 0;
    await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d13-allval",
      panelId: 2,
      from: "1733610000000",
      to: "1733620800000",
    });
    expect(sentEnqueues.length).toBe(1);
    expect(sentEnqueues[0]).toEqual({
      keys: ["p2.A"],
      vars: { cluster_name: "c1", node_name: "n1", db_name: ["$__all"] },
    });

    // 4. Missing required textbox variable query_id -> throws before any enqueue.
    const callsBefore = enqueueCalls;
    await expect(
      fetchMonitoringDashboard({
        apiKey: "tok",
        apiBaseUrl: "https://api.example.invalid",
        instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
        uid: "d3-req",
        panelId: 1,
        from: "1733610000000",
        to: "1733620800000",
      }),
    ).rejects.toThrow("--var query_id=");
    expect(enqueueCalls).toBe(callsBefore);

    // 5. Explicit cluster_name !== defaults.cluster_name does NOT apply defaults.node_name;
    //    when v.node_name returns empty options, fails cleanly naming --var node_name=.
    await expect(
      fetchMonitoringDashboard({
        apiKey: "tok",
        apiBaseUrl: "https://api.example.invalid",
        instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
        uid: "d1-all",
        panelId: 14,
        vars: { cluster_name: "other-cluster" },
        from: "1733610000000",
        to: "1733620800000",
      }),
    ).rejects.toThrow("--var node_name=");
  });

  test("expands default: ['$__all'], resolves 3-level depends chains in order, and keeps independent panels running when a query var is empty (D6)", async () => {
    const rounds: { keys: string[]; vars: Record<string, unknown> }[] = [];

    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const rpc = String(input).split("/rpc/")[1]!;
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (rpc === "monitoring_dashboard_get") {
        if (body.p_uid === "d8-chain") {
          return new Response(
            JSON.stringify({
              available: true,
              defaults: { cluster_name: "c1", node_name: "n1" },
              dashboards: [{ uid: "d8-chain", title: "D8 Indexes" }],
              dashboard: {
                uid: "d8-chain",
                title: "D8 Indexes",
                variables: [
                  { name: "cluster_name", type: "query", multi: false, includeAll: false },
                  { name: "node_name", type: "query", multi: false, includeAll: false, depends: ["cluster_name"] },
                  { name: "datname", type: "query", multi: true, includeAll: true, default: ["$__all"], depends: ["cluster_name", "node_name"] },
                  { name: "schema_name", type: "query", multi: true, includeAll: true, default: ["$__all"], depends: ["datname"] },
                  { name: "index_name", type: "query", multi: true, includeAll: true, default: ["$__all"], depends: ["schema_name"] },
                ],
                layout: {
                  panels: [
                    {
                      id: 10,
                      type: "timeseries",
                      title: "Index scans",
                      // Panel names ONLY the leaf variable; depends closure must pull in datname & schema_name!
                      targets: [{ refId: "A", vars: ["index_name"] }],
                    },
                  ],
                },
              },
            }),
            { status: 200 },
          );
        }
        // D6 single-node dashboard: replica has 0 rows, panel 102 doesn't use replica, panel 221 does.
        return new Response(
          JSON.stringify({
            available: true,
            defaults: { cluster_name: "c1", node_name: "n1" },
            dashboards: [{ uid: "d6-wal", title: "D6 WAL & Replication" }],
            dashboard: {
              uid: "d6-wal",
              title: "D6 WAL & Replication",
              variables: [
                { name: "cluster_name", type: "query", multi: false, includeAll: false },
                { name: "node_name", type: "query", multi: false, includeAll: false, depends: ["cluster_name"] },
                { name: "replica", type: "query", multi: true, includeAll: true, default: ["$__all"], depends: ["cluster_name", "node_name"] },
                { name: "replica_slot", type: "query", multi: true, includeAll: true, default: ["$__all"], depends: ["replica"] },
              ],
              layout: {
                panels: [
                  { id: 102, type: "timeseries", title: "WAL bytes/s", targets: [{ refId: "A", vars: ["cluster_name", "node_name"] }] },
                  { id: 221, type: "timeseries", title: "Replay lag", targets: [{ refId: "A", vars: ["cluster_name", "node_name", "replica"] }] },
                  { id: 222, type: "timeseries", title: "Slot lag", targets: [{ refId: "A", vars: ["replica_slot"] }] },
                  { id: 223, type: "timeseries", title: "Legacy no-vars panel", targets: [{ refId: "A" }] },
                ],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        const keys = (body.p_keys as string[]) ?? [];
        const vars = (body.p_vars as Record<string, unknown>) ?? {};
        rounds.push({ keys, vars: structuredClone(vars) });
        // Enforce real server contract: refuse any literal "$__all" or unvalued dependency.
        for (const [k, v] of Object.entries(vars)) {
          if (v === "$__all" || (Array.isArray(v) && v.includes("$__all"))) {
            return new Response(JSON.stringify({ message: `Literal $__all sent for ${k}` }), { status: 400 });
          }
        }
        const cached: Record<string, unknown> = {};
        for (const k of keys) {
          if (k === "v.datname") {
            if (!vars.cluster_name || !vars.node_name) return new Response("missing dep", { status: 400 });
            cached[k] = { outcome: "ok", columns: ["value"], rows: [["app"], ["analytics"]] };
          } else if (k === "v.schema_name") {
            if (!Array.isArray(vars.datname)) return new Response("missing datname dep", { status: 400 });
            cached[k] = { outcome: "ok", columns: ["value"], rows: [["public"], ["billing"]] };
          } else if (k === "v.index_name") {
            if (!Array.isArray(vars.schema_name)) return new Response("missing schema_name dep", { status: 400 });
            cached[k] = { outcome: "ok", columns: ["value"], rows: [["orders_pkey"]] };
          } else if (k === "v.replica") {
            cached[k] = { outcome: "ok", columns: ["value"], rows: [] };
          } else if (k === "p10.A" || k === "p102.A") {
            cached[k] = { outcome: "ok", columns: ["__t", "__v"], rows: [[[1733610000000, 1733613600000], [5, 8]]] };
          } else {
            return new Response(`unexpected key ${k}`, { status: 400 });
          }
        }
        return new Response(JSON.stringify({ job_id: null, kind: null, keys: [], cached }), { status: 200 });
      }
      return new Response(JSON.stringify({ message: "Not Found" }), { status: 404 });
    }) as typeof fetch;

    // 1. 3-level chain with real default: ["$__all"] definitions (no allValue).
    const chainRes = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d8-chain",
      panelId: 10,
      from: "1733610000000",
      to: "1733620800000",
    });
    expect(rounds.map((r) => r.keys)).toEqual([["v.datname"], ["v.schema_name"], ["v.index_name"], ["p10.A"]]);
    expect(rounds[3]?.vars).toEqual({
      cluster_name: "c1",
      node_name: "n1",
      datname: ["app", "analytics"],
      schema_name: ["public", "billing"],
      index_name: ["orders_pkey"],
    });
    expect(chainRes.incomplete).toBe(false);
    expect(chainRes.panels[0]!.series[0]!.peak).toBe(8);

    // 1b. Console URL explicit All (`vars: { datname: ["$__all"], schema_name: ["$__all"] }`):
    //     must strip "$__all" before resolving so child `v.` queries never receive literal "$__all".
    rounds.length = 0;
    const urlAllRes = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d8-chain",
      panelId: 10,
      vars: { datname: ["$__all"], schema_name: ["$__all"] },
      from: "1733610000000",
      to: "1733620800000",
    });
    expect(rounds.map((r) => r.keys)).toEqual([["v.datname"], ["v.schema_name"], ["v.index_name"], ["p10.A"]]);
    for (const r of rounds) {
      for (const v of Object.values(r.vars)) {
        expect(v).not.toBe("$__all");
        if (Array.isArray(v)) expect(v).not.toContain("$__all");
      }
    }
    expect(urlAllRes.incomplete).toBe(false);
    expect(urlAllRes.panels[0]!.series[0]!.peak).toBe(8);

    // 2. D6 single-node box: v.replica returns empty -> panel 102 still runs and succeeds,
    //    while panel 221 (direct), 222 (grandchild replica_slot), and 223 (no vars list)
    //    all get missing_variable errors and are never enqueued.
    rounds.length = 0;
    const d6Res = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d6-wal",
      from: "1733610000000",
      to: "1733620800000",
    });
    expect(rounds.map((r) => r.keys)).toEqual([["v.replica"], ["p102.A"]]);
    expect(d6Res.incomplete).toBe(true);
    const p102 = d6Res.panels.find((p) => p.id === 102)!;
    const p221 = d6Res.panels.find((p) => p.id === 221)!;
    const p222 = d6Res.panels.find((p) => p.id === 222)!;
    const p223 = d6Res.panels.find((p) => p.id === 223)!;
    expect(p102.series[0]!.peak).toBe(8);
    expect(p102.errors).toBeUndefined();
    expect(p221.errors?.[0]?.message).toContain('variable "replica"');
    expect(p222.errors?.[0]?.message).toContain('variable "replica_slot"');
    expect(p223.errors?.[0]?.message).toContain('variable "replica"');
  });

  test("polls running -> done, re-enqueues only deferred keys, and retries HTTP 409 conflicts", async () => {
    let enqueueCalls = 0;
    let pollCalls = 0;
    const enqueueBatches: string[][] = [];

    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const rpc = String(input).split("/rpc/")[1]!;
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            dashboards: [{ uid: "d1", title: "D1" }],
            dashboard: {
              uid: "d1",
              title: "D1",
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
        if (enqueueCalls === 1) {
          return new Response(JSON.stringify({ message: "Conflict", details: "still waiting for this instance" }), { status: 409 });
        }
        enqueueBatches.push(body.p_keys as string[]);
        if (enqueueCalls === 2) {
          return new Response(
            JSON.stringify({ job_id: "job-1", kind: "sql_batch", keys: ["p14.A", "p18.A"], cached: {} }),
            { status: 200 },
          );
        }
        return new Response(
          JSON.stringify({ job_id: "job-2", kind: "sql_batch", keys: ["p18.A"], cached: {} }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_result") {
        pollCalls++;
        if (body.p_job_id === "job-1" && pollCalls === 1) {
          return new Response(
            JSON.stringify({ job_id: "job-1", status: "running", keys: ["p14.A", "p18.A"], results: {} }),
            { status: 200 },
          );
        }
        if (body.p_job_id === "job-1") {
          return new Response(
            JSON.stringify({
              job_id: "job-1",
              status: "done",
              keys: ["p14.A", "p18.A"],
              results: {
                "p14.A": { outcome: "ok", columns: ["__t", "__v"], rows: [[[1733610000000], [11]]] },
                "p18.A": { outcome: "deferred" },
              },
            }),
            { status: 200 },
          );
        }
        return new Response(
          JSON.stringify({
            job_id: "job-2",
            status: "done",
            keys: ["p18.A"],
            results: {
              "p18.A": { outcome: "ok", columns: ["__t", "__v"], rows: [[[1733610000000], [22]]] },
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
      uid: "d1",
      from: "1733610000000",
      to: "1733620800000",
      timeoutMs: 10_000,
    });

    expect(enqueueCalls).toBe(3); // 1x 409 conflict + 2x accepted
    expect(enqueueBatches).toEqual([["p14.A", "p18.A"], ["p18.A"]]);
    expect(pollCalls).toBe(3); // running -> done (job-1), done (job-2)
    expect(res.incomplete).toBe(false);
    expect(res.panels.find((p) => p.id === 14)!.series[0]!.peak).toBe(11);
    expect(res.panels.find((p) => p.id === 18)!.series[0]!.peak).toBe(22);
  });

  test("records expired job as error_class 'expired' and unanswered deferred keys as 'incomplete' (never 'No data')", async () => {
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const rpc = String(input).split("/rpc/")[1]!;
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            dashboards: [{ uid: "d1", title: "D1" }],
            dashboard: {
              uid: "d1",
              title: "D1",
              layout: {
                panels: [
                  { id: 1, type: "timeseries", title: "Expired Panel", targets: [{ refId: "A" }] },
                  { id: 2, type: "timeseries", title: "Deferred Panel", targets: [{ refId: "A" }] },
                ],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        const keys = body.p_keys as string[];
        if (keys.includes("p1.A")) {
          return new Response(
            JSON.stringify({ job_id: "job-exp", kind: "sql_batch", keys: ["p1.A"], cached: {} }),
            { status: 200 },
          );
        }
        return new Response(
          JSON.stringify({ job_id: "job-def", kind: "sql_batch", keys: ["p2.A"], cached: {} }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_result") {
        if (body.p_job_id === "job-exp") {
          return new Response(
            JSON.stringify({ job_id: "job-exp", status: "expired", keys: ["p1.A"], results: {} }),
            { status: 200 },
          );
        }
        return new Response(
          JSON.stringify({
            job_id: "job-def",
            status: "done",
            keys: ["p2.A"],
            results: { "p2.A": { outcome: "deferred" } },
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
      uid: "d1",
      from: "1733610000000",
      to: "1733620800000",
    });

    expect(res.incomplete).toBe(true);
    const p1 = res.panels.find((p) => p.id === 1)!;
    expect(p1.errors).toEqual([{ key: "p1.A", error_class: "expired", message: "Dashboard job expired" }]);
    const p2 = res.panels.find((p) => p.id === 2)!;
    expect(p2.errors).toEqual([
      { key: "p2.A", error_class: "incomplete", message: "Query not answered (deferred or timed out)" },
    ]);

    const md = formatDashboardMarkdown(res);
    expect(md).toContain("Status: partial");
    expect(md).toContain("Query not answered (deferred or timed out)");
    expect(md).not.toContain("_No data in this window._");
  });

  test("throws Timed out with job id when job never reaches terminal status within timeoutMs", async () => {
    globalThis.fetch = (async (input: string | URL | Request) => {
      const rpc = String(input).split("/rpc/")[1]!;
      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            dashboards: [{ uid: "d1", title: "D1" }],
            dashboard: {
              uid: "d1",
              title: "D1",
              layout: { panels: [{ id: 1, type: "timeseries", title: "Slow", targets: [{ refId: "A" }] }] },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        return new Response(
          JSON.stringify({ job_id: "job-stuck-99", kind: "sql_batch", keys: ["p1.A"], cached: {} }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_result") {
        return new Response(
          JSON.stringify({ job_id: "job-stuck-99", status: "running", keys: ["p1.A"], results: {} }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ message: "Not Found" }), { status: 404 });
    }) as typeof fetch;

    await expect(
      fetchMonitoringDashboard({
        apiKey: "tok",
        apiBaseUrl: "https://api.example.invalid",
        instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
        uid: "d1",
        from: "1733610000000",
        to: "1733620800000",
        timeoutMs: 50,
      }),
    ).rejects.toThrow("Timed out waiting for dashboard job job-stuck-99.");
  });

  test("splits 17+ keys into 2 enqueue batches and 2 SQL calls with disjoint p_keys", async () => {
    const enqueueBatches: string[][] = [];
    const sqlBatches: string[][] = [];
    const targetsA = Array.from({ length: 10 }, (_, i) => ({ refId: `A${i}` }));
    const targetsB = Array.from({ length: 7 }, (_, i) => ({ refId: `B${i}` }));

    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const rpc = String(input).split("/rpc/")[1]!;
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            dashboards: [{ uid: "d1", title: "D1" }],
            dashboard: {
              uid: "d1",
              title: "D1",
              layout: {
                panels: [
                  { id: 1, type: "timeseries", title: "P1", targets: targetsA },
                  { id: 2, type: "timeseries", title: "P2", targets: targetsB },
                ],
              },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_enqueue") {
        const keys = body.p_keys as string[];
        enqueueBatches.push(keys);
        const cached: Record<string, unknown> = {};
        for (const k of keys) {
          cached[k] = { outcome: "ok", columns: ["__t", "__v"], rows: [[[1733610000000], [1]]] };
        }
        return new Response(JSON.stringify({ job_id: null, kind: null, keys: [], cached }), { status: 200 });
      }
      if (rpc === "monitoring_dashboard_sql") {
        const keys = body.p_keys as string[];
        sqlBatches.push(keys);
        const sql: Record<string, string> = {};
        for (const k of keys) sql[k] = `SELECT '${k}'`;
        return new Response(JSON.stringify({ uid: "d1", version: "4.0.0", sql }), { status: 200 });
      }
      return new Response("unexpected", { status: 500 });
    }) as typeof fetch;

    const res = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d1",
      from: "1733610000000",
      to: "1733620800000",
    });

    expect(enqueueBatches.map((b) => b.length)).toEqual([16, 1]);
    expect(sqlBatches.map((b) => b.length)).toEqual([16, 1]);
    expect(new Set([...enqueueBatches[0]!, ...enqueueBatches[1]!]).size).toBe(17);
    expect(new Set([...sqlBatches[0]!, ...sqlBatches[1]!]).size).toBe(17);
    expect(res.cache_hits).toBe(17);
    expect(res.incomplete).toBe(false);
  });

  test("computes exact p50, preserves off-bucket peak in <=13 samples, sorts by peak desc, caps top 8 unless raw, and escapes Markdown", async () => {
    const startMs = Date.UTC(2026, 11, 1, 0, 0, 0);
    const endMs = Date.UTC(2026, 11, 4, 0, 0, 0); // > 24h window -> dates in timeline
    const ts50 = Array.from({ length: 50 }, (_, i) => startMs + i * 3_600_000);
    // Peak at index 7 (between bucket indices 4 and 9 for 50 points / 12 buckets).
    const vals50 = ts50.map((_, i) => (i === 7 ? 999 : i + 1));
    const expectedP50 = [...vals50].sort((a, b) => a - b)[Math.floor(vals50.length / 2)]!;
    const peakTsIso = new Date(ts50[7]!).toISOString();

    const tenRows = [
      ["s_low", ts50, ts50.map(() => 1)],
      ["s_peak|pipe\nnewline`tick", ts50, vals50],
      ...Array.from({ length: 8 }, (_, idx) => [`s_${idx + 2}`, ts50, ts50.map(() => (idx + 2) * 10)]),
    ];

    const mockFetch = (async (input: string | URL | Request) => {
      const rpc = String(input).split("/rpc/")[1]!;
      if (rpc === "monitoring_dashboard_get") {
        return new Response(
          JSON.stringify({
            available: true,
            dashboards: [{ uid: "d1", title: "D1" }],
            dashboard: {
              uid: "d1",
              title: "D1",
              layout: { panels: [{ id: 1, type: "timeseries", title: "Many Series", targets: [{ refId: "A" }] }] },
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
              "p1.A": { outcome: "ok", columns: ["__series", "__t", "__v"], rows: tenRows },
            },
          }),
          { status: 200 },
        );
      }
      if (rpc === "monitoring_dashboard_sql") {
        return new Response(
          JSON.stringify({
            uid: "d1",
            version: "4.0.0",
            sql: { "p1.A": "SELECT '```sql' AS tricky" },
          }),
          { status: 200 },
        );
      }
      return new Response("unexpected", { status: 500 });
    }) as typeof fetch;
    globalThis.fetch = mockFetch;

    const digest = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d1",
      panelId: 1,
      from: String(startMs),
      to: String(endMs),
    });

    const series = digest.panels[0]!.series;
    expect(series.length).toBe(8);
    expect(digest.panels[0]!.total_series).toBe(10);
    expect(series[0]!.name).toBe("s_peak|pipe\nnewline`tick");
    expect(series[0]!.p50).toBe(expectedP50);
    expect(series[0]!.peak).toBe(999);
    expect(series[0]!.peak_ts).toBe(peakTsIso);
    expect(series[0]!.samples.length).toBeLessThanOrEqual(13);
    expect(series[0]!.samples.some((pt) => pt.ts === peakTsIso && pt.value === 999)).toBe(true);
    // Verify descending peak sort order across all 8 shown series.
    for (let i = 1; i < series.length; i++) {
      expect(series[i - 1]!.peak!).toBeGreaterThanOrEqual(series[i]!.peak!);
    }

    const md = formatDashboardMarkdown(digest);
    expect(md).toContain("Showing 8 of 10 series");
    expect(md).toContain("s_peak\\|pipe newline\\`tick");
    expect(md).toContain("2026-12-01 "); // >24h window shows YYYY-MM-DD HH:MM:SS
    expect(md).toContain("````sql"); // SQL containing ``` gets a 4-backtick fence

    // With raw: true -> uncapped (all 10 series) and raw_points preserved.
    const rawRes = await fetchMonitoringDashboard({
      apiKey: "tok",
      apiBaseUrl: "https://api.example.invalid",
      instanceId: "01a251ed-1423-7946-a3f0-4eb0e76b44d1",
      uid: "d1",
      panelId: 1,
      from: String(startMs),
      to: String(endMs),
      raw: true,
    });
    expect(rawRes.panels[0]!.series.length).toBe(10);
    expect(rawRes.panels[0]!.series[0]!.raw_points?.length).toBe(50);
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
    const timeline = md.split("Timeline (downsampled, UTC):")[1] ?? "";
    const peakLine = timeline.split("\n").find((l) => l.includes("| 12.00 |")) ?? "";
    expect(peakLine).toContain("| 20.00 | 12.00 |");
  });
});
