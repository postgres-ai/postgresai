import { describe, test, expect } from "bun:test";
import { resolve } from "path";
import { mkdtempSync } from "fs";
import { tmpdir } from "os";

async function runCli(args: string[], env: Record<string, string>, cwd?: string) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const bunBin = typeof process.execPath === "string" && process.execPath.length > 0 ? process.execPath : "bun";
  const proc = Bun.spawn([bunBin, cliPath, ...args], {
    cwd,
    env: { ...process.env, ...env },
    stdout: "pipe",
    stderr: "pipe",
  });
  const [status, stdout, stderr] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  return { status, stdout, stderr };
}

function isolatedEnv(extra: Record<string, string> = {}) {
  const cfgHome = mkdtempSync(resolve(tmpdir(), "dashboard-cli-test-"));
  return {
    XDG_CONFIG_HOME: cfgHome,
    HOME: cfgHome,
    PGAI_API_KEY: "",
    PGAI_ORG: "",
    PGAI_ORG_ID: "",
    ...extra,
  };
}

const INST = "01a251ed-1423-7946-a3f0-4eb0e76b44d1";
const DASH_URL = `https://console.postgres.ai/acme/monitoring/instances/${INST}/dashboards/node-overview?from=1733610000000&to=1733620800000&var-db_name=app&panel=14`;

function startFakeApi(opts: { failKey?: boolean } = {}) {
  const requests: {
    fn: string;
    body: Record<string, unknown>;
    org: string | null;
    orgId: string | null;
    includeHidden: string | null;
  }[] = [];
  const server = Bun.serve({
    port: 0,
    async fetch(req) {
      const fn = new URL(req.url).pathname.split("/rpc/")[1] ?? "";
      const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;
      requests.push({
        fn,
        body,
        org: req.headers.get("x-pgai-org"),
        orgId: req.headers.get("x-pgai-org-id"),
        includeHidden: req.headers.get("x-pgai-include-hidden"),
      });
      if (fn === "monitoring_dashboard_get") {
        return Response.json({
          available: true,
          version: "4.0.0",
          defaults: { cluster_name: "prod", node_name: "pg-01" },
          dashboards: [{ uid: "node-overview", title: "01. Node Overview" }],
          dashboard: {
            uid: "node-overview",
            title: "01. Node Overview",
            layout: {
              panels: [
                { id: 14, type: "timeseries", title: "Sessions", targets: [{ refId: "A" }] },
              ],
            },
          },
        });
      }
      if (fn === "monitoring_dashboard_enqueue") {
        if (opts.failKey) {
          return Response.json({
            job_id: null,
            kind: null,
            keys: [],
            cached: {
              "p14.A": { outcome: "error", error_class: "query", message: "boom" },
            },
          });
        }
        return Response.json({
          job_id: null,
          kind: null,
          keys: [],
          cached: {
            "p14.A": {
              outcome: "ok",
              columns: ["__series", "__t", "__v"],
              rows: [["active", [1733610000000, 1733613600000], [1, 14]]],
            },
          },
        });
      }
      if (fn === "monitoring_dashboard_sql") {
        return Response.json({
          uid: "node-overview",
          version: "4.0.0",
          sql: { "p14.A": "SELECT time, value FROM pgai_samples('pg_stat_activity_count')" },
        });
      }
      return new Response("not found", { status: 404 });
    },
  });
  return { requests, baseUrl: `http://localhost:${server.port}`, stop: () => server.stop(true) };
}

describe("pgai mon dashboard CLI", () => {
  test("URL-only run sends x-pgai-org from URL and x-pgai-include-hidden: true", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["--api-key", "pai_global_test", "--api-base-url", api.baseUrl, "mon", "dashboard", DASH_URL],
        isolatedEnv(),
      );
      expect(r.status).toBe(0);
      expect(api.requests.map((x) => x.fn)).toEqual([
        "monitoring_dashboard_get",
        "monitoring_dashboard_enqueue",
        "monitoring_dashboard_sql",
      ]);
      for (const req of api.requests) {
        expect(req.org).toBe("acme");
        expect(req.orgId).toBeNull();
        expect(req.includeHidden).toBe("true");
      }
      expect(r.stdout).toContain("Org: `acme`");
      expect(r.stdout).toContain("## Panel 14: Sessions");
      expect(r.stdout).toContain("pg_stat_activity_count");
    } finally {
      api.stop();
    }
  });

  test("--org-id beats URL org and labels output with explicit org", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["--api-key", "pai_global_test", "--api-base-url", api.baseUrl, "mon", "dashboard", DASH_URL, "--org-id", "42"],
        isolatedEnv(),
      );
      expect(r.status).toBe(0);
      for (const req of api.requests) {
        expect(req.orgId).toBe("42");
        expect(req.org).toBeNull();
      }
      expect(r.stdout).toContain("Org: `42`");
      expect(r.stdout).not.toContain("Org: `acme`");
    } finally {
      api.stop();
    }
  });

  test("PGAI_ORG env beats URL org and labels output with env org", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["--api-key", "pai_global_test", "--api-base-url", api.baseUrl, "mon", "dashboard", DASH_URL],
        isolatedEnv({ PGAI_ORG: "env-org" }),
      );
      expect(r.status).toBe(0);
      for (const req of api.requests) {
        expect(req.org).toBe("env-org");
      }
      expect(r.stdout).toContain("Org: `env-org`");
      expect(r.stdout).not.toContain("Org: `acme`");
    } finally {
      api.stop();
    }
  });

  test.each([
    { name: "invalid URL", args: ["mon", "dashboard", "https://console.postgres.ai/acme/issues/123"] },
    { name: "--instance + --project", args: ["mon", "dashboard", "--instance", INST, "--project", "one-box"] },
    { name: "bad --var", args: ["mon", "dashboard", DASH_URL, "--var", "nope"] },
    { name: "--panel abc", args: ["mon", "dashboard", DASH_URL, "--panel", "abc"] },
    { name: "--timeout 0", args: ["mon", "dashboard", DASH_URL, "--timeout", "0"] },
  ])("exits 1 with no RPC on validation error: $name", async ({ args }) => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["--api-key", "per-org-key", "--api-base-url", api.baseUrl, ...args],
        isolatedEnv(),
      );
      expect(r.status).toBe(1);
      expect(r.stderr.trim().length).toBeGreaterThan(0);
      expect(api.requests).toEqual([]);
    } finally {
      api.stop();
    }
  });

  test("--var overrides URL var in p_vars (and repeated --var appends to each other)", async () => {
    const api = startFakeApi();
    try {
      const single = await runCli(
        ["--api-key", "per-org-key", "--api-base-url", api.baseUrl, "mon", "dashboard", DASH_URL, "--var", "db_name=billing"],
        isolatedEnv(),
      );
      expect(single.status).toBe(0);
      const enq1 = api.requests.find((x) => x.fn === "monitoring_dashboard_enqueue");
      expect((enq1?.body.p_vars as Record<string, unknown>).db_name).toBe("billing");

      api.requests.length = 0;
      const multi = await runCli(
        [
          "--api-key", "per-org-key", "--api-base-url", api.baseUrl,
          "mon", "dashboard", DASH_URL,
          "--var", "db_name=a", "--var", "db_name=b",
        ],
        isolatedEnv(),
      );
      expect(multi.status).toBe(0);
      const enq2 = api.requests.find((x) => x.fn === "monitoring_dashboard_enqueue");
      expect((enq2?.body.p_vars as Record<string, unknown>).db_name).toEqual(["a", "b"]);
    } finally {
      api.stop();
    }
  });

  test("--no-sql skips monitoring_dashboard_sql", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["--api-key", "per-org-key", "--api-base-url", api.baseUrl, "mon", "dashboard", DASH_URL, "--no-sql"],
        isolatedEnv(),
      );
      expect(r.status).toBe(0);
      expect(api.requests.map((x) => x.fn)).toEqual([
        "monitoring_dashboard_get",
        "monitoring_dashboard_enqueue",
      ]);
      expect(r.stdout).not.toContain("DuckDB SQL");
    } finally {
      api.stop();
    }
  });

  test("--json outputs valid structured JSON", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["--api-key", "per-org-key", "--api-base-url", api.baseUrl, "mon", "dashboard", DASH_URL, "--json"],
        isolatedEnv(),
      );
      expect(r.status).toBe(0);
      const parsed = JSON.parse(r.stdout);
      expect(parsed.instance_id).toBe(INST);
      expect(parsed.dashboard.uid).toBe("node-overview");
      expect(parsed.incomplete).toBe(false);
      expect(parsed.panels[0].series[0].peak).toBe(14);
    } finally {
      api.stop();
    }
  });

  test("exits 1 when a panel query errors while still printing partial output", async () => {
    const api = startFakeApi({ failKey: true });
    try {
      const r = await runCli(
        ["--api-key", "per-org-key", "--api-base-url", api.baseUrl, "mon", "dashboard", DASH_URL],
        isolatedEnv(),
      );
      expect(r.status).toBe(1);
      expect(r.stdout).toContain("Status: partial");
      expect(r.stdout).toContain("Error (p14.A): boom");
    } finally {
      api.stop();
    }
  });
});
