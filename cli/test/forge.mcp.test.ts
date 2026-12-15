import { afterEach, describe, expect, spyOn, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { resolve } from "path";
import { gzipSync } from "zlib";
import { createForgeRun, getForgeArtifact, listForgeArtifacts } from "../lib/forge";
import { handleToolCall, mcpTools } from "../lib/mcp-server";

type Body = Record<string, unknown>;

const INSTANCE_ID = "01a2c0de-0000-7000-8000-000000000501";
const OLDER_ID = "01a2c0de-0000-7000-8000-000000000402";
const NEWEST = { instance_id: INSTANCE_ID, name: "replica", data_through: "2026-12-15T01:15:00+00:00" };
const OLDER = { instance_id: OLDER_ID, name: "primary", data_through: "2026-12-15T01:10:00+00:00" };

interface ServerHandle {
  url: string;
  calls: { fn: string; body: Body; headers: Record<string, string> }[];
  stop: () => void;
}

const cleanups: (() => void)[] = [];
afterEach(() => {
  while (cleanups.length) cleanups.pop()!();
});

function startFakeConsole(
  opts: {
    run?: Body;
    refusal?: { fn?: string; status: number; body: Body };
    /** Replies to the polls of a job, the last one repeated; `http` answers that status instead. */
    pollSequence?: (Body & { http?: number })[];
    artifactGetResult?: Body;
    onPoll?: () => void;
    /** forge_run_create never answers. */
    hangCreate?: boolean;
  } = {},
): ServerHandle {
  const calls: { fn: string; body: Body; headers: Record<string, string> }[] = [];
  const json = (b: unknown, status = 200) =>
    new Response(JSON.stringify(b), { status, headers: { "Content-Type": "application/json" } });

  const jobKindById = new Map<string, "artifacts_list" | "artifact_get">();
  const jobPathById = new Map<string, string>();
  const jobPollsById = new Map<string, number>();
  let jobCounter = 0;

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      const fn = new URL(req.url).pathname.split("/rpc/")[1] ?? "";
      const body = (req.method === "POST" ? await req.json().catch(() => ({})) : {}) as Body;
      calls.push({ fn, body, headers: Object.fromEntries(req.headers.entries()) });

      if (opts.refusal && (!opts.refusal.fn || opts.refusal.fn === fn)) {
        return json(opts.refusal.body, opts.refusal.status);
      }

      if (fn === "forge_runs_list") {
        return json([
          {
            id: "run-101",
            org_id: 7957,
            org_alias: "acme",
            issue_id: "iss-12",
            wave_number: 1,
            monitoring_instance_id: INSTANCE_ID,
            archives: [NEWEST],
            cloud_provider: "hetzner",
            status: "completed",
            prompt: "Benchmark",
            estimated_cost_usd: 3.5,
            max_cost_cap_usd: 20,
            actual_cost_usd: 4.2,
            created_at: "2026-12-15T01:00:00Z",
            finished_at: "2026-12-15T01:15:00Z",
          },
        ]);
      }
      if (fn === "forge_run_get") {
        return json(
          opts.run ?? {
            id: body.p_run_id,
            org_id: 7957,
            org_alias: "acme",
            issue_id: "iss-12",
            wave_number: 1,
            monitoring_instance_id: INSTANCE_ID,
            archives: [NEWEST],
            cloud_provider: "hetzner",
            status: "completed",
            prompt: "Benchmark",
            estimated_cost_usd: 3.5,
            max_cost_cap_usd: 20,
            actual_cost_usd: 4.2,
            created_at: "2026-12-15T01:00:00Z",
            finished_at: "2026-12-15T01:15:00Z",
          },
        );
      }
      if (fn === "forge_run_create") {
        if (opts.hangCreate) return new Promise<Response>(() => {});
        return json({
          id: "run-102",
          org_id: body.p_org_id ?? 7957,
          org_alias: "acme",
          issue_id: body.p_issue_id,
          wave_number: 1,
          monitoring_instance_id: null,
          archives: [],
          cloud_provider: body.p_cloud_provider ?? "hetzner",
          status: "queued",
          prompt: body.p_prompt,
          estimated_cost_usd: null,
          max_cost_cap_usd: body.p_max_cost_cap_usd,
          actual_cost_usd: null,
          idempotency_key: body.p_idempotency_key,
          created_at: "2026-12-15T02:00:00Z",
          finished_at: null,
        });
      }
      if (fn === "forge_run_cancel") {
        return json({
          id: body.p_run_id, org_id: 7957, org_alias: "acme", issue_id: "iss-12", wave_number: 1,
          monitoring_instance_id: null, archives: [], cloud_provider: "hetzner", status: "cancelled", prompt: "Benchmark",
          estimated_cost_usd: null, max_cost_cap_usd: 20, actual_cost_usd: null,
          created_at: "2026-12-15T02:00:00Z", finished_at: "2026-12-15T02:05:00Z",
        });
      }
      if (fn === "monitoring_artifacts_list") {
        const jobId = `mcp-list-${++jobCounter}`;
        jobKindById.set(jobId, "artifacts_list");
        return json({ job_id: jobId, kind: "artifacts_list", expires_in_s: 600 });
      }
      if (fn === "monitoring_artifact_get") {
        const jobId = `mcp-get-${++jobCounter}`;
        jobKindById.set(jobId, "artifact_get");
        jobPathById.set(jobId, String(body.p_path ?? ""));
        return json({ job_id: jobId, kind: "artifact_get", path: body.p_path, expires_in_s: 600 });
      }
      if (fn === "monitoring_artifact_result") {
        const jobId = String(body.p_job_id ?? "");
        const pollIdx = jobPollsById.get(jobId) ?? 0;
        jobPollsById.set(jobId, pollIdx + 1);
        opts.onPoll?.();
        const kind = jobKindById.get(jobId) ?? "artifacts_list";
        const job = { job_id: jobId, kind, status: "queued", outcome: null, result: null, failure_class: null, error: "" };
        if (opts.pollSequence) {
          const { http, ...step } = opts.pollSequence[Math.min(pollIdx, opts.pollSequence.length - 1)]!;
          if (http) return json({ message: "upstream unavailable" }, http);
          return json({ ...job, ...step });
        }
        if (pollIdx === 0) return json(job);
        const result =
          kind === "artifacts_list"
            ? {
                schema: "pgai-artifacts-v1",
                files: [
                  { path: "flamegraph.svg", content_type: "image/svg+xml", bytes: 1024, size_bytes: 1024 },
                  { path: "observe.json", content_type: "application/json", bytes: 256, size_bytes: 256 },
                ],
              }
            : opts.artifactGetResult ?? {
                path: jobPathById.get(jobId),
                content: '{"tps":5000}',
                content_type: "application/json",
                bytes: 12,
                size_bytes: 12,
              };
        return json({ ...job, status: "done", outcome: "ok", result });
      }
      return new Response("not found", { status: 404 });
    },
  });

  const handle: ServerHandle = {
    url: `http://127.0.0.1:${server.port}/api/general`,
    calls,
    stop: () => server.stop(true),
  };
  cleanups.push(handle.stop);
  return handle;
}

function makeEnv(apiBaseUrl: string, apiKey = "test-org-token"): string {
  const prev = {
    XDG_CONFIG_HOME: process.env.XDG_CONFIG_HOME,
    PGAI_API_KEY: process.env.PGAI_API_KEY,
    PGAI_API_BASE_URL: process.env.PGAI_API_BASE_URL,
    PGAI_UI_BASE_URL: process.env.PGAI_UI_BASE_URL,
    PGAI_FORGE_POLL_INTERVAL_MS: process.env.PGAI_FORGE_POLL_INTERVAL_MS,
  };
  const cfgDir = mkdtempSync(resolve(tmpdir(), "pgai-forge-mcp-"));
  process.env.XDG_CONFIG_HOME = cfgDir;
  process.env.PGAI_API_KEY = apiKey;
  process.env.PGAI_API_BASE_URL = apiBaseUrl;
  process.env.PGAI_UI_BASE_URL = "https://console.example";
  process.env.PGAI_FORGE_POLL_INTERVAL_MS = "1";
  cleanups.push(() => {
    for (const [k, v] of Object.entries(prev)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
    rmSync(cfgDir, { recursive: true, force: true });
  });
  return cfgDir;
}

describe("Forge MCP tools (postgresai#609)", () => {
  test("forge_runs_list sends p_issue_id and returns the runs", async () => {
    const api = startFakeConsole();
    makeEnv(api.url);
    const res = await handleToolCall({
      params: { name: "forge_runs_list", arguments: { issue_id: "iss-12" } },
    });
    expect(res.isError).toBe(false);
    const runs = JSON.parse(res.content[0].text);
    expect(runs).toHaveLength(1);
    expect(runs[0].cloud_provider).toBe("hetzner");
    expect(runs[0].actual_cost_usd).toBe(4.2);
    expect(api.calls[0].fn).toBe("forge_runs_list");
    expect(api.calls[0].body).toEqual({ p_issue_id: "iss-12" });
  });

  test("forge_run_get sends p_run_id and builds canonical Console Monitoring Archive URL", async () => {
    const api = startFakeConsole();
    makeEnv(api.url);
    const res = await handleToolCall({
      params: { name: "forge_run_get", arguments: { run_id: "run-101" } },
    });
    expect(res.isError).toBe(false);
    const parsed = JSON.parse(res.content[0].text);
    expect(parsed.id).toBe("run-101");
    expect(parsed.monitoring_instance_id).toBe(INSTANCE_ID);
    expect(parsed.monitoring_archive_url).toBe(`https://console.example/acme/monitoring/instances/${INSTANCE_ID}/dashboards?tab=archive`);
    expect(api.calls[0].fn).toBe("forge_run_get");
    expect(api.calls[0].body).toEqual({ p_run_id: "run-101" });
  });

  test("forge_run_request sends exact p_* payload and validates max_usd > 0 & provider", async () => {
    const api = startFakeConsole();
    makeEnv(api.url);

    const ok = await handleToolCall({
      params: {
        name: "forge_run_request",
        arguments: {
          issue_id: "iss-12",
          prompt: "Benchmark index scan",
          max_usd: 12.1234,
          provider: "aws",
          idempotency_key: "mcp-idem-1",
        },
      },
    });
    expect(ok.isError).toBe(false);
    expect(JSON.parse(ok.content[0].text).id).toBe("run-102");
    expect(api.calls[0].fn).toBe("forge_run_create");
    expect(api.calls[0].body).toEqual({
      p_issue_id: "iss-12",
      p_prompt: "Benchmark index scan",
      p_max_cost_cap_usd: 12.1234,
      p_cloud_provider: "aws",
      p_idempotency_key: "mcp-idem-1",
    });

    for (const badUsd of [12.12345, 1.000000000001]) {
      const tooPrecise = await handleToolCall({
        params: {
          name: "forge_run_request",
          arguments: { issue_id: "iss-12", prompt: "Benchmark", max_usd: badUsd },
        },
      });
      expect(tooPrecise.isError).toBe(true);
      expect(tooPrecise.content[0].text).toBe("max_usd supports at most 4 decimal places");
    }

    const badCap = await handleToolCall({
      params: {
        name: "forge_run_request",
        arguments: { issue_id: "iss-12", prompt: "Benchmark", max_usd: 0 },
      },
    });
    expect(badCap.isError).toBe(true);
    expect(badCap.content[0].text).toContain("max_usd must be a number greater than 0");

    const badProvider = await handleToolCall({
      params: {
        name: "forge_run_request",
        arguments: { issue_id: "iss-12", prompt: "Benchmark", max_usd: 5, provider: "digitalocean" },
      },
    });
    expect(badProvider.isError).toBe(true);
    expect(badProvider.content[0].text).toContain("provider must be one of: hetzner, aws, gcp");
    expect(api.calls).toHaveLength(1);
  });

  test("forge_artifacts_list and forge_artifact_get resolve monitoring_instance_id and poll monitoring_artifact_result", async () => {
    const api = startFakeConsole();
    makeEnv(api.url);

    const listRes = await handleToolCall({
      params: { name: "forge_artifacts_list", arguments: { run_id: "run-101" } },
    });
    expect(listRes.isError).toBe(false);
    expect(JSON.parse(listRes.content[0].text)).toHaveLength(2);
    expect(api.calls.map((c) => c.fn)).toEqual([
      "forge_run_get",
      "monitoring_artifacts_list",
      "monitoring_artifact_result",
      "monitoring_artifact_result",
    ]);
    expect(api.calls[1].body).toEqual({ p_instance_id: INSTANCE_ID });
    expect(api.calls[2].body).toEqual({ p_job_id: "mcp-list-1" });

    api.calls.length = 0;
    const getRes = await handleToolCall({
      params: { name: "forge_artifact_get", arguments: { run_id: "run-101", path: "observe.json" } },
    });
    expect(getRes.isError).toBe(false);
    expect(JSON.parse(getRes.content[0].text)).toEqual({
      path: "observe.json",
      content_type: "application/json",
      bytes: 12,
      size_bytes: 12,
      content: '{"tps":5000}',
    });
    expect(api.calls.map((c) => c.fn)).toEqual([
      "forge_run_get",
      "monitoring_artifact_get",
      "monitoring_artifact_result",
      "monitoring_artifact_result",
    ]);
    expect(api.calls[1].body).toEqual({ p_instance_id: INSTANCE_ID, p_path: "observe.json" });
    expect(api.calls[2].body).toEqual({ p_job_id: "mcp-get-2" });
  });

  test("preserves leading/trailing spaces in artifact path and enforces deadline before next poll fetch", async () => {
    const api = startFakeConsole();
    makeEnv(api.url);

    const res = await handleToolCall({
      params: { name: "forge_artifact_get", arguments: { run_id: "run-101", path: " report.txt " } },
    });
    expect(res.isError).toBe(false);
    expect(api.calls[1].fn).toBe("monitoring_artifact_get");
    expect(api.calls[1].body).toEqual({ p_instance_id: INSTANCE_ID, p_path: " report.txt " });
    expect(JSON.parse(res.content[0].text).path).toBe(" report.txt ");

    // Strict deadline check before firing any poll fetch: maxWaitMs = 0 sends 0 monitoring_artifact_result calls
    api.calls.length = 0;
    await expect(
      listForgeArtifacts(
        { apiKey: "test-org-token", apiBaseUrl: api.url },
        "run-101",
        { jobId: "expired-before-poll", maxWaitMs: 0 },
      ),
    ).rejects.toThrow("timed out waiting for artifact job expired-before-poll");
    expect(api.calls).toHaveLength(0);

    // Direct getForgeArtifact also preserves exact path without trimming
    await getForgeArtifact(
      { apiKey: "test-org-token", apiBaseUrl: api.url },
      "run-101",
      " report.txt ",
      { pollIntervalMs: 1 },
    );
    expect(api.calls[1].body).toEqual({ p_instance_id: INSTANCE_ID, p_path: " report.txt " });
  });

  test("forge_artifacts_list supports job_id resume, timeout_s, and surfaces outcome !== 'ok'", async () => {
    const apiResume = startFakeConsole({
      pollSequence: [{ status: "done", outcome: "ok", result: { files: [{ path: "pgbench.log", bytes: 42 }] } }],
    });
    makeEnv(apiResume.url);

    const resumed = await handleToolCall({
      params: { name: "forge_artifacts_list", arguments: { run_id: "run-101", job_id: "resume-uuid", timeout_s: 300 } },
    });
    expect(resumed.isError).toBe(false);
    expect(JSON.parse(resumed.content[0].text)).toEqual([{ path: "pgbench.log", bytes: 42 }]);
    expect(apiResume.calls.map((c) => c.fn)).toEqual(["monitoring_artifact_result"]);
    expect(apiResume.calls[0].body).toEqual({ p_job_id: "resume-uuid" });

    const apiErr = startFakeConsole({
      pollSequence: [{ kind: "artifact_get", status: "done", outcome: "error", error: "archive read error", failure_class: "store_error" }],
    });
    makeEnv(apiErr.url);

    const failed = await handleToolCall({
      params: { name: "forge_artifact_get", arguments: { run_id: "run-101", path: "observe.json" } },
    });
    expect(failed.isError).toBe(true);
    expect(failed.content[0].text).toContain("archive read error");
  });

  test("forge_artifacts_list returns clean error when monitoring_instance_id is null", async () => {
    const api = startFakeConsole({ run: { id: "run-pending", status: "queued", monitoring_instance_id: null } });
    makeEnv(api.url);

    const res = await handleToolCall({
      params: { name: "forge_artifacts_list", arguments: { run_id: "run-pending" } },
    });
    expect(res.isError).toBe(true);
    expect(res.content[0].text).toContain("Archive pending: no monitoring instance attached to this run yet");
    expect(api.calls.map((c) => c.fn)).toEqual(["forge_run_get"]);
  });

  test("global token requires org_id and forwards both x-pgai-org-id header and p_org_id body", async () => {
    const api = startFakeConsole();
    makeEnv(api.url, "pai_global_test");

    const missing = await handleToolCall({
      params: { name: "forge_runs_list", arguments: {} },
    });
    expect(missing.isError).toBe(true);
    expect(api.calls).toHaveLength(0);

    const ok = await handleToolCall({
      params: { name: "forge_runs_list", arguments: { org_id: 7957 } },
    });
    expect(ok.isError).toBe(false);
    expect(api.calls[0].headers["x-pgai-org-id"]).toBe("7957");
    expect(api.calls[0].body).toEqual({ p_org_id: 7957 });
  });

  test("surfaces server 403 entitlement refusal as MCP tool error", async () => {
    const api = startFakeConsole({
      refusal: {
        fn: "forge_run_create",
        status: 403,
        body: { message: "Forbidden", details: "Forge Private Beta is not enabled for this organization." },
      },
    });
    makeEnv(api.url);

    const res = await handleToolCall({
      params: {
        name: "forge_run_request",
        arguments: { issue_id: "iss-1", prompt: "test", max_usd: 10 },
      },
    });
    expect(res.isError).toBe(true);
    expect(res.content[0].text).toBe("Forge Private Beta is not enabled for this organization.");
  });

  test("forge_artifact_get unpacks gzip+base64: text as text, anything else as base64, byte for byte", async () => {
    const svg = Buffer.from("﻿<svg>" + "<g>wait: CPU · ждать ☕</g>\r\n".repeat(70_000) + "</svg>"); // over 2 MB
    const binary = Buffer.concat([Buffer.from([0x50, 0, 0xff]), Buffer.alloc(300_000, 0x41)]);
    for (const [data, encoding] of [[svg, undefined], [binary, "base64"]] as const) {
      const api = startFakeConsole({
        artifactGetResult: {
          path: "f.bin", content: gzipSync(data).toString("base64"), encoding: "gzip+base64",
          content_type: "application/octet-stream", bytes: data.length, size_bytes: data.length,
        },
      });
      makeEnv(api.url);
      const res = await handleToolCall({
        params: { name: "forge_artifact_get", arguments: { run_id: "run-101", path: "f.bin" } },
      });
      expect(res.isError).toBe(false);
      const artifact = JSON.parse(res.content[0].text);
      expect(artifact.encoding).toBe(encoding);
      expect(Buffer.from(artifact.content, encoding ?? "utf8").equals(data)).toBe(true);
    }
  });

  test("polls are paced by the shared ladders: quick looks, then backoff; longer pauses after a failure", async () => {
    const queued = { status: "queued" };
    const api = startFakeConsole({
      pollSequence: [queued, queued, queued, queued, queued, queued, { http: 503 }, { http: 503 }, { status: "done", outcome: "ok", result: { files: [] } }],
    });
    makeEnv(api.url);
    delete process.env.PGAI_FORGE_POLL_INTERVAL_MS;
    const pauses: number[] = [];
    await listForgeArtifacts({ apiKey: "test-org-token", apiBaseUrl: api.url }, "run-101", {
      sleep: async (ms) => { pauses.push(ms); },
    });
    expect(pauses).toEqual([500, 500, 500, 500, 1000, 2000, 1000, 2000]);
  });

  test("five failed polls in a row: the error names the tool and job_id to resume with, no CLI flags", async () => {
    const api = startFakeConsole({ pollSequence: [{ http: 502 }] });
    makeEnv(api.url);
    const res = await handleToolCall({
      params: { name: "forge_artifact_get", arguments: { run_id: "run-101", path: "observe.json" } },
    });
    expect(res.isError).toBe(true);
    expect(api.calls.filter((c) => c.fn === "monitoring_artifact_result")).toHaveLength(5);
    expect(res.content[0].text).toContain(
      `call forge_artifact_get again with the same arguments, instance_id "${INSTANCE_ID}" and job_id "mcp-get-1".`,
    );
    expect(res.content[0].text).not.toMatch(/--|pgai forge/);
  });

  test("the artifact tools wait 50 s by default and then answer with the job id", async () => {
    const realNow = Date.now;
    cleanups.push(() => { Date.now = realNow; });
    for (const [name, jobId] of [["forge_artifacts_list", "mcp-list-1"], ["forge_artifact_get", "mcp-get-1"]] as const) {
      let skipped = 0;
      Date.now = () => realNow() + skipped;
      // Each poll takes 20 s: 20, 40, 60.
      const api = startFakeConsole({ onPoll: () => { skipped += 20_000; }, pollSequence: [{}] });
      makeEnv(api.url);
      const res = await handleToolCall({ params: { name, arguments: { run_id: "run-101", path: "observe.json" } } });
      expect(res.isError).toBe(true);
      expect(res.content[0].text).toContain("timed out waiting");
      expect(res.content[0].text).toContain(`job_id "${jobId}"`);
      expect(api.calls.filter((c) => c.fn === "monitoring_artifact_result")).toHaveLength(3);
      expect(JSON.stringify(mcpTools().find((t) => t.name === name)!.inputSchema)).toContain("default 50");
    }
  });

  test("no single request may outlast the wait by more than 5 s", async () => {
    const api = startFakeConsole();
    makeEnv(api.url);
    const timeouts = spyOn(AbortSignal, "timeout");
    cleanups.push(() => timeouts.mockRestore());
    await listForgeArtifacts({ apiKey: "test-org-token", apiBaseUrl: api.url }, "run-101", { maxWaitMs: 8_000 });
    expect(timeouts.mock.calls).toHaveLength(api.calls.length);
    for (const [ms] of timeouts.mock.calls) expect(ms).toBeLessThanOrEqual(8_000);
  });

  test("a resumed job of another kind or path is refused in the tools' own words", async () => {
    const api = startFakeConsole({
      pollSequence: [{ kind: "artifact_get", status: "done", outcome: "ok", result: { path: "a.svg", content: "A", bytes: 1 } }],
    });
    makeEnv(api.url);
    const list = await handleToolCall({
      params: { name: "forge_artifacts_list", arguments: { run_id: "run-101", job_id: "j1" } },
    });
    expect(list.isError).toBe(true);
    expect(list.content[0].text).toContain("call forge_artifact_get with its path");
    const other = await handleToolCall({
      params: { name: "forge_artifact_get", arguments: { run_id: "run-101", path: "b.svg", job_id: "j1" } },
    });
    expect(other.isError).toBe(true);
    expect(other.content[0].text).toContain("this job fetched 'a.svg', not 'b.svg'");
    for (const r of [list, other]) expect(r.content[0].text).not.toContain("--");
  });

  test("a run with several archives: the result names the one used, instance_id picks another", async () => {
    const api = startFakeConsole({
      run: { id: "run-101", org_alias: "acme", status: "completed", monitoring_instance_id: INSTANCE_ID, archives: [NEWEST, OLDER] },
    });
    makeEnv(api.url);
    for (const [name, args] of [["forge_artifacts_list", {}], ["forge_artifact_get", { path: "observe.json" }]] as const) {
      api.calls.length = 0;
      const call = (more: Body) => handleToolCall({ params: { name, arguments: { run_id: "run-101", ...args, ...more } } });
      const byDefault = await call({});
      expect(byDefault.isError).toBe(false);
      expect(() => JSON.parse(byDefault.content[0].text)).not.toThrow();
      expect(byDefault.content.slice(1).map((c) => c.text)).toEqual([
        `This run has 2 archives. Using ${INSTANCE_ID} (replica); choose another with instance_id: ${OLDER_ID} (primary).`,
      ]);
      const chosen = await call({ instance_id: OLDER_ID });
      expect(chosen.content).toHaveLength(1);
      expect(api.calls.filter((c) => c.body.p_instance_id).map((c) => c.body.p_instance_id)).toEqual([INSTANCE_ID, OLDER_ID]);
      const foreign = await call({ instance_id: "other" });
      expect(foreign.isError).toBe(true);
      expect(foreign.content[0].text).toContain("Instance 'other' is not an archive of this run");
    }
    const run = await handleToolCall({ params: { name: "forge_run_get", arguments: { run_id: "run-101" } } });
    expect(JSON.parse(run.content[0].text).archives[1]).toEqual({
      ...OLDER, archive_url: `https://console.example/acme/monitoring/instances/${OLDER_ID}/dashboards?tab=archive`,
    });
  });

  test("forge_run_cancel sends p_run_id and returns the run, or the server's refusal", async () => {
    const api = startFakeConsole();
    makeEnv(api.url);
    const ok = await handleToolCall({ params: { name: "forge_run_cancel", arguments: { run_id: "run-101" } } });
    expect(ok.isError).toBe(false);
    expect(JSON.parse(ok.content[0].text).status).toBe("cancelled");
    expect(api.calls.map((c) => [c.fn, c.body])).toEqual([["forge_run_cancel", { p_run_id: "run-101" }]]);

    const refusing = startFakeConsole({
      refusal: { fn: "forge_run_cancel", status: 403, body: { message: "Permission Denied", details: "Only organization Admins can request or cancel Forge runs." } },
    });
    makeEnv(refusing.url);
    const refused = await handleToolCall({ params: { name: "forge_run_cancel", arguments: { run_id: "run-101" } } });
    expect(refused.isError).toBe(true);
    expect(refused.content[0].text).toBe("Only organization Admins can request or cancel Forge runs.");
  });

  test("forge_run_request: a lost reply names the key and the tools to use, and is not repeated", async () => {
    const api = startFakeConsole({ refusal: { fn: "forge_run_create", status: 504, body: { message: "Gateway Timeout" } } });
    makeEnv(api.url);
    const res = await handleToolCall({
      params: { name: "forge_run_request", arguments: { issue_id: "iss-1", prompt: "test", max_usd: 10 } },
    });
    expect(res.isError).toBe(true);
    expect(api.calls).toHaveLength(1);
    const key = api.calls[0].body.p_idempotency_key as string;
    expect(key).toMatch(/^[0-9a-f-]{36}$/);
    expect(res.content[0].text).toContain("the run may already exist");
    expect(res.content[0].text).toContain('forge_runs_list (issue_id "iss-1")');
    expect(res.content[0].text).toContain(`call forge_run_request again with the same arguments and idempotency_key "${key}"`);
    expect(res.content[0].text).not.toMatch(/--|pgai forge/);
  });

  test("a request that times out counts as a lost reply", async () => {
    const api = startFakeConsole({ hangCreate: true });
    await expect(
      createForgeRun(
        { apiKey: "test-org-token", apiBaseUrl: api.url, timeoutMs: 50 },
        { issueId: "iss-1", prompt: "test", maxUsd: 1, idempotencyKey: "k1" },
      ),
    ).rejects.toThrow(/request timed out after 50ms\n.*run may already exist[\s\S]*--idempotency-key k1$/);
  });

  test("forge_run_request tells the agent to get the user's approval first", () => {
    const { description } = mcpTools().find((t) => t.name === "forge_run_request")!;
    expect(description).toContain("first show the user the exact prompt and max_usd, and call this tool only after they explicitly approve both");
  });

  test("sends p_org_id only for an explicit org_id, never the saved config's", async () => {
    const api = startFakeConsole();
    const cfgDir = resolve(makeEnv(api.url), "postgresai");
    mkdirSync(cfgDir, { recursive: true });
    writeFileSync(resolve(cfgDir, "config.json"), JSON.stringify({ orgId: 4242 }));
    const request = { issue_id: "iss-1", prompt: "test", max_usd: 10 };
    await handleToolCall({ params: { name: "forge_runs_list", arguments: {} } });
    await handleToolCall({ params: { name: "forge_run_request", arguments: request } });
    await handleToolCall({ params: { name: "forge_run_request", arguments: { ...request, org_id: 7957 } } });
    expect(api.calls.map((c) => c.body.p_org_id)).toEqual([undefined, undefined, 7957]);
  });
});
