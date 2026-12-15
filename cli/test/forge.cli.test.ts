import { describe, test, expect } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { resolve } from "path";
import { gzipSync } from "zlib";

const INSTANCE_ID = "01a2c0de-0000-7000-8000-000000000401";
const OLDER_ID = "01a2c0de-0000-7000-8000-000000000302";
const UNFINISHED_ID = "01a2c0de-0000-7000-8000-000000000503";
const NEWEST = { instance_id: INSTANCE_ID, name: "replica", data_through: "2026-12-15T01:12:00+00:00" };
const OLDER = { instance_id: OLDER_ID, name: "primary", data_through: "2026-12-15T01:10:00+00:00" };
const UNFINISHED = { instance_id: UNFINISHED_ID, name: "standby", data_through: null };
const SEVERAL = {
  id: "run-001", org_alias: "acme", status: "completed", issue_id: "iss-42", monitoring_instance_id: INSTANCE_ID,
  archives: [NEWEST, OLDER, UNFINISHED],
};
const archiveUrl = (id: string) => `https://console.example/acme/monitoring/instances/${id}/dashboards?tab=archive`;

async function runCli(args: string[], env: Record<string, string>) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const proc = Bun.spawn([process.execPath, cliPath, ...args], {
    env: { ...process.env, CI: "1", PGAI_NO_FEEDBACK_TIP: "1", PGAI_FORGE_POLL_INTERVAL_MS: "1", ...env },
    stdout: "pipe",
    stderr: "pipe",
    stdin: "ignore",
  });
  const [status, stdout, stderr] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  return { status, stdout, stderr };
}

async function runTty(args: string[], env: Record<string, string>) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  let out = "";
  const proc = Bun.spawn([process.execPath, cliPath, ...args], {
    env: { ...process.env, PGAI_NO_FEEDBACK_TIP: "1", CI: "", PGAI_FORGE_POLL_INTERVAL_MS: "1", ...env },
    terminal: {
      cols: 200,
      rows: 60,
      data(_t, bytes) {
        out += new TextDecoder().decode(bytes);
      },
    },
  });
  const status = await proc.exited;
  return { status, raw: out, screen: out.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "").replace(/\r/g, "") };
}

type Body = Record<string, unknown>;

/** What the instance answers for a file, in the three forms it uses. */
function artifactReply(path: string, data: Buffer, encoding?: "base64" | "gzip+base64"): Body {
  const content =
    encoding === "gzip+base64" ? gzipSync(data).toString("base64") : data.toString(encoding === "base64" ? "base64" : "utf8");
  return {
    path, content, content_type: "application/octet-stream", bytes: data.length, size_bytes: data.length,
    ...(encoding ? { encoding } : {}),
  };
}

interface FakeApiOpts {
  runs?: Body[];
  run?: Body | null;
  createdRun?: Body;
  artifactListResult?: unknown;
  artifactGetResult?: Body;
  /** Replies to the polls of a job, the last one repeated; `http` answers that status instead. */
  pollSequence?: (Body & { http?: number })[];
  refusal?: { fn?: string; status: number; body: Body };
  /** How many enqueue calls find an earlier request of the caller still running. */
  busy?: number;
  /** The connection drops after forge_run_create was received. */
  dropCreate?: boolean;
}

function startFakeForgeApi(opts: FakeApiOpts = {}) {
  const calls: { fn: string; body: Body; headers: Record<string, string> }[] = [];
  const json = (b: unknown, status = 200) =>
    new Response(JSON.stringify(b), { status, headers: { "Content-Type": "application/json" } });

  const jobKindById = new Map<string, "artifacts_list" | "artifact_get">();
  const jobPathById = new Map<string, string>();
  const jobPollsById = new Map<string, number>();
  let jobCounter = 0;
  let busy = opts.busy ?? 0;

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const fn = url.pathname.split("/rpc/")[1] ?? "";
      const body = (req.method === "POST" ? await req.json().catch(() => ({})) : {}) as Body;
      calls.push({ fn, body, headers: Object.fromEntries(req.headers.entries()) });

      if (opts.refusal && (!opts.refusal.fn || opts.refusal.fn === fn)) {
        return json(opts.refusal.body, opts.refusal.status);
      }

      if (fn === "forge_runs_list") {
        return json(
          opts.runs ?? [
            {
              id: "run-001",
              org_id: 7957,
              org_alias: "acme",
              issue_id: "iss-42",
              wave_number: 1,
              monitoring_instance_id: INSTANCE_ID,
              archives: [NEWEST],
              cloud_provider: "hetzner",
              status: "completed",
              prompt: "Tune shared_buffers",
              estimated_cost_usd: 2.0,
              max_cost_cap_usd: 10.0,
              actual_cost_usd: 2.5,
              created_at: "2026-12-15T01:00:00Z",
              finished_at: "2026-12-15T01:12:00Z",
            },
            {
              id: "run-002",
              org_id: 7957,
              org_alias: "acme",
              issue_id: "iss-99",
              wave_number: 2,
              monitoring_instance_id: null,
              archives: [],
              cloud_provider: "aws",
              status: "running",
              prompt: "Benchmark vacuum",
              estimated_cost_usd: 0.75,
              max_cost_cap_usd: 25.0,
              actual_cost_usd: null,
              created_at: "2026-12-15T02:00:00Z",
              finished_at: null,
            },
          ],
        );
      }
      if (fn === "forge_run_get") {
        if (opts.run === null) return json(null);
        return json(
          opts.run ?? {
            id: body.p_run_id ?? "run-001",
            org_id: 7957,
            org_alias: "acme",
            issue_id: "iss-42",
            wave_number: 1,
            monitoring_instance_id: INSTANCE_ID,
            archives: [NEWEST],
            cloud_provider: "hetzner",
            status: "completed",
            prompt: "Tune shared_buffers",
            estimated_cost_usd: 2.0,
            max_cost_cap_usd: 10.0,
            actual_cost_usd: 2.5,
            created_at: "2026-12-15T01:00:00Z",
            finished_at: "2026-12-15T01:12:00Z",
          },
        );
      }
      if (fn === "forge_run_create") {
        if (opts.dropCreate) void server.stop(true);
        return json(
          opts.createdRun ?? {
            id: "run-new-1",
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
            created_at: "2026-12-15T03:00:00Z",
            finished_at: null,
          },
        );
      }
      if (fn === "forge_run_cancel") {
        return json({
          id: body.p_run_id, org_id: 7957, org_alias: "acme", issue_id: "iss-42", wave_number: 1,
          monitoring_instance_id: null, archives: [], cloud_provider: "hetzner", status: "cancelled", prompt: "Tune shared_buffers",
          estimated_cost_usd: null, max_cost_cap_usd: 10, actual_cost_usd: null,
          created_at: "2026-12-15T03:00:00Z", finished_at: "2026-12-15T03:05:00Z",
        });
      }
      if ((fn === "monitoring_artifacts_list" || fn === "monitoring_artifact_get") && busy > 0) {
        busy -= 1;
        return json({
          code: "PT409",
          message: "Conflict",
          details: "An artifact request of yours is still waiting for this instance; ask again when it is answered.",
        }, 409);
      }
      if (fn === "monitoring_artifacts_list") {
        const jobId = `job-list-${++jobCounter}`;
        jobKindById.set(jobId, "artifacts_list");
        return json({ job_id: jobId, kind: "artifacts_list", expires_in_s: 600 });
      }
      if (fn === "monitoring_artifact_get") {
        const jobId = `job-get-${++jobCounter}`;
        jobKindById.set(jobId, "artifact_get");
        jobPathById.set(jobId, String(body.p_path ?? ""));
        return json({ job_id: jobId, kind: "artifact_get", path: body.p_path, expires_in_s: 600 });
      }
      if (fn === "monitoring_artifact_result") {
        const jobId = String(body.p_job_id ?? "");
        const pollIdx = jobPollsById.get(jobId) ?? 0;
        jobPollsById.set(jobId, pollIdx + 1);

        const kind = jobKindById.get(jobId) ?? "artifacts_list";
        const job = { job_id: jobId, kind, status: "queued", outcome: null, result: null, failure_class: null, error: "" };
        if (opts.pollSequence) {
          const { http, ...step } = opts.pollSequence[Math.min(pollIdx, opts.pollSequence.length - 1)]!;
          if (http) return json({ message: "upstream unavailable" }, http);
          return json({ ...job, ...step });
        }

        // Default: queued on the first poll, done on the second
        if (pollIdx === 0) return json(job);
        const result =
          kind === "artifacts_list"
            ? opts.artifactListResult ?? {
                schema: "pgai-artifacts-v1",
                files: [
                  { path: "flamegraph.svg", content_type: "image/svg+xml", bytes: 2048, size_bytes: 2048 },
                  { path: "ash.svg", content_type: "image/svg+xml", bytes: 1536, size_bytes: 1536 },
                  { path: "pgbench.log", content_type: "text/plain", bytes: 512, size_bytes: 512 },
                  { path: "observe.json", content_type: "application/json", bytes: 256, size_bytes: 256 },
                ],
              }
            : opts.artifactGetResult ?? artifactReply(jobPathById.get(jobId) ?? "", Buffer.from("<svg>flamegraph</svg>"));
        return json({ ...job, status: "done", outcome: "ok", result });
      }
      return new Response("not found", { status: 404 });
    },
  });

  const env = {
    XDG_CONFIG_HOME: mkdtempSync(resolve(tmpdir(), "pgai-forge-test-")),
    PGAI_API_KEY: "test-key",
    PGAI_API_BASE_URL: `http://127.0.0.1:${server.port}/api/general`,
    PGAI_UI_BASE_URL: "https://console.example",
  };
  return {
    env,
    calls,
    stop: () => server.stop(true),
  };
}

describe("pgai forge runs", () => {
  test("lists waves and sends p_org_id / p_issue_id", async () => {
    const api = startFakeForgeApi();
    try {
      const tty = await runTty(["forge", "runs"], api.env);
      expect(tty.status).toBe(0);
      expect(tty.screen).toContain("run-001");
      expect(tty.screen).toContain("completed");
      expect(tty.screen).toContain("hetzner");
      expect(tty.screen).toContain("$2.50");
      expect(tty.screen).toContain("$10.00");
      expect(tty.screen).toContain("run-002");
      expect(tty.screen).toContain("aws");
      expect(tty.screen).toContain("$0.75");

      const r = await runCli(["forge", "runs", "--issue", "iss-42", "--org-id", "7957", "--json"], api.env);
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout)).toHaveLength(2);
      expect(api.calls[1].fn).toBe("forge_runs_list");
      expect(api.calls[1].body).toEqual({ p_org_id: 7957, p_issue_id: "iss-42" });
      expect(api.calls[1].headers["x-pgai-org-id"]).toBe("7957");
    } finally {
      api.stop();
    }
  });

  test("empty list prints a clean message on TTY", async () => {
    const api = startFakeForgeApi({ runs: [] });
    try {
      const tty = await runTty(["forge", "runs"], api.env);
      expect(tty.status).toBe(0);
      expect(tty.screen).toContain("No Forge runs found.");
    } finally {
      api.stop();
    }
  });

  test("control characters in the server's text do not reach the terminal", async () => {
    const run = { id: "run-001", status: "completed", issue_id: "iss\x1b[2J\x07\r1", cloud_provider: "aws" };
    const api = startFakeForgeApi({ runs: [run], run });
    const refused = startFakeForgeApi({ refusal: { status: 403, body: { message: "Forbidden", details: "no\x1b[2J\x07 access" } } });
    try {
      for (const args of [["forge", "runs"], ["forge", "run", "run-001"]]) {
        const tty = await runTty(args, api.env);
        expect(tty.status).toBe(0);
        expect(tty.raw).toContain("iss [2J  1");
        expect(tty.raw).not.toContain("\x1b[2J");
        expect(tty.raw).not.toContain("\x07");
      }
      const r = await runCli(["forge", "runs"], refused.env);
      expect(r.status).toBe(1);
      expect(r.stderr.trim()).toBe("no  access");
    } finally {
      api.stop();
      refused.stop();
    }
  });
});

describe("pgai forge run <run-id>", () => {
  test("sends p_run_id and formats canonical Console Monitoring Archive URL", async () => {
    const api = startFakeForgeApi();
    try {
      const tty = await runTty(["forge", "run", "run-001"], api.env);
      expect(tty.status).toBe(0);
      expect(tty.screen).toContain("Run:      run-001");
      expect(tty.screen).toContain("Status:   completed");
      expect(tty.screen).toContain("Provider: hetzner");
      expect(tty.screen).toContain("Cost:     $2.50 (max $10.00)");
      expect(tty.screen).toContain("Issue:    iss-42");
      expect(tty.screen).toContain("Wave:     1");
      expect(tty.screen).toContain(`Archive:  https://console.example/acme/monitoring/instances/${INSTANCE_ID}/dashboards?tab=archive`);
      expect(tty.screen).toContain("Finished: 2026-12-15T01:12:00Z");

      const r = await runCli(["forge", "run", "run-001", "--json"], api.env);
      expect(r.status).toBe(0);
      const parsed = JSON.parse(r.stdout);
      expect(parsed.id).toBe("run-001");
      expect(parsed.monitoring_instance_id).toBe(INSTANCE_ID);
      expect(parsed.monitoring_archive_url).toBe(`https://console.example/acme/monitoring/instances/${INSTANCE_ID}/dashboards?tab=archive`);
      expect(api.calls[1].fn).toBe("forge_run_get");
      expect(api.calls[1].body).toEqual({ p_run_id: "run-001" });
    } finally {
      api.stop();
    }
  });

  test("shows archive pending when monitoring_instance_id is null (never synthesizes /forge/runs/...)", async () => {
    const api = startFakeForgeApi({
      run: {
        id: "run-777",
        org_id: 7957,
        org_alias: "beta",
        issue_id: "iss-7",
        wave_number: 1,
        monitoring_instance_id: null,
        cloud_provider: "gcp",
        status: "queued",
        estimated_cost_usd: 1.2,
        max_cost_cap_usd: 15,
        actual_cost_usd: null,
        created_at: "2026-12-15T04:00:00Z",
        finished_at: null,
      },
    });
    try {
      const tty = await runTty(["forge", "run", "run-777"], api.env);
      expect(tty.status).toBe(0);
      expect(tty.screen).toContain("Archive:  (archive pending -- no monitoring instance assigned yet)");
      expect(tty.screen).not.toContain("/forge/runs/");

      const r = await runCli(["forge", "run", "run-777", "--json"], api.env);
      expect(r.status).toBe(0);
      const parsed = JSON.parse(r.stdout);
      expect(parsed.monitoring_instance_id).toBeNull();
      expect(parsed.monitoring_archive_url).toBeUndefined();
    } finally {
      api.stop();
    }
  });

  test("shows (org alias unavailable) when monitoring_instance_id is set but neither org_alias nor --org is available", async () => {
    const api = startFakeForgeApi({
      run: {
        id: "run-888",
        org_id: 7957,
        issue_id: "iss-8",
        monitoring_instance_id: INSTANCE_ID,
        cloud_provider: "hetzner",
        status: "completed",
      },
    });
    try {
      const tty = await runTty(["forge", "run", "run-888"], api.env);
      expect(tty.status).toBe(0);
      expect(tty.screen).toContain("Archive:  (org alias unavailable)");
      expect(tty.screen).not.toContain("/monitoring/instances/");

      const withOrg = await runTty(["forge", "run", "run-888", "--org", "my-org"], api.env);
      expect(withOrg.status).toBe(0);
      expect(withOrg.screen).toContain(`Archive:  https://console.example/my-org/monitoring/instances/${INSTANCE_ID}/dashboards?tab=archive`);
    } finally {
      api.stop();
    }
  });
});

describe("several archives in one run", () => {
  test("forge run prints every archive with its link, and --json carries the links", async () => {
    const named = "01a2c0de-0000-7000-8000-000000000999";
    const api = startFakeForgeApi({ run: SEVERAL });
    const apiNamed = startFakeForgeApi({ run: { ...SEVERAL, monitoring_instance_id: named, archives: [OLDER] } });
    try {
      const tty = await runTty(["forge", "run", "run-001"], api.env);
      expect(tty.status).toBe(0);
      expect(tty.screen.split("\n").filter((l) => l.startsWith("Archive:"))).toEqual([
        `Archive:  ${archiveUrl(INSTANCE_ID)} (replica, data through ${NEWEST.data_through}, default)`,
        `Archive:  ${archiveUrl(OLDER_ID)} (primary, data through ${OLDER.data_through})`,
        `Archive:  ${archiveUrl(UNFINISHED_ID)} (standby, not finished)`,
      ]);
      const { archives } = JSON.parse((await runCli(["forge", "run", "run-001", "--json"], api.env)).stdout);
      expect(archives).toEqual([NEWEST, OLDER, UNFINISHED].map((a) => ({ ...a, archive_url: archiveUrl(a.instance_id) })));

      // The instance named in the request is not one of the archives.
      const withNamed = await runTty(["forge", "run", "run-001"], apiNamed.env);
      expect(withNamed.screen).toContain(`Archive:  ${archiveUrl(named)} (default)\nArchive:  ${archiveUrl(OLDER_ID)} (primary,`);
    } finally {
      api.stop();
      apiNamed.stop();
    }
  });

  test("forge artifacts uses the default and says so on stderr, takes --instance, and refuses a foreign one", async () => {
    const api = startFakeForgeApi({ run: SEVERAL });
    const single = startFakeForgeApi();
    const instances = () => api.calls.filter((c) => c.fn === "monitoring_artifacts_list").map((c) => c.body.p_instance_id);
    try {
      const byDefault = await runCli(["forge", "artifacts", "run-001", "--json"], api.env);
      expect(byDefault.status).toBe(0);
      expect(JSON.parse(byDefault.stdout)).toHaveLength(4);
      expect(byDefault.stderr.trim()).toBe(
        `This run has 3 archives. Using ${INSTANCE_ID} (replica); choose another with --instance <id>: ` +
          `${OLDER_ID} (primary), ${UNFINISHED_ID} (standby).`,
      );

      const chosen = await runCli(["forge", "artifacts", "run-001", "--instance", OLDER_ID, "--json"], api.env);
      expect(chosen.status).toBe(0);
      expect(chosen.stderr).toBe("");
      expect(instances()).toEqual([INSTANCE_ID, OLDER_ID]);

      for (const extra of [[], ["--job-id", "j1"]]) {
        api.calls.length = 0;
        const foreign = await runCli(["forge", "artifacts", "run-001", "--instance", "other", ...extra], api.env);
        expect(foreign.status).toBe(1);
        expect(foreign.stderr).toContain(`Instance 'other' is not an archive of this run. Its archives: ${INSTANCE_ID} (replica), `);
        expect(api.calls.map((c) => c.fn)).toEqual(["forge_run_get"]);
      }

      expect((await runCli(["forge", "artifacts", "run-001"], single.env)).stderr).toBe("");
    } finally {
      api.stop();
      single.stop();
    }
  });

  test("only unfinished archives: no default, but --instance reads one", async () => {
    const api = startFakeForgeApi({ run: { ...SEVERAL, monitoring_instance_id: null, archives: [UNFINISHED] } });
    try {
      const r = await runCli(["forge", "artifacts", "run-001"], api.env);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain(`Not finished yet, choose one with --instance <id>: ${UNFINISHED_ID} (standby)`);
      expect((await runCli(["forge", "artifacts", "run-001", "--instance", UNFINISHED_ID], api.env)).status).toBe(0);
    } finally {
      api.stop();
    }
  });

  test("a server that sends no archives still works with the run's own instance", async () => {
    const { archives: _, ...run } = SEVERAL;
    const api = startFakeForgeApi({ run });
    try {
      const tty = await runTty(["forge", "run", "run-001"], api.env);
      expect(tty.screen).toContain(`Archive:  ${archiveUrl(INSTANCE_ID)}\n`);
      const r = await runCli(["forge", "artifacts", "run-001", "--instance", INSTANCE_ID], api.env);
      expect(r.status).toBe(0);
      expect(r.stderr).toBe("");
      expect(JSON.parse((await runCli(["forge", "run", "run-001", "--json"], api.env)).stdout)).not.toHaveProperty("archives");
    } finally {
      api.stop();
    }
  });
});

describe("pgai forge cancel", () => {
  test("sends p_run_id and prints the cancelled run", async () => {
    const api = startFakeForgeApi();
    try {
      const tty = await runTty(["forge", "cancel", "run-001"], api.env);
      expect(tty.status).toBe(0);
      expect(tty.screen).toContain("Run:      run-001");
      expect(tty.screen).toContain("Status:   cancelled");
      const r = await runCli(["forge", "cancel", "run-001", "--json"], api.env);
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout).status).toBe("cancelled");
      expect(api.calls.map((c) => [c.fn, c.body])).toEqual(Array(2).fill(["forge_run_cancel", { p_run_id: "run-001" }]));
    } finally {
      api.stop();
    }
  });

  test("says the run may be cancelled when the reply is lost", async () => {
    const api = startFakeForgeApi({ refusal: { fn: "forge_run_cancel", status: 502, body: { message: "Bad Gateway" } } });
    try {
      const r = await runCli(["forge", "cancel", "run-001"], api.env);
      expect(r.status).toBe(1);
      expect(r.stdout).toBe("");
      expect(r.stderr).toContain("the run may already be cancelled");
    } finally {
      api.stop();
    }
  });

  test("prints the server's refusal and exits 1", async () => {
    const api = startFakeForgeApi({
      refusal: {
        fn: "forge_run_cancel", status: 409,
        body: { message: "Conflict", details: "Only a queued Forge run can be cancelled.", hint: "Contact PostgresAI to stop a run that has started." },
      },
    });
    try {
      const r = await runCli(["forge", "cancel", "run-001"], api.env);
      expect(r.status).toBe(1);
      expect(r.stdout).toBe("");
      expect(r.stderr.trim()).toBe("Only a queued Forge run can be cancelled.\nHint: Contact PostgresAI to stop a run that has started.");
    } finally {
      api.stop();
    }
  });
});

describe("pgai forge request", () => {
  test("the printed retry command passes the same prompt through bash, byte for byte", async () => {
    const api = startFakeForgeApi({ refusal: { fn: "forge_run_create", status: 502, body: { message: "Bad Gateway" } } });
    try {
      for (const [prompt, ansi] of [
        ["two\nlines, it's $HOME `id` \\n", false],
        ["work_mem\t64MB\r\nit's a \\t \\\\ 'test' $HOME `id` 1\x1b[2J2\x07f \x7f \u009b   ждать ☕ $'x'", true],
      ] as const) {
        const r = await runCli(["forge", "request", "--issue", "iss-1", "--prompt", prompt, "--max-usd", "5"], api.env);
        expect(r.status).toBe(1);
        const command = r.stderr.slice(r.stderr.indexOf("  pgai forge request "));
        expect(command.includes("--prompt $'")).toBe(ansi);
        // The C locale: the escapes must not depend on the user's.
        const sh = Bun.spawnSync(["bash", "-c", `pgai() { printf '%s\\0' "$@"; }\n${command}`], { env: { PATH: process.env.PATH, LC_ALL: "C" } });
        const key = api.calls.at(-1)!.body.p_idempotency_key as string;
        expect(sh.stdout.toString().split("\0").slice(0, -1)).toEqual([
          "forge", "request", "--issue", "iss-1", "--prompt", prompt, "--max-usd", "5", "--idempotency-key", key,
        ]);
        expect(api.calls.at(-1)!.body.p_prompt).toBe(prompt);
      }
    } finally {
      api.stop();
    }
  });

  test("submits exact p_* payload to forge_run_create", async () => {
    const api = startFakeForgeApi();
    try {
      const r = await runCli(
        [
          "forge", "request",
          "--issue", "iss-42",
          "--prompt", "Compare shared_buffers 4GB vs 8GB under pgbench",
          "--max-usd", "15.1234",
          "--provider", "gcp",
          "--idempotency-key", "wave-key-001",
          "--org-id", "7957",
          "--json",
        ],
        api.env,
      );
      expect(r.status).toBe(0);
      const parsed = JSON.parse(r.stdout);
      expect(parsed.id).toBe("run-new-1");
      expect(parsed.status).toBe("queued");
      expect(api.calls).toHaveLength(1);
      expect(api.calls[0].fn).toBe("forge_run_create");
      expect(api.calls[0].body).toEqual({
        p_org_id: 7957,
        p_issue_id: "iss-42",
        p_prompt: "Compare shared_buffers 4GB vs 8GB under pgbench",
        p_max_cost_cap_usd: 15.1234,
        p_cloud_provider: "gcp",
        p_idempotency_key: "wave-key-001",
      });
    } finally {
      api.stop();
    }
  });

  test("validates --max-usd > 0, <= 4 decimal places, and --provider client-side before sending any request", async () => {
    const api = startFakeForgeApi();
    try {
      for (const badCap of ["0", "-10", "abc", "Infinity"]) {
        const r = await runCli(
          ["forge", "request", "--issue", "iss-1", "--prompt", "test", "--max-usd", badCap],
          api.env,
        );
        expect(r.status).toBe(1);
        expect(r.stderr).toContain("--max-usd must be a number greater than 0");
      }

      for (const tooPreciseVal of ["10.12345", "1.000000000001"]) {
        const tooPrecise = await runCli(
          ["forge", "request", "--issue", "iss-1", "--prompt", "test", "--max-usd", tooPreciseVal],
          api.env,
        );
        expect(tooPrecise.status).toBe(1);
        expect(tooPrecise.stderr.trim()).toBe("--max-usd supports at most 4 decimal places");
      }

      const tooHigh = await runCli(
        ["forge", "request", "--issue", "iss-1", "--prompt", "test", "--max-usd", "100001"],
        api.env,
      );
      expect(tooHigh.status).toBe(1);
      expect(tooHigh.stderr).toContain("--max-usd must be at most 100000");

      const badProv = await runCli(
        ["forge", "request", "--issue", "iss-1", "--prompt", "test", "--max-usd", "5", "--provider", "azure"],
        api.env,
      );
      expect(badProv.status).toBe(1);
      expect(badProv.stderr).toContain("--provider must be one of: hetzner, aws, gcp");
      expect(api.calls).toHaveLength(0);
    } finally {
      api.stop();
    }
  });

  test("always sends an idempotency key: a generated one when none is given", async () => {
    const api = startFakeForgeApi();
    try {
      const args = ["forge", "request", "--issue", "iss-1", "--prompt", "test", "--max-usd", "5", "--json"];
      for (let i = 0; i < 2; i++) expect((await runCli(args, api.env)).status).toBe(0);
      const keys = api.calls.map((c) => c.body.p_idempotency_key as string);
      expect(keys).toHaveLength(2);
      for (const k of keys) expect(k).toMatch(/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/);
      expect(keys[0]).not.toBe(keys[1]);
    } finally {
      api.stop();
    }
  });

  test("a lost reply (dropped connection or 5xx) says that the run may exist and prints the retry with the same key", async () => {
    for (const opts of [
      { dropCreate: true },
      { refusal: { fn: "forge_run_create", status: 502, body: { message: "Bad Gateway" } } },
    ]) {
      const api = startFakeForgeApi(opts);
      try {
        const r = await runCli(
          ["forge", "request", "--issue", "iss-1", "--prompt", "it's a test", "--max-usd", "5.5", "--provider", "aws", "--org-id", "7957"],
          api.env,
        );
        expect(r.status).toBe(1);
        expect(r.stdout).toBe("");
        // Never repeated by itself.
        expect(api.calls.map((c) => c.fn)).toEqual(["forge_run_create"]);
        expect(r.stderr).toContain("the run may already exist");
        expect(r.stderr).toContain("pgai forge runs --issue iss-1 --org-id 7957\n");
        expect(r.stderr).toContain(
          "pgai forge request --issue iss-1 --prompt 'it'\\''s a test' --max-usd 5.5 --provider aws --org-id 7957 " +
            `--idempotency-key ${api.calls[0].body.p_idempotency_key}\n`,
        );
      } finally {
        api.stop();
      }
    }
  });

  test("surfaces server access (403) and billing (402) refusals on stderr", async () => {
    for (const refusal of [
      { fn: "forge_run_create", status: 403, body: { message: "Forbidden", details: "Forge Private Beta is not enabled for this organization." } },
      { fn: "forge_run_create", status: 402, body: { message: "Payment Required", details: "Insufficient credit for this spend cap." } },
    ]) {
      const api = startFakeForgeApi({ refusal });
      try {
        const r = await runCli(
          ["forge", "request", "--issue", "iss-1", "--prompt", "test", "--max-usd", "5", "--json"],
          api.env,
        );
        expect(r.status).toBe(1);
        expect(r.stdout).toBe("");
        // A refusal created nothing: no word about a run that may exist.
        expect(r.stderr.trim()).toBe(refusal.body.details);
      } finally {
        api.stop();
      }
    }
  });
});

describe("pgai forge artifacts <run-id>", () => {
  test("resolves monitoring_instance_id, enqueues monitoring_artifacts_list, and polls monitoring_artifact_result", async () => {
    const api = startFakeForgeApi();
    try {
      const tty = await runTty(["forge", "artifacts", "run-001"], api.env);
      expect(tty.status).toBe(0);
      expect(tty.screen).toContain("flamegraph.svg");
      expect(tty.screen).toContain("2.0 KB");
      expect(tty.screen).toContain("pgbench.log");
      expect(tty.screen).toContain("512 B");

      api.calls.length = 0;
      const r = await runCli(["forge", "artifacts", "run-001", "--json"], api.env);
      expect(r.status).toBe(0);
      const list = JSON.parse(r.stdout);
      expect(list.map((a: { path: string }) => a.path)).toEqual([
        "flamegraph.svg",
        "ash.svg",
        "pgbench.log",
        "observe.json",
      ]);
      expect(api.calls.map((c) => c.fn)).toEqual([
        "forge_run_get",
        "monitoring_artifacts_list",
        "monitoring_artifact_result",
        "monitoring_artifact_result",
      ]);
      expect(api.calls[0].body).toEqual({ p_run_id: "run-001" });
      expect(api.calls[1].body).toEqual({ p_instance_id: INSTANCE_ID });
      expect(api.calls[2].body).toEqual({ p_job_id: "job-list-2" });
      expect(api.calls[3].body).toEqual({ p_job_id: "job-list-2" });
    } finally {
      api.stop();
    }
  });

  test("accepts result.artifacts with size_bytes as well as result.files with bytes", async () => {
    const api = startFakeForgeApi({
      artifactListResult: {
        artifacts: [{ path: "observe.json", content_type: "application/json", size_bytes: 333 }],
      },
    });
    try {
      const r = await runCli(["forge", "artifacts", "run-001", "--json"], api.env);
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout)).toEqual([
        { path: "observe.json", content_type: "application/json", size_bytes: 333 },
      ]);
    } finally {
      api.stop();
    }
  });

  test("returns clean archive pending error when monitoring_instance_id is null", async () => {
    const api = startFakeForgeApi({
      run: { id: "run-pending", status: "queued", monitoring_instance_id: null },
    });
    try {
      const r = await runCli(["forge", "artifacts", "run-pending"], api.env);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("Archive pending: no monitoring instance attached to this run yet");
      expect(api.calls.map((c) => c.fn)).toEqual(["forge_run_get"]);
    } finally {
      api.stop();
    }
  });

  test("--get enqueues monitoring_artifact_get, polls monitoring_artifact_result, and writes stdout or --out", async () => {
    const dir = mkdtempSync(resolve(tmpdir(), "pgai-forge-out-"));
    const api = startFakeForgeApi();
    const apiB64 = startFakeForgeApi({
      artifactGetResult: artifactReply("pgbench.log", Buffer.from("tps = 4321.0\n"), "base64"),
    });
    try {
      const raw = await runCli(["forge", "artifacts", "run-001", "--get", "flamegraph.svg"], api.env);
      expect(raw.status).toBe(0);
      expect(raw.stdout).toBe("<svg>flamegraph</svg>");
      expect(api.calls.map((c) => c.fn)).toEqual([
        "forge_run_get",
        "monitoring_artifact_get",
        "monitoring_artifact_result",
        "monitoring_artifact_result",
      ]);
      expect(api.calls[1].body).toEqual({ p_instance_id: INSTANCE_ID, p_path: "flamegraph.svg" });

      const out1 = resolve(dir, "nested", "pgbench.log");
      const r1 = await runCli(["forge", "artifacts", "run-001", "--get", "pgbench.log", "--out", out1, "--json"], apiB64.env);
      expect(r1.status).toBe(0);
      expect(readFileSync(out1, "utf8")).toBe("tps = 4321.0\n");
      expect(JSON.parse(r1.stdout)).toEqual({ run_id: "run-001", path: "pgbench.log", out: out1, bytes: 13 });

      api.calls.length = 0;
      const padded = await runCli(["forge", "artifacts", "run-001", "--get", " report.txt ", "--json"], api.env);
      expect(padded.status).toBe(0);
      expect(api.calls[1].body).toEqual({ p_instance_id: INSTANCE_ID, p_path: " report.txt " });
      expect(JSON.parse(padded.stdout).path).toBe(" report.txt ");
    } finally {
      api.stop();
      apiB64.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("a file arrives byte for byte: base64, gzip+base64 text and gzip+base64 binary", async () => {
    const dir = mkdtempSync(resolve(tmpdir(), "pgai-forge-bytes-"));
    const allBytes = Buffer.from(Array.from({ length: 256 }, (_, i) => i));
    // A byte order mark, multi-byte characters and CRLF. Under 64 KB as JSON: bun (not node, which runs
    // the published CLI) cuts a longer console.log to a pipe. forge.mcp.test.ts has a 2 MB file.
    const svg = Buffer.from("﻿<svg>" + "<g>wait: CPU · ждать ☕</g>\r\n".repeat(1_000) + "</svg>");
    const withNul = Buffer.concat([Buffer.from("valid UTF-8 but\0"), Buffer.alloc(30_000, 0x41)]);
    const notUtf8 = Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.alloc(30_000, 0x41)]);
    try {
      for (const [data, encoding, isText] of [
        [allBytes, "base64", false],
        [svg, "gzip+base64", true],
        [withNul, "gzip+base64", false],
        [notUtf8, "gzip+base64", false],
      ] as const) {
        const api = startFakeForgeApi({ artifactGetResult: artifactReply("f.bin", data, encoding) });
        try {
          const get = ["forge", "artifacts", "run-001", "--get", "f.bin"];
          const out = resolve(dir, "f.bin");
          const saved = await runCli([...get, "--out", out], api.env);
          expect(saved.status).toBe(0);
          expect(readFileSync(out).equals(data)).toBe(true);

          const shown = JSON.parse((await runCli([...get, "--json"], api.env)).stdout);
          expect(shown.encoding).toBe(isText ? undefined : "base64");
          expect(Buffer.from(shown.content, isText ? "utf8" : "base64").equals(data)).toBe(true);

          if (isText) expect((await runCli(get, api.env)).stdout === data.toString("utf8").replace(/^﻿/, "")).toBe(true);
        } finally {
          api.stop();
        }
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("refuses an unknown encoding, a broken archive and more than 10 MiB, and writes no file", async () => {
    const dir = mkdtempSync(resolve(tmpdir(), "pgai-forge-bad-"));
    try {
      for (const [result, message] of [
        [{ ...artifactReply("f.log", Buffer.from("x")), encoding: "zstd+base64" }, "an encoding this version cannot read: 'zstd+base64'"],
        [{ ...artifactReply("f.log", Buffer.from("x"), "base64"), encoding: "gzip+base64" }, "could not be unpacked"],
        [artifactReply("f.log", Buffer.alloc(10 * 1024 * 1024 + 1, 0x61), "gzip+base64"), "is larger than 10 MiB"],
      ] as const) {
        const api = startFakeForgeApi({ artifactGetResult: result });
        try {
          const out = resolve(dir, "f.log");
          const r = await runCli(["forge", "artifacts", "run-001", "--get", "f.log", "--out", out], api.env);
          expect(r.status).toBe(1);
          expect(r.stderr).toContain(message);
          expect(existsSync(out)).toBe(false);
        } finally {
          api.stop();
        }
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("at a terminal, prints text and refuses binary data and control characters", async () => {
    for (const [data, encoding, ok] of [
      [Buffer.from("tps = 1\r\n\tlatency = 2\n"), undefined, true],
      [Buffer.from("tps\x1b[2J = 1\n"), undefined, false],
      [Buffer.from("tps = 1\rtps = 2\n"), undefined, false],
      [Buffer.from([0, 1, 2]), "base64", false],
    ] as const) {
      const api = startFakeForgeApi({ artifactGetResult: artifactReply("f.log", data, encoding) });
      try {
        const tty = await runTty(["forge", "artifacts", "run-001", "--get", "f.log"], api.env);
        expect(tty.status).toBe(ok ? 0 : 1);
        if (ok) expect(tty.screen).toContain("latency = 2");
        else expect(tty.screen.trim()).toBe("'f.log' has binary data or control characters: save it with --out <file>.");
      } finally {
        api.stop();
      }
    }
  });

  test("waits while an earlier request of the caller holds the slot, within the timeout", async () => {
    const api = startFakeForgeApi({ busy: 2 });
    const stuck = startFakeForgeApi({ busy: Infinity });
    try {
      const r = await runCli(["forge", "artifacts", "run-001", "--json"], api.env);
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout)).toHaveLength(4);
      expect(api.calls.filter((c) => c.fn === "monitoring_artifacts_list")).toHaveLength(3);

      const late = await runCli(["forge", "artifacts", "run-001", "--timeout-s", "1"], stuck.env);
      expect(late.status).toBe(1);
      expect(late.stderr).toContain("timed out waiting for an earlier request to finish");
    } finally {
      api.stop();
      stuck.stop();
    }
  });

  test("failed polls: goes on after four, gives up after five in a row with the resume command", async () => {
    const down = { http: 502 };
    const recovers = startFakeForgeApi({
      pollSequence: [
        down, down, down, down, { status: "running" }, down, down, down, down,
        { status: "done", outcome: "ok", result: { files: [{ path: "ash.svg", bytes: 100 }] } },
      ],
    });
    const dead = startFakeForgeApi({ pollSequence: [down] });
    try {
      const ok = await runCli(["forge", "artifacts", "run-001", "--json"], recovers.env);
      expect(ok.status).toBe(0);
      expect(JSON.parse(ok.stdout)).toEqual([{ path: "ash.svg", bytes: 100 }]);

      const r = await runCli(
        ["forge", "artifacts", "run-001", "--get", "my file.svg", "--out", "/tmp/never.svg", "--org-id", "7957"],
        dead.env,
      );
      expect(r.status).toBe(1);
      expect(dead.calls.filter((c) => c.fn === "monitoring_artifact_result")).toHaveLength(5);
      expect(r.stderr).toContain("5 polls in a row failed for artifact job job-get-1");
      expect(r.stderr).toContain(
        `pgai forge artifacts run-001 --instance ${INSTANCE_ID} --get 'my file.svg' --out /tmp/never.svg --org-id 7957 --job-id job-get-1\n`,
      );

      const list = await runCli(["forge", "artifacts", "run-001"], dead.env);
      expect(list.stderr).toContain(`pgai forge artifacts run-001 --instance ${INSTANCE_ID} --job-id job-list-2\n`);

      // Resumed without an instance: the job does not say which one it reads.
      const resumed = await runCli(["forge", "artifacts", "run-001", "--job-id", "j9"], dead.env);
      expect(resumed.stderr).toContain("pgai forge artifacts run-001 --job-id j9\n");
    } finally {
      recovers.stop();
      dead.stop();
    }
  });

  test("a resumed job must be of the asked kind and path", async () => {
    const dir = mkdtempSync(resolve(tmpdir(), "pgai-forge-resume-"));
    const fileJob = startFakeForgeApi({
      pollSequence: [{ kind: "artifact_get", status: "done", outcome: "ok", result: artifactReply("a.svg", Buffer.from("A")) }],
    });
    const listJob = startFakeForgeApi();
    try {
      const noGet = await runCli(["forge", "artifacts", "run-001", "--job-id", "j1"], fileJob.env);
      expect(noGet.status).toBe(1);
      expect(noGet.stdout).toBe("");
      expect(noGet.stderr).toContain("job j1 fetches one file, it does not list them");
      expect(noGet.stderr).toContain("add --get <path>");

      const out = resolve(dir, "b.svg");
      const otherPath = await runCli(["forge", "artifacts", "run-001", "--job-id", "j1", "--get", "b.svg", "--out", out], fileJob.env);
      expect(otherPath.status).toBe(1);
      expect(otherPath.stderr).toContain("this job fetched 'a.svg', not 'b.svg'");
      expect(existsSync(out)).toBe(false);

      const samePath = await runCli(["forge", "artifacts", "run-001", "--job-id", "j1", "--get", "a.svg"], fileJob.env);
      expect(samePath.status).toBe(0);
      expect(samePath.stdout).toBe("A");

      const getFromList = await runCli(["forge", "artifacts", "run-001", "--job-id", "j2", "--get", "a.svg"], listJob.env);
      expect(getFromList.status).toBe(1);
      expect(getFromList.stderr).toContain("job j2 lists the files, it does not fetch one");
    } finally {
      fileJob.stop();
      listJob.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("handles strict outcome === 'ok', failed, expired, 409, and --job-id resume", async () => {
    const apiBadOutcome = startFakeForgeApi({
      pollSequence: [{ status: "done", outcome: "error", error: "the file was not found", failure_class: "not_found" }],
    });
    const apiMissingOutcome = startFakeForgeApi({
      pollSequence: [{ status: "done", result: { files: [{ path: "ash.svg", bytes: 100 }] } }],
    });
    const apiResumeOk = startFakeForgeApi({
      pollSequence: [{ status: "done", outcome: "ok", result: { files: [{ path: "ash.svg", bytes: 100 }] } }],
    });
    const apiFail = startFakeForgeApi({
      pollSequence: [{ status: "running" }, { status: "failed", failure_class: "timeout" }],
    });
    const apiExp = startFakeForgeApi({
      pollSequence: [{ status: "expired" }],
    });
    const api409 = startFakeForgeApi({
      refusal: { fn: "monitoring_artifacts_list", status: 409, body: { message: "Conflict", details: "This monitoring instance is not active." } },
    });
    try {
      const rBad = await runCli(["forge", "artifacts", "run-001"], apiBadOutcome.env);
      expect(rBad.status).toBe(1);
      expect(rBad.stderr).toContain("the file was not found");

      const rMissing = await runCli(["forge", "artifacts", "run-001"], apiMissingOutcome.env);
      expect(rMissing.status).toBe(1);
      expect(rMissing.stderr).toContain("artifact job finished without outcome 'ok'");

      const rResume = await runCli(
        ["forge", "artifacts", "run-001", "--job-id", "existing-job-uuid", "--timeout-s", "300", "--json"],
        apiResumeOk.env,
      );
      expect(rResume.status).toBe(0);
      expect(JSON.parse(rResume.stdout)).toEqual([{ path: "ash.svg", bytes: 100 }]);
      expect(apiResumeOk.calls.map((c) => c.fn)).toEqual(["monitoring_artifact_result"]);
      expect(apiResumeOk.calls[0].body).toEqual({ p_job_id: "existing-job-uuid" });

      const r1 = await runCli(["forge", "artifacts", "run-001"], apiFail.env);
      expect(r1.status).toBe(1);
      expect(r1.stderr).toContain("artifact job failed (timeout)");

      const r2 = await runCli(["forge", "artifacts", "run-001", "--get", "ash.svg"], apiExp.env);
      expect(r2.status).toBe(1);
      expect(r2.stderr).toContain("expired before completion");

      const r409 = await runCli(["forge", "artifacts", "run-001"], api409.env);
      expect(r409.status).toBe(1);
      expect(r409.stderr.trim()).toBe("This monitoring instance is not active.");
      expect(api409.calls.filter((c) => c.fn === "monitoring_artifacts_list")).toHaveLength(1);

      const badTimeout = await runCli(["forge", "artifacts", "run-001", "--timeout-s", "901"], apiResumeOk.env);
      expect(badTimeout.status).toBe(1);
      expect(badTimeout.stderr).toContain("--timeout-s must be a whole number between 1 and 900");
    } finally {
      apiBadOutcome.stop();
      apiMissingOutcome.stop();
      apiResumeOk.stop();
      apiFail.stop();
      apiExp.stop();
      api409.stop();
    }
  });

  test("--out without --get is refused client-side", async () => {
    const api = startFakeForgeApi();
    try {
      const r = await runCli(["forge", "artifacts", "run-001", "--out", "/tmp/x.svg"], api.env);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("--out requires --get <path>");
      expect(api.calls).toHaveLength(0);
    } finally {
      api.stop();
    }
  });
});

describe("pgai forge auth and org scope", () => {
  test("the saved config's organization is never sent", async () => {
    const api = startFakeForgeApi();
    const cfgDir = resolve(api.env.XDG_CONFIG_HOME, "postgresai");
    mkdirSync(cfgDir, { recursive: true });
    writeFileSync(resolve(cfgDir, "config.json"), JSON.stringify({ orgId: 4242 }));
    try {
      expect((await runCli(["forge", "runs"], api.env)).status).toBe(0);
      const r = await runCli(["forge", "request", "--issue", "iss-1", "--prompt", "test", "--max-usd", "5"], api.env);
      expect(r.status).toBe(0);
      expect(api.calls.map((c) => c.fn)).toEqual(["forge_runs_list", "forge_run_create"]);
      for (const c of api.calls) expect(c.body).not.toHaveProperty("p_org_id");
    } finally {
      api.stop();
    }
  });

  test("global token without --org is refused before sending any request", async () => {
    const api = startFakeForgeApi();
    try {
      const r = await runCli(["forge", "runs", "--json"], { ...api.env, PGAI_API_KEY: "pai_global_test" });
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("--org <alias>");
      expect(api.calls).toHaveLength(0);
    } finally {
      api.stop();
    }
  });

  test("no API key prints auth guidance and exits 1", async () => {
    const api = startFakeForgeApi();
    try {
      const r = await runCli(["forge", "runs"], { ...api.env, PGAI_API_KEY: "" });
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("API key is required");
    } finally {
      api.stop();
    }
  });
});
