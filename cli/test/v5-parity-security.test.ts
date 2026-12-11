import { afterEach, describe, expect, mock, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import * as yaml from "js-yaml";
import { Command } from "commander";
import { listClones } from "../lib/dblab";
import { startCommand } from "../lib/joe";
import { uploadFile, downloadFile } from "../lib/storage";
import {
  cloudTransport,
  DblabV5Client,
  EngineHttpError,
  engineTransport,
  resolveV5Target,
  type HttpMethod,
  type Transport,
} from "../lib/dblab-v5";
import { registerDblabV5Commands, runJoeV5 } from "../lib/dblab-v5-commands";
import { runOptimizationLoop } from "../lib/joe-optimize";

const origFetch = globalThis.fetch;
const tmpDirs: string[] = [];

function makeTmpDir(prefix: string): string {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tmpDirs.push(d);
  return d;
}

afterEach(() => {
  globalThis.fetch = origFetch;
  while (tmpDirs.length > 0) {
    const d = tmpDirs.pop();
    if (d) fs.rmSync(d, { recursive: true, force: true });
  }
});

describe("HIGH #2: authenticated fetches enforce redirect: 'error' and refuse 3xx redirects", () => {
  test("Cloud DBLab (dblab.ts) sets redirect: 'error' and refuses 307", async () => {
    let seenInit: RequestInit | undefined;
    globalThis.fetch = mock(async (_url: string | URL, init?: RequestInit) => {
      seenInit = init;
      return new Response("", { status: 307, headers: { Location: "https://evil.example.com/steal" } });
    }) as unknown as typeof fetch;

    await expect(
      listClones({ apiKey: "secret-key", apiBaseUrl: "https://api.example.com", instanceId: "inst-1" })
    ).rejects.toThrow(/refused HTTP 307 redirect/i);
    expect(seenInit?.redirect).toBe("error");
  });

  test("Cloud Joe (joe.ts) sets redirect: 'error' and refuses 302", async () => {
    let seenInit: RequestInit | undefined;
    globalThis.fetch = mock(async (_url: string | URL, init?: RequestInit) => {
      seenInit = init;
      return new Response("", { status: 302, headers: { Location: "https://evil.example.com/steal" } });
    }) as unknown as typeof fetch;

    await expect(
      startCommand({ apiKey: "secret-key", apiBaseUrl: "https://api.example.com", instanceId: "inst-1", command: "plan select 1" })
    ).rejects.toThrow(/refused HTTP 302 redirect/i);
    expect(seenInit?.redirect).toBe("error");
  });

  test("Storage upload & download (storage.ts) set redirect: 'error' and refuse 3xx", async () => {
    const dir = makeTmpDir("pgai-redir-");
    const filePath = path.join(dir, "a.txt");
    fs.writeFileSync(filePath, "hello");

    let seenUploadInit: RequestInit | undefined;
    globalThis.fetch = mock(async (_url: string | URL, init?: RequestInit) => {
      seenUploadInit = init;
      return new Response("", { status: 307, headers: { Location: "https://evil.example.com/upload" } });
    }) as unknown as typeof fetch;

    await expect(
      uploadFile({ apiKey: "secret-key", storageBaseUrl: "https://storage.example.com", filePath })
    ).rejects.toThrow(/refused HTTP 307 redirect/i);
    expect(seenUploadInit?.redirect).toBe("error");

    let seenDownloadInit: RequestInit | undefined;
    globalThis.fetch = mock(async (_url: string | URL, init?: RequestInit) => {
      seenDownloadInit = init;
      return new Response("", { status: 302, headers: { Location: "https://evil.example.com/file" } });
    }) as unknown as typeof fetch;

    await expect(
      downloadFile({
        apiKey: "secret-key",
        storageBaseUrl: "https://storage.example.com",
        fileUrl: "/files/1/a.txt",
        outputPath: path.join(dir, "out.txt"),
      })
    ).rejects.toThrow(/refused HTTP 302 redirect/i);
    expect(seenDownloadInit?.redirect).toBe("error");
  });

  test("Node/Undici wrapped redirect error (e.cause.message) is classified as redirect_refused across all clients", async () => {
    const undiciRedirectErr = () => {
      const err = new TypeError("fetch failed");
      (err as { cause?: unknown }).cause = new Error("unexpected redirect");
      return err;
    };
    const t = engineTransport({
      engineUrl: "https://e.example.com",
      token: "tok",
      fetchImpl: async () => {
        throw undiciRedirectErr();
      },
    });
    await expect(t.request("get", "/status")).rejects.toMatchObject({ reason: "redirect_refused" });

    globalThis.fetch = mock(async () => {
      throw undiciRedirectErr();
    }) as unknown as typeof fetch;

    await expect(
      listClones({ apiKey: "secret-key", apiBaseUrl: "https://api.example.com", instanceId: "inst-1" })
    ).rejects.toThrow(/refused HTTP redirect/i);

    await expect(
      startCommand({ apiKey: "secret-key", apiBaseUrl: "https://api.example.com", instanceId: "inst-1", command: "plan select 1" })
    ).rejects.toThrow(/refused HTTP redirect/i);

    const dir = makeTmpDir("pgai-undici-redir-");
    const filePath = path.join(dir, "a.txt");
    fs.writeFileSync(filePath, "hello");
    await expect(
      uploadFile({ apiKey: "secret-key", storageBaseUrl: "https://storage.example.com", filePath })
    ).rejects.toThrow(/refused HTTP redirect/i);
    await expect(
      downloadFile({
        apiKey: "secret-key",
        storageBaseUrl: "https://storage.example.com",
        fileUrl: "/files/1/a.txt",
        outputPath: path.join(dir, "out.txt"),
      })
    ).rejects.toThrow(/refused HTTP redirect/i);
  });
});

describe("HIGH #5 + MEDIUM #10, #11, #12: CI templates hardened and valid YAML", () => {
  const repoRoot = path.resolve(import.meta.dir, "../..");
  const ghPath = path.join(repoRoot, "docs/ci-templates/github-actions/dblab-pr-preview.yml");
  const glPath = path.join(repoRoot, "docs/ci-templates/gitlab-ci/dblab-pr-preview.gitlab-ci.yml");

  test("GitHub preview reports PASS only when verification completed with exit 0", () => {
    const template = yaml.load(fs.readFileSync(ghPath, "utf8")) as {
      jobs: { preview: { steps: Array<{ name?: string; run?: string; env?: Record<string, string> }> } };
    };
    const comment = template.jobs.preview.steps.find(({ name }) => name === "Post or update the PR comment")!;
    expect(comment.env?.VERIFY_OUTCOME).toBe("${{ steps.verify.outcome }}");
    const dir = makeTmpDir("pgai-preview-comment-");
    for (const [outcome, worst, expected] of [
      ["success", "0", "PASS"],
      ["success", "4", "FAIL"],
      ["skipped", "", "ERROR"],
      ["failure", "0", "ERROR"],
      ["success", "", "ERROR"],
    ]) {
      const result = Bun.spawnSync(["bash", "-c", `gh() { return 0; }\n${comment.run}`], {
        env: {
          ...process.env, WORK_DIR: dir, VERIFY_OUTCOME: outcome, WORST: worst, COUNT: "",
          DBLAB_MAX_LOCK_MS: "500", DBLAB_MIGRATIONS: "migrations", COMMENT_MARKER: "<!-- test -->",
          PR_NUMBER: "42", REPO: "test/repo", CLONE: "pr-42", DB_HOST: "", DB_PORT: "", DB_USER: "",
          RUN_URL: "https://example.test/run", DBLAB_PROJECT: "test-project",
        },
      });
      expect(result.exitCode).toBe(0);
      const markdown = fs.readFileSync(path.join(dir, "comment.md"), "utf8");
      expect(markdown).toContain(`### DBLab preview for #42: ${expected}`);
      expect(markdown.includes("No pending migrations")).toBe(expected === "PASS");
      expect(markdown).toContain("(password: random, not shown)");
    }
  });

  for (const [label, filePath] of [
    ["GitHub Actions", ghPath],
    ["GitLab CI", glPath],
  ] as const) {
    test(`${label} template parses as YAML and satisfies all hardening invariants`, () => {
      const content = fs.readFileSync(filePath, "utf8");
      const parsed = yaml.load(content) as Record<string, unknown>;
      expect(parsed && typeof parsed === "object").toBe(true);

      // Pinned PGAI_VERSION required (no unpublished 4.0.0 default, never floating @latest)
      expect(content).toContain("PGAI_VERSION");
      expect(content).not.toContain("postgresai@latest");
      expect(content).not.toContain('PGAI_VERSION: "4.0.0"');
      expect(content).not.toContain("|| '4.0.0'");

      // No emojis in generated MR/PR comments (use PASS / FAIL / ERROR words)
      expect(content).not.toMatch(/[✅❌⚠️✗]/);
      expect(content).toContain("PASS —");
      expect(content).toContain("FAIL —");
      expect(content).toContain("ERROR —");

      // NUL-delimited git diff including renames (AMR), fail-closed (no || true on git diff)
      expect(content).toMatch(/git diff -z --name-only --diff-filter=AMR/);
      expect(content).not.toMatch(/git diff[^\n]*\|\|\s*true/);

      // Symlink blob 120000 rejection via git ls-tree + reading blob directly via git cat-file
      expect(content).toContain("git ls-tree -z HEAD");
      expect(content).toContain("120000");
      expect(content).toContain("git cat-file -p");

      // Private mktemp -d outside checkout + manifest tracking recorded verdict files
      expect(content).toContain("mktemp -d");
      expect(content).toContain("chmod 700");
      expect(content).toContain("verdicts.z");

      // Cleanup only treats confirmed 404/not-found as already gone
      expect(content).toContain("destroy_or_404");
      expect(content).not.toMatch(/clone destroy[^\n]*\|\|\s*echo/);
      expect(content).not.toMatch(/branch delete[^\n]*\|\|\s*echo/);
    });
  }

  test("GitHub Actions template scopes secrets to individual steps, never workflow-wide env", () => {
    const parsed = yaml.load(fs.readFileSync(ghPath, "utf8")) as { env?: Record<string, string> };
    const topEnv = parsed.env ?? {};
    expect(topEnv.PGAI_API_KEY).toBeUndefined();
    expect(topEnv.DBLAB_CLONE_DB_PASSWORD).toBeUndefined();
    expect(topEnv.GH_TOKEN).toBeUndefined();
  });

  // Real `pgai dblab clone destroy` / `branch delete` stderr (legacy verbs, job-backed Platform route).
  const engineRefused = (op: string, status: number, text: string) =>
    `${op}: the DBLab engine refused the call — dblab engine returned ${status}: ${text} [engine_error_${status}]. Check the instance's current state before running this command again.`;
  for (const [label, filePath] of [
    ["GitHub Actions", ghPath],
    ["GitLab CI", glPath],
  ] as const) {
    test(`${label} destroy_or_404 accepts only the engine's not-found text for this clone or branch`, () => {
      const fnSrc = fs.readFileSync(filePath, "utf8").match(/destroy_or_404\(\) \{[\s\S]*?\n\s*\}\n/)![0];
      const run = (kind: string, out: string, rc = 1) =>
        Bun.spawnSync(["bash", "-c", `set -euo pipefail\n${fnSrc}\nfake() { printf '%s' "$FAKE_OUT" >&2; return "$FAKE_RC"; }\ndestroy_or_404 "$1" pr-1 fake`, "--", kind], {
          env: { ...process.env, FAKE_OUT: out, FAKE_RC: String(rc) },
        }).exitCode;
      expect(run("clone", "", 0)).toBe(0);
      expect(run("clone", engineRefused("Failed to destroy clone", 404, "clone not found"))).toBe(0);
      expect(run("branch", engineRefused("Failed to delete branch", 400, "failed to found dataset of the branch: pr-1"))).toBe(0);
      // Anything else fails the job: a generic engine 404, a missing instance, another branch, a 5xx.
      expect(run("clone", engineRefused("Failed to destroy clone", 404, "Requested object does not exist. Specify your request."))).toBe(1);
      expect(run("clone", "Failed to destroy clone: HTTP 404 - dblab_api_call(7, '/clone/pr-1'): instance not found (PT404)")).toBe(1);
      expect(run("branch", engineRefused("Failed to delete branch", 400, "failed to found dataset of the branch: pr-10"))).toBe(1);
      expect(run("branch", engineRefused("Failed to delete branch", 500, "zfs destroy failed"))).toBe(1);
    });

    test(`${label} re-run creates the base savepoint only when rewind fails, and fails if that fails`, () => {
      const snippet = fs.readFileSync(filePath, "utf8")
        .match(/if ! pgai dblab savepoint rewind[\s\S]*?\n\s*fi\n/)![0]
        .replaceAll("${{ steps.clone.outputs.name }}", "$DBLAB_NAME");
      const log = path.join(makeTmpDir("pgai-rewind-"), "calls");
      const run = (rewindRc: number, createRc: number) => {
        fs.writeFileSync(log, "");
        const r = Bun.spawnSync(["bash", "-c", `set -euo pipefail\npgai() { echo "$3" >> "$LOG"; case "$3" in rewind) return ${rewindRc};; create) return ${createRc};; esac; }\n${snippet}`], {
          env: { ...process.env, LOG: log, DBLAB_NAME: "pr-1", DBLAB_PROJECT: "p" },
        });
        return [r.exitCode, fs.readFileSync(log, "utf8").trim().split("\n")];
      };
      expect(run(0, 1)).toEqual([0, ["rewind"]]);
      expect(run(1, 0)).toEqual([0, ["rewind", "create"]]);
      expect(run(1, 1)[0]).not.toBe(0);
    });
  }
});

describe("MEDIUM #7 & MEDIUM #8: repo-config project trust, diagnostic redaction, transfer error allowlisting", () => {
  test("MEDIUM #7: untrusted .dblab/config.json project is allowed for reads but blocked for mutating operations", () => {
    // Read-only allowed
    expect(resolveV5Target({ env: {}, repoConfig: { project: "prod-proj" }, mutating: false })).toEqual({
      kind: "cloud",
      project: "prod-proj",
      source: "repo-config",
    });

    // Mutating refused by default
    expect(() =>
      resolveV5Target({ env: {}, repoConfig: { project: "prod-proj" }, mutating: true })
    ).toThrow(/untrusted \.dblab\/config\.json project/i);

    // Explicit --project allowed
    expect(resolveV5Target({ project: "prod-proj", env: {}, repoConfig: { project: "prod-proj" }, mutating: true })).toEqual({
      kind: "cloud",
      project: "prod-proj",
      source: "flag",
    });

    // DBLAB_TRUSTED_PROJECTS allowed
    expect(
      resolveV5Target({
        env: { DBLAB_TRUSTED_PROJECTS: "other,prod-proj" },
        repoConfig: { project: "prod-proj" },
        mutating: true,
      })
    ).toEqual({ kind: "cloud", project: "prod-proj", source: "repo-config" });

    // Local trustedProjects binding allowed
    expect(
      resolveV5Target({
        env: {},
        repoConfig: { project: "prod-proj" },
        mutating: true,
        trustedProjects: ["prod-proj"],
      })
    ).toEqual({ kind: "cloud", project: "prod-proj", source: "repo-config" });
  });

  test("MEDIUM #8: engineTransport scrubs Verification-Token, passwords in message/detail/hint, and request secrets", async () => {
    const t = engineTransport({
      engineUrl: "https://e.example.com",
      token: "verif-secret-1234",
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            message: "connect failed: postgresql://admin:myDbSecret99@db.internal:5432/prod",
            detail: "bad Verification-Token: verif-secret-1234 and salt=MyMaskSalt88",
            hint: "password=anotherLeak77",
          }),
          { status: 500, headers: { "Content-Type": "application/json" } }
        ),
    });

    try {
      await t.request("post", "/cdc/start", { masking_salt: "MyMaskSalt88", source_dsn: "postgresql://admin:myDbSecret99@db.internal:5432/prod" });
      throw new Error("expected error");
    } catch (err) {
      const msg = (err as Error).message;
      expect(msg).not.toContain("verif-secret-1234");
      expect(msg).not.toContain("myDbSecret99");
      expect(msg).not.toContain("MyMaskSalt88");
      expect(msg).not.toContain("anotherLeak77");
      expect(msg).toContain("***");
    }
  });

  test("MEDIUM #8: transfer error envelope allowlists only safe compatibility fields and drops unexpected raw keys", async () => {
    const outputs: string[] = [];
    const origWrite = process.stdout.write.bind(process.stdout);
    process.stdout.write = ((chunk: string | Uint8Array) => {
      outputs.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
      return true;
    }) as typeof process.stdout.write;
    const prevExit = process.exitCode;
    try {
      const transport: Transport = {
        kind: "engine",
        async request() {
          throw new EngineHttpError(409, "conflict", "engine_rejected", {
            remote: "cloud",
            branch: "main",
            internal_secret_dump: "NEVER_LEAK_THIS_RAW_FIELD",
            compatibility: {
              compatible: false,
              issues: [{ check: "glibc", severity: "error", message: "mismatch password=SecretInCompat" }],
            },
          });
        },
      };
      const program = new Command().exitOverride();
      const dblab = program.command("dblab");
      const joe = program.command("joe");
      registerDblabV5Commands(dblab, joe, {
        withOrgOptions: (c) => c,
        resolveCloud: () => ({ apiKey: "k", apiBaseUrl: "https://api.example.com" }),
        transportFor: async () => transport,
      });
      await program.parseAsync(["node", "pgai", "dblab", "pull", "cloud", "main", "--engine-url", "https://e.example.com", "--json"]);
      const env = JSON.parse(outputs.join(""));
      expect(env.ok).toBe(false);
      expect(env.code).toBe(2);
      expect(env.data.internal_secret_dump).toBeUndefined();
      expect(JSON.stringify(env)).not.toContain("NEVER_LEAK_THIS_RAW_FIELD");
      expect(JSON.stringify(env)).not.toContain("SecretInCompat");
      expect(env.data.compatibility.compatible).toBe(false);
    } finally {
      process.stdout.write = origWrite;
      process.exitCode = prevExit;
    }
  });
});

describe("terminal output of error envelopes", () => {
  test("success renderers never see an error envelope: exit code and action URL survive", async () => {
    const repo = makeTmpDir("pgai-cli-tty-");
    Bun.spawnSync(["git", "init", "-q", "-b", "feat", repo]);
    Bun.spawnSync(["git", "-C", repo, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "init"]);
    const transport: Transport = {
      kind: "engine",
      async request() {
        throw new EngineHttpError(409, "approval needed", "engine_rejected", { remote: "r1", branch: "needact", action_required_url: "https://console.postgres.ai/approve" });
      },
    };
    const err: string[] = [];
    const saved = { out: process.stdout.write, err: process.stderr.write, outTTY: process.stdout.isTTY, inTTY: process.stdin.isTTY, ci: process.env.CI, exit: process.exitCode };
    process.stdout.write = (() => true) as typeof process.stdout.write;
    process.stderr.write = ((c: string | Uint8Array) => (err.push(String(c)), true)) as typeof process.stderr.write;
    const setTTY = (out: boolean, inp: boolean) => {
      Object.defineProperty(process.stdout, "isTTY", { value: out, configurable: true, writable: true });
      Object.defineProperty(process.stdin, "isTTY", { value: inp, configurable: true, writable: true });
    };
    setTTY(true, true);
    delete process.env.CI;
    try {
      for (const [argv, code, text] of [
        [["dblab", "push", "r1", "needact", "--dry-run", "--engine-url", "https://e.example.com"], 3, "Action required: https://console.postgres.ai/approve"],
        [["dblab", "branch", "current"], 2, "no DBLab branch bound to feat"],
      ] as const) {
        const program = new Command().exitOverride();
        const dblab = program.command("dblab");
        dblab.command("branch");
        registerDblabV5Commands(dblab, program.command("joe"), {
          withOrgOptions: (c) => c,
          resolveCloud: () => ({ apiKey: "k", apiBaseUrl: "https://api.example.com" }),
          transportFor: async () => transport,
          cwd: () => repo,
          env: {},
        });
        process.exitCode = 0;
        err.length = 0;
        await program.parseAsync(["node", "pgai", ...argv]);
        expect([argv.join(" "), process.exitCode]).toEqual([argv.join(" "), code]);
        expect(err.join("")).toContain(text);
      }
    } finally {
      process.stdout.write = saved.out;
      process.stderr.write = saved.err;
      setTTY(saved.outTTY, saved.inTTY);
      if (saved.ci !== undefined) process.env.CI = saved.ci;
      process.exitCode = saved.exit;
    }
  });
});

describe("Deliverable #2: Full DBLab v5 CLI verb parity", () => {
  async function runV5Cli(argv: string[], mockReply: (method: HttpMethod, reqPath: string, body?: Record<string, unknown>, opts?: { timeoutMs?: number }) => unknown) {
    const calls: Array<{ method: HttpMethod; path: string; body?: Record<string, unknown>; timeoutMs?: number }> = [];
    const transport: Transport = {
      kind: "engine",
      async request<T>(method: HttpMethod, reqPath: string, body?: Record<string, unknown>, opts?: { timeoutMs?: number }): Promise<T> {
        calls.push({ method, path: reqPath, body, timeoutMs: opts?.timeoutMs });
        return mockReply(method, reqPath, body, opts) as T;
      },
    };
    const program = new Command().exitOverride();
    const dblab = program.command("dblab");
    dblab.command("clone");
    dblab.command("branch");
    dblab.command("snapshot");
    const joe = program.command("joe");
    registerDblabV5Commands(dblab, joe, {
      withOrgOptions: (c) => c,
      resolveCloud: () => ({ apiKey: "k", apiBaseUrl: "https://api.example.com" }),
      transportFor: async () => transport,
      env: { DBLAB_ENGINE_URL: "https://e.example.com" },
    });

    const out: string[] = [];
    const origWrite = process.stdout.write.bind(process.stdout);
    const prevExit = process.exitCode;
    process.exitCode = 0;
    process.stdout.write = ((chunk: string | Uint8Array) => {
      out.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
      return true;
    }) as typeof process.stdout.write;
    try {
      await program.parseAsync(["node", "pgai", ...argv, "--json"]);
      return { calls, exitCode: process.exitCode ?? 0, envelope: JSON.parse(out.join("")) };
    } finally {
      process.stdout.write = origWrite;
      process.exitCode = prevExit;
    }
  }

  test("status, capabilities, verify-analyze, and subclone verbs", async () => {
    const dir = makeTmpDir("pgai-cli-v5-");
    const sqlFile = path.join(dir, "001.sql");
    fs.writeFileSync(sqlFile, "CREATE INDEX idx ON t(a);");

    const st = await runV5Cli(["dblab", "status"], () => ({ status: { code: "OK" } }));
    expect(st.exitCode).toBe(0);
    expect(st.calls[0]).toMatchObject({ method: "get", path: "/status" });

    const cap = await runV5Cli(["dblab", "capabilities"], () => ({ apiVersion: "5", features: [] }));
    expect(cap.exitCode).toBe(0);
    expect(cap.calls[0]).toMatchObject({ method: "get", path: "/api/v5/capabilities" });

    const va = await runV5Cli(["dblab", "verify-analyze", "--file", sqlFile], () => ({ verdict: "risky" }));
    expect(va.exitCode).toBe(0);
    expect(va.calls[0]).toMatchObject({ method: "post", path: "/verify-migration/analyze", body: { sql: "CREATE INDEX idx ON t(a);" } });

    const sc = await runV5Cli(["dblab", "subclone", "create", "c1", "--name", "sub1", "--template-db", "tpl"], () => ({ subclones: [] }));
    expect(sc.calls[0]).toMatchObject({ method: "post", path: "/clone/c1/subclones", body: { name: "sub1", templateDb: "tpl" } });

    const sl = await runV5Cli(["dblab", "subclone", "list", "c1"], () => []);
    expect(sl.calls[0]).toMatchObject({ method: "get", path: "/clone/c1/subclones" });

    const sr = await runV5Cli(["dblab", "subclone", "reset", "c1", "sub1"], () => ({ name: "sub1" }));
    expect(sr.calls[0]).toMatchObject({ method: "post", path: "/clone/c1/subclones/sub1/reset" });

    const sd = await runV5Cli(["dblab", "subclone", "delete", "c1", "sub1"], () => null);
    expect(sd.calls[0]).toMatchObject({ method: "delete", path: "/clone/c1/subclones/sub1" });
  });

  test("masking validate/discover/subset-plan and CDC approve-column (2-arg & table.col shorthand)", async () => {
    const dir = makeTmpDir("pgai-cli-mask-");
    const cfgFile = path.join(dir, "mask.yml");
    const schemaFile = path.join(dir, "schema.json");
    fs.writeFileSync(cfgFile, "version: 1\nrules: []\n");
    fs.writeFileSync(schemaFile, JSON.stringify({ tables: [] }));

    const mv = await runV5Cli(["dblab", "masking", "validate", "--config", cfgFile, "--schema", schemaFile], () => ({ valid: true }));
    expect(mv.calls[0]).toMatchObject({ method: "post", path: "/masking/validate" });

    const md = await runV5Cli(["dblab", "masking", "discover", "--schema", schemaFile], () => ({ findings: [] }));
    expect(md.calls[0]).toMatchObject({ method: "post", path: "/masking/discover" });

    const ms = await runV5Cli(["dblab", "masking", "subset-plan", "--config", cfgFile, "--schema", schemaFile], () => ({ steps: [] }));
    expect(ms.calls[0]).toMatchObject({ method: "post", path: "/masking/subset-plan" });

    // Exact bodies: a fail-open allow_unmasked would approve a held PII column with no mask.
    const a1 = await runV5Cli(["dblab", "cdc", "approve-column", "public.users", "email", "--rule", "hash", "--resume"], () => ({ running: true, state: "streaming" }));
    expect(a1.calls.map((c) => [c.method, c.path, c.body])).toEqual([["post", "/cdc/approve-column", { table: "public.users", column: "email", rule: "hash", resume: true }]]);

    const a2 = await runV5Cli(["dblab", "cdc", "approve-column", "public.users.phone", "--rule", "drop_column"], () => ({ running: true, state: "streaming" }));
    expect(a2.calls.map((c) => [c.method, c.path, c.body])).toEqual([["post", "/cdc/approve-column", { table: "public.users", column: "phone", rule: "drop_column" }]]);

    const a3 = await runV5Cli(["dblab", "cdc", "approve-column", "public.users.notes", "--allow-unmasked", "--resume"], () => ({ running: true, state: "streaming" }));
    expect(a3.calls.map((c) => [c.method, c.path, c.body])).toEqual([["post", "/cdc/approve-column", { table: "public.users", column: "notes", allow_unmasked: true, resume: true }]]);
  });

  test("pull remotes/manifest/snapshot/timeout, push resume-token/timeout, supabase auth-as/inbox, governance, protect, joe session & optimize --format", async () => {
    const dir = makeTmpDir("pgai-cli-full-");
    const policyFile = path.join(dir, "policy.json");
    fs.writeFileSync(policyFile, JSON.stringify({ maxClonesPerAgent: 3 }));

    const rl = await runV5Cli(["dblab", "pull", "remotes", "list"], () => []);
    expect(rl.calls[0]).toMatchObject({ method: "get", path: "/pull/remotes" });

    const ra = await runV5Cli(["dblab", "pull", "remotes", "add", "origin", "https://dblab.example.com", "--token-env", "DBLAB_REM_TOK"], () => ({ name: "origin" }));
    expect(ra.calls[0]).toMatchObject({ method: "post", path: "/pull/remotes", body: { name: "origin", url: "https://dblab.example.com", token_env: "DBLAB_REM_TOK" } });

    const rr = await runV5Cli(["dblab", "pull", "remotes", "remove", "origin"], () => null);
    expect(rr.calls[0]).toMatchObject({ method: "delete", path: "/pull/remotes/origin" });

    const pm = await runV5Cli(["dblab", "pull", "manifest", "main"], () => ({ branch: "main" }));
    expect(pm.calls[0]).toMatchObject({ method: "get", path: "/pull/manifest/main" });

    const ps = await runV5Cli(["dblab", "pull", "origin", "main", "--snapshot", "pool/main@s1", "--timeout", "0"], () => ({ remote: "origin", branch: "main", mode: "incremental" }));
    expect(ps.calls[0]).toMatchObject({ method: "post", path: "/pull/sync", body: { remote: "origin", branch: "main", snapshot: "pool/main@s1" }, timeoutMs: 0 });

    const pu = await runV5Cli(["dblab", "push", "origin", "main", "--resume-token", "1-abc-xyz", "--timeout", "0"], () => ({ remote: "origin", branch: "main", mode: "resume" }));
    expect(pu.calls[0]).toMatchObject({ method: "post", path: "/pull/push", body: { remote: "origin", branch: "main", dry_run: false, resume_token: "1-abc-xyz" }, timeoutMs: 0 });

    const sa = await runV5Cli(["dblab", "supabase", "auth-as", "pr-1", "--user-id", "u1", "--email", "a@b.com"], () => ({ token: "jwt" }));
    expect(sa.calls[0]).toMatchObject({ method: "post", path: "/supabase/branch/pr-1/auth-as", body: { userId: "u1", email: "a@b.com", role: "authenticated", ttlSeconds: 3600 } });

    const si = await runV5Cli(["dblab", "supabase", "inbox", "pr-1", "--limit", "5", "--latest"], () => []);
    expect(si.calls[0]).toMatchObject({ method: "get", path: "/supabase/branch/pr-1/inbox?limit=5&latest=true" });

    const gp = await runV5Cli(["dblab", "governance", "policy"], () => ({ maxClonesPerAgent: 5 }));
    expect(gp.calls[0]).toMatchObject({ method: "get", path: "/governance/policy" });

    const gps = await runV5Cli(["dblab", "governance", "policy", "set", "--file", policyFile], () => ({ maxClonesPerAgent: 3 }));
    expect(gps.calls[0]).toMatchObject({ method: "put", path: "/governance/policy", body: { maxClonesPerAgent: 3 } });

    const gpr = await runV5Cli(["dblab", "governance", "provenance", "pool/main@s1"], () => ({ id: "pool/main@s1", stamped: true }));
    expect(gpr.calls[0]).toMatchObject({ method: "get", path: "/governance/provenance/pool/main@s1" });

    const ge = await runV5Cli(["dblab", "governance", "evaluate", "--action", "clone", "--snapshot", "pool/main@s1", "--agent", "claude"], () => ({ allowed: true }));
    expect(ge.calls[0]).toMatchObject({ method: "post", path: "/governance/evaluate", body: { action: "clone", snapshotId: "pool/main@s1", agent: "claude" } });

    const cp = await runV5Cli(["dblab", "clone", "protect", "c1", "--duration-minutes", "60"], () => ({ id: "c1", protected: true }));
    expect(cp.calls[0]).toMatchObject({ method: "patch", path: "/clone/c1", body: { protected: true, protectionDurationMinutes: 60 } });

    const bp = await runV5Cli(["dblab", "branch", "protect", "main", "--unprotect"], () => ({ name: "main", protected: false }));
    expect(bp.calls[0]).toMatchObject({ method: "patch", path: "/branch/main", body: { protected: false } });

    const sp = await runV5Cli(["dblab", "snapshot", "protect", "pool/main@s1", "--duration-minutes", "120"], () => ({ id: "pool/main@s1", protected: true }));
    expect(sp.calls[0]).toMatchObject({ method: "patch", path: "/snapshot/pool/main@s1", body: { protected: true, protectionDurationMinutes: 120 } });

    const js = await runV5Cli(["joe", "session", "sess-1"], () => ({ id: "sess-1", branch: "main", clone_id: "c1" }));
    expect(js.calls[0]).toMatchObject({ method: "get", path: "/joe/sessions/sess-1" });

    let indexed = false;
    const bundle = await runOptimizationLoop(
      {
        env: async () => ({ snapshot_id: "s1", pg_version: "18.0", glibc_version: "2.36", shared_buffers: "128MB", work_mem: "4MB" }),
        checkpoint: async (label) => `cp-${label}`,
        rewind: async (id) => { indexed = id.includes("idx_1"); },
        exec: async () => { indexed = true; },
        explain: async () => ({
          plan: [{
            "Execution Time": indexed ? 5 : 100,
            "Planning Time": 1,
            Plan: {
              "Node Type": indexed ? "Index Scan" : "Seq Scan",
              "Shared Hit Blocks": indexed ? 20 : 1000,
              "Shared Read Blocks": 0,
            },
          }],
        }),
        relationSize: async () => 8192,
      },
      { query: "select 1", candidates: [{ name: "idx_1", sql: "create index idx_1 on t(a)" }], coldPasses: 0, warmPasses: 1 }
    );
    const bundleFile = path.join(dir, "bundle.json");
    fs.writeFileSync(bundleFile, JSON.stringify(bundle));
    const optFmt = await runV5Cli(["joe", "optimize", "--format", bundleFile], () => null);
    expect(optFmt.exitCode).toBe(0);
    expect(optFmt.envelope.data.markdown).toMatch(/create index concurrently/i);
  });

  test("exit-4 transfer error envelope in TTY mode does not invoke success renderer with partial data", async () => {
    const transport: Transport = {
      kind: "engine",
      async request() {
        throw new EngineHttpError(403, "unmasked snapshot forbidden", "policy_denied", {
          compatibility: { compatible: false, issues: [{ check: "masking", severity: "policy", message: "unmasked snapshot" }] },
        });
      },
    };
    const out: string[] = [];
    const err: string[] = [];
    const saved = { out: process.stdout.write, err: process.stderr.write, outTTY: process.stdout.isTTY, inTTY: process.stdin.isTTY, ci: process.env.CI, exit: process.exitCode };
    process.stdout.write = ((c: string | Uint8Array) => (out.push(String(c)), true)) as typeof process.stdout.write;
    process.stderr.write = ((c: string | Uint8Array) => (err.push(String(c)), true)) as typeof process.stderr.write;
    const setTTY = (o: boolean, i: boolean) => {
      Object.defineProperty(process.stdout, "isTTY", { value: o, configurable: true, writable: true });
      Object.defineProperty(process.stdin, "isTTY", { value: i, configurable: true, writable: true });
    };
    setTTY(true, true);
    delete process.env.CI;
    try {
      const program = new Command().exitOverride();
      registerDblabV5Commands(program.command("dblab"), program.command("joe"), {
        withOrgOptions: (c) => c,
        resolveCloud: () => ({ apiKey: "k", apiBaseUrl: "https://api.example.com" }),
        transportFor: async () => transport,
        env: {},
      });
      process.exitCode = 0;
      await program.parseAsync(["node", "pgai", "dblab", "pull", "origin", "main", "--engine-url", "https://e.example.com"]);
      expect(process.exitCode).toBe(4);
      expect(out.join("")).not.toContain("undefined");
      expect(err.join("")).toContain("unmasked snapshot");
    } finally {
      process.stdout.write = saved.out;
      process.stderr.write = saved.err;
      setTTY(saved.outTTY, saved.inTTY);
      if (saved.ci !== undefined) process.env.CI = saved.ci;
      process.exitCode = saved.exit;
    }
  });

  test("TTY: verify over Cloud (engine 422) and cdc check print their FAIL text at exit 4", async () => {
    const sqlFile = path.join(makeTmpDir("pgai-verify-tty-"), "m.sql");
    fs.writeFileSync(sqlFile, "delete from users;");
    // The Cloud job path keeps only the error text of a non-2xx engine reply, never its body.
    const cloud = cloudTransport({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com",
      instanceId: "inst-1",
      call: async () => {
        throw new Error("verify migration: the DBLab engine refused the call — outcome error [engine_error_422]. Check the instance's current state before running this command again.");
      },
    });
    const engine: Transport = {
      kind: "engine",
      async request<T>(): Promise<T> {
        return { ok: false, checks: [{ name: "replica_identity", status: "fail", detail: "public.events lacks primary key" }] } as T;
      },
    };
    const saved = { out: process.stdout.write, outTTY: process.stdout.isTTY, inTTY: process.stdin.isTTY, ci: process.env.CI, exit: process.exitCode };
    const setTTY = (o: boolean, i: boolean) => {
      Object.defineProperty(process.stdout, "isTTY", { value: o, configurable: true, writable: true });
      Object.defineProperty(process.stdin, "isTTY", { value: i, configurable: true, writable: true });
    };
    const runTty = async (argv: string[]) => {
      const out: string[] = [];
      process.stdout.write = ((c: string | Uint8Array) => (out.push(String(c)), true)) as typeof process.stdout.write;
      const program = new Command().exitOverride();
      registerDblabV5Commands(program.command("dblab"), program.command("joe"), {
        withOrgOptions: (c) => c,
        resolveCloud: () => ({ apiKey: "k", apiBaseUrl: "https://api.example.com" }),
        transportFor: async (target) => (target.kind === "cloud" ? cloud : engine),
        env: {},
      });
      process.exitCode = 0;
      await program.parseAsync(["node", "pgai", ...argv]);
      process.stdout.write = saved.out;
      return { code: process.exitCode, stdout: out.join("") };
    };
    setTTY(true, true);
    delete process.env.CI;
    try {
      const verify = await runTty(["dblab", "verify", "c1", "--file", sqlFile, "--project", "p1"]);
      expect(verify.code).toBe(4);
      expect(verify.stdout).toContain("Clone c1: ");
      expect(verify.stdout).toContain("FAIL");
      expect(verify.stdout).toContain("engine verdict: fail");
      expect(() => JSON.parse(verify.stdout)).toThrow();

      const cdc = await runTty(["dblab", "cdc", "check", "--source-dsn", "postgres://src@db/app", "--target-dsn", "postgres://dst@tgt/app", "--engine-url", "https://e.example.com"]);
      expect(cdc.code).toBe(4);
      expect(cdc.stdout).toContain("CDC preflight: FAILED");
      expect(cdc.stdout).toContain("[FAIL] replica_identity");
      expect(() => JSON.parse(cdc.stdout)).toThrow();
    } finally {
      process.stdout.write = saved.out;
      setTTY(saved.outTTY, saved.inTTY);
      if (saved.ci !== undefined) process.env.CI = saved.ci;
      process.exitCode = saved.exit;
    }
  });
  test("verify over the Cloud sync route: engine 422 exits 4, engine 409 is verify_in_progress", async () => {
    const sqlFile = path.join(makeTmpDir("pgai-verify-sync-"), "m.sql");
    fs.writeFileSync(sqlFile, "delete from users;");
    const origFetch = globalThis.fetch;
    const run = async (engineStatus: number, reason: string) => {
      // The real reply: check_dblab_http_reply raises PT500 with the engine reply in `details`.
      globalThis.fetch = Object.assign(async () => new Response(JSON.stringify({
        hint: "",
        details: `Error in /clone/c1/verify-migration Full response: {"error": {}, "content": {"message": "x"}, "message": "${reason}", "status_code": ${engineStatus}}`,
      }), { status: 500, statusText: "Internal Server Error" }), { preconnect: origFetch.preconnect });
      const cloud = cloudTransport({ apiKey: "k", apiBaseUrl: "https://api.example.com", instanceId: "inst-1" });
      const program = new Command().exitOverride();
      registerDblabV5Commands(program.command("dblab"), program.command("joe"), {
        withOrgOptions: (c) => c,
        resolveCloud: () => ({ apiKey: "k", apiBaseUrl: "https://api.example.com" }),
        transportFor: async () => cloud,
        env: {},
      });
      const out: string[] = [];
      const saved = { out: process.stdout.write, exit: process.exitCode };
      process.stdout.write = ((c: string | Uint8Array) => (out.push(String(c)), true)) as typeof process.stdout.write;
      process.exitCode = 0;
      try {
        await program.parseAsync(["node", "pgai", "dblab", "verify", "c1", "--file", sqlFile, "--project", "p1", "--json"]);
        return { code: process.exitCode, envelope: JSON.parse(out.join("")) };
      } finally {
        process.stdout.write = saved.out;
        process.exitCode = saved.exit;
        globalThis.fetch = origFetch;
      }
    };
    const failed = await run(422, "Unprocessable Entity");
    expect([failed.code, failed.envelope.error?.reason]).toEqual([4, "policy_failed"]);
    const busy = await run(409, "Conflict");
    expect([busy.code, busy.envelope.error?.reason]).toEqual([1, "verify_in_progress"]);
  });
});

describe("Table-driven mutating: true enforcement on all DBLab v5 write verbs", () => {
  test("all write verbs refuse untrusted .dblab/config.json project with untrusted_repo_project; read verbs are allowed", async () => {
    const repo = makeTmpDir("pgai-mutating-repo-");
    const cfgHome = makeTmpDir("pgai-mutating-cfg-");
    Bun.spawnSync(["git", "init", "-q", "-b", "main", repo]);
    Bun.spawnSync(["git", "-C", repo, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "init"]);
    fs.mkdirSync(path.join(repo, ".dblab"), { recursive: true });
    fs.writeFileSync(path.join(repo, ".dblab", "config.json"), JSON.stringify({ project: "untrusted-proj" }));

    const sqlFile = path.join(repo, "m.sql");
    fs.writeFileSync(sqlFile, "SELECT 1;");
    const policyFile = path.join(repo, "policy.json");
    fs.writeFileSync(policyFile, JSON.stringify({ maxClonesPerAgent: 2 }));

    const prevXdg = process.env.XDG_CONFIG_HOME;
    const prevExit = process.exitCode;
    const origWrite = process.stdout.write.bind(process.stdout);
    process.env.XDG_CONFIG_HOME = cfgHome;

    const invoke = async (argv: string[] | { joeV5: ["exec" | "reset", string | null, Record<string, unknown>] }) => {
      const calls: Array<{ method: HttpMethod; path: string }> = [];
      let seenTargetProject: string | undefined;
      const transport: Transport = {
        kind: "cloud",
        async request<T>(method: HttpMethod, reqPath: string): Promise<T> {
          calls.push({ method, path: reqPath });
          if (reqPath === "/pull/push") return { remote: "origin", branch: "main", mode: "full", compatibility: { compatible: true, issues: [] } } as T;
          if (reqPath === "/pull/sync") return { remote: "origin", branch: "main", mode: "full", compatibility: { compatible: true, issues: [] } } as T;
          if (reqPath === "/cdc/status") return { running: false, state: "stopped" } as T;
          if (reqPath.startsWith("/supabase/branch/")) return { branch_id: "pr-1", state: "running" } as T;
          if (reqPath.endsWith("/checkpoints") || reqPath.endsWith("/subclones") || reqPath === "/pull/remotes" || reqPath === "/joe/sessions") return [] as T;
          return { ok: true } as T;
        },
      };
      const deps = {
        withOrgOptions: (c: Command) => c,
        resolveCloud: () => ({ apiKey: "valid-token", apiBaseUrl: "https://api.example.com", orgId: 42 }),
        transportFor: async (target: { kind: string; project?: string }) => {
          seenTargetProject = target.kind === "cloud" ? target.project : undefined;
          return transport;
        },
        cwd: () => repo,
        env: { PGAI_API_KEY: "valid-token" },
      };

      const out: string[] = [];
      process.exitCode = 0;
      process.stdout.write = ((chunk: string | Uint8Array) => {
        out.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"));
        return true;
      }) as typeof process.stdout.write;

      if (Array.isArray(argv)) {
        const program = new Command().exitOverride();
        const dblab = program.command("dblab");
        dblab.command("clone");
        dblab.command("branch");
        dblab.command("snapshot");
        const joe = program.command("joe");
        registerDblabV5Commands(dblab, joe, deps);
        await program.parseAsync(["node", "pgai", ...argv, "--json"]);
      } else {
        const [cmd, arg, opts] = argv.joeV5;
        await runJoeV5(cmd, arg, { ...opts, json: true }, deps);
      }
      return {
        exitCode: process.exitCode ?? 0,
        envelope: JSON.parse(out.join("")),
        calls,
        seenTargetProject,
      };
    };

    try {
      // Every mutating: true site in cli/lib/dblab-v5-commands.ts
      const writeCases: Array<{ name: string; run: string[] | { joeV5: ["exec" | "reset", string | null, Record<string, unknown>] } }> = [
        { name: "savepoint create", run: ["dblab", "savepoint", "create", "c1"] },
        { name: "savepoint rewind", run: ["dblab", "savepoint", "rewind", "c1", "--name", "cp1"] },
        { name: "savepoint delete", run: ["dblab", "savepoint", "delete", "c1", "--name", "cp1"] },
        { name: "checkpoint create", run: ["dblab", "checkpoint", "create", "c1"] },
        { name: "checkpoint rewind", run: ["dblab", "checkpoint", "rewind", "c1", "--name", "cp1"] },
        { name: "checkpoint delete", run: ["dblab", "checkpoint", "delete", "c1", "--name", "cp1"] },
        { name: "verify", run: ["dblab", "verify", "c1", "--file", sqlFile] },
        { name: "subclone create", run: ["dblab", "subclone", "create", "c1"] },
        { name: "subclone reset", run: ["dblab", "subclone", "reset", "c1", "sub1"] },
        { name: "subclone delete", run: ["dblab", "subclone", "delete", "c1", "sub1"] },
        { name: "pull sync", run: ["dblab", "pull", "origin", "main"] },
        { name: "pull remotes add", run: ["dblab", "pull", "remotes", "add", "origin", "https://dblab.example.com"] },
        { name: "pull remotes remove", run: ["dblab", "pull", "remotes", "remove", "origin"] },
        { name: "push", run: ["dblab", "push", "origin", "main"] },
        { name: "pull-abort", run: ["dblab", "pull-abort"] },
        { name: "cdc start", run: ["dblab", "cdc", "start"] },
        { name: "cdc stop", run: ["dblab", "cdc", "stop"] },
        { name: "cdc approve-column", run: ["dblab", "cdc", "approve-column", "public.users", "email", "--rule", "hash"] },
        { name: "supabase up", run: ["dblab", "supabase", "up", "pr-1"] },
        { name: "supabase down", run: ["dblab", "supabase", "down", "pr-1"] },
        { name: "supabase auth-as", run: ["dblab", "supabase", "auth-as", "pr-1"] },
        { name: "governance policy set", run: ["dblab", "governance", "policy", "set", "--file", policyFile] },
        { name: "clone protect", run: ["dblab", "clone", "protect", "c1"] },
        { name: "snapshot protect", run: ["dblab", "snapshot", "protect", "pool/main@s1"] },
        { name: "branch protect", run: ["dblab", "branch", "protect", "main"] },
        { name: "joe create", run: ["joe", "create"] },
        { name: "joe branch", run: ["joe", "branch", "main", "--session", "s-1"] },
        { name: "joe delete", run: ["joe", "delete", "s-1"] },
        { name: "joe optimize", run: ["joe", "optimize", "--clone", "c1", "--dsn", "postgresql://u:p@127.0.0.1:5432/db", "--query", "SELECT 1", "--candidate", "idx=CREATE INDEX i ON t(a)"] },
        { name: "joe exec", run: { joeV5: ["exec", "SELECT 1", { clone: "c1" }] } },
        { name: "joe reset", run: { joeV5: ["reset", null, { session: "s-1" }] } },
      ];

      for (const tc of writeCases) {
        const res = await invoke(tc.run);
        expect([tc.name, res.exitCode, res.envelope.ok, res.envelope.error?.reason, res.calls.length]).toEqual([
          tc.name,
          2,
          false,
          "untrusted_repo_project",
          0,
        ]);
      }

      // Representative read-only verbs MUST be allowed against .dblab/config.json project
      const readCases: Array<{ name: string; run: string[] }> = [
        { name: "status", run: ["dblab", "status"] },
        { name: "capabilities", run: ["dblab", "capabilities"] },
        { name: "governance policy get", run: ["dblab", "governance", "policy", "get"] },
        { name: "pull remotes list", run: ["dblab", "pull", "remotes", "list"] },
        { name: "pull --dry-run", run: ["dblab", "pull", "origin", "main", "--dry-run"] },
        { name: "push --dry-run", run: ["dblab", "push", "origin", "main", "--dry-run"] },
        { name: "savepoint list", run: ["dblab", "savepoint", "list", "c1"] },
        { name: "checkpoint list", run: ["dblab", "checkpoint", "list", "c1"] },
        { name: "subclone list", run: ["dblab", "subclone", "list", "c1"] },
        { name: "cdc status", run: ["dblab", "cdc", "status"] },
        { name: "supabase status", run: ["dblab", "supabase", "status", "pr-1"] },
        { name: "joe sessions", run: ["joe", "sessions"] },
      ];

      for (const tc of readCases) {
        const res = await invoke(tc.run);
        expect([tc.name, res.exitCode, res.envelope.ok, res.seenTargetProject, res.calls.length]).toEqual([
          tc.name,
          0,
          true,
          "untrusted-proj",
          1,
        ]);
      }
    } finally {
      process.stdout.write = origWrite;
      process.exitCode = prevExit;
      if (prevXdg === undefined) delete process.env.XDG_CONFIG_HOME;
      else process.env.XDG_CONFIG_HOME = prevXdg;
    }
  });
});
