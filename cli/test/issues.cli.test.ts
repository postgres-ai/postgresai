import { describe, test, expect } from "bun:test";
import { resolve } from "path";
import { mkdtempSync, writeFileSync, existsSync, readFileSync, rmSync } from "fs";
import { tmpdir } from "os";

function runCli(args: string[], env: Record<string, string> = {}) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const bunBin = typeof process.execPath === "string" && process.execPath.length > 0 ? process.execPath : "bun";
  const result = Bun.spawnSync([bunBin, cliPath, ...args], {
    env: { ...process.env, ...env },
  });
  return {
    status: result.exitCode,
    stdout: new TextDecoder().decode(result.stdout),
    stderr: new TextDecoder().decode(result.stderr),
  };
}

async function runCliAsync(args: string[], env: Record<string, string> = {}) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const bunBin = typeof process.execPath === "string" && process.execPath.length > 0 ? process.execPath : "bun";
  const proc = Bun.spawn([bunBin, cliPath, ...args], {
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
  // Ensure tests do not depend on any real user config on the machine running them.
  const cfgHome = mkdtempSync(resolve(tmpdir(), "postgresai-cli-test-"));
  return {
    XDG_CONFIG_HOME: cfgHome,
    HOME: cfgHome,
    ...extra,
  };
}

// Two fixed ids the fake API treats differently: one ordinary issue and one
// staff-only hidden issue (platform-all #562).
const ORDINARY_ISSUE_ID = "11111111-1111-1111-1111-111111111111";
const HIDDEN_ISSUE_ID = "22222222-2222-2222-2222-222222222222";
// Hidden now, but visible once before (platform-all #837: first_visible_at set).
const REHIDDEN_ISSUE_ID = "33333333-3333-3333-3333-333333333333";

async function startFakeApi(opts: { rejectHiddenWrites?: boolean; seenBy?: boolean; noFirstVisibleAt?: boolean; listRows?: number; legacyList?: boolean } = {}) {
  const requests: Array<{
    method: string;
    pathname: string;
    search: string;
    headers: Record<string, string>;
    bodyText: string;
    bodyJson: any | null;
    contentType?: string;
  }> = [];

  // For storage tests: tracks file uploads served at /storage/upload.
  const uploads: Array<{ filename: string; size: number; mimeType: string; url: string }> = [];

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const headers: Record<string, string> = {};
      for (const [k, v] of req.headers.entries()) headers[k.toLowerCase()] = v;

      // /storage/upload is multipart/form-data, not JSON. Branch on content type.
      const contentType = headers["content-type"] || "";
      const isMultipart = contentType.startsWith("multipart/form-data");

      // Storage upload endpoint — return a deterministic /files/N/<idx>_<name> URL.
      if (req.method === "POST" && url.pathname === "/storage/upload" && isMultipart) {
        const form = await req.formData();
        const file = form.get("file") as File | null;
        if (!file) return new Response("missing file", { status: 400 });
        const buf = new Uint8Array(await file.arrayBuffer());
        const idx = uploads.length;
        const fileUrl = `/files/test/${idx}_${file.name}`;
        uploads.push({ filename: file.name, size: buf.length, mimeType: file.type, url: fileUrl });
        requests.push({ method: req.method, pathname: url.pathname, search: url.search, headers, bodyText: "", bodyJson: null, contentType });
        return new Response(
          JSON.stringify({
            success: true,
            url: fileUrl,
            metadata: {
              originalName: file.name,
              size: buf.length,
              mimeType: file.type,
              uploadedAt: "2025-01-01T00:00:00.000Z",
              duration: 1,
            },
            requestId: `req-upload-${idx}`,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      // Storage download endpoint — return whatever bytes were uploaded.
      if (req.method === "GET" && url.pathname.startsWith("/storage/files/")) {
        // Strip "/storage" so the lookup matches what we stored.
        const fileUrl = url.pathname.replace(/^\/storage/, "");
        const found = uploads.find((u) => u.url === fileUrl);
        if (!found) return new Response("not found", { status: 404 });
        // Re-upload-ish path: we don't keep bytes, but for test purposes return a known body.
        return new Response("FAKE_DOWNLOADED_BYTES", {
          status: 200,
          headers: { "Content-Type": found.mimeType || "application/octet-stream" },
        });
      }

      const bodyText = await req.text();
      let bodyJson: any | null = null;
      try {
        bodyJson = bodyText ? JSON.parse(bodyText) : null;
      } catch {
        bodyJson = null;
      }

      requests.push({
        method: req.method,
        pathname: url.pathname,
        search: url.search,
        headers,
        bodyText,
        bodyJson,
        contentType,
      });

      // Minimal fake PostgREST RPC endpoints used by our CLI.
      // "Seen by" (platform-all #1085); without opts.seenBy it falls through to
      // the 404 an older platform gives.
      if (opts.seenBy && req.method === "POST" && url.pathname.endsWith("/rpc/issue_view_record")) {
        return new Response(
          JSON.stringify([
            { user_id: 1, name: "Ann Lee", via: "console", first_seen_at: "2026-10-29T10:12:03Z" },
            { user_id: 2, name: "Bob", via: bodyJson?.via ?? "cli", first_seen_at: "2026-10-29T11:40:51Z" },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (req.method === "POST" && url.pathname.endsWith("/rpc/issue_create")) {
        if (opts.rejectHiddenWrites && bodyJson?.is_hidden === true) {
          // Shape of the platform's user_is_staff() refusal (platform-all #562).
          return new Response(
            JSON.stringify({ code: "PT403", message: "Forbidden", details: "Only postgres.ai staff can create hidden issues.", hint: "Omit is_hidden or sign in with a staff account." }),
            { status: 403, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response(
          JSON.stringify({
            id: "issue-1",
            title: bodyJson?.title ?? "",
            description: bodyJson?.description ?? null,
            created_at: "2025-01-01T00:00:00Z",
            status: 0,
            project_id: bodyJson?.project_id ?? null,
            labels: bodyJson?.labels ?? null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      if (req.method === "POST" && url.pathname.endsWith("/rpc/issue_update")) {
        return new Response(
          JSON.stringify({
            id: bodyJson?.p_id ?? "issue-1",
            title: bodyJson?.p_title ?? "unchanged",
            description: bodyJson?.p_description ?? null,
            status: bodyJson?.p_status ?? 0,
            updated_at: "2025-01-02T00:00:00Z",
            labels: bodyJson?.p_labels ?? null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      if (req.method === "POST" && url.pathname.endsWith("/rpc/issue_comment_update")) {
        return new Response(
          JSON.stringify({
            id: bodyJson?.p_id ?? "comment-1",
            issue_id: "issue-1",
            content: bodyJson?.p_content ?? "",
            updated_at: "2025-01-02T00:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      if (req.method === "POST" && url.pathname.endsWith("/rpc/issue_comment_create")) {
        return new Response(
          JSON.stringify({
            id: "comment-1",
            issue_id: bodyJson?.issue_id ?? "issue-1",
            author_id: 1,
            parent_comment_id: bodyJson?.parent_comment_id ?? null,
            content: bodyJson?.content ?? "",
            created_at: "2025-01-01T00:00:00Z",
            updated_at: "2025-01-01T00:00:00Z",
            data: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      // POST /rpc/issues_list — indexed issues listing (platform-all #1375).
      // When opts.legacyList is true, omit this route so it falls through to
      // 404 and exercises the GET /issues fallback.
      if (!opts.legacyList && req.method === "POST" && url.pathname.endsWith("/rpc/issues_list")) {
        // The checks of v1.issues_list (platform-all !1680, issues_list.sql:91-101).
        const pLimit = bodyJson?.p_limit;
        const pOffset = bodyJson?.p_offset;
        if (!Number.isInteger(pLimit) || pLimit < 1 || pLimit > 500 || !Number.isInteger(pOffset) || pOffset < 0) {
          return new Response(
            JSON.stringify({ code: "PT400", message: "Bad Request", details: "Invalid limit or offset parameter." }),
            { status: 400, headers: { "Content-Type": "application/json" } }
          );
        }
        if (opts.listRows !== undefined) {
          const all = Array.from({ length: opts.listRows }, (_, i) => ({
            id: `00000000-0000-0000-0000-${String(opts.listRows! - i).padStart(12, "0")}`,
            title: `Issue ${opts.listRows! - i}`,
            status: 0,
            created_at: "2025-01-01T00:00:00Z",
            is_hidden: false,
          }));
          const items = all.slice(pOffset, pOffset + pLimit);
          const total = bodyJson?.p_include_count === false ? null : all.length;
          return new Response(JSON.stringify({ items, total }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        const rows = [
          {
            id: ORDINARY_ISSUE_ID, title: "Ordinary", status: 0, created_at: "2025-01-01T00:00:00Z",
            updated_at: "2025-01-03T00:00:00Z", project_id: 7, comment_count: 2,
            labels: [{ id: "l-1", name: "P2", color: "#d97706" }, { id: "l-2", name: "indexes", color: "#888888" }],
            is_hidden: false,
          },
          { id: HIDDEN_ISSUE_ID, title: "Staff-only", status: 0, created_at: "2025-01-02T00:00:00Z", is_hidden: true },
        ];
        const items = bodyJson?.p_hidden_only === true ? rows.filter((r) => r.is_hidden) : rows;
        return new Response(
          JSON.stringify({ items, total: null }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      // GET /issues — legacy `issues list` fallback, `issues view`, and `issues update --attach`
      // (which fetches the existing description).
      if (req.method === "GET" && url.pathname.endsWith("/issues")) {
        const idParam = url.searchParams.get("id") || "";
        // No id filter means `issues list`. Return one ordinary row and one
        // hidden row so the caller can assert on both flag states at once.
        // opts.listRows: N open issues paged like PostgREST — limit/offset,
        // the total in Content-Range when Prefer asks for count=exact, and
        // 416 for an offset past the last row.
        if (!idParam && opts.listRows !== undefined) {
          const all = Array.from({ length: opts.listRows }, (_, i) => ({
            id: `00000000-0000-0000-0000-${String(opts.listRows! - i).padStart(12, "0")}`,
            title: `Issue ${opts.listRows! - i}`,
            status: 0,
            created_at: "2025-01-01T00:00:00Z",
            is_hidden: false,
          }));
          const limit = Number(url.searchParams.get("limit") ?? all.length);
          const offset = Number(url.searchParams.get("offset") ?? 0);
          const counted = /count=exact/.test(headers["prefer"] || "");
          if (counted && offset > 0 && offset >= all.length) {
            return new Response(JSON.stringify({ code: "PGRST103", message: "Requested range not satisfiable" }), {
              status: 416,
              headers: { "Content-Type": "application/json", "Content-Range": `*/${all.length}` },
            });
          }
          const rows = all.slice(offset, offset + Math.min(limit, 500));
          const range = rows.length ? `${offset}-${offset + rows.length - 1}` : "*";
          return new Response(JSON.stringify(rows), {
            status: 200,
            headers: { "Content-Type": "application/json", "Content-Range": `${range}/${counted ? all.length : "*"}` },
          });
        }
        if (!idParam) {
          const rows = [
            {
              id: ORDINARY_ISSUE_ID, title: "Ordinary", status: 0, created_at: "2025-01-01T00:00:00Z",
              updated_at: "2025-01-03T00:00:00Z", project_id: 7, comment_count: 2,
              labels: [{ id: "l-1", name: "P2", color: "#d97706" }, { id: "l-2", name: "indexes", color: "#888888" }],
              is_hidden: false,
            },
            { id: HIDDEN_ISSUE_ID, title: "Staff-only", status: 0, created_at: "2025-01-02T00:00:00Z", is_hidden: true },
          ];
          const hiddenOnly = url.searchParams.get("is_hidden") === "eq.true";
          return new Response(
            JSON.stringify(hiddenOnly ? rows.filter((r) => r.is_hidden) : rows),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        const issueId = idParam.replace("eq.", "");
        // A platform before platform-all #837 has no first_visible_at column.
        if (opts.noFirstVisibleAt && (url.searchParams.get("select") || "").includes("first_visible_at")) {
          return new Response(
            JSON.stringify({ code: "42703", message: "column issues.first_visible_at does not exist" }),
            { status: 400, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response(
          JSON.stringify([
            {
              id: issueId,
              title: "Existing title",
              description: "Existing description body",
              status: 0,
              created_at: "2025-01-01T00:00:00Z",
              author_display_name: "tester",
              action_items: [],
              // Mirrors the server: the column is present on every row, and
              // carries false for anything that is not actually hidden.
              is_hidden: issueId === HIDDEN_ISSUE_ID || issueId === REHIDDEN_ISSUE_ID,
              first_visible_at:
                issueId === HIDDEN_ISSUE_ID ? null
                : issueId === REHIDDEN_ISSUE_ID ? "2026-11-01T10:00:00+00:00"
                : "2025-01-01T00:00:00+00:00",
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      // GET /issue_comments — `issues view` fetches these right after the issue.
      if (req.method === "GET" && url.pathname.endsWith("/issue_comments")) {
        return new Response(
          JSON.stringify([
            { id: "comment-1", issue_id: ORDINARY_ISSUE_ID, content: "a comment", created_at: "2025-01-01T00:00:00Z" },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      // Action Items endpoints
      if (req.method === "GET" && url.pathname.endsWith("/issue_action_items")) {
        const issueIdParam = url.searchParams.get("issue_id");
        const idParam = url.searchParams.get("id");
        if (issueIdParam) {
          // list_action_items
          return new Response(
            JSON.stringify([
              { id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", issue_id: issueIdParam.replace("eq.", ""), title: "Action 1", is_done: false, status: "waiting_for_approval" },
              { id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", issue_id: issueIdParam.replace("eq.", ""), title: "Action 2", is_done: true, status: "approved" },
            ]),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (idParam) {
          // view_action_item
          const actionId = idParam.replace("eq.", "").replace("in.(", "").replace(")", "").split(",")[0];
          return new Response(
            JSON.stringify([
              { id: actionId, issue_id: "11111111-1111-1111-1111-111111111111", title: "Test Action", description: "Test description", is_done: false, status: "waiting_for_approval", sql_action: "SELECT 1;", configs: [] },
            ]),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
      }

      if (req.method === "POST" && url.pathname.endsWith("/rpc/issue_action_item_create")) {
        return new Response(
          JSON.stringify("cccccccc-cccc-cccc-cccc-cccccccccccc"),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      if (req.method === "POST" && url.pathname.endsWith("/rpc/issue_action_item_update")) {
        return new Response("", { status: 200, headers: { "Content-Type": "application/json" } });
      }

      return new Response("not found", { status: 404 });
    },
  });

  const baseUrl = `http://${server.hostname}:${server.port}/api/general`;
  const storageBaseUrl = `http://${server.hostname}:${server.port}/storage`;

  return {
    baseUrl,
    storageBaseUrl,
    requests,
    uploads,
    stop: () => server.stop(true),
  };
}

describe("CLI issues command group", () => {
  test("issues help exposes the canonical subcommands and no legacy names", () => {
    const r = runCli(["issues", "--help"], isolatedEnv());
    expect(r.status).toBe(0);

    const out = `${r.stdout}\n${r.stderr}`;

    // Canonical subcommands
    expect(out).toContain("create [options] <title>");
    expect(out).toContain("update [options] <issueId>");
    expect(out).toContain("update-comment [options] <commentId> <content>");
    expect(out).toContain("post-comment [options] <issueId> <content>");

    // Legacy / removed names
    expect(out).not.toContain("create-issue");
    expect(out).not.toContain("update-issue");
    expect(out).not.toContain("update-issue-comment");
    expect(out).not.toContain("post_comment");
    expect(out).not.toContain("create_issue");
    expect(out).not.toContain("update_issue");
    expect(out).not.toContain("update_issue_comment");
  });

  test("issues create fails fast when API key is missing", () => {
    const r = runCli(["issues", "create", "Test issue"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues create fails fast when org id is missing (no config fallback)", () => {
    const r = runCli(["issues", "create", "Test issue"], isolatedEnv({ PGAI_API_KEY: "test-key" }));
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("org_id is required");
  });

  test("issues update fails fast when API key is missing", () => {
    const r = runCli(["issues", "update", "00000000-0000-0000-0000-000000000000", "--title", "New title"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues update-comment fails fast when API key is missing", () => {
    const r = runCli(["issues", "update-comment", "00000000-0000-0000-0000-000000000000", "hello"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues post-comment fails fast when API key is missing", () => {
    const r = runCli(["issues", "post-comment", "00000000-0000-0000-0000-000000000000", "hello"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues create succeeds against a fake API and sends the expected request", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "create", "Hello", "--org-id", "123", "--description", "line1\\nline2", "--label", "a", "--label", "b"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out.id).toBe("issue-1");
      expect(out.title).toBe("Hello");
      expect(out.description).toBe("line1\nline2");
      expect(out.labels).toEqual(["a", "b"]);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_create"));
      expect(req).toBeTruthy();
      expect(req!.headers["access-token"]).toBe("test-key");
      expect(req!.method).toBe("POST");
      expect(req!.bodyJson.org_id).toBe(123);
      expect(req!.bodyJson.title).toBe("Hello");
      expect(req!.bodyJson.description).toBe("line1\nline2");
      expect(req!.bodyJson.labels).toEqual(["a", "b"]);
    } finally {
      api.stop();
    }
  });

  test("issues update succeeds against a fake API (including status mapping)", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "update", "issue-1", "--title", "New title", "--status", "closed"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out.id).toBe("issue-1");
      expect(out.title).toBe("New title");
      expect(out.status).toBe(1);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_update"));
      expect(req).toBeTruthy();
      expect(req!.headers["access-token"]).toBe("test-key");
      expect(req!.bodyJson.p_id).toBe("issue-1");
      expect(req!.bodyJson.p_title).toBe("New title");
      expect(req!.bodyJson.p_status).toBe(1);
    } finally {
      api.stop();
    }
  });

  test("issues update-comment succeeds against a fake API and decodes escapes", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "update-comment", "comment-1", "hello\\nworld"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out.id).toBe("comment-1");
      expect(out.content).toBe("hello\nworld");

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_comment_update"));
      expect(req).toBeTruthy();
      expect(req!.headers["access-token"]).toBe("test-key");
      expect(req!.bodyJson.p_id).toBe("comment-1");
      expect(req!.bodyJson.p_content).toBe("hello\nworld");
    } finally {
      api.stop();
    }
  });

  test("issues post-comment succeeds against a fake API and decodes escapes", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "post-comment", "issue-1", "hello\\nworld"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out.id).toBe("comment-1");
      expect(out.issue_id).toBe("issue-1");
      expect(out.content).toBe("hello\nworld");

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_comment_create"));
      expect(req).toBeTruthy();
      expect(req!.headers["access-token"]).toBe("test-key");
      expect(req!.bodyJson.issue_id).toBe("issue-1");
      expect(req!.bodyJson.content).toBe("hello\nworld");
    } finally {
      api.stop();
    }
  });
});

describe("CLI action items commands", () => {
  test("issues action-items fails fast when API key is missing", () => {
    const r = runCli(["issues", "action-items", "00000000-0000-0000-0000-000000000000"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues action-items fails when issue_id is not a valid UUID", () => {
    const r = runCli(["issues", "action-items", "invalid-id"], isolatedEnv({ PGAI_API_KEY: "test-key" }));
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("issueId must be a valid UUID");
  });

  test("issues action-items succeeds against a fake API", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "action-items", "11111111-1111-1111-1111-111111111111"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(Array.isArray(out)).toBe(true);
      expect(out.length).toBe(2);
      expect(out[0].title).toBe("Action 1");
    } finally {
      api.stop();
    }
  });

  test("issues view-action-item fails fast when API key is missing", () => {
    const r = runCli(["issues", "view-action-item", "00000000-0000-0000-0000-000000000000"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues view-action-item fails when action_item_id is not a valid UUID", () => {
    const r = runCli(["issues", "view-action-item", "invalid-id"], isolatedEnv({ PGAI_API_KEY: "test-key" }));
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("actionItemId is required and must be a valid UUID");
  });

  test("issues view-action-item succeeds against a fake API", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "view-action-item", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out[0].title).toBe("Test Action");
      expect(out[0].sql_action).toBe("SELECT 1;");
    } finally {
      api.stop();
    }
  });

  test("issues create-action-item fails fast when API key is missing", () => {
    const r = runCli(["issues", "create-action-item", "00000000-0000-0000-0000-000000000000", "Test title"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues create-action-item fails when issue_id is not a valid UUID", () => {
    const r = runCli(["issues", "create-action-item", "invalid-id", "Test title"], isolatedEnv({ PGAI_API_KEY: "test-key" }));
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("issueId must be a valid UUID");
  });

  test("issues create-action-item succeeds against a fake API", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "create-action-item", "11111111-1111-1111-1111-111111111111", "New action item", "--description", "Test description"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out.id).toBe("cccccccc-cccc-cccc-cccc-cccccccccccc");

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_action_item_create"));
      expect(req).toBeTruthy();
      expect(req!.headers["access-token"]).toBe("test-key");
      expect(req!.bodyJson.issue_id).toBe("11111111-1111-1111-1111-111111111111");
      expect(req!.bodyJson.title).toBe("New action item");
      expect(req!.bodyJson.description).toBe("Test description");
    } finally {
      api.stop();
    }
  });

  test("issues create-action-item interprets escape sequences", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "create-action-item", "11111111-1111-1111-1111-111111111111", "Title\\nwith newline", "--description", "Desc\\twith tab"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_action_item_create"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.title).toBe("Title\nwith newline");
      expect(req!.bodyJson.description).toBe("Desc\twith tab");
    } finally {
      api.stop();
    }
  });

  test("issues update-action-item fails fast when API key is missing", () => {
    const r = runCli(["issues", "update-action-item", "00000000-0000-0000-0000-000000000000", "--done"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues update-action-item fails when action_item_id is not a valid UUID", () => {
    const r = runCli(["issues", "update-action-item", "invalid-id", "--done"], isolatedEnv({ PGAI_API_KEY: "test-key" }));
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("actionItemId must be a valid UUID");
  });

  test("issues update-action-item fails when no update fields provided", () => {
    const r = runCli(["issues", "update-action-item", "00000000-0000-0000-0000-000000000000"], isolatedEnv({ PGAI_API_KEY: "test-key" }));
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("At least one update option is required");
  });

  test("issues update-action-item succeeds with --done flag", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "update-action-item", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "--done"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_action_item_update"));
      expect(req).toBeTruthy();
      expect(req!.headers["access-token"]).toBe("test-key");
      expect(req!.bodyJson.action_item_id).toBe("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa");
      expect(req!.bodyJson.is_done).toBe(true);
    } finally {
      api.stop();
    }
  });

  test("issues update-action-item succeeds with --status flag", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "update-action-item", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "--status", "approved", "--status-reason", "LGTM"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
        })
      );
      expect(r.status).toBe(0);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_action_item_update"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.status).toBe("approved");
      expect(req!.bodyJson.status_reason).toBe("LGTM");
    } finally {
      api.stop();
    }
  });
});

async function startFakeStorageServer() {
  const requests: Array<{
    method: string;
    pathname: string;
    search: string;
    headers: Record<string, string>;
  }> = [];

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const headers: Record<string, string> = {};
      for (const [k, v] of req.headers.entries()) headers[k.toLowerCase()] = v;

      // Consume body to avoid warnings
      await req.arrayBuffer().catch(() => {});

      requests.push({
        method: req.method,
        pathname: url.pathname,
        search: url.search,
        headers,
      });

      // Upload endpoint
      if (req.method === "POST" && url.pathname === "/upload") {
        if (!headers["access-token"]) {
          return new Response(
            JSON.stringify({ code: "INVALID_API_TOKEN", message: "Missing token" }),
            { status: 401, headers: { "Content-Type": "application/json" } }
          );
        }

        return new Response(
          JSON.stringify({
            success: true,
            url: "/files/123/1707500000000_test-uuid.png",
            metadata: {
              originalName: "test-file.png",
              size: 16,
              mimeType: "image/png",
              uploadedAt: "2025-02-09T12:00:00.000Z",
              duration: 50,
            },
            requestId: "req-test-123",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      // Download endpoint
      if (req.method === "GET" && url.pathname.startsWith("/files/")) {
        if (!headers["access-token"]) {
          return new Response(
            JSON.stringify({ code: "INVALID_API_TOKEN", message: "Missing token" }),
            { status: 401, headers: { "Content-Type": "application/json" } }
          );
        }

        return new Response(Buffer.from("fake-file-content"), {
          status: 200,
          headers: { "Content-Type": "image/png" },
        });
      }

      return new Response("not found", { status: 404 });
    },
  });

  const storageBaseUrl = `http://${server.hostname}:${server.port}`;

  return {
    storageBaseUrl,
    requests,
    stop: () => server.stop(true),
  };
}

describe("CLI issues files commands", () => {
  test("issues files upload fails fast when API key is missing", () => {
    const r = runCli(["issues", "files", "upload", "/tmp/test.png"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues files upload fails when file does not exist", () => {
    const r = runCli(
      ["issues", "files", "upload", "/tmp/nonexistent-file-99999.png"],
      isolatedEnv({ PGAI_API_KEY: "test-key" })
    );
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("File not found");
  });

  test("issues files upload succeeds and shows URL and markdown", async () => {
    const storage = await startFakeStorageServer();
    const tmpFile = resolve(mkdtempSync(resolve(tmpdir(), "upload-test-")), "screenshot.png");
    writeFileSync(tmpFile, "fake-png-content");

    try {
      const r = await runCliAsync(
        ["issues", "files", "upload", tmpFile],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_STORAGE_BASE_URL: storage.storageBaseUrl,
        })
      );

      expect(r.status).toBe(0);
      const out = `${r.stdout}\n${r.stderr}`;
      expect(out).toContain("URL:");
      expect(out).toContain("/files/123/");
      expect(out).toContain("Markdown:");
      expect(out).toContain("![");

      const uploadReq = storage.requests.find((x) => x.pathname === "/upload");
      expect(uploadReq).toBeTruthy();
      expect(uploadReq!.headers["access-token"]).toBe("test-key");
      expect(uploadReq!.method).toBe("POST");
    } finally {
      storage.stop();
    }
  });

  test("issues files upload --json returns structured JSON", async () => {
    const storage = await startFakeStorageServer();
    const tmpFile = resolve(mkdtempSync(resolve(tmpdir(), "upload-json-test-")), "data.txt");
    writeFileSync(tmpFile, "test-content");

    try {
      const r = await runCliAsync(
        ["issues", "files", "upload", tmpFile, "--json"],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_STORAGE_BASE_URL: storage.storageBaseUrl,
        })
      );

      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout.trim());
      expect(out.success).toBe(true);
      expect(out.url).toContain("/files/");
      expect(out.metadata.originalName).toBe("test-file.png");
      expect(out.metadata.mimeType).toBe("image/png");
    } finally {
      storage.stop();
    }
  });

  test("issues files download fails fast when API key is missing", () => {
    const r = runCli(["issues", "files", "download", "/files/123/test.png"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("API key is required");
  });

  test("issues files download succeeds and saves file", async () => {
    const storage = await startFakeStorageServer();
    const tmpOutDir = mkdtempSync(resolve(tmpdir(), "download-test-"));
    const outputPath = resolve(tmpOutDir, "downloaded.png");

    try {
      const r = await runCliAsync(
        ["issues", "files", "download", "/files/123/image.png", "-o", outputPath],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_STORAGE_BASE_URL: storage.storageBaseUrl,
        })
      );

      expect(r.status).toBe(0);
      const out = `${r.stdout}\n${r.stderr}`;
      expect(out).toContain("Saved:");
      expect(out).not.toContain("Size:");
      expect(out).not.toContain("Type:");

      expect(existsSync(outputPath)).toBe(true);
      expect(readFileSync(outputPath).toString()).toBe("fake-file-content");

      const downloadReq = storage.requests.find((x) => x.pathname.startsWith("/files/"));
      expect(downloadReq).toBeTruthy();
      expect(downloadReq!.headers["access-token"]).toBe("test-key");
      expect(downloadReq!.method).toBe("GET");
    } finally {
      storage.stop();
    }
  });

  test("issues help shows files subcommand", () => {
    const r = runCli(["issues", "--help"], isolatedEnv());
    expect(r.status).toBe(0);
    const out = `${r.stdout}\n${r.stderr}`;
    expect(out).toContain("files");
  });

  test("issues files help shows upload and download", () => {
    const r = runCli(["issues", "files", "--help"], isolatedEnv());
    expect(r.status).toBe(0);
    const out = `${r.stdout}\n${r.stderr}`;
    expect(out).toContain("upload");
    expect(out).toContain("download");
  });
});

describe("CLI set-storage-url command", () => {
  test("saves valid URL to config", () => {
    const env = isolatedEnv();
    const r = runCli(["set-storage-url", "https://v2.postgres.ai/storage"], env);
    expect(r.status).toBe(0);
    expect(`${r.stdout}\n${r.stderr}`).toContain("Storage URL saved: https://v2.postgres.ai/storage");

    // Verify persisted in config
    const cfgPath = resolve(env.XDG_CONFIG_HOME, "postgresai", "config.json");
    const cfg = JSON.parse(readFileSync(cfgPath, "utf-8"));
    expect(cfg.storageBaseUrl).toBe("https://v2.postgres.ai/storage");
  });

  test("normalizes trailing slash", () => {
    const env = isolatedEnv();
    const r = runCli(["set-storage-url", "https://example.com/storage/"], env);
    expect(r.status).toBe(0);
    expect(`${r.stdout}\n${r.stderr}`).toContain("Storage URL saved: https://example.com/storage");
  });

  test("rejects invalid URL", () => {
    const r = runCli(["set-storage-url", "not-a-url"], isolatedEnv());
    expect(r.status).toBe(1);
    expect(`${r.stdout}\n${r.stderr}`).toContain("invalid URL");
  });
});

describe("CLI issues --attach flag", () => {
  // Helper: write a small image-named tmp file (not a real PNG, but the .png
  // extension is what the CLI / storage helper read for MIME + markdown form).
  function writeTmpFile(name: string, body = "X"): string {
    const dir = mkdtempSync(resolve(tmpdir(), "pgai-attach-"));
    const p = resolve(dir, name);
    writeFileSync(p, body);
    return p;
  }

  test("post-comment --attach uploads then appends image markdown to comment", async () => {
    const api = await startFakeApi();
    const png = writeTmpFile("pic.png", "PNGBYTES");
    try {
      const r = await runCliAsync(
        [
          "issues",
          "post-comment",
          "11111111-1111-1111-1111-111111111111",
          "see attached",
          "--attach",
          png,
          "--json",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );

      expect(r.status).toBe(0);
      // Upload happened first.
      expect(api.uploads).toHaveLength(1);
      expect(api.uploads[0].filename).toBe("pic.png");

      // Comment-create request was sent with augmented content.
      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_comment_create"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.content).toBe(
        `see attached\n\n![pic.png](${api.storageBaseUrl}${api.uploads[0].url})`
      );
      // Request order: upload before comment.
      const uploadIdx = api.requests.findIndex((x) => x.pathname === "/storage/upload");
      const commentIdx = api.requests.findIndex((x) => x.pathname.endsWith("/rpc/issue_comment_create"));
      expect(uploadIdx).toBeGreaterThanOrEqual(0);
      expect(commentIdx).toBeGreaterThan(uploadIdx);
    } finally {
      api.stop();
    }
  });

  test("post-comment --attach with multiple files appends one link per line preserving order", async () => {
    const api = await startFakeApi();
    const png = writeTmpFile("a.png", "P");
    const log = writeTmpFile("b.log", "L");
    try {
      const r = await runCliAsync(
        [
          "issues",
          "post-comment",
          "11111111-1111-1111-1111-111111111111",
          "ctx",
          "--attach",
          png,
          "--attach",
          log,
          "--json",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );
      expect(r.status).toBe(0);

      expect(api.uploads.map((u) => u.filename)).toEqual(["a.png", "b.log"]);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_comment_create"));
      expect(req).toBeTruthy();
      const expected =
        `ctx\n\n![a.png](${api.storageBaseUrl}/files/test/0_a.png)\n` +
        `[b.log](${api.storageBaseUrl}/files/test/1_b.log)`;
      expect(req!.bodyJson.content).toBe(expected);
    } finally {
      api.stop();
    }
  });

  test("create --attach appends markdown link to description", async () => {
    const api = await startFakeApi();
    const png = writeTmpFile("diagram.png", "PNG");
    try {
      const r = await runCliAsync(
        [
          "issues",
          "create",
          "Reproduces under load",
          "--org-id",
          "1",
          "--description",
          "see chart",
          "--attach",
          png,
          "--json",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );
      expect(r.status).toBe(0);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_create"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.description).toBe(
        `see chart\n\n![diagram.png](${api.storageBaseUrl}/files/test/0_diagram.png)`
      );
    } finally {
      api.stop();
    }
  });

  test("create --attach without --description sets description to just the link", async () => {
    const api = await startFakeApi();
    const png = writeTmpFile("only.png", "P");
    try {
      const r = await runCliAsync(
        [
          "issues",
          "create",
          "tinier example",
          "--org-id",
          "1",
          "--attach",
          png,
          "--json",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );
      expect(r.status).toBe(0);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_create"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.description).toBe(
        `![only.png](${api.storageBaseUrl}/files/test/0_only.png)`
      );
    } finally {
      api.stop();
    }
  });

  test("update --attach without --description fetches existing description and appends", async () => {
    const api = await startFakeApi();
    const png = writeTmpFile("evidence.png", "P");
    try {
      const r = await runCliAsync(
        [
          "issues",
          "update",
          "issue-1",
          "--attach",
          png,
          "--json",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );
      expect(r.status).toBe(0);

      // GET /issues happens first to read the existing description, then upload, then update.
      const seq = api.requests.map((x) => `${x.method} ${x.pathname}`);
      const fetchIdx = seq.indexOf("GET /api/general/issues");
      const uploadIdx = seq.indexOf("POST /storage/upload");
      const updateIdx = seq.indexOf("POST /api/general/rpc/issue_update");
      expect(fetchIdx).toBeGreaterThanOrEqual(0);
      expect(uploadIdx).toBeGreaterThan(fetchIdx);
      expect(updateIdx).toBeGreaterThan(uploadIdx);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_update"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.p_description).toBe(
        `Existing description body\n\n![evidence.png](${api.storageBaseUrl}/files/test/0_evidence.png)`
      );
    } finally {
      api.stop();
    }
  });

  test("update --attach with --description appends to the new description (no fetch)", async () => {
    const api = await startFakeApi();
    const png = writeTmpFile("e2.png", "P");
    try {
      const r = await runCliAsync(
        [
          "issues",
          "update",
          "issue-1",
          "--description",
          "Rewritten body",
          "--attach",
          png,
          "--json",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );
      expect(r.status).toBe(0);

      // No GET /issues happened — we already have the new description.
      const fetched = api.requests.find((x) => x.method === "GET" && x.pathname.endsWith("/issues"));
      expect(fetched).toBeFalsy();

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_update"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.p_description).toBe(
        `Rewritten body\n\n![e2.png](${api.storageBaseUrl}/files/test/0_e2.png)`
      );
    } finally {
      api.stop();
    }
  });

  test("update-comment --attach appends markdown link to comment content", async () => {
    const api = await startFakeApi();
    const png = writeTmpFile("after.png", "P");
    try {
      const r = await runCliAsync(
        [
          "issues",
          "update-comment",
          "comment-1",
          "now with a screenshot",
          "--attach",
          png,
          "--json",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );
      expect(r.status).toBe(0);

      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_comment_update"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.p_content).toBe(
        `now with a screenshot\n\n![after.png](${api.storageBaseUrl}/files/test/0_after.png)`
      );
    } finally {
      api.stop();
    }
  });

  test("--attach with a missing file fails fast and never sends the comment-create request", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        [
          "issues",
          "post-comment",
          "11111111-1111-1111-1111-111111111111",
          "should not be posted",
          "--attach",
          "/tmp/this-path-does-not-exist-xyz123.png",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );
      expect(r.status).toBe(1);
      expect(`${r.stdout}\n${r.stderr}`).toMatch(/File not found/);
      // No comment-create request reached the server — we bailed before posting.
      const commentReq = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_comment_create"));
      expect(commentReq).toBeFalsy();
    } finally {
      api.stop();
    }
  });

  test("post-comment without --attach still works (regression check)", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        [
          "issues",
          "post-comment",
          "11111111-1111-1111-1111-111111111111",
          "plain comment",
          "--json",
        ],
        isolatedEnv({
          PGAI_API_KEY: "test-key",
          PGAI_API_BASE_URL: api.baseUrl,
          PGAI_STORAGE_BASE_URL: api.storageBaseUrl,
        })
      );
      expect(r.status).toBe(0);
      expect(api.uploads).toHaveLength(0);
      const req = api.requests.find((x) => x.pathname.endsWith("/rpc/issue_comment_create"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.content).toBe("plain comment");
    } finally {
      api.stop();
    }
  });
});

describe("issues view records the view and prints seen_by (platform-all #1085)", () => {
  test("an agent running the CLI posts via=agent", async () => {
    const api = await startFakeApi({ seenBy: true });
    try {
      const r = await runCliAsync(
        ["issues", "view", ORDINARY_ISSUE_ID],
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl, PGAI_VIA: "", CLAUDECODE: "1" })
      );
      expect(r.status).toBe(0);
      const rpc = api.requests.filter((q) => q.pathname.endsWith("/rpc/issue_view_record"));
      expect(rpc.map((q) => q.bodyJson.via)).toEqual(["agent"]);
    } finally {
      api.stop();
    }
  });

  test("posts via=cli and prints who has seen the issue", async () => {
    const api = await startFakeApi({ seenBy: true });
    try {
      const r = await runCliAsync(
        ["issues", "view", ORDINARY_ISSUE_ID],
        // PGAI_VIA=cli: the suite may itself run inside an agent's shell.
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl, PGAI_VIA: "cli" })
      );
      expect(r.status).toBe(0);
      const rpc = api.requests.filter((q) => q.pathname.endsWith("/rpc/issue_view_record"));
      expect(rpc).toHaveLength(1);
      expect(rpc[0].bodyJson).toEqual({ issue_id: ORDINARY_ISSUE_ID, via: "cli" });
      const out = JSON.parse(r.stdout.trim());
      expect(out.issue.seen_by.map((e: { name: string; via: string }) => [e.name, e.via])).toEqual([
        ["Ann Lee", "console"],
        ["Bob", "cli"],
      ]);
    } finally {
      api.stop();
    }
  });

  test("an older platform without the rpc still prints the issue, without seen_by", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "view", ORDINARY_ISSUE_ID],
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout.trim());
      expect(out.issue.id).toBe(ORDINARY_ISSUE_ID);
      expect("seen_by" in out.issue).toBe(false);
    } finally {
      api.stop();
    }
  });
});

describe("hidden-issue flag reaches CLI output only when true (platform-all #562)", () => {
  // These guard `cli/bin/postgres-ai.ts`, which builds its own output objects
  // rather than passing the fetcher rows straight through — so its
  // withVisibleHiddenFlag() calls are separate, independently-deletable call
  // sites from the MCP ones covered in test/mcp-server.test.ts. Removing either
  // one is exactly the leak this feature exists to prevent: printing
  // `is_hidden: false` tells a customer the hidden-issue mechanism exists.
  //
  // stdout is a pipe here, so printResult() emits JSON regardless of --json.

  test("issues list keeps is_hidden on a hidden row and drops it from an ordinary one", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "list"],
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out).toHaveLength(2);

      // Ordinary row: the key is gone entirely, not rendered as false.
      expect(out[0].id).toBe(ORDINARY_ISSUE_ID);
      expect("is_hidden" in out[0]).toBe(false);

      // Hidden row: the marker survives so staff can see it.
      expect(out[1].id).toBe(HIDDEN_ISSUE_ID);
      expect(out[1].is_hidden).toBe(true);

      // Belt and braces on the raw bytes a user actually sees.
      expect(r.stdout).not.toContain('"is_hidden": false');
    } finally {
      api.stop();
    }
  });

  test("issues view drops is_hidden from an ordinary issue", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "view", ORDINARY_ISSUE_ID],
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out.issue.id).toBe(ORDINARY_ISSUE_ID);
      expect("is_hidden" in out.issue).toBe(false);
      expect(r.stdout).not.toContain("is_hidden");
      // The rest of the payload is untouched.
      expect(out.comments).toHaveLength(1);
    } finally {
      api.stop();
    }
  });

  test("issues view keeps is_hidden on a hidden issue", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "view", HIDDEN_ISSUE_ID],
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out.issue.id).toBe(HIDDEN_ISSUE_ID);
      expect(out.issue.is_hidden).toBe(true);
    } finally {
      api.stop();
    }
  });

  test("issues list --hidden-only asks the server to filter, and still marks the rows", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "list", "--hidden-only"],
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(0);

      // The filter must be server-side: assert the CLI actually sent it,
      // rather than inferring it from what the fake chose to return.
      const req = api.requests.find((x) => x.method === "POST" && x.pathname.endsWith("/rpc/issues_list"));
      expect(req).toBeTruthy();
      expect(req!.bodyJson.p_hidden_only).toBe(true);

      const out = JSON.parse(r.stdout.trim());
      expect(out).toHaveLength(1);
      expect(out[0].is_hidden).toBe(true);
    } finally {
      api.stop();
    }
  });

  test("issues create --hidden sends is_hidden=true, and plain create sends nothing", async () => {
    const api = await startFakeApi();
    try {
      const env = isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl });
      const hidden = await runCliAsync(["issues", "create", "Internal note", "--org-id", "1", "--hidden"], env);
      expect(hidden.status).toBe(0);
      const plain = await runCliAsync(["issues", "create", "Customer-visible", "--org-id", "1"], env);
      expect(plain.status).toBe(0);

      const creates = api.requests.filter((x) => x.pathname.endsWith("/rpc/issue_create"));
      expect(creates).toHaveLength(2);
      expect(creates[0].bodyJson.is_hidden).toBe(true);
      expect(creates[0].headers["x-pgai-include-hidden"]).toBe("true");
      expect("is_hidden" in creates[1].bodyJson).toBe(false);
    } finally {
      api.stop();
    }
  });

  test("issues update --hidden / --no-hidden map to p_is_hidden; omitted leaves it alone", async () => {
    const api = await startFakeApi();
    try {
      const env = isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl });
      // --hidden with no other field must be accepted as a complete update.
      const hide = await runCliAsync(["issues", "update", ORDINARY_ISSUE_ID, "--hidden"], env);
      expect(hide.status).toBe(0);
      const unhide = await runCliAsync(["issues", "update", HIDDEN_ISSUE_ID, "--no-hidden"], env);
      expect(unhide.status).toBe(0);
      const titleOnly = await runCliAsync(["issues", "update", ORDINARY_ISSUE_ID, "--title", "Renamed"], env);
      expect(titleOnly.status).toBe(0);

      const updates = api.requests.filter((x) => x.pathname.endsWith("/rpc/issue_update"));
      expect(updates).toHaveLength(3);
      expect(updates[0].bodyJson).toEqual({ p_id: ORDINARY_ISSUE_ID, p_is_hidden: true });
      expect(updates[1].bodyJson).toEqual({ p_id: HIDDEN_ISSUE_ID, p_is_hidden: false });
      expect("p_is_hidden" in updates[2].bodyJson).toBe(false);
    } finally {
      api.stop();
    }
  });

  test("issues update --no-hidden --notify: requested on the first publish only, and says so", async () => {
    const api = await startFakeApi();
    try {
      const env = isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl });
      const first = await runCliAsync(["issues", "update", HIDDEN_ISSUE_ID, "--no-hidden", "--notify"], env);
      expect(first.status).toBe(0);
      expect(first.stderr).toContain("Notifications requested: the new-issue email and Slack post go out now.");
      const again = await runCliAsync(["issues", "update", REHIDDEN_ISSUE_ID, "--no-hidden", "--notify", "--json"], env);
      expect(again.status).toBe(0);
      expect(again.stderr).toContain("Nothing sent: this issue was visible before (2026-11-01T10:00:00+00:00)");
      expect(JSON.parse(again.stdout).notify).toEqual({
        requested: false,
        reason: "visible_before",
        first_visible_at: "2026-11-01T10:00:00+00:00",
      });

      const updates = api.requests.filter((x) => x.pathname.endsWith("/rpc/issue_update"));
      expect(updates.map((u) => u.bodyJson)).toEqual([
        { p_id: HIDDEN_ISSUE_ID, p_is_hidden: false, p_notify: true },
        { p_id: REHIDDEN_ISSUE_ID, p_is_hidden: false },
      ]);
      // The state read carries the hidden-issue capability header, like every issue request.
      const reads = api.requests.filter((x) => x.method === "GET" && x.pathname.endsWith("/issues"));
      expect(reads.length).toBe(2);
      expect(reads.every((r) => r.headers["x-pgai-include-hidden"] === "true")).toBe(true);
    } finally {
      api.stop();
    }
  });

  test("issues update --notify without --no-hidden is refused before any request", async () => {
    const api = await startFakeApi();
    try {
      const env = isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl });
      const res = await runCliAsync(["issues", "update", HIDDEN_ISSUE_ID, "--title", "T", "--notify"], env);
      expect(res.status).toBe(1);
      expect(res.stderr).toContain("--notify works only with --no-hidden");
      expect(api.requests).toHaveLength(0);
    } finally {
      api.stop();
    }
  });

  test("issues update --no-hidden --notify on a platform before notify support: clear refusal, nothing unhidden", async () => {
    const api = await startFakeApi({ noFirstVisibleAt: true });
    try {
      const env = isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl });
      const res = await runCliAsync(["issues", "update", HIDDEN_ISSUE_ID, "--no-hidden", "--notify"], env);
      expect(res.status).toBe(1);
      expect(res.stderr).toContain("does not support notify on unhide yet");
      expect(api.requests.filter((x) => x.pathname.endsWith("/rpc/issue_update"))).toHaveLength(0);
    } finally {
      api.stop();
    }
  });

  test("issues update --no-hidden --notify --attach: a refused notify uploads nothing", async () => {
    const api = await startFakeApi({ noFirstVisibleAt: true });
    const dir = mkdtempSync(resolve(tmpdir(), "notify-attach-"));
    const file = resolve(dir, "pic.png");
    writeFileSync(file, "PNGBYTES");
    try {
      const env = isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl, PGAI_STORAGE_BASE_URL: api.storageBaseUrl });
      const res = await runCliAsync(["issues", "update", HIDDEN_ISSUE_ID, "--no-hidden", "--notify", "--attach", file], env);
      expect(res.status).toBe(1);
      expect(res.stderr).toContain("does not support notify on unhide yet");
      expect(api.uploads).toHaveLength(0);
      expect(api.requests.filter((x) => x.pathname.endsWith("/rpc/issue_update"))).toHaveLength(0);
    } finally {
      api.stop();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("a non-staff --hidden create surfaces the server's refusal and exits non-zero", async () => {
    // The CLI does no staff detection of its own: the platform guard
    // (user_is_staff() in v1.issue_create) is the only authority.
    const api = await startFakeApi({ rejectHiddenWrites: true });
    try {
      const r = await runCliAsync(
        ["issues", "create", "Internal note", "--org-id", "1", "--hidden"],
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl })
      );
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("Only postgres.ai staff can create hidden issues");
    } finally {
      api.stop();
    }
  });

  test("every issue request declares the hidden-issue capability header", async () => {
    // Without it the server treats the token caller as non-staff and a hidden
    // issue becomes indistinguishable from a nonexistent one (PT404).
    const api = await startFakeApi();
    try {
      await runCliAsync(
        ["issues", "view", HIDDEN_ISSUE_ID],
        isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: api.baseUrl })
      );
      const issueReqs = api.requests.filter((x) => x.method === "GET");
      expect(issueReqs.length).toBeGreaterThan(0);
      for (const req of issueReqs) {
        expect(req.headers["x-pgai-include-hidden"]).toBe("true");
      }
    } finally {
      api.stop();
    }
  });
});

describe("issue status: label + open-by-default (postgresai #367)", () => {
  const env = (baseUrl: string) => isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: baseUrl });
  const issuesReq = (api: Awaited<ReturnType<typeof startFakeApi>>) =>
    api.requests.find((x) => x.method === "POST" && x.pathname.endsWith("/rpc/issues_list"));

  test("issues list defaults to open issues and prints status as a word", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(["issues", "list"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(issuesReq(api)!.bodyJson.p_status).toBe(0);

      const out = JSON.parse(r.stdout.trim());
      expect(out[0].status).toBe("open");
      expect(r.stdout).not.toMatch(/"status": \d/);
    } finally {
      api.stop();
    }
  });

  test("issues list --status closed asks the server for closed rows", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(["issues", "list", "--status", "closed"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(issuesReq(api)!.bodyJson.p_status).toBe(1);
    } finally {
      api.stop();
    }
  });

  test("issues list --status all sends no status filter", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(["issues", "list", "--status", "all"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(issuesReq(api)!.bodyJson.p_status).toBeNull();
    } finally {
      api.stop();
    }
  });

  test("issues list rejects an unknown --status instead of silently listing everything", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(["issues", "list", "--status", "done"], env(api.baseUrl));
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("--status must be open, closed, or all");
      expect(issuesReq(api)).toBeUndefined();
    } finally {
      api.stop();
    }
  });

  test("issues view prints status as a word", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(["issues", "view", ORDINARY_ISSUE_ID], env(api.baseUrl));
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout.trim());
      expect(out.issue.status).toBe("open");
    } finally {
      api.stop();
    }
  });
});

describe("issues list: page size and total", () => {
  const env = (baseUrl: string) => isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: baseUrl });
  const issuesReq = (api: Awaited<ReturnType<typeof startFakeApi>>) =>
    api.requests.find((x) => x.method === "POST" && x.pathname.endsWith("/rpc/issues_list"));

  test("asks for 50 rows and the total, and says the page is not the whole list", async () => {
    const api = await startFakeApi({ listRows: 120 });
    try {
      const r = await runCliAsync(["issues", "list", "--json"], env(api.baseUrl));
      expect(r.status).toBe(0);
      const req = issuesReq(api)!;
      expect(req.bodyJson.p_limit).toBe(50);
      expect(req.bodyJson.p_include_count).toBe(true);
      expect(req.headers["prefer"]).toBe("return=representation");
      // stdout stays the bare array; the line goes to stderr.
      expect(JSON.parse(r.stdout.trim())).toHaveLength(50);
      expect(r.stdout).not.toContain("Showing");
      expect(r.stderr.trim()).toBe(
        "Showing 1–50 of 120 open issues. Use --offset 50 for the next page, or --limit 120 for all."
      );
    } finally {
      api.stop();
    }
  });

  test("following the hint reaches the last page, which says nothing more is left", async () => {
    const api = await startFakeApi({ listRows: 120 });
    try {
      const r = await runCliAsync(["issues", "list", "--json", "--offset", "100"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout.trim())).toHaveLength(20);
      expect(r.stderr.trim()).toBe("Showing 101–120 of 120 open issues.");
    } finally {
      api.stop();
    }
  });

  test("--limit with the total returns everything and says so", async () => {
    const api = await startFakeApi({ listRows: 120 });
    try {
      const r = await runCliAsync(["issues", "list", "--json", "--limit", "120"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout.trim())).toHaveLength(120);
      expect(r.stderr.trim()).toBe("Showing 1–120 of 120 open issues.");
    } finally {
      api.stop();
    }
  });

  test("--limit above 500 asks for 500, as the API allows, and is not an error", async () => {
    const api = await startFakeApi({ listRows: 620 });
    try {
      const r = await runCliAsync(["issues", "list", "--json", "--limit", "600"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(issuesReq(api)!.bodyJson.p_limit).toBe(500);
      expect(JSON.parse(r.stdout.trim())).toHaveLength(500);
      expect(r.stderr.trim()).toBe("Showing 1–500 of 620 open issues. Use --offset 500 for the next page.");
    } finally {
      api.stop();
    }
  });

  test("the line names the filters, so no match is not read as no issues", async () => {
    const api = await startFakeApi({ listRows: 0 });
    try {
      const r = await runCliAsync(["issues", "list", "--priority", "P1,P2"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(r.stderr.trim()).toBe("No open P1/P2 issues.");
    } finally {
      api.stop();
    }
  });

  test("a complete short list also prints the total", async () => {
    const api = await startFakeApi({ listRows: 43 });
    try {
      const r = await runCliAsync(["issues", "list"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout.trim())).toHaveLength(43);
      expect(r.stderr.trim()).toBe("Showing 1–43 of 43 open issues.");
    } finally {
      api.stop();
    }
  });

  test("an offset past the end is an empty page, not an error", async () => {
    const api = await startFakeApi({ listRows: 120 });
    try {
      const r = await runCliAsync(["issues", "list", "--json", "--offset", "200"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout.trim())).toEqual([]);
      expect(r.stderr.trim()).toBe("Showing none of 120 open issues: --offset 200 is past the end.");
    } finally {
      api.stop();
    }
  });

  test("no issues at all", async () => {
    const api = await startFakeApi({ listRows: 0 });
    try {
      const r = await runCliAsync(["issues", "list", "--json", "--status", "closed"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout.trim())).toEqual([]);
      expect(r.stderr.trim()).toBe("No closed issues.");
    } finally {
      api.stop();
    }
  });

  test("a server that gives no total gets no line", async () => {
    // The RPC always sends a total. The GET /issues fallback of the default
    // fake sends no Content-Range, as a proxy that strips it does.
    const api = await startFakeApi({ legacyList: true });
    try {
      const r = await runCliAsync(["issues", "list", "--json"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(JSON.parse(r.stdout.trim())).toHaveLength(2);
      expect(r.stderr).not.toContain("Showing");
    } finally {
      api.stop();
    }
  });
});

describe("issues list for agents that watch issues (postgresai #543)", () => {
  const env = (baseUrl: string) => isolatedEnv({ PGAI_API_KEY: "test-key", PGAI_API_BASE_URL: baseUrl });
  const listReq = (api: Awaited<ReturnType<typeof startFakeApi>>) =>
    api.requests.find((x) => x.method === "POST" && x.pathname.endsWith("/rpc/issues_list"));
  const fallbackListReq = (api: Awaited<ReturnType<typeof startFakeApi>>) =>
    api.requests.find((x) => x.method === "GET" && x.pathname.endsWith("/issues"));

  test("rows carry priority, label names, updated_at, project_id and comment_count", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(["issues", "list", "--json"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(listReq(api)).toBeTruthy();
      const rows = JSON.parse(r.stdout.trim());
      expect(rows[0]).toMatchObject({
        priority: "P2",
        labels: ["P2", "indexes"],
        updated_at: "2025-01-03T00:00:00Z",
        project_id: 7,
        comment_count: 2,
      });
      // A row without labels: priority null, labels empty.
      expect(rows[1].priority).toBeNull();
      expect(rows[1].labels).toEqual([]);
    } finally {
      api.stop();
    }
  });

  test("--priority, --updated-after and --sort updated go to the server", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(
        ["issues", "list", "--priority", "p1,P2", "--updated-after", "2026-11-27T09:00:00.123456+00:00", "--sort", "updated"],
        env(api.baseUrl)
      );
      expect(r.status).toBe(0);
      expect(listReq(api)!.bodyJson).toMatchObject({
        p_priorities: ["P1", "P2"],
        // Unchanged, microseconds and offset included.
        p_updated_after: "2026-11-27T09:00:00.123456+00:00",
        p_sort: "updated",
      });
    } finally {
      api.stop();
    }
  });

  test("one --priority sends uppercase priority to RPC; the default order is id", async () => {
    const api = await startFakeApi();
    try {
      const r = await runCliAsync(["issues", "list", "--priority", "P1"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(listReq(api)!.bodyJson).toMatchObject({
        p_priorities: ["P1"],
        p_sort: "id",
      });
    } finally {
      api.stop();
    }
  });

  test("falls back to GET /issues on 404 from an older server, keeping case-insensitive priority or=", async () => {
    const api = await startFakeApi({ legacyList: true });
    try {
      const r = await runCliAsync(["issues", "list", "--priority", "P1"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(listReq(api)).toBeTruthy();
      const q = new URLSearchParams(fallbackListReq(api)!.search);
      const select = q.get("select")!.split(",");
      for (const col of ["updated_at", "labels", "project_id", "comment_count"]) expect(select).toContain(col);
      expect(q.get("or")).toBe('(labels.cs.[{"name":"P1"}],labels.cs.[{"name":"p1"}])');
      expect(q.has("labels")).toBe(false);
      expect(q.get("order")).toBe("id.desc");
    } finally {
      api.stop();
    }
  });

  test("bad --priority, --updated-after or --sort: an error and no request", async () => {
    const api = await startFakeApi();
    try {
      for (const [args, msg] of [
        [["--priority", "P4"], "--priority must be P1, P2 or P3, not 'P4'"],
        [["--updated-after", "yesterday"], "--updated-after must be an ISO date or time"],
        [["--updated-after", "2026-02-30"], "--updated-after must be an ISO date or time"],
        [["--sort", "created"], "--sort must be id or updated, not 'created'"],
      ] as const) {
        const r = await runCliAsync(["issues", "list", ...args], env(api.baseUrl));
        expect(r.status).toBe(1);
        expect(r.stderr).toContain(msg);
      }
      expect(listReq(api)).toBeUndefined();
    } finally {
      api.stop();
    }
  });

  test("issues list never records a view (seen by)", async () => {
    const api = await startFakeApi({ seenBy: true });
    try {
      const r = await runCliAsync(["issues", "list"], env(api.baseUrl));
      expect(r.status).toBe(0);
      expect(api.requests.filter((q) => q.pathname.endsWith("/rpc/issue_view_record"))).toHaveLength(0);
    } finally {
      api.stop();
    }
  });
});
