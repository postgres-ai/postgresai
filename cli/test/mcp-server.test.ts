import { describe, test, expect, mock, beforeEach, afterEach, spyOn } from "bun:test";
import { handleToolCall, interpretEscapes, type McpToolRequest } from "../lib/mcp-server";
import * as config from "../lib/config";
import * as issues from "../lib/issues";
import { mkdtempSync, rmSync, writeFileSync } from "fs";
import { join } from "path";
import { tmpdir } from "os";

// Save originals for restoration
const originalFetch = globalThis.fetch;
const originalEnv = { ...process.env };

// Helper to create MCP tool request
function createRequest(name: string, args?: Record<string, unknown>): McpToolRequest {
  return {
    params: {
      name,
      arguments: args,
    },
  };
}

// Helper to extract text from response
function getResponseText(response: { content: Array<{ text: string }> }): string {
  return response.content[0]?.text || "";
}

describe("MCP Server", () => {
  beforeEach(() => {
    // Clear env vars that might interfere
    delete process.env.PGAI_API_KEY;
  });

  afterEach(() => {
    // Restore originals
    globalThis.fetch = originalFetch;
    process.env = { ...originalEnv };
  });

  describe("interpretEscapes", () => {
    test("converts \\n to newline", () => {
      expect(interpretEscapes("line1\\nline2")).toBe("line1\nline2");
    });

    test("converts \\t to tab", () => {
      expect(interpretEscapes("col1\\tcol2")).toBe("col1\tcol2");
    });

    test("converts \\r to carriage return", () => {
      expect(interpretEscapes("text\\rmore")).toBe("text\rmore");
    });

    test('converts \\" to double quote', () => {
      expect(interpretEscapes('say \\"hello\\"')).toBe('say "hello"');
    });

    test("converts \\' to single quote", () => {
      expect(interpretEscapes("it\\'s")).toBe("it's");
    });

    test("handles multiple escape sequences", () => {
      expect(interpretEscapes("line1\\nline2\\ttab\\nline3")).toBe("line1\nline2\ttab\nline3");
    });

    test("handles empty string", () => {
      expect(interpretEscapes("")).toBe("");
    });

    test("handles null/undefined gracefully", () => {
      expect(interpretEscapes(null as unknown as string)).toBe("");
      expect(interpretEscapes(undefined as unknown as string)).toBe("");
    });
  });

  describe("API key validation", () => {
    test("returns error when no API key available", async () => {
      // Mock config to return no API key
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: null,
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("list_issues"));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("API key is required");

      readConfigSpy.mockRestore();
    });

    test("uses API key from rootOpts when provided", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: null,
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      // Mock fetch to verify API key is used
      let capturedHeaders: Record<string, string> | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedHeaders = options?.headers as Record<string, string> | undefined;
        return Promise.resolve(
          new Response(JSON.stringify({ items: [], total: 0 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("list_issues"), { apiKey: "test-api-key" });

      expect(capturedHeaders).toBeDefined();
      expect(capturedHeaders!["access-token"]).toBe("test-api-key");

      readConfigSpy.mockRestore();
    });

    test("falls back to config API key when rootOpts not provided", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "config-api-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedHeaders: Record<string, string> | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedHeaders = options?.headers as Record<string, string> | undefined;
        return Promise.resolve(
          new Response(JSON.stringify({ items: [], total: 0 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("list_issues"));

      expect(capturedHeaders).toBeDefined();
      expect(capturedHeaders!["access-token"]).toBe("config-api-key");

      readConfigSpy.mockRestore();
    });

    test("uses PGAI_API_KEY env var as fallback", async () => {
      process.env.PGAI_API_KEY = "env-api-key";

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: null,
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedHeaders: Record<string, string> | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedHeaders = options?.headers as Record<string, string> | undefined;
        return Promise.resolve(
          new Response(JSON.stringify({ items: [], total: 0 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("list_issues"));

      expect(capturedHeaders).toBeDefined();
      expect(capturedHeaders!["access-token"]).toBe("env-api-key");

      readConfigSpy.mockRestore();
    });
  });

  describe("list_issues tool", () => {
    test("adds the page summary as a second block, keeping the JSON first", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });
      let captured: { url: string; method?: string; headers: Record<string, string>; body: Record<string, unknown> | null } = {
        url: "",
        headers: {},
        body: null,
      };
      globalThis.fetch = mock((url: string, options: RequestInit) => {
        captured = {
          url,
          method: options.method,
          headers: options.headers as Record<string, string>,
          body: options.body ? JSON.parse(String(options.body)) : null,
        };
        return Promise.resolve(
          new Response(JSON.stringify({ items: [{ id: "issue-1", title: "First", status: 0 }], total: 120 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_issues", { status: "open" }));

      expect(response.isError).toBeUndefined();
      expect(captured.url).toMatch(/\/rpc\/issues_list$/);
      expect(captured.method).toBe("POST");
      expect(captured.body?.p_limit).toBe(50);
      expect(captured.body?.p_status).toBe(0);
      expect(captured.body?.p_include_count).toBe(true);
      expect(captured.headers.Prefer).toBe("return=representation");
      expect(JSON.parse(response.content[0].text)).toHaveLength(1);
      expect(response.content[1].text).toBe(
        "Showing 1–1 of 120 open issues. Use offset=1 for the next page, or limit=120 for all."
      );

      readConfigSpy.mockRestore();
    });

    test("no second block when the server gives no total", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });
      globalThis.fetch = mock(() =>
        Promise.resolve(new Response(JSON.stringify({ items: [], total: null }), { status: 200, headers: { "Content-Type": "application/json" } }))
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_issues"));

      expect(response.content).toHaveLength(1);
      readConfigSpy.mockRestore();
    });

    test("successfully returns issues list as JSON", async () => {
      const mockIssues = [
        { id: "issue-1", title: "First Issue" },
        { id: "issue-2", title: "Second Issue" },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify({ items: mockIssues, total: mockIssues.length }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_issues"));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed).toHaveLength(2);
      expect(parsed[0].title).toBe("First Issue");

      readConfigSpy.mockRestore();
    });

    test("handles API errors gracefully", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response('{"message": "Unauthorized"}', {
            status: 401,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_issues"));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("401");
      // Agent-facing remediation: invalid key must point at re-auth, not dead-end
      expect(getResponseText(response)).toContain("Run 'postgresai auth'");

      readConfigSpy.mockRestore();
    });
  });

  describe("view_issue tool", () => {
    test("returns error when issue_id is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("view_issue", { issue_id: "" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("issue_id is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when issue_id is whitespace only", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("view_issue", { issue_id: "   " }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("issue_id is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when issue not found", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      // Return null for issue (not found)
      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response("null", {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("view_issue", { issue_id: "nonexistent-id" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("Issue not found");

      readConfigSpy.mockRestore();
    });

    test("successfully returns combined issue and comments", async () => {
      const mockIssue = { id: "issue-1", title: "Test Issue" };
      const mockComments = [{ id: "comment-1", content: "Test comment" }];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let callCount = 0;
      globalThis.fetch = mock((url: string) => {
        callCount++;
        // First call is for the issue, second is for comments
        if (url.includes("issue_get") || callCount === 1) {
          return Promise.resolve(
            new Response(JSON.stringify(mockIssue), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            })
          );
        }
        return Promise.resolve(
          new Response(JSON.stringify(mockComments), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("view_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed.issue.title).toBe("Test Issue");
      expect(parsed.comments).toHaveLength(1);

      readConfigSpy.mockRestore();
    });
  });

  describe("view_issue seen by (platform-all #1085)", () => {
    const cfgReturn = {
      apiKey: "test-key",
      baseUrl: null,
      storageBaseUrl: null,
      orgId: null,
      defaultProject: null,
      projectName: null,
    };
    const issue = { id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", title: "Seen", status: 0, created_at: "2026-10-29" };
    const seen = [{ user_id: 7, name: "Ann Lee", via: "agent", first_seen_at: "2026-10-29T10:00:00Z" }];

    const route = (rpcStatus: number, bodies: string[]) =>
      mock((url: string, init?: RequestInit) => {
        if (url.includes("/rpc/issue_view_record")) {
          bodies.push(String(init?.body));
          return Promise.resolve(new Response(rpcStatus === 200 ? JSON.stringify(seen) : "{}", { status: rpcStatus }));
        }
        const payload = url.includes("issue_comments") ? [] : [issue];
        return Promise.resolve(
          new Response(JSON.stringify(payload), { status: 200, headers: { "Content-Type": "application/json" } })
        );
      }) as unknown as typeof fetch;

    test("records the view as an AI agent and returns seen_by", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfgReturn);
      const bodies: string[] = [];
      globalThis.fetch = route(200, bodies);

      const response = await handleToolCall(createRequest("view_issue", { issue_id: issue.id }));

      expect(response.isError).toBeUndefined();
      expect(bodies).toHaveLength(1);
      expect(JSON.parse(bodies[0])).toEqual({ issue_id: issue.id, via: "agent" });
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed.issue.seen_by).toEqual(seen);
      readConfigSpy.mockRestore();
    });

    test("an older platform without the rpc still returns the issue, without seen_by", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfgReturn);
      globalThis.fetch = route(404, []);

      const response = await handleToolCall(createRequest("view_issue", { issue_id: issue.id }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed.issue.title).toBe("Seen");
      expect(parsed.issue.seen_by).toBeUndefined();
      readConfigSpy.mockRestore();
    });
  });

  describe("hidden-issue flag (MCP path)", () => {
    // The CLI half of MR !394 filters is_hidden out of `issues list` / `issues
    // view` output; these guard the MCP half, which reuses the same fetchers.
    // A non-staff caller can only ever receive is_hidden=false, and emitting
    // that false would itself disclose the hidden-issue mechanism — so the flag
    // must survive to the client only when it is genuinely true.
    const cfgReturn = {
      apiKey: "test-key",
      baseUrl: null,
      storageBaseUrl: null,
      orgId: null,
      defaultProject: null,
      projectName: null,
    };

    test("list_issues drops is_hidden=false but keeps is_hidden=true", async () => {
      const mockIssues = [
        { id: "issue-1", title: "Ordinary", status: 0, created_at: "2026-01-01", is_hidden: false },
        { id: "issue-2", title: "Staff-only", status: 0, created_at: "2026-01-02", is_hidden: true },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfgReturn);
      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify({ items: mockIssues, total: mockIssues.length }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_issues"));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed).toHaveLength(2);
      // Ordinary row: the false flag is gone entirely (not rendered as false).
      expect("is_hidden" in parsed[0]).toBe(false);
      // Hidden row: the true flag survives so staff see the marker.
      expect(parsed[1].is_hidden).toBe(true);

      readConfigSpy.mockRestore();
    });

    test("view_issue drops is_hidden=false from the returned issue", async () => {
      const mockIssue = { id: "issue-1", title: "Ordinary", is_hidden: false };
      const mockComments = [{ id: "comment-1", content: "Test comment" }];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfgReturn);
      let callCount = 0;
      globalThis.fetch = mock(() => {
        callCount++;
        const payload = callCount === 1 ? mockIssue : mockComments;
        return Promise.resolve(
          new Response(JSON.stringify(payload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("view_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect("is_hidden" in parsed.issue).toBe(false);
      expect(parsed.comments).toHaveLength(1);

      readConfigSpy.mockRestore();
    });

    test("list_issues hidden_only applies the server-side p_hidden_only filter", async () => {
      // Feature parity with `issues list --hidden-only`: the MCP tool threads
      // hidden_only into fetchIssuesPage, which sends p_hidden_only to the RPC.
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfgReturn);
      const seenBodies: Array<Record<string, unknown>> = [];
      globalThis.fetch = mock((_url: string | URL, options?: RequestInit) => {
        seenBodies.push(JSON.parse(String(options?.body)));
        return Promise.resolve(
          new Response(JSON.stringify({ items: [], total: 0 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("list_issues", { hidden_only: true }));
      await handleToolCall(createRequest("list_issues"));

      expect(seenBodies).toHaveLength(2);
      expect(seenBodies[0]!.p_hidden_only).toBe(true);
      expect(seenBodies[1]!.p_hidden_only).toBe(false);

      readConfigSpy.mockRestore();
    });

    test("view_issue keeps is_hidden=true on the returned issue", async () => {
      const mockIssue = { id: "issue-1", title: "Staff-only", is_hidden: true };
      const mockComments: unknown[] = [];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfgReturn);
      let callCount = 0;
      globalThis.fetch = mock(() => {
        callCount++;
        const payload = callCount === 1 ? mockIssue : mockComments;
        return Promise.resolve(
          new Response(JSON.stringify(payload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("view_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed.issue.is_hidden).toBe(true);

      readConfigSpy.mockRestore();
    });
  });

  describe("post_issue_comment tool", () => {
    test("returns error when issue_id is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("post_issue_comment", { issue_id: "", content: "test" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("issue_id is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when content is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("post_issue_comment", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", content: "" })
      );

      expect(response.isError).toBe(true);
      // Error message updated to reflect that attachments alone are also valid input.
      expect(getResponseText(response)).toBe("content or attachments is required");

      readConfigSpy.mockRestore();
    });

    test("interprets escape sequences in content", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "comment-1" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(
        createRequest("post_issue_comment", {
          issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
          content: "line1\\nline2\\ttab",
        })
      );

      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.content).toBe("line1\nline2\ttab");

      readConfigSpy.mockRestore();
    });

    test("successfully creates comment with parent_comment_id", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "comment-1", parent_comment_id: "parent-1" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("post_issue_comment", {
          issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
          content: "Reply content",
          parent_comment_id: "parent-1",
        })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.parent_comment_id).toBe("parent-1");

      readConfigSpy.mockRestore();
    });
  });

  describe("create_issue tool", () => {
    test("returns error when title is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: 1,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("create_issue", { title: "" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("title is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when title is whitespace only", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: 1,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("create_issue", { title: "   " }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("title is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when org_id not provided and not in config", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("create_issue", { title: "Test Issue" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("org_id is required");

      readConfigSpy.mockRestore();
    });

    test("falls back to config orgId when not provided in args", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: 42,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "new-issue" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("create_issue", { title: "Test Issue" }));

      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.org_id).toBe(42);

      readConfigSpy.mockRestore();
    });

    test("interprets escape sequences in title and description", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: 1,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "new-issue" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(
        createRequest("create_issue", {
          title: "Title\\nwith newline",
          description: "Desc\\twith tab",
        })
      );

      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.title).toBe("Title\nwith newline");
      expect(parsed.description).toBe("Desc\twith tab");

      readConfigSpy.mockRestore();
    });

    test("successfully creates issue with all parameters", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "new-issue", title: "Test" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("create_issue", {
          title: "Test Issue",
          description: "Test description",
          org_id: 123,
          project_id: 456,
          labels: ["bug", "urgent"],
        })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.title).toBe("Test Issue");
      expect(parsed.description).toBe("Test description");
      expect(parsed.org_id).toBe(123);
      expect(parsed.project_id).toBe(456);
      expect(parsed.labels).toEqual(["bug", "urgent"]);

      readConfigSpy.mockRestore();
    });
  });

  describe("hidden issues via MCP (platform-all #562)", () => {
    const cfg = { apiKey: "test-key", baseUrl: null, storageBaseUrl: null, orgId: 1, defaultProject: null, projectName: null };

    function captureBodies() {
      const bodies: Array<Record<string, unknown>> = [];
      globalThis.fetch = mock((_url: string, options?: RequestInit) => {
        bodies.push(JSON.parse(options?.body as string));
        return Promise.resolve(
          new Response(JSON.stringify({ id: "issue-1" }), { status: 200, headers: { "Content-Type": "application/json" } })
        );
      }) as unknown as typeof fetch;
      return bodies;
    }

    test("create_issue forwards is_hidden only when true", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfg);
      const bodies = captureBodies();

      await handleToolCall(createRequest("create_issue", { title: "Internal", is_hidden: true }));
      await handleToolCall(createRequest("create_issue", { title: "Plain", is_hidden: false }));
      await handleToolCall(createRequest("create_issue", { title: "Plain" }));

      expect(bodies[0].is_hidden).toBe(true);
      expect("is_hidden" in bodies[1]).toBe(false);
      expect("is_hidden" in bodies[2]).toBe(false);

      readConfigSpy.mockRestore();
    });

    test("update_issue accepts is_hidden alone and forwards both true and false", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfg);
      const bodies = captureBodies();

      const hide = await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", is_hidden: true }));
      expect(hide.isError).toBeUndefined();
      const unhide = await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", is_hidden: false }));
      expect(unhide.isError).toBeUndefined();
      await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", title: "Renamed" }));

      expect(bodies[0]).toEqual({ p_id: "issue-1", p_is_hidden: true });
      expect(bodies[1]).toEqual({ p_id: "issue-1", p_is_hidden: false });
      expect("p_is_hidden" in bodies[2]).toBe(false);

      readConfigSpy.mockRestore();
    });

    test("update_issue notify: requested on the first publish, reported in a second text item", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfg);
      const posts: Array<Record<string, unknown>> = [];
      globalThis.fetch = mock((_url: string, options: RequestInit) => {
        if ((options?.method ?? "GET") === "GET") {
          return Promise.resolve(new Response(JSON.stringify([{ id: "issue-1", is_hidden: true, first_visible_at: null }]), { status: 200 }));
        }
        posts.push(JSON.parse(options.body as string));
        return Promise.resolve(new Response(JSON.stringify({ id: "issue-1" }), { status: 200 }));
      }) as unknown as typeof fetch;

      const res = await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", is_hidden: false, notify: true }));
      expect(res.isError).toBeUndefined();
      expect(posts[0]).toEqual({ p_id: "issue-1", p_is_hidden: false, p_notify: true });
      expect(JSON.parse(res.content[0].text).notify).toEqual({ requested: true, reason: "first_publish" });
      expect(res.content[1].text).toContain("Notifications requested");

      readConfigSpy.mockRestore();
    });

    test("update_issue notify with attachments: a refused notify uploads nothing", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfg);
      const dir = mkdtempSync(join(tmpdir(), "mcp-notify-attach-"));
      const file = join(dir, "pic.png");
      writeFileSync(file, "PNGBYTES");
      const writes: string[] = [];
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        const method = options?.method ?? "GET";
        if (method === "GET" && String(url).includes("first_visible_at")) {
          // A platform before notify support: unknown column.
          return Promise.resolve(new Response(JSON.stringify({ code: "42703", message: "column issues.first_visible_at does not exist" }), { status: 400 }));
        }
        if (method !== "GET") writes.push(String(url));
        return Promise.resolve(new Response(JSON.stringify([{ id: "issue-1", description: "d" }]), { status: 200 }));
      }) as unknown as typeof fetch;

      try {
        const res = await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", is_hidden: false, notify: true, attachments: [file] }));
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toContain("does not support notify on unhide yet");
        // No upload and no update: the check runs first.
        expect(writes).toEqual([]);
      } finally {
        rmSync(dir, { recursive: true, force: true });
        readConfigSpy.mockRestore();
      }
    });

    test("update_issue notify: refused when not a boolean or without is_hidden=false", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfg);
      const bodies = captureBodies();

      const str = await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", is_hidden: false, notify: "true" }));
      expect(str.isError).toBe(true);
      expect(getResponseText(str)).toBe("notify must be a boolean");
      const noUnhide = await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", title: "T", notify: true }));
      expect(noUnhide.isError).toBe(true);
      expect(getResponseText(noUnhide)).toContain("only with is_hidden=false");
      expect(bodies).toHaveLength(0);

      readConfigSpy.mockRestore();
    });

    test("both tools reject a non-boolean is_hidden instead of coercing or dropping it", async () => {
      // "false" as a string would coerce to true, and silently dropping "true"
      // would publish staff-internal content; refuse either way.
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfg);
      const bodies = captureBodies();

      const upd = await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", is_hidden: "false" }));
      expect(upd.isError).toBe(true);
      expect(getResponseText(upd)).toBe("is_hidden must be a boolean");

      const crt = await handleToolCall(createRequest("create_issue", { title: "Internal", is_hidden: "true" }));
      expect(crt.isError).toBe(true);
      expect(getResponseText(crt)).toBe("is_hidden must be a boolean");

      expect(bodies).toHaveLength(0);

      readConfigSpy.mockRestore();
    });

    test("is_hidden: null means unchanged / not hidden", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfg);
      const bodies = captureBodies();

      const upd = await handleToolCall(createRequest("update_issue", { issue_id: "issue-1", title: "T", is_hidden: null }));
      expect(upd.isError).toBeUndefined();
      const crt = await handleToolCall(createRequest("create_issue", { title: "Plain", is_hidden: null }));
      expect(crt.isError).toBeUndefined();

      expect("p_is_hidden" in bodies[0]).toBe(false);
      expect("is_hidden" in bodies[1]).toBe(false);

      readConfigSpy.mockRestore();
    });
  });

  describe("update_issue tool", () => {
    test("returns error when issue_id is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("update_issue", { issue_id: "", title: "New Title" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("issue_id is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when no update fields provided", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("update_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("At least one field to update is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when status is not 0 or 1", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("update_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", status: 2 })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("status must be 0 (open) or 1 (closed)");

      readConfigSpy.mockRestore();
    });

    test("returns error when status is negative", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("update_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", status: -1 })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("status must be 0 (open) or 1 (closed)");

      readConfigSpy.mockRestore();
    });

    test("interprets escape sequences in title and description", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "issue-1" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(
        createRequest("update_issue", {
          issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
          title: "Updated\\nTitle",
          description: "Updated\\tDescription",
        })
      );

      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.p_title).toBe("Updated\nTitle");
      expect(parsed.p_description).toBe("Updated\tDescription");

      readConfigSpy.mockRestore();
    });

    test("successfully updates with only title", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify({ id: "issue-1", title: "New Title" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", title: "New Title" })
      );

      expect(response.isError).toBeUndefined();

      readConfigSpy.mockRestore();
    });

    test("successfully updates with only status", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "issue-1", status: 1 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", status: 1 })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.p_status).toBe(1);

      readConfigSpy.mockRestore();
    });

    test("successfully updates with only labels", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "issue-1", labels: ["new-label"] }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", labels: ["new-label"] })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.p_labels).toEqual(["new-label"]);

      readConfigSpy.mockRestore();
    });

    test("accepts status=0 to reopen issue", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "issue-1", status: 0 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", status: 0 })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.p_status).toBe(0);

      readConfigSpy.mockRestore();
    });
  });

  describe("update_issue_comment tool", () => {
    test("returns error when comment_id is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("update_issue_comment", { comment_id: "", content: "new content" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("comment_id is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when content is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("update_issue_comment", { comment_id: "comment-1", content: "" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("content or attachments is required");

      readConfigSpy.mockRestore();
    });

    test("interprets escape sequences in content", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify({ id: "comment-1" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(
        createRequest("update_issue_comment", {
          comment_id: "comment-1",
          content: "updated\\ncontent\\twith escapes",
        })
      );

      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.p_content).toBe("updated\ncontent\twith escapes");

      readConfigSpy.mockRestore();
    });

    test("successfully updates comment", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify({ id: "comment-1", content: "Updated content" }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue_comment", {
          comment_id: "comment-1",
          content: "Updated content",
        })
      );

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed.content).toBe("Updated content");

      readConfigSpy.mockRestore();
    });
  });

  describe("view_action_item tool", () => {
    test("returns error when no IDs provided", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("view_action_item", {}));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("action_item_id or action_item_ids is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when action_item_id is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("view_action_item", { action_item_id: "" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("action_item_id or action_item_ids is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when action_item_ids is empty array", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("view_action_item", { action_item_ids: [] }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("action_item_id or action_item_ids is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when action_item_id is not a valid UUID", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("view_action_item", { action_item_id: "invalid-id-format" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("actionItemId is required and must be a valid UUID");

      readConfigSpy.mockRestore();
    });

    test("returns error when action item not found", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response("[]", {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("view_action_item", { action_item_id: "00000000-0000-0000-0000-000000000000" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("Action item(s) not found");

      readConfigSpy.mockRestore();
    });

    test("successfully returns single action item details", async () => {
      const mockActionItem = {
        id: "11111111-1111-1111-1111-111111111111",
        issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        title: "Fix index",
        description: "Drop unused index",
        severity: 3,
        is_done: false,
        status: "waiting_for_approval",
        sql_action: "DROP INDEX CONCURRENTLY idx_unused;",
        configs: [{ parameter: "work_mem", value: "256MB" }],
      };

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify([mockActionItem]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("view_action_item", { action_item_id: "11111111-1111-1111-1111-111111111111" }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(Array.isArray(parsed)).toBe(true);
      expect(parsed[0].title).toBe("Fix index");
      expect(parsed[0].sql_action).toBe("DROP INDEX CONCURRENTLY idx_unused;");
      expect(parsed[0].configs).toEqual([{ parameter: "work_mem", value: "256MB" }]);

      readConfigSpy.mockRestore();
    });

    test("successfully returns multiple action items", async () => {
      const mockActionItems = [
        { id: "11111111-1111-1111-1111-111111111111", title: "Fix index", severity: 3 },
        { id: "22222222-2222-2222-2222-222222222222", title: "Update config", severity: 2 },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedUrl: string | undefined;
      globalThis.fetch = mock((url: string) => {
        capturedUrl = url;
        return Promise.resolve(
          new Response(JSON.stringify(mockActionItems), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("view_action_item", { action_item_ids: ["11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"] }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed).toHaveLength(2);
      expect(parsed[0].title).toBe("Fix index");
      expect(parsed[1].title).toBe("Update config");
      // Verify the URL uses in.() syntax
      expect(capturedUrl).toContain("id=in.");

      readConfigSpy.mockRestore();
    });
  });

  describe("list_action_items tool", () => {
    test("returns error when issue_id is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("list_action_items", { issue_id: "" }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("issue_id is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when issue_id is whitespace only", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("list_action_items", { issue_id: "   " }));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("issue_id is required");

      readConfigSpy.mockRestore();
    });

    test("successfully returns action items list as JSON", async () => {
      const mockActionItems = [
        { id: "action-1", title: "First Action", severity: 1 },
        { id: "action-2", title: "Second Action", severity: 2 },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify(mockActionItems), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_action_items", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed).toHaveLength(2);
      expect(parsed[0].title).toBe("First Action");

      readConfigSpy.mockRestore();
    });
  });

  describe("create_action_item tool", () => {
    test("returns error when issue_id is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("create_action_item", { issue_id: "", title: "Test" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("issue_id is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when title is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("create_action_item", { issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", title: "" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("title is required");

      readConfigSpy.mockRestore();
    });

    test("successfully creates action item with minimal params", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify("new-action-item-id"), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("create_action_item", {
          issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
          title: "Fix the index",
        })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.issue_id).toBe("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa");
      expect(parsed.title).toBe("Fix the index");

      readConfigSpy.mockRestore();
    });

    test("successfully creates action item with all params", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify("new-action-item-id"), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("create_action_item", {
          issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
          title: "Fix the index",
          description: "Drop the unused index to improve performance",
          sql_action: "DROP INDEX CONCURRENTLY idx_unused;",
          configs: [{ parameter: "work_mem", value: "256MB" }],
        })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.issue_id).toBe("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa");
      expect(parsed.title).toBe("Fix the index");
      expect(parsed.description).toBe("Drop the unused index to improve performance");
      expect(parsed.sql_action).toBe("DROP INDEX CONCURRENTLY idx_unused;");
      expect(parsed.configs).toEqual([{ parameter: "work_mem", value: "256MB" }]);

      readConfigSpy.mockRestore();
    });

    test("interprets escape sequences in title and description", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response(JSON.stringify("new-action-item-id"), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(
        createRequest("create_action_item", {
          issue_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
          title: "Title\\nwith newline",
          description: "Desc\\twith tab",
        })
      );

      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.title).toBe("Title\nwith newline");
      expect(parsed.description).toBe("Desc\twith tab");

      readConfigSpy.mockRestore();
    });
  });

  describe("update_action_item tool", () => {
    test("returns error when action_item_id is empty", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("update_action_item", { action_item_id: "", title: "New Title" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("action_item_id is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when no update fields provided", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("update_action_item", { action_item_id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("At least one field to update is required");

      readConfigSpy.mockRestore();
    });

    test("returns error when status is invalid", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(
        createRequest("update_action_item", { action_item_id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", status: "invalid_status" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("status must be");

      readConfigSpy.mockRestore();
    });

    test("successfully updates with only title", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response("", {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_action_item", { action_item_id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", title: "New Title" })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.action_item_id).toBe("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb");
      expect(parsed.title).toBe("New Title");

      readConfigSpy.mockRestore();
    });

    test("successfully updates is_done", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response("", {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_action_item", { action_item_id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", is_done: true })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.is_done).toBe(true);

      readConfigSpy.mockRestore();
    });

    test("successfully updates status with status_reason", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedBody: string | undefined;
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        capturedBody = options?.body as string;
        return Promise.resolve(
          new Response("", {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_action_item", {
          action_item_id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
          status: "approved",
          status_reason: "Looks good to me",
        })
      );

      expect(response.isError).toBeUndefined();
      expect(capturedBody).toBeDefined();
      const parsed = JSON.parse(capturedBody!);
      expect(parsed.status).toBe("approved");
      expect(parsed.status_reason).toBe("Looks good to me");

      readConfigSpy.mockRestore();
    });
  });

  describe("unknown tool handling", () => {
    test("returns error for unknown tool name", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("nonexistent_tool"));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("Unknown tool: nonexistent_tool");

      readConfigSpy.mockRestore();
    });
  });

  describe("list_reports tool", () => {
    test("successfully returns reports list as JSON", async () => {
      const mockReports = [
        { id: 1, org_id: 1, org_name: "TestOrg", project_id: 10, project_name: "prod-db", status: "completed" },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify(mockReports), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_reports"));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed).toHaveLength(1);
      expect(parsed[0].status).toBe("completed");

      readConfigSpy.mockRestore();
    });

    test("passes filters to API", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedUrl: string | undefined;
      globalThis.fetch = mock((url: string) => {
        capturedUrl = url;
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("list_reports", {
        project_id: 5,
        status: "completed",
        limit: 10,
      }));

      expect(capturedUrl).toContain("project_id=eq.5");
      expect(capturedUrl).toContain("status=eq.completed");
      expect(capturedUrl).toContain("limit=10");

      readConfigSpy.mockRestore();
    });

    test("handles API errors gracefully", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response('{"message": "Unauthorized"}', {
            status: 401,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_reports"));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("401");
      // Agent-facing remediation: invalid key must point at re-auth, not dead-end
      expect(getResponseText(response)).toContain("Run 'postgresai auth'");

      readConfigSpy.mockRestore();
    });

    test("passes before_date to API as created_at filter", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedUrl: string | undefined;
      globalThis.fetch = mock((url: string) => {
        capturedUrl = url;
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("list_reports", {
        before_date: "2025-01-15",
      }));

      expect(capturedUrl).toContain("created_at=lt.2025-01-15");

      readConfigSpy.mockRestore();
    });

    test("fetches all reports when all=true", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const mockReports = [
        { id: 10, org_id: 1, org_name: "O", project_id: 1, project_name: "P", status: "completed" },
      ];

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify(mockReports), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_reports", {
        all: true,
      }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed).toHaveLength(1);
      expect(parsed[0].id).toBe(10);

      readConfigSpy.mockRestore();
    });
  });

  describe("list_report_files tool", () => {
    test("returns error when neither report_id nor check_id is provided", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("list_report_files", {}));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("Either report_id or check_id is required");

      readConfigSpy.mockRestore();
    });

    test("works with only check_id (no report_id)", async () => {
      const mockFiles = [
        { id: 100, checkup_report_id: 1, filename: "H002.md", check_id: "H002", type: "md" },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedUrl: string | undefined;
      globalThis.fetch = mock((url: string) => {
        capturedUrl = url;
        return Promise.resolve(
          new Response(JSON.stringify(mockFiles), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_report_files", {
        check_id: "H002",
      }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed[0].filename).toBe("H002.md");
      expect(capturedUrl).toContain("check_id=eq.H002");
      expect(capturedUrl).not.toContain("checkup_report_id");
      // Checkup reports are JSON: no type means JSON.
      expect(capturedUrl).toContain("type=eq.json");

      readConfigSpy.mockRestore();
    });

    test("successfully returns report files", async () => {
      const mockFiles = [
        { id: 100, checkup_report_id: 1, filename: "H002.md", check_id: "H002", type: "md" },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedUrl: string | undefined;
      globalThis.fetch = mock((url: string) => {
        capturedUrl = url;
        return Promise.resolve(
          new Response(JSON.stringify(mockFiles), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_report_files", {
        report_id: 1,
        type: "md",
        check_id: "H002",
      }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed[0].filename).toBe("H002.md");
      expect(capturedUrl).toContain("checkup_report_id=eq.1");
      expect(capturedUrl).toContain("type=eq.md");
      expect(capturedUrl).toContain("check_id=eq.H002");

      readConfigSpy.mockRestore();
    });
  });

  describe("get_report_data tool", () => {
    test("returns error when neither report_id nor check_id is provided", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      const response = await handleToolCall(createRequest("get_report_data", {}));

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("Either report_id or check_id is required");

      readConfigSpy.mockRestore();
    });

    test("works with only check_id (no report_id)", async () => {
      const mockData = [
        {
          id: 100,
          checkup_report_id: 1,
          filename: "H002.md",
          check_id: "H002",
          type: "md",
          data: "# H002\n\nUnused indexes found.",
        },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedUrl: string | undefined;
      globalThis.fetch = mock((url: string) => {
        capturedUrl = url;
        return Promise.resolve(
          new Response(JSON.stringify(mockData), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("get_report_data", {
        check_id: "H002",
      }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed[0].data).toContain("# H002");
      expect(capturedUrl).toContain("check_id=eq.H002");
      expect(capturedUrl).not.toContain("checkup_report_id");
      // Checkup reports are JSON: no type means JSON.
      expect(capturedUrl).toContain("type=eq.json");

      readConfigSpy.mockRestore();
    });

    test("successfully returns report data with content", async () => {
      const mockData = [
        {
          id: 100,
          checkup_report_id: 1,
          filename: "H002.md",
          check_id: "H002",
          type: "md",
          data: "# H002\n\nUnused indexes found.",
        },
      ];

      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify(mockData), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("get_report_data", {
        report_id: 1,
        type: "md",
        check_id: "H002",
      }));

      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed[0].data).toContain("# H002");

      readConfigSpy.mockRestore();
    });

    test("passes filters to API", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedUrl: string | undefined;
      globalThis.fetch = mock((url: string) => {
        capturedUrl = url;
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("get_report_data", {
        report_id: 42,
        type: "json",
        check_id: "F004",
      }));

      expect(capturedUrl).toContain("checkup_report_id=eq.42");
      expect(capturedUrl).toContain("type=eq.json");
      expect(capturedUrl).toContain("check_id=eq.F004");

      readConfigSpy.mockRestore();
    });

    test("fetches JSON when no type is given", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });

      let capturedUrl: string | undefined;
      globalThis.fetch = mock((url: string) => {
        capturedUrl = url;
        return Promise.resolve(
          new Response(JSON.stringify([]), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }) as unknown as typeof fetch;

      await handleToolCall(createRequest("get_report_data", { report_id: 42 }));

      expect(capturedUrl).toContain("type=eq.json");

      readConfigSpy.mockRestore();
    });
  });

  describe("error propagation", () => {
    test("propagates API errors through MCP layer", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: 1,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response('{"message": "Internal Server Error"}', {
            status: 500,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("create_issue", { title: "Test Issue" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("500");

      readConfigSpy.mockRestore();
    });

    test("handles network errors gracefully", async () => {
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: 1,
        defaultProject: null,
        projectName: null,
      });

      globalThis.fetch = mock(() => Promise.reject(new Error("Network error"))) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("create_issue", { title: "Test Issue" })
      );

      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("Network error");

      readConfigSpy.mockRestore();
    });
  });

  describe("attachments parameter & file tools", () => {
    // Real-file approach (rather than fs mocking) — ESM module caching means
    // monkey-patching fs after `import * as fs from "fs"` does not affect the
    // already-resolved binding inside storage.ts. Real tmp files are simpler
    // and match how the existing storage tests work.
    const fs = require("fs") as typeof import("fs");
    const path = require("path") as typeof import("path");
    const os = require("os") as typeof import("os");

    const createdDirs: string[] = [];
    let prevAllowedDirs: string | undefined;
    let savedAllowedDirs = false;

    function mockTinyFile(name: string, body = "FAKE"): string {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pgai-mcp-attach-"));
      createdDirs.push(dir);
      if (!savedAllowedDirs) {
        prevAllowedDirs = process.env.PGAI_MCP_ALLOWED_DIRS;
        savedAllowedDirs = true;
      }
      const existing = process.env.PGAI_MCP_ALLOWED_DIRS;
      process.env.PGAI_MCP_ALLOWED_DIRS = existing ? `${existing}${path.delimiter}${dir}` : dir;
      const p = path.join(dir, name);
      fs.writeFileSync(p, body);
      return p;
    }

    afterEach(() => {
      if (savedAllowedDirs) {
        if (prevAllowedDirs === undefined) delete process.env.PGAI_MCP_ALLOWED_DIRS;
        else process.env.PGAI_MCP_ALLOWED_DIRS = prevAllowedDirs;
        savedAllowedDirs = false;
      }
      while (createdDirs.length > 0) {
        const d = createdDirs.pop();
        if (d) fs.rmSync(d, { recursive: true, force: true });
      }
    });

    function configWithKey() {
      return spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: 1,
        defaultProject: null,
        projectName: null,
      });
    }

    test("upload_file tool returns url + ready-to-paste markdown link", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("shot.png");

      globalThis.fetch = mock((_url: string, _init?: RequestInit) =>
        Promise.resolve(
          new Response(
            JSON.stringify({
              success: true,
              url: "/files/9/abc.png",
              metadata: { originalName: "shot.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r1",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          )
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("upload_file", { path: fakePath }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );

      expect(response.isError).toBeFalsy();
      const obj = JSON.parse(getResponseText(response));
      expect(obj.success).toBe(true);
      expect(obj.url).toBe("/files/9/abc.png");
      // Image extension renders inline.
      expect(obj.markdown).toBe("![shot.png](https://storage.example.com/files/9/abc.png)");

      cfgSpy.mockRestore();
    });

    test("upload_file requires path", async () => {
      const cfgSpy = configWithKey();
      const r = await handleToolCall(createRequest("upload_file", {}));
      expect(r.isError).toBe(true);
      expect(getResponseText(r)).toBe("path is required");
      cfgSpy.mockRestore();
    });

    test("download_file tool requires url", async () => {
      const cfgSpy = configWithKey();
      const r = await handleToolCall(createRequest("download_file", {}));
      expect(r.isError).toBe(true);
      expect(getResponseText(r)).toBe("url is required");
      cfgSpy.mockRestore();
    });

    test("post_issue_comment with attachments uploads and appends link", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("debug.png");

      const calls: Array<{ url: string; method?: string; bodyJson?: unknown }> = [];
      globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
        const u = String(url);
        calls.push({
          url: u,
          method: init?.method,
          bodyJson: typeof init?.body === "string" ? JSON.parse(init.body as string) : undefined,
        });
        if (u.endsWith("/upload")) {
          return new Response(
            JSON.stringify({
              success: true,
              url: "/files/9/dbg.png",
              metadata: { originalName: "debug.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r1",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/rpc/issue_comment_create")) {
          return new Response(
            JSON.stringify({
              id: "c1",
              issue_id: "i1",
              author_id: 1,
              parent_comment_id: null,
              content: "ignored",
              created_at: "",
              updated_at: "",
              data: null,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response("nope", { status: 404 });
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("post_issue_comment", {
          issue_id: "11111111-1111-1111-1111-111111111111",
          content: "see screenshot",
          attachments: [fakePath],
        }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );

      expect(response.isError).toBeFalsy();

      // Upload happened first, then comment-create with augmented content.
      expect(calls[0].url).toContain("/upload");
      const commentCall = calls.find((c) => c.url.endsWith("/rpc/issue_comment_create"));
      expect(commentCall).toBeTruthy();
      const body = commentCall!.bodyJson as { content: string };
      expect(body.content).toBe("see screenshot\n\n![debug.png](https://storage.example.com/files/9/dbg.png)");

      cfgSpy.mockRestore();
    });

    test("post_issue_comment with only attachments (no content) is allowed", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("only.png");

      const commentBodies: Array<{ content: string }> = [];
      globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
        const u = String(url);
        if (u.endsWith("/upload")) {
          return new Response(
            JSON.stringify({
              success: true,
              url: "/files/9/only.png",
              metadata: { originalName: "only.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/rpc/issue_comment_create")) {
          commentBodies.push(JSON.parse(String(init?.body)));
          return new Response(
            JSON.stringify({ id: "c1", issue_id: "i1", author_id: 1, parent_comment_id: null, content: "", created_at: "", updated_at: "", data: null }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response("nope", { status: 404 });
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("post_issue_comment", {
          issue_id: "11111111-1111-1111-1111-111111111111",
          content: "",
          attachments: [fakePath],
        }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );

      expect(response.isError).toBeFalsy();
      expect(commentBodies[0].content).toBe("![only.png](https://storage.example.com/files/9/only.png)");

      cfgSpy.mockRestore();
    });

    test("post_issue_comment with no content and no attachments is rejected", async () => {
      const cfgSpy = configWithKey();
      const r = await handleToolCall(
        createRequest("post_issue_comment", {
          issue_id: "11111111-1111-1111-1111-111111111111",
          content: "",
        })
      );
      expect(r.isError).toBe(true);
      expect(getResponseText(r)).toBe("content or attachments is required");
      cfgSpy.mockRestore();
    });

    test("update_issue with attachments and no description fetches existing then appends", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("evidence.png");

      const calls: Array<{ url: string; method?: string; body?: unknown }> = [];
      globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
        const u = String(url);
        calls.push({
          url: u,
          method: init?.method,
          body: typeof init?.body === "string" ? JSON.parse(init.body as string) : undefined,
        });
        if (u.includes("/issues?") && (init?.method ?? "GET") === "GET") {
          return new Response(
            JSON.stringify([
              { id: "i1", title: "T", description: "Existing description", status: 0, created_at: "", action_items: [] },
            ]),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/upload")) {
          return new Response(
            JSON.stringify({
              success: true,
              url: "/files/9/ev.png",
              metadata: { originalName: "evidence.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/rpc/issue_update")) {
          return new Response(
            JSON.stringify({ id: "i1", title: "T", description: "ignored", status: 0, updated_at: "" }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response("nope", { status: 404 });
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue", {
          issue_id: "i1",
          attachments: [fakePath],
        }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );

      expect(response.isError).toBeFalsy();
      const updateCall = calls.find((c) => c.url.endsWith("/rpc/issue_update"));
      expect(updateCall).toBeTruthy();
      // Order: GET issues -> POST upload -> POST update.
      const fetchIdx = calls.findIndex((c) => c.url.includes("/issues?"));
      const uploadIdx = calls.findIndex((c) => c.url.endsWith("/upload"));
      const updateIdx = calls.findIndex((c) => c.url.endsWith("/rpc/issue_update"));
      expect(fetchIdx).toBeGreaterThanOrEqual(0);
      expect(uploadIdx).toBeGreaterThan(fetchIdx);
      expect(updateIdx).toBeGreaterThan(uploadIdx);

      const body = updateCall!.body as { p_description: string };
      expect(body.p_description).toBe(
        "Existing description\n\n![evidence.png](https://storage.example.com/files/9/ev.png)"
      );

      cfgSpy.mockRestore();
    });

    test("update_issue with only attachments is treated as a valid update", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("ok.png");

      globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
        const u = String(url);
        if (u.includes("/issues?")) {
          return new Response(JSON.stringify([{ id: "i1", title: "T", description: "old", status: 0 }]), {
            status: 200, headers: { "Content-Type": "application/json" },
          });
        }
        if (u.endsWith("/upload")) {
          return new Response(
            JSON.stringify({
              success: true, url: "/files/9/ok.png",
              metadata: { originalName: "ok.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/rpc/issue_update")) {
          return new Response(JSON.stringify({ id: "i1", title: "T", description: "ignored", status: 0, updated_at: "" }), {
            status: 200, headers: { "Content-Type": "application/json" },
          });
        }
        return new Response("nope", { status: 404 });
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue", { issue_id: "i1", attachments: [fakePath] }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(response.isError).toBeFalsy();
      cfgSpy.mockRestore();
    });

    test("update_issue with no fields including no attachments is rejected", async () => {
      const cfgSpy = configWithKey();
      const r = await handleToolCall(createRequest("update_issue", { issue_id: "i1" }));
      expect(r.isError).toBe(true);
      expect(getResponseText(r)).toContain("At least one field to update is required");
      // The error message now mentions attachments as a valid update field.
      expect(getResponseText(r)).toContain("attachments");
      cfgSpy.mockRestore();
    });

    test("create_issue with attachments appends link to provided description", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("design.png");

      const createBodies: Array<{ description?: string }> = [];
      globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
        const u = String(url);
        if (u.endsWith("/upload")) {
          return new Response(
            JSON.stringify({
              success: true, url: "/files/9/dz.png",
              metadata: { originalName: "design.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/rpc/issue_create")) {
          createBodies.push(JSON.parse(String(init?.body)));
          return new Response(
            JSON.stringify({ id: "i1", title: "T", description: "ignored", created_at: "", status: 0 }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response("nope", { status: 404 });
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("create_issue", {
          title: "Dx",
          description: "see design",
          attachments: [fakePath],
        }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(response.isError).toBeFalsy();
      expect(createBodies[0].description).toBe(
        "see design\n\n![design.png](https://storage.example.com/files/9/dz.png)"
      );
      cfgSpy.mockRestore();
    });

    test("update_issue_comment with attachments appends to content", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("after.png");

      const bodies: Array<{ p_content?: string }> = [];
      globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
        const u = String(url);
        if (u.endsWith("/upload")) {
          return new Response(
            JSON.stringify({
              success: true, url: "/files/9/aft.png",
              metadata: { originalName: "after.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/rpc/issue_comment_update")) {
          bodies.push(JSON.parse(String(init?.body)));
          return new Response(JSON.stringify({ id: "c1", issue_id: "i1", content: "ignored", updated_at: "" }), {
            status: 200, headers: { "Content-Type": "application/json" },
          });
        }
        return new Response("nope", { status: 404 });
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue_comment", { comment_id: "c1", content: "now updated", attachments: [fakePath] }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(response.isError).toBeFalsy();
      expect(bodies[0].p_content).toBe("now updated\n\n![after.png](https://storage.example.com/files/9/aft.png)");
      cfgSpy.mockRestore();
    });

    test("update_issue_comment with attachments-only (no content) sends just the markdown link", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("only.png");

      const bodies: Array<{ p_content?: string }> = [];
      globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
        const u = String(url);
        if (u.endsWith("/upload")) {
          return new Response(
            JSON.stringify({
              success: true, url: "/files/9/only.png",
              metadata: { originalName: "only.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/rpc/issue_comment_update")) {
          bodies.push(JSON.parse(String(init?.body)));
          return new Response(JSON.stringify({ id: "c1", issue_id: "i1", content: "ignored", updated_at: "" }), {
            status: 200, headers: { "Content-Type": "application/json" },
          });
        }
        return new Response("nope", { status: 404 });
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("update_issue_comment", { comment_id: "c1", attachments: [fakePath] }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(response.isError).toBeFalsy();
      expect(bodies).toHaveLength(1);
      expect(bodies[0].p_content).toBe("![only.png](https://storage.example.com/files/9/only.png)");
      cfgSpy.mockRestore();
    });

    test("update_issue_comment without content and without attachments is rejected", async () => {
      const cfgSpy = configWithKey();
      const fetchSpy = mock(() => {
        throw new Error("should not be called");
      });
      globalThis.fetch = fetchSpy as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("update_issue_comment", { comment_id: "c1" }));
      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toBe("content or attachments is required");
      expect(fetchSpy).not.toHaveBeenCalled();
      cfgSpy.mockRestore();
    });

    test("create_issue with attachments and no description sets description to just the link", async () => {
      const cfgSpy = configWithKey();
      const fakePath = mockTinyFile("plan.png");

      const createBodies: Array<{ description?: string }> = [];
      globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
        const u = String(url);
        if (u.endsWith("/upload")) {
          return new Response(
            JSON.stringify({
              success: true, url: "/files/9/plan.png",
              metadata: { originalName: "plan.png", size: 4, mimeType: "image/png", uploadedAt: "", duration: 0 },
              requestId: "r",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        if (u.endsWith("/rpc/issue_create")) {
          createBodies.push(JSON.parse(String(init?.body)));
          return new Response(
            JSON.stringify({ id: "i1", title: "T", description: "ignored", created_at: "", status: 0 }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response("nope", { status: 404 });
      }) as unknown as typeof fetch;

      const response = await handleToolCall(
        createRequest("create_issue", { title: "Dx", attachments: [fakePath] }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(response.isError).toBeFalsy();
      expect(createBodies[0].description).toBe("![plan.png](https://storage.example.com/files/9/plan.png)");
      cfgSpy.mockRestore();
    });

    test("HIGH #4: upload_file and all attachment upload tools reject paths outside authorized workspace and escaping symlinks", async () => {
      const cfgSpy = configWithKey();
      const outsideDir = fs.mkdtempSync(path.join(os.tmpdir(), "pgai-outside-"));
      const workspaceDir = fs.mkdtempSync(path.join(os.tmpdir(), "pgai-ws-"));
      createdDirs.push(outsideDir, workspaceDir);
      const outsideFile = path.join(outsideDir, "secret.txt");
      fs.writeFileSync(outsideFile, "TOP_SECRET");
      const escapingLink = path.join(workspaceDir, "escape.txt");
      fs.symlinkSync(outsideFile, escapingLink);

      // Authorize only workspaceDir (never outsideDir).
      process.env.PGAI_MCP_ALLOWED_DIRS = workspaceDir;

      const fetchSpy = mock(() => {
        throw new Error("network must not be reached for unauthorized path");
      });
      globalThis.fetch = fetchSpy as unknown as typeof fetch;

      const cases = [
        createRequest("upload_file", { path: outsideFile }),
        createRequest("upload_file", { path: escapingLink }),
        createRequest("post_issue_comment", { issue_id: "11111111-1111-1111-1111-111111111111", attachments: [outsideFile] }),
        createRequest("post_issue_comment", { issue_id: "11111111-1111-1111-1111-111111111111", attachments: [escapingLink] }),
        createRequest("create_issue", { title: "T", attachments: [outsideFile] }),
        createRequest("create_issue", { title: "T", attachments: [escapingLink] }),
        createRequest("update_issue", { issue_id: "i1", description: "d", attachments: [outsideFile] }),
        createRequest("update_issue", { issue_id: "i1", description: "d", attachments: [escapingLink] }),
        createRequest("update_issue_comment", { comment_id: "c1", attachments: [outsideFile] }),
        createRequest("update_issue_comment", { comment_id: "c1", attachments: [escapingLink] }),
      ];

      for (const req of cases) {
        const res = await handleToolCall(req, { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" });
        expect(res.isError).toBe(true);
        expect(getResponseText(res)).toMatch(/Access denied|outside authorized workspace/i);
      }
      expect(fetchSpy).not.toHaveBeenCalled();
      cfgSpy.mockRestore();
    });

    test("HIGH #3: download_file enforces workspace roots, rejects symlinks, and uses exclusive create unless overwrite=true", async () => {
      const cfgSpy = configWithKey();
      const workspaceDir = fs.mkdtempSync(path.join(os.tmpdir(), "pgai-dl-ws-"));
      const outsideDir = fs.mkdtempSync(path.join(os.tmpdir(), "pgai-dl-out-"));
      createdDirs.push(workspaceDir, outsideDir);
      process.env.PGAI_MCP_ALLOWED_DIRS = workspaceDir;

      globalThis.fetch = mock(() =>
        Promise.resolve(new Response("PAYLOAD_V1", { status: 200, headers: { "Content-Type": "text/plain" } }))
      ) as unknown as typeof fetch;

      // 1. Reject output path outside authorized workspace roots
      const badRoot = await handleToolCall(
        createRequest("download_file", { url: "/files/1/a.txt", output_path: path.join(outsideDir, "a.txt") }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(badRoot.isError).toBe(true);
      expect(getResponseText(badRoot)).toMatch(/Access denied|outside authorized workspace/i);

      // 2. Reject symlink destination (even dangling symlink inside workspace)
      const symTarget = path.join(workspaceDir, "link.txt");
      fs.symlinkSync(path.join(outsideDir, "pwned.txt"), symTarget);
      const badSym = await handleToolCall(
        createRequest("download_file", { url: "/files/1/a.txt", output_path: symTarget }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(badSym.isError).toBe(true);
      expect(getResponseText(badSym)).toMatch(/Refusing symlink/i);
      expect(fs.existsSync(path.join(outsideDir, "pwned.txt"))).toBe(false);

      // 3. First write inside workspace succeeds
      const okDest = path.join(workspaceDir, "ok.txt");
      const first = await handleToolCall(
        createRequest("download_file", { url: "/files/1/a.txt", output_path: okDest }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(first.isError).toBeFalsy();
      expect(fs.readFileSync(okDest, "utf8")).toBe("PAYLOAD_V1");

      // 4. Second write to same path without overwrite=true is rejected (exclusive create)
      globalThis.fetch = mock(() =>
        Promise.resolve(new Response("PAYLOAD_V2", { status: 200, headers: { "Content-Type": "text/plain" } }))
      ) as unknown as typeof fetch;
      const blockedOverwrite = await handleToolCall(
        createRequest("download_file", { url: "/files/1/a.txt", output_path: okDest }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(blockedOverwrite.isError).toBe(true);
      expect(getResponseText(blockedOverwrite)).toMatch(/already exists/i);
      expect(fs.readFileSync(okDest, "utf8")).toBe("PAYLOAD_V1");

      // 5. Explicit overwrite=true replaces existing regular file
      const allowedOverwrite = await handleToolCall(
        createRequest("download_file", { url: "/files/1/a.txt", output_path: okDest, overwrite: true }),
        { apiBaseUrl: "https://api.example.com", storageBaseUrl: "https://storage.example.com" }
      );
      expect(allowedOverwrite.isError).toBeFalsy();
      expect(fs.readFileSync(okDest, "utf8")).toBe("PAYLOAD_V2");

      cfgSpy.mockRestore();
    });
  });
  describe("status label (postgresai #367)", () => {
    const cfgReturn = {
      apiKey: "test-key",
      baseUrl: null,
      storageBaseUrl: null,
      orgId: 1,
      defaultProject: null,
      projectName: null,
    };

    test("list_issues renders status as open/closed", async () => {
      const mockIssues = [
        { id: "issue-1", title: "Open one", status: 0, created_at: "2026-01-01", is_hidden: false },
        { id: "issue-2", title: "Closed one", status: 1, created_at: "2026-01-02", is_hidden: false },
      ];
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfgReturn);
      globalThis.fetch = mock(() =>
        Promise.resolve(
          new Response(JSON.stringify({ items: mockIssues, total: mockIssues.length }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
      ) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("list_issues"));
      expect(response.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(response));
      expect(parsed.map((r: { status: unknown }) => r.status)).toEqual(["open", "closed"]);
      readConfigSpy.mockRestore();
    });

    test("view_issue renders status as open/closed", async () => {
      const mockIssue = { id: "issue-1", title: "Closed one", status: 1, is_hidden: false };
      const readConfigSpy = spyOn(config, "readConfig").mockReturnValue(cfgReturn);
      let callCount = 0;
      globalThis.fetch = mock(() => {
        callCount++;
        const payload = callCount === 1 ? mockIssue : [];
        return Promise.resolve(new Response(JSON.stringify(payload), { status: 200, headers: { "Content-Type": "application/json" } }));
      }) as unknown as typeof fetch;

      const response = await handleToolCall(createRequest("view_issue", { issue_id: "issue-1" }));
      expect(response.isError).toBeUndefined();
      expect(JSON.parse(getResponseText(response)).issue.status).toBe("closed");
      readConfigSpy.mockRestore();
    });
  });


  describe("list_issues for agents that watch issues (postgresai #543)", () => {
    const cfg = () =>
      spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });
    const capture = (rows: unknown[] = [], total: number | null = null) => {
      const calls: { url: string; method: string; headers: Record<string, string>; body: Record<string, unknown> | null }[] = [];
      globalThis.fetch = mock((url: string, options: RequestInit) => {
        const method = options.method ?? "GET";
        const body = options.body ? JSON.parse(String(options.body)) : null;
        calls.push({ url, method, headers: options.headers as Record<string, string>, body });
        const payload = url.endsWith("/rpc/issues_list") ? { items: rows, total } : rows;
        return Promise.resolve(
          new Response(JSON.stringify(payload), { status: 200, headers: { "Content-Type": "application/json" } })
        );
      }) as unknown as typeof fetch;
      return calls;
    };

    test("priority, updated_after and sort go to the server; rows carry priority and label names", async () => {
      const spy = cfg();
      const calls = capture([
        { id: "i1", title: "T", status: 0, created_at: "c", updated_at: "u", project_id: 3, comment_count: 1,
          labels: [{ id: "l", name: "p1", color: "#f00" }], is_hidden: false },
      ]);
      const response = await handleToolCall(
        createRequest("list_issues", { priority: ["P1", "P2"], updated_after: "2026-11-01", sort: "updated" })
      );
      expect(response.isError).toBeUndefined();
      expect(calls[0].url).toMatch(/\/rpc\/issues_list$/);
      expect(calls[0].method).toBe("POST");
      expect(calls[0].body).toMatchObject({
        p_priorities: ["P1", "P2"],
        p_updated_after: "2026-11-01T00:00:00Z",
        p_sort: "updated",
      });
      expect(JSON.parse(getResponseText(response))[0]).toMatchObject({ priority: "P1", labels: ["p1"], updated_at: "u" });
      spy.mockRestore();
    });

    test("a bad filter is an error that names the MCP argument, and sends nothing", async () => {
      const spy = cfg();
      const calls = capture();
      for (const [args, msg] of [
        [{ priority: "P4" }, "priority must be P1, P2 or P3, not 'P4'"],
        [{ priority: ["P1", "urgent"] }, "priority must be P1, P2 or P3, not 'URGENT'"],
        [{ sort: "created" }, "sort must be id or updated, not 'created'"],
        [{ updated_after: "last week" }, "updated_after must be an ISO date or time"],
      ] as const) {
        const response = await handleToolCall(createRequest("list_issues", args));
        expect(response.isError).toBe(true);
        expect(getResponseText(response)).toContain(msg);
      }
      expect(calls).toHaveLength(0);
      spy.mockRestore();
    });

    test("limit and offset are kept in the range the API takes (1..500, offset >= 0)", async () => {
      const spy = cfg();
      const calls = capture();
      await handleToolCall(createRequest("list_issues", { limit: 1000, offset: -5 }));
      await handleToolCall(createRequest("list_issues", { limit: 0.5 }));
      // Not a number: the default, not a null p_limit (which the API refuses).
      await handleToolCall(createRequest("list_issues", { limit: "many", offset: "x" }));
      expect(calls.map((c) => [c.body?.p_limit, c.body?.p_offset])).toEqual([[500, 0], [1, 0], [50, 0]]);
      spy.mockRestore();
    });

    test("the page summary names the filters", async () => {
      const spy = cfg();
      capture([], 0);
      const response = await handleToolCall(createRequest("list_issues", { priority: "P1", updated_after: "2026-11-01" }));
      expect(response.content[1].text).toBe("No P1 issues updated after 2026-11-01T00:00:00Z.");
      spy.mockRestore();
    });

    test("org (alias) is sent as x-pgai-org, for list_issues and view_issue", async () => {
      const spy = cfg();
      const calls = capture([{ id: "i1", title: "T", status: 0, created_at: "c" }]);
      await handleToolCall(createRequest("list_issues", { org: "demo-org" }));
      expect(calls[0].headers["x-pgai-org"]).toBe("demo-org");
      expect(calls[0].body?.p_org_id).toBeNull();
      const view = await handleToolCall(createRequest("view_issue", { issue_id: "i1", org: "demo-org" }));
      expect(view.isError).toBeUndefined();
      expect(calls.length).toBeGreaterThan(1);
      expect(calls.slice(1).every((c) => c.headers["x-pgai-org"] === "demo-org")).toBe(true);
      spy.mockRestore();
    });

    test("org and org_id together are refused before any request", async () => {
      const spy = cfg();
      const calls = capture();
      const response = await handleToolCall(createRequest("list_issues", { org: "demo-org", org_id: 5 }));
      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("either org or org_id");
      expect(calls).toHaveLength(0);
      spy.mockRestore();
    });

    test("global token: org alone is enough for list_issues (no org_id)", async () => {
      const spy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "pai_global_test",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: null,
        defaultProject: null,
        projectName: null,
      });
      const calls = capture();
      const response = await handleToolCall(createRequest("list_issues", { org: "demo-org" }));
      expect(response.isError).toBeUndefined();
      expect(calls[0].headers["x-pgai-org"]).toBe("demo-org");
      expect(calls[0].headers["x-pgai-org-id"]).toBeUndefined();
      spy.mockRestore();
    });

    test("a non-ASCII org alias is refused with MCP wording, before any request", async () => {
      const spy = cfg();
      const calls = capture();
      const response = await handleToolCall(createRequest("list_issues", { org: "dеmo" })); // Cyrillic е
      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("org contains characters that cannot be sent in a header");
      expect(getResponseText(response)).toContain("org_id");
      expect(getResponseText(response)).not.toContain("--org");
      expect(calls).toHaveLength(0);
      spy.mockRestore();
    });

    test("other tools ignore org as before: create_issue with a per-org token uses the stored org", async () => {
      const spy = spyOn(config, "readConfig").mockReturnValue({
        apiKey: "test-key",
        baseUrl: null,
        storageBaseUrl: null,
        orgId: 42,
        defaultProject: null,
        projectName: null,
      });
      const calls: { headers: Record<string, string>; body?: string }[] = [];
      globalThis.fetch = mock((url: string, options?: RequestInit) => {
        calls.push({ headers: options?.headers as Record<string, string>, body: options?.body as string });
        return Promise.resolve(
          new Response(JSON.stringify({ id: "new-issue" }), { status: 200, headers: { "Content-Type": "application/json" } })
        );
      }) as unknown as typeof fetch;
      const response = await handleToolCall(createRequest("create_issue", { title: "T", org: "demo-org" }));
      expect(response.isError).toBeFalsy();
      expect(JSON.parse(calls[0].body!).org_id).toBe(42);
      expect(calls[0].headers["x-pgai-org"]).toBeUndefined();
      spy.mockRestore();
    });

    test("list_issues never records a view (seen by)", async () => {
      const spy = cfg();
      const calls = capture([{ id: "i1", title: "T", status: 0, created_at: "c" }]);
      await handleToolCall(createRequest("list_issues", {}));
      expect(calls[0].url).toMatch(/\/rpc\/issues_list$/);
      expect(calls.some((c) => c.url.includes("issue_view_record"))).toBe(false);
      spy.mockRestore();
    });
  });

});

describe("mon_sql", () => {
  let configSpy: ReturnType<typeof spyOn>;
  const calls: { url: string; headers: Record<string, string>; body: any }[] = [];
  beforeEach(() => {
    calls.length = 0;
    delete process.env.PGAI_API_KEY;
    configSpy = spyOn(config, "readConfig").mockReturnValue({ apiKey: "per-org-key", baseUrl: null, storageBaseUrl: null, orgId: 7, defaultProject: null, projectName: null });
    globalThis.fetch = mock(async (url: any, opts: any) => {
      calls.push({ url: String(url), headers: opts.headers, body: JSON.parse(opts.body) });
      if (String(url).endsWith("projects_list")) return Response.json([{ project_id: 12, name: "app", alias: "app", monitoring_instance_ids: ["instance-1"] }]);
      if (String(url).endsWith("instance_query_enqueue")) return Response.json({ job_id: "job-1", first_answer_estimate_s: 1 });
      return new Response('{"status":"done","outcome":"ok","result":{"columns":["queryid"],"rows":[[9223372036854775807],[42]],"row_count":2,"truncated":false},"error":null,"failure_class":null}');
    }) as any;
  });
  afterEach(() => { configSpy.mockRestore(); globalThis.fetch = originalFetch; process.env = { ...originalEnv }; });

  test("project discovery, enqueue and polling preserve SQL and 64-bit IDs", async () => {
    const query = "select queryid from query_text_names where query = 'a\\nb'";
    const res = await handleToolCall(createRequest("mon_sql", { query, project: "app" }));
    expect(res.isError).not.toBe(true);
    expect(getResponseText(res)).toContain("9223372036854775807");
    expect(calls.map(c => c.url.split('/').pop())).toEqual(["projects_list", "instance_query_enqueue", "instance_query_result"]);
    expect(calls[0]!.body.org_id).toBe(7);
    expect(calls[1]!.body).toEqual({ p_instance_id: "instance-1", p_kind: "sql", p_query: query });
  });
  test("global token org selection reaches every remote request", async () => {
    const res = await handleToolCall(createRequest("mon_sql", { query: "select 1", project: "app", org_id: 23 }), { apiKey: "pai_global_test" });
    expect(res.isError).not.toBe(true);
    expect(calls).toHaveLength(3);
    for (const call of calls) expect(call.headers['x-pgai-org-id']).toBe('23');
  });
  test("global token requires explicit org before sending anything", async () => {
    const res = await handleToolCall(createRequest("mon_sql", { query: "select 1", instance_id: "i" }), { apiKey: "pai_global_test" });
    expect(res.isError).toBe(true); expect(getResponseText(res)).toContain("org_id is required"); expect(calls).toHaveLength(0);
  });
  test.each([
    {}, { query: "" }, { query: 42, instance_id: "i" }, { query: "select 1" },
    { query: "select 1", project: "app", instance_id: "i" },
    { query: "select 1", instance_id: "i", limit: 0 },
    { query: "select 1", instance_id: "i", timeout_seconds: "2" },
    { query: "select 1", instance_id: "i", timeout_seconds: 0.5 },
    { query: "select 1", instance_id: "i", timeout_seconds: 1801 },
    { query: "select 1", instance_id: "i", timeout_seconds: Number.MAX_SAFE_INTEGER },
  ])("rejects invalid input before any RPC: %j", async args => {
    expect((await handleToolCall(createRequest("mon_sql", args))).isError).toBe(true); expect(calls).toHaveLength(0);
  });
  test("optional result limit preserves total and marks truncation", async () => {
    const res = await handleToolCall(createRequest("mon_sql", { query: "select 1", instance_id: "i", limit: 1 }));
    expect(res.isError).not.toBe(true);
    const payload = JSON.parse(getResponseText(res));expect(payload.rows).toHaveLength(1);expect(payload.row_count).toBe(2);expect(payload.truncated).toBe(true);
  });
  test("null optionals are absent; successful results are compact lossless JSON", async () => {
    const res = await handleToolCall(createRequest("mon_sql", { query: "select 1", project: "app", instance_id: null, limit: null, timeout_seconds: null }));
    expect(res.isError).not.toBe(true);
    expect(getResponseText(res)).not.toContain("\n");
    expect(getResponseText(res)).toContain("9223372036854775807");
  });
  test("malformed remote results get an actionable error, not a TypeError", async () => {
    globalThis.fetch = mock(async (url: any) => String(url).endsWith("instance_query_enqueue")
      ? Response.json({ job_id: "bad-result" })
      : Response.json({ status: "done", outcome: "ok", result: { columns: [], rows: null } })) as any;
    const res = await handleToolCall(createRequest("mon_sql", { query: "select 1", instance_id: "i", limit: 1 }));
    expect(res.isError).toBe(true);expect(getResponseText(res)).toContain("expected columns and rows arrays");expect(getResponseText(res)).not.toContain("was queued");
  });
  test("oversized non-JSON HTTP errors are redacted and bounded", async () => {
    globalThis.fetch = mock(async () => new Response('password=supersecret ' + 'x'.repeat(200000), {status: 502})) as any;
    const res = await handleToolCall(createRequest("mon_sql", { query: "select 1", instance_id: "i" }));
    expect(res.isError).toBe(true);expect(getResponseText(res).length).toBeLessThanOrEqual(500);expect(getResponseText(res)).not.toContain("supersecret");
  });
  test("unknown_kind explains v3 to v4 upgrade and retains job id", async () => {
    globalThis.fetch = mock(async (url: any) => String(url).endsWith("instance_query_enqueue")
      ? Response.json({ job_id: "upgrade-job" })
      : Response.json({ status: "failed", outcome: "error", result: null, failure_class: "unknown_kind", error: "unsupported sql" })) as any;
    const res = await handleToolCall(createRequest("mon_sql", { query: "select 1", instance_id: "i" }));
    expect(res.isError).toBe(true);expect(getResponseText(res)).toContain("v3 VictoriaMetrics");expect(getResponseText(res)).toContain("v4");expect(getResponseText(res)).not.toContain("was queued");
  });
  test("queued timeout is actionable and does not enqueue again", async () => {
    let enqueued = 0;
    globalThis.fetch = mock(async (url: any) => {
      if (String(url).endsWith("instance_query_enqueue")) { enqueued++; return Response.json({ job_id: "slow-job" }); }
      return Response.json({ status: "queued", outcome: null, result: null });
    }) as any;
    const res = await handleToolCall(createRequest("mon_sql", { query: "select 1", instance_id: "i", timeout_seconds: 1 }));
    expect(res.isError).toBe(true);expect(getResponseText(res)).toContain("slow-job");expect(getResponseText(res)).toContain("instance-jobs");expect(enqueued).toBe(1);
  });
});

describe("mon_dashboard", () => {
  let configSpy: ReturnType<typeof spyOn>;
  const calls: { rpc: string; headers: Record<string, string>; body: any }[] = [];
  const INST = "01a251ed-1423-7946-a3f0-4eb0e76b44d1";
  const URL_WITH_ORG = `https://console.postgres.ai/acme/monitoring/instances/${INST}/dashboards/node-overview?from=1733610000000&to=1733620800000&var-db_name=app&panel=14`;

  beforeEach(() => {
    calls.length = 0;
    delete process.env.PGAI_API_KEY;
    configSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: "per-org-key",
      baseUrl: null,
      storageBaseUrl: null,
      orgId: 7,
      defaultProject: null,
      projectName: null,
    });
    globalThis.fetch = mock(async (url: any, opts: any) => {
      const rpc = String(url).split("/rpc/")[1] ?? "";
      calls.push({ rpc, headers: opts.headers, body: JSON.parse(opts.body) });
      if (rpc === "monitoring_dashboard_get") {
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
      if (rpc === "monitoring_dashboard_enqueue") {
        return Response.json({
          job_id: null,
          kind: null,
          keys: [],
          cached: {
            "p14.A": {
              outcome: "ok",
              columns: ["__series", "__t", "__v"],
              rows: [["active", [1733610000000, 1733613600000], [2, 9]]],
            },
          },
        });
      }
      if (rpc === "monitoring_dashboard_sql") {
        return Response.json({
          uid: "node-overview",
          version: "4.0.0",
          sql: { "p14.A": "SELECT 1" },
        });
      }
      return new Response("not found", { status: 404 });
    }) as any;
  });

  afterEach(() => {
    configSpy.mockRestore();
    globalThis.fetch = originalFetch;
    process.env = { ...originalEnv };
  });

  test("rejects invalid URL with no fetch", async () => {
    const res = await handleToolCall(createRequest("mon_dashboard", { url: "https://console.postgres.ai/acme/issues/123" }));
    expect(res.isError).toBe(true);
    expect(getResponseText(res)).toContain("valid PostgresAI Console monitoring dashboard URL");
    expect(calls).toHaveLength(0);
  });

  test("URL org sends x-pgai-org header under a global token without org_id", async () => {
    const res = await handleToolCall(createRequest("mon_dashboard", { url: URL_WITH_ORG }), { apiKey: "pai_global_test" });
    expect(res.isError).not.toBe(true);
    expect(calls.length).toBeGreaterThanOrEqual(2);
    for (const c of calls) {
      expect(c.headers["x-pgai-org"]).toBe("acme");
      expect(c.headers["x-pgai-org-id"]).toBeUndefined();
      expect(c.headers["x-pgai-include-hidden"]).toBe("true");
    }
    expect(getResponseText(res)).toContain("Org: `acme`");
  });

  test("explicit org_id beats URL org and labels output with explicit org", async () => {
    const res = await handleToolCall(
      createRequest("mon_dashboard", { url: URL_WITH_ORG, org_id: 42 }),
      { apiKey: "pai_global_test" },
    );
    expect(res.isError).not.toBe(true);
    expect(calls.length).toBeGreaterThanOrEqual(2);
    for (const c of calls) {
      expect(c.headers["x-pgai-org-id"]).toBe("42");
      expect(c.headers["x-pgai-org"]).toBeUndefined();
    }
    const text = getResponseText(res);
    expect(text).toContain("Org: `42`");
    expect(text).not.toContain("Org: `acme`");
  });

  test("global token without url and without org_id fails before any RPC", async () => {
    const res = await handleToolCall(
      createRequest("mon_dashboard", { instance_id: INST }),
      { apiKey: "pai_global_test" },
    );
    expect(res.isError).toBe(true);
    expect(getResponseText(res)).toContain("org_id is required");
    expect(calls).toHaveLength(0);
  });

  test.each([
    { project: "app", instance_id: INST },
    { instance_id: INST, panel: -1 },
    { instance_id: INST, panel: 1.5 },
    { instance_id: INST, timeout_seconds: 0 },
    { instance_id: INST, timeout_seconds: 1801 },
    { instance_id: INST, timeout_seconds: "10" },
    {},
  ])("rejects invalid arguments before any fetch: %j", async (args) => {
    const res = await handleToolCall(createRequest("mon_dashboard", args));
    expect(res.isError).toBe(true);
    expect(calls).toHaveLength(0);
  });

  test("ignores null optional arguments", async () => {
    const res = await handleToolCall(
      createRequest("mon_dashboard", {
        url: URL_WITH_ORG,
        org_id: null,
        project: null,
        instance_id: null,
        uid: null,
        panel: null,
        from: null,
        to: null,
        vars: null,
        include_sql: null,
        raw: null,
        format: null,
        timeout_seconds: null,
      }),
    );
    expect(res.isError).not.toBe(true);
    expect(getResponseText(res)).toContain("## Panel 14: Sessions");
  });

  test("vars replaces URL var in p_vars", async () => {
    const res = await handleToolCall(
      createRequest("mon_dashboard", {
        url: URL_WITH_ORG,
        vars: { db_name: "billing" },
      }),
    );
    expect(res.isError).not.toBe(true);
    const enq = calls.find((c) => c.rpc === "monitoring_dashboard_enqueue");
    expect(enq?.body.p_vars.db_name).toBe("billing");
  });

  test("PGAI_ORG env overrides URL org under a global token and sends x-pgai-org", async () => {
    const globalToken = `${config.GLOBAL_TOKEN_PREFIX}${"a".repeat(43)}`;
    configSpy.mockReturnValue({ apiKey: globalToken, baseUrl: "https://api.example.com" });
    process.env.PGAI_ORG = "env-org";
    try {
      const res = await handleToolCall(createRequest("mon_dashboard", { url: URL_WITH_ORG, format: "json" }));
      expect(res.isError).not.toBe(true);
      expect(calls.length).toBeGreaterThanOrEqual(2);
      for (const c of calls) {
        expect(c.headers["x-pgai-org"]).toBe("env-org");
      }
      const parsed = JSON.parse(getResponseText(res));
      expect(parsed.org).toBe("env-org");
    } finally {
      delete process.env.PGAI_ORG;
    }
  });

  test("explicit org_id beats PGAI_ORG env, and PGAI_ORG_ID beats URL org under a global token", async () => {
    const globalToken = `${config.GLOBAL_TOKEN_PREFIX}${"a".repeat(43)}`;
    configSpy.mockReturnValue({ apiKey: globalToken, baseUrl: "https://api.example.com" });
    process.env.PGAI_ORG = "env-org";
    try {
      const res1 = await handleToolCall(
        createRequest("mon_dashboard", { url: URL_WITH_ORG, org_id: 99, format: "json" }),
      );
      expect(res1.isError).not.toBe(true);
      for (const c of calls) {
        expect(c.headers["x-pgai-org-id"]).toBe("99");
        expect(c.headers["x-pgai-org"]).toBeUndefined();
      }
    } finally {
      delete process.env.PGAI_ORG;
    }

    calls.length = 0;
    process.env.PGAI_ORG_ID = "42";
    try {
      const res2 = await handleToolCall(createRequest("mon_dashboard", { url: URL_WITH_ORG, format: "json" }));
      expect(res2.isError).not.toBe(true);
      for (const c of calls) {
        expect(c.headers["x-pgai-org-id"]).toBe("42");
        expect(c.headers["x-pgai-org"]).toBeUndefined();
      }
    } finally {
      delete process.env.PGAI_ORG_ID;
    }
  });

  test("format: 'json' outputs valid structured JSON", async () => {
    const res = await handleToolCall(
      createRequest("mon_dashboard", { url: URL_WITH_ORG, format: "json" }),
    );
    expect(res.isError).not.toBe(true);
    const parsed = JSON.parse(getResponseText(res));
    expect(parsed.instance_id).toBe(INST);
    expect(parsed.dashboard.uid).toBe("node-overview");
    expect(parsed.incomplete).toBe(false);
    expect(parsed.panels[0].series[0].peak).toBe(9);
  });
});

describe("orgs_list MCP tool", () => {
  beforeEach(() => {
    delete process.env.PGAI_API_KEY;
    delete process.env.PGAI_API_BASE_URL;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    process.env = { ...originalEnv };
  });

  test("returns organizations as JSON under a global token without org_id or org headers", async () => {
    const globalToken = `${config.GLOBAL_TOKEN_PREFIX}${"a".repeat(43)}`;
    const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: globalToken,
      baseUrl: "https://api.example.com",
      storageBaseUrl: null,
      orgId: 9999,
      defaultProject: null,
      projectName: null,
    });
    const mockOrgs = [
      { org_id: 1, alias: "acme", name: "Acme", is_active: true },
      { org_id: 5225, alias: "globex", name: "Globex", is_active: true },
    ];
    let capturedUrl = "";
    let capturedMethod = "";
    let capturedHeaders: Record<string, string> = {};
    globalThis.fetch = mock((url: string, options?: RequestInit) => {
      capturedUrl = String(url);
      capturedMethod = String(options?.method ?? "");
      capturedHeaders = (options?.headers as Record<string, string>) ?? {};
      return Promise.resolve(
        new Response(JSON.stringify(mockOrgs), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    try {
      const response = await handleToolCall(createRequest("orgs_list", {}));
      expect(response.isError).toBeUndefined();
      expect(capturedUrl).toBe("https://api.example.com/rpc/orgs_list");
      expect(capturedMethod).toBe("POST");
      expect(capturedHeaders["access-token"]).toBe(globalToken);
      expect(capturedHeaders["x-pgai-org"]).toBeUndefined();
      expect(capturedHeaders["x-pgai-org-id"]).toBeUndefined();
      expect(JSON.parse(getResponseText(response))).toEqual(mockOrgs);
    } finally {
      readConfigSpy.mockRestore();
    }
  });

  test("returns empty JSON array when credential reaches no organizations", async () => {
    const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: "test-key",
      baseUrl: "https://api.example.com",
      storageBaseUrl: null,
      orgId: null,
      defaultProject: null,
      projectName: null,
    });
    globalThis.fetch = mock(() =>
      Promise.resolve(new Response("[]", { status: 200, headers: { "Content-Type": "application/json" } }))
    ) as unknown as typeof fetch;

    try {
      const response = await handleToolCall(createRequest("orgs_list"));
      expect(response.isError).toBeUndefined();
      expect(JSON.parse(getResponseText(response))).toEqual([]);
    } finally {
      readConfigSpy.mockRestore();
    }
  });

  test("returns clear error when unauthenticated", async () => {
    delete process.env.PGAI_API_KEY;
    const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: null,
      baseUrl: null,
      storageBaseUrl: null,
      orgId: null,
      defaultProject: null,
      projectName: null,
    });
    try {
      const response = await handleToolCall(createRequest("orgs_list"));
      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("API key is required");
    } finally {
      readConfigSpy.mockRestore();
    }
  });

  test("returns isError on HTTP failure", async () => {
    const readConfigSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: "bad-key",
      baseUrl: "https://api.example.com",
      storageBaseUrl: null,
      orgId: null,
      defaultProject: null,
      projectName: null,
    });
    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response('{"message":"Unauthorized"}', {
          status: 401,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    try {
      const response = await handleToolCall(createRequest("orgs_list"));
      expect(response.isError).toBe(true);
      expect(getResponseText(response)).toContain("401");
    } finally {
      readConfigSpy.mockRestore();
    }
  });
});

describe("pgprism and Joe MCP tools", () => {
  const SAMPLE_PLAN_JSON = JSON.stringify([
    {
      Plan: {
        "Node Type": "Sort",
        "Startup Cost": 100.0,
        "Total Cost": 200.0,
        "Plan Rows": 10,
        "Plan Width": 32,
        "Actual Startup Time": 20.0,
        "Actual Total Time": 35.0,
        "Actual Rows": 3000,
        "Actual Loops": 1,
        "Sort Method": "external merge",
        "Sort Space Used": 1024,
        "Sort Space Type": "Disk",
        "Shared Hit Blocks": 80,
        "Shared Read Blocks": 20,
        "Shared I/O Read Time": 5.0,
        Plans: [
          {
            "Node Type": "Seq Scan",
            "Relation Name": "events",
            "Startup Cost": 0.0,
            "Total Cost": 50.0,
            "Plan Rows": 10,
            "Plan Width": 32,
            "Actual Startup Time": 0.1,
            "Actual Total Time": 18.0,
            "Actual Rows": 3000,
            "Actual Loops": 1,
            "Shared Hit Blocks": 80,
            "Shared Read Blocks": 20,
            "Shared I/O Read Time": 5.0,
          },
        ],
      },
      "Planning Time": 0.3,
      "Execution Time": 36.0,
    },
  ]);

  beforeEach(() => {
    delete process.env.PGAI_API_KEY;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    process.env = { ...originalEnv };
  });

  test("analyze_explain_plan works completely offline with NO API key and NO fetch calls", async () => {
    const cfgSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: null,
      baseUrl: null,
      storageBaseUrl: null,
      orgId: null,
      defaultProject: null,
      projectName: null,
    });
    const fetchSpy = mock(() => {
      throw new Error("should not call fetch offline");
    });
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    try {
      const jsonRes = await handleToolCall(createRequest("analyze_explain_plan", { plan: SAMPLE_PLAN_JSON }));
      expect(jsonRes.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(jsonRes));
      expect(parsed.is_analyze).toBe(true);
      expect(parsed.execution_time_ms).toBe(36.0);
      expect(parsed.diagnostics.map((d: { code: string }) => d.code)).toContain("disk-spill");

      const llmRes = await handleToolCall(createRequest("analyze_explain_plan", { plan: SAMPLE_PLAN_JSON, format: "llm" }));
      expect(llmRes.isError).toBeUndefined();
      expect(getResponseText(llmRes)).toContain("# PostgreSQL execution plan summary");

      const badRes = await handleToolCall(createRequest("analyze_explain_plan", { plan: "{broken" }));
      expect(badRes.isError).toBe(true);
      expect(fetchSpy).not.toHaveBeenCalled();
    } finally {
      cfgSpy.mockRestore();
    }
  });

  test("joe_add_query threads org_id and uploads query + plan + context", async () => {
    const cfgSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: "per-org-key",
      baseUrl: null,
      storageBaseUrl: null,
      orgId: 7,
      defaultProject: null,
      projectName: null,
    });
    const calls: Array<{ url: string; headers: Record<string, string>; body: Record<string, unknown> }> = [];
    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      calls.push({
        url: String(url),
        headers: (init?.headers as Record<string, string>) ?? {},
        body: init?.body ? JSON.parse(String(init.body)) : {},
      });
      if (String(url).endsWith("/rpc/projects_list")) {
        return Response.json([{ project_id: 12, alias: "app", name: "App", joe_ready: false, tunnel: false, instance_id: null }]);
      }
      return Response.json({ command_id: "501", command_link: "https://console.example.com/c/501" });
    }) as unknown as typeof fetch;

    try {
      const res = await handleToolCall(
        createRequest("joe_add_query", {
          project: "app",
          query: "SELECT * FROM events",
          plan: SAMPLE_PLAN_JSON,
          pg_version: "16.4",
          tables: [{ name: "events", reltuples: 3000 }],
          org_id: 23,
        }),
        { apiKey: "pai_global_test" }
      );
      expect(res.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(res));
      expect(parsed).toEqual({ command_id: "501", command_link: "https://console.example.com/c/501" });
      expect(calls).toHaveLength(2);
      for (const call of calls) {
        expect(call.headers["x-pgai-org-id"]).toBe("23");
      }
      expect(calls[1].body.pg_version).toBe("16.4");
      expect(calls[1].body.context).toEqual({
        source: "agent",
        tables: [{ name: "events", reltuples: 3000 }],
      });
    } finally {
      cfgSpy.mockRestore();
    }
  });

  test("joe_add_query tags context.source as 'agent' even when tables and raw_context are omitted", async () => {
    const cfgSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: "per-org-key",
      baseUrl: null,
      storageBaseUrl: null,
      orgId: 7,
      defaultProject: null,
      projectName: null,
    });
    const calls: Array<{ url: string; body: Record<string, unknown> }> = [];
    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      calls.push({
        url: String(url),
        body: init?.body ? JSON.parse(String(init.body)) : {},
      });
      if (String(url).endsWith("/rpc/projects_list")) {
        return Response.json([{ project_id: 12, alias: "app", name: "App", joe_ready: false, tunnel: false, instance_id: null }]);
      }
      return Response.json({ command_id: "502", command_link: "https://console.example.com/c/502" });
    }) as unknown as typeof fetch;

    try {
      const res = await handleToolCall(
        createRequest("joe_add_query", {
          project: "app",
          query: "SELECT 1",
        }),
        { apiKey: "per-org-key" }
      );
      expect(res.isError).toBeUndefined();
      const post = calls.find((c) => c.url.endsWith("/rpc/joe_session_command_post"));
      expect(post).toBeDefined();
      expect(post!.body.context).toEqual({ source: "agent" });
    } finally {
      cfgSpy.mockRestore();
    }
  });

  test("joe_explain supports explain/plan modes, insights, and global token org_id", async () => {
    const cfgSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: "per-org-key",
      baseUrl: null,
      storageBaseUrl: null,
      orgId: 7,
      defaultProject: null,
      projectName: null,
    });
    const calls: Array<{ url: string; headers: Record<string, string>; body: Record<string, unknown> }> = [];
    globalThis.fetch = mock(async (url: string | URL, init?: RequestInit) => {
      calls.push({
        url: String(url),
        headers: (init?.headers as Record<string, string>) ?? {},
        body: init?.body ? JSON.parse(String(init.body)) : {},
      });
      if (String(url).endsWith("/rpc/projects_list")) {
        return Response.json([{ project_id: 12, alias: "app", name: "App", joe_ready: true, tunnel: true, instance_id: 3 }]);
      }
      if (String(url).endsWith("/rpc/joe_command_run")) {
        return Response.json("4711");
      }
      return Response.json({
        command_id: "4711",
        status: "ok",
        plan_execution_json: JSON.parse(SAMPLE_PLAN_JSON),
        plan_execution_text: "Sort ...",
        error: null,
      });
    }) as unknown as typeof fetch;

    try {
      const res = await handleToolCall(
        createRequest("joe_explain", { project: "app", query: "SELECT 1", mode: "plan", org_id: 23 }),
        { apiKey: "pai_global_test" }
      );
      expect(res.isError).toBeUndefined();
      const parsed = JSON.parse(getResponseText(res));
      expect(parsed.command_id).toBe("4711");
      expect(parsed.insights).toBeDefined();
      expect(parsed.insights.diagnostics.map((d: { code: string }) => d.code)).toContain("disk-spill");
      const runCall = calls.find((c) => c.url.endsWith("/rpc/joe_command_run"));
      expect(runCall?.body.command).toBe("plan SELECT 1");
      for (const call of calls) {
        expect(call.headers["x-pgai-org-id"]).toBe("23");
      }
    } finally {
      cfgSpy.mockRestore();
    }
  });

  test("joe_result supports json (with insights) and llm formats", async () => {
    const cfgSpy = spyOn(config, "readConfig").mockReturnValue({
      apiKey: "per-org-key",
      baseUrl: null,
      storageBaseUrl: null,
      orgId: 7,
      defaultProject: null,
      projectName: null,
    });
    globalThis.fetch = mock(async () =>
      Response.json({
        command_id: "4711",
        status: "ok",
        plan_execution_json: JSON.parse(SAMPLE_PLAN_JSON),
        error: null,
      })
    ) as unknown as typeof fetch;

    try {
      const jsonRes = await handleToolCall(createRequest("joe_result", { command_id: "4711" }));
      expect(jsonRes.isError).toBeUndefined();
      expect(JSON.parse(getResponseText(jsonRes)).insights.timing.execution_time_ms).toBe(36.0);

      const llmRes = await handleToolCall(createRequest("joe_result", { command_id: "4711", format: "llm" }));
      expect(llmRes.isError).toBeUndefined();
      expect(getResponseText(llmRes)).toContain("# PostgreSQL execution plan summary");
    } finally {
      cfgSpy.mockRestore();
    }
  });
});
