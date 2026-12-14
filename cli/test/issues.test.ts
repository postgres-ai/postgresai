import { describe, test, expect, mock, beforeEach, afterEach } from "bun:test";
import { describeNotifyOutcome, createIssue, updateIssue, updateIssueComment, fetchIssues, fetchIssuesPage, parseContentRangeTotal, issuesPageSummary, fetchIssue, recordIssueView, cliViewVia, withVisibleHiddenFlag, issueRequestHeaders, presentIssue, issueStatusLabel, parseIssuePriorities, parseUpdatedAfter, parseIssuesSort, issuePriorityFromLabels, presentIssueListItem, type SeenByEntry } from "../lib/issues";

// Mock fetch globally
const originalFetch = globalThis.fetch;

describe("createIssue", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  test("throws when apiKey is missing", async () => {
    await expect(
      createIssue({
        apiKey: "",
        apiBaseUrl: "https://api.example.com",
        title: "Test Issue",
        orgId: 1,
      })
    ).rejects.toThrow("API key is required");
  });

  test("throws when title is missing", async () => {
    await expect(
      createIssue({
        apiKey: "test-key",
        apiBaseUrl: "https://api.example.com",
        title: "",
        orgId: 1,
      })
    ).rejects.toThrow("title is required");
  });

  test("throws when orgId is not a number", async () => {
    await expect(
      createIssue({
        apiKey: "test-key",
        apiBaseUrl: "https://api.example.com",
        title: "Test Issue",
        orgId: undefined as unknown as number,
      })
    ).rejects.toThrow("orgId is required");
  });

  test("accepts orgId=0 as valid", async () => {
    const mockResponse = {
      id: "test-id",
      title: "Test Issue",
      description: null,
      created_at: "2025-01-01T00:00:00Z",
      status: 0,
      project_id: null,
      labels: null,
    };

    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response(JSON.stringify(mockResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    const result = await createIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      title: "Test Issue",
      orgId: 0,
    });

    expect(result.id).toBe("test-id");
  });

  test("makes correct API call with all parameters", async () => {
    const mockResponse = {
      id: "test-id",
      title: "Test Issue",
      description: "Test description",
      created_at: "2025-01-01T00:00:00Z",
      status: 0,
      project_id: 123,
      labels: ["bug", "urgent"],
    };

    let capturedRequest: { url: string; options: RequestInit } | null = null;

    globalThis.fetch = mock((url: string, options: RequestInit) => {
      capturedRequest = { url, options };
      return Promise.resolve(
        new Response(JSON.stringify(mockResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    const result = await createIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      title: "Test Issue",
      orgId: 1,
      description: "Test description",
      projectId: 123,
      labels: ["bug", "urgent"],
    });

    expect(capturedRequest).not.toBeNull();
    expect(capturedRequest!.url).toBe("https://api.example.com/rpc/issue_create");
    expect(capturedRequest!.options.method).toBe("POST");

    const body = JSON.parse(capturedRequest!.options.body as string);
    expect(body.title).toBe("Test Issue");
    expect(body.org_id).toBe(1);
    expect(body.description).toBe("Test description");
    expect(body.project_id).toBe(123);
    expect(body.labels).toEqual(["bug", "urgent"]);

    expect(result).toEqual(mockResponse);
  });

  test("sends is_hidden only when hidden is true", async () => {
    // Hidden issues are staff-only (platform-all #562). The server default is
    // false, so a non-hidden create must not mention the field at all.
    const bodies: Array<Record<string, unknown>> = [];
    globalThis.fetch = mock((_url: string, options: RequestInit) => {
      bodies.push(JSON.parse(options.body as string));
      return Promise.resolve(
        new Response(JSON.stringify({ id: "test-id" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    const base = { apiKey: "test-key", apiBaseUrl: "https://api.example.com", title: "T", orgId: 1 };
    await createIssue({ ...base, hidden: true });
    await createIssue({ ...base, hidden: false });
    await createIssue({ ...base });

    expect(bodies[0].is_hidden).toBe(true);
    expect("is_hidden" in bodies[1]).toBe(false);
    expect("is_hidden" in bodies[2]).toBe(false);
  });

  test("handles API error response", async () => {
    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response('{"message": "Unauthorized"}', {
          status: 401,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    await expect(
      createIssue({
        apiKey: "invalid-key",
        apiBaseUrl: "https://api.example.com",
        title: "Test Issue",
        orgId: 1,
      })
    ).rejects.toThrow(/Failed to create issue/);
  });
});

describe("updateIssue", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  test("throws when apiKey is missing", async () => {
    await expect(
      updateIssue({
        apiKey: "",
        apiBaseUrl: "https://api.example.com",
        issueId: "test-id",
        title: "Updated Title",
      })
    ).rejects.toThrow("API key is required");
  });

  test("throws when issueId is missing", async () => {
    await expect(
      updateIssue({
        apiKey: "test-key",
        apiBaseUrl: "https://api.example.com",
        issueId: "",
        title: "Updated Title",
      })
    ).rejects.toThrow("issueId is required");
  });

  test("throws when no update fields are provided", async () => {
    await expect(
      updateIssue({
        apiKey: "test-key",
        apiBaseUrl: "https://api.example.com",
        issueId: "test-id",
      })
    ).rejects.toThrow("At least one field to update is required");
  });

  test("hidden alone is a valid update and maps to p_is_hidden in both directions", async () => {
    const bodies: Array<Record<string, unknown>> = [];
    globalThis.fetch = mock((_url: string, options: RequestInit) => {
      bodies.push(JSON.parse(options.body as string));
      return Promise.resolve(
        new Response(JSON.stringify({ id: "test-id" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    const base = { apiKey: "test-key", apiBaseUrl: "https://api.example.com", issueId: "test-id" };
    await updateIssue({ ...base, hidden: true });
    await updateIssue({ ...base, hidden: false });
    await updateIssue({ ...base, title: "T" });

    expect(bodies[0]).toEqual({ p_id: "test-id", p_is_hidden: true });
    // false must be sent, not dropped: it is the "unhide" request.
    expect(bodies[1]).toEqual({ p_id: "test-id", p_is_hidden: false });
    // An update that does not mention it must not touch the flag.
    expect("p_is_hidden" in bodies[2]).toBe(false);
  });

  describe("notify on unhide (platform-all #837)", () => {
    const base = { apiKey: "test-key", apiBaseUrl: "https://api.example.com", issueId: "test-id" };

    /** Serves GET /issues with `row` (or an error) and records every request. */
    function mockApi(row: Record<string, unknown> | null, getError?: { status: number; body: string }) {
      const calls: Array<{ method: string; url: string; body: Record<string, unknown> | null }> = [];
      globalThis.fetch = mock((url: string, options: RequestInit) => {
        const method = options?.method ?? "GET";
        calls.push({ method, url, body: options?.body ? JSON.parse(options.body as string) : null });
        if (method === "GET") {
          if (getError) return Promise.resolve(new Response(getError.body, { status: getError.status }));
          return Promise.resolve(new Response(JSON.stringify(row ? [row] : []), { status: 200 }));
        }
        return Promise.resolve(new Response(JSON.stringify({ id: "test-id" }), { status: 200 }));
      }) as unknown as typeof fetch;
      return calls;
    }

    test("a never-visible hidden issue: sends p_notify and says it was requested", async () => {
      const calls = mockApi({ id: "test-id", is_hidden: true, first_visible_at: null });
      const result = await updateIssue({ ...base, hidden: false, notify: true });
      expect(calls[0].method).toBe("GET");
      expect(calls[0].url).toContain("select=id%2Cis_hidden%2Cfirst_visible_at");
      expect(calls[1].body).toEqual({ p_id: "test-id", p_is_hidden: false, p_notify: true });
      expect(result.notify).toEqual({ requested: true, reason: "first_publish" });
    });

    test("an issue visible before: unhides without p_notify and says why", async () => {
      const calls = mockApi({ id: "test-id", is_hidden: true, first_visible_at: "2026-11-01T10:00:00+00:00" });
      const result = await updateIssue({ ...base, hidden: false, notify: true });
      expect(calls[1].body).toEqual({ p_id: "test-id", p_is_hidden: false });
      expect(result.notify).toEqual({ requested: false, reason: "visible_before", first_visible_at: "2026-11-01T10:00:00+00:00" });
      expect(describeNotifyOutcome(result.notify!)).toContain("visible before (2026-11-01T10:00:00+00:00)");
    });

    test("an issue already visible: nothing to publish, nothing requested", async () => {
      const calls = mockApi({ id: "test-id", is_hidden: false, first_visible_at: "2026-11-01T10:00:00+00:00" });
      const result = await updateIssue({ ...base, hidden: false, notify: true });
      expect("p_notify" in (calls[1].body ?? {})).toBe(false);
      expect(result.notify).toEqual({ requested: false, reason: "already_visible" });
    });

    test("a platform without first_visible_at: refused before any update", async () => {
      const calls = mockApi(null, {
        status: 400,
        body: JSON.stringify({ code: "42703", message: "column issues.first_visible_at does not exist" }),
      });
      await expect(updateIssue({ ...base, hidden: false, notify: true })).rejects.toThrow("does not support notify on unhide");
      expect(calls.filter((c) => c.method === "POST")).toHaveLength(0);
    });

    test("an issue the caller cannot see: not found, no update", async () => {
      const calls = mockApi(null);
      await expect(updateIssue({ ...base, hidden: false, notify: true })).rejects.toThrow("Issue not found: test-id");
      expect(calls.filter((c) => c.method === "POST")).toHaveLength(0);
    });

    test("notify without unhiding is refused before any request", async () => {
      const calls = mockApi({ id: "test-id", is_hidden: true, first_visible_at: null });
      await expect(updateIssue({ ...base, title: "T", notify: true })).rejects.toThrow("only together with unhiding");
      await expect(updateIssue({ ...base, hidden: true, notify: true })).rejects.toThrow("only together with unhiding");
      expect(calls).toHaveLength(0);
    });

    test("each outcome reads exactly as the README quotes it", () => {
      expect(describeNotifyOutcome({ requested: true, reason: "first_publish" })).toBe(
        "Notifications requested: the new-issue email and Slack post go out now."
      );
      expect(describeNotifyOutcome({ requested: false, reason: "visible_before", first_visible_at: "2026-11-01T10:00:00+00:00" })).toBe(
        "Nothing sent: this issue was visible before (2026-11-01T10:00:00+00:00); the email and Slack post go out only the first time."
      );
      expect(describeNotifyOutcome({ requested: false, reason: "already_visible" })).toBe(
        "Nothing sent: the issue is already visible."
      );
    });

    test("without notify an unhide reads nothing first and reports nothing", async () => {
      const calls = mockApi({ id: "test-id", is_hidden: true, first_visible_at: null });
      const result = await updateIssue({ ...base, hidden: false });
      expect(calls.map((c) => c.method)).toEqual(["POST"]);
      expect("notify" in result).toBe(false);
    });
  });

  test("accepts update with only title", async () => {
    const mockResponse = {
      id: "test-id",
      title: "Updated Title",
      description: null,
      status: 0,
      updated_at: "2025-01-01T00:00:00Z",
      labels: null,
    };

    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response(JSON.stringify(mockResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    const result = await updateIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      issueId: "test-id",
      title: "Updated Title",
    });

    expect(result.title).toBe("Updated Title");
  });

  test("accepts update with only description", async () => {
    const mockResponse = {
      id: "test-id",
      title: "Original Title",
      description: "New description",
      status: 0,
      updated_at: "2025-01-01T00:00:00Z",
      labels: null,
    };

    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response(JSON.stringify(mockResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    const result = await updateIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      issueId: "test-id",
      description: "New description",
    });

    expect(result.description).toBe("New description");
  });

  test("accepts update with only status", async () => {
    const mockResponse = {
      id: "test-id",
      title: "Title",
      description: null,
      status: 1,
      updated_at: "2025-01-01T00:00:00Z",
      labels: null,
    };

    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response(JSON.stringify(mockResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    const result = await updateIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      issueId: "test-id",
      status: 1,
    });

    expect(result.status).toBe(1);
  });

  test("accepts update with only labels", async () => {
    const mockResponse = {
      id: "test-id",
      title: "Title",
      description: null,
      status: 0,
      updated_at: "2025-01-01T00:00:00Z",
      labels: ["new-label"],
    };

    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response(JSON.stringify(mockResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    const result = await updateIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      issueId: "test-id",
      labels: ["new-label"],
    });

    expect(result.labels).toEqual(["new-label"]);
  });

  test("makes correct API call with all parameters", async () => {
    const mockResponse = {
      id: "test-id",
      title: "Updated Title",
      description: "Updated description",
      status: 1,
      updated_at: "2025-01-01T00:00:00Z",
      labels: ["bug"],
    };

    let capturedRequest: { url: string; options: RequestInit } | null = null;

    globalThis.fetch = mock((url: string, options: RequestInit) => {
      capturedRequest = { url, options };
      return Promise.resolve(
        new Response(JSON.stringify(mockResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    await updateIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      issueId: "test-id",
      title: "Updated Title",
      description: "Updated description",
      status: 1,
      labels: ["bug"],
    });

    expect(capturedRequest).not.toBeNull();
    expect(capturedRequest!.url).toBe("https://api.example.com/rpc/issue_update");
    expect(capturedRequest!.options.method).toBe("POST");

    const body = JSON.parse(capturedRequest!.options.body as string);
    expect(body.p_id).toBe("test-id");
    expect(body.p_title).toBe("Updated Title");
    expect(body.p_description).toBe("Updated description");
    expect(body.p_status).toBe(1);
    expect(body.p_labels).toEqual(["bug"]);
  });

  test("handles API error response", async () => {
    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response('{"message": "Not found"}', {
          status: 404,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    await expect(
      updateIssue({
        apiKey: "test-key",
        apiBaseUrl: "https://api.example.com",
        issueId: "nonexistent-id",
        title: "Updated Title",
      })
    ).rejects.toThrow(/Failed to update issue/);
  });
});

describe("updateIssueComment", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  test("throws when apiKey is missing", async () => {
    await expect(
      updateIssueComment({
        apiKey: "",
        apiBaseUrl: "https://api.example.com",
        commentId: "test-id",
        content: "Updated content",
      })
    ).rejects.toThrow("API key is required");
  });

  test("throws when commentId is missing", async () => {
    await expect(
      updateIssueComment({
        apiKey: "test-key",
        apiBaseUrl: "https://api.example.com",
        commentId: "",
        content: "Updated content",
      })
    ).rejects.toThrow("commentId is required");
  });

  test("throws when content is missing", async () => {
    await expect(
      updateIssueComment({
        apiKey: "test-key",
        apiBaseUrl: "https://api.example.com",
        commentId: "test-id",
        content: "",
      })
    ).rejects.toThrow("content is required");
  });

  test("makes correct API call", async () => {
    const mockResponse = {
      id: "test-id",
      issue_id: "issue-id",
      content: "Updated content",
      updated_at: "2025-01-01T00:00:00Z",
    };

    let capturedRequest: { url: string; options: RequestInit } | null = null;

    globalThis.fetch = mock((url: string, options: RequestInit) => {
      capturedRequest = { url, options };
      return Promise.resolve(
        new Response(JSON.stringify(mockResponse), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    const result = await updateIssueComment({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      commentId: "test-id",
      content: "Updated content",
    });

    expect(capturedRequest).not.toBeNull();
    expect(capturedRequest!.url).toBe("https://api.example.com/rpc/issue_comment_update");
    expect(capturedRequest!.options.method).toBe("POST");

    const body = JSON.parse(capturedRequest!.options.body as string);
    expect(body.p_id).toBe("test-id");
    expect(body.p_content).toBe("Updated content");

    expect(result).toEqual(mockResponse);
  });

  test("handles API error response", async () => {
    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response('{"message": "Not found"}', {
          status: 404,
          headers: { "Content-Type": "application/json" },
        })
      )
    ) as unknown as typeof fetch;

    await expect(
      updateIssueComment({
        apiKey: "test-key",
        apiBaseUrl: "https://api.example.com",
        commentId: "nonexistent-id",
        content: "Updated content",
      })
    ).rejects.toThrow(/Failed to update issue comment/);
  });
});

describe("hidden issues (platform-all #562)", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  test("fetchIssues requests the is_hidden column on GET /issues fallback", async () => {
    let capturedUrl = "";
    globalThis.fetch = mock((url: string, options?: RequestInit) => {
      if (options?.method === "POST" && url.endsWith("/rpc/issues_list")) {
        return Promise.resolve(new Response(JSON.stringify({ code: "PGRST202" }), { status: 404 }));
      }
      capturedUrl = url;
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    await fetchIssues({ apiKey: "test-key", apiBaseUrl: "https://api.example.com" });

    const select = new URL(capturedUrl).searchParams.get("select");
    expect(select?.split(",")).toContain("is_hidden");
  });

  test("fetchIssue requests the is_hidden column", async () => {
    let capturedUrl = "";
    globalThis.fetch = mock((url: string) => {
      capturedUrl = url;
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    await fetchIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      issueId: "00000000-0000-0000-0000-000000000000",
    });

    const select = new URL(capturedUrl).searchParams.get("select");
    expect(select?.split(",")).toContain("is_hidden");
  });

  test("fetchIssue propagates is_hidden through the response mapping", async () => {
    // Regression guard: fetchIssue re-builds the issue field-by-field, so a
    // requested column is silently dropped unless it is explicitly copied over.
    globalThis.fetch = mock(() =>
      Promise.resolve(
        new Response(
          JSON.stringify([
            {
              id: "00000000-0000-0000-0000-000000000000",
              title: "t",
              description: "d",
              status: 0,
              created_at: "2026-01-01",
              author_display_name: "staff",
              action_items: [],
              is_hidden: true,
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      )
    ) as unknown as typeof fetch;

    const issue = await fetchIssue({
      apiKey: "test-key",
      apiBaseUrl: "https://api.example.com",
      issueId: "00000000-0000-0000-0000-000000000000",
    });

    expect(issue?.is_hidden).toBe(true);
  });

  test("--hidden-only filters server-side, and is false otherwise", async () => {
    const bodies: Array<Record<string, unknown>> = [];
    globalThis.fetch = mock((_url: string, options?: RequestInit) => {
      bodies.push(JSON.parse(String(options?.body)));
      return Promise.resolve(
        new Response(JSON.stringify({ items: [], total: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    await fetchIssues({ apiKey: "k", apiBaseUrl: "https://api.example.com", hiddenOnly: true });
    await fetchIssues({ apiKey: "k", apiBaseUrl: "https://api.example.com" });

    expect(bodies[0]?.p_hidden_only).toBe(true);
    expect(bodies[1]?.p_hidden_only).toBe(false);
  });

  test("withVisibleHiddenFlag keeps the flag only when true", () => {
    // A non-staff caller can only ever receive false (hidden rows are filtered
    // out server-side); printing "is_hidden: false" would disclose that the
    // mechanism exists, so the key must disappear entirely.
    const hidden = { id: "a", is_hidden: true };
    const visible = { id: "a", is_hidden: false };
    // An older backend that does not return the column at all.
    const absent: { id: string; is_hidden?: boolean } = { id: "a" };

    expect(withVisibleHiddenFlag(hidden)).toEqual({ id: "a", is_hidden: true });
    expect(withVisibleHiddenFlag(visible)).toEqual({ id: "a" });
    expect(withVisibleHiddenFlag(absent)).toEqual({ id: "a" });
  });

  test("withVisibleHiddenFlag leaves other fields untouched", () => {
    const issue = { id: "a", title: "t", status: 0, is_hidden: false };
    expect(withVisibleHiddenFlag(issue)).toEqual({ id: "a", title: "t", status: 0 });
  });

  test("withVisibleHiddenFlag does not mutate its input", () => {
    const issue = { id: "a", is_hidden: false };
    withVisibleHiddenFlag(issue);
    expect(issue.is_hidden).toBe(false);
  });
});

describe("hidden-issue opt-in header (default-exclude)", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  test("issueRequestHeaders declares the capability alongside the token", () => {
    const h = issueRequestHeaders("k");
    expect(h["access-token"]).toBe("k");
    expect(h["x-pgai-include-hidden"]).toBe("true");
  });

  test("fetchIssues sends the opt-in header", async () => {
    let captured: Record<string, string> = {};
    globalThis.fetch = mock((_url: string, options: RequestInit) => {
      captured = options.headers as Record<string, string>;
      return Promise.resolve(
        new Response(JSON.stringify({ items: [], total: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    await fetchIssues({ apiKey: "k", apiBaseUrl: "https://api.example.com" });
    expect(captured["x-pgai-include-hidden"]).toBe("true");
  });

  test("fetchIssue sends the opt-in header", async () => {
    let captured: Record<string, string> = {};
    globalThis.fetch = mock((_url: string, options: RequestInit) => {
      captured = options.headers as Record<string, string>;
      return Promise.resolve(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    await fetchIssue({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com",
      issueId: "00000000-0000-0000-0000-000000000000",
    });
    expect(captured["x-pgai-include-hidden"]).toBe("true");
  });

  test("createIssue sends the opt-in header too", async () => {
    // Write paths need it as well. Not for flipping is_hidden — the CLI never
    // sends that key and has no flag for it — but for reaching an existing
    // hidden issue at all: issue_hidden_access_check() raises PT404 for a
    // non-staff caller, and without this header a token caller IS non-staff.
    let captured: Record<string, string> = {};
    globalThis.fetch = mock((_url: string, options: RequestInit) => {
      captured = options.headers as Record<string, string>;
      return Promise.resolve(
        new Response(JSON.stringify({ id: "x" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;

    await createIssue({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com",
      title: "t",
      orgId: 1,
    });
    expect(captured["x-pgai-include-hidden"]).toBe("true");
  });
});

describe("global tokens reach hidden issues (postgresai #327 + platform-all #562)", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  test("the org selector and the hidden opt-in travel together", () => {
    // A global token names no org of its own, so the platform rejects it with
    // PT400 unless the request selects one. user_is_staff() resolves global
    // tokens too, so BOTH headers must be present on the same request or staff
    // silently see no hidden issues (hidden => PT404 looks like "none exist").
    const h = issueRequestHeaders("pai_global_secret", { alias: "acme", source: "--org" });
    expect(h["x-pgai-org"]).toBe("acme");
    expect(h["x-pgai-include-hidden"]).toBe("true");
    expect(h["access-token"]).toBe("pai_global_secret");
  });

  test("numeric org selection works the same way", () => {
    const h = issueRequestHeaders("pai_global_secret", { id: 5225, source: "--org-id" });
    expect(h["x-pgai-org-id"]).toBe("5225");
    expect(h["x-pgai-include-hidden"]).toBe("true");
  });

  test("a per-org token still needs no selector, and keeps the opt-in", () => {
    const h = issueRequestHeaders("k");
    expect(h["x-pgai-org"]).toBeUndefined();
    expect(h["x-pgai-org-id"]).toBeUndefined();
    expect(h["x-pgai-include-hidden"]).toBe("true");
  });
});

describe("status label (postgresai #367)", () => {
  test("issueStatusLabel maps the int2 column to the console's words", () => {
    expect(issueStatusLabel(0)).toBe("open");
    expect(issueStatusLabel(1)).toBe("closed");
    // Anything outside the check constraint is passed through, never mislabelled.
    expect(issueStatusLabel(7)).toBe(7);
  });

  test("presentIssue relabels status and applies the hidden-flag rule", () => {
    const open = presentIssue({ id: "a", title: "t", status: 0, is_hidden: false });
    expect(open.status).toBe("open");
    expect("is_hidden" in open).toBe(false);

    const closed = presentIssue({ id: "b", title: "t", status: 1, is_hidden: true });
    expect(closed.status).toBe("closed");
    expect(closed.is_hidden).toBe(true);
  });
});

describe("recordIssueView (platform-all #1085)", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  test("posts the issue and via to the rpc and returns the seen-by list", async () => {
    const seen: SeenByEntry[] = [{ user_id: 1, name: "Ann Lee", via: "cli", first_seen_at: "2026-10-29T10:00:00Z" }];
    let calledUrl = "";
    let calledInit: RequestInit | undefined;
    globalThis.fetch = mock((url: string, init?: RequestInit) => {
      calledUrl = url;
      calledInit = init;
      return Promise.resolve(new Response(JSON.stringify(seen), { status: 200 }));
    }) as unknown as typeof fetch;

    const result = await recordIssueView({ apiKey: "k", apiBaseUrl: "https://api.example.com", issueId: "i-1", via: "cli" });

    expect(calledUrl).toBe("https://api.example.com/rpc/issue_view_record");
    expect(calledInit?.method).toBe("POST");
    expect(JSON.parse(String(calledInit?.body))).toEqual({ issue_id: "i-1", via: "cli" });
    expect((calledInit?.headers as Record<string, string>)["access-token"]).toBe("k");
    expect(result).toEqual(seen);
  });

  test("returns null instead of failing on an older platform (404) or a network error", async () => {
    globalThis.fetch = mock(() => Promise.resolve(new Response("{}", { status: 404 }))) as unknown as typeof fetch;
    expect(await recordIssueView({ apiKey: "k", apiBaseUrl: "https://api.example.com", issueId: "i-1", via: "cli" })).toBeNull();

    globalThis.fetch = mock(() => Promise.reject(new Error("offline"))) as unknown as typeof fetch;
    expect(await recordIssueView({ apiKey: "k", apiBaseUrl: "https://api.example.com", issueId: "i-1", via: "agent" })).toBeNull();
  });

  test("gives up with null when the rpc hangs past the timeout", async () => {
    globalThis.fetch = mock((_url: string, init?: RequestInit) =>
      new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new Error("aborted")));
      })
    ) as unknown as typeof fetch;
    expect(await recordIssueView({ apiKey: "k", apiBaseUrl: "https://api.example.com", issueId: "i-1", via: "cli", timeoutMs: 20 })).toBeNull();
  });
});

describe("cliViewVia (platform-all #1085)", () => {
  test("a person's shell is cli", () => {
    expect(cliViewVia({})).toBe("cli");
    expect(cliViewVia({ CLAUDECODE: "" })).toBe("cli");
  });

  test("an agent's shell is agent", () => {
    expect(cliViewVia({ CLAUDECODE: "1" })).toBe("agent");
    expect(cliViewVia({ CURSOR_AGENT: "1" })).toBe("agent");
    expect(cliViewVia({ CODEX_SANDBOX: "seatbelt" })).toBe("agent");
    expect(cliViewVia({ AI_AGENT: "anything" })).toBe("agent");
  });

  test("PGAI_VIA decides when set", () => {
    expect(cliViewVia({ PGAI_VIA: "agent" })).toBe("agent");
    expect(cliViewVia({ PGAI_VIA: " Agent " })).toBe("agent");
    expect(cliViewVia({ PGAI_VIA: "cli", CLAUDECODE: "1" })).toBe("cli");
    expect(cliViewVia({ PGAI_VIA: "bogus", GEMINI_CLI: "1" })).toBe("agent");
  });
});

describe("issues list paging: total and page summary", () => {
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  const respondRpc = (body: unknown, status = 200) => {
    const calls: Array<{ url: string; method: string; headers: Record<string, string>; body: Record<string, unknown> | null }> = [];
    globalThis.fetch = mock((url: string, options: RequestInit) => {
      calls.push({
        url,
        method: options.method ?? "GET",
        headers: (options.headers as Record<string, string>) ?? {},
        body: options.body ? JSON.parse(String(options.body)) : null,
      });
      return Promise.resolve(
        new Response(JSON.stringify(body), {
          status,
          headers: { "Content-Type": "application/json" },
        })
      );
    }) as unknown as typeof fetch;
    return calls;
  };

  /** Serves 404 for POST /rpc/issues_list (older server) and `body` for GET /issues. */
  const respondFallback = (body: unknown, status: number, contentRange?: string) => {
    const calls: Array<{ url: string; method: string; headers: Record<string, string> }> = [];
    globalThis.fetch = mock((url: string, options: RequestInit) => {
      const method = options.method ?? "GET";
      calls.push({ url, method, headers: (options.headers as Record<string, string>) ?? {} });
      if (method === "POST" && url.endsWith("/rpc/issues_list")) {
        return Promise.resolve(
          new Response(JSON.stringify({ code: "PGRST202", message: "Could not find the function v1.issues_list" }), {
            status: 404,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (contentRange) headers["Content-Range"] = contentRange;
      return Promise.resolve(new Response(JSON.stringify(body), { status, headers }));
    }) as unknown as typeof fetch;
    return calls;
  };

  test("parseContentRangeTotal reads the total and nothing else", () => {
    expect(parseContentRangeTotal("0-19/43")).toBe(43);
    expect(parseContentRangeTotal("*/43")).toBe(43);
    expect(parseContentRangeTotal("*/0")).toBe(0);
    expect(parseContentRangeTotal("0-19/*")).toBeNull();
    expect(parseContentRangeTotal("garbage")).toBeNull();
    expect(parseContentRangeTotal(null)).toBeNull();
  });

  test("fetchIssuesPage uses POST /rpc/issues_list with default params and no count=exact", async () => {
    const calls = respondRpc({ items: [{ id: "a" }], total: 43 });
    const page = await fetchIssuesPage({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com/",
      orgScope: { alias: "acme", source: "--org" },
    });
    expect(calls).toHaveLength(1);
    expect(calls[0]!.url).toBe("https://api.example.com/rpc/issues_list");
    expect(calls[0]!.method).toBe("POST");
    expect(calls[0]!.headers["Content-Type"]).toBe("application/json");
    expect(calls[0]!.headers["access-token"]).toBe("k");
    expect(calls[0]!.headers["x-pgai-include-hidden"]).toBe("true");
    expect(calls[0]!.headers["x-pgai-org"]).toBe("acme");
    expect(calls[0]!.headers.Prefer).toBe("return=representation");
    expect(calls[0]!.body).toEqual({
      p_org_id: null,
      p_status: null,
      p_hidden_only: false,
      p_priorities: null,
      p_updated_after: null,
      p_sort: "id",
      p_limit: 50,
      p_offset: 0,
      p_include_count: true,
    });
    expect(page).toEqual({ items: [{ id: "a" }] as any, offset: 0, total: 43 });
  });

  test("fetchIssuesPage sends exact RPC JSON params for all filters, sort, status, orgId, and paging", async () => {
    const calls = respondRpc({ items: [], total: 12 });
    const pageOpen = await fetchIssuesPage({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com",
      orgId: 42,
      status: "open",
      hiddenOnly: true,
      priorities: ["P1", "P2"],
      updatedAfter: "2026-11-27T09:00:00.123456+00:00",
      sort: "updated",
      limit: 25,
      offset: 50,
    });
    expect(calls[0]!.body).toEqual({
      p_org_id: 42,
      p_status: 0,
      p_hidden_only: true,
      p_priorities: ["P1", "P2"],
      p_updated_after: "2026-11-27T09:00:00.123456+00:00",
      p_sort: "updated",
      p_limit: 25,
      p_offset: 50,
      p_include_count: true,
    });
    expect(pageOpen).toEqual({ items: [], offset: 50, total: 12 });

    await fetchIssuesPage({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com",
      orgId: 0,
      status: "closed",
      priorities: [],
      sort: "id",
    });
    expect(calls[1]!.body).toEqual({
      p_org_id: 0,
      p_status: 1,
      p_hidden_only: false,
      p_priorities: null,
      p_updated_after: null,
      p_sort: "id",
      p_limit: 50,
      p_offset: 0,
      p_include_count: true,
    });
  });

  test("fetchIssuesPage handles empty-page total and null total from RPC", async () => {
    respondRpc({ items: [], total: 0 });
    expect(await fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com" })).toEqual({
      items: [],
      offset: 0,
      total: 0,
    });

    respondRpc({ items: [], total: null });
    expect(await fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com" })).toEqual({
      items: [],
      offset: 0,
      total: null,
    });
  });

  test("fetchIssuesPage rejects a malformed 200 RPC payload", async () => {
    respondRpc([]);
    await expect(fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com" })).rejects.toThrow(
      /Failed to parse issues response/
    );

    respondRpc({ total: 5 });
    await expect(fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com" })).rejects.toThrow(
      /Failed to parse issues response/
    );
  });

  test("fetchIssuesPage debug logging masks access-token", async () => {
    respondRpc({ items: [], total: 0 });
    const logs: string[] = [];
    const origError = console.error;
    console.error = (...args: unknown[]) => {
      logs.push(args.map(String).join(" "));
    };
    try {
      await fetchIssuesPage({
        apiKey: "pai_secret_token_value_1234567890",
        apiBaseUrl: "https://api.example.com",
        debug: true,
      });
    } finally {
      console.error = origError;
    }
    const joined = logs.join("\n");
    expect(joined).toContain("/rpc/issues_list");
    expect(joined).not.toContain("pai_secret_token_value_1234567890");
  });

  test("fetchIssuesPage falls back to GET /issues on 404 (older server) including case-insensitive priority or=", async () => {
    const calls = respondFallback([{ id: "a" }], 200, "0-0/43");
    const page = await fetchIssuesPage({
      apiKey: "k",
      apiBaseUrl: "https://api.example.com",
      orgId: 7,
      status: "open",
      hiddenOnly: true,
      priorities: ["P1", "P2"],
      updatedAfter: "2026-11-27T09:00:00.123456+00:00",
      sort: "updated",
      limit: 50,
      offset: 0,
    });
    expect(calls).toHaveLength(2);
    expect(calls[0]!.method).toBe("POST");
    expect(calls[0]!.url).toBe("https://api.example.com/rpc/issues_list");
    expect(calls[1]!.method).toBe("GET");
    const q = new URL(calls[1]!.url).searchParams;
    expect(q.get("limit")).toBe("50");
    expect(q.get("offset")).toBe("0");
    expect(q.get("org_id")).toBe("eq.7");
    expect(q.get("status")).toBe("eq.0");
    expect(q.get("is_hidden")).toBe("eq.true");
    expect(q.get("updated_at")).toBe("gt.2026-11-27T09:00:00.123456+00:00");
    expect(q.get("order")).toBe("updated_at.desc,id.desc");
    expect(q.get("or")).toBe(
      '(labels.cs.[{"name":"P1"}],labels.cs.[{"name":"p1"}],labels.cs.[{"name":"P2"}],labels.cs.[{"name":"p2"}])'
    );
    expect(calls[1]!.headers.Prefer).toBe("return=representation, count=exact");
    expect(calls[1]!.headers["x-pgai-include-hidden"]).toBe("true");
    expect(page).toEqual({ items: [{ id: "a" }] as any, offset: 0, total: 43 });
  });

  test("fetchIssuesPage does NOT fall back on non-404 RPC errors (401, 403, 500)", async () => {
    for (const status of [401, 403, 500]) {
      const calls = respondRpc({ message: `err ${status}` }, status);
      await expect(fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com" })).rejects.toThrow(
        /Failed to fetch issues/
      );
      expect(calls).toHaveLength(1);
    }
  });

  test("fetchIssuesPage turns a 416 for an offset past the end into an empty page on GET /issues fallback", async () => {
    respondFallback({ code: "PGRST103", message: "Requested range not satisfiable" }, 416, "*/43");
    const page = await fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com", offset: 60 });
    expect(page).toEqual({ items: [], offset: 60, total: 43 });
  });

  test("fetchIssuesPage keeps a 416 that is not about the offset an error on GET /issues fallback", async () => {
    respondFallback({ message: "range" }, 416);
    await expect(fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com" })).rejects.toThrow(/Failed to fetch issues/);
    respondFallback({ message: "range" }, 416, "*/43");
    await expect(fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com", offset: 10 })).rejects.toThrow(/Failed to fetch issues/);
  });

  test("fetchIssuesPage gives a null total when the fallback server sends no Content-Range", async () => {
    respondFallback([], 200);
    const page = await fetchIssuesPage({ apiKey: "k", apiBaseUrl: "https://api.example.com" });
    expect(page.total).toBeNull();
  });

  test("fetchIssues still returns the bare array", async () => {
    respondRpc({ items: [{ id: "a" }], total: 1 });
    expect(await fetchIssues({ apiKey: "k", apiBaseUrl: "https://api.example.com" })).toEqual([{ id: "a" }] as any);
  });

  test("issuesPageSummary", () => {
    expect(issuesPageSummary({ shown: 43, offset: 0, total: 43, status: "open" })).toBe("Showing 1–43 of 43 open issues.");
    expect(issuesPageSummary({ shown: 50, offset: 0, total: 120, status: "open" })).toBe(
      "Showing 1–50 of 120 open issues. Use --offset 50 for the next page, or --limit 120 for all."
    );
    expect(issuesPageSummary({ shown: 50, offset: 50, total: 120 })).toBe(
      "Showing 51–100 of 120 issues. Use --offset 100 for the next page, or --limit 120 for all."
    );
    // Over the server's 500 rows per request, --limit cannot fetch them all.
    expect(issuesPageSummary({ shown: 50, offset: 0, total: 900, status: "closed" })).toBe(
      "Showing 1–50 of 900 closed issues. Use --offset 50 for the next page."
    );
    expect(issuesPageSummary({ shown: 0, offset: 200, total: 120, status: "open" })).toBe(
      "Showing none of 120 open issues: --offset 200 is past the end."
    );
    expect(issuesPageSummary({ shown: 0, offset: 0, total: 0, status: "open" })).toBe("No open issues.");
    // The filters are named, so "no match" does not read as "no issues".
    expect(issuesPageSummary({ shown: 0, offset: 0, total: 0, status: "open", priorities: ["P1", "P2"] })).toBe(
      "No open P1/P2 issues."
    );
    expect(issuesPageSummary({ shown: 3, offset: 0, total: 3, priorities: ["P1"], updatedAfter: "2026-11-01T00:00:00Z" })).toBe(
      "Showing 1–3 of 3 P1 issues updated after 2026-11-01T00:00:00Z."
    );
    // An empty page that is not past the end is not blamed on the offset.
    expect(issuesPageSummary({ shown: 0, offset: 0, total: 43, status: "open" })).toBe("Showing none of 43 open issues.");
    expect(issuesPageSummary({ shown: 3, offset: 0, total: 3, status: "open", hiddenOnly: true })).toBe(
      "Showing 1–3 of 3 hidden open issues."
    );
    expect(issuesPageSummary({ shown: 20, offset: 0, total: null })).toBeNull();
    expect(issuesPageSummary({ shown: 50, offset: 0, total: 120 }, (n, v) => `${n}=${v}`)).toBe(
      "Showing 1–50 of 120 issues. Use offset=50 for the next page, or limit=120 for all."
    );
  });
});

describe("list filters and list rows (postgresai #543)", () => {
  test("parseIssuePriorities", () => {
    expect(parseIssuePriorities("p1, P2,P2")).toEqual(["P1", "P2"]);
    expect(parseIssuePriorities(["P3"])).toEqual(["P3"]);
    expect(() => parseIssuePriorities("")).toThrow("priority must list P1, P2 or P3");
    expect(() => parseIssuePriorities("P1,urgent")).toThrow("not 'URGENT'");
  });

  test("parseUpdatedAfter sends a time with an offset unchanged, microseconds kept", () => {
    // PostgREST gives microseconds; cutting them to milliseconds would make
    // gt.<an issue's updated_at> match that issue again.
    expect(parseUpdatedAfter("2026-11-27T09:00:00.123456+00:00", "updated-after")).toBe("2026-11-27T09:00:00.123456+00:00");
    expect(parseUpdatedAfter("2026-11-01T09:00:00-05:30", "updated-after")).toBe("2026-11-01T09:00:00-05:30");
    expect(parseUpdatedAfter("2026-11-01T09:00:00+15:59", "updated-after")).toBe("2026-11-01T09:00:00+15:59");
    expect(parseUpdatedAfter("2026-11-01T09:00:00Z", "updated-after")).toBe("2026-11-01T09:00:00Z");
  });

  test("parseUpdatedAfter: a bare date is midnight UTC; a time without an offset is UTC", () => {
    expect(parseUpdatedAfter("2026-11-01", "updated-after")).toBe("2026-11-01T00:00:00Z");
    expect(parseUpdatedAfter("2026-11-01T10:00", "updated-after")).toBe("2026-11-01T10:00Z");
    expect(parseUpdatedAfter(" 2026-11-01T10:00:05.5 ", "updated-after")).toBe("2026-11-01T10:00:05.5Z");
  });

  test("parseUpdatedAfter refuses anything but a full ISO date or time", () => {
    for (const bad of [
      "5", "yesterday", "", "2026-13-45", "2026-02-30", "2026-11-01 junk 10:00", "2026-11-01T25:00",
      "2026-11-01T10:61", "2026-11-01Z", "2026-11-01T10:00+5", "2026-11-01T10:00:00.123456+00:00x",
      "2026-11-01T10:00:00+16:00", "2026-11-01T10:00:00-23:00", // Postgres takes offsets up to ±15:59
    ]) {
      expect(() => parseUpdatedAfter(bad, "updated-after")).toThrow("ISO date");
    }
  });

  test("parseIssuesSort", () => {
    expect(parseIssuesSort("Updated")).toBe("updated");
    expect(parseIssuesSort("id")).toBe("id");
    expect(() => parseIssuesSort("created")).toThrow("sort must be id or updated");
  });

  test("issuePriorityFromLabels picks the most urgent P label in any letter case", () => {
    expect(issuePriorityFromLabels([{ name: "P3" }, { name: "P1" }])).toBe("P1");
    expect(issuePriorityFromLabels([{ name: "p2" }, { name: "p1" }])).toBe("P1");
    expect(issuePriorityFromLabels([{ name: " p2 " }])).toBe("P2");
    expect(issuePriorityFromLabels([{ name: "indexes" }])).toBeNull();
    expect(issuePriorityFromLabels(null)).toBeNull();
    expect(issuePriorityFromLabels(["P2"])).toBe("P2");
    expect(issuePriorityFromLabels(["p3"])).toBe("P3");
  });

  test("presentIssueListItem: label names, priority, status word, no is_hidden=false", () => {
    const row = presentIssueListItem({
      id: "a", title: "T", status: 0, created_at: "c", updated_at: "u", project_id: null, comment_count: 0,
      labels: [{ id: "x", name: "P2", color: "#000" }], is_hidden: false,
    });
    expect(row).toEqual({
      id: "a", title: "T", status: "open", priority: "P2", labels: ["P2"], created_at: "c", updated_at: "u",
      project_id: null, comment_count: 0,
    } as any);
  });
});
