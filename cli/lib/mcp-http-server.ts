/**
 * Hosted DBLab + Joe MCP over Streamable HTTP, behind OAuth (DBLab 5 · E3).
 *
 * For agents that cannot spawn a local process: Lovable, Bolt, v0, Devin,
 * Claude web, Codex cloud. One endpoint, per the MCP spec (2025-06-18):
 *
 *   POST   /mcp    JSON-RPC 2.0 (initialize, tools/list, tools/call, ...)
 *   GET    /mcp    SSE stream for server → client messages (needs a session)
 *   DELETE /mcp    end the session
 *   GET    /.well-known/oauth-protected-resource[/mcp]   RFC 9728 metadata
 *
 * Every /mcp request needs `Authorization: Bearer <token>`. No token or a bad
 * one → 401 with `WWW-Authenticate: Bearer resource_metadata="..."`, which is
 * how an MCP client finds the authorization server and starts the OAuth flow.
 * A token without the connect scope → 403 insufficient_scope. Per-tool scope
 * (dblab:read vs dblab:write) is checked on each tools/call.
 *
 * Token checks are injected ({@link TokenVerifier}): a JWT/introspection check
 * against the real authorization server in production, a stub in tests. A
 * session is bound to the token's subject; another subject gets 404 for it.
 *
 * The hosted surface runs the same 18 tools as stdio with `hosted: true`: no
 * DSN connections and no git reads from the server.
 */

import { createHash, randomUUID } from "crypto";
import { createServer, type IncomingMessage, type ServerResponse, type Server as HttpServer } from "http";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { WebStandardStreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js";
import { CallToolRequestSchema, ListToolsRequestSchema, isInitializeRequest } from "@modelcontextprotocol/sdk/types.js";
import { HttpStatusError } from "./util";
import type { AuthInfo } from "@modelcontextprotocol/sdk/server/auth/types.js";

import pkg from "../package.json";
import { DBLAB_MCP_TOOLS, DBLAB_SCOPES, handleDblabToolCall, type DblabMcpBackend } from "./dblab-mcp";

export interface TokenInfo {
  /** Stable user id (sub). Sessions are bound to it. */
  subject: string;
  scopes: string[];
  clientId?: string;
  /** Seconds since epoch. */
  expiresAt?: number;
  /** Anything the backend factory needs (e.g. the platform access token to act as). */
  extra?: Record<string, unknown>;
}

/** null (or a throw) = token rejected. */
export type TokenVerifier = (token: string) => Promise<TokenInfo | null>;

export interface McpHttpOptions {
  verifyToken: TokenVerifier;
  /** The protected resource: the public URL of the /mcp endpoint. */
  resourceUrl: string;
  /** OAuth authorization server issuer URL(s). */
  authorizationServers: string[];
  /** The backend a caller's tool calls run on. */
  backendFor: (token: TokenInfo) => DblabMcpBackend;
  /** Scopes needed to connect at all. Default: dblab:read. */
  connectScopes?: string[];
  scopesSupported?: string[];
  uiBaseUrl?: string;
  /** Path of the endpoint. Default /mcp. */
  path?: string;
  /** Idle sessions are closed after this. Default 30 min. */
  sessionTtlMs?: number;
  /** Maximum concurrent active sessions before rejecting new ones with 429. Default 256. */
  maxSessions?: number;
  /** Maximum concurrent active sessions per OAuth subject before evicting that subject's oldest. Default 8. */
  maxSessionsPerSubject?: number;
  /** Answer POSTs with JSON instead of an SSE stream. Default true. */
  enableJsonResponse?: boolean;
  /** Browser Origins allowed (DNS-rebinding guard). Requests without Origin pass. */
  allowedOrigins?: string[];
  documentationUrl?: string;
  now?: () => number;
}

export const DEFAULT_MAX_SESSIONS = 256;
export const DEFAULT_MAX_SESSIONS_PER_SUBJECT = 8;
export const DEFAULT_MAX_CONNECTIONS = 128;
export const DEFAULT_REQUEST_TIMEOUT_MS = 30_000;

interface Session {
  transport: WebStandardStreamableHTTPServerTransport;
  server: Server;
  subject: string;
  lastSeen: number;
}

export interface McpHttpHandler {
  handle(req: Request): Promise<Response>;
  /** Verify Bearer token from headers before buffering a request body. Returns a 401/403 Response on failure, or null if valid. */
  verifyPreAuth?(headers: Headers): Promise<Response | null>;
  sessionCount(): number;
  close(): Promise<void>;
}

const json = (status: number, body: unknown, headers: Record<string, string> = {}): Response =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", ...headers } });

const rpcError = (status: number, code: number, message: string, headers: Record<string, string> = {}): Response =>
  json(status, { jsonrpc: "2.0", error: { code, message }, id: null }, headers);

/** RFC 9728 path: /.well-known/oauth-protected-resource + the resource's path. */
export function protectedResourceMetadataUrl(resourceUrl: string): string {
  const u = new URL(resourceUrl);
  const p = u.pathname === "/" ? "" : u.pathname.replace(/\/+$/, "");
  return `${u.origin}/.well-known/oauth-protected-resource${p}`;
}

export function createMcpHttpHandler(opts: McpHttpOptions): McpHttpHandler {
  const path = opts.path ?? "/mcp";
  const now = opts.now ?? Date.now;
  const ttl = opts.sessionTtlMs ?? 30 * 60_000;
  const maxSessions = Math.max(1, Math.floor(opts.maxSessions ?? DEFAULT_MAX_SESSIONS));
  const maxSessionsPerSubject = Math.max(1, Math.floor(opts.maxSessionsPerSubject ?? DEFAULT_MAX_SESSIONS_PER_SUBJECT));
  const connectScopes = opts.connectScopes ?? ["dblab:read"];
  const scopesSupported = opts.scopesSupported ?? DBLAB_SCOPES;
  const metadataUrl = protectedResourceMetadataUrl(opts.resourceUrl);
  const sessions = new Map<string, Session>();
  let pendingInits = 0;

  const metadata = {
    resource: opts.resourceUrl,
    authorization_servers: opts.authorizationServers,
    scopes_supported: scopesSupported,
    bearer_methods_supported: ["header"],
    resource_name: "PostgresAI DBLab + Joe MCP",
    ...(opts.documentationUrl ? { resource_documentation: opts.documentationUrl } : {}),
  };

  const challenge = (error?: string, description?: string, scope?: string): string => {
    const parts = [`resource_metadata="${metadataUrl}"`];
    if (error) parts.push(`error="${error}"`);
    if (description) parts.push(`error_description="${description.replace(/"/g, "'")}"`);
    if (scope) parts.push(`scope="${scope}"`);
    return `Bearer ${parts.join(", ")}`;
  };

  const unauthorized = (error?: string, description?: string): Response =>
    json(401, { error: error ?? "unauthorized", error_description: description ?? "bearer token required" }, {
      "www-authenticate": challenge(error, description),
    });

  async function authenticate(req: Request): Promise<{ info: TokenInfo; token: string } | Response> {
    const h = req.headers.get("authorization") ?? "";
    const m = /^Bearer\s+([A-Za-z0-9\-._~+/]+=*)\s*$/i.exec(h);
    if (!m) return unauthorized();
    let info: TokenInfo | null = null;
    try {
      info = await opts.verifyToken(m[1]);
    } catch {
      info = null;
    }
    if (!info || !info.subject) return unauthorized("invalid_token", "token is invalid");
    if (info.expiresAt !== undefined && info.expiresAt * 1000 <= now()) {
      return unauthorized("invalid_token", "token expired");
    }
    const missing = connectScopes.filter((s) => !info!.scopes.includes(s));
    if (missing.length) {
      return json(403, { error: "insufficient_scope", error_description: `needs ${missing.join(" ")}` }, {
        "www-authenticate": challenge("insufficient_scope", `needs ${missing.join(" ")}`, connectScopes.join(" ")),
      });
    }
    return { info, token: m[1] };
  }

  function newServer(): Server {
    const server = new Server(
      { name: "postgresai-dblab-mcp", version: pkg.version, title: "PostgresAI DBLab + Joe" },
      { capabilities: { tools: {} } },
    );
    server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: DBLAB_MCP_TOOLS }));
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    server.setRequestHandler(CallToolRequestSchema, async (req, extra): Promise<any> => {
      const auth = extra.authInfo;
      const info = auth?.extra?.tokenInfo as TokenInfo | undefined;
      if (!auth || !info) {
        return { content: [{ type: "text", text: JSON.stringify({ ok: false, error: "unauthenticated" }) }], isError: true };
      }
      return handleDblabToolCall(
        { params: { name: req.params.name, arguments: req.params.arguments as Record<string, unknown> | undefined } },
        { backend: opts.backendFor(info), hosted: true, scopes: auth.scopes, uiBaseUrl: opts.uiBaseUrl },
      );
    });
    return server;
  }

  function closeSession(s: Session): void {
    void s.transport.close().catch(() => {});
    void s.server.close().catch(() => {});
  }

  function sweep(): void {
    const cutoff = now() - ttl;
    for (const [id, s] of sessions) {
      if (s.lastSeen < cutoff) {
        sessions.delete(id);
        closeSession(s);
      }
    }
  }

  function countSessionsForSubject(subject: string): number {
    let count = 0;
    for (const s of sessions.values()) {
      if (s.subject === subject) count++;
    }
    return count;
  }

  function evictOldestForSubject(subject: string): boolean {
    let oldestId: string | null = null;
    let oldestSeen = Infinity;
    for (const [id, s] of sessions) {
      if (s.subject === subject && s.lastSeen < oldestSeen) {
        oldestSeen = s.lastSeen;
        oldestId = id;
      }
    }
    if (oldestId !== null) {
      const s = sessions.get(oldestId);
      sessions.delete(oldestId);
      if (s) closeSession(s);
      return true;
    }
    return false;
  }

  const cors = (req: Request): Record<string, string> => {
    const origin = req.headers.get("origin");
    if (!origin || !opts.allowedOrigins?.includes(origin)) return {};
    return {
      "access-control-allow-origin": origin,
      "access-control-allow-headers": "authorization, content-type, mcp-session-id, mcp-protocol-version, last-event-id",
      "access-control-allow-methods": "GET, POST, DELETE, OPTIONS",
      "access-control-expose-headers": "mcp-session-id, www-authenticate",
      vary: "Origin",
    };
  };

  const withHeaders = (res: Response, extra: Record<string, string>): Response => {
    if (!Object.keys(extra).length) return res;
    const h = new Headers(res.headers);
    for (const [k, v] of Object.entries(extra)) h.set(k, v);
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
  };

  async function handleMcp(req: Request): Promise<Response> {
    const auth = await authenticate(req);
    if (auth instanceof Response) return auth;
    const { info, token } = auth;
    const authInfo: AuthInfo = {
      token,
      clientId: info.clientId ?? info.subject,
      scopes: info.scopes,
      expiresAt: info.expiresAt,
      resource: new URL(opts.resourceUrl),
      extra: { tokenInfo: info },
    };
    sweep();

    const sid = req.headers.get("mcp-session-id");
    if (sid) {
      const s = sessions.get(sid);
      // Someone else's session looks the same as a gone one.
      if (!s || s.subject !== info.subject) return rpcError(404, -32001, "session not found");
      s.lastSeen = now();
      const res = await s.transport.handleRequest(req, { authInfo });
      if (req.method === "DELETE") sessions.delete(sid);
      return res;
    }

    if (req.method !== "POST") return rpcError(400, -32000, "mcp-session-id header is required");
    let body: unknown;
    try {
      body = await req.json();
    } catch {
      return rpcError(400, -32700, "parse error");
    }
    const isInit = Array.isArray(body) ? body.some(isInitializeRequest) : isInitializeRequest(body);
    if (!isInit) return rpcError(400, -32000, "no session: send initialize first");
    const subjectCount = countSessionsForSubject(info.subject);
    if (subjectCount < maxSessionsPerSubject && sessions.size + pendingInits >= maxSessions) {
      return rpcError(429, -32000, `too many active sessions (max ${maxSessions})`, { "retry-after": "60" });
    }

    pendingInits++;
    let reserved = true;
    const releaseReservation = () => {
      if (reserved) {
        reserved = false;
        pendingInits = Math.max(0, pendingInits - 1);
      }
    };
    try {
      const server = newServer();
      const transport: WebStandardStreamableHTTPServerTransport = new WebStandardStreamableHTTPServerTransport({
        sessionIdGenerator: () => randomUUID(),
        enableJsonResponse: opts.enableJsonResponse ?? true,
        onsessioninitialized: (id) => {
          releaseReservation();
          while (countSessionsForSubject(info.subject) >= maxSessionsPerSubject) {
            if (!evictOldestForSubject(info.subject)) break;
          }
          // Never evict another tenant's session; global cap is enforced via pendingInits above.
          sessions.set(id, { transport, server, subject: info.subject, lastSeen: now() });
        },
        onsessionclosed: (id) => {
          const s = sessions.get(id);
          sessions.delete(id);
          if (s) void s.server.close().catch(() => {});
        },
      });
      await server.connect(transport);
      return await transport.handleRequest(req, { parsedBody: body, authInfo });
    } finally {
      releaseReservation();
    }
  }

  return {
    async verifyPreAuth(headers) {
      const probe = new Request(opts.resourceUrl, { method: "POST", headers });
      const auth = await authenticate(probe);
      return auth instanceof Response ? auth : null;
    },
    async handle(req) {
      const url = new URL(req.url);
      const origin = req.headers.get("origin");
      if (origin && opts.allowedOrigins && !opts.allowedOrigins.includes(origin)) {
        return json(403, { error: "origin not allowed" });
      }
      const extra = cors(req);
      if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: extra });

      const wellKnown = "/.well-known/oauth-protected-resource";
      if (url.pathname === wellKnown || url.pathname === new URL(metadataUrl).pathname) {
        if (req.method !== "GET") return json(405, { error: "method not allowed" }, { allow: "GET" });
        return withHeaders(json(200, metadata, { "cache-control": "max-age=3600" }), extra);
      }
      if (url.pathname === path) {
        if (!["GET", "POST", "DELETE"].includes(req.method)) {
          return json(405, { error: "method not allowed" }, { allow: "GET, POST, DELETE" });
        }
        return withHeaders(await handleMcp(req), extra);
      }
      return json(404, { error: "not found" });
    },
    sessionCount: () => sessions.size,
    async close() {
      const all = [...sessions.values()];
      sessions.clear();
      await Promise.all(all.map((s) => Promise.all([s.transport.close().catch(() => {}), s.server.close().catch(() => {})])));
    },
  };
}

// ---------------------------------------------------------------------------
// node:http adapter (the CLI ships for Node; Bun runs it too)
// ---------------------------------------------------------------------------

const MAX_BODY = 4 * 1024 * 1024;
const BEARER_HEADER_RE = /^Bearer\s+[A-Za-z0-9\-._~+/]+=*\s*$/i;

function buildHeaders(req: IncomingMessage): Headers {
  const headers = new Headers();
  for (const [k, v] of Object.entries(req.headers)) {
    if (Array.isArray(v)) v.forEach((x) => headers.append(k, x));
    else if (v !== undefined) headers.set(k, v);
  }
  return headers;
}

function isUnauthenticatedPublicRequest(req: IncomingMessage, base: string): boolean {
  if (req.method === "OPTIONS") return true;
  if (req.method === "GET") {
    try {
      const pathname = new URL(req.url ?? "/", base).pathname;
      if (pathname === "/.well-known/oauth-protected-resource" || pathname.startsWith("/.well-known/oauth-protected-resource/")) {
        return true;
      }
    } catch {
      return false;
    }
  }
  return false;
}

async function toWebRequest(req: IncomingMessage, base: string, readBody = true): Promise<Request> {
  const headers = buildHeaders(req);
  let body: Buffer | undefined;
  if (readBody && req.method !== "GET" && req.method !== "HEAD" && req.method !== "OPTIONS") {
    const contentLength = Number(req.headers["content-length"]);
    if (Number.isFinite(contentLength) && contentLength > MAX_BODY) {
      throw new Error("body too large");
    }
    const chunks: Buffer[] = [];
    let size = 0;
    for await (const c of req) {
      size += (c as Buffer).length;
      if (size > MAX_BODY) throw new Error("body too large");
      chunks.push(c as Buffer);
    }
    body = Buffer.concat(chunks);
  }
  return new Request(new URL(req.url ?? "/", base).toString(), { method: req.method, headers, body });
}

async function writeWebResponse(res: ServerResponse, r: Response, extraHeaders?: Record<string, string>): Promise<void> {
  const headers: Record<string, string> = {};
  r.headers.forEach((v, k) => {
    headers[k] = v;
  });
  if (extraHeaders) Object.assign(headers, extraHeaders);
  res.writeHead(r.status, headers);
  if (!r.body) {
    res.end();
    return;
  }
  const reader = r.body.getReader();
  res.on("close", () => {
    void reader.cancel().catch(() => {});
  });
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    res.write(value);
  }
  res.end();
}

/** Bracket bare IPv6 literals (e.g. `::1` -> `[::1]`) for `http://<host>:<port>` URLs. */
export function formatHostForUrl(host: string): string {
  const h = host.trim();
  if (h.includes(":") && !h.startsWith("[") && !h.endsWith("]")) {
    return `[${h}]`;
  }
  return h;
}

export function serveMcpHttp(
  handler: McpHttpHandler,
  p: { port: number; host: string; maxConnections?: number; requestTimeoutMs?: number },
): Promise<HttpServer> {
  const base = `http://${formatHostForUrl(p.host)}:${p.port}`;
  const server = createServer((req, res) => {
    const authHeader = Array.isArray(req.headers.authorization)
      ? req.headers.authorization[0] ?? ""
      : (req.headers.authorization ?? "");
    const isPublic = isUnauthenticatedPublicRequest(req, base);
    const skipBodyForPreAuth = !isPublic && !BEARER_HEADER_RE.test(authHeader);

    const run = async (): Promise<{ resp: Response; closeAfter: boolean }> => {
      if (skipBodyForPreAuth) {
        const wr = await toWebRequest(req, base, false);
        const resp = await handler.handle(wr);
        return { resp, closeAfter: resp.status === 401 || resp.status === 403 };
      }
      if (!isPublic && handler.verifyPreAuth) {
        const denied = await handler.verifyPreAuth(buildHeaders(req));
        if (denied) return { resp: denied, closeAfter: true };
      }
      const wr = await toWebRequest(req, base, true);
      return { resp: await handler.handle(wr), closeAfter: false };
    };

    run()
      .then(({ resp, closeAfter }) =>
        writeWebResponse(res, resp, closeAfter ? { connection: "close" } : undefined).then(() => closeAfter),
      )
      .then((closeAfter) => {
        if (closeAfter) {
          res.once("finish", () => {
            if (!req.destroyed) req.destroy();
          });
        }
      })
      .catch((err) => {
        const isTooLarge = err instanceof Error && err.message === "body too large";
        if (!res.headersSent) {
          res.writeHead(isTooLarge ? 413 : 500, {
            "content-type": "application/json",
            connection: "close",
          });
        }
        res.end(JSON.stringify({ error: isTooLarge ? "payload too large" : "internal error" }));
        res.once("finish", () => {
          if (!req.destroyed) req.destroy();
        });
      });
  });
  server.maxConnections = p.maxConnections ?? DEFAULT_MAX_CONNECTIONS;
  server.requestTimeout = p.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS;
  server.headersTimeout = Math.min(10_000, server.requestTimeout);
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(p.port, p.host, () => resolve(server));
  });
}

// ---------------------------------------------------------------------------
// Default verifier: a PostgresAI access token as the bearer
// ---------------------------------------------------------------------------

/**
 * Accepts a PostgresAI access token as the bearer and checks it against the
 * platform (one cheap rpc, cached). Grants both DBLab scopes: an API key acts
 * as its owner. A real OAuth authorization server plugs in instead via
 * `verifyToken`; this one keeps `pgai mcp serve` usable on day one.
 */
export function platformTokenVerifier(p: {
  check: (token: string) => Promise<{ subject: string } | null>;
  cacheMs?: number;
  maxEntries?: number;
  now?: () => number;
}): TokenVerifier {
  // Separate valid and rejected caches so a flood of bogus tokens cannot evict valid tokens.
  const validCache = new Map<string, { at: number; info: TokenInfo }>();
  const rejectedCache = new Map<string, { at: number }>();
  const ms = p.cacheMs ?? 60_000;
  const maxEntries = Math.max(1, Math.floor(p.maxEntries ?? 1000));
  const now = p.now ?? Date.now;
  const evictMap = <V extends { at: number }>(m: Map<string, V>, ts: number) => {
    if (m.size < maxEntries) return;
    for (const [k, v] of m) {
      if (ts - v.at >= ms) m.delete(k);
    }
    while (m.size >= maxEntries) {
      const oldestKey = m.keys().next().value;
      if (oldestKey === undefined) break;
      m.delete(oldestKey);
    }
  };
  return async (token) => {
    const ts = now();
    const validHit = validCache.get(token);
    if (validHit && ts - validHit.at < ms) {
      validCache.delete(token);
      validCache.set(token, validHit);
      return validHit.info;
    }
    if (validHit) validCache.delete(token);

    const rejHit = rejectedCache.get(token);
    if (rejHit && ts - rejHit.at < ms) {
      rejectedCache.delete(token);
      rejectedCache.set(token, rejHit);
      return null;
    }
    if (rejHit) rejectedCache.delete(token);

    let r: { subject: string } | null;
    try {
      r = await p.check(token);
    } catch {
      // Transient Platform failure: fail closed for this request, but do NOT cache as rejected.
      return null;
    }
    const writeTs = now();
    if (r) {
      const info: TokenInfo = { subject: r.subject, scopes: [...DBLAB_SCOPES], extra: { apiKey: token } };
      evictMap(validCache, writeTs);
      validCache.set(token, { at: writeTs, info });
      return info;
    }
    evictMap(rejectedCache, writeTs);
    rejectedCache.set(token, { at: writeTs });
    return null;
  };
}

/**
 * Build the `check` callback for {@link platformTokenVerifier} using a
 * Platform API call (e.g. `listProjects`). Explicit auth denials (401/403)
 * return `null` so rejected tokens populate the negative cache; transient
 * network or 5xx errors are rethrown so they fail closed without caching.
 */
export function createPlatformApiKeyChecker(p: {
  verify: (token: string) => Promise<unknown>;
}): (token: string) => Promise<{ subject: string } | null> {
  return async (token: string) => {
    try {
      await p.verify(token);
      return { subject: `pgai:${createHash("sha256").update(token).digest("hex").slice(0, 16)}` };
    } catch (err) {
      if (err instanceof HttpStatusError && (err.status === 401 || err.status === 403)) {
        return null;
      }
      throw err;
    }
  };
}
