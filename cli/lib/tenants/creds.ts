/**
 * Shared machine tenant manager (#1378): the per-tenant credentials endpoint.
 *
 * Serves the ECS container-credentials format on two paths per tenant, both behind the
 * tenant's own token (the file the tenant's pgai-mon reads via
 * AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE / PGAI_MON_RDS_CREDENTIALS_TOKEN_FILE):
 *
 *   GET /s3   the tenant's S3 session (pgai-shared-tenant-s3, limited to its prefix)
 *   GET /rds  the tenant's RDS host-stats session (the customer's role), RDS tenants only
 *
 * The token selects the tenant: a path never names one, so a tenant cannot ask for
 * another's credentials. And a token is honoured only from its tenant's own network
 * (allowFrom): a token copied out of one tenant is useless from another's.
 * Sessions are cached until five minutes before they expire.
 * In production the server binds 169.254.170.2:80 on a host dummy interface.
 */
import { createServer, type Server } from "node:http";
import { timingSafeEqual } from "node:crypto";
import type { AwsCreds } from "./sts";

export interface TenantCredSource {
  tenantId: string;
  token: string;
  s3: () => Promise<AwsCreds>;
  rds?: () => Promise<AwsCreds>;
  /** Whether a request from this address may use the token (the tenant's own network). */
  allowFrom?: (ip: string) => Promise<boolean>;
}

/** An IPv4 address (or IPv4-mapped IPv6, as Node reports it) within one of the IPv4 CIDRs. */
export function ipv4In(ip: string, cidrs: string[]): boolean {
  const toN = (a: string): number | null => {
    const p = a.split(".");
    if (p.length !== 4 || p.some((x) => !/^\d{1,3}$/.test(x) || Number(x) > 255)) return null;
    return p.reduce((n, x) => n * 256 + Number(x), 0);
  };
  const addr = toN(ip.replace(/^::ffff:/i, ""));
  if (addr === null) return false;
  return cidrs.some((c) => {
    const [net, bits] = c.split("/");
    const base = toN(net);
    const b = Number(bits);
    if (base === null || !(b >= 0 && b <= 32)) return false;
    const size = 2 ** (32 - b);
    return Math.floor(addr / size) === Math.floor(base / size);
  });
}

const REFRESH_MARGIN_MS = 5 * 60_000;

export class CredentialsEndpoint {
  private tenants = new Map<string, TenantCredSource>(); // by token
  private cache = new Map<string, AwsCreds>(); // `${tenant}/${kind}`
  private server?: Server;

  set(t: TenantCredSource): void {
    for (const [tok, v] of this.tenants) if (v.tenantId === t.tenantId) this.tenants.delete(tok);
    this.tenants.set(t.token, t);
  }

  /** Whether the tenant's token is registered (a restarted manager registers its running tenants again). */
  has(tenantId: string): boolean {
    for (const v of this.tenants.values()) if (v.tenantId === tenantId) return true;
    return false;
  }

  remove(tenantId: string): void {
    for (const [tok, v] of this.tenants) if (v.tenantId === tenantId) this.tenants.delete(tok);
    this.cache.delete(`${tenantId}/s3`);
    this.cache.delete(`${tenantId}/rds`);
  }

  private find(token: string | undefined): TenantCredSource | undefined {
    if (!token) return undefined;
    const want = Buffer.from(token);
    for (const [tok, v] of this.tenants) {
      const have = Buffer.from(tok);
      if (have.length === want.length && timingSafeEqual(have, want)) return v;
    }
    return undefined;
  }

  /** Answers one request; exported for tests. Returns [status, body]. */
  async answer(path: string, authorization: string | undefined, now = Date.now(), remote?: string): Promise<[number, string]> {
    const t = this.find(authorization?.trim());
    if (!t) return [401, JSON.stringify({ message: "unknown token" })];
    if (t.allowFrom && !(remote && (await t.allowFrom(remote).catch(() => false)))) {
      return [403, JSON.stringify({ message: "this token is not valid from this address" })];
    }
    const kind = path.replace(/\?.*$/, "").replace(/\/+$/, "");
    const get = kind === "/s3" ? t.s3 : kind === "/rds" ? t.rds : undefined;
    if (!get) return [404, JSON.stringify({ message: "no such credentials" })];
    const key = `${t.tenantId}${kind}`;
    let c = this.cache.get(key);
    if (!c || (c.expiresAt !== undefined && c.expiresAt - REFRESH_MARGIN_MS <= now)) {
      try {
        c = await get();
      } catch (e) {
        return [503, JSON.stringify({ message: `credentials unavailable: ${(e as Error).message}` })];
      }
      this.cache.set(key, c);
    }
    return [
      200,
      JSON.stringify({
        AccessKeyId: c.accessKeyId,
        SecretAccessKey: c.secretAccessKey,
        Token: c.sessionToken,
        Expiration: c.expiresAt ? new Date(c.expiresAt).toISOString() : undefined,
      }),
    ];
  }

  listen(host: string, port: number): Promise<void> {
    this.server = createServer((req, res) => {
      if (req.method !== "GET") {
        res.writeHead(405).end();
        return;
      }
      this.answer(req.url ?? "/", req.headers.authorization, Date.now(), req.socket.remoteAddress).then(([status, body]) => {
        res.writeHead(status, { "content-type": "application/json" }).end(body);
      });
    });
    return new Promise((resolve, reject) => {
      this.server!.once("error", reject);
      this.server!.listen(port, host, () => resolve());
    });
  }

  close(): Promise<void> {
    return new Promise((resolve) => (this.server ? this.server.close(() => resolve()) : resolve()));
  }
}
