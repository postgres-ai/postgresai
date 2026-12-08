import { describe, expect, test } from "bun:test";
import { CredentialsEndpoint, ipv4In } from "../lib/tenants/creds";
import { parseAssumeRole, signV4, tenantS3Policy } from "../lib/tenants/sts";

const creds = (id: string, expiresAt?: number) => ({ accessKeyId: id, secretAccessKey: `s-${id}`, sessionToken: `t-${id}`, expiresAt });

describe("credentials endpoint", () => {
  test("a token gets only its own tenant's sessions; the path never names a tenant", async () => {
    const ep = new CredentialsEndpoint();
    ep.set({ tenantId: "a", token: "tok-a", s3: async () => creds("A3"), rds: async () => creds("AR") });
    ep.set({ tenantId: "b", token: "tok-b", s3: async () => creds("B3") });
    const [s1, b1] = await ep.answer("/s3", "tok-a");
    expect(s1).toBe(200);
    expect(JSON.parse(b1).AccessKeyId).toBe("A3");
    expect(JSON.parse((await ep.answer("/rds", "tok-a"))[1]).AccessKeyId).toBe("AR");
    expect(JSON.parse((await ep.answer("/s3", "tok-b"))[1]).AccessKeyId).toBe("B3");
    expect((await ep.answer("/rds", "tok-b"))[0]).toBe(404); // not an RDS tenant
    expect((await ep.answer("/s3", "tok-x"))[0]).toBe(401);
    expect((await ep.answer("/s3", undefined))[0]).toBe(401);
    expect((await ep.answer("/s3/b", "tok-a"))[0]).toBe(404);
  });

  test("a token is honoured only from its tenant's own network (found by story S9)", async () => {
    const ep = new CredentialsEndpoint();
    ep.set({ tenantId: "a", token: "tok-a", s3: async () => creds("A3"), allowFrom: async (ip) => ipv4In(ip, ["10.200.0.64/26"]) });
    expect((await ep.answer("/s3", "tok-a", Date.now(), "10.200.0.66"))[0]).toBe(200);
    expect((await ep.answer("/s3", "tok-a", Date.now(), "::ffff:10.200.0.66"))[0]).toBe(200);
    // B's network, the host, no address: refused
    expect((await ep.answer("/s3", "tok-a", Date.now(), "10.200.0.130"))[0]).toBe(403);
    expect((await ep.answer("/s3", "tok-a", Date.now(), "127.0.0.1"))[0]).toBe(403);
    expect((await ep.answer("/s3", "tok-a", Date.now()))[0]).toBe(403);
    // a failing check refuses too
    ep.set({ tenantId: "a", token: "tok-a", s3: async () => creds("A3"), allowFrom: async () => { throw new Error("docker down"); } });
    expect((await ep.answer("/s3", "tok-a", Date.now(), "10.200.0.66"))[0]).toBe(403);
  });

  test("has: a restarted manager knows which running tenants to register again", () => {
    const ep = new CredentialsEndpoint();
    expect(ep.has("a")).toBe(false);
    ep.set({ tenantId: "a", token: "tok-a", s3: async () => creds("A3") });
    expect(ep.has("a")).toBe(true);
    ep.remove("a");
    expect(ep.has("a")).toBe(false);
  });

  test("ipv4In", () => {
    expect(ipv4In("10.200.0.127", ["10.200.0.64/26"])).toBe(true);
    expect(ipv4In("10.200.0.128", ["10.200.0.64/26"])).toBe(false);
    expect(ipv4In("10.200.0.63", ["10.200.0.64/26"])).toBe(false);
    expect(ipv4In("fd70::1", ["10.200.0.64/26"])).toBe(false);
    expect(ipv4In("1.2.3.4", ["0.0.0.0/0"])).toBe(true);
    expect(ipv4In("10.200.0.66", [])).toBe(false);
  });

  test("sessions are cached until 5 minutes before expiry, then refreshed", async () => {
    let n = 0;
    const ep = new CredentialsEndpoint();
    const now = 1_000_000_000_000;
    ep.set({ tenantId: "a", token: "tok", s3: async () => creds(`c${++n}`, now + 10 * 60_000) });
    expect(JSON.parse((await ep.answer("/s3", "tok", now))[1]).AccessKeyId).toBe("c1");
    expect(JSON.parse((await ep.answer("/s3", "tok", now + 4 * 60_000))[1]).AccessKeyId).toBe("c1");
    expect(JSON.parse((await ep.answer("/s3", "tok", now + 6 * 60_000))[1]).AccessKeyId).toBe("c2");
  });

  test("a rotated token replaces the old one; removal revokes", async () => {
    const ep = new CredentialsEndpoint();
    ep.set({ tenantId: "a", token: "old", s3: async () => creds("A") });
    ep.set({ tenantId: "a", token: "new", s3: async () => creds("A") });
    expect((await ep.answer("/s3", "old"))[0]).toBe(401);
    expect((await ep.answer("/s3", "new"))[0]).toBe(200);
    ep.remove("a");
    expect((await ep.answer("/s3", "new"))[0]).toBe(401);
  });

  test("an STS failure is a 503 with the reason, not a crash", async () => {
    const ep = new CredentialsEndpoint();
    ep.set({ tenantId: "a", token: "tok", s3: async () => { throw new Error("AccessDenied"); } });
    const [s, b] = await ep.answer("/s3", "tok");
    expect(s).toBe(503);
    expect(b).toContain("AccessDenied");
  });
});

describe("sts helpers", () => {
  test("the tenant S3 policy allows only its prefix", () => {
    const p = tenantS3Policy("bkt", "/tenants/abc/") as { Statement: { Resource: string[]; Condition?: unknown }[] };
    expect(p.Statement[0].Resource).toEqual(["arn:aws:s3:::bkt/tenants/abc/*"]);
    expect(JSON.stringify(p.Statement[1].Condition)).toContain("tenants/abc/*");
  });

  test("AssumeRole replies are parsed; errors carry the service's message", () => {
    const ok = `<AssumeRoleResponse><AssumeRoleResult><Credentials><AccessKeyId>AK</AccessKeyId><SecretAccessKey>SK</SecretAccessKey><SessionToken>ST</SessionToken><Expiration>2026-12-04T01:00:00Z</Expiration></Credentials></AssumeRoleResult></AssumeRoleResponse>`;
    expect(parseAssumeRole(ok)).toEqual({ accessKeyId: "AK", secretAccessKey: "SK", sessionToken: "ST", expiresAt: Date.parse("2026-12-04T01:00:00Z") });
    expect(() => parseAssumeRole("<ErrorResponse><Error><Message>Denied</Message></Error></ErrorResponse>")).toThrow("Denied");
  });

  test("SigV4 headers are deterministic and scoped to region and service", () => {
    const h = signV4({
      url: "https://sts.us-east-1.amazonaws.com/",
      body: "Action=AssumeRole",
      region: "us-east-1",
      service: "sts",
      creds: { accessKeyId: "AKID", secretAccessKey: "SECRET" },
      now: new Date("2026-12-04T00:00:00Z"),
    });
    expect(h.authorization).toStartWith("AWS4-HMAC-SHA256 Credential=AKID/20261204/us-east-1/sts/aws4_request");
    expect(h["x-amz-date"]).toBe("20261204T000000Z");
    const again = signV4({
      url: "https://sts.us-east-1.amazonaws.com/",
      body: "Action=AssumeRole",
      region: "us-east-1",
      service: "sts",
      creds: { accessKeyId: "AKID", secretAccessKey: "SECRET" },
      now: new Date("2026-12-04T00:00:00Z"),
    });
    expect(again.authorization).toBe(h.authorization);
  });
});

describe("host credential from Secrets Manager", () => {
  test("GetSecretValue is a signed JSON POST naming the secret; the target header is signed", async () => {
    const { secretString } = await import("../lib/tenants/sts");
    let seen: { url: string; headers: Record<string, string>; body: string } | null = null;
    const f = (async (url: string, init: RequestInit) => {
      seen = { url, headers: init.headers as Record<string, string>, body: String(init.body) };
      return new Response(JSON.stringify({ SecretString: "cred-123\n" }), { status: 200 });
    }) as unknown as typeof fetch;
    const v = await secretString({ accessKeyId: "AK", secretAccessKey: "SK", sessionToken: "ST" }, { secretId: "denis/host-credential", region: "us-east-1" }, f);
    expect(v).toBe("cred-123");
    expect(seen!.url).toBe("https://secretsmanager.us-east-1.amazonaws.com/");
    expect(JSON.parse(seen!.body)).toEqual({ SecretId: "denis/host-credential" });
    expect(seen!.headers["x-amz-target"]).toBe("secretsmanager.GetSecretValue");
    expect(seen!.headers["content-type"]).toBe("application/x-amz-json-1.1");
    expect(seen!.headers.authorization).toContain("SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token;x-amz-target");
  });
});
