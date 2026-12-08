/**
 * Shared machine tenant manager (#1378): STS AssumeRole with SigV4, no AWS SDK.
 *
 * The manager runs on the host and is the only user of the instance role. For each
 * tenant it assumes a role with a session policy (the tenant's S3 prefix only; or, for
 * RDS host stats, the collector role and then the customer's role) and serves the
 * result on the credentials endpoint. Also works against MinIO's STS (development).
 */
import { createHash, createHmac } from "node:crypto";

export interface AwsCreds {
  accessKeyId: string;
  secretAccessKey: string;
  sessionToken?: string;
  /** epoch ms; undefined for static keys */
  expiresAt?: number;
}

const sha256 = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const hmac = (k: Buffer | string, s: string) => createHmac("sha256", k).update(s).digest();

const enc = (s: string) => encodeURIComponent(s).replace(/[!'()*]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`);

/** SigV4 headers for a request to `url` (default: POST of a form body, service `sts`). */
export function signV4(opts: {
  url: string;
  body: string;
  region: string;
  service: string;
  creds: AwsCreds;
  now?: Date;
  method?: string;
  contentType?: string;
  /** More headers to send and sign (e.g. x-amz-target). */
  extraHeaders?: Record<string, string>;
}): Record<string, string> {
  const u = new URL(opts.url);
  const now = opts.now ?? new Date();
  const amzDate = now.toISOString().replace(/[:-]|\.\d{3}/g, "");
  const date = amzDate.slice(0, 8);
  const headers: Record<string, string> = {
    host: u.host,
    "x-amz-content-sha256": sha256(opts.body),
    "x-amz-date": amzDate,
  };
  const ct = opts.contentType ?? (opts.method && opts.method !== "POST" ? undefined : "application/x-www-form-urlencoded; charset=utf-8");
  if (ct) headers["content-type"] = ct;
  if (opts.creds.sessionToken) headers["x-amz-security-token"] = opts.creds.sessionToken;
  for (const [k, v] of Object.entries(opts.extraHeaders ?? {})) headers[k.toLowerCase()] = v;
  const names = Object.keys(headers).sort();
  const query = [...u.searchParams.entries()]
    .map(([k, v]) => [enc(k), enc(v)])
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] < b[1] ? -1 : 1))
    .map(([k, v]) => `${k}=${v}`)
    .join("&");
  const canonical = [
    opts.method ?? "POST",
    u.pathname.split("/").map((seg) => enc(decodeURIComponent(seg))).join("/") || "/",
    query,
    names.map((n) => `${n}:${headers[n].trim()}\n`).join(""),
    names.join(";"),
    headers["x-amz-content-sha256"],
  ].join("\n");
  const scope = `${date}/${opts.region}/${opts.service}/aws4_request`;
  const toSign = ["AWS4-HMAC-SHA256", amzDate, scope, sha256(canonical)].join("\n");
  let k: Buffer = hmac(`AWS4${opts.creds.secretAccessKey}`, date);
  k = hmac(k, opts.region);
  k = hmac(k, opts.service);
  k = hmac(k, "aws4_request");
  const signature = createHmac("sha256", k).update(toSign).digest("hex");
  headers.authorization =
    `AWS4-HMAC-SHA256 Credential=${opts.creds.accessKeyId}/${scope}, SignedHeaders=${names.join(";")}, Signature=${signature}`;
  return headers;
}

const tag = (xml: string, name: string): string | undefined => {
  const m = xml.match(new RegExp(`<${name}>([^<]*)</${name}>`));
  return m?.[1];
};

/** Parses an AssumeRole reply (AWS or MinIO), or throws with the service's error message. */
export function parseAssumeRole(xml: string): AwsCreds {
  const err = tag(xml, "Message");
  const id = tag(xml, "AccessKeyId");
  const secret = tag(xml, "SecretAccessKey");
  const token = tag(xml, "SessionToken");
  const exp = tag(xml, "Expiration");
  if (!id || !secret || !token) {
    throw new Error(`AssumeRole failed: ${err ?? "no credentials in the reply"}`);
  }
  return { accessKeyId: id, secretAccessKey: secret, sessionToken: token, expiresAt: exp ? Date.parse(exp) : undefined };
}

export interface AssumeRoleInput {
  endpoint: string; // https://sts.us-east-1.amazonaws.com, or a MinIO URL
  region: string;
  roleArn: string;
  sessionName: string;
  policy?: object;
  externalId?: string;
  durationSeconds?: number;
}

export async function assumeRole(base: AwsCreds, input: AssumeRoleInput, fetchImpl: typeof fetch = fetch): Promise<AwsCreds> {
  const p = new URLSearchParams({
    Action: "AssumeRole",
    Version: "2011-06-15",
    RoleArn: input.roleArn,
    RoleSessionName: input.sessionName.slice(0, 64),
    DurationSeconds: String(input.durationSeconds ?? 3600),
  });
  if (input.policy) p.set("Policy", JSON.stringify(input.policy));
  if (input.externalId) p.set("ExternalId", input.externalId);
  const body = p.toString();
  const url = input.endpoint.replace(/\/+$/, "") + "/";
  const headers = signV4({ url, body, region: input.region, service: "sts", creds: base });
  const r = await fetchImpl(url, { method: "POST", headers, body, signal: AbortSignal.timeout(15_000) });
  const text = await r.text();
  if (!r.ok) {
    throw new Error(`AssumeRole failed: HTTP ${r.status}: ${tag(text, "Message") ?? text.slice(0, 200)}`);
  }
  return parseAssumeRole(text);
}

/** The session policy of a tenant's S3 session: its own prefix only. */
export function tenantS3Policy(bucket: string, prefix: string): object {
  const p = prefix.replace(/^\/+|\/+$/g, "");
  return {
    Version: "2012-10-17",
    Statement: [
      {
        Effect: "Allow",
        Action: ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload"],
        Resource: [`arn:aws:s3:::${bucket}/${p}/*`],
      },
      {
        Effect: "Allow",
        Action: ["s3:ListBucket"],
        Resource: [`arn:aws:s3:::${bucket}`],
        Condition: { StringLike: { "s3:prefix": [`${p}/*`, `${p}/`] } },
      },
    ],
  };
}

/** The base credentials: static keys from the environment (development), else IMDSv2 (the instance role). */
export async function baseCreds(env: NodeJS.ProcessEnv = process.env, fetchImpl: typeof fetch = fetch): Promise<AwsCreds> {
  if (env.AWS_ACCESS_KEY_ID && env.AWS_SECRET_ACCESS_KEY) {
    return { accessKeyId: env.AWS_ACCESS_KEY_ID, secretAccessKey: env.AWS_SECRET_ACCESS_KEY, sessionToken: env.AWS_SESSION_TOKEN || undefined };
  }
  const imds = env.AWS_EC2_METADATA_SERVICE_ENDPOINT || "http://169.254.169.254";
  const tok = await fetchImpl(`${imds}/latest/api/token`, {
    method: "PUT",
    headers: { "x-aws-ec2-metadata-token-ttl-seconds": "21600" },
    signal: AbortSignal.timeout(2_000),
  });
  if (!tok.ok) throw new Error(`IMDSv2 token: HTTP ${tok.status}`);
  const t = await tok.text();
  const h = { "x-aws-ec2-metadata-token": t };
  const role = (await (await fetchImpl(`${imds}/latest/meta-data/iam/security-credentials/`, { headers: h })).text()).trim().split("\n")[0];
  if (!role) throw new Error("IMDSv2: no instance role");
  const c = (await (await fetchImpl(`${imds}/latest/meta-data/iam/security-credentials/${role}`, { headers: h })).json()) as {
    AccessKeyId: string;
    SecretAccessKey: string;
    Token: string;
    Expiration: string;
  };
  return { accessKeyId: c.AccessKeyId, secretAccessKey: c.SecretAccessKey, sessionToken: c.Token, expiresAt: Date.parse(c.Expiration) };
}

/** Deletes every object under `prefix` in `bucket` with the given (tenant) session. Returns the count. */
export async function s3DeletePrefix(
  creds: AwsCreds,
  opts: { bucket: string; prefix: string; region: string; endpoint?: string },
  fetchImpl: typeof fetch = fetch,
): Promise<number> {
  const base = (opts.endpoint ?? `https://s3.${opts.region}.amazonaws.com`).replace(/\/+$/, "");
  const prefix = opts.prefix.replace(/^\/+/, "").replace(/\/?$/, "/");
  let deleted = 0;
  let token: string | undefined;
  for (;;) {
    const q = new URLSearchParams({ "list-type": "2", prefix });
    if (token) q.set("continuation-token", token);
    const url = `${base}/${opts.bucket}?${q}`;
    const lr = await fetchImpl(url, { headers: signV4({ url, body: "", region: opts.region, service: "s3", creds, method: "GET" }) });
    const xml = await lr.text();
    if (!lr.ok) throw new Error(`ListObjectsV2: HTTP ${lr.status}: ${tag(xml, "Message") ?? xml.slice(0, 200)}`);
    const keys = [...xml.matchAll(/<Key>([^<]*)<\/Key>/g)].map((m) => m[1].replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">"));
    for (const key of keys) {
      const durl = `${base}/${opts.bucket}/${key.split("/").map(enc).join("/")}`;
      const dr = await fetchImpl(durl, {
        method: "DELETE",
        headers: signV4({ url: durl, body: "", region: opts.region, service: "s3", creds, method: "DELETE" }),
      });
      if (!dr.ok && dr.status !== 404) throw new Error(`DeleteObject ${key}: HTTP ${dr.status}`);
      deleted++;
    }
    if (tag(xml, "IsTruncated") !== "true") break;
    token = tag(xml, "NextContinuationToken");
    if (!token) break;
  }
  return deleted;
}

/** A Secrets Manager secret's string (the host credential on AWS), with the instance role. */
export async function secretString(
  creds: AwsCreds,
  opts: { secretId: string; region: string; endpoint?: string },
  fetchImpl: typeof fetch = fetch,
): Promise<string> {
  const url = `${(opts.endpoint ?? `https://secretsmanager.${opts.region}.amazonaws.com`).replace(/\/+$/, "")}/`;
  const body = JSON.stringify({ SecretId: opts.secretId });
  const headers = signV4({
    url, body, region: opts.region, service: "secretsmanager", creds,
    contentType: "application/x-amz-json-1.1",
    extraHeaders: { "x-amz-target": "secretsmanager.GetSecretValue" },
  });
  const r = await fetchImpl(url, { method: "POST", headers, body, signal: AbortSignal.timeout(15_000) });
  const text = await r.text();
  if (!r.ok) throw new Error(`GetSecretValue: HTTP ${r.status}: ${text.slice(0, 200)}`);
  const v = (JSON.parse(text) as { SecretString?: string }).SecretString;
  if (!v) throw new Error("GetSecretValue: no SecretString");
  return v.trim();
}
