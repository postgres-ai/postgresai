/**
 * Helpers for managing instances.yml (the monitoring target list pgai-mon reads)
 * and for opening pg connections that honor libpq sslmode semantics.
 *
 * These helpers exist as a single source of truth so that `mon targets
 * add/remove/test` and `mon local-install` (which has its own inline copies
 * of the same logic) stay consistent — and so unit tests exercise the same
 * code path the CLI actually runs.
 */

import * as fs from "fs";
import * as net from "net";
import * as tls from "tls";
import * as yaml from "js-yaml";
import { redactTextSecrets } from "./util";
import { parse as parseConnString } from "pg-connection-string";
import { Client, type ClientConfig } from "pg";

export interface Instance {
  name: string;
  conn_str?: string;
  password_url?: string;
  preset_metrics?: string;
  custom_metrics?: any;
  is_enabled?: boolean;
  group?: string;
  custom_tags?: Record<string, any>;
}

export class InstancesParseError extends Error {
  constructor(file: string, cause: unknown) {
    // A YAML error's message embeds a snippet of the file, i.e. of conn_str
    // values with their passwords (truncated, so a text scrub cannot find
    // them). Keep only the reason and position.
    const yamlErr = cause as { reason?: unknown; mark?: { line: number; column: number } };
    const causeMsg = typeof yamlErr?.reason === "string" && yamlErr.mark
      ? `${yamlErr.reason} (${yamlErr.mark.line + 1}:${yamlErr.mark.column + 1})`
      : cause instanceof Error ? cause.message : String(cause);
    super(`Failed to parse ${file}: ${redactTextSecrets(causeMsg)}`);
    this.name = "InstancesParseError";
  }
}

/**
 * Read instances.yml as an array of Instance.
 *
 * Returns `[]` for a missing/empty file (this is normal — fresh installs and
 * just-after-`remove` states). Throws InstancesParseError on a corrupted file
 * so callers can surface the corruption to the user instead of silently
 * overwriting it (the previous append-text behavior could erase several
 * targets — including their conn_strs with credentials — if the file had a
 * partial write or hand-edit problem).
 */
export function loadInstances(file: string): Instance[] {
  if (!fs.existsSync(file)) return [];
  if (fs.lstatSync(file).isDirectory()) return [];
  const text = fs.readFileSync(file, "utf8");
  if (text.trim() === "") return [];
  let parsed: unknown;
  try {
    parsed = yaml.load(text);
  } catch (err) {
    throw new InstancesParseError(file, err);
  }
  if (parsed === null || parsed === undefined) return [];
  if (!Array.isArray(parsed)) {
    throw new InstancesParseError(file, "expected a YAML list at the document root");
  }
  return parsed as Instance[];
}

export function buildInstance(name: string, connStr: string, passwordUrl?: string): Instance {
  const inst: Instance = {
    name,
    conn_str: connStr,
    preset_metrics: "full",
    custom_metrics: null,
    is_enabled: true,
    group: "default",
    custom_tags: {
      env: "production",
      cluster: "default",
      node_name: name,
      // Placeholder pgai-mon replaces as raw text when it reads this file
      // (mon/src/config.rs parse_sources_file: `prometheus`), giving every series
      // the sink_type label the dashboards show. js-yaml emits it unquoted on
      // dump (~ is only special at the start of a scalar in the right context).
      sink_type: "~sink_type~",
    },
  };
  if (passwordUrl && passwordUrl.trim()) {
    inst.password_url = passwordUrl.trim();
  }
  return inst;
}

/**
 * Parse → mutate → serialize: load existing list, append, dump back.
 *
 * Replaces the previous text-append code path which corrupted instances.yml
 * after `remove` had left the empty marker `[]` in the file (the append
 * produced two YAML documents in one file → parse error on every subsequent
 * read).
 *
 * Replaces files where the previous code path treated the directory created
 * by Docker's bind-mount-into-missing-path as a target.
 *
 * A write leaves the file 0600 where the OS permits it; a chmod the CLI may
 * not perform is warned about, not fatal (see writeInstancesFile).
 */
export function addInstanceToFile(file: string, instance: Instance): void {
  if (fs.existsSync(file) && fs.lstatSync(file).isDirectory()) {
    fs.rmSync(file, { recursive: true, force: true });
  }
  const existing = loadInstances(file);
  if (existing.some((i) => i.name === instance.name)) {
    throw new Error(`Monitoring target '${instance.name}' already exists`);
  }
  existing.push(instance);
  writeInstancesFile(file, existing);
}

/**
 * Remove a named instance from the file. Returns true if removed. A no-op
 * (unknown name) does not touch the file; a real write leaves it 0600 where
 * the OS permits it.
 */
export function removeInstanceFromFile(file: string, name: string): boolean {
  const instances = loadInstances(file);
  const filtered = instances.filter((i) => i.name !== name);
  if (filtered.length === instances.length) return false;
  writeInstancesFile(file, filtered);
  return true;
}

/**
 * instances.yml holds password-bearing conn_strs, so it must be owner-only
 * (#353). `mode` only applies when the file is created, so an existing file
 * is fchmod'ed on the open fd BEFORE the content lands. Best-effort like
 * config.ts: EPERM on a foreign-owned file must not fail an add/remove that
 * is otherwise fine. On Windows chmod only toggles read-only; ACLs are inherited.
 */
function writeInstancesFile(file: string, instances: Instance[]): void {
  // Serialize before truncating so a dump failure cannot leave an empty file.
  const content = yaml.dump(instances);
  const fd = fs.openSync(file, "w", 0o600);
  try {
    try {
      fs.fchmodSync(fd, 0o600);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`Warning: could not restrict permissions on ${file}: ${message}`);
      console.error("         It may be readable by other users on this machine.");
    }
    fs.writeFileSync(fd, content, "utf8");
  } finally {
    fs.closeSync(fd);
  }
}

/**
 * Extract `sslmode` (lowercased) from a postgresql:// URL. Returns `""` for
 * unset or unparseable.
 */
export function extractSslmode(connStr: string): string {
  try {
    return (new URL(connStr).searchParams.get("sslmode") || "").toLowerCase();
  } catch {
    return "";
  }
}

/**
 * Map libpq sslmode values to node-postgres' `ssl` option.
 *
 * libpq:                     node-postgres ssl:
 *   disable                    false
 *   allow / prefer / require   { rejectUnauthorized: false }   (encrypt, no chain check)
 *   verify-ca                  { rejectUnauthorized: true, checkServerIdentity: () => undefined }
 *   verify-full                { rejectUnauthorized: true }
 *   no-verify (pg extension)   { rejectUnauthorized: false }
 *
 * Default for unset: prefer-like → no chain verification, matches what
 * pgwatch (Go pgx) does and what users pass to psql every day.
 */
export type SslOption = false | { rejectUnauthorized: boolean; checkServerIdentity?: () => undefined };

export function sslOptionFromConnString(connStr: string): SslOption {
  return sslOptionFromSslmode(extractSslmode(connStr));
}

function sslOptionFromSslmode(sslmode: string): SslOption {
  switch (sslmode) {
    case "disable":
      return false;
    case "verify-ca":
      return { rejectUnauthorized: true, checkServerIdentity: () => undefined };
    case "verify-full":
      return { rejectUnauthorized: true };
    case "allow":
    case "prefer":
    case "require":
    case "no-verify":
    case "":
    default:
      return { rejectUnauthorized: false };
  }
}

/**
 * The set of sslmode values for which we DO NOT verify the certificate chain.
 * Exposed so callers can warn users about the lax security posture.
 */
export const LAX_SSLMODES = new Set(["", "allow", "prefer", "require"]);

export function isLaxSslmode(sslmode: string): boolean {
  return LAX_SSLMODES.has(sslmode);
}

/**
 * Print a stderr warning when the connection string uses an sslmode that
 * skips certificate-chain verification. Centralises the message so the
 * three Client-construction sites stay consistent.
 */
export function warnIfLaxSslmode(connStr: string): void {
  const sslmode = extractSslmode(connStr);
  if (!isLaxSslmode(sslmode)) return;
  const shown = sslmode || "(unset)";
  console.error(
    `⚠ sslmode=${shown}: TLS chain is NOT verified (matches libpq/psql semantics). ` +
      `Use sslmode=verify-full for full chain+hostname verification.`,
  );
}

/**
 * Supabase's pooler (Supavisor) serves transaction mode on 6543 and session
 * mode on 5432. Under transaction mode, client sessions share a pool of server
 * backends, so pgx's cached server-side prepared statements collide with
 * `prepared statement "stmtcache_<hash>" already exists` (42P05) and metric
 * collection stops without surfacing a hard failure.
 *
 * Only a pooler HOST on that exact port qualifies. A direct
 * `db.<ref>.supabase.co` host runs no pooler, so 6543 there is merely an
 * unusual port — warning about it would be wrong.
 */
const SUPABASE_POOLER_HOST_SUFFIX = "pooler.supabase.com";
const SUPABASE_POOLER_TRANSACTION_PORT = "6543";
const SUPABASE_POOLER_SESSION_PORT = "5432";

export function isTransactionPoolerUrl(connStr: string): boolean {
  try {
    const u = new URL(connStr);
    return (
      u.hostname.toLowerCase().endsWith(SUPABASE_POOLER_HOST_SUFFIX) &&
      u.port === SUPABASE_POOLER_TRANSACTION_PORT
    );
  } catch {
    return false;
  }
}

/**
 * Print a stderr warning when the connection string points at the pooler's
 * transaction-mode port. Sits alongside `warnIfLaxSslmode` at the same
 * Client-construction sites so hand-written connection strings get the same
 * treatment the Supabase provisioning path applies automatically.
 */
export function warnIfTransactionPoolerPort(connStr: string): void {
  if (!isTransactionPoolerUrl(connStr)) return;
  console.error(
    `⚠ port ${SUPABASE_POOLER_TRANSACTION_PORT} is the pooler's TRANSACTION mode: ` +
      `pooled backends share prepared statements, so collection fails with ` +
      `42P05 (prepared statement already exists) and metrics stop silently. ` +
      `Use port ${SUPABASE_POOLER_SESSION_PORT} on the same host for session mode.`,
  );
}

/** Error codes that a probe warning shows; it shows no other error text. */
const PROBE_ERROR_CODES = new Set([
  "ENOTFOUND", "EAI_AGAIN", "ECONNREFUSED", "ECONNRESET", "ETIMEDOUT", "EHOSTUNREACH", "ENETUNREACH",
  "SELF_SIGNED_CERT_IN_CHAIN", "DEPTH_ZERO_SELF_SIGNED_CERT", "UNABLE_TO_VERIFY_LEAF_SIGNATURE",
  "UNABLE_TO_GET_ISSUER_CERT_LOCALLY", "ERR_TLS_CERT_ALTNAME_INVALID", "CERT_HAS_EXPIRED", "CERT_NOT_YET_VALID",
]);

function probeFailure(err: unknown): string {
  const code = typeof (err as { code?: unknown })?.code === "string" ? (err as { code: string }).code : "";
  const message = err instanceof Error ? err.message : "";
  let reason = "the TLS check did not complete";
  if (code === "ENOTFOUND" || code === "EAI_AGAIN") reason = "the host name did not resolve on this machine";
  else if (code === "ECONNREFUSED") reason = "the connection was refused";
  else if (code === "ETIMEDOUT" || /timeout/i.test(message)) reason = "the connection timed out";
  else if (message === "The server does not support SSL connections") reason = "the server does not accept TLS";
  else if (/CERT|SELF_SIGNED|UNABLE_TO/.test(code)) reason = "the server certificate was not verified";
  return PROBE_ERROR_CODES.has(code) ? `${reason}, ${code}` : reason;
}

/**
 * `url` with sslmode=verify-full appended as text, or undefined when the URL has a
 * TLS parameter, does not parse, has a "#" (libpq reads it as part of the last value,
 * the collector as a fragment), has whitespace (a trailing space becomes part of the
 * database name), names an endpoint that the probe cannot check (host, hostaddr or
 * port parameter, several hosts, no host, a socket path), has an IP-address host
 * (the CLI's own verify-full connection checks another identity for it), or has a
 * host name that ends with a dot (Node's host-name check drops the dot, libpq's does not).
 */
export function withVerifyFull(url: string): string | undefined {
  if (/\s/.test(url)) return undefined;
  let u: URL;
  try {
    u = new URL(url);
  } catch {
    return undefined;
  }
  const keys = [...u.searchParams.keys()];
  if (url.includes("#") || keys.some((key) => /^ssl/i.test(key) || ["requiressl", "host", "hostaddr", "port"].includes(key))) return undefined;
  let host: string;
  try {
    host = decodeURIComponent(u.hostname);
  } catch {
    return undefined;
  }
  if (!host || /[,/\s]|\.$/.test(host)) return undefined;
  // Also the short, octal and hexadecimal IPv4 forms (inet_aton) that getaddrinfo reads as addresses.
  if (net.isIP(host.replace(/^\[(.*)\]$/, "$1")) !== 0 || /^(?:0x[\da-f]*|0[0-7]*|[1-9]\d*)(?:\.(?:0x[\da-f]*|0[0-7]*|[1-9]\d*)){0,3}$/i.test(host)) return undefined;
  const query = url.indexOf("?");
  const separator = query < 0 ? "?" : query === url.length - 1 || url.endsWith("&") ? "" : "&";
  return `${url}${separator}sslmode=verify-full`;
}

const SSL_REQUEST = Buffer.from([0, 0, 0, 8, 0x04, 0xd2, 0x16, 0x2f]);

/**
 * Checks the server certificate and host name with a PostgreSQL SSLRequest and a TLS
 * handshake only: it sends no startup packet and reads no user, password or database.
 * Node uses neither its default roots nor NODE_EXTRA_CA_CERTS when `ca` is given.
 */
export function probeTls(url: string, { ca = tls.rootCertificates, timeoutMs = 5_000 }: { ca?: readonly string[]; timeoutMs?: number } = {}): Promise<void> {
  const u = new URL(url);
  const host = decodeURIComponent(u.hostname);
  return new Promise((resolve, reject) => {
    let socket: net.Socket = net.connect({ host, port: Number(u.port || 5432) });
    const timer = setTimeout(() => done(Object.assign(new Error("TLS probe timeout"), { code: "ETIMEDOUT" })), timeoutMs);
    function done(err?: Error) {
      clearTimeout(timer);
      socket.destroy();
      if (err) reject(err);
      else resolve();
    }
    const closed = () => done(new Error("The server closed the connection"));
    socket.on("error", done);
    socket.once("close", closed);
    socket.once("connect", () => socket.write(SSL_REQUEST));
    socket.once("data", (answer) => {
      socket.off("close", closed);
      if (answer.length === 1 && answer[0] === 0x4e) return done(new Error("The server does not support SSL connections"));
      if (answer.length !== 1 || answer[0] !== 0x53) return done(new Error("Unexpected answer to SSLRequest"));
      const secure = tls.connect({ socket, ca: [...ca], rejectUnauthorized: true, ALPNProtocols: ["postgresql"], servername: host });
      socket = secure;
      secure.on("error", done);
      secure.once("secureConnect", () => done());
    });
  });
}

/**
 * The URL a new monitoring target is saved with: sslmode=verify-full appended when the
 * URL has no TLS parameter and the server certificate verifies now. Else the URL as
 * given, with a warning when the check failed.
 */
export async function newTargetUrl(
  url: string, verifyTls: (target: string) => Promise<void> = probeTls,
): Promise<{ url: string; warning?: string }> {
  const verified = withVerifyFull(url);
  if (!verified) return { url };
  try {
    await verifyTls(verified);
    return { url: verified };
  } catch (err) {
    return {
      url,
      warning: `TLS was not verified (${probeFailure(err)}). The target is saved as given, without sslmode: the collector then uses TLS when the server offers it, without certificate verification, and can connect without TLS when the server does not offer it. To verify the server certificate, add sslmode=verify-full to the URL.`,
    };
  }
}

/**
 * The URL for the CLI's own test connection: the URL as typed (channel_binding
 * included), with sslmode=verify-full when the saved target got it appended.
 */
export function testConnectionUrl(typed: string, saved: string): string {
  const verified = withVerifyFull(typed);
  return verified !== undefined && saved === withVerifyFull(splitChannelBinding(typed).uri) ? verified : typed;
}

/**
 * Build a `pg.Client` config from a connection string that ACTUALLY honors
 * libpq sslmode semantics.
 *
 * This is non-trivial because node-postgres' `Client` constructor, given a
 * `connectionString`, runs `Object.assign({}, config, parse(connectionString))`
 * — meaning the parsed sslmode-derived `ssl` value REPLACES any explicit
 * `ssl` you passed alongside `connectionString`. So setting
 * `{ connectionString, ssl: { rejectUnauthorized: false } }` does not work
 * when the URL contains `sslmode=require` (the parsed value `{}` wins, and
 * `{}` defaults to chain verification → "self-signed certificate in
 * certificate chain" against managed Postgres).
 *
 * The fix: parse the URL ourselves, pass discrete host/port/user/etc., and
 * include our explicit `ssl` — never pass `connectionString` so nothing
 * overrides us.
 *
 * We strip `sslmode` from the URL before handing it to `pg-connection-string`'s
 * `parse()` so that:
 *   1. its `process.emitWarning("SECURITY WARNING: SSL modes 'prefer'/'require'/
 *      'verify-ca' are treated as aliases for 'verify-full'…")` doesn't fire
 *      on every CLI invocation against a Supabase-shaped URL, and
 *   2. its `verify-ca` compatibility branch doesn't *throw* on us (requires
 *      sslrootcert which we don't have).
 *
 * We don't use the parser's `ssl` output anyway — we compute our own from
 * `sslOptionFromSslmode(extractSslmode(originalConnStr))` — so removing the
 * sslmode parameter before parsing is a no-op for the fields we actually use.
 */
export function buildClientConfig(
  connStr: string,
  extra: { connectionTimeoutMillis?: number } = {},
): ClientConfig {
  const sslmode = extractSslmode(connStr);
  const channelBinding = splitChannelBinding(connStr);
  const enableChannelBinding = requireChannelBinding(channelBinding.value, sslmode === "disable");
  const parsed = parseConnString(withoutSslmode(channelBinding.uri));
  return {
    host: parsed.host || undefined,
    port: parsed.port ? Number(parsed.port) : undefined,
    user: parsed.user,
    password: parsed.password,
    database: databaseName(withoutSslmode(channelBinding.uri), parsed.database),
    ssl: sslOptionFromSslmode(sslmode),
    ...(enableChannelBinding ? { enableChannelBinding: true } : {}),
    ...extra,
  };
}

/**
 * The database name percent-decoded in full, as libpq and pgx (pgwatch) read
 * it: pg-connection-string's decodeURI keeps %40 and the like encoded. Its own
 * value (`parsed`) for a socket: URL or an escape that does not decode.
 */
function databaseName(connStr: string, parsed: string | null | undefined): string | undefined {
  if (!parsed) return undefined;
  try {
    const u = new URL(connStr);
    if (/^postgres(ql)?:$/.test(u.protocol)) return decodeURIComponent(u.pathname.slice(1));
  } catch {
    // Not a URL, or an escape decodeURIComponent refuses.
  }
  return parsed;
}

function withoutSslmode(connStr: string): string {
  try {
    const u = new URL(connStr);
    u.searchParams.delete("sslmode");
    return u.toString();
  } catch {
    return connStr;
  }
}

/**
 * Removes channel_binding from a URI, keeping the rest of the text as is. pg ignores
 * the parameter, so callers turn `value` into `enableChannelBinding` themselves.
 */
export function splitChannelBinding(uri: string): { uri: string; value: string | null } {
  let value: string | null = null;
  try {
    value = new URL(uri).searchParams.get("channel_binding");
  } catch {}
  if (value === null) return { uri, value };
  const fragment = uri.indexOf("#");
  const end = fragment < 0 ? uri.length : fragment;
  const start = uri.indexOf("?");
  const params = uri.slice(start + 1, end).split("&")
    .filter((param) => !new URLSearchParams(param).has("channel_binding"));
  return { uri: uri.slice(0, start) + (params.length ? `?${params.join("&")}` : "") + uri.slice(end), value };
}

export async function verifyCollectorTls(url: string): Promise<void> {
  const u = new URL(url);
  const ca = u.searchParams.get("sslrootcert");
  for (const key of ["sslrootcert", "sslcert", "sslkey", "uselibpqcompat"]) u.searchParams.delete(key);
  const client = new Client({
    ...buildClientConfig(splitChannelBinding(u.toString()).uri, { connectionTimeoutMillis: 10_000 }),
    ssl: { rejectUnauthorized: true, servername: u.hostname, ...(ca ? { ca: fs.readFileSync(ca, "utf8") } : {}) },
  });
  try {
    await client.connect();
  } catch (err) {
    // Authentication and other errors after a verified handshake do not invalidate the certificate.
    if (!(client as any).connection?.stream?.authorized) throw err;
  } finally {
    await client.end().catch(() => {});
  }
}

export async function collectorConnection(url: string, verifyTls = verifyCollectorTls): Promise<{ url: string; note?: string }> {
  const binding = splitChannelBinding(url);
  const sslmode = extractSslmode(url);
  const bindingMode = binding.value?.toLowerCase() ?? null;
  if (bindingMode === "require") {
    if (sslmode === "disable" || sslmode === "allow") {
      throw new Error(`channel_binding=require needs TLS, but sslmode=${sslmode} is set`);
    }
    let collectorUrl = binding.uri;
    if (sslmode !== "verify-full") {
      const u = new URL(collectorUrl);
      u.searchParams.set("sslmode", "verify-full");
      const upgradedUrl = u.toString();
      try {
        await verifyTls(upgradedUrl);
        collectorUrl = upgradedUrl;
      } catch (err) {
        const why = err instanceof Error && err.message ? ` (${err.message})` : "";
        const keptMode = sslmode === "verify-ca" ? "verify-ca" : "require";
        const fallback = new URL(binding.uri);
        if (sslmode !== "require" && sslmode !== "verify-ca") {
          fallback.searchParams.set("sslmode", keptMode);
        }
        return {
          url: fallback.toString(),
          note: `the collector can't do channel binding and the server certificate could not be verified${why}; removed channel_binding and kept TLS (sslmode=${keptMode}). Provide sslrootcert=<CA file> with sslmode=verify-full to verify the certificate`,
        };
      }
    }
    return { url: collectorUrl, note: "the collector can't do channel binding; it connects with TLS and full certificate verification" + (sslmode !== "verify-full" ? "; upgraded to sslmode=verify-full" : "") };
  }
  return { url: binding.uri, ...(binding.value !== null ? { note: "removed channel_binding from the connection string; the collector does not support it (TLS is kept)" } : {}) };
}

/**
 * Whether to enable channel binding. channel_binding=require (libpq semantics) needs TLS:
 * with sslmode=disable libpq refuses to connect, so do the same instead of silently sending
 * SCRAM without channel binding. node-postgres only *prefers* SCRAM-SHA-256-PLUS when the
 * server offers it; the mechanism actually negotiated is not enforced here.
 */
export function requireChannelBinding(value: string | null | undefined, sslDisabled: boolean): boolean {
  if (value !== "require") return false;
  if (sslDisabled) throw new Error("channel_binding=require needs TLS, but sslmode=disable is set");
  return true;
}
