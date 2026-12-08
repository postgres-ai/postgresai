import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import dns from "node:dns";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { addTarget } from "../bin/postgres-ai";
import { addInstanceToFile, buildInstance, loadInstances, newTargetUrl, probeTls, testConnectionUrl } from "../lib/instances";

// A new target URL without TLS parameters is probed with a TLS handshake only:
// sslmode=verify-full is appended when the server certificate verifies now; in
// every other case the URL is saved as given, with one warning. Real TLS
// handshakes against a local fake Postgres server (test/fixtures/pg-tls-server.cjs).
const fixtures = resolve(import.meta.dir, "fixtures");
const ca = `${fixtures}/tls/ca.pem`;
// The probe trusts the bundled public roots; tests that need a verified handshake
// give it the fixture CA instead.
const fixtureRoots = (url: string) => probeTls(url, { ca: [readFileSync(ca, "utf8")] });
const cli = resolve(import.meta.dir, "../bin/postgres-ai.ts");
const password = "Pw-5c81e2";
const queryValue = "qv-7731";
let dir: string;
let lookup: ReturnType<typeof spyOn>;
let servers: (() => Promise<string[]>)[];

const ipv6 = await new Promise<boolean>((done) => {
  const server = createServer();
  server.once("error", () => done(false));
  server.listen(0, "::1", () => server.close(() => done(true)));
});

beforeEach(() => {
  dir = mkdtempSync(`${tmpdir()}/targets-tls-`);
  servers = [];
  // target-db resolves only in the Compose network, not where the CLI runs;
  // dns-down.test gets a temporary DNS failure; pg.test is another name for 127.0.0.1.
  lookup = spyOn(dns, "lookup").mockImplementation(((host: string, options: dns.LookupOptions, callback: Function) => {
    if (host === "localhost" || host === "pg.test") {
      if (options.all) callback(null, [{ address: "127.0.0.1", family: 4 }]);
      else callback(null, "127.0.0.1", 4);
      return;
    }
    const code = host === "dns-down.test" ? "EAI_AGAIN" : "ENOTFOUND";
    callback(Object.assign(new Error(`getaddrinfo ${code} ${host}`), { code }));
  }) as unknown as typeof dns.lookup);
});
afterEach(async () => {
  lookup.mockRestore();
  for (const stop of servers) await stop();
  rmSync(dir, { recursive: true, force: true });
});

/**
 * Starts the fake server with tls/<cert>.pem, "none" (no TLS), "silent" (no answer),
 * "close" (closes at once) or "error" (answers "E").
 * `stop` returns what it saw: the mode or "tls"/"plain" per session, "startup" per startup packet.
 */
async function startServer(cert: string, address = "127.0.0.1"): Promise<{ port: number; stop: () => Promise<string[]> }> {
  const server = Bun.spawn(["node", `${fixtures}/pg-tls-server.cjs`, cert, address], { stdin: "pipe", stdout: "pipe", stderr: "inherit" });
  let resolvePort: (port: number) => void = () => {};
  const port = new Promise<number>((resolve) => { resolvePort = resolve; });
  const lines = (async () => {
    let text = "";
    for await (const chunk of server.stdout) {
      text += new TextDecoder().decode(chunk);
      if (text.includes("\n")) resolvePort(Number(text.split("\n")[0]));
    }
    return text.trim().split("\n").slice(1);
  })();
  let stopped: Promise<string[]> | undefined;
  const stop = () => stopped ??= (async () => {
    server.stdin.end();
    await server.exited;
    return lines;
  })();
  servers.push(stop);
  return { port: await Promise.race([port, server.exited.then(() => { throw new Error("fixture server exited"); })]), stop };
}

async function add(connStr: string, verifyTls?: (url: string) => Promise<void>) {
  const stdout: string[] = [], stderr: string[] = [];
  const log = spyOn(console, "log").mockImplementation((m) => { stdout.push(String(m)); });
  const error = spyOn(console, "error").mockImplementation((m) => { stderr.push(String(m)); });
  const previous = process.exitCode ?? 0;
  process.exitCode = 0;
  try {
    await addTarget(`${dir}/instances.yml`, dir, connStr, "db", {}, { apply: false, ...(verifyTls ? { verifyTls } : {}) });
    return { code: process.exitCode, stdout, stderr, saved: loadInstances(`${dir}/instances.yml`)[0]?.conn_str };
  } finally {
    process.exitCode = previous;
    log.mockRestore();
    error.mockRestore();
  }
}

/**
 * `mon targets add` in the CLI as shipped (bundled for Node), in a child process that
 * trusts the fixture CA with NODE_EXTRA_CA_CERTS. Node does not add these certificates
 * to an explicit `ca`; some Bun versions do.
 */
async function addInNodeTrustingFixtureCa(connStr: string) {
  const projectDir = `${dir}/project`;
  for (const path of [projectDir, `${dir}/bin`, `${dir}/home`]) mkdirSync(path, { recursive: true });
  writeFileSync(`${projectDir}/docker-compose.yml`, "services: {}\n");
  writeFileSync(`${projectDir}/instances.yml`, "");
  writeFileSync(`${dir}/bin/docker`, "#!/bin/sh\nexit 0\n");
  chmodSync(`${dir}/bin/docker`, 0o755);
  const build = await Bun.build({ entrypoints: [cli], outdir: `${dir}/node`, target: "node" });
  expect(build.success).toBe(true);
  const result = Bun.spawnSync([Bun.which("node")!, `${dir}/node/postgres-ai.js`, "mon", "targets", "add", connStr, "db"], {
    cwd: dir, timeout: 30000,
    env: { PATH: `${dir}/bin:/usr/bin:/bin`, HOME: `${dir}/home`, XDG_CONFIG_HOME: `${dir}/home`, PGAI_PROJECT_DIR: projectDir, NODE_EXTRA_CA_CERTS: ca },
  });
  return {
    code: result.exitCode,
    stdout: result.stdout.toString().split("\n"),
    stderr: result.stderr.toString().split("\n"),
    saved: loadInstances(`${projectDir}/instances.yml`)[0]?.conn_str,
  };
}

/** The saved string is the input; one warning; no secret, URL, host or raw error text in the output. */
function expectSavedAsTyped(result: { code: number | undefined | null; stdout: string[]; stderr: string[]; saved?: string }, url: string, host: string, why: RegExp) {
  expect(result.code).toBe(0);
  expect(result.saved === url, "saved as typed").toBe(true);
  const warnings = result.stderr.filter((line) => /warning/i.test(line));
  expect(warnings).toHaveLength(1);
  expect(why.test(warnings[0])).toBe(true);
  expect(warnings[0].includes("sslmode=verify-full")).toBe(true);
  // The CLI's own test connections do not read sslrootcert, so the warning does not advise it.
  expect(warnings[0].includes("sslrootcert")).toBe(false);
  const out = [...result.stdout, ...result.stderr].join("\n");
  for (const value of [password, queryValue, url, host, "getaddrinfo", "certificate verify", "unable to verify", "altnames"]) {
    expect(out.includes(value)).toBe(false);
  }
}

test("a new target saves verify-full when the certificate and host name verify, and sends no startup packet", async () => {
  const { port, stop } = await startServer("localhost");
  const url = `postgresql://mon:${password}@localhost:${port}/app`;
  const result = await add(url, fixtureRoots);
  expect(result.code).toBe(0);
  expect(result.saved === `${url}?sslmode=verify-full`, "saved with verify-full").toBe(true);
  expect(result.stderr.length).toBe(0);
  expect(await stop()).toEqual(["tls", "sni localhost"]);
});

test("in Node, a CA that only this machine trusts (NODE_EXTRA_CA_CERTS) does not verify: saved as typed", async () => {
  const { port, stop } = await startServer("localhost");
  const url = `postgresql://mon:${password}@localhost:${port}/app?application_name=${queryValue}`;
  expectSavedAsTyped(await addInNodeTrustingFixtureCa(url), url, `localhost:${port}`, /certificate was not verified/);
  expect(await stop()).toEqual(["tls", "sni localhost"]);
}, 30000);

test.each([
  ["resolves only in the Compose network", "target-db", /did not resolve.*ENOTFOUND/],
  ["gets a temporary DNS failure", "dns-down.test", /did not resolve.*EAI_AGAIN/],
])("a host name that %s is saved as typed, exit code 0", async (_case, host, why) => {
  const url = `postgresql://monitor:${password}@${host}:5432/target_database?application_name=${queryValue}`;
  expectSavedAsTyped(await add(url), url, host, why);
});

test("a refused connection: the target is saved as typed", async () => {
  // Nothing listens on port 1, so no server can get a startup packet.
  const url = `postgresql://mon:${password}@localhost:1/app?application_name=${queryValue}`;
  expectSavedAsTyped(await add(url), url, "localhost:1", /refused.*ECONNREFUSED/);
});

test("the probe stops after timeoutMs when the server does not answer", async () => {
  const { port, stop } = await startServer("silent");
  const started = Date.now();
  await expect(probeTls(`postgresql://mon@localhost:${port}/app`, { timeoutMs: 200 })).rejects.toMatchObject({ code: "ETIMEDOUT" });
  expect(Date.now() - started).toBeLessThan(2000);
  expect(await stop()).toEqual(["silent"]);
});

test("a server that does not answer: saved as typed after the 5 s limit, and no startup packet reaches the server", async () => {
  const { port, stop } = await startServer("silent");
  const url = `postgresql://mon:${password}@localhost:${port}/app?application_name=${queryValue}`;
  const started = Date.now();
  expectSavedAsTyped(await add(url), url, `localhost:${port}`, /timed out/);
  expect(Date.now() - started).toBeLessThan(10000);
  expect(await stop()).toEqual(["silent"]);
}, 20000);

// An early close or an unknown answer gives the generic reason at once, not after the time limit.
test.each([
  ["closes the connection at once", "close", "closed"],
  ["answers E to the SSLRequest", "error", "error"],
])("a server that %s: saved as typed with the generic reason, without a wait", async (_case, mode, seen) => {
  const { port, stop } = await startServer(mode);
  const url = `postgresql://mon:${password}@localhost:${port}/app?application_name=${queryValue}`;
  const started = Date.now();
  expectSavedAsTyped(await add(url), url, `localhost:${port}`, /the TLS check did not complete\)/);
  expect(Date.now() - started).toBeLessThan(4000);
  expect(await stop()).toEqual([seen]);
});

test("a server without TLS: saved as typed, and no startup packet reaches the server", async () => {
  const { port, stop } = await startServer("none");
  const url = `postgresql://mon:${password}@localhost:${port}/app?application_name=${queryValue}`;
  expectSavedAsTyped(await add(url), url, `localhost:${port}`, /does not accept TLS/);
  expect(await stop()).toEqual(["plain"]);
});

test("a certificate from an unknown CA: saved as typed, and no startup packet reaches the server", async () => {
  const { port, stop } = await startServer("localhost");
  const url = `postgresql://mon:${password}@localhost:${port}/app?application_name=${queryValue}`;
  expectSavedAsTyped(await add(url), url, `localhost:${port}`, /certificate was not verified.*UNABLE_TO_VERIFY_LEAF_SIGNATURE/);
  expect(await stop()).toEqual(["tls", "sni localhost"]);
});

test("a trusted certificate for another host name: saved as typed, and no startup packet reaches the server", async () => {
  const { port, stop } = await startServer("other-name");
  const url = `postgresql://mon:${password}@localhost:${port}/app?application_name=${queryValue}`;
  expectSavedAsTyped(await add(url, fixtureRoots), url, `localhost:${port}`, /certificate was not verified.*ERR_TLS_CERT_ALTNAME_INVALID/);
  expect(await stop()).toEqual(["tls", "sni localhost"]);
});

test("the probe sends the host name of the URL (SNI) and checks the certificate against it, not the address: saved as typed", async () => {
  const { port, stop } = await startServer("localhost");
  const url = `postgresql://mon:${password}@pg.test:${port}/app?application_name=${queryValue}`;
  expectSavedAsTyped(await add(url, fixtureRoots), url, `pg.test:${port}`, /certificate was not verified.*ERR_TLS_CERT_ALTNAME_INVALID/);
  expect(await stop()).toEqual(["tls", "sni pg.test"]);
});

// The CLI's own verify-full connection checks another identity for an IP host than
// the collector, so an IP-address host is not upgraded.
test("an IPv4 address host is saved as typed without a warning, and no connection reaches the server", async () => {
  const { port, stop } = await startServer("localhost");
  const url = `postgresql://mon:${password}@127.0.0.1:${port}/app`;
  const result = await add(url, fixtureRoots);
  expect(result.code).toBe(0);
  expect(result.saved === url, "saved as typed").toBe(true);
  expect(result.stderr.length).toBe(0);
  expect(await stop()).toEqual([]);
});

// `targets add` refuses an IPv6 host; the helper is shared.
test.skipIf(!ipv6)("an IPv6 address host is kept as given without a warning, and no connection reaches the server", async () => {
  const { port, stop } = await startServer("localhost", "::1");
  const url = `postgresql://mon:${password}@[::1]:${port}/app`;
  const result = await newTargetUrl(url, fixtureRoots);
  expect(result.url === url, "kept as given").toBe(true);
  expect(result.warning === undefined, "no warning").toBe(true);
  expect(await stop()).toEqual([]);
});

test.each([
  ["an IPv6 address", "postgresql://mon:pw@[2001:db8::1]:5432/app"],
  ["an IPv4-mapped IPv6 address", "postgresql://mon:pw@[::ffff:10.0.0.7]/app"],
  ["a hexadecimal IPv4 address", "postgresql://mon:pw@0x0a.0x07/app"],
  // `targets add` refuses these URLs; the helper is shared.
  ["a leading space", " postgresql://mon:pw@db.example:5432/app"],
  ["a tab in a value", "postgresql://mon:pw@db.example:5432/app?application_name=a\tb"],
])("a URL with %s is kept as given without a probe", async (_case, url) => {
  let probes = 0;
  const result = await newTargetUrl(url, async () => { probes++; });
  expect(probes).toBe(0);
  expect(result.url === url && result.warning === undefined, "kept as given, no warning").toBe(true);
});

test.each([
  "sslmode=prefer",
  "sslmode=require",
  "sslmode=disable",
  "sslrootcert=system",
  `sslrootcert=${encodeURIComponent(ca)}`,
  "sslmode=prefer&sslmode=verify-full",
  "sslnegotiation=direct",
  "sslcert=%2Ftmp%2Fc.pem&sslkey=%2Ftmp%2Fk.pem",
  "requiressl=1",
])("a URL with %s is saved untouched and the server is not contacted", async (params) => {
  const { port, stop } = await startServer("localhost");
  const url = `postgresql://mon:${password}@localhost:${port}/app?${params}`;
  const result = await add(url);
  expect(result.code).toBe(0);
  expect(result.saved === url, "saved untouched").toBe(true);
  expect(result.stderr.length).toBe(0);
  expect(await stop()).toEqual([]);
});

test.each([
  ["a percent-encoded password", "postgresql://mon:p%40ss%2Fw@db.example:5432/app", "postgresql://mon:p%40ss%2Fw@db.example:5432/app?sslmode=verify-full"],
  ["an encoded & in a value", "postgresql://mon:pw@db.example:5432/app?application_name=a%26b", "postgresql://mon:pw@db.example:5432/app?application_name=a%26b&sslmode=verify-full"],
  ["an empty query", "postgresql://mon:pw@db.example:5432/app?", "postgresql://mon:pw@db.example:5432/app?sslmode=verify-full"],
  ["a query that ends in &", "postgresql://mon:pw@db.example:5432/app?application_name=x&", "postgresql://mon:pw@db.example:5432/app?application_name=x&sslmode=verify-full"],
  ["a value that ends in ?", "postgresql://mon:pw@db.example:5432/app?application_name=batch?", "postgresql://mon:pw@db.example:5432/app?application_name=batch?&sslmode=verify-full"],
  // Host names, not IPv4 addresses: a label is not a decimal, octal or 0x number.
  ["a host name that starts with digits", "postgresql://mon:pw@123abc.de/app", "postgresql://mon:pw@123abc.de/app?sslmode=verify-full"],
  ["a host name with hexadecimal labels", "postgresql://mon:pw@0xdb.cafe/app", "postgresql://mon:pw@0xdb.cafe/app?sslmode=verify-full"],
])("verify-full is appended as text to a URL with %s", async (_case, url, expected) => {
  const probed: string[] = [];
  const result = await add(url, async (target) => { probed.push(target); });
  expect(result.code).toBe(0);
  expect(result.saved === expected, "saved with verify-full").toBe(true);
  expect(probed.length === 1 && probed[0] === expected, "probed once with the saved URL").toBe(true);
  const saved = new URL(expected).searchParams;
  expect(saved.getAll("sslmode")).toEqual(["verify-full"]);
  expect(saved.get("application_name") === new URL(url).searchParams.get("application_name"), "application_name kept").toBe(true);
});

// The probe cannot reach the endpoint that libpq and the collector use for these URLs.
test.each([
  ["a host parameter", "postgresql://mon:pw@db.example:5432/app?host=10.0.0.8"],
  ["a host parameter with an IP authority", "postgresql://mon:pw@10.0.0.7:5432/app?host=db.example"],
  ["a hostaddr parameter", "postgresql://mon:pw@db.example:5432/app?hostaddr=10.0.0.8"],
  ["a port parameter", "postgresql://mon:pw@db.example:5432/app?port=6432"],
  ["two hosts", "postgresql://mon:pw@db1.example,db2.example/app"],
  ["two hosts and a port", "postgresql://mon:pw@db1.example,db2.example:5433/app"],
  ["a Unix-socket path as host", "postgresql://mon:pw@%2Fvar%2Frun%2Fpostgresql/app"],
  ["an IPv4 address as host", "postgresql://mon:pw@10.0.0.7:5432/app"],
  ["a short IPv4 address as host", "postgresql://mon:pw@10.7/app"],
  ["a percent-encoded IPv4 address as host", "postgresql://mon:pw@127%2e0%2e0%2e1:5432/app"],
  ["a percent-encoded IPv6 address as host", "postgresql://mon:pw@%3A%3A1/app"],
  ["a host that does not percent-decode", "postgresql://mon:pw@db%zz.example/app"],
  // libpq checks the certificate against the host name with its trailing dot; Node's check drops the dot.
  ["a host name that ends with a dot", "postgresql://mon:pw@db.example.:5432/app"],
  // A space at the end becomes part of the database name once a parameter follows.
  ["a trailing space", "postgresql://mon:pw@db.example:5432/app "],
  ["a space in a value", "postgresql://mon:pw@db.example:5432/app?application_name=a b"],
])("a URL with %s is saved as typed without a probe and without a warning", async (_case, url) => {
  let probes = 0;
  const result = await add(url, async () => { probes++; });
  expect(probes).toBe(0);
  expect(result.code).toBe(0);
  expect(result.saved === url, "saved as typed").toBe(true);
  expect(result.stderr.some((line) => /warning/i.test(line))).toBe(false);
});

// `targets add` refuses a URL without a user name; the helper is shared.
test("a URL with an empty host is kept as given without a probe", async () => {
  let probes = 0;
  const url = "postgresql:///app?application_name=x";
  expect(await newTargetUrl(url, async () => { probes++; })).toEqual({ url });
  expect(probes).toBe(0);
});

// libpq reads "#" as part of the last value, the collector as a fragment.
test.each([["no query", "postgresql://mon:pw@db.example:5432/app#part"], ["a query", "postgresql://mon:pw@db.example:5432/app?application_name=x#part"]])(
  "a URL with # and %s is saved untouched without a probe",
  async (_case, url) => {
    let probes = 0;
    const result = await add(url, async () => { probes++; });
    expect(result.code).toBe(0);
    expect(result.saved === url, "saved untouched").toBe(true);
    expect(result.stderr.length).toBe(0);
    expect(probes).toBe(0);
  },
);

test("a retry with the same URL keeps the target saved with verify-full and does not probe again", async () => {
  const url = "postgresql://mon:pw@db.example:5432/app";
  expect((await add(url, async () => {})).saved === `${url}?sslmode=verify-full`, "first add saves verify-full").toBe(true);
  let probes = 0;
  const retry = await add(url, async () => { probes++; throw Object.assign(new Error("connect ETIMEDOUT"), { code: "ETIMEDOUT" }); });
  expect(retry.code).toBe(0);
  expect(retry.stdout.includes("Monitoring target 'db' already exists")).toBe(true);
  expect(retry.stderr.length).toBe(0);
  expect(probes).toBe(0);
  expect(retry.saved === `${url}?sslmode=verify-full`, "retry keeps verify-full").toBe(true);
});

test("another URL under an existing name is refused without a probe", async () => {
  addInstanceToFile(`${dir}/instances.yml`, buildInstance("db", "postgresql://mon:pw@db.example:5432/app?sslmode=verify-full"));
  let probes = 0;
  const result = await add("postgresql://mon:pw@other.example:5432/app", async () => { probes++; });
  expect(result.code).toBe(1);
  expect(result.stderr).toEqual(["Monitoring target 'db' already exists"]);
  expect(probes).toBe(0);
  expect(readFileSync(`${dir}/instances.yml`, "utf8").includes("db.example")).toBe(true);
});

// `mon local-install` tests the connection with the URL as typed (channel_binding
// included), plus the sslmode=verify-full that the saved target got.
test.each([
  ["verify-full was appended", "postgresql://mon:pw@db.example:5432/app?channel_binding=prefer", "postgresql://mon:pw@db.example:5432/app?sslmode=verify-full", "postgresql://mon:pw@db.example:5432/app?channel_binding=prefer&sslmode=verify-full"],
  ["the probe failed", "postgresql://mon:pw@db.example:5432/app?channel_binding=prefer", "postgresql://mon:pw@db.example:5432/app", "postgresql://mon:pw@db.example:5432/app?channel_binding=prefer"],
  ["channel_binding=require set verify-full", "postgresql://mon:pw@db.example:5432/app?sslmode=require&channel_binding=require", "postgresql://mon:pw@db.example:5432/app?sslmode=verify-full", "postgresql://mon:pw@db.example:5432/app?sslmode=require&channel_binding=require"],
])("the local test connection URL when %s", (_case, typed, saved, expected) => {
  expect(testConnectionUrl(typed, saved) === expected, "test connection URL").toBe(true);
});
