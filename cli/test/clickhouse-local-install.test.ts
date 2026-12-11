import { afterEach, beforeEach, expect, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { loadInstances } from "../lib/instances";

// `mon local-install --db-url` is the main onboarding path, so it must set up
// ClickHouse host metrics exactly like `mon targets add` does.
const cli = resolve(import.meta.dir, "../bin/postgres-ai.ts");
const hostname = "li.pg.clickhouse.cloud";
const orgId = "ca04a310-730d-4ce0-93dd-39f2cd2d5e6f";
const serviceId = "0c330583-6396-86d0-82cd-ed0f23b0d38c";
const name = "li-pg-clickhouse-cloud-postgres";
let dir: string, projectDir: string, workerUrl: string, server: Worker, env: Record<string, string>;

beforeEach(async () => {
  dir = mkdtempSync(`${tmpdir()}/clickhouse-local-install-`);
  projectDir = `${dir}/project`;
  for (const path of [projectDir, `${dir}/bin`, `${dir}/home`, `${dir}/xdg`]) mkdirSync(path);
  writeFileSync(`${projectDir}/docker-compose.yml`, "services: {}\n");
  // A git checkout, so local-install does not fetch a compose file from GitLab.
  mkdirSync(`${projectDir}/.git`);
  // No Docker: local-install stops at its first compose call, after the target step.
  writeFileSync(`${dir}/bin/docker`, "#!/bin/sh\nexit 1\n");
  chmodSync(`${dir}/bin/docker`, 0o755);
  workerUrl = URL.createObjectURL(new Blob([`
    const base = "/v1/organizations/${orgId}/postgres";
    const service = { id: "${serviceId}", name: "li", state: "running", hostname: "${hostname}" };
    const server = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch(request) {
      if (request.headers.get("authorization") !== "Basic " + btoa("key:good-secret")) return new Response("Unauthorized", { status: 401 });
      const path = new URL(request.url).pathname;
      if (path === base) return Response.json({ result: [service] });
      if (path === base + "/${serviceId}") return Response.json({ result: service });
      return new Response("Not found", { status: 404 });
    } });
    postMessage(server.url.origin);
  `], { type: "application/javascript" }));
  server = new Worker(workerUrl);
  const origin = await new Promise<string>((resolve, reject) => {
    server.onmessage = (event) => resolve(event.data);
    server.onerror = (event) => reject(new Error(event.message));
  });
  env = {
    PATH: `${dir}/bin:/usr/bin:/bin`, HOME: `${dir}/home`, XDG_CONFIG_HOME: `${dir}/xdg`, PGAI_PROJECT_DIR: projectDir,
    CLICKHOUSE_ORG_ID: orgId, CLICKHOUSE_KEY_ID: "key", CLICKHOUSE_KEY_SECRET: "good-secret", CLICKHOUSE_API_URL: origin, PGAI_TEST_TLS_VERIFY: "success",
  };
});
afterEach(() => { server?.terminate(); URL.revokeObjectURL(workerUrl); rmSync(dir, { recursive: true, force: true }); });

function localInstall(dbUrl: string, extra: Record<string, string> = {}) {
  const result = Bun.spawnSync([process.execPath, "--preload", resolve(import.meta.dir, "cli-offline-preload.ts"), cli, "mon", "local-install", "--db-url", dbUrl, "-y"], {
    cwd: dir, env: { ...env, ...extra }, timeout: 60000,
  });
  return { exitCode: result.exitCode, stdout: result.stdout.toString(), stderr: result.stderr.toString() };
}

test("local-install --db-url sets up ClickHouse host metrics", () => {
  const result = localInstall(`postgres://monitor:password@${hostname}:5432/postgres?sslmode=require&channel_binding=require`);
  expect(result.stdout).toContain(`Monitoring target '${name}' added`);
  expect(result.stdout).toContain("Host metrics: ClickHouse Cloud Prometheus endpoint for service li (scraped every 60s)");
  const [scrape] = Bun.YAML.parse(readFileSync(`${projectDir}/host-metrics/clickhouse-${name}.yml`, "utf8")) as any[];
  expect(scrape.job_name).toBe(`clickhouse-${name}`);
  expect(scrape.static_configs[0].labels).toMatchObject({ cluster: "default", node_name: name });
  expect(readFileSync(`${projectDir}/host-metrics/clickhouse-${name}.secret`, "utf8")).toBe("good-secret");
  expect(statSync(`${projectDir}/host-metrics/clickhouse-${name}.secret`).mode & 0o777).toBe(0o600);
  const saved = readFileSync(`${projectDir}/instances.yml`, "utf8");
  expect(saved).toContain(`postgres://monitor:password@${hostname}:5432/postgres?sslmode=verify-full`);
  expect(saved).not.toContain("channel_binding");
  expect(result.stderr).toContain("Warning: the collector can't do channel binding; it connects with TLS and full certificate verification; upgraded to sslmode=verify-full");
  expect(result.stdout + result.stderr).not.toContain("good-secret");
});

test("local-install --db-url keeps the Postgres target when host metrics fail", () => {
  const result = localInstall(`postgresql://monitor:password@${hostname}:5432/postgres`, { CLICKHOUSE_KEY_SECRET: "bad-secret" });
  expect(result.stderr).toContain("ClickHouse Cloud rejected the API key (401)");
  expect(readFileSync(`${projectDir}/instances.yml`, "utf8")).toContain(`name: ${name}`);
  expect(existsSync(`${projectDir}/host-metrics/clickhouse-${name}.yml`)).toBe(false);
  expect(result.stdout + result.stderr).not.toContain("bad-secret");
});

test("local-install stops when the target is not saved", () => {
  const result = localInstall("postgresql://monitor:password@[bad/postgres");
  expect(result.exitCode).toBe(1);
  expect(result.stderr).toContain("Invalid connection string format");
  expect(result.stdout).not.toContain("Step 3");
});

/** `mon local-install` without -y: answers each prompt once it is shown (piped stdin at EOF closes the prompt reader). */
async function promptLocalInstall(connStr: string, extra: Record<string, string> = {}) {
  const proc = Bun.spawn([process.execPath, "--preload", resolve(import.meta.dir, "cli-offline-preload.ts"), cli, "mon", "local-install"], {
    cwd: dir, env: { ...env, ...extra }, stdin: "pipe", stdout: "pipe", stderr: "pipe",
  });
  const answers: [string, string][] = [
    ["API key? (Y/n)", "n\n"],
    ["add a PostgreSQL instance now? (Y/n)", "y\n"],
    ["Enter connection string", `${connStr}\n`],
  ];
  let stdout = "";
  const decoder = new TextDecoder();
  const reader = proc.stdout.getReader();
  const timer = setTimeout(() => proc.kill(), 30000);
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    stdout += decoder.decode(value);
    while (answers.length && stdout.includes(answers[0][0])) {
      proc.stdin.write(answers.shift()![1]);
      proc.stdin.flush();
    }
  }
  clearTimeout(timer);
  return { exitCode: await proc.exited, stdout, stderr: await new Response(proc.stderr).text(), unanswered: answers };
}

test("interactive local-install stops when the target is not saved", async () => {
  const { exitCode, stdout, stderr, unanswered } = await promptLocalInstall("postgresql://monitor:password@[bad/postgres");
  expect(unanswered).toEqual([]);
  expect(stderr).toContain("Invalid connection string format");
  expect(stdout).not.toContain("Step 3");
  expect(exitCode).toBe(1);
});

test("read-only commands work in a project directory they cannot write", () => {
  writeFileSync(`${projectDir}/instances.yml`, "- name: ro\n  conn_str: postgresql://u:p@h:5432/d\n  is_enabled: true\n");
  chmodSync(projectDir, 0o555);
  try {
    const result = Bun.spawnSync([process.execPath, cli, "mon", "targets", "list"], { cwd: projectDir, env, timeout: 30000 });
    expect(result.stderr.toString()).not.toContain("EACCES");
    expect(result.exitCode).toBe(0);
    expect(result.stdout.toString()).toContain("Target: ro");
  } finally {
    chmodSync(projectDir, 0o755);
  }
});

test("local-install falls back to TLS (sslmode=require) when an unverified channel_binding=require URL fails TLS verification", () => {
  const result = localInstall(`postgres://monitor:password@${hostname}:5432/postgres?sslmode=require&channel_binding=require`, { PGAI_TEST_TLS_VERIFY: "DEPTH_ZERO_SELF_SIGNED_CERT" });
  expect(result.stdout).toContain(`Monitoring target '${name}' added`);
  expect(result.stderr).toContain("certificate rejected in offline fixture");
  expect(result.stderr).not.toContain("TypeError");
  expect(result.stderr).not.toContain("undefined");
  expect(result.stderr).toContain("sslrootcert=<CA file>");
  expect(result.stderr).toContain("removed channel_binding and kept TLS (sslmode=require)");
  const saved = loadInstances(`${projectDir}/instances.yml`);
  expect(saved).toHaveLength(1);
  expect(saved[0].conn_str).toBe(`postgres://monitor:password@${hostname}:5432/postgres?sslmode=require`);
});

test("local-install tests the connection with the URL as typed, channel_binding included", () => {
  const log = `${dir}/pg-config.log`;
  const result = localInstall(`postgres://monitor:password@${hostname}:5432/postgres?sslmode=require&channel_binding=require`, { PGAI_TEST_PG_CONFIG_LOG: log });
  expect(result.stdout.includes(`Monitoring target '${name}' added`)).toBe(true);
  // The first connection checks TLS for the collector; the last one is the test connection.
  const configs = readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line));
  expect(configs.at(-1)).toEqual({ ssl: { rejectUnauthorized: false }, enableChannelBinding: true });
});

// The offline preload makes the TLS probe trust the fixture CA. The "other-name"
// certificate is for another host name, so the check fails.
test.each([
  ["verifies", "localhost", "?sslmode=verify-full", { rejectUnauthorized: true }],
  ["fails", "other-name", "", { rejectUnauthorized: false }],
])("local-install --db-url: when the TLS check %s, the test connection uses the saved sslmode", async (_case, cert, appended, ssl) => {
  const server = Bun.spawn(["node", resolve(import.meta.dir, "fixtures/pg-tls-server.cjs"), cert], { stdin: "pipe", stdout: "pipe", stderr: "inherit" });
  try {
    const { value } = await server.stdout.getReader().read();
    const url = `postgresql://monitor:password@localhost:${parseInt(new TextDecoder().decode(value))}/postgres`;
    const log = `${dir}/pg-config.log`;
    const result = localInstall(url, { PGAI_TEST_PG_CONFIG_LOG: log });
    expect(loadInstances(`${projectDir}/instances.yml`)[0]?.conn_str).toBe(url + appended);
    expect(JSON.parse(readFileSync(log, "utf8").trim().split("\n").at(-1)!)).toEqual({ ssl, enableChannelBinding: false });
    expect(result.stdout).toContain("Testing connection to the added instance");
  } finally {
    server.stdin.end();
    await server.exited;
  }
});

test("interactive local-install tests the connection with verify-full and channel_binding when the target got verify-full", async () => {
  const log = `${dir}/pg-config.log`;
  const url = "postgresql://monitor:password@db.example:5432/postgres?channel_binding=require";
  const { stdout } = await promptLocalInstall(url, { PGAI_TEST_PG_CONFIG_LOG: log });
  expect(stdout).toContain("Testing connection to the added instance");
  expect(loadInstances(`${projectDir}/instances.yml`)[0]?.conn_str).toBe("postgresql://monitor:password@db.example:5432/postgres?sslmode=verify-full");
  expect(JSON.parse(readFileSync(log, "utf8").trim().split("\n").at(-1)!)).toEqual({ ssl: { rejectUnauthorized: true }, enableChannelBinding: true });
});
