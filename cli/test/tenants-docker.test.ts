import { describe, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { parsePs, readerExitCode, stoppedAfterUpload, summarize, TenantHost, type Runner } from "../lib/tenants/docker";
import { lastCollectMs, lastCommitAgeS } from "../lib/tenants/manager";

function fakeRunner(replies: Record<string, { code: number; stdout?: string; stderr?: string }> = {}) {
  const calls: string[] = [];
  const run: Runner = async (cmd, args) => {
    const line = [cmd, ...args].join(" ");
    calls.push(line);
    const hit = Object.entries(replies).find(([k]) => line.startsWith(k));
    const r = hit?.[1] ?? { code: 0 };
    return { code: r.code, stdout: r.stdout ?? "", stderr: r.stderr ?? "" };
  };
  return { run, calls };
}

describe("tenant host commands", () => {
  test("a missing user is created as a system user with the tenant uid; an existing one is left alone", async () => {
    const f = fakeRunner({ "getent passwd pgai-t70001": { code: 2 } });
    await new TenantHost(f.run).ensureUser(70001);
    expect(f.calls[1]).toBe("useradd --system --no-create-home --shell /usr/sbin/nologin --uid 70001 --user-group pgai-t70001");
    const g = fakeRunner();
    await new TenantHost(g.run).ensureUser(70001);
    expect(g.calls).toEqual(["getent passwd pgai-t70001"]);
  });

  test("up, stop and down address the tenant's own compose project; stop gives the 60 s grace", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tm-"));
    const file = path.join(dir, "compose.yml");
    fs.writeFileSync(file, "x");
    const f = fakeRunner();
    const h = new TenantHost(f.run);
    await h.up(70001, file);
    await h.stop(70001, file);
    await h.down(70001, file);
    expect(f.calls).toEqual([
      `docker compose -p pgai-t70001 -f ${file} up -d --remove-orphans --force-recreate`,
      `docker compose -p pgai-t70001 -f ${file} stop -t 60`,
      `docker compose -p pgai-t70001 -f ${file} --profile reader --profile report down -t 60 --remove-orphans`,
    ]);
  });

  test("a failed compose up is an error with the tail of stderr", async () => {
    const f = fakeRunner({ "docker compose": { code: 1, stderr: "pull access denied" } });
    await expect(new TenantHost(f.run).up(70001, "/nonexistent")).rejects.toThrow("pull access denied");
  });

  test("ip: only a real IPv4 address (Docker 29 prints `invalid IP` for an exited container)", async () => {
    const ip = (stdout: string, code = 0) => new TenantHost(fakeRunner({ "docker inspect": { code, stdout } }).run).ip(70001, "pgai-mon-reader");
    expect(await ip("172.18.0.2\n")).toBe("172.18.0.2");
    expect(await ip("invalid IP\n")).toBeNull();
    expect(await ip("\n")).toBeNull();
    expect(await ip("", 1)).toBeNull();
  });

  test("an in-place rewrite keeps the inode a container has bind-mounted", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tm-"));
    const file = path.join(dir, "pgwatch-config");
    fs.writeFileSync(file, "api_key=old-and-longer\n");
    const ino = fs.statSync(file).ino;
    new TenantHost().rewriteInPlace(file, "api_key=new\n");
    expect(fs.statSync(file).ino).toBe(ino);
    expect(fs.readFileSync(file, "utf8")).toBe("api_key=new\n");
  });
});

describe("tenant state", () => {
  test("compose ps: one JSON object per line, or an array", () => {
    const lines = '{"Service":"pgai-mon","State":"running","ExitCode":0}\n{"Service":"instance-jobs","State":"exited","ExitCode":1}\n';
    expect(parsePs(lines)).toEqual([
      { service: "pgai-mon", state: "running", exitCode: 0 },
      { service: "instance-jobs", state: "exited", exitCode: 1 },
    ]);
    expect(parsePs('[{"Service":"pgai-mon","State":"exited","ExitCode":4}]')).toEqual([{ service: "pgai-mon", state: "exited", exitCode: 4 }]);
    expect(parsePs("")).toEqual([]);
  });

  test("pgai-mon exited 4 is fenced; any other exit is just not running", () => {
    expect(summarize([{ service: "pgai-mon", state: "exited", exitCode: 4 }])).toEqual({ running: false, fenced: true });
    expect(summarize([{ service: "pgai-mon", state: "exited", exitCode: 1 }])).toEqual({ running: false, fenced: false });
    expect(summarize([{ service: "pgai-mon", state: "running", exitCode: 0 }])).toEqual({ running: true, fenced: false });
  });

  test("health: newest collection across sources and databases; last S3 commit age", () => {
    const h = {
      collector: { by_source: { a: { databases: { a: { last_success_ms: 100 }, a_x: { last_success_ms: 300 } } }, b: { databases: { b: { last_success_ms: null } } } } },
      s3_write: { url: "s3://b/p", last_commit_age_s: 42 },
    };
    expect(lastCollectMs(h)).toBe(300);
    expect(lastCommitAgeS(h)).toBe(42);
    expect(lastCollectMs(null)).toBe(0);
    expect(lastCommitAgeS({ s3_write: null })).toBeNull();
  });
});

describe("degraded", () => {
  const now = Date.parse("2026-12-04T12:00:00Z");
  const started = "2026-12-04T10:00:00Z";
  const health = (lastOk: number | null, err: string | null) => ({
    collector: { by_source: { a: { databases: { a: { last_success_ms: lastOk, last_error: err } } } } },
  });

  test("collecting, or just started: not degraded", async () => {
    const { degradedOf } = await import("../lib/tenants/manager");
    expect(degradedOf(health(now - 60_000, null), now, started).degraded).toBe(false);
    expect(degradedOf(health(null, "timeout expired"), now, "2026-12-04T11:55:00Z").degraded).toBe(false);
  });

  test("no collection for 10 minutes: degraded, with the cause in the customer's words", async () => {
    const { degradedOf } = await import("../lib/tenants/manager");
    expect(degradedOf(health(null, 'connection to server at "db" (192.0.2.1), port 5432 failed: timeout expired'), now, started))
      .toEqual({ degraded: true, cause: "connection timed out: the database does not answer the shared machine's addresses" });
    expect(degradedOf(health(now - 20 * 60_000, 'FATAL: password authentication failed for user "postgres_ai_mon"'), now, started).cause)
      .toBe("password authentication failed: update the password");
    expect(degradedOf(health(null, 'FATAL: no pg_hba.conf entry for host "203.0.113.7"'), now, started).cause)
      .toBe("connection refused: the database does not allow the shared machine's addresses");
  });
});

describe("stoppedAfterUpload (found by story F1: a frozen tenant's data_through)", () => {
  test("only pgai-mon exiting 0 after the stop means its last data was uploaded", () => {
    expect(stoppedAfterUpload([{ service: "pgai-mon", state: "exited", exitCode: 0 }])).toBe(true);
    expect(stoppedAfterUpload([{ service: "pgai-mon", state: "exited", exitCode: 137 }])).toBe(false);
    expect(stoppedAfterUpload([{ service: "pgai-mon", state: "running", exitCode: 0 }])).toBe(false);
    expect(stoppedAfterUpload([{ service: "instance-jobs", state: "exited", exitCode: 0 }])).toBe(false);
  });
});

describe("readerExitCode (found by story F2: the warm-up waited its whole budget on a dead reader)", () => {
  test("an exited reader gives its code; a running or absent one gives null", () => {
    expect(readerExitCode([{ service: "pgai-mon-reader", state: "exited", exitCode: 1 }])).toBe(1);
    expect(readerExitCode([{ service: "pgai-mon-reader", state: "running", exitCode: 0 }])).toBeNull();
    expect(readerExitCode([{ service: "pgai-mon", state: "exited", exitCode: 0 }])).toBeNull();
  });
});
