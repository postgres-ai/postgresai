/**
 * Shared machine tenant manager (#1378): the host side of one tenant: its Unix user,
 * directories, files and compose project. Commands go through an injectable runner so
 * tests can assert them without Docker.
 */
import { execFile } from "node:child_process";
import * as fs from "node:fs";
import { isIPv4 } from "node:net";
import * as path from "node:path";
import { projectName } from "./template";

export type Runner = (cmd: string, args: string[], opts?: { input?: string; timeoutMs?: number }) => Promise<{ code: number; stdout: string; stderr: string }>;

export const execRunner: Runner = (cmd, args, opts = {}) =>
  new Promise((resolve) => {
    const child = execFile(cmd, args, { timeout: opts.timeoutMs ?? 300_000, maxBuffer: 16 << 20 }, (err, stdout, stderr) => {
      const raw: unknown = err ? (err as { code?: unknown }).code : 0;
      resolve({ code: typeof raw === "number" ? raw : err ? 1 : 0, stdout: String(stdout), stderr: String(stderr) });
    });
    if (opts.input !== undefined) child.stdin?.end(opts.input);
  });

export interface ServiceState {
  service: string;
  state: string; // running | exited | created | ...
  exitCode: number;
}

export class TenantHost {
  constructor(private run: Runner = execRunner) {}

  async ensureUser(uid: number): Promise<void> {
    const name = `pgai-t${uid}`;
    const r = await this.run("getent", ["passwd", name]);
    if (r.code === 0) return;
    const add = await this.run("useradd", ["--system", "--no-create-home", "--shell", "/usr/sbin/nologin", "--uid", String(uid), "--user-group", name]);
    if (add.code !== 0) throw new Error(`useradd ${name}: ${add.stderr.trim()}`);
  }

  async removeUser(uid: number): Promise<void> {
    await this.run("userdel", [`pgai-t${uid}`]);
  }

  /** A directory owned by the tenant, 0700. */
  ensureDir(dir: string, uid: number): void {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
    fs.chownSync(dir, uid, uid);
    fs.chmodSync(dir, 0o700);
  }

  /**
   * In-place rewrite of a file a running container has bind-mounted on its own: a rename
   * would leave the container on the old inode (instance-jobs then sees link count 0 and
   * exits, #523). Small files only (tokens, the pgwatch config).
   */
  rewriteInPlace(file: string, content: string): void {
    const fd = fs.openSync(file, "r+");
    try {
      fs.ftruncateSync(fd, 0);
      fs.writeSync(fd, content, 0);
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
  }

  /** Atomic write of a file owned by the tenant (or root), 0600 unless given. */
  writeFile(file: string, content: string, uid: number, mode = 0o600): void {
    const tmp = path.join(path.dirname(file), `.${path.basename(file)}.tmp-${process.pid}`);
    const fd = fs.openSync(tmp, "w", mode);
    try {
      fs.writeSync(fd, content);
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    fs.chownSync(tmp, uid, uid);
    fs.chmodSync(tmp, mode);
    fs.renameSync(tmp, file);
  }

  private compose(uid: number, composePath: string, args: string[], timeoutMs?: number) {
    return this.run("docker", ["compose", "-p", projectName(uid), "-f", composePath, ...args], { timeoutMs });
  }

  async up(uid: number, composePath: string): Promise<void> {
    const r = await this.compose(uid, composePath, ["up", "-d", "--remove-orphans", "--force-recreate"], 600_000);
    if (r.code !== 0) throw new Error(`compose up ${projectName(uid)}: ${r.stderr.trim().slice(-500)}`);
  }

  /** A clean stop: pgai-mon flushes, uploads and releases its lease within the 60 s grace. */
  async stop(uid: number, composePath: string): Promise<void> {
    const r = await this.compose(uid, composePath, ["stop", "-t", "60"], 180_000);
    if (r.code !== 0) throw new Error(`compose stop ${projectName(uid)}: ${r.stderr.trim().slice(-500)}`);
  }

  async down(uid: number, composePath: string): Promise<void> {
    if (!fs.existsSync(composePath)) return;
    // every profile: a frozen tenant's reader (and a report run) are services of their own profiles,
    // which a plain down leaves behind (found deleting a frozen tenant on the dev box)
    const r = await this.compose(uid, composePath, ["--profile", "reader", "--profile", "report", "down", "-t", "60", "--remove-orphans"], 180_000);
    if (r.code !== 0) throw new Error(`compose down ${projectName(uid)}: ${r.stderr.trim().slice(-500)}`);
  }

  /** A frozen tenant's read-only reader (the reader profile), or its own job runner once the reader is warm. */
  async startReader(uid: number, composePath: string, service: "pgai-mon-reader" | "instance-jobs" = "pgai-mon-reader"): Promise<void> {
    const r = await this.compose(uid, composePath, ["--profile", "reader", "up", "-d", "--no-deps", service], 300_000);
    if (r.code !== 0) throw new Error(`${service} up ${projectName(uid)}: ${r.stderr.trim().slice(-500)}`);
  }

  async stopReader(uid: number, composePath: string): Promise<void> {
    const r = await this.compose(uid, composePath, ["--profile", "reader", "stop", "-t", "10", "pgai-mon-reader", "instance-jobs"], 120_000);
    if (r.code !== 0) throw new Error(`reader stop ${projectName(uid)}: ${r.stderr.trim().slice(-500)}`);
  }

  /** One checkup report (the compose file's report profile); resolves with the exit code. */
  async report(uid: number, composePath: string, first: boolean): Promise<{ code: number; tail: string }> {
    const args = ["compose", "-p", projectName(uid), "-f", composePath, "--profile", "report", "run",
      "--rm", "--no-deps", "-e", `REPORT_FIRST=${first ? 1 : 0}`, "postgres-reports"];
    const r = await this.run("docker", args, { timeoutMs: 3_600_000 });
    return { code: r.code, tail: (r.stderr || r.stdout).trim().slice(-500) };
  }

  async ps(uid: number, composePath: string): Promise<ServiceState[]> {
    return (await this.psOrNull(uid, composePath)) ?? [];
  }

  /** `ps`, but null when Docker did not answer: an empty list then says nothing about the containers. */
  async psOrNull(uid: number, composePath: string): Promise<ServiceState[] | null> {
    if (!fs.existsSync(composePath)) return [];
    const r = await this.compose(uid, composePath, ["ps", "-a", "--format", "json"]);
    return r.code === 0 ? parsePs(r.stdout) : null;
  }

  /** The tenant network's IPv4 subnets (CIDRs); none before its first up. */
  async subnets(uid: number): Promise<string[]> {
    const r = await this.run("docker", ["network", "inspect", "-f", "{{range .IPAM.Config}}{{.Subnet}} {{end}}", projectName(uid)]);
    return r.code === 0 ? r.stdout.split(/\s+/).filter((s) => /^\d+\.\d+\.\d+\.\d+\/\d+$/.test(s)) : [];
  }

  /**
   * The container's IPv4 address on the tenant's network, for the manager's own /health and /sql
   * calls. Null when it is not running: Docker 29 then prints `invalid IP`, older ones nothing.
   */
  async ip(uid: number, service: string): Promise<string | null> {
    const r = await this.run("docker", ["inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", `${projectName(uid)}-${service}-1`]);
    const ip = r.stdout.trim();
    return r.code === 0 && isIPv4(ip) ? ip : null;
  }
}

/** `docker compose ps --format json` prints one JSON object per line (or an array in old versions). */
export function parsePs(stdout: string): ServiceState[] {
  const text = stdout.trim();
  if (!text) return [];
  const rows: Record<string, unknown>[] = text.startsWith("[")
    ? (JSON.parse(text) as Record<string, unknown>[])
    : text.split("\n").filter(Boolean).map((l) => JSON.parse(l) as Record<string, unknown>);
  return rows.map((r) => ({
    service: String(r.Service ?? ""),
    state: String(r.State ?? ""),
    exitCode: Number(r.ExitCode ?? 0),
  }));
}

/**
 * After a stop: pgai-mon exited 0, which it does only after its final flush and upload (a clean stop
 * within the grace). Its data is then in the store up to the stop (a frozen tenant's data_through).
 */
export function stoppedAfterUpload(states: ServiceState[]): boolean {
  const mon = states.find((s) => s.service === "pgai-mon");
  return !!mon && mon.state === "exited" && mon.exitCode === 0;
}

/** A frozen tenant's reader that already exited: its exit code (nothing will answer), else null. */
export function readerExitCode(states: ServiceState[]): number | null {
  const r = states.find((s) => s.service === "pgai-mon-reader");
  return r && r.state === "exited" ? r.exitCode : null;
}

/** pgai-mon exits 4 when another writer fenced it: never restart that automatically. */
export const FENCED_EXIT_CODE = 4;

export function summarize(states: ServiceState[]): { running: boolean; fenced: boolean } {
  const mon = states.find((s) => s.service === "pgai-mon");
  return {
    running: mon?.state === "running",
    fenced: !!mon && mon.state === "exited" && mon.exitCode === FENCED_EXIT_CODE,
  };
}
