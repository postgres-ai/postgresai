/**
 * Shared machine tenant manager (#1378): the loop.
 *
 * Syncs the desired set over the host channel, plans actions (plan.ts), applies them
 * through the host (docker.ts), serves per-tenant credentials (creds.ts) and reports
 * per-tenant state every 30 s. A failed sync changes nothing: running tenants keep
 * running. See plan.ts for the safety rules.
 */
import { randomBytes } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import * as yaml from "js-yaml";
import { CredentialsEndpoint, ipv4In } from "./creds";
import { readerExitCode, summarize, TenantHost, stoppedAfterUpload } from "./docker";
import { Journal } from "./journal";
import { type Action, type DesiredSet, type DesiredTenant, type JournalEntry, plan, rolloutBatches, versionFor, rolloutKey, backToHealthy, withPendingTakeover, uidHeldBy } from "./plan";
import { HostChannel } from "./platform";
import { reportDue } from "./reports";
import { assumeRole, type AwsCreds, baseCreds, s3DeletePrefix, secretString, tenantS3Policy } from "./sts";
import { composeFile, configDir, dataDir, DB_TOKEN_URL, type HostSettings, instancesYaml, pgaiMonConfig, pgaiMonReaderConfig, pgwatchConfig, projectName, UID_BASE } from "./template";

export interface ManagerConfig {
  api_base_url: string;
  /** Development: the host credential in a file. Production: written there from Secrets Manager by ansible. */
  credential_file: string;
  /** AWS: the Secrets Manager secret holding the host credential; written to credential_file at start and hourly. */
  credential_secret_id?: string;
  journal_file: string;
  instance_id: string;
  stagger_ms: number;
  report_interval_ms: number;
  /** Daily checkup reports run at once (each is a reporter container for up to an hour). */
  checkup_concurrency: number;
  creds_listen_host: string;
  creds_listen_port: number;
  sts_endpoint: string;
  tenant_role_arn: string;
  collector_role_arn: string;
  host: HostSettings;
  cf_access_client_id?: string;
  cf_access_client_secret?: string;
}

/** The one-shot recovery marker, next to the journal (shared_host.yml -e shared_host_recover=true). */
/** Reconcile against the cached desired set at least this often. */
export const RECONCILE_EVERY_MS = 60_000;

export const recoverMarkerPath = (journalFile: string): string => path.join(path.dirname(journalFile), "recover-once");

export function loadConfig(file: string): ManagerConfig {
  const raw = yaml.load(fs.readFileSync(file, "utf8")) as Partial<ManagerConfig> & { host: HostSettings };
  const need = ["api_base_url", "credential_file", "journal_file", "sts_endpoint", "tenant_role_arn"] as const;
  for (const k of need) if (!raw[k]) throw new Error(`${file}: ${k} is required`);
  return {
    instance_id: raw.instance_id ?? (fs.existsSync("/etc/hostname") ? fs.readFileSync("/etc/hostname", "utf8").trim() : "unknown"),
    stagger_ms: raw.stagger_ms ?? 3000,
    report_interval_ms: raw.report_interval_ms ?? 30_000,
    checkup_concurrency: raw.checkup_concurrency ?? 2,
    creds_listen_host: raw.creds_listen_host ?? "169.254.170.2",
    creds_listen_port: raw.creds_listen_port ?? 80,
    collector_role_arn: raw.collector_role_arn ?? "",
    ...raw,
  } as ManagerConfig;
}

const log = (m: string) => console.log(`${new Date().toISOString()} tenant-manager: ${m}`);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const token = () => randomBytes(24).toString("hex");

/** The newest last_success_ms of any database of any source in pgai-mon's /health. */
export function lastCollectMs(h: Record<string, unknown> | null): number {
  const bySource = ((h?.collector as Record<string, unknown> | undefined)?.by_source ?? {}) as Record<string, { databases?: Record<string, { last_success_ms?: number | null }> }>;
  let best = 0;
  for (const src of Object.values(bySource)) for (const db of Object.values(src.databases ?? {})) best = Math.max(best, db.last_success_ms ?? 0);
  return best;
}

/** Seconds since the store's last commit to S3 (pgai-mon /health s3_write), or null. */
export function lastCommitAgeS(h: Record<string, unknown> | null): number | null {
  const w = h?.s3_write as unknown;
  const list = Array.isArray(w) ? w : w ? [w] : [];
  const ages = list.map((x) => (x as { last_commit_age_s?: number | null }).last_commit_age_s).filter((x): x is number => typeof x === "number");
  return ages.length ? Math.min(...ages) : null;
}

/** A rollout batch must be collecting within this long; the canary soaks this long first. */
export const ROLLOUT_HEALTH_MS = 10 * 60_000;
export const ROLLOUT_CANARY_SOAK_MS = 10 * 60_000;

/** A frozen tenant's reader stops this long after its last Console job; it gets this long to warm. */
export const READER_IDLE_MS = 30 * 60_000;
export const READER_WARM_MS = 120_000;
/** A reader nobody has queued jobs for is still checked this often: its job runner can claim them unseen. */
export const READER_CHECK_MS = 15_000;
/** A dead reader is started again this long after its last start, doubling with every further death. */
export const READER_RETRY_MS = 30_000;
export const READER_RETRY_MAX_MS = 5 * 60_000;
/** A reader that ran this long starts counting its deaths anew. */
export const READER_STABLE_MS = 10 * 60_000;

interface FrozenReader {
  last: number; // the last pass that saw Console jobs waiting
  state: "down" | "warming" | "up";
  startedAt: number;
  checkedAt: number;
  deaths: number;
  retryAt: number;
  /** How the warm-up ended; null while it runs. */
  warm: { alive: boolean; text: string } | null;
}

/** No collection for this long (after the first 10 minutes of a tenant) is degraded. */
export const DEGRADED_AFTER_MS = 10 * 60_000;

/**
 * Whether a running tenant fails to collect, and why in the customer's words
 * (the platform emails them after a hold). The cause comes from pgai-mon's
 * last error for a database; passwords never appear in it.
 */
export function degradedOf(h: Record<string, unknown> | null, now: number, startedAt: string | null | undefined): { degraded: boolean; cause: string | null } {
  const started = startedAt ? Date.parse(startedAt) : now;
  if (!h || now - started < DEGRADED_AFTER_MS) return { degraded: false, cause: null };
  const last = lastCollectMs(h);
  if (last && now - last < DEGRADED_AFTER_MS) return { degraded: false, cause: null };
  const bySource = ((h.collector as Record<string, unknown> | undefined)?.by_source ?? {}) as Record<string, { databases?: Record<string, { last_error?: string | null }> }>;
  const raw = Object.values(bySource).flatMap((s) => Object.values(s.databases ?? {})).map((db) => db.last_error).find((e): e is string => !!e) ?? "";
  const cause = /timeout|timed out/i.test(raw)
    ? "connection timed out: the database does not answer the shared machine's addresses"
    : /refused|no route|unreachable|pg_hba/i.test(raw)
      ? "connection refused: the database does not allow the shared machine's addresses"
      : /password authentication failed|authentication failed/i.test(raw)
        ? "password authentication failed: update the password"
        : /ssl|tls|certificate/i.test(raw)
          ? "TLS failed: the database must accept TLS connections"
          : /permission denied|must be|pg_monitor/i.test(raw)
            ? "the monitoring user lacks permissions: run prepare-db again"
            : raw
              ? "PostgresAI cannot collect from the database"
              : "no data collected yet";
  return { degraded: true, cause };
}

export class TenantManager {
  private journal: Journal;
  private channel: HostChannel;
  private host = new TenantHost();
  private creds = new CredentialsEndpoint();
  private desired: DesiredSet | null = null;
  private orphans = new Set<string>();
  private lastUpload = new Map<string, string>();
  private stopping = false;

  constructor(private cfg: ManagerConfig, private opts: { recover: boolean } = { recover: false }) {
    this.journal = new Journal(cfg.journal_file);
    const extra: Record<string, string> = {};
    if (cfg.cf_access_client_id) {
      extra["CF-Access-Client-Id"] = cfg.cf_access_client_id;
      extra["CF-Access-Client-Secret"] = cfg.cf_access_client_secret ?? "";
    }
    this.channel = new HostChannel(cfg.api_base_url, () => fs.readFileSync(cfg.credential_file, "utf8").trim(), extra);
  }

  /** The host credential version confirmed to the platform (which then revokes the older ones). */
  private confirmedCredential = 0;

  /**
   * After staff renew the host credential, the platform keeps the old one valid until the host
   * confirms with the new one; until then a leaked old credential could still read tenant secrets
   * (REV !626). Retried every pass: a host still on the old credential gets PT409.
   */
  private async confirmCredential(): Promise<void> {
    const v = this.desired?.host.host_credential_version;
    if (!v || v <= this.confirmedCredential) return;
    try {
      await this.channel.confirmCredential(v);
      this.confirmedCredential = v;
      log(`host credential version ${v} confirmed; older ones revoked`);
    } catch {
      // not on the new credential yet (Secrets Manager is read hourly and at start)
    }
  }

  private composePath(uid: number) {
    return `${configDir(this.cfg.host, uid)}/compose.yml`;
  }

  /** AWS: the host credential from Secrets Manager into credential_file (0600), when it changed. */
  private async refreshCredential(): Promise<void> {
    if (!this.cfg.credential_secret_id) return;
    const value = await secretString(await baseCreds(), { secretId: this.cfg.credential_secret_id, region: this.cfg.host.region });
    const cur = fs.existsSync(this.cfg.credential_file) ? fs.readFileSync(this.cfg.credential_file, "utf8").trim() : "";
    if (cur === value) return;
    const tmp = `${this.cfg.credential_file}.tmp-${process.pid}`;
    fs.writeFileSync(tmp, `${value}\n`, { mode: 0o600 });
    fs.renameSync(tmp, this.cfg.credential_file);
    log("host credential updated from Secrets Manager");
  }

  async run(): Promise<void> {
    // a replacement machine: shared_host.yml -e shared_host_recover=true leaves this marker so the
    // service's own first start recovers (no separate --recover run); removed once the journal is rebuilt
    const marker = recoverMarkerPath(this.cfg.journal_file);
    const recover = this.opts.recover || fs.existsSync(marker);
    await this.refreshCredential();
    setInterval(() => this.refreshCredential().catch((e) => log(`credential refresh failed: ${(e as Error).message}`)), 3_600_000).unref();
    this.journal.load();
    const nvmeWiped = this.journal.instanceId === this.cfg.instance_id && !fs.existsSync(`${this.cfg.host.dataRoot}/.pgai-nvme-marker`);
    const takeover = recover || nvmeWiped;
    if (takeover) log(recover ? "recovery start: active tenants take their stores over once" : "the data disk was wiped on this instance: active tenants take their stores over once");
    fs.mkdirSync(this.cfg.host.dataRoot, { recursive: true });
    fs.writeFileSync(`${this.cfg.host.dataRoot}/.pgai-nvme-marker`, this.cfg.instance_id);
    this.journal.instanceId = this.cfg.instance_id;
    this.journal.save();
    await this.creds.listen(this.cfg.creds_listen_host, this.cfg.creds_listen_port);
    log(`credentials endpoint on ${this.cfg.creds_listen_host}:${this.cfg.creds_listen_port}`);
    process.on("SIGTERM", () => (this.stopping = true));
    process.on("SIGINT", () => (this.stopping = true));

    let known: number | null = null;
    let firstPass = true;
    let nextReconcile = 0;
    let nextReport = 0;
    while (!this.stopping) {
      let wait = 5000;
      const woken = new Promise<void>((r) => (this.wake = r));
      try {
        const s = await this.channel.sync(firstPass ? null : known);
        wait = s.next_poll_ms ?? 5000;
        if (!s.unchanged) {
          this.desired = s as DesiredSet;
          known = s.set_generation;
          if (firstPass && recover) {
            this.journal.rebuildFrom(this.desired, this.cfg.instance_id);
            this.journal.save();
            fs.rmSync(marker, { force: true });
          }
          await this.reconcile(takeover && firstPass);
          nextReconcile = Date.now() + RECONCILE_EVERY_MS;
          // a restarted manager: the tenants it did not start in this run are not in the
          // credentials endpoint yet (their sessions would expire with no refresh)
          await this.registerRunningCreds().catch((e) => log(`credentials re-registration failed: ${(e as Error).message}`));
          firstPass = false;
        } else if (this.desired && Date.now() >= nextReconcile) {
          // a crashed or OOM-killed container (restart: "no") or a start that failed comes back within
          // a minute, not at the next change of the desired set (REV !626)
          await this.reconcile(false);
          await this.registerRunningCreds().catch((e) => log(`credentials re-registration failed: ${(e as Error).message}`));
          nextReconcile = Date.now() + RECONCILE_EVERY_MS;
        }
        await this.confirmCredential();
      } catch (e) {
        log(`sync failed, keeping the current state: ${(e as Error).message}`);
      }
      if (Date.now() >= nextReport) {
        await this.report().catch((e) => log(`report failed: ${(e as Error).message}`));
        nextReport = Date.now() + this.cfg.report_interval_ms;
      }
      this.startDueCheckups();
      await this.stepRollout().catch((e) => log(`rollout step failed: ${(e as Error).message}`));
      await this.serveFrozen().catch((e) => log(`frozen poll failed: ${(e as Error).message}`));
      await Promise.race([sleep(wait), woken]);
    }
    log("stopping");
    await this.creds.close();
  }

  /**
   * The daily checkup reports (reports.ts picks who is due): run in the
   * background, at most checkup_concurrency at once, so the loop never waits
   * on one. A failed run is tried again after 30 minutes.
   */
  private checkupsRunning = new Set<string>();
  private checkupRetryAt = new Map<string, number>();

  private startDueCheckups(): void {
    const now = Date.now();
    for (const [id, j] of this.journal.entries) {
      if (this.checkupsRunning.size >= this.cfg.checkup_concurrency || this.stopping) return;
      if (j.applied_state !== "active" || this.checkupsRunning.has(id)) continue;
      if ((this.checkupRetryAt.get(id) ?? 0) > now) continue;
      if (!reportDue({ tenantId: id, startedAt: j.started_at, lastReportAt: j.last_report_at, now })) continue;
      const uid = UID_BASE + j.uid_number;
      const first = !j.last_report_at;
      this.checkupsRunning.add(id);
      this.host
        .report(uid, this.composePath(uid), first)
        .then((r) => {
          if (r.code === 0) {
            const e = this.journal.entries.get(id);
            if (e) e.last_report_at = new Date(now).toISOString();
            this.journal.save();
            log(`checkup report of ${id} done`);
          } else {
            this.checkupRetryAt.set(id, Date.now() + 30 * 60_000);
            log(`checkup report of ${id} failed (exit ${r.code}): ${r.tail}`);
          }
        })
        .catch((e) => {
          this.checkupRetryAt.set(id, Date.now() + 30 * 60_000);
          log(`checkup report of ${id} failed: ${(e as Error).message}`);
        })
        .finally(() => this.checkupsRunning.delete(id));
    }
  }

  /**
   * Frozen tenants (staff froze them: no collection) still answer the
   * Console: while the platform has jobs for one, its read-only reader and
   * its own job runner run; READER_IDLE_MS after the last job they stop.
   * One pass only takes steps (stepReader): it never waits for a reader to warm,
   * so a broken tenant does not hold up the others.
   */
  private readersUp = new Map<string, FrozenReader>();
  /** Ends the loop's sleep: a warm-up ended and its job runner can start. */
  private wake: () => void = () => {};

  private async serveFrozen(): Promise<void> {
    const frozen = [...this.journal.entries.values()].filter((j) => j.applied_state === "frozen");
    if (!frozen.length && !this.readersUp.size) return;
    const now = Date.now();
    const waiting = new Set((await this.channel.frozenJobPoll()).tenants);
    for (const id of waiting) {
      if (this.journal.entries.get(id)?.applied_state !== "frozen") continue;
      const r = this.readersUp.get(id);
      if (r) r.last = now;
      else this.readersUp.set(id, { last: now, state: "down", startedAt: 0, checkedAt: 0, deaths: 0, retryAt: 0, warm: null });
    }
    for (const [id, r] of this.readersUp) {
      const j = this.journal.entries.get(id);
      if (!j || j.applied_state !== "frozen") {
        this.readersUp.delete(id);
        continue;
      }
      const uid = UID_BASE + j.uid_number;
      if (now - r.last >= READER_IDLE_MS) {
        this.readersUp.delete(id);
        await this.host.stopReader(uid, this.composePath(uid)).catch((e) => log(`reader stop ${id}: ${(e as Error).message}`));
        log(`reader of frozen ${id} stopped (idle)`);
        continue;
      }
      await this.stepReader(id, uid, r, waiting.has(id)).catch((e) => log(`reader of frozen ${id}: ${(e as Error).message}`));
    }
  }

  /** The next step of one frozen tenant's reader: start it, let its job runner in once warm, or notice its death. */
  private async stepReader(id: string, uid: number, r: FrozenReader, waiting: boolean): Promise<void> {
    const file = this.composePath(uid);
    if (r.state === "up") {
      if (!waiting && Date.now() - r.checkedAt < READER_CHECK_MS) return;
      r.checkedAt = Date.now();
      const states = await this.host.psOrNull(uid, file);
      const dead = states && ["pgai-mon-reader", "instance-jobs"].filter((s) => !states.some((x) => x.service === s && x.state === "running"));
      if (!dead?.length) return;
      this.readerFailed(id, r, `${dead.join(" and ")} not running: see docker logs`);
    }
    if (r.state === "warming") {
      if (!r.warm) return;
      const { alive, text } = r.warm;
      if (alive) {
        r.state = "up";
        r.checkedAt = Date.now();
      } else this.readerFailed(id, r, text);
      // also without a reader (a run with no stored data): the Console's jobs then fail at once
      // instead of waiting for their expiry
      await this.host.startReader(uid, file, "instance-jobs");
      if (alive) log(`reader of frozen ${id} started for Console jobs (${text})`);
      return;
    }
    if (Date.now() < r.retryAt) return;
    try {
      // a replaced machine: the rebuilt journal knows the tenant, its files are gone
      const t = this.desired?.tenants.find((x) => x.tenant_id === id);
      if (t && !fs.existsSync(file)) await this.prepareFrozen(t);
      // A cold reader's first query over S3 can exceed the job's 15 s: warm it before
      // the job runner can claim the Console's job (after a death it still runs).
      if (r.deaths) await this.host.stopReader(uid, file);
      await this.host.startReader(uid, file);
    } catch (e) {
      this.readerFailed(id, r, (e as Error).message);
      if (fs.existsSync(file)) await this.host.startReader(uid, file, "instance-jobs");
      return;
    }
    r.state = "warming";
    r.startedAt = Date.now();
    r.warm = null;
    void this.warmReader(uid, () => this.readersUp.get(id) === r)
      .catch((e) => ({ alive: false, text: (e as Error).message }))
      .then((warm) => {
        r.warm = warm;
        this.wake();
      });
  }

  /** Down until retryAt. One that ran for a while comes back at once, one that cannot start backs off. */
  private readerFailed(id: string, r: FrozenReader, why: string): void {
    const now = Date.now();
    const ran = r.state === "up" ? now - r.startedAt : 0;
    r.deaths = ran >= READER_STABLE_MS ? 1 : r.deaths + 1;
    r.retryAt = now - ran + Math.min(READER_RETRY_MS * 2 ** (r.deaths - 1), READER_RETRY_MAX_MS);
    r.state = "down";
    log(`reader of frozen ${id}: ${why}; next start in ${Math.max(0, Math.ceil((r.retryAt - now) / 1000))} s`);
  }

  /**
   * A new host version (staff: v1.shared_host_rollout run): a canary tenant first,
   * then batches of 10; each batch must be running and collecting within
   * ROLLOUT_HEALTH_MS before the next starts, the canary after ROLLOUT_CANARY_SOAK_MS.
   * A batch that is not stops the rollout here (reported; staff pause or abort it);
   * until all tenants run the new version, other restarts keep the last healthy one.
   */
  private rollout: { target: string; batches: string[][]; idx: number; batchAt: number; soakUntil: number } | null = null;

  /** Restarts these tenants on the last healthy version (a stopped or aborted rollout). */
  private async rollBack(ids: string[], why: string): Promise<void> {
    const healthy = this.journal.lastHealthyVersion;
    if (!healthy || !ids.length || !this.desired) return;
    for (const id of ids) {
      const t = this.desired.tenants.find((x) => x.tenant_id === id);
      if (!t || t.state !== "active" || this.stopping) continue;
      await this.startTenant(t, false, healthy).catch((e) => log(`roll back ${id}: ${(e as Error).message}`));
    }
    this.journal.save();
    log(`${why}: ${ids.length} tenant(s) back on ${healthy}`);
  }
  private rolloutFailed: string | null = null;

  private async stepRollout(): Promise<void> {
    const d = this.desired;
    const target = d?.host.version;
    if (!d || !target) {
      this.rollout = null;
      return;
    }
    // abort: every tenant already moved goes back to the last healthy version (S3)
    if (d.host.rollout === "abort") {
      this.rollout = null;
      await this.rollBack(backToHealthy(this.journal.entries, target, this.journal.lastHealthyVersion), `rollout to ${target} aborted`);
      return;
    }
    if (d.host.rollout !== "run") {
      this.rollout = null;
      return;
    }
    if (this.rolloutFailed === rolloutKey(d.host)) return;
    if (!this.journal.lastHealthyVersion) {
      // the first version this host runs: nothing to roll from
      this.journal.lastHealthyVersion = target;
      this.journal.save();
      return;
    }
    if (!this.rollout || this.rollout.target !== target) {
      const batches = rolloutBatches(d, this.journal.entries);
      if (!batches.length) {
        if (this.journal.lastHealthyVersion !== target) {
          this.journal.lastHealthyVersion = target;
          this.journal.save();
          log(`rollout to ${target}: complete`);
        }
        return;
      }
      this.rollout = { target, batches, idx: 0, batchAt: 0, soakUntil: 0 };
      log(`rollout to ${target}: ${batches.flat().length} tenant(s), canary ${batches[0][0]}`);
    }
    const r = this.rollout;
    const now = Date.now();
    if (r.idx > 0) {
      const prevBatch = r.batches[r.idx - 1];
      const healthy = await Promise.all(prevBatch.map((id) => this.collecting(id)));
      if (healthy.some((ok) => !ok) || now < r.soakUntil) {
        if (now - r.batchAt > ROLLOUT_HEALTH_MS && healthy.some((ok) => !ok)) {
          this.rolloutFailed = rolloutKey(d.host);
          this.rollout = null;
          log(`rollout to ${target} stopped: ${prevBatch.filter((_, i) => !healthy[i]).join(", ")} not collecting on it`);
          // nobody waits on a broken version: the batch goes back to the last healthy one (S3)
          await this.rollBack(prevBatch, `rollout to ${target} stopped`);
        }
        return;
      }
    }
    if (r.idx >= r.batches.length) {
      this.rollout = null; // recomputed: anything still behind gets a new batch, else complete
      return;
    }
    const batch = r.batches[r.idx];
    for (const id of batch) {
      const t = d.tenants.find((x) => x.tenant_id === id);
      if (!t || t.state !== "active" || this.stopping) continue;
      await this.startTenant(t, false, target).catch((e) => log(`rollout ${id}: ${(e as Error).message}`));
    }
    this.journal.save();
    r.batchAt = Date.now();
    r.soakUntil = r.idx === 0 ? r.batchAt + ROLLOUT_CANARY_SOAK_MS : r.batchAt;
    r.idx++;
  }

  /**
   * Queries the reader until it answers (up to READER_WARM_MS): it then has the catalog and series
   * cached. Runs beside the loop: it only reads, and ends when the tenant's reader is not `wanted`.
   */
  private async warmReader(uid: number, wanted: () => boolean): Promise<{ alive: boolean; text: string }> {
    const started = Date.now();
    const tok = fs.readFileSync(`${configDir(this.cfg.host, uid)}/mon-read.token`, "utf8").trim();
    while (Date.now() - started < READER_WARM_MS && !this.stopping && wanted()) {
      const ip = await this.host.ip(uid, "pgai-mon-reader");
      if (!ip) {
        // exited (a bad config, an unreachable store): waiting out the budget helps nobody
        const code = readerExitCode(await this.host.ps(uid, this.composePath(uid)));
        if (code !== null) return { alive: false, text: `the reader exited (code ${code}): see docker logs ${projectName(uid)}-pgai-mon-reader-1` };
      }
      if (ip) {
        try {
          const r = await fetch(`http://${ip}:8765/sql`, {
            method: "POST",
            headers: { authorization: `Bearer ${tok}`, "content-type": "text/plain; charset=utf-8", accept: "application/json" },
            body: "SELECT count(*) FROM series",
            signal: AbortSignal.timeout(60_000),
          });
          if (r.ok) return { alive: true, text: `warm in ${Math.round((Date.now() - started) / 1000)} s` };
        } catch {
          // not listening yet, or still loading
        }
      }
      await sleep(2000);
    }
    return { alive: true, text: "not warm: jobs may time out on the first try" };
  }

  /** Running on the rollout target and collected within DEGRADED_AFTER_MS (non-active/removed tenants no longer gate rollouts). */
  private async collecting(id: string): Promise<boolean> {
    const j = this.journal.entries.get(id);
    const t = this.desired?.tenants.find((x) => x.tenant_id === id);
    if (!j || j.applied_state !== "active" || !t || t.state !== "active") return true;
    if (this.rollout && j.version !== this.rollout.target) return false;
    const uid = UID_BASE + j.uid_number;
    if (!summarize(await this.host.ps(uid, this.composePath(uid))).running) return false;
    const last = lastCollectMs(await this.health(uid));
    return last > 0 && Date.now() - last < DEGRADED_AFTER_MS;
  }

  /**
   * Frozen tenants seen stopped: only startTenant starts their writer again, so Docker is not
   * asked about each of them on every pass (archived runs take no slot: there can be hundreds).
   */
  private stoppedFrozen = new Set<string>();

  private async writerState(id: string, j: JournalEntry): Promise<{ running: boolean; fenced: boolean }> {
    if (j.applied_state === "frozen" && this.stoppedFrozen.has(id)) return { running: false, fenced: false };
    const uid = UID_BASE + j.uid_number;
    const states = await this.host.psOrNull(uid, this.composePath(uid));
    const s = summarize(states ?? []);
    // only a real answer counts, and a fenced writer must stay visible (it is never started by itself)
    if (j.applied_state === "frozen" && states && !s.running && !s.fenced) this.stoppedFrozen.add(id);
    // a reader left running by the previous manager process: watched and stopped when idle, as our own
    if (j.applied_state === "frozen" && !s.running && !this.readersUp.has(id)
      && states?.some((x) => (x.service === "pgai-mon-reader" || x.service === "instance-jobs") && x.state === "running")) {
      this.readersUp.set(id, { last: Date.now(), state: "up", startedAt: Date.now(), checkedAt: 0, deaths: 0, retryAt: 0, warm: null });
    }
    return s;
  }

  private async running() {
    const m = new Map<string, { tenant_id: string; running: boolean; fenced: boolean }>();
    for (const [id, j] of this.journal.entries) m.set(id, { tenant_id: id, ...(await this.writerState(id, j)) });
    return m;
  }

  /** Tenants owed a takeover (recovery or wiped disk) whose start has not succeeded yet. */
  private pendingTakeover = new Set<string>();

  async reconcile(takeover: boolean): Promise<void> {
    if (!this.desired) return;
    if (takeover) for (const t of this.desired.tenants) if (t.state === "active") this.pendingTakeover.add(t.tenant_id);
    // a tenant in the batch the running rollout is currently health-checking is the rollout's to
    // judge: restarting it here (on the last healthy version) would hide a crashing new version
    // from the health check (REV !626 r2/r3). Tenants already on the host's target version keep
    // it across start/restart (unless the rollout is aborting or committed_version pins them).
    const moved = new Set(this.rollout && this.rollout.idx > 0 ? this.rollout.batches[this.rollout.idx - 1] ?? [] : []);
    const hostTarget = this.desired.host.rollout !== "abort" ? this.desired.host.version : null;
    const actions = plan(this.desired, this.journal.entries, await this.running(), { takeover })
      .map((a) => withPendingTakeover(a, this.pendingTakeover))
      .filter((a) => !(a.kind === "start" && moved.has(a.tenant.tenant_id)));
    this.orphans = new Set(actions.filter((a) => a.kind === "orphan").map((a) => (a as { tenant_id: string }).tenant_id));
    for (const a of actions) {
      if (this.stopping) return;
      try {
        const prev = a.kind === "start" || a.kind === "restart" ? this.journal.entries.get(a.tenant.tenant_id) : undefined;
        const ver = hostTarget && prev && !prev.committed_version && prev.version === hostTarget ? hostTarget : undefined;
        await this.apply(a, ver);
        if (a.kind === "start") this.pendingTakeover.delete(a.tenant.tenant_id);
      } catch (e) {
        log(`${a.kind} ${"tenant" in a ? a.tenant.tenant_id : a.tenant_id} failed: ${(e as Error).message}`);
      }
      if (a.kind === "create" || a.kind === "start" || a.kind === "restart") await sleep(this.cfg.stagger_ms);
    }
    this.journal.save();
  }

  private async apply(a: Action, versionOverride?: string): Promise<void> {
    switch (a.kind) {
      case "create":
      case "start":
      case "restart":
        return this.startTenant(a.tenant, a.kind === "start" ? a.takeover : false, versionOverride);
      case "prepare":
        return this.prepareFrozen(a.tenant);
      case "stop": {
        const uid = UID_BASE + a.tenant.uid_number;
        const wasRunning = summarize(await this.host.ps(uid, this.composePath(uid))).running;
        await this.host.stop(uid, this.composePath(uid));
        // leaving frozen: its reader (a profile of its own, which a plain stop leaves running) goes too
        // (REV !626 r2: frozen -> suspended left the reader up for good)
        const prevState = this.journal.entries.get(a.tenant.tenant_id)?.applied_state;
        if (a.to !== "frozen" && (this.readersUp.delete(a.tenant.tenant_id) || prevState === "frozen")) {
          await this.host.stopReader(uid, this.composePath(uid)).catch((e) => log(`reader stop ${a.tenant.tenant_id}: ${(e as Error).message}`));
        }
        // A clean stop uploaded what pgai-mon held: the store is complete up to now (data_through of a
        // frozen tenant; its health is gone once stopped, so the last upload seen running is older).
        // Not for a tenant already stopped (suspended → frozen): its data ends where it stopped.
        if (wasRunning && stoppedAfterUpload(await this.host.ps(uid, this.composePath(uid)))) {
          this.lastUpload.set(a.tenant.tenant_id, new Date().toISOString());
        }
        const j = this.journal.entries.get(a.tenant.tenant_id)!;
        j.applied_state = a.to;
        j.applied_generation = a.tenant.generation;
        log(`stopped ${a.tenant.tenant_id} (${a.to})`);
        return;
      }
      case "delete":
        return this.deleteTenant(a.tenant_id);
      case "refresh_box_token":
        // a frozen tenant on a replaced machine: the rebuilt journal knows it, its files are gone
        if (a.tenant.state === "frozen" && !fs.existsSync(this.composePath(UID_BASE + a.tenant.uid_number))) return this.prepareFrozen(a.tenant);
        return this.refreshBoxToken(a.tenant);
      case "orphan":
        log(`orphan ${a.tenant_id}: not in the desired set; reported, not removed`);
        return;
    }
  }

  private credSource(t: DesiredTenant, uid: number, token: string, secrets: { rds_role_arn?: string | null; rds_external_id?: string | null }) {
    return {
      tenantId: t.tenant_id,
      token,
      s3: this.s3Session(t),
      rds: t.rds && secrets.rds_role_arn && secrets.rds_external_id ? this.rdsSession(t, secrets.rds_role_arn, secrets.rds_external_id) : undefined,
      // only from the tenant's own network (its subnet is known once compose has created it)
      allowFrom: async (ip: string) => ipv4In(ip, await this.host.subnets(uid)),
    };
  }

  /** Registers the credentials of the tenants this run did not start (their token file is on disk). */
  private async registerRunningCreds(): Promise<void> {
    for (const t of this.desired?.tenants ?? []) {
      const j = this.journal.entries.get(t.tenant_id);
      if (!j || (j.applied_state !== "active" && j.applied_state !== "frozen") || this.creds.has(t.tenant_id)) continue;
      const holder = uidHeldBy(this.journal.entries, t.tenant_id, t.uid_number);
      if (holder) {
        log(`credentials of ${t.tenant_id} not registered: uid ${UID_BASE + t.uid_number} still belongs to ${holder}`);
        continue;
      }
      const uid = UID_BASE + t.uid_number;
      const file = `${configDir(this.cfg.host, uid)}/creds.token`;
      if (!fs.existsSync(file)) continue;
      try {
        const secrets = t.rds ? await this.channel.secrets(t.tenant_id) : {};
        this.creds.set(this.credSource(t, uid, fs.readFileSync(file, "utf8").trim(), secrets));
        log(`credentials of ${t.tenant_id} registered again`);
      } catch (e) {
        // one tenant's failure must not leave the rest unregistered; retried next minute (REV !626 r2)
        log(`credentials of ${t.tenant_id} not registered yet: ${(e as Error).message}`);
      }
    }
  }

  private s3Session(t: DesiredTenant): () => Promise<AwsCreds> {
    return async () =>
      assumeRole(await baseCreds(), {
        endpoint: this.cfg.sts_endpoint,
        region: this.cfg.host.region,
        roleArn: this.cfg.tenant_role_arn,
        sessionName: `tenant-${t.tenant_id}`,
        policy: tenantS3Policy(this.cfg.host.bucket, `tenants/${t.tenant_id}`),
      });
  }

  private rdsSession(t: DesiredTenant, roleArn: string, externalId: string): () => Promise<AwsCreds> {
    return async () => {
      const collector = await assumeRole(await baseCreds(), {
        endpoint: this.cfg.sts_endpoint,
        region: this.cfg.host.region,
        roleArn: this.cfg.collector_role_arn,
        sessionName: `tenant-${t.tenant_id}`,
        policy: { Version: "2012-10-17", Statement: [{ Effect: "Allow", Action: "sts:AssumeRole", Resource: roleArn }] },
      });
      return assumeRole(collector, {
        endpoint: this.cfg.sts_endpoint,
        region: this.cfg.host.region,
        roleArn,
        externalId,
        sessionName: `pgai-${t.tenant_id}`.slice(0, 64),
      });
    };
  }

  /** Whether every active tenant runs the host's version (no rollout in progress). */
  private rolloutComplete(): boolean {
    const target = this.desired?.host.version;
    return !target || !this.journal.lastHealthyVersion || this.journal.lastHealthyVersion === target;
  }

  private async startTenant(t: DesiredTenant, takeover: boolean, versionOverride?: string): Promise<void> {
    const { uid, version, prev, boxTokenVersion } = await this.writeTenant(t, takeover, versionOverride);
    this.stoppedFrozen.delete(t.tenant_id);
    // an unfrozen tenant's reader answers to the same name as its writer: gone first
    if (this.readersUp.delete(t.tenant_id) || prev?.applied_state === "frozen") {
      await this.host.stopReader(uid, this.composePath(uid)).catch((e) => log(`reader stop ${t.tenant_id}: ${(e as Error).message}`));
    }
    await this.host.up(uid, this.composePath(uid));
    this.journal.entries.set(t.tenant_id, {
      tenant_id: t.tenant_id,
      uid_number: t.uid_number,
      applied_generation: t.generation,
      applied_state: "active",
      version,
      committed_version: prev?.committed_version ?? null,
      box_token_version: boxTokenVersion,
      // a restart keeps the report schedule; a new tenant waits for data
      started_at: prev?.started_at ?? new Date().toISOString(),
      last_report_at: prev?.last_report_at ?? null,
    });
    log(`started ${t.tenant_id} as uid ${uid} on ${version}${takeover ? " (takeover)" : ""}`);
  }

  /** A tenant frozen from the start (an archived run): its files only, serveFrozen starts the reader. */
  private async prepareFrozen(t: DesiredTenant): Promise<void> {
    const { uid, version, prev, boxTokenVersion } = await this.writeTenant(t, false);
    this.journal.entries.set(t.tenant_id, {
      tenant_id: t.tenant_id,
      uid_number: t.uid_number,
      applied_generation: t.generation,
      applied_state: "frozen",
      version,
      committed_version: prev?.committed_version ?? null,
      box_token_version: boxTokenVersion,
    });
    log(`prepared frozen ${t.tenant_id} as uid ${uid} on ${version}`);
  }

  /** The tenant's user, directories, config files and credentials; starts nothing. */
  private async writeTenant(t: DesiredTenant, takeover: boolean, versionOverride?: string) {
    const holder = uidHeldBy(this.journal.entries, t.tenant_id, t.uid_number);
    if (holder) throw new Error(`uid ${UID_BASE + t.uid_number} still belongs to ${holder} on this machine; not started (no data is shared between tenants)`);
    const uid = UID_BASE + t.uid_number;
    const h = this.cfg.host;
    const cdir = configDir(h, uid);
    const secrets = await this.channel.secrets(t.tenant_id);
    if (!secrets.box_token) throw new Error("the platform has no box token for this tenant yet");
    const prev = this.journal.entries.get(t.tenant_id);
    // during a rollout, only the rollout moves a tenant to the new version
    const version = versionOverride ?? versionFor(prev, this.desired!.host.version, this.journal.lastHealthyVersion, this.rolloutComplete());
    if (!version) throw new Error("the host has no target version");

    await this.host.ensureUser(uid);
    this.host.ensureDir(cdir, 0); // root-owned dir; files inside are the tenant's
    fs.chmodSync(cdir, 0o711);
    this.host.ensureDir(dataDir(h, uid), uid);
    // the credentials token survives restarts: a failed `up` (an image not published yet) leaves the
    // old containers running with the old file, and they must keep refreshing their sessions (REV !626)
    const credsPath = `${cdir}/creds.token`;
    const credsToken = fs.existsSync(credsPath) ? fs.readFileSync(credsPath, "utf8").trim() || token() : token();
    // Supabase Database Token Access (#1421): the tenant's relay secret survives restarts like the
    // credentials token (pgai-mon and instance-jobs must agree on it).
    const dbToken = secrets.supabase_db_token === true && !!secrets.instance_secret;
    const relayPath = `${cdir}/dbtoken-relay.secret`;
    const relaySecret = !dbToken ? null : fs.existsSync(relayPath) ? fs.readFileSync(relayPath, "utf8").trim() || token() : token();
    const spec = { tenantId: t.tenant_id, uid, version, retentionDays: t.retention_days, takeover, rds: t.rds, cluster: secrets.cluster, dbTokenSecret: relaySecret,
      supabaseHostMetricsRef: relaySecret && secrets.supabase_host_metrics ? secrets.supabase_project_ref ?? null : null };
    this.host.writeFile(`${cdir}/pgai-mon.yml`, pgaiMonConfig(h, spec), uid, 0o400);
    // used only while the tenant is frozen (its Console queries)
    this.host.writeFile(`${cdir}/reader.yml`, pgaiMonReaderConfig(h, spec), uid, 0o400);
    this.host.writeFile(`${cdir}/instances.yml`, instancesYaml(t.tenant_id, secrets.db_urls, secrets.cluster, dbToken ? DB_TOKEN_URL : null), uid, 0o400);
    if (relaySecret && (!fs.existsSync(relayPath) || fs.readFileSync(relayPath, "utf8").trim() !== relaySecret)) this.host.writeFile(relayPath, relaySecret, 0, 0o600);
    this.host.writeFile(`${cdir}/mon.token`, token(), uid, 0o400);
    if (!fs.existsSync(`${cdir}/mon-read.token`)) this.host.writeFile(`${cdir}/mon-read.token`, token(), uid, 0o400);
    if (!fs.existsSync(credsPath) || fs.readFileSync(credsPath, "utf8").trim() !== credsToken) this.host.writeFile(credsPath, credsToken, uid, 0o400);
    // in place when it exists: instance-jobs exits when its config file is replaced, and a failed
    // `up` (an image not published yet) would leave it down on the old containers (REV !626 r2)
    const pgwatchPath = `${cdir}/pgwatch-config`;
    const pgwatch = pgwatchConfig(h, t.tenant_id, secrets.box_token, secrets.project, dbToken ? secrets.instance_secret : null);
    if (!fs.existsSync(pgwatchPath)) this.host.writeFile(pgwatchPath, pgwatch, uid, 0o400);
    else if (fs.readFileSync(pgwatchPath, "utf8") !== pgwatch) this.host.rewriteInPlace(pgwatchPath, pgwatch);
    this.host.writeFile(this.composePath(uid), composeFile(h, spec), 0, 0o600);
    this.creds.set(this.credSource(t, uid, credsToken, secrets));
    return { uid, version, prev, boxTokenVersion: secrets.box_token_version };
  }

  private async refreshBoxToken(t: DesiredTenant): Promise<void> {
    const holder = uidHeldBy(this.journal.entries, t.tenant_id, t.uid_number);
    if (holder) throw new Error(`uid ${UID_BASE + t.uid_number} still belongs to ${holder} on this machine; box token not refreshed`);
    const uid = UID_BASE + t.uid_number;
    const secrets = await this.channel.secrets(t.tenant_id);
    if (!secrets.box_token) return;
    // in place: the running instance-jobs re-reads it on its next poll, no restart
    this.host.rewriteInPlace(`${configDir(this.cfg.host, uid)}/pgwatch-config`, pgwatchConfig(this.cfg.host, t.tenant_id, secrets.box_token, secrets.project, secrets.supabase_db_token === true ? secrets.instance_secret : null));
    this.journal.entries.get(t.tenant_id)!.box_token_version = secrets.box_token_version;
    log(`box token of ${t.tenant_id} refreshed to v${secrets.box_token_version}`);
  }

  private async deleteTenant(tenantId: string): Promise<void> {
    this.readersUp.delete(tenantId); // or a failed delete would bring its reader back
    const j = this.journal.entries.get(tenantId)!;
    const uid = UID_BASE + j.uid_number;
    await this.host.down(uid, this.composePath(uid));
    const t = this.desired!.tenants.find((x) => x.tenant_id === tenantId)!;
    const n = await s3DeletePrefix(await this.s3Session(t)(), {
      bucket: this.cfg.host.bucket,
      prefix: `tenants/${tenantId}`,
      region: this.cfg.host.region,
      endpoint: this.cfg.host.s3Endpoint,
    });
    fs.rmSync(dataDir(this.cfg.host, uid), { recursive: true, force: true });
    fs.rmSync(configDir(this.cfg.host, uid), { recursive: true, force: true });
    await this.host.removeUser(uid);
    this.creds.remove(tenantId);
    j.applied_state = "deleted";
    log(`deleted ${tenantId}: containers, ${n} S3 objects, files, user`);
  }

  /** pgai-mon's /health, read from the host over the tenant's network with its read token. */
  private async health(uid: number): Promise<Record<string, unknown> | null> {
    const ip = await this.host.ip(uid, "pgai-mon");
    if (!ip) return null;
    try {
      const tok = fs.readFileSync(`${configDir(this.cfg.host, uid)}/mon-read.token`, "utf8").trim();
      const r = await fetch(`http://${ip}:8765/health`, { headers: { authorization: `Bearer ${tok}` }, signal: AbortSignal.timeout(5000) });
      return r.ok ? ((await r.json()) as Record<string, unknown>) : null;
    } catch {
      return null;
    }
  }

  async report(): Promise<void> {
    const tenants = [];
    for (const [id, j] of this.journal.entries) {
      const uid = UID_BASE + j.uid_number;
      const s = j.applied_state === "deleted" ? { running: false, fenced: false } : await this.writerState(id, j);
      const hl = s.running ? await this.health(uid) : null;
      const lastCollect = lastCollectMs(hl);
      const commitAge = lastCommitAgeS(hl);
      if (commitAge !== null) this.lastUpload.set(id, new Date(Date.now() - commitAge * 1000).toISOString());
      const d = j.applied_state === "active" && s.running ? degradedOf(hl, Date.now(), j.started_at) : { degraded: false, cause: null };
      tenants.push({
        tenant_id: id,
        generation: j.applied_generation,
        version: j.version,
        applied_state: j.applied_state === "active" && !s.running ? "starting" : j.applied_state,
        fenced: s.fenced,
        degraded: d.degraded,
        ...(d.cause ? { degraded_cause: d.cause } : {}),
        last_collect_at: lastCollect ? new Date(lastCollect).toISOString() : null,
        last_upload_at: this.lastUpload.get(id) ?? null,
        data_through: this.lastUpload.get(id) ?? null,
        box_token_version: j.box_token_version,
      });
    }
    await this.channel.report({
      host: {
        tm_version: process.env.npm_package_version ?? "dev",
        vcpus: (await import("node:os")).cpus().length,
        last_healthy_version: this.journal.lastHealthyVersion,
        rollout: this.rolloutFailed && this.desired && this.rolloutFailed === rolloutKey(this.desired.host)
          ? { target: this.desired.host.version, state: "stopped" }
          : this.rollout ? { target: this.rollout.target, state: "running", batch: this.rollout.idx, batches: this.rollout.batches.length } : null,
      },
      tenants,
      orphans: [...this.orphans],
    });
  }
}
