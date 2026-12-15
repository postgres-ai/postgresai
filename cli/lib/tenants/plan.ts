/**
 * Shared machine tenant manager (#1378): the reconcile planner.
 *
 * Pure: given the platform's desired set, the manager's journal (what it created)
 * and what is running, it returns the actions to take. Every safety rule of the
 * design lives here so it can be tested without Docker:
 *
 * - a failed or missing sync answer changes nothing (the caller does not call plan);
 * - a valid answer with zero entries still updates per-set fields but removes nothing
 *   on its own;
 * - only tenants marked `suspended` / `frozen` are stopped, only `deleting` ones are
 *   deleted, at most MAX_DELETES_PER_SYNC per call;
 * - a local tenant missing from the set is reported as an orphan, never removed;
 * - a tenant the journal does not know is never touched (it was not created by us), except
 *   a frozen one: its reader is prepared, nothing is started (an archived run is frozen
 *   from the start, platform-all#1468), and an archived run that is already being deleted:
 *   its files in the store are removed;
 * - a fenced tenant (its pgai-mon exited 4) is never restarted automatically.
 */

export type DesiredState = "active" | "suspended" | "frozen" | "deleting";

export interface DesiredTenant {
  tenant_id: string;
  uid_number: number;
  state: DesiredState;
  generation: number;
  retention_days: number;
  rds: { region: string; instance_id: string } | null;
  extra_ports: number[];
  box_token_version: number;
  /** An archived run (platform-all#1468): its data is in the store without this host having written it. */
  archived?: boolean;
}

export interface DesiredSet {
  host: {
    id: number;
    version: string | null;
    rollout: "run" | "pause" | "abort";
    rollout_id: number;
    host_credential_version: number;
  };
  tenants: DesiredTenant[];
  set_generation: number;
}

/** What the manager knows about a tenant it created (persisted on the root disk). */
export interface JournalEntry {
  tenant_id: string;
  uid_number: number;
  applied_generation: number;
  applied_state: DesiredState | "deleted";
  version: string | null;
  committed_version: string | null;
  box_token_version: number;
  /** The last checkup report run (ISO), and when the tenant started running here. */
  last_report_at?: string | null;
  started_at?: string | null;
}

/** What is running now, per tenant (from Docker). */
export interface RunningTenant {
  tenant_id: string;
  running: boolean;
  fenced: boolean;
}

export type Action =
  | { kind: "create"; tenant: DesiredTenant }
  | { kind: "prepare"; tenant: DesiredTenant }
  | { kind: "start"; tenant: DesiredTenant; takeover: boolean }
  | { kind: "restart"; tenant: DesiredTenant }
  | { kind: "stop"; tenant: DesiredTenant; to: "suspended" | "frozen" }
  | { kind: "delete"; tenant_id: string }
  | { kind: "refresh_box_token"; tenant: DesiredTenant }
  | { kind: "orphan"; tenant_id: string };

export const MAX_DELETES_PER_SYNC = 5;

export interface PlanOptions {
  /** Recovery start, or the NVMe was wiped on this same instance: start active tenants with takeover once. */
  takeover: boolean;
}

export function plan(
  desired: DesiredSet,
  journal: Map<string, JournalEntry>,
  running: Map<string, RunningTenant>,
  opts: PlanOptions = { takeover: false },
): Action[] {
  const actions: Action[] = [];
  const wanted = new Map(desired.tenants.map((t) => [t.tenant_id, t]));
  let deletes = 0;

  for (const t of desired.tenants) {
    const j = journal.get(t.tenant_id);
    const r = running.get(t.tenant_id);

    if (t.state === "deleting") {
      // only what we created; the delete cap bounds the damage of a bad set
      if (j && j.applied_state !== "deleted" && deletes < MAX_DELETES_PER_SYNC) {
        actions.push({ kind: "delete", tenant_id: t.tenant_id });
        deletes++;
      } else if (!j && t.archived) {
        // deleted before this host ever saw it: prepared now, so that the next pass deletes its files
        actions.push({ kind: "prepare", tenant: t });
      }
      continue;
    }

    if (!j) {
      if (t.state === "active") actions.push({ kind: "create", tenant: t });
      else if (t.state === "frozen") actions.push({ kind: "prepare", tenant: t });
      // a suspended tenant we never created has nothing to stop
      continue;
    }

    if (r?.fenced) {
      // another writer took the lease: never fight it automatically. A frozen tenant's reader
      // writes nothing, and its job runner still needs the rotated token.
      if (t.state === "frozen" && j.applied_state === "frozen" && t.box_token_version !== j.box_token_version) {
        actions.push({ kind: "refresh_box_token", tenant: t });
      }
      continue;
    }

    if (t.state === "suspended" || t.state === "frozen") {
      // also suspended <-> frozen with nothing running: the journal must follow (a frozen tenant's
      // reader is served from it) (REV !626)
      if (r?.running || j.applied_state !== t.state) {
        actions.push({ kind: "stop", tenant: t, to: t.state });
      } else if (t.state === "frozen" && t.box_token_version !== j.box_token_version) {
        // its job runner, started on demand, polls with this token
        actions.push({ kind: "refresh_box_token", tenant: t });
      }
      continue;
    }

    // active
    if (!r?.running) {
      actions.push({ kind: "start", tenant: t, takeover: opts.takeover });
    } else if (t.generation !== j.applied_generation) {
      actions.push({ kind: "restart", tenant: t });
    }
    if (t.box_token_version !== j.box_token_version) {
      actions.push({ kind: "refresh_box_token", tenant: t });
    }
  }

  // local tenants the set no longer mentions: reported, never removed
  for (const [id, j] of journal) {
    if (!wanted.has(id) && j.applied_state !== "deleted") {
      actions.push({ kind: "orphan", tenant_id: id });
    }
  }

  return actions;
}

/** Tenants that need a rolling upgrade to the host's version, in order: canary first, then batches. */
export function rolloutBatches(
  desired: DesiredSet,
  journal: Map<string, JournalEntry>,
  batchSize = 10,
): string[][] {
  const target = desired.host.version;
  if (!target || desired.host.rollout !== "run") return [];
  const pending = desired.tenants
    .filter((t) => t.state === "active")
    .map((t) => journal.get(t.tenant_id))
    .filter((j): j is JournalEntry => !!j && j.applied_state === "active" && j.version !== target)
    .sort((a, b) => a.uid_number - b.uid_number)
    .map((j) => j.tenant_id);
  if (pending.length === 0) return [];
  const [canary, ...rest] = pending;
  const batches: string[][] = [[canary]];
  for (let i = 0; i < rest.length; i += batchSize) batches.push(rest.slice(i, i + batchSize));
  return batches;
}

/**
 * The version a tenant must run now. A tenant that has committed data on a version always
 * stays on it (the old version may not read what the new one wrote); otherwise, during an
 * incomplete rollout, the last version recorded healthy; else the host's target.
 */
export function versionFor(
  j: JournalEntry | undefined,
  hostVersion: string | null,
  lastHealthy: string | null,
  rolloutComplete: boolean,
): string | null {
  if (j?.committed_version) return j.committed_version;
  if (!rolloutComplete && lastHealthy) return lastHealthy;
  return hostVersion;
}

/**
 * The deterministic per-tenant day-close compaction delay, 300..10800 s (00:05-03:00 UTC),
 * derived from the tenant id so it is stable across restarts and machines.
 */
export function compactGraceSeconds(tenantId: string): number {
  let h = 0x811c9dc5;
  for (const c of tenantId) {
    h ^= c.charCodeAt(0);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return 300 + (h % (10800 - 300 + 1));
}

/** The daily report slot (seconds after 00:00 UTC) of a tenant, spread over the day. */
export function reportSlotSeconds(tenantId: string): number {
  let h = 0xcbf29ce4;
  for (const c of `${tenantId}/report`) {
    h ^= c.charCodeAt(0);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h % 86400;
}

/**
 * A rollout is one staff 'run' of one version: a failed one is not retried until staff run it
 * again (a new rollout_id), even for the same version (platform-all#1378, story S3).
 */
export const rolloutKey = (host: { version: string | null; rollout_id: number }): string => `${host.version}#${host.rollout_id}`;

/** Tenants a stopped or aborted rollout moves back: on the target version, which is not the last healthy one. */
export function backToHealthy(entries: Map<string, { version?: string | null; applied_state?: string }>, target: string, lastHealthy: string | null): string[] {
  if (!lastHealthy || lastHealthy === target) return [];
  return [...entries.entries()].filter(([, j]) => j.version === target && j.applied_state === "active").map(([id]) => id);
}

/**
 * A takeover owed since a recovery or wiped-disk start stays owed until that tenant's start
 * succeeds: a start that failed on the first pass (an image pull, say) is retried with it,
 * or the tenant would stay fenced off its own store (found by story S5).
 */
export function withPendingTakeover(a: Action, pending: ReadonlySet<string>): Action {
  return a.kind === "start" && !a.takeover && pending.has(a.tenant.tenant_id) ? { ...a, takeover: true } : a;
}

/**
 * Another tenant on this machine that still holds this uid (not deleted: its containers, config and
 * local data are still there). Starting on it would hand that tenant's data to this one: found by
 * story C2 after a platform reset, when a new tenant got an orphan's uid and showed its clusters.
 */
export function uidHeldBy(entries: Map<string, { uid_number: number; applied_state?: string }>, tenantId: string, uidNumber: number): string | null {
  for (const [id, e] of entries) if (id !== tenantId && e.uid_number === uidNumber && e.applied_state !== "deleted") return id;
  return null;
}
