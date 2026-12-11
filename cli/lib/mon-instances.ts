/**
 * The org's monitoring instances in PostgresAI Cloud: list, follow, delete and set vCPUs. One
 * implementation for `pgai mon instances ...` and the MCP tools that do the same
 * (postgresai#597), so both return the same JSON. Printing, prompts and exit codes stay with the
 * caller.
 */

import { words } from "./agent-words";
import {
  clickhouseKeyHeld,
  connectStatus,
  disconnectBilling,
  disconnecting,
  errorText,
  httpStatus,
  listedDatabase,
  overPrivateLink,
  privateLinkFailure,
  privateLinkOf,
  stackTeardown,
  stateOf,
  verifiedWords,
  type ConnectResult,
  type Database,
  type Provider,
  type platformDeps,
} from "./connect";
import { monitoringStatus, pickInstance } from "./deploy-surface";

/** What these need from the platform (lib/connect platformDeps). */
export type InstancesApi = Pick<ReturnType<typeof platformDeps>, "list" | "links" | "disconnect" | "setVcpus" | "rdsStatus">;

/** The org's monitoring instances with their console links (Database health, Grafana sign-in), and a PrivateLink box's route. */
export async function listInstances(api: InstancesApi) {
  return Promise.all((await api.list()).map(async (d) => {
    const [linked, pl] = await Promise.all([api.links(d), privateLinkOf(d, api.rdsStatus)]);
    // The platform's privatelink (platform-all#1058) is said in words, and only for a PrivateLink box.
    const { privatelink: _route, ...row } = listedDatabase(linked);
    return pl ? { ...row, privatelink: { region: pl.region, vpce_service_name: pl.vpce_service_name, verified: verifiedWords(pl.verified_status) } } : row;
  }));
}

/**
 * One instance by id or name. `live`: only one not being deleted is found by its name, and one
 * that is (found by its id) is refused with why: there is nothing to do to it.
 */
export async function findInstance(api: InstancesApi, ref: string, o: { live?: boolean; agent?: boolean } = {}): Promise<Database> {
  if (!ref.trim()) throw new Error(`${o.agent ? "id_or_name" : "The instance id or name"} must not be empty`);
  const rows = await api.list();
  const row = pickInstance(rows, ref, (d) => d.id, (d) => d.name, words(o.agent).list, o.live ? (d) => !disconnecting(d.status) : undefined);
  if (o.live && disconnecting(row.status)) {
    throw new Error(`${row.name} ${row.status === "deleted" ? "was deleted" : "is being deleted"}: nothing to delete`);
  }
  return row;
}

/**
 * Follows an instance while it is in progress, until `deadline` (ms since the epoch). Each sleep
 * ends at the deadline at the latest, so a caller with a time budget (an MCP tool call) gets its
 * answer in time. `onState`: each new platform state, for a person watching.
 */
export async function waitForInstance(api: InstancesApi, row: Database, o: {
  deadline: number; pollMs: number; onState?: (status: string | null) => void; now?: () => number; sleep?: (ms: number) => Promise<void>;
}): Promise<Database> {
  const now = o.now ?? Date.now;
  const sleep = o.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
  let shown: string | null | undefined;
  while (stateOf(row.status) === "in_progress" && now() < o.deadline) {
    if (row.status !== shown) o.onState?.(row.status);
    shown = row.status;
    await sleep(Math.max(0, Math.min(o.pollMs, o.deadline - now())));
    row = (await api.list()).find((d) => d.id === row.id) ?? { ...row, status: "deleted" };
  }
  return row;
}

/** An instance as a deploy result: its status, links and next action (a PrivateLink box says why it is not ready first). */
export async function instanceResult(api: InstancesApi, row: Database, agent = false): Promise<ConnectResult> {
  const pl = await privateLinkOf(row, api.rdsStatus);
  const status = connectStatus(await api.links(row), undefined, false, agent);
  return pl ? overPrivateLink(status, privateLinkFailure(pl)) : status;
}

/** The confirmation a delete waits for, when it was not given. */
export function deleteNotConfirmed(row: Database, agent = false): ConnectResult {
  return {
    status: "action_required", provider: row.provider as Provider, name: row.name, id: row.id,
    next: agent
      ? `Ask the user to confirm that monitoring of ${row.name} stops and the monitoring instance is deleted, then call delete_monitoring_instance with id_or_name ${JSON.stringify(row.id)} and yes: true`
      : `pgai mon instances delete ${row.id} --yes`,
  };
}

/** Stops monitoring an instance (confirmed by the caller) and deletes its box. */
export async function deleteInstance(api: InstancesApi, row: Database, agent = false): Promise<ConnectResult> {
  // Read before the delete: the route goes with the box (postgresai#454).
  const pl = await privateLinkOf(row, api.rdsStatus);
  const billing = disconnectBilling(await api.disconnect(row.id));
  const next = pl ? stackTeardown(pl, row.id, agent)
    : clickhouseKeyHeld(row) ? (agent ? "Ask the user to delete the ClickHouse Cloud API key they gave PostgresAI" : "Delete the ClickHouse Cloud API key you gave us")
    // The platform drops a deleted instance from the list: then status answers "No instance".
    : agent ? `Before deploying this database again, call ${words(true).watch(row.id)} until it says deleted or that there is no such instance` : "none";
  return { status: "deleting", provider: row.provider as Provider, name: row.name, id: row.id, ...(billing ? { billing } : {}), next } as ConnectResult;
}

export type SetVcpusResult =
  | { status: "action_required"; name?: string; id?: string; next: string }
  | { status: ReturnType<typeof monitoringStatus>; name: string; id: string; vcpus: number; previous_vcpus: number | null; changed: boolean; next: string };

/** Sets an instance's vCPUs (AAS needs them). A refusal the user can act on is action_required; others throw. */
export async function setInstanceVcpus(api: InstancesApi, ref: string, vcpus: number, agent = false): Promise<SetVcpusResult> {
  let rows: Database[];
  try {
    rows = await api.list();
  } catch (err) {
    // An organization (box) key: the platform says why, and which key to use.
    if (httpStatus(err) === 403) return { status: "action_required", next: errorText(err) };
    throw err;
  }
  if (!ref.trim()) throw new Error(`${agent ? "id_or_name" : "The instance id or name"} must not be empty`);
  // A gone instance is found by its id (and refused here), never by its name.
  const row = pickInstance(rows, ref, (d) => d.id, (d) => d.name, words(agent).list, (d) => !disconnecting(d.status));
  if (disconnecting(row.status)) {
    throw new Error(`${row.name} ${row.status === "deleted" ? "was deleted" : "is being deleted"}: nothing to change`);
  }
  let r: { vcpus: number; previous_vcpus: number | null; changed: boolean; aas_status?: string };
  try {
    r = await api.setVcpus(row.id, vcpus);
  } catch (err) {
    if (httpStatus(err) === 403) {
      return { status: "action_required", name: row.name, id: row.id,
        next: `Only an organization admin can change a monitoring instance: ask an admin to ${agent ? "do it" : "run it"}, or use an admin's API key.` };
    }
    if (httpStatus(err) === 404 && /cloud_monitoring_set_vcpus/.test(errorText(err))) {
      throw new Error(`This platform cannot set vCPUs yet: set them in the console, or redeploy with ${words(agent).flag("vcpus")}`);
    }
    throw err;
  }
  const next = !r.changed
    ? `${row.name} already has ${vcpus} vCPUs: nothing changed`
    : r.aas_status === "no_labels"
      ? "AAS (database load) is collected once the monitoring box has registered"
      : "AAS (database load) is collected from the next minute; Database health fills in as data arrives";
  return { status: monitoringStatus(row.status), name: row.name, id: row.id, vcpus: r.vcpus, previous_vcpus: r.previous_vcpus, changed: r.changed, next };
}
