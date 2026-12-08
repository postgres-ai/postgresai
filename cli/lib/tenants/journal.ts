/**
 * Shared machine tenant manager (#1378): the journal of tenants this manager created.
 * Lives on the root disk (survives a stop that wipes the NVMe). Written atomically
 * (tmp + fsync + rename), 0600. The manager never touches a tenant that is not here.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import type { DesiredSet, JournalEntry } from "./plan";

export interface JournalFile {
  instance_id: string | null; // the EC2 instance (or hostname) that wrote it
  entries: JournalEntry[];
  last_healthy_version: string | null;
}

export class Journal {
  entries = new Map<string, JournalEntry>();
  instanceId: string | null = null;
  lastHealthyVersion: string | null = null;

  constructor(private file: string) {}

  load(): void {
    if (!fs.existsSync(this.file)) return;
    const j = JSON.parse(fs.readFileSync(this.file, "utf8")) as JournalFile;
    this.instanceId = j.instance_id;
    this.lastHealthyVersion = j.last_healthy_version;
    this.entries = new Map(j.entries.map((e) => [e.tenant_id, e]));
  }

  save(): void {
    fs.mkdirSync(path.dirname(this.file), { recursive: true, mode: 0o700 });
    const tmp = `${this.file}.tmp-${process.pid}`;
    const body: JournalFile = {
      instance_id: this.instanceId,
      entries: [...this.entries.values()].sort((a, b) => a.uid_number - b.uid_number),
      last_healthy_version: this.lastHealthyVersion,
    };
    const fd = fs.openSync(tmp, "w", 0o600);
    try {
      fs.writeSync(fd, JSON.stringify(body, null, 2));
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    fs.renameSync(tmp, this.file);
  }

  /** --recover: rebuild from the desired set, every state, so later deletes/suspends are allowed. */
  rebuildFrom(desired: DesiredSet, instanceId: string): void {
    this.instanceId = instanceId;
    // the lost machine ran the host's version: a recovery is not a rollout (found by story S5: a
    // rebuilt journal with no versions started a canary rollout that held the other tenants back)
    if (!this.lastHealthyVersion && desired.host.version) this.lastHealthyVersion = desired.host.version;
    for (const t of desired.tenants) {
      if (this.entries.has(t.tenant_id)) continue;
      this.entries.set(t.tenant_id, {
        tenant_id: t.tenant_id,
        uid_number: t.uid_number,
        applied_generation: -1, // forces a (re)start or stop on the next plan
        applied_state: t.state === "deleting" ? "active" : t.state,
        version: desired.host.version,
        committed_version: null,
        box_token_version: 0,
      });
    }
  }
}
