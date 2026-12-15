import { describe, expect, test } from "bun:test";
import {
  compactGraceSeconds,
  type DesiredSet,
  type DesiredTenant,
  type JournalEntry,
  MAX_DELETES_PER_SYNC,
  plan,
  reportSlotSeconds,
  rolloutBatches,
  type RunningTenant,
  versionFor,
  rolloutKey,
  backToHealthy,
  withPendingTakeover,
  uidHeldBy,
} from "../lib/tenants/plan";

const t = (id: string, over: Partial<DesiredTenant> = {}): DesiredTenant => ({
  tenant_id: id,
  uid_number: Number(id.replace(/\D/g, "")) || 1,
  state: "active",
  generation: 1,
  retention_days: 14,
  rds: null,
  extra_ports: [],
  box_token_version: 1,
  ...over,
});
const set = (tenants: DesiredTenant[], host: Partial<DesiredSet["host"]> = {}): DesiredSet => ({
  host: { id: 1, version: "4.0.0-rc.3", rollout: "run", rollout_id: 1, host_credential_version: 1, ...host },
  tenants,
  set_generation: 7,
});
const j = (id: string, over: Partial<JournalEntry> = {}): [string, JournalEntry] => [
  id,
  {
    tenant_id: id,
    uid_number: Number(id.replace(/\D/g, "")) || 1,
    applied_generation: 1,
    applied_state: "active",
    version: "4.0.0-rc.3",
    committed_version: "4.0.0-rc.3",
    box_token_version: 1,
    ...over,
  },
];
const r = (id: string, over: Partial<RunningTenant> = {}): [string, RunningTenant] => [
  id,
  { tenant_id: id, running: true, fenced: false, ...over },
];

describe("tenant reconcile plan", () => {
  test("creates new active tenants, leaves a steady one alone", () => {
    const a = plan(set([t("t1"), t("t2")]), new Map([j("t1")]), new Map([r("t1")]));
    expect(a).toEqual([{ kind: "create", tenant: t("t2") }]);
  });

  test("a new generation restarts; a stopped active tenant starts", () => {
    const a = plan(
      set([t("t1", { generation: 2 }), t("t2")]),
      new Map([j("t1"), j("t2")]),
      new Map([r("t1"), r("t2", { running: false })]),
    );
    expect(a.map((x) => x.kind).sort()).toEqual(["restart", "start"]);
  });

  test("suspended and frozen stop; never deleted", () => {
    const a = plan(
      set([t("t1", { state: "suspended" }), t("t2", { state: "frozen" })]),
      new Map([j("t1"), j("t2")]),
      new Map([r("t1"), r("t2")]),
    );
    expect(a).toEqual([
      { kind: "stop", tenant: t("t1", { state: "suspended" }), to: "suspended" },
      { kind: "stop", tenant: t("t2", { state: "frozen" }), to: "frozen" },
    ]);
  });

  test("a tenant frozen from the start is prepared once; a suspended one we never created is not touched", () => {
    const frozen = t("t1", { state: "frozen" });
    expect(plan(set([frozen, t("t2", { state: "suspended" })]), new Map(), new Map())).toEqual([{ kind: "prepare", tenant: frozen }]);
    expect(plan(set([frozen]), new Map([j("t1", { applied_state: "frozen" })]), new Map([r("t1", { running: false })]))).toEqual([]);
  });

  test("an archived run deleted before we saw it is prepared, then deleted; any other unknown one is not touched", () => {
    const run = t("t1", { state: "deleting", archived: true });
    expect(plan(set([run, t("t2", { state: "deleting" })]), new Map(), new Map())).toEqual([{ kind: "prepare", tenant: run }]);
    expect(plan(set([run]), new Map([j("t1", { applied_state: "frozen" })]), new Map())).toEqual([{ kind: "delete", tenant_id: "t1" }]);
  });

  test("a frozen tenant gets a rotated box token", () => {
    const frozen = t("t1", { state: "frozen", box_token_version: 2 });
    const down = new Map([r("t1", { running: false })]);
    expect(plan(set([frozen]), new Map([j("t1", { applied_state: "frozen" })]), down)).toEqual([{ kind: "refresh_box_token", tenant: frozen }]);
    expect(plan(set([frozen]), new Map([j("t1", { applied_state: "frozen", box_token_version: 2 })]), down)).toEqual([]);
    // also when its writer was fenced; an active fenced tenant is left alone
    const fenced = new Map([r("t1", { running: false, fenced: true })]);
    expect(plan(set([frozen]), new Map([j("t1", { applied_state: "frozen" })]), fenced)).toEqual([{ kind: "refresh_box_token", tenant: frozen }]);
    expect(plan(set([t("t1", { box_token_version: 2 })]), new Map([j("t1")]), fenced)).toEqual([]);
  });

  test("an empty set removes nothing; the missing tenants are orphans", () => {
    const a = plan(set([]), new Map([j("t1"), j("t2")]), new Map([r("t1"), r("t2")]));
    expect(a).toEqual([
      { kind: "orphan", tenant_id: "t1" },
      { kind: "orphan", tenant_id: "t2" },
    ]);
  });

  test("deletes only tenants marked deleting, at most the cap per sync", () => {
    const n = MAX_DELETES_PER_SYNC + 3;
    const ids = Array.from({ length: n }, (_, i) => `t${i + 1}`);
    const a = plan(
      set(ids.map((id) => t(id, { state: "deleting" }))),
      new Map(ids.map((id) => j(id))),
      new Map(ids.map((id) => r(id))),
    );
    expect(a.filter((x) => x.kind === "delete")).toHaveLength(MAX_DELETES_PER_SYNC);
  });

  test("never touches a tenant it did not create", () => {
    const a = plan(set([t("t9", { state: "deleting" }), t("t8", { state: "suspended" })]), new Map(), new Map([r("t9")]));
    expect(a).toEqual([]);
  });

  test("a fenced tenant is not restarted", () => {
    const a = plan(set([t("t1")]), new Map([j("t1")]), new Map([r("t1", { running: false, fenced: true })]));
    expect(a).toEqual([]);
  });

  test("takeover only when asked (recovery or a wiped NVMe)", () => {
    const desired = set([t("t1")]);
    const jr = new Map([j("t1")]);
    const rn = new Map([r("t1", { running: false })]);
    expect(plan(desired, jr, rn)).toEqual([{ kind: "start", tenant: t("t1"), takeover: false }]);
    expect(plan(desired, jr, rn, { takeover: true })).toEqual([{ kind: "start", tenant: t("t1"), takeover: true }]);
  });

  test("a new box token version is fetched without a restart", () => {
    const a = plan(set([t("t1", { box_token_version: 2 })]), new Map([j("t1")]), new Map([r("t1")]));
    expect(a).toEqual([{ kind: "refresh_box_token", tenant: t("t1", { box_token_version: 2 }) }]);
  });
});

describe("rollout", () => {
  test("canary first, then batches of 10; only active tenants behind the target", () => {
    const ids = Array.from({ length: 23 }, (_, i) => `t${i + 1}`);
    const desired = set(ids.map((id) => t(id)), { version: "4.0.0-rc.4" });
    const jr = new Map(ids.map((id) => j(id, { version: id === "t5" ? "4.0.0-rc.4" : "4.0.0-rc.3" })));
    const b = rolloutBatches(desired, jr);
    expect(b[0]).toEqual(["t1"]);
    expect(b.flat()).toHaveLength(22);
    expect(b.slice(1).every((x) => x.length <= 10)).toBe(true);
    expect(b.flat()).not.toContain("t5");
  });

  test("paused or aborted: no batches", () => {
    const desired = set([t("t1")], { version: "4.0.0-rc.4", rollout: "pause" });
    expect(rolloutBatches(desired, new Map([j("t1")]))).toEqual([]);
  });

  test("a tenant that committed on a version stays on it", () => {
    expect(versionFor(j("t1", { committed_version: "4.0.0-rc.4" })[1], "4.0.0-rc.3", "4.0.0-rc.3", false)).toBe("4.0.0-rc.4");
    expect(versionFor(undefined, "4.0.0-rc.4", "4.0.0-rc.3", false)).toBe("4.0.0-rc.3");
    expect(versionFor(undefined, "4.0.0-rc.4", "4.0.0-rc.3", true)).toBe("4.0.0-rc.4");
  });
});

describe("per-tenant offsets", () => {
  test("compaction grace is stable, in 300..10800 s, and spread", () => {
    const v = Array.from({ length: 100 }, (_, i) => compactGraceSeconds(`tenant-${i}`));
    expect(v.every((x) => x >= 300 && x <= 10800)).toBe(true);
    expect(compactGraceSeconds("tenant-1")).toBe(compactGraceSeconds("tenant-1"));
    expect(new Set(v).size).toBeGreaterThan(95);
  });

  test("report slots are spread over the day", () => {
    const v = Array.from({ length: 100 }, (_, i) => reportSlotSeconds(`tenant-${i}`));
    expect(v.every((x) => x >= 0 && x < 86400)).toBe(true);
    const hours = new Set(v.map((x) => Math.floor(x / 3600)));
    expect(hours.size).toBeGreaterThan(15);
  });
});

describe("rollout stop, resume and abort (found by story S3)", () => {
  test("a rollout is one version under one staff run: a new run is a new rollout", () => {
    expect(rolloutKey({ version: "4.1.0", rollout_id: 3 })).toBe("4.1.0#3");
    expect(rolloutKey({ version: "4.1.0", rollout_id: 4 })).not.toBe(rolloutKey({ version: "4.1.0", rollout_id: 3 }));
  });

  test("back to healthy: the active tenants on the target version, none when there is no older healthy one", () => {
    const e = new Map([
      ["a", { version: "4.1.0", applied_state: "active" }],
      ["b", { version: "4.0.0", applied_state: "active" }],
      ["c", { version: "4.1.0", applied_state: "frozen" }],
    ]);
    expect(backToHealthy(e, "4.1.0", "4.0.0")).toEqual(["a"]);
    expect(backToHealthy(e, "4.1.0", "4.1.0")).toEqual([]);
    expect(backToHealthy(e, "4.1.0", null)).toEqual([]);
  });
});

describe("recovery on a replacement machine (found by story S5)", () => {
  test("the one-shot marker lives next to the journal, where shared_host.yml -e shared_host_recover=true writes it", async () => {
    const { recoverMarkerPath } = await import("../lib/tenants/manager");
    expect(recoverMarkerPath("/var/lib/pgai/journal.json")).toBe("/var/lib/pgai/recover-once");
  });
});

describe("a takeover stays owed until the start succeeds (found by story S5)", () => {
  test("a retried start of a tenant still owed a takeover gets it; others do not", () => {
    const start = { kind: "start" as const, tenant: t("a"), takeover: false };
    expect(withPendingTakeover(start, new Set(["a"]))).toEqual({ ...start, takeover: true });
    expect(withPendingTakeover(start, new Set(["b"]))).toEqual(start);
    const stop = { kind: "stop" as const, tenant: t("a"), to: "frozen" as const };
    expect(withPendingTakeover(stop, new Set(["a"]))).toEqual(stop);
  });
});

describe("suspended <-> frozen with nothing running (REV !626)", () => {
  test("the journal follows: a stop to the new state, none when it already matches", () => {
    const a = plan(set([t("t1", { state: "frozen" })]), new Map([j("t1", { applied_state: "suspended" })]), new Map([r("t1", { running: false })]));
    expect(a).toEqual([{ kind: "stop", tenant: t("t1", { state: "frozen" }), to: "frozen" }]);
    expect(plan(set([t("t1", { state: "frozen" })]), new Map([j("t1", { applied_state: "frozen" })]), new Map([r("t1", { running: false })]))).toEqual([]);
  });
});

describe("a recovery is not a rollout (found by story S5)", () => {
  test("a journal rebuilt from the desired set has the host's version: no rollout batches", async () => {
    const { Journal } = await import("../lib/tenants/journal");
    const os = await import("node:os");
    const path = await import("node:path");
    const jr = new Journal(path.join(os.tmpdir(), `pgai-journal-${process.pid}-${Date.now()}.json`));
    const d = set([t("t1"), t("t2")]);
    jr.rebuildFrom(d, "i-new");
    expect(jr.lastHealthyVersion).toBe("4.0.0-rc.3");
    expect(rolloutBatches(d, jr.entries)).toEqual([]);
  });
});

describe("one uid, one tenant (found by story C2)", () => {
  test("a uid still held by another, not deleted, tenant is refused; a deleted one's is free", () => {
    const e = new Map([j("old", { uid_number: 1 }), j("gone", { uid_number: 2, applied_state: "deleted" as never })]);
    expect(uidHeldBy(e, "new", 1)).toBe("old");
    expect(uidHeldBy(e, "new", 2)).toBeNull();
    expect(uidHeldBy(e, "old", 1)).toBeNull();
  });
});
