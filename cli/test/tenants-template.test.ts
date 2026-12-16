import { describe, expect, test } from "bun:test";
import * as yaml from "js-yaml";
import { composeFile, DB_TOKEN_URL, instancesYaml, pgaiMonConfig, pgaiMonReaderConfig, pgwatchConfig, type HostSettings } from "../lib/tenants/template";
import { renderSupabaseScrapeConfig } from "../lib/host-metrics";

const h: HostSettings = {
  registry: "postgresai",
  bucket: "bkt",
  region: "us-east-1",
  credsUrl: "http://169.254.170.2",
  apiBaseUrl: "https://postgres.ai/api/general",
  configRoot: "/var/lib/pgai-tenants/config",
  dataRoot: "/mnt/nvme/tenants",
};
const spec = { tenantId: "0193a0b1-aaaa-bbbb-cccc-000000000001", uid: 70001, version: "4.0.0-rc.3", retentionDays: 14, takeover: false, rds: null };

describe("tenant templates", () => {
  test("pgai-mon config: own S3 prefix, seed, per-tenant compaction, one query slot", () => {
    const c = yaml.load(pgaiMonConfig(h, spec)) as any;
    expect(c.store_dir).toBe(`s3://bkt/tenants/${spec.tenantId}`);
    expect(c.collector.schedule_seed).toBe(spec.tenantId);
    expect(c.store.compact_grace_s).toBeGreaterThanOrEqual(300);
    expect(c.store.s3.takeover).toBe(false);
    expect(c.http.max_concurrent).toBe(1);
    expect(c.scrape).toBeUndefined(); // no host exporters on a tenant network
  });

  test("compose: limits, no restart policy, files mounted one by one, min sslmode, own network", () => {
    const d = yaml.load(composeFile(h, spec)) as any;
    const m = d.services["pgai-mon"];
    expect(d.name).toBe("pgai-t70001");
    expect(d.networks.default.name).toBe("pgai-t70001");
    expect(m.user).toBe("70001:70001");
    expect(m.restart).toBe("no");
    expect(m.cpus).toBe(1);
    expect(m.mem_limit).toBe("512m");
    expect(m.stop_grace_period).toBe("60s");
    expect(m.cap_drop).toEqual(["ALL"]);
    expect(m.pids_limit).toBe(256);
    expect(d.services["instance-jobs"].pids_limit).toBe(256);
    expect(d.services["pgai-mon-reader"].pids_limit).toBe(256);
    expect(d.services["postgres-reports"].pids_limit).toBe(256);
    expect(m.environment.PGAI_MON_MIN_SSLMODE).toBe("require");
    expect(m.environment.AWS_CONTAINER_CREDENTIALS_FULL_URI).toBe("http://169.254.170.2/s3");
    expect(m.environment.AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE).toBe("/run/pgai/creds.token");
    expect(m.environment.AWS_CONTAINER_AUTHORIZATION_TOKEN).toBeUndefined();
    expect(m.environment.PGAI_MON_RDS_CREDENTIALS_FULL_URI).toBeUndefined();
    // no directory of secrets is mounted: each file separately, read-only
    for (const v of m.volumes.slice(1)) expect(v).toEndWith(":ro");
    const j = d.services["instance-jobs"];
    expect(j.volumes).toEqual([
      "/var/lib/pgai-tenants/config/t70001/pgwatch-config:/app/.pgwatch-config:ro",
      "/var/lib/pgai-tenants/config/t70001/mon-read.token:/run/pgai/mon-read.token:ro",
    ]);
    expect(j.read_only).toBe(true);
  });

  test("RDS tenants get the /rds session, the RDS region and labels matching instances.yml", () => {
    const d = yaml.load(composeFile(h, { ...spec, rds: { region: "eu-west-1", instance_id: "db1" } })) as any;
    const e = d.services["pgai-mon"].environment;
    expect(e.PGAI_MON_RDS_CREDENTIALS_FULL_URI).toBe("http://169.254.170.2/rds");
    expect(e.PGAI_MON_RDS_REGION).toBe("eu-west-1");
    expect(e.AWS_REGION).toBe("us-east-1");
    const src = yaml.load(instancesYaml(spec.tenantId, ["postgresql://a/b"])) as any[];
    expect(e.PGAI_CLUSTER).toBe(src[0].custom_tags.cluster);
    // the customer's cluster name, made label-safe, in both files
    const named = yaml.load(composeFile(h, { ...spec, rds: { region: "eu-west-1", instance_id: "db1" }, cluster: "prod main/1" })) as any;
    const nsrc = yaml.load(instancesYaml(spec.tenantId, ["postgresql://a/b", "postgresql://c/b"], "prod main/1")) as any[];
    expect(named.services["pgai-mon"].environment.PGAI_CLUSTER).toBe("prod-main-1");
    expect(nsrc.map((x) => [x.name, x.custom_tags.cluster])).toEqual([["prod-main-1", "prod-main-1"], ["prod-main-1-1", "prod-main-1"]]);
  });

  test("instance-jobs config carries the instance-scoped token, never an org token file", () => {
    expect(pgwatchConfig(h, spec.tenantId, "tok", "42")).toBe(`api_key=tok\ninstance_id=${spec.tenantId}\napi_base_url=${h.apiBaseUrl}\nproject_name=42\n`);
  });

  test("a development S3 endpoint is passed through; http needs AWS_ALLOW_HTTP", () => {
    const d = yaml.load(composeFile({ ...h, s3Endpoint: "http://172.17.0.1:9000" }, spec)) as any;
    expect(d.services["pgai-mon"].environment.AWS_ENDPOINT).toBe("http://172.17.0.1:9000");
    expect(d.services["pgai-mon"].environment.AWS_ALLOW_HTTP).toBe("true");
  });
});

describe("frozen tenant reader", () => {
  test("the reader reads the same store read-only, under the name instance-jobs calls, only in the reader profile", async () => {
    const { pgaiMonReaderConfig, composeFile } = await import("../lib/tenants/template");
    const h = { registry: "r", bucket: "b", region: "us-east-1", credsUrl: "http://169.254.170.2", apiBaseUrl: "https://api", configRoot: "/etc/pgai/tenants", dataRoot: "/data" };
    const spec = { tenantId: "t-1", uid: 70002, version: "4.0.0", retentionDays: 14, takeover: false, rds: null };
    const c = yaml.load(pgaiMonReaderConfig(h, spec)) as any;
    expect(c).toEqual(expect.objectContaining({ store_dir: "s3://b/tenants/t-1", read_only: true }));
    expect(c.sources_file).toBeUndefined();
    const d = yaml.load(composeFile(h, spec)) as any;
    const r = d.services["pgai-mon-reader"];
    expect(r.profiles).toEqual(["reader"]);
    // DuckDB loads its extensions from HOME: a noexec HOME failed every query (found by story F2),
    // and without uid/gid/mode Docker mounts /home/pgai as 0755 root:root so the tenant uid gets
    // Permission denied creating /home/pgai/.duckdb when autoloading extensions like icu (#578).
    const home = (r.tmpfs as string[]).find((m) => m.startsWith(`${r.environment.HOME}:`));
    expect(home).toBeDefined();
    const homeOpts = home!.split(":")[1].split(",");
    // Docker mounts a tmpfs noexec unless "exec" is given
    expect(homeOpts).toContain("exec");
    expect(homeOpts).toContain(`uid=${spec.uid}`);
    expect(homeOpts).toContain(`gid=${spec.uid}`);
    expect(homeOpts).toContain("mode=0700");
    expect(r.networks.default.aliases).toEqual(["pgai-mon"]);
    expect(r.read_only).toBe(true);
    expect(r.volumes).toContain("/etc/pgai/tenants/t70002/reader.yml:/etc/pgai-mon/pgai-mon.yml:ro");
    expect(r.volumes.some((v: string) => v.startsWith("/data/"))).toBe(false);
  });
});

describe("tenant network (REV ansible !81)", () => {
  test("the tenant's own network has IPv6 (Supabase direct hosts are IPv6-only)", () => {
    const d = yaml.load(composeFile(h, spec)) as any;
    expect(d.networks.default.enable_ipv6).toBe(true);
  });
});

describe("Supabase Database Token Access (#1421)", () => {
  test("Supabase Database Token Access (#1421): the relay is on and pgai-mon fetches its password from it", () => {
    const off = yaml.load(composeFile(h, spec)) as any;
    expect(off.services["instance-jobs"].environment.PGAI_SUPABASE_DB_TOKEN).toBeUndefined();
    expect(off.services["pgai-mon"].environment.PGAI_SUPABASE_DB_TOKEN_SECRET).toBeUndefined();
    const d = yaml.load(composeFile(h, { ...spec, dbTokenSecret: "relay-secret" })) as any;
    expect(d.services["instance-jobs"].environment.PGAI_SUPABASE_DB_TOKEN).toBe("true");
    expect(d.services["instance-jobs"].environment.PGAI_SUPABASE_DB_TOKEN_SECRET).toBe("relay-secret");
    expect(d.services["pgai-mon"].environment.PGAI_SUPABASE_DB_TOKEN_SECRET).toBe("relay-secret");
    // the reporter reads the database through the same relay (REV !668)
    expect(d.services["postgres-reports"].environment.PGAI_SUPABASE_DB_TOKEN_SECRET).toBe("relay-secret");
    expect(off.services["postgres-reports"].environment.PGAI_SUPABASE_DB_TOKEN_SECRET).toBeUndefined();
    const src = yaml.load(instancesYaml(spec.tenantId, ["postgresql://r.ref@p:5432/postgres"], null, DB_TOKEN_URL)) as any[];
    expect(src[0].password_url).toBe("http://instance-jobs:9188/supabase/db-token");
    expect((yaml.load(instancesYaml(spec.tenantId, ["postgresql://a/b"])) as any[])[0].password_url).toBeUndefined();
    expect(pgwatchConfig(h, spec.tenantId, "tok", "42", "a".repeat(64))).toBe(
      `api_key=tok\ninstance_id=${spec.tenantId}\napi_base_url=${h.apiBaseUrl}\nproject_name=42\ninstance_secret=${"a".repeat(64)}\n`);
  });
});

describe("Supabase host metrics through the token relay (platform-all#1455)", () => {
  const ref = "abcdefghijklmnopqrst";
  const on = { ...spec, cluster: "orders db", dbTokenSecret: "relay-secret", supabaseHostMetricsRef: ref };

  test("on: instance-jobs relays host metrics and pgai-mon scrapes it, labelled like the tenant's database", () => {
    const d = yaml.load(composeFile(h, on)) as any;
    expect(d.services["instance-jobs"].environment.PGAI_SUPABASE_HOST_METRICS).toBe("true");
    const c = yaml.load(pgaiMonConfig(h, on)) as any;
    expect(c.scrape.jobs).toHaveLength(1);
    const job = c.scrape.jobs[0];
    expect(job.metrics_path).toBe("/supabase/metrics");
    expect(job.static_configs[0].targets).toEqual(["instance-jobs:9188"]);
    expect(job.static_configs[0].labels.cluster).toBe("orders-db");
    expect(job.static_configs[0].labels.node_name).toBe("primary");
    expect(job.metric_relabel_configs[1]).toEqual({ source_labels: ["supabase_project_ref"], regex: ref, action: "keep" });
    // the same job a dedicated box writes to host-metrics/
    // (the file form also carries __pgai_rev, the file-reload revision; inline jobs reload with pgai-mon.yml)
    const file = (yaml.load(renderSupabaseScrapeConfig({ projectRef: ref, cluster: "orders-db", nodeName: "primary" })) as any[])[0];
    delete file.static_configs[0].labels.__pgai_rev;
    expect(job).toEqual(file);
    // a frozen tenant's reader never collects
    expect((yaml.load(pgaiMonReaderConfig(h, on)) as any).scrape).toBeUndefined();
  });

  test("off: without the platform's flag, the token relay, or a valid ref", () => {
    for (const t of [
      { ...spec, dbTokenSecret: "relay-secret" },
      { ...spec, supabaseHostMetricsRef: ref },
      { ...spec, dbTokenSecret: "relay-secret", supabaseHostMetricsRef: "../../x" },
    ]) {
      expect((yaml.load(pgaiMonConfig(h, t)) as any).scrape).toBeUndefined();
      expect((yaml.load(composeFile(h, t)) as any).services["instance-jobs"].environment.PGAI_SUPABASE_HOST_METRICS).toBeUndefined();
    }
  });
});
