import { describe, test, expect } from "bun:test";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { buildInstance, addInstanceToFile, loadInstances } from "../lib/instances";
import { addTarget, buildLocalInstallEnv } from "../bin/postgres-ai";

describe("Supabase Database Token Access (password_url)", () => {
  test("upgrade env rewrite preserves token mode, relay secret and password URL", () => {
    const passwordUrl = "PGAI_PASSWORD_URL=http://instance-jobs:9188/supabase/db-token";
    const secret = "PGAI_SUPABASE_DB_TOKEN_SECRET='relay-$secret'";
    const oldEnv = ["PGAI_SUPABASE_DB_TOKEN=false", "export PGAI_SUPABASE_DB_TOKEN=true", secret, passwordUrl].join("\n");
    const lines = buildLocalInstallEnv(oldEnv, "next").content.trim().split("\n");
    expect(lines.filter(line => line.includes("PGAI_SUPABASE_DB_TOKEN="))).toEqual(["PGAI_SUPABASE_DB_TOKEN=true"]);
    expect(lines).toContain(secret);
    expect(lines).toContain(passwordUrl);
  });

  test("buildInstance and instances.yml round-trip password_url", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pgai-tok-"));
    try {
      const file = path.join(dir, "instances.yml");
      const connStr =
        "postgresql://postgresai_user_12345678.abcdefghijklmnopqrst@aws-1-us-west-1.pooler.supabase.com:5432/postgres?sslmode=verify-full&options=-c%20jit%3Dtrue";
      const inst = buildInstance("sb-prod", connStr, "http://instance-jobs:9188/supabase/db-token");
      addInstanceToFile(file, inst);

      const loaded = loadInstances(file);
      expect(loaded).toHaveLength(1);
      expect(loaded[0].name).toBe("sb-prod");
      expect(loaded[0].conn_str).toBe(connStr);
      expect(loaded[0].password_url).toBe("http://instance-jobs:9188/supabase/db-token");
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  test("addTarget accepts passwordless URL with passwordUrl and preserves it on re-run without passwordUrl (S8/S11)", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pgai-tok-add-"));
    fs.mkdirSync(path.join(dir, "host-metrics"), { recursive: true });
    try {
      const file = path.join(dir, "instances.yml");
      const connStr =
        "postgresql://postgresai_user_12345678.abcdefghijklmnopqrst@aws-1-us-west-1.pooler.supabase.com:5432/postgres?sslmode=verify-full&sslrootcert=/etc/ssl/certs/supabase-prod-ca-2021.crt&options=-c%20jit%3Dtrue";
      const passwordUrl = "http://instance-jobs:9188/supabase/db-token";

      // Without passwordUrl on a brand new target, passwordless URL is still refused
      const rejected = await addTarget(file, dir, connStr, "sb-prod", {}, { apply: false });
      expect(rejected).toBe(false);

      // With passwordUrl, passwordless URL is accepted and saved
      const added = await addTarget(file, dir, connStr, "sb-prod", {}, { apply: false, passwordUrl });
      expect(typeof added).toBe("string");
      let loaded = loadInstances(file);
      expect(loaded).toHaveLength(1);
      expect(loaded[0].password_url).toBe(passwordUrl);

      // Re-run (as supabase_host_metrics.yml does) passing only connStr without passwordUrl:
      // must succeed AND keep password_url intact!
      const rerun = await addTarget(
        file,
        dir,
        connStr,
        "sb-prod",
        { PGAI_SUPABASE_HOST_METRICS: "true", COMPOSE_PROFILES: "instance-jobs" },
        { apply: false },
      );
      expect(typeof rerun).toBe("string");
      loaded = loadInstances(file);
      expect(loaded).toHaveLength(1);
      expect(loaded[0].password_url).toBe(passwordUrl);
      expect(fs.existsSync(path.join(dir, "host-metrics", "supabase-sb-prod.yml"))).toBe(true);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
      process.exitCode = 0;
    }
  });
});
