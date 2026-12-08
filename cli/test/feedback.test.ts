import { describe, test, expect } from "bun:test";
import { spawnSync } from "child_process";
import { mkdtempSync, rmSync } from "fs";
import { tmpdir } from "os";
import { resolve } from "path";

const CLI_BIN = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");

describe("CLI --help output hygiene", () => {
  test("top-level --help does not print internal work_items/300 or Ideas / feedback footer", () => {
    const cfgHome = mkdtempSync(resolve(tmpdir(), "pgai-help-test-"));
    try {
      const res = spawnSync(process.execPath, [CLI_BIN, "--help"], {
        env: { ...process.env, XDG_CONFIG_HOME: cfgHome, HOME: cfgHome },
        encoding: "utf8",
      });
      expect(res.status).toBe(0);
      expect(res.stdout).not.toContain("work_items/300");
      expect(res.stdout).not.toContain("Ideas / feedback");
      expect(res.stderr).not.toContain("work_items/300");
      expect(res.stderr).not.toContain("Ideas / feedback");
    } finally {
      rmSync(cfgHome, { recursive: true, force: true });
    }
  });
});
