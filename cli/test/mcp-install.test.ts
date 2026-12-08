import { afterEach, beforeEach, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { Command } from "commander";
import { installMcp, registerMcpInstall } from "../lib/mcp-install";

let home: string;
beforeEach(() => { home = fs.mkdtempSync(path.join(os.tmpdir(), "mcp-install-test-")); });
afterEach(() => { fs.rmSync(home, { recursive: true, force: true }); });
const targets = [
  ["cursor", ".cursor/mcp.json", "mcpServers"],
  ["antigravity", ".gemini/config/mcp_config.json", "mcpServers"],
  ["agy", ".gemini/config/mcp_config.json", "mcpServers"],
  ["opencode", ".config/opencode/opencode.json", "mcp"],
] as const;
const stdio = { command: "npx", args: ["-y", "pgai", "mcp", "start"] };
const local = { type: "local", command: ["npx", "-y", "pgai", "mcp", "start"], enabled: true };
for (const [client, relative, key] of targets) {
  test(`${client}: fresh config and existing keys preserved`, async () => {
    const file = path.join(home, relative);
    await installMcp(client, { home });
    const fresh = JSON.parse(fs.readFileSync(file, "utf8"));
    expect(fresh[key].postgresai).toEqual(key === "mcp" ? local : stdio);
    if (key === "mcp") expect(fresh.$schema).toBe("https://opencode.ai/config.json");
    const existing = { $schema: "custom", theme: "dark", [key]: { other: { command: "keep" }, postgresai: { command: "old" } } };
    fs.writeFileSync(file, JSON.stringify(existing));
    await installMcp(client, { home });
    expect(JSON.parse(fs.readFileSync(file, "utf8"))).toEqual({ ...existing, [key]: { other: { command: "keep" }, postgresai: key === "mcp" ? local : stdio } });
  });
  for (const bad of ["invalid json", "null", "[]", `{"${key}":[]}`, `{"${key}":null}`]) {
    test(`${client}: refuses malformed config ${bad}`, async () => {
      const file = path.join(home, relative);
      fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, bad);
      await expect(installMcp(client, { home })).rejects.toThrow();
      expect(fs.readFileSync(file, "utf8")).toBe(bad);
    });
  }
  for (const level of ["file", "parent", "ancestor", "dangling"] as const) {
    test(`${client}: refuses ${level} symlink`, async () => {
      const file = path.join(home, relative);
      const outside = path.join(home, "outside"); fs.mkdirSync(outside);
      const link = level === "file" || level === "dangling" ? file : level === "parent" ? path.dirname(file) : path.join(home, relative.split("/")[0]);
      fs.mkdirSync(path.dirname(link), { recursive: true });
      fs.symlinkSync(level === "dangling" ? path.join(home, "missing") : outside, link);
      await expect(installMcp(client, { home })).rejects.toThrow(/symlink/i);
      expect(fs.readdirSync(outside)).toEqual([]);
    });
  }
}
for (const [client, executable, prefix] of [
  ["claude-code", "claude", ["mcp", "add", "-s", "user", "postgresai"]],
  ["claude", "claude", ["mcp", "add", "-s", "user", "postgresai"]],
  ["codex", "codex", ["mcp", "add", "postgresai"]],
] as const) {
  test(`${client}: exact CLI invocation, no executable lookup`, async () => {
    const calls: unknown[] = [];
    await installMcp(client, { home, run: async (cmd, args) => { calls.push([cmd, args]); return { stdout: "done", stderr: "" }; } });
    expect(calls).toEqual([[executable, [...prefix, "--", "npx", "-y", "pgai", "mcp", "start"]]]);
    expect(fs.readdirSync(home)).toEqual([]);
  });
}
test("invalid and removed clients perform no work", async () => {
  for (const client of ["windsurf", "bogus", "__proto__", "constructor"]) {
    await expect(installMcp(client, { home })).rejects.toThrow(/Unsupported client/);
  }
  expect(fs.readdirSync(home)).toEqual([]);
});
test("CLI execution errors propagate", async () => {
  await expect(installMcp("codex", { home, run: async () => { throw new Error("missing codex"); } })).rejects.toThrow("missing codex");
});
test("case-insensitive aliases", async () => { await installMcp("AGY", { home }); expect(fs.existsSync(path.join(home, ".gemini/config/mcp_config.json"))).toBe(true); });
test("interactive menu contains exactly five clients and routes selection", async () => {
  const output: string[] = [];
  const command = new Command("mcp");
  registerMcpInstall(command, { home, question: async () => "5", log: (s) => output.push(s) });
  await command.parseAsync(["install"], { from: "user" });
  expect(fs.existsSync(path.join(home, ".config/opencode/opencode.json"))).toBe(true);
  expect(output.join("\n")).toContain("Antigravity");
  expect(output.join("\n")).not.toContain("Windsurf");
});
test("invalid menu selection exits unsuccessfully without writing", async () => {
  const command = new Command("mcp"); const errors: string[] = [];
  const old = process.exitCode ?? 0;
  try {
    registerMcpInstall(command, { home, question: async () => "99", log: () => {}, error: (s) => errors.push(s) });
    await command.parseAsync(["install"], { from: "user" });
    expect(process.exitCode).toBe(1); expect(errors.join()).toContain("Invalid selection");
    expect(fs.readdirSync(home)).toEqual([]);
  } finally { process.exitCode = old ?? 0; } // Bun: assigning undefined does not clear it
});

for (const platform of ["linux", "darwin", "win32"] as const) {
  test(`${platform}: client CLI uses shell only for Windows command shims`, async () => {
    let shell: boolean | undefined;
    await installMcp("codex", { platform, run: async (_cmd, _args, options) => {
      shell = options.shell; return { stdout: "", stderr: "" };
    } });
    expect(shell).toBe(platform === "win32");
  });
}
test("missing client CLI gives actionable PATH instructions", async () => {
  await expect(installMcp("claude", { run: async () => {
    throw Object.assign(new Error("spawn claude ENOENT"), { code: "ENOENT" });
  } })).rejects.toThrow("Install the 'claude' CLI");
});

test("legacy menu selection 2 still registers Claude Code", async () => {
  const command = new Command("mcp"); let executable = "";
  registerMcpInstall(command, { home, question: async () => "2", log: () => {},
    run: async (cmd) => { executable = cmd; return { stdout: "", stderr: "" }; } });
  await command.parseAsync(["install"], { from: "user" });
  expect(executable).toBe("claude");
});
test("trusted HOME resolves OS aliases before checking config ancestors", async () => {
  const real = path.join(home, "real"); fs.mkdirSync(real);
  const linked = path.join(home, "linked"); fs.symlinkSync(real, linked);
  await installMcp("cursor", { home: linked });
  expect(JSON.parse(fs.readFileSync(path.join(real, ".cursor/mcp.json"), "utf8")).mcpServers.postgresai).toEqual(stdio);
  const outside = path.join(home, "outside"); fs.mkdirSync(outside);
  fs.symlinkSync(outside, path.join(real, ".gemini"));
  await expect(installMcp("agy", { home: linked })).rejects.toThrow(/symlink/i);
  expect(fs.readdirSync(outside)).toEqual([]);
});
