import { afterEach, describe, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import * as os from "node:os";
import { spawnSync } from "node:child_process";
import { BUNDLED_SKILLS } from "../lib/skills-embedded";
import { detectAgents, runSkills, validateSkillName, type SkillsEnvironment } from "../lib/skills";

const roots: string[] = [];
function sandbox(): SkillsEnvironment {
  const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pgai-skills-")));
  roots.push(root);
  for (const dir of ["home", "project", "bin"]) fs.mkdirSync(path.join(root, dir));
  return { home: path.join(root, "home"), cwd: path.join(root, "project"), path: path.join(root, "bin") };
}
afterEach(() => { for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true }); });
const canonical = fs.readFileSync(path.resolve(import.meta.dir, "../../.claude/skills/postgresai/SKILL.md"), "utf8");

describe("bundled skills and paths", () => {
  test("embedding preserves canonical bytes", () => expect(BUNDLED_SKILLS.postgresai).toBe(canonical));
  test("fallback global default and idempotence", () => {
    const env = sandbox();
    const result = runSkills("install", {}, env);
    expect(result.scope).toBe("global");
    expect(result.targets.every((t) => t.status === "installed")).toBe(true);
    expect(result.agents).toEqual(["claude", "universal"]);
    expect(result.installed).toEqual([path.join(env.home, ".claude/skills/postgresai/SKILL.md"), path.join(env.home, ".agents/skills/postgresai/SKILL.md")]);
    for (const file of result.installed) expect(fs.readFileSync(file, "utf8")).toBe(canonical);
    const time = fs.statSync(result.installed[0]).mtimeMs;
    const second = runSkills("install", {}, env);
    expect(second.installed).toEqual([]);
    expect(second.skipped).toEqual(result.installed);
    expect(fs.statSync(result.installed[0]).mtimeMs).toBe(time);
  });
  for (const [agent, relative] of Object.entries({ claude: ".claude/skills", antigravity: ".gemini/config/skills", agy: ".gemini/config/skills", codex: ".codex/skills", cursor: ".cursor/skills", opencode: ".config/opencode/skills", universal: ".agents/skills" })) {
    test(`explicit ${agent} global path`, () => {
      const env = sandbox();
      expect(runSkills("install", { agent, global: true }, env).installed).toEqual([path.join(env.home, relative, "postgresai/SKILL.md")]);
    });
  }
  test("OpenCode project install, list and remove use the shared path", () => {
    const env = sandbox();
    const options = { agent: "opencode", project: true };
    const file = path.join(env.cwd, ".agents/skills/postgresai/SKILL.md");
    expect(runSkills("install", options, env).installed).toEqual([file]);
    expect(fs.readFileSync(file, "utf8")).toBe(canonical);
    expect(runSkills("list", options, env).targets[0].status).toBe("installed");
    expect(runSkills("remove", options, env).removed).toEqual([file]);
    expect(fs.existsSync(file)).toBe(false);
    expect(fs.readdirSync(env.home)).toEqual([]);
  });
  test("project all deduplicates shared paths and leaves home untouched", () => {
    const env = sandbox();
    const result = runSkills("install", { agent: "all,agy,codex", project: true }, env);
    expect(result.installed).toHaveLength(3);
    expect(result.targets.find((t) => t.path.includes(".agents"))?.agents).toEqual(["antigravity", "codex", "opencode", "universal"]);
    expect(fs.readdirSync(env.home)).toEqual([]);
  });
  test("dry-run creates nothing and includes exact paths", () => {
    const env = sandbox();
    const result = runSkills("install", { agent: "all", dryRun: true }, env);
    expect(result.dry_run).toBe(true);
    expect(result.targets).toHaveLength(6);
    expect(result.installed).toEqual([]);
    expect(fs.readdirSync(env.home)).toEqual([]);
  });
  test("list missing/installed/different; update replaces atomically", () => {
    const env = sandbox();
    expect(runSkills("list", {}, env).targets.every((t) => t.status === "missing")).toBe(true);
    const file = runSkills("install", { agent: "claude" }, env).installed[0];
    expect(runSkills("list", {}, env).targets[0].status).toBe("installed");
    fs.writeFileSync(file, "old content");
    const inode = fs.statSync(file).ino;
    expect(runSkills("list", {}, env).targets[0].status).toBe("different");
    expect(runSkills("install", {}, env).updated).toEqual([file]);
    expect(fs.readFileSync(file, "utf8")).toBe(canonical);
    expect(fs.statSync(file).ino).not.toBe(inode);
    expect(fs.readdirSync(path.dirname(file))).toEqual(["SKILL.md"]);
  });
  test("remove respects scope, dry run and absent paths", () => {
    const env = sandbox();
    const global = runSkills("install", { agent: "all" }, env);
    const project = runSkills("install", { agent: "all", project: true }, env);
    expect(runSkills("remove", { agent: "all", project: true, dryRun: true }, env).removed).toEqual([]);
    expect(project.installed.every(fs.existsSync)).toBe(true);
    const removed = runSkills("remove", { agent: "all", project: true }, env);
    expect(removed.removed).toHaveLength(3);
    expect(removed.targets.every((t) => t.status === "missing")).toBe(true);
    expect(project.installed.some(fs.existsSync)).toBe(false);
    expect(global.installed.every(fs.existsSync)).toBe(true);
    expect(runSkills("remove", { agent: "all", project: true }, env).skipped).toHaveLength(3);
  });
});

describe("detection", () => {
  for (const [dir, agent] of [[".claude", "claude"], [".gemini/config", "antigravity"], [".codex", "codex"], [".cursor", "cursor"], [".config/opencode", "opencode"], [".agents", "universal"]] as const) {
    test(`detect ${dir}`, () => {
      const env = sandbox(); fs.mkdirSync(path.join(env.home, dir), { recursive: true });
      expect(detectAgents(env)).toEqual([agent]);
    });
  }
  for (const [bin, agent] of [["claude", "claude"], ["agy", "antigravity"], ["codex", "codex"], ["cursor", "cursor"], ["opencode", "opencode"]] as const) {
    test(`detect executable ${bin}, not plain file`, () => {
      const env = sandbox(); const file = path.join(env.path, bin);
      fs.writeFileSync(file, "#!/bin/sh\nexit 0\n", { mode: 0o644 });
      expect(detectAgents(env)).toEqual(["claude", "universal"]);
      fs.chmodSync(file, 0o755);
      expect(detectAgents(env)).toEqual([agent]);
    });
  }
  test("non-directory .config does not break detection", () => {
    const env = sandbox(); fs.writeFileSync(path.join(env.home, ".config"), "file");
    expect(detectAgents(env)).toEqual(["claude", "universal"]);
  });
  test("bare .config does not imply OpenCode", () => {
    const env = sandbox(); fs.mkdirSync(path.join(env.home, ".config"));
    expect(detectAgents(env)).toEqual(["claude", "universal"]);
  });
  for (const relative of [".config", ".config/opencode"]) {
    test(`linked ${relative} preserves safe fallback even with OpenCode on PATH`, () => {
      const env = sandbox();
      const destination = path.join(env.cwd, "dotfiles");
      fs.mkdirSync(path.join(destination, "opencode"), { recursive: true });
      const link = path.join(env.home, relative);
      fs.mkdirSync(path.dirname(link), { recursive: true });
      fs.symlinkSync(destination, link);
      fs.writeFileSync(path.join(env.path, "opencode"), "#!/bin/sh\nexit 0\n", { mode: 0o755 });
      expect(detectAgents(env)).toEqual(["claude", "universal"]);
      const result = runSkills("install", {}, env);
      expect(result.errors).toEqual([]);
      expect(result.installed).toEqual([
        path.join(env.home, ".claude/skills/postgresai/SKILL.md"),
        path.join(env.home, ".agents/skills/postgresai/SKILL.md"),
      ]);
      expect(fs.readdirSync(destination)).toEqual(["opencode"]);
      expect(runSkills("install", { agent: "opencode" }, env).errors[0].message).toContain("Refusing symlink");
      fs.mkdirSync(path.join(env.home, ".codex"));
      expect(detectAgents(env)).toEqual(["claude", "codex", "universal"]);
    });
  }
  test("plain Gemini CLI does not suppress fallback", () => {
    const env = sandbox(); fs.mkdirSync(path.join(env.home, ".gemini"));
    fs.writeFileSync(path.join(env.home, ".gemini/settings.json"), "{}");
    expect(detectAgents(env)).toEqual(["claude", "universal"]);
  });
  for (const dir of [".gemini/antigravity-cli", ".gemini/antigravity"]) {
    test(`specific Antigravity ${dir}`, () => {
      const env = sandbox(); fs.mkdirSync(path.join(env.home, dir), { recursive: true });
      expect(detectAgents(env)).toEqual(["antigravity"]);
    });
  }
  test("broken paths are harmless", () => {
    const env = sandbox(); fs.writeFileSync(path.join(env.home, ".codex"), "not a directory");
    env.path = "/no-such-place";
    expect(detectAgents(env)).toEqual(["claude", "universal"]);
  });
});

describe("filesystem safety", () => {
  for (const name of ["../postgresai", "postgresai/../../x", "", "PostgresAI", "other", "__proto__", "constructor", "postgresai\u0000"]) {
    test(`reject skill ${JSON.stringify(name)}`, () => expect(() => validateSkillName(name)).toThrow());
  }
  for (const agent of ["../x", "__proto__", "claude,", "", "constructor", "all,unknown"]) {
    test(`reject agent ${JSON.stringify(agent)}`, () => expect(() => runSkills("install", { agent }, sandbox())).toThrow("Unknown agent"));
  }
  test("scope conflict", () => expect(() => runSkills("install", { global: true, project: true }, sandbox())).toThrow("either"));
  for (const action of ["install", "list", "remove"] as const) {
    for (const relative of [".claude", ".claude/skills", ".claude/skills/postgresai", ".claude/skills/postgresai/SKILL.md"]) {
      test(`${action} refuses symlink ${relative}`, () => {
        const env = sandbox(); const destination = path.join(env.home, relative);
        fs.mkdirSync(path.dirname(destination), { recursive: true });
        fs.symlinkSync(path.join(env.cwd, "missing"), destination);
        const result = runSkills(action, { agent: "claude" }, env);
        expect(result.targets[0].status).toBe("symlink");
        expect(result.errors).toHaveLength(action === "list" ? 0 : 1);
        expect(fs.readdirSync(env.cwd)).toEqual([]);
      });
    }
  }
  test("unsafe second target is refused while healthy target proceeds", () => {
    const env = sandbox(); fs.symlinkSync(env.cwd, path.join(env.home, ".codex"));
    const result = runSkills("install", { agent: "claude,codex" }, env);
    expect(result.errors).toHaveLength(1);
    expect(result.installed).toHaveLength(1);
    expect(fs.readFileSync(path.join(env.home, ".claude/skills/postgresai/SKILL.md"), "utf8")).toBe(canonical);
  });
  test("remove refuses extras and preserves managed file", () => {
    const env = sandbox(); const file = runSkills("install", { agent: "claude" }, env).installed[0];
    fs.writeFileSync(path.join(path.dirname(file), "notes.md"), "keep me");
    expect(runSkills("remove", { agent: "claude" }, env).errors[0].message).toContain("non-bundled");
    expect(fs.readFileSync(file, "utf8")).toBe(canonical);
  });
  test("modified removal is refused while healthy targets are removed", () => {
    const env = sandbox(); const files = runSkills("install", { agent: "claude,universal" }, env).installed;
    fs.writeFileSync(files[0], "my edits");
    const result = runSkills("remove", { agent: "claude,universal" }, env);
    expect(result.errors[0].message).toContain("Preserving modified");
    expect(result.removed).toEqual([files[1]]);
    expect(fs.readFileSync(files[0], "utf8")).toBe("my edits");
  });
  test("stale regular temp files cleaned on removal, not dry-run", () => {
    const env = sandbox(); const file = runSkills("install", { agent: "claude" }, env).installed[0];
    const temp = path.join(path.dirname(file), ".SKILL.md.12345678-1234-1234-1234-123456789abc.tmp");
    fs.writeFileSync(temp, "orphan"); fs.utimesSync(temp, new Date(0), new Date(0));
    expect(runSkills("remove", { agent: "claude", dryRun: true }, env).errors).toEqual([]);
    expect(fs.existsSync(temp)).toBe(true);
    expect(runSkills("remove", { agent: "claude" }, env).removed).toEqual([file]);
    expect(fs.existsSync(path.dirname(file))).toBe(false);
  });
  for (const kind of ["fresh", "symlink"] as const) {
    test(`preserve ${kind} temp files on removal`, () => {
      const env = sandbox(); const file = runSkills("install", { agent: "claude" }, env).installed[0];
      const temp = path.join(path.dirname(file), ".SKILL.md.12345678-1234-1234-1234-123456789abc.tmp");
      if (kind === "fresh") fs.writeFileSync(temp, "active"); else fs.symlinkSync(file, temp);
      expect(runSkills("remove", { agent: "claude" }, env).errors).toHaveLength(1);
      expect(fs.readFileSync(file, "utf8")).toBe(canonical);
    });
  }
  test("SKILL.md directory and file ancestor are refused", () => {
    const env = sandbox(); fs.mkdirSync(path.join(env.home, ".claude/skills/postgresai/SKILL.md"), { recursive: true });
    expect(runSkills("install", { agent: "claude" }, env).errors[0].message).toContain("regular file");
    fs.writeFileSync(path.join(env.home, ".codex"), "keep");
    expect(runSkills("install", { agent: "codex" }, env).errors[0].message).toContain("directory");
  });
});

describe("CLI integration signed out with network forbidden", () => {
  const bin = path.resolve(import.meta.dir, "../bin/postgres-ai.ts");
  function cli(env: SkillsEnvironment, args: string[]) {
    const preload = path.join(path.dirname(env.home), "deny-network.cjs");
    fs.writeFileSync(preload, "const deny = () => { require('fs').appendFileSync('network-attempted', '1'); throw new Error('NETWORK FORBIDDEN'); }; globalThis.fetch = deny; for (const name of ['http','https']) { const m = require(name); m.request = deny; m.get = deny; } require('net').Socket.prototype.connect = deny;");
    const result = spawnSync(process.execPath, ["--preload", preload, bin, ...args], {
      cwd: env.cwd, env: { HOME: env.home, USERPROFILE: env.home, PATH: env.path, BUN_RUNTIME_TRANSPILER_CACHE_PATH: path.join(path.dirname(env.home), "bun-cache"), XDG_CONFIG_HOME: path.join(env.home, ".config") }, encoding: "utf8", timeout: 30000,
    });
    expect(fs.existsSync(path.join(env.cwd, "network-attempted"))).toBe(false);
    return result;
  }
  for (const args of [["skills"], ["skill"], ["skills", "install"], ["skill", "install"], ["skills", "--json", "install"], ["skills", "--project", "install"]]) {
    test(`signed out ${args.join(" ")}`, () => {
      const env = sandbox(); const result = cli(env, [...args, "--json", "--agent", "all"]);
      expect(result.status).toBe(0);
      const value = JSON.parse(result.stdout);
      expect(value.installed).toHaveLength(args.includes("--project") ? 3 : 6);
      expect(value.installed.every((file: string) => fs.readFileSync(file, "utf8") === canonical)).toBe(true);
      expect(result.stderr).toBe("");
    });
  }
  test("dry run, list and remove JSON lifecycle", () => {
    const env = sandbox();
    const dry = cli(env, ["skills", "--dry-run", "--json"]);
    expect(dry.status).toBe(0); expect(JSON.parse(dry.stdout).dry_run).toBe(true);
    expect(fs.readdirSync(env.home)).toEqual([]);
    expect(cli(env, ["skills", "-p", "-a", "all", "--json"]).status).toBe(0);
    const list = cli(env, ["skills", "list", "-p", "-a", "all", "--json"]);
    expect(JSON.parse(list.stdout).targets.every((t: { status: string }) => t.status === "installed")).toBe(true);
    expect(JSON.parse(cli(env, ["skills", "--dry-run", "list", "-p", "-a", "all", "--json"]).stdout).dry_run).toBe(false);
    const remove = cli(env, ["skills", "--json", "remove", "-p", "-a", "all"]);
    expect(remove.status).toBe(0); expect(JSON.parse(remove.stdout).removed).toHaveLength(3);
  });
  test("aliases and transparent updated output", () => {
    const env = sandbox();
    expect(cli(env, ["skills", "add", "--agent", "claude"]).status).toBe(0);
    const file = path.join(env.home, ".claude/skills/postgresai/SKILL.md");
    fs.writeFileSync(file, "old");
    expect(cli(env, ["skills", "add", "--agent", "claude"]).stdout).toContain("updated:");
    expect(JSON.parse(cli(env, ["skills", "ls", "--json"]).stdout).targets[0].status).toBe("installed");
    expect(cli(env, ["skills", "rm"]).status).toBe(0);
    expect(cli(env, ["skill", "uninstall"]).status).toBe(0);
  });
  test("linked Claude skill does not prevent healthy targets and list is successful", () => {
    const env = sandbox();
    fs.mkdirSync(path.join(env.home, ".claude/skills"), { recursive: true });
    fs.symlinkSync("../../.agents/skills/postgresai", path.join(env.home, ".claude/skills/postgresai"));
    const install = cli(env, ["skills", "--agent", "claude,universal", "--json"]);
    expect(install.status).toBe(1);
    expect(JSON.parse(install.stdout).installed).toHaveLength(1);
    const listed = cli(env, ["skills", "ls", "--agent", "claude,universal", "--json"]);
    expect(listed.status).toBe(0);
    expect(JSON.parse(listed.stdout).targets.map((t: {status: string}) => t.status)).toEqual(["linked", "installed"]);
    expect(JSON.parse(listed.stdout).skipped).toEqual([]);
    const removed = cli(env, ["skills", "rm", "--agent", "claude,universal", "--json"]);
    expect(removed.status).toBe(0);
    expect(JSON.parse(removed.stdout).removed).toHaveLength(1);
    expect(fs.lstatSync(path.join(env.home, ".claude/skills/postgresai")).isSymbolicLink()).toBe(true);
  });
  test("text output supplies paths and next step", () => {
    const result = cli(sandbox(), ["skills", "--dry-run"]);
    expect(result.status).toBe(0); expect(result.stdout).toContain("would install:");
    expect(result.stdout).not.toContain("Check my Postgres with PostgresAI");
  });
  test("repeated agents across levels, case folding and optional skill", () => {
    for (const args of [
      ["skills", "postgresai", "-a", "Claude", "-a", "CURSOR"],
      ["skills", "-a", "Claude", "install", "postgresai", "-a", "CURSOR"],
    ]) {
      const result = cli(sandbox(), [...args, "--json"]);
      expect(result.status).toBe(0);
      expect(JSON.parse(result.stdout).agents).toEqual(["claude", "cursor"]);
    }
    for (const action of ["install", "add", "list", "ls", "remove", "rm", "uninstall"]) {
      expect(cli(sandbox(), ["skills", action, "postgresai", "--json"]).status).toBe(0);
      const bad = cli(sandbox(), ["skills", action, "../bad", "--json"]);
      expect(bad.status).toBe(1);
      expect(JSON.parse(bad.stdout).error).toContain("Unknown bundled skill");
    }
  });
  test("hints only for successful real installs; list help omits dry-run", () => {
    const env = sandbox();
    expect(cli(env, ["skills"]).stdout).toContain("Ask your agent:");
    expect(cli(env, ["skills", "--dry-run"]).stdout).not.toContain("Ask your agent:");
    expect(cli(env, ["skills"]).stdout).toContain("Ask your agent:");
    expect(cli(env, ["skills", "list", "--help"]).stdout).not.toContain("--dry-run");
    fs.symlinkSync(env.cwd, path.join(env.home, ".cursor"));
    const failed = cli(env, ["skills", "-a", "cursor"]);
    expect(failed.status).toBe(1);
    expect(failed.stdout).not.toContain("Ask your agent:");
    const listed = cli(env, ["skills", "list", "-a", "cursor", "--json"]);
    expect(JSON.parse(listed.stdout).skipped).toEqual([]);
  });
  test("existing shared skill migrates successfully without touching link", () => {
    const env = sandbox();
    runSkills("install", { agent: "universal" }, env);
    fs.mkdirSync(path.join(env.home, ".claude/skills"), { recursive: true });
    const link = path.join(env.home, ".claude/skills/postgresai");
    fs.symlinkSync("../../.agents/skills/postgresai", link);
    const result = cli(env, ["skills", "postgresai", "--json"]);
    expect(result.status).toBe(0);
    expect(JSON.parse(result.stdout).targets[0].status).toBe("linked");
    expect(fs.lstatSync(link).isSymbolicLink()).toBe(true);
    expect(cli(env, ["skills", "-a", "claude", "--json"]).status).toBe(1);
  });
  test("invalid agent and cross-level scope conflict fail without writes", () => {
    const env = sandbox();
    for (const args of [["skills", "--json", "-a", "bad"], ["skills", "-p", "install", "-g", "--json"]]) {
      const result = cli(env, args); expect(result.status).toBe(1);
      expect(JSON.parse(result.stdout).error).toBeTruthy();
      expect(fs.readdirSync(env.home)).toEqual([]);
    }
  });
});

describe("polish filesystem cases", () => {
  for (const unrelated of [false, true]) {
    test(`remove missing SKILL.md preserves unrelated=${unrelated}`, () => {
      const env = sandbox(); const dir = path.join(env.home, ".claude/skills/postgresai");
      fs.mkdirSync(dir, { recursive: true });
      if (unrelated) fs.writeFileSync(path.join(dir, "notes"), "keep");
      runSkills("remove", { agent: "claude", dryRun: true }, env);
      expect(fs.existsSync(dir)).toBe(true);
      const result = runSkills("remove", { agent: "claude" }, env);
      expect(result.errors).toEqual([]); expect(result.removed).toEqual([]);
      expect(result.targets[0].status).toBe("missing");
      expect(fs.existsSync(dir)).toBe(unrelated);
    });
  }
  test("linked destination failure propagates and scoped selection is enforced", () => {
    const env = sandbox();
    const file = runSkills("install", { agent: "universal" }, env).installed[0];
    fs.writeFileSync(file, "user edits");
    const link = path.join(env.home, ".claude/skills/postgresai");
    fs.mkdirSync(path.dirname(link), { recursive: true }); fs.symlinkSync(path.dirname(file), link);
    const result = runSkills("remove", { agent: "claude,universal" }, env);
    expect(result.errors).toHaveLength(2);
    expect(fs.readFileSync(file, "utf8")).toBe("user edits");
    expect(runSkills("install", { agent: "claude" }, env).errors).toHaveLength(1);
  });
  test("file links to selected targets work; escaped targets and symlinked bases do not", () => {
    const env = sandbox();
    const shared = runSkills("install", { agent: "universal" }, env).installed[0];
    const file = path.join(env.home, ".claude/skills/postgresai/SKILL.md");
    fs.mkdirSync(path.dirname(file), { recursive: true }); fs.symlinkSync(shared, file);
    expect(runSkills("install", { agent: "claude,universal" }, env).errors).toEqual([]);
    expect(runSkills("list", { agent: "claude,universal" }, env).targets[0].status).toBe("linked");
    fs.unlinkSync(file); fs.symlinkSync(env.cwd, file);
    expect(runSkills("install", { agent: "claude,universal" }, env).errors).toHaveLength(1);
    fs.unlinkSync(file); fs.rmdirSync(path.dirname(file)); fs.rmdirSync(path.dirname(path.dirname(file)));
    fs.rmdirSync(path.join(env.home, ".claude"));
    fs.symlinkSync(path.join(env.home, ".agents"), path.join(env.home, ".claude"));
    expect(runSkills("install", { agent: "claude,universal" }, env).errors).toHaveLength(1);
    const outside = path.join(path.dirname(env.home), "outside");
    fs.unlinkSync(path.join(env.home, ".claude")); fs.mkdirSync(path.join(outside, "skills"), { recursive: true });
    fs.symlinkSync(outside, path.join(env.home, ".claude")); fs.symlinkSync(path.dirname(shared), path.join(outside, "skills/postgresai"));
    const escaped = runSkills("install", { agent: "claude,universal" }, env);
    expect(escaped.errors).toHaveLength(1); expect(escaped.targets[0].status).toBe("symlink");
  });
  test("case insensitive AGY and default detection", () => {
    const env = sandbox();
    expect(runSkills("list", { agent: " AGY " }, env).agents).toEqual(["antigravity"]);
    fs.mkdirSync(path.join(env.home, ".codex"));
    expect(runSkills("install", {}, env).agents).toEqual(["codex"]);
  });
});
