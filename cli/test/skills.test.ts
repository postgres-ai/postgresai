import { afterEach, describe, expect, spyOn, test } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import * as os from "node:os";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { Command } from "commander";
import { BUNDLED_SKILL_FILES, BUNDLED_SKILLS } from "../lib/skills-embedded";
import {
  ALL_SKILLS,
  DEFAULT_SKILLS,
  MANIFEST_FILE,
  OPT_IN_SKILLS,
  detectAgents,
  registerSkillsCommand,
  runSkills,
  selectSkills,
  validateSkillName,
  type SkillsEnvironment,
} from "../lib/skills";

const sha256 = (text: string) => createHash("sha256").update(text, "utf8").digest("hex");

const roots: string[] = [];
function sandbox(): SkillsEnvironment {
  const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pgai-skills-")));
  roots.push(root);
  for (const dir of ["home", "project", "bin"]) fs.mkdirSync(path.join(root, dir));
  return { home: path.join(root, "home"), cwd: path.join(root, "project"), path: path.join(root, "bin") };
}
afterEach(() => { for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true }); });

const skillsRoot = path.resolve(import.meta.dir, "../../skills");
const canonical = fs.readFileSync(path.join(skillsRoot, "postgresai/SKILL.md"), "utf8");
const expectedDefaultPaths = (base: string, relatives: string[], skills: readonly string[] = DEFAULT_SKILLS) =>
  skills.flatMap((skill) => relatives.map((rel) => path.join(base, rel, skill, "SKILL.md")));

describe("bundled skills and paths", () => {
  test("embedding preserves canonical bytes for all skills and reference files", () => {
    expect(BUNDLED_SKILLS.postgresai).toBe(canonical);
    expect(DEFAULT_SKILLS).toEqual([
      "postgresai",
      "dblab-cloud-setup",
      "dblab-daily-agent",
      "postgres-migrations",
      "postgres-operations",
      "postgres-query-tuning",
      "postgres-schema-design",
      "postgres-testing",
    ]);
    expect(OPT_IN_SKILLS).toEqual(["postgres-hacking"]);
    expect(ALL_SKILLS).toContain("postgres-hacking");
    expect(ALL_SKILLS).toHaveLength(DEFAULT_SKILLS.length + OPT_IN_SKILLS.length);
    for (const [skill, files] of Object.entries(BUNDLED_SKILL_FILES)) {
      expect(BUNDLED_SKILLS[skill]).toBe(files["SKILL.md"]);
      for (const [relPath, content] of Object.entries(files)) {
        const diskPath = path.join(skillsRoot, skill, ...relPath.split("/"));
        expect(content).toBe(fs.readFileSync(diskPath, "utf8"));
      }
    }
  });
  test("fallback global default installs core bundle and is idempotent", () => {
    const env = sandbox();
    const result = runSkills("install", {}, env);
    expect(result.scope).toBe("global");
    expect(result.skills).toEqual([...DEFAULT_SKILLS]);
    expect(result.skills).not.toContain("postgres-hacking");
    expect(result.targets.every((t) => t.status === "installed")).toBe(true);
    expect(result.agents).toEqual(["claude", "universal"]);
    expect(result.installed).toEqual(expectedDefaultPaths(env.home, [".claude/skills", ".agents/skills"]));
    expect(fs.existsSync(path.join(env.home, ".claude/skills/postgres-hacking"))).toBe(false);
    expect(fs.readFileSync(path.join(env.home, ".claude/skills/postgresai/SKILL.md"), "utf8")).toBe(canonical);
    for (const skill of DEFAULT_SKILLS) {
      for (const [relPath, content] of Object.entries(BUNDLED_SKILL_FILES[skill])) {
        expect(fs.readFileSync(path.join(env.home, ".claude/skills", skill, ...relPath.split("/")), "utf8")).toBe(content);
      }
    }
    const skillTime = fs.statSync(result.installed[0]).mtimeMs;
    const refPath = path.join(env.home, ".claude/skills/postgres-migrations/references/batched-backfills.md");
    const refTime = fs.statSync(refPath).mtimeMs;
    const second = runSkills("install", {}, env);
    expect(second.installed).toEqual([]);
    expect(second.skipped).toEqual(result.installed);
    expect(fs.statSync(result.installed[0]).mtimeMs).toBe(skillTime);
    expect(fs.statSync(refPath).mtimeMs).toBe(refTime);
  });
  for (const [agent, relative] of Object.entries({ claude: ".claude/skills", antigravity: ".gemini/config/skills", agy: ".gemini/config/skills", codex: ".codex/skills", cursor: ".cursor/skills", opencode: ".config/opencode/skills", universal: ".agents/skills" })) {
    test(`explicit ${agent} global path`, () => {
      const env = sandbox();
      expect(runSkills("install", { agent, global: true }, env).installed).toEqual(expectedDefaultPaths(env.home, [relative]));
    });
  }
  test("OpenCode project install, list and remove use the shared path", () => {
    const env = sandbox();
    const options = { agent: "opencode", project: true };
    const expected = expectedDefaultPaths(env.cwd, [".agents/skills"]);
    expect(runSkills("install", options, env).installed).toEqual(expected);
    expect(fs.readFileSync(path.join(env.cwd, ".agents/skills/postgresai/SKILL.md"), "utf8")).toBe(canonical);
    const listed = runSkills("list", options, env);
    expect(listed.targets.filter((t) => DEFAULT_SKILLS.includes(t.skill)).every((t) => t.status === "installed")).toBe(true);
    expect(listed.targets.find((t) => t.skill === "postgres-hacking")?.status).toBe("missing");
    expect(runSkills("remove", options, env).removed).toEqual(expected);
    for (const file of expected) expect(fs.existsSync(file)).toBe(false);
    expect(fs.readdirSync(env.home)).toEqual([]);
  });
  test("project all deduplicates shared paths and leaves home untouched", () => {
    const env = sandbox();
    const result = runSkills("install", { agent: "all,agy,codex", project: true }, env);
    expect(result.installed).toHaveLength(3 * DEFAULT_SKILLS.length);
    expect(result.targets.find((t) => t.path.includes(".agents"))?.agents).toEqual(["antigravity", "codex", "opencode", "universal"]);
    expect(fs.readdirSync(env.home)).toEqual([]);
  });
  test("dry-run creates nothing and includes exact paths", () => {
    const env = sandbox();
    const result = runSkills("install", { agent: "all", dryRun: true }, env);
    expect(result.dry_run).toBe(true);
    expect(result.targets).toHaveLength(6 * DEFAULT_SKILLS.length);
    expect(result.installed).toEqual([]);
    expect(fs.readdirSync(env.home)).toEqual([]);
  });
  test("list missing/installed/different; preserves edits by default and replaces atomically with --force", () => {
    const env = sandbox();
    expect(runSkills("list", {}, env).targets.every((t) => t.status === "missing")).toBe(true);
    const file = runSkills("install", { agent: "claude", skill: "postgresai" }, env).installed[0];
    expect(runSkills("list", { skill: "postgresai" }, env).targets[0].status).toBe("installed");
    fs.writeFileSync(file, "user edit");
    const inode = fs.statSync(file).ino;
    expect(runSkills("list", { skill: "postgresai" }, env).targets[0].status).toBe("different");
    // Re-install without --force preserves user-modified SKILL.md.
    const preserved = runSkills("install", { skill: "postgresai" }, env);
    expect(preserved.errors).toEqual([]);
    expect(preserved.preserved).toEqual([file]);
    expect(preserved.updated).toEqual([]);
    expect(preserved.installed).toEqual([]);
    expect(preserved.targets[0].status).toBe("preserved");
    expect(preserved.targets[0].preserved).toEqual(["SKILL.md"]);
    expect(fs.readFileSync(file, "utf8")).toBe("user edit");
    expect(fs.statSync(file).ino).toBe(inode);
    // Re-install with --force replaces atomically.
    const forced = runSkills("install", { skill: "postgresai", force: true }, env);
    expect(forced.updated).toEqual([file]);
    expect(forced.preserved).toEqual([]);
    expect(fs.readFileSync(file, "utf8")).toBe(canonical);
    expect(fs.statSync(file).ino).not.toBe(inode);
    expect(fs.readdirSync(path.dirname(file)).sort()).toEqual([MANIFEST_FILE, "SKILL.md"]);
  });
  test("remove respects scope, dry run and absent paths", () => {
    const env = sandbox();
    const global = runSkills("install", { agent: "all" }, env);
    const project = runSkills("install", { agent: "all", project: true }, env);
    expect(runSkills("remove", { agent: "all", project: true, dryRun: true }, env).removed).toEqual([]);
    expect(project.installed.every(fs.existsSync)).toBe(true);
    const removed = runSkills("remove", { agent: "all", project: true }, env);
    expect(removed.removed).toHaveLength(3 * DEFAULT_SKILLS.length);
    expect(removed.targets.every((t) => t.status === "missing")).toBe(true);
    expect(project.installed.some(fs.existsSync)).toBe(false);
    expect(global.installed.every(fs.existsSync)).toBe(true);
    expect(runSkills("remove", { agent: "all", project: true }, env).skipped).toHaveLength(3 * ALL_SKILLS.length);
  });
});

describe("multi-file extraction and opt-in selection", () => {
  test("selectSkills handles default, --all, --include-hacking, comma-separated, and conflicts", () => {
    expect(selectSkills({})).toEqual([...DEFAULT_SKILLS]);
    expect(selectSkills({}, "list")).toEqual([...ALL_SKILLS]);
    expect(selectSkills({}, "remove")).toEqual([...ALL_SKILLS]);
    expect(selectSkills({ all: true })).toEqual([...ALL_SKILLS]);
    expect(selectSkills({ includeHacking: true })).toEqual([...ALL_SKILLS]);
    expect(selectSkills({ skill: " postgres-hacking " })).toEqual(["postgres-hacking"]);
    expect(selectSkills({ skill: "postgres-migrations, postgres-testing, postgres-migrations" })).toEqual(["postgres-migrations", "postgres-testing"]);
    expect(() => selectSkills({ skill: "postgresai", all: true })).toThrow("not both");
    expect(() => selectSkills({ skill: "postgresai", includeHacking: true })).toThrow("not both");
  });
  test("opt-in postgres-hacking installs via --skill, --all, and --include-hacking", () => {
    const env = sandbox();
    const onlyHacking = runSkills("install", { agent: "claude", skill: "postgres-hacking" }, env);
    expect(onlyHacking.skills).toEqual(["postgres-hacking"]);
    expect(onlyHacking.installed).toEqual([path.join(env.home, ".claude/skills/postgres-hacking/SKILL.md")]);
    for (const [relPath, content] of Object.entries(BUNDLED_SKILL_FILES["postgres-hacking"])) {
      expect(fs.readFileSync(path.join(env.home, ".claude/skills/postgres-hacking", ...relPath.split("/")), "utf8")).toBe(content);
    }
    expect(fs.existsSync(path.join(env.home, ".claude/skills/postgres-migrations"))).toBe(false);

    const envAll = sandbox();
    const allResult = runSkills("install", { agent: "claude", all: true }, envAll);
    expect(allResult.skills).toEqual([...ALL_SKILLS]);
    expect(allResult.installed).toHaveLength(ALL_SKILLS.length);
    expect(fs.existsSync(path.join(envAll.home, ".claude/skills/postgres-hacking/references/committer-ready-patches.md"))).toBe(true);

    const envHacking = sandbox();
    const incResult = runSkills("install", { agent: "claude", includeHacking: true }, envHacking);
    expect(incResult.skills).toEqual([...ALL_SKILLS]);
    expect(incResult.installed).toHaveLength(ALL_SKILLS.length);
    // Plain remove (without --all) removes opt-in skills too, leaving nothing behind.
    expect(runSkills("remove", { agent: "claude" }, envHacking).removed).toHaveLength(ALL_SKILLS.length);
    expect(fs.existsSync(path.join(envHacking.home, ".claude/skills/postgres-hacking"))).toBe(false);
  });
  test("multi-file skill detects missing or modified reference file and repairs atomically", () => {
    const env = sandbox();
    const opts = { agent: "claude", skill: "postgres-migrations" };
    const installed = runSkills("install", opts, env);
    expect(installed.errors).toEqual([]);
    const skillDir = path.join(env.home, ".claude/skills/postgres-migrations");
    const refFile = path.join(skillDir, "references/batched-backfills.md");
    const untouchedRef = path.join(skillDir, "references/foreign-keys-safe.md");
    const untouchedMtime = fs.statSync(untouchedRef).mtimeMs;

    // Modify one reference file -> list reports different, remove refuses, install preserves without --force and repairs atomically with --force.
    fs.writeFileSync(refFile, "edited reference");
    const oldInode = fs.statSync(refFile).ino;
    expect(runSkills("list", opts, env).targets[0].status).toBe("different");
    const refusedRemove = runSkills("remove", opts, env);
    expect(refusedRemove.errors).toHaveLength(1);
    expect(refusedRemove.errors[0].message).toContain("Preserving modified references/batched-backfills.md");
    expect(fs.readFileSync(refFile, "utf8")).toBe("edited reference");

    const preserved = runSkills("install", opts, env);
    expect(preserved.errors).toEqual([]);
    expect(preserved.preserved).toEqual([path.join(skillDir, "SKILL.md")]);
    expect(preserved.updated).toEqual([]);
    expect(fs.readFileSync(refFile, "utf8")).toBe("edited reference");

    const repaired = runSkills("install", { ...opts, force: true }, env);
    expect(repaired.errors).toEqual([]);
    expect(repaired.updated).toEqual([path.join(skillDir, "SKILL.md")]);
    expect(fs.readFileSync(refFile, "utf8")).toBe(BUNDLED_SKILL_FILES["postgres-migrations"]["references/batched-backfills.md"]);
    expect(fs.statSync(refFile).ino).not.toBe(oldInode);
    expect(fs.statSync(untouchedRef).mtimeMs).toBe(untouchedMtime);

    // Delete one reference file -> list reports different, remove cleans up remaining unmodified files.
    fs.unlinkSync(refFile);
    expect(runSkills("list", opts, env).targets[0].status).toBe("different");
    const removed = runSkills("remove", opts, env);
    expect(removed.errors).toEqual([]);
    expect(removed.removed).toEqual([path.join(skillDir, "SKILL.md")]);
    expect(fs.existsSync(skillDir)).toBe(false);
  });
  test("multi-file skill protects references/ extras, temp files, and symlinks", () => {
    const env = sandbox();
    const opts = { agent: "claude", skill: "postgres-testing" };
    runSkills("install", opts, env);
    const skillDir = path.join(env.home, ".claude/skills/postgres-testing");
    const refsDir = path.join(skillDir, "references");

    // Extra file inside references/ blocks remove.
    const extra = path.join(refsDir, "my-notes.md");
    fs.writeFileSync(extra, "keep");
    expect(runSkills("remove", opts, env).errors[0].message).toContain("non-bundled");
    expect(fs.existsSync(path.join(skillDir, "SKILL.md"))).toBe(true);
    fs.unlinkSync(extra);

    // Fresh temp file inside references/ blocks remove; stale temp file is cleaned on remove.
    const temp = path.join(refsDir, ".testing-ddl-locks.md.12345678-1234-1234-1234-123456789abc.tmp");
    fs.writeFileSync(temp, "active");
    expect(runSkills("remove", opts, env).errors).toHaveLength(1);
    fs.utimesSync(temp, new Date(0), new Date(0));
    expect(runSkills("remove", { ...opts, dryRun: true }, env).errors).toEqual([]);
    expect(fs.existsSync(temp)).toBe(true);
    expect(runSkills("remove", opts, env).removed).toEqual([path.join(skillDir, "SKILL.md")]);
    expect(fs.existsSync(skillDir)).toBe(false);

    // Symlinked references/ blocks install before writing SKILL.md.
    fs.mkdirSync(skillDir, { recursive: true });
    fs.symlinkSync(env.cwd, refsDir);
    const badInstall = runSkills("install", opts, env);
    expect(badInstall.targets[0].status).toBe("symlink");
    expect(badInstall.errors).toHaveLength(1);
    expect(fs.existsSync(path.join(skillDir, "SKILL.md"))).toBe(false);
    expect(fs.readdirSync(env.cwd)).toEqual([]);
  });
  test("multi-file directory link works while bare SKILL.md link is refused", () => {
    const env = sandbox();
    const opts = { agent: "claude,universal", skill: "postgres-operations" };
    const shared = runSkills("install", { agent: "universal", skill: "postgres-operations" }, env).installed[0];
    const claudeDir = path.join(env.home, ".claude/skills/postgres-operations");
    fs.mkdirSync(path.dirname(claudeDir), { recursive: true });
    fs.symlinkSync(path.dirname(shared), claudeDir);
    const linkedInstall = runSkills("install", opts, env);
    expect(linkedInstall.errors).toEqual([]);
    expect(linkedInstall.targets[0].status).toBe("linked");
    expect(runSkills("list", opts, env).targets[0].status).toBe("linked");

    // Replace directory link with a bare SKILL.md file symlink -> refused for multi-file skill.
    fs.unlinkSync(claudeDir);
    fs.mkdirSync(claudeDir, { recursive: true });
    fs.symlinkSync(shared, path.join(claudeDir, "SKILL.md"));
    const refused = runSkills("install", opts, env);
    expect(refused.targets[0].status).toBe("symlink");
    expect(refused.errors).toHaveLength(1);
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
      expect(result.installed).toEqual(expectedDefaultPaths(env.home, [".claude/skills", ".agents/skills"]));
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
        const result = runSkills(action, { agent: "claude", skill: "postgresai" }, env);
        expect(result.targets[0].status).toBe("symlink");
        expect(result.errors).toHaveLength(action === "list" ? 0 : 1);
        expect(fs.readdirSync(env.cwd)).toEqual([]);
      });
    }
  }
  test("unsafe second target is refused while healthy target proceeds", () => {
    const env = sandbox(); fs.symlinkSync(env.cwd, path.join(env.home, ".codex"));
    const result = runSkills("install", { agent: "claude,codex" }, env);
    expect(result.errors).toHaveLength(DEFAULT_SKILLS.length);
    expect(result.installed).toHaveLength(DEFAULT_SKILLS.length);
    expect(fs.readFileSync(path.join(env.home, ".claude/skills/postgresai/SKILL.md"), "utf8")).toBe(canonical);
  });
  test("remove refuses extras and preserves managed file", () => {
    const env = sandbox(); const file = runSkills("install", { agent: "claude", skill: "postgresai" }, env).installed[0];
    fs.writeFileSync(path.join(path.dirname(file), "notes.md"), "keep me");
    expect(runSkills("remove", { agent: "claude", skill: "postgresai" }, env).errors[0].message).toContain("non-bundled");
    expect(fs.readFileSync(file, "utf8")).toBe(canonical);
  });
  test("modified removal is refused while healthy targets are removed", () => {
    const env = sandbox(); const files = runSkills("install", { agent: "claude,universal", skill: "postgresai" }, env).installed;
    fs.writeFileSync(files[0], "my edits");
    const result = runSkills("remove", { agent: "claude,universal", skill: "postgresai" }, env);
    expect(result.errors[0].message).toContain("Preserving modified");
    expect(result.removed).toEqual([files[1]]);
    expect(fs.readFileSync(files[0], "utf8")).toBe("my edits");
  });
  test("stale regular temp files cleaned on removal, not dry-run", () => {
    const env = sandbox(); const file = runSkills("install", { agent: "claude", skill: "postgresai" }, env).installed[0];
    const temp = path.join(path.dirname(file), ".SKILL.md.12345678-1234-1234-1234-123456789abc.tmp");
    fs.writeFileSync(temp, "orphan"); fs.utimesSync(temp, new Date(0), new Date(0));
    expect(runSkills("remove", { agent: "claude", skill: "postgresai", dryRun: true }, env).errors).toEqual([]);
    expect(fs.existsSync(temp)).toBe(true);
    expect(runSkills("remove", { agent: "claude", skill: "postgresai" }, env).removed).toEqual([file]);
    expect(fs.existsSync(path.dirname(file))).toBe(false);
  });
  for (const kind of ["fresh", "symlink"] as const) {
    test(`preserve ${kind} temp files on removal`, () => {
      const env = sandbox(); const file = runSkills("install", { agent: "claude", skill: "postgresai" }, env).installed[0];
      const temp = path.join(path.dirname(file), ".SKILL.md.12345678-1234-1234-1234-123456789abc.tmp");
      if (kind === "fresh") fs.writeFileSync(temp, "active"); else fs.symlinkSync(file, temp);
      expect(runSkills("remove", { agent: "claude", skill: "postgresai" }, env).errors).toHaveLength(1);
      expect(fs.readFileSync(file, "utf8")).toBe(canonical);
    });
  }
  test("SKILL.md directory and file ancestor are refused", () => {
    const env = sandbox(); fs.mkdirSync(path.join(env.home, ".claude/skills/postgresai/SKILL.md"), { recursive: true });
    expect(runSkills("install", { agent: "claude", skill: "postgresai" }, env).errors[0].message).toContain("regular file");
    fs.writeFileSync(path.join(env.home, ".codex"), "keep");
    expect(runSkills("install", { agent: "codex", skill: "postgresai" }, env).errors[0].message).toContain("directory");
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
      expect(value.skills).toEqual([...DEFAULT_SKILLS]);
      expect(value.installed).toHaveLength((args.includes("--project") ? 3 : 6) * DEFAULT_SKILLS.length);
      expect(value.installed.filter((f: string) => f.includes("/postgresai/")).every((file: string) => fs.readFileSync(file, "utf8") === canonical)).toBe(true);
      expect(result.stderr).toBe("");
    });
  }
  test("CLI supports --skill, --all, and --include-hacking across levels", () => {
    const env = sandbox();
    const hacking = cli(env, ["skills", "install", "--skill", "postgres-hacking", "--agent", "claude", "--json"]);
    expect(hacking.status).toBe(0);
    expect(JSON.parse(hacking.stdout).skills).toEqual(["postgres-hacking"]);
    expect(fs.existsSync(path.join(env.home, ".claude/skills/postgres-hacking/references/minimal-reproducers.md"))).toBe(true);

    const multi = cli(env, ["skills", "-s", "postgres-migrations", "install", "-s", "postgres-testing", "-a", "claude", "--json"]);
    expect(multi.status).toBe(0);
    expect(JSON.parse(multi.stdout).skills).toEqual(["postgres-migrations", "postgres-testing"]);

    const allEnv = sandbox();
    const allInstall = cli(allEnv, ["skills", "--all", "-a", "claude", "--json"]);
    expect(allInstall.status).toBe(0);
    expect(JSON.parse(allInstall.stdout).skills).toEqual([...ALL_SKILLS]);
    const allList = cli(allEnv, ["skills", "list", "--all", "-a", "claude", "--json"]);
    expect(allList.status).toBe(0);
    expect(JSON.parse(allList.stdout).targets.every((t: { status: string }) => t.status === "installed")).toBe(true);
    const allRemove = cli(allEnv, ["skills", "uninstall", "--all", "-a", "claude", "--json"]);
    expect(allRemove.status).toBe(0);
    expect(JSON.parse(allRemove.stdout).removed).toHaveLength(ALL_SKILLS.length);

    const incEnv = sandbox();
    const incInstall = cli(incEnv, ["skills", "install", "--include-hacking", "-a", "claude", "--json"]);
    expect(incInstall.status).toBe(0);
    expect(JSON.parse(incInstall.stdout).skills).toEqual([...ALL_SKILLS]);

    const conflict = cli(sandbox(), ["skills", "install", "--all", "--skill", "postgresai", "--json"]);
    expect(conflict.status).toBe(1);
    expect(JSON.parse(conflict.stdout).error).toContain("not both");
  });
  test("dry run, list and remove JSON lifecycle", () => {
    const env = sandbox();
    const dry = cli(env, ["skills", "--dry-run", "--json"]);
    expect(dry.status).toBe(0); expect(JSON.parse(dry.stdout).dry_run).toBe(true);
    expect(fs.readdirSync(env.home)).toEqual([]);
    expect(cli(env, ["skills", "-p", "-a", "all", "--json"]).status).toBe(0);
    const list = cli(env, ["skills", "list", "-p", "-a", "all", "--json"]);
    const listTargets = JSON.parse(list.stdout).targets as { skill: string; status: string }[];
    expect(listTargets.filter((t) => DEFAULT_SKILLS.includes(t.skill)).every((t) => t.status === "installed")).toBe(true);
    expect(listTargets.filter((t) => t.skill === "postgres-hacking").every((t) => t.status === "missing")).toBe(true);
    expect(JSON.parse(cli(env, ["skills", "--dry-run", "list", "-p", "-a", "all", "--json"]).stdout).dry_run).toBe(false);
    const remove = cli(env, ["skills", "--json", "remove", "-p", "-a", "all"]);
    expect(remove.status).toBe(0); expect(JSON.parse(remove.stdout).removed).toHaveLength(3 * DEFAULT_SKILLS.length);
  });
  test("aliases and transparent preserved/updated output", () => {
    const env = sandbox();
    expect(cli(env, ["skills", "add", "--agent", "claude"]).status).toBe(0);
    const file = path.join(env.home, ".claude/skills/postgresai/SKILL.md");
    fs.writeFileSync(file, "user edit");
    const preserved = cli(env, ["skills", "add", "--agent", "claude"]);
    expect(preserved.status).toBe(0);
    expect(preserved.stdout).toContain("preserved:");
    expect(preserved.stdout).toContain("--force");
    expect(fs.readFileSync(file, "utf8")).toBe("user edit");
    const forced = cli(env, ["skills", "add", "--agent", "claude", "--force"]);
    expect(forced.status).toBe(0);
    expect(forced.stdout).toContain("updated:");
    expect(fs.readFileSync(file, "utf8")).toBe(canonical);
    expect(JSON.parse(cli(env, ["skills", "ls", "--json"]).stdout).targets[0].status).toBe("installed");
    expect(cli(env, ["skills", "rm"]).status).toBe(0);
    expect(cli(env, ["skill", "uninstall"]).status).toBe(0);
  });
  test("skills --uninstall removes bundled skills including postgres-hacking and supports all flags", () => {
    const env = sandbox();
    const installed = cli(env, ["skills", "--all", "--project", "--agent", "claude", "--json"]);
    expect(installed.status).toBe(0);
    const hackingFile = path.join(env.cwd, ".claude/skills/postgres-hacking/SKILL.md");
    const coreFile = path.join(env.cwd, ".claude/skills/postgresai/SKILL.md");
    expect(fs.existsSync(hackingFile)).toBe(true);
    expect(fs.existsSync(coreFile)).toBe(true);

    // Dry-run --uninstall reports action="remove" and would remove text without deleting anything.
    const dryJson = cli(env, ["skills", "--uninstall", "--project", "--agent", "claude", "--dry-run", "--json"]);
    expect(dryJson.status).toBe(0);
    const dryPayload = JSON.parse(dryJson.stdout);
    expect(dryPayload.action).toBe("remove");
    expect(dryPayload.scope).toBe("project");
    expect(dryPayload.dry_run).toBe(true);
    expect(dryPayload.removed).toEqual([]);
    expect(fs.existsSync(hackingFile)).toBe(true);

    const dryText = cli(env, ["skills", "--uninstall", "--project", "--agent", "claude", "--dry-run"]);
    expect(dryText.status).toBe(0);
    expect(dryText.stdout).toContain("would remove:");
    expect(dryText.stdout).not.toContain("would install:");
    expect(dryText.stdout).not.toContain("Ask your agent:");

    // Scoped --skill removal removes only postgres-hacking and keeps core skills.
    const onlyHacking = cli(env, ["skills", "--uninstall", "--project", "--agent", "claude", "--skill", "postgres-hacking", "--json"]);
    expect(onlyHacking.status).toBe(0);
    expect(JSON.parse(onlyHacking.stdout).removed).toEqual([hackingFile]);
    expect(fs.existsSync(hackingFile)).toBe(false);
    expect(fs.existsSync(coreFile)).toBe(true);

    // Re-install postgres-hacking, then plain --uninstall cleans up all bundled skills including postgres-hacking.
    expect(cli(env, ["skills", "--project", "--agent", "claude", "--skill", "postgres-hacking", "--json"]).status).toBe(0);
    expect(fs.existsSync(hackingFile)).toBe(true);
    const full = cli(env, ["skills", "--uninstall", "--project", "--agent", "claude", "--json"]);
    expect(full.status).toBe(0);
    const fullPayload = JSON.parse(full.stdout);
    expect(fullPayload.action).toBe("remove");
    expect(fullPayload.removed).toHaveLength(ALL_SKILLS.length);
    expect(fs.existsSync(hackingFile)).toBe(false);
    expect(fs.existsSync(coreFile)).toBe(false);

    // Works with the singular `skill` alias too and rejects conflicting subcommand.
    expect(cli(env, ["skill", "--uninstall", "--project", "--agent", "claude", "--json"]).status).toBe(0);
    const badCombo = cli(env, ["skills", "--uninstall", "install", "--project", "--agent", "claude", "--json"]);
    expect(badCombo.status).toBe(1);
    expect(JSON.parse(badCombo.stdout).error).toContain("Cannot combine --uninstall");
    expect(fs.existsSync(coreFile)).toBe(false);
  });
  test("linked Claude skill does not prevent healthy targets and list is successful", () => {
    const env = sandbox();
    fs.mkdirSync(path.join(env.home, ".claude/skills"), { recursive: true });
    fs.symlinkSync("../../.agents/skills/postgresai", path.join(env.home, ".claude/skills/postgresai"));
    const install = cli(env, ["skills", "postgresai", "--agent", "claude,universal", "--json"]);
    expect(install.status).toBe(1);
    expect(JSON.parse(install.stdout).installed).toHaveLength(1);
    const listed = cli(env, ["skills", "ls", "postgresai", "--agent", "claude,universal", "--json"]);
    expect(listed.status).toBe(0);
    expect(JSON.parse(listed.stdout).targets.map((t: {status: string}) => t.status)).toEqual(["linked", "installed"]);
    expect(JSON.parse(listed.stdout).skipped).toEqual([]);
    const removed = cli(env, ["skills", "rm", "postgresai", "--agent", "claude,universal", "--json"]);
    expect(removed.status).toBe(0);
    expect(JSON.parse(removed.stdout).removed).toHaveLength(1);
    expect(fs.lstatSync(path.join(env.home, ".claude/skills/postgresai")).isSymbolicLink()).toBe(true);
  });
  test("text output supplies paths, file counts, and opt-in note without pushy init prompt", () => {
    const result = cli(sandbox(), ["skills", "--dry-run"]);
    expect(result.status).toBe(0); expect(result.stdout).toContain("would install:");
    expect(result.stdout).toContain("files)");
    expect(result.stdout).not.toContain("npx pgai init");
    const installed = cli(sandbox(), ["skills"]);
    expect(installed.status).toBe(0);
    expect(installed.stdout).toContain("Opt-in skills available: postgres-hacking");
    expect(installed.stdout).not.toContain("npx pgai init");
    expect(installed.stdout).not.toContain("Ask your agent:");
  });
  // Each CLI invocation group gets its own normal test budget. Combining all
  // 16 subprocesses in one test exceeded 5s on CI even when every command worked.
  for (const [name, args] of [
    ["root options", ["skills", "postgresai", "-a", "Claude", "-a", "CURSOR"]],
    ["options across levels", ["skills", "-a", "Claude", "install", "postgresai", "-a", "CURSOR"]],
  ] as const) {
    test(`repeated agents and case folding: ${name}`, () => {
      const result = cli(sandbox(), [...args, "--json"]);
      expect(result.status).toBe(0);
      expect(JSON.parse(result.stdout).agents).toEqual(["claude", "cursor"]);
    });
  }
  for (const action of ["install", "add", "list", "ls", "remove", "rm", "uninstall"]) {
    test(`optional skill validation: ${action}`, () => {
      expect(cli(sandbox(), ["skills", action, "postgresai", "--json"]).status).toBe(0);
      const bad = cli(sandbox(), ["skills", action, "../bad", "--json"]);
      expect(bad.status).toBe(1);
      expect(JSON.parse(bad.stdout).error).toContain("Unknown bundled skill");
    });
  }
  test("no pushy init prompt on installs; list help omits dry-run", () => {
    const env = sandbox();
    const first = cli(env, ["skills"]);
    expect(first.status).toBe(0);
    expect(first.stdout).not.toContain("npx pgai init");
    expect(first.stdout).not.toContain("Ask your agent:");
    expect(cli(env, ["skills", "--dry-run"]).stdout).not.toContain("npx pgai init");
    expect(cli(env, ["skills"]).stdout).not.toContain("npx pgai init");
    expect(cli(env, ["skills", "list", "--help"]).stdout).not.toContain("--dry-run");
    fs.symlinkSync(env.cwd, path.join(env.home, ".cursor"));
    const failed = cli(env, ["skills", "-a", "cursor"]);
    expect(failed.status).toBe(1);
    expect(failed.stdout).not.toContain("npx pgai init");
    const listed = cli(env, ["skills", "list", "-a", "cursor", "--json"]);
    expect(JSON.parse(listed.stdout).skipped).toEqual([]);
  });
  test("existing shared skill migrates successfully without touching link", () => {
    const env = sandbox();
    runSkills("install", { agent: "universal", skill: "postgresai" }, env);
    fs.mkdirSync(path.join(env.home, ".claude/skills"), { recursive: true });
    const link = path.join(env.home, ".claude/skills/postgresai");
    fs.symlinkSync("../../.agents/skills/postgresai", link);
    const result = cli(env, ["skills", "postgresai", "--json"]);
    expect(result.status).toBe(0);
    expect(JSON.parse(result.stdout).targets[0].status).toBe("linked");
    expect(fs.lstatSync(link).isSymbolicLink()).toBe(true);
    expect(cli(env, ["skills", "postgresai", "-a", "claude", "--json"]).status).toBe(1);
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
      runSkills("remove", { agent: "claude", skill: "postgresai", dryRun: true }, env);
      expect(fs.existsSync(dir)).toBe(true);
      const result = runSkills("remove", { agent: "claude", skill: "postgresai" }, env);
      expect(result.errors).toEqual([]); expect(result.removed).toEqual([]);
      expect(result.targets[0].status).toBe("missing");
      expect(fs.existsSync(dir)).toBe(unrelated);
    });
  }
  test("linked destination failure propagates and scoped selection is enforced", () => {
    const env = sandbox();
    const file = runSkills("install", { agent: "universal", skill: "postgresai" }, env).installed[0];
    fs.writeFileSync(file, "user edits");
    const link = path.join(env.home, ".claude/skills/postgresai");
    fs.mkdirSync(path.dirname(link), { recursive: true }); fs.symlinkSync(path.dirname(file), link);
    const result = runSkills("remove", { agent: "claude,universal", skill: "postgresai" }, env);
    expect(result.errors).toHaveLength(2);
    expect(fs.readFileSync(file, "utf8")).toBe("user edits");
    expect(runSkills("install", { agent: "claude", skill: "postgresai" }, env).errors).toHaveLength(1);
  });
  test("file links to selected targets work; escaped targets and symlinked bases do not", () => {
    const env = sandbox();
    const shared = runSkills("install", { agent: "universal", skill: "postgresai" }, env).installed[0];
    const file = path.join(env.home, ".claude/skills/postgresai/SKILL.md");
    fs.mkdirSync(path.dirname(file), { recursive: true }); fs.symlinkSync(shared, file);
    expect(runSkills("install", { agent: "claude,universal", skill: "postgresai" }, env).errors).toEqual([]);
    expect(runSkills("list", { agent: "claude,universal", skill: "postgresai" }, env).targets[0].status).toBe("linked");
    fs.unlinkSync(file); fs.symlinkSync(env.cwd, file);
    expect(runSkills("install", { agent: "claude,universal", skill: "postgresai" }, env).errors).toHaveLength(1);
    fs.unlinkSync(file); fs.rmdirSync(path.dirname(file)); fs.rmdirSync(path.dirname(path.dirname(file)));
    fs.rmdirSync(path.join(env.home, ".claude"));
    fs.symlinkSync(path.join(env.home, ".agents"), path.join(env.home, ".claude"));
    expect(runSkills("install", { agent: "claude,universal", skill: "postgresai" }, env).errors).toHaveLength(1);
    const outside = path.join(path.dirname(env.home), "outside");
    fs.unlinkSync(path.join(env.home, ".claude")); fs.mkdirSync(path.join(outside, "skills"), { recursive: true });
    fs.symlinkSync(outside, path.join(env.home, ".claude")); fs.symlinkSync(path.dirname(shared), path.join(outside, "skills/postgresai"));
    const escaped = runSkills("install", { agent: "claude,universal", skill: "postgresai" }, env);
    expect(escaped.errors).toHaveLength(1); expect(escaped.targets[0].status).toBe("symlink");
  });
  test("case insensitive AGY and default detection", () => {
    const env = sandbox();
    expect(runSkills("list", { agent: " AGY " }, env).agents).toEqual(["antigravity"]);
    fs.mkdirSync(path.join(env.home, ".codex"));
    expect(runSkills("install", {}, env).agents).toEqual(["codex"]);
  });
});

describe("registerSkillsCommand in-process CLI behavior", () => {
  function runCmd(env: SkillsEnvironment, args: string[]) {
    const stdout: string[] = [];
    const stderr: string[] = [];
    const origLog = console.log;
    const origError = console.error;
    const origCwd = process.cwd();
    const origHome = process.env.HOME;
    const origUserProfile = process.env.USERPROFILE;
    const origPath = process.env.PATH;
    const origExitCode = process.exitCode;
    const homedirSpy = spyOn(os, "homedir").mockReturnValue(env.home);
    try {
      process.env.HOME = env.home;
      process.env.USERPROFILE = env.home;
      process.env.PATH = env.path;
      process.chdir(env.cwd);
      expect(fs.realpathSync(os.homedir())).toBe(env.home);
      process.exitCode = 0;
      console.log = (...values: unknown[]) => { stdout.push(values.map(String).join(" ")); };
      console.error = (...values: unknown[]) => { stderr.push(values.map(String).join(" ")); };
      const program = new Command();
      program.exitOverride();
      registerSkillsCommand(program);
      program.parse(["node", "pgai", ...args]);
      return {
        exitCode: process.exitCode ?? 0,
        stdout: stdout.join("\n"),
        stderr: stderr.join("\n"),
      };
    } finally {
      homedirSpy.mockRestore();
      console.log = origLog;
      console.error = origError;
      process.chdir(origCwd);
      if (origHome === undefined) delete process.env.HOME; else process.env.HOME = origHome;
      if (origUserProfile === undefined) delete process.env.USERPROFILE; else process.env.USERPROFILE = origUserProfile;
      if (origPath === undefined) delete process.env.PATH; else process.env.PATH = origPath;
      process.exitCode = origExitCode;
    }
  }

  test("text output covers install, unchanged, dry-run update, real update, list, linked, and remove", () => {
    const env = sandbox();

    // Dry-run install on empty home: shows would install, multi-file note, no opt-in/next-step hints.
    const dryInstall = runCmd(env, ["skills", "--dry-run", "-a", "claude"]);
    expect(dryInstall.exitCode).toBe(0);
    expect(dryInstall.stdout).toContain("PostgresAI skills -- global (dry run)");
    expect(dryInstall.stdout).toContain("would install:");
    expect(dryInstall.stdout).toContain("files)");
    expect(dryInstall.stdout).not.toContain("Opt-in skills available:");
    expect(dryInstall.stdout).not.toContain("Ask your agent:");

    // Real install: shows installed and opt-in hint, without pushy pgai init prompt.
    const install = runCmd(env, ["skills", "-a", "claude"]);
    expect(install.exitCode).toBe(0);
    expect(install.stdout).toContain("PostgresAI skills -- global");
    expect(install.stdout).toContain("installed:");
    expect(install.stdout).toContain("Opt-in skills available: postgres-hacking (install with --include-hacking, --skill postgres-hacking, or --all).");
    expect(install.stdout).not.toContain("npx pgai init");
    expect(install.stdout).not.toContain("Ask your agent:");

    // Second install: reports unchanged without pushy prompt.
    const second = runCmd(env, ["skills", "install", "-a", "claude"]);
    expect(second.exitCode).toBe(0);
    expect(second.stdout).toContain("unchanged:");
    expect(second.stdout).not.toContain("npx pgai init");

    // List with --dry-run (forced false) shows opt-in hint because postgres-hacking is missing.
    const listed = runCmd(env, ["skills", "--dry-run", "list", "-a", "claude"]);
    expect(listed.exitCode).toBe(0);
    expect(listed.stdout).not.toContain("(dry run)");
    expect(listed.stdout).toContain("installed:");
    expect(listed.stdout).toContain("missing:");
    expect(listed.stdout).toContain("Opt-in skills available: postgres-hacking");

    // Modify one skill -> dry-run reports "would preserve:", install preserves, --force dry-run reports "would update:", --force install reports "updated:".
    const pgaiFile = path.join(env.home, ".claude/skills/postgresai/SKILL.md");
    fs.writeFileSync(pgaiFile, "user custom content");
    const dryPreserve = runCmd(env, ["skills", "install", "postgresai", "-a", "claude", "--dry-run"]);
    expect(dryPreserve.exitCode).toBe(0);
    expect(dryPreserve.stdout).toContain("would preserve:");
    expect(dryPreserve.stdout).toContain("--force");
    const preserved = runCmd(env, ["skills", "add", "postgresai", "-a", "claude"]);
    expect(preserved.exitCode).toBe(0);
    expect(preserved.stdout).toContain("preserved:");
    expect(preserved.stdout).toContain("--force");
    expect(fs.readFileSync(pgaiFile, "utf8")).toBe("user custom content");
    const dryUpdate = runCmd(env, ["skills", "install", "postgresai", "-a", "claude", "--dry-run", "--force"]);
    expect(dryUpdate.exitCode).toBe(0);
    expect(dryUpdate.stdout).toContain("would update:");
    const updated = runCmd(env, ["skills", "add", "postgresai", "-a", "claude", "--force"]);
    expect(updated.exitCode).toBe(0);
    expect(updated.stdout).toContain("updated:");
    expect(fs.readFileSync(pgaiFile, "utf8")).toBe(canonical);

    // Linked skill renders "linked:" in text mode.
    runSkills("install", { agent: "universal", skill: "postgresai" }, env);
    fs.rmSync(path.dirname(pgaiFile), { recursive: true, force: true });
    fs.symlinkSync("../../.agents/skills/postgresai", path.dirname(pgaiFile));
    const linked = runCmd(env, ["skills", "ls", "postgresai", "-a", "claude", "-a", "universal"]);
    expect(linked.exitCode).toBe(0);
    expect(linked.stdout).toContain("linked:");

    // Dry-run remove reports "would remove:"; real remove reports "removed:".
    const dryRemove = runCmd(env, ["skills", "remove", "postgres-migrations", "-a", "claude", "--dry-run"]);
    expect(dryRemove.exitCode).toBe(0);
    expect(dryRemove.stdout).toContain("would remove:");
    const removed = runCmd(env, ["skills", "rm", "postgres-migrations", "-a", "claude"]);
    expect(removed.exitCode).toBe(0);
    expect(removed.stdout).toContain("removed:");
  });

  test("suppresses PostgresAI prompt when --skill excludes postgresai and omits opt-in hint when all installed", () => {
    const env = sandbox();
    const onlyMigrations = runCmd(env, ["skills", "-s", "postgres-migrations", "install", "-s", "postgres-testing", "-p", "-a", "claude"]);
    expect(onlyMigrations.exitCode).toBe(0);
    expect(onlyMigrations.stdout).toContain("PostgresAI skills -- project");
    expect(onlyMigrations.stdout).toContain("installed:");
    expect(onlyMigrations.stdout).not.toContain("Ask your agent:");
    expect(onlyMigrations.stdout).not.toContain("Opt-in skills available:");

    // Installing with --all suppresses opt-in hint; subsequent list also sees no missing opt-in skills.
    const allInstall = runCmd(env, ["skills", "--all", "-p", "-a", "claude"]);
    expect(allInstall.exitCode).toBe(0);
    expect(allInstall.stdout).not.toContain("Opt-in skills available:");
    expect(allInstall.stdout).not.toContain("npx pgai init");
    expect(allInstall.stdout).not.toContain("Ask your agent:");
    const allList = runCmd(env, ["skills", "list", "-p", "-a", "claude"]);
    expect(allList.exitCode).toBe(0);
    expect(allList.stdout).not.toContain("Opt-in skills available:");

    // Re-running plain default install when postgres-hacking is already installed also omits the opt-in hint.
    const reinstallWithHackingPresent = runCmd(env, ["skills", "-p", "-a", "claude"]);
    expect(reinstallWithHackingPresent.exitCode).toBe(0);
    expect(reinstallWithHackingPresent.stdout).not.toContain("Opt-in skills available:");

    // --include-hacking also suppresses opt-in hint and supports JSON output.
    const incJson = runCmd(env, ["skills", "--include-hacking", "-p", "-a", "claude", "--json"]);
    expect(incJson.exitCode).toBe(0);
    expect(JSON.parse(incJson.stdout).skills).toEqual([...ALL_SKILLS]);
  });

  test("reports target errors and thrown errors in both text and JSON modes", () => {
    const env = sandbox();
    fs.symlinkSync(env.cwd, path.join(env.home, ".cursor"));

    // Per-target symlink error in text mode sets exitCode=1 and prints status/path/error without hints.
    const targetErrText = runCmd(env, ["skills", "postgresai", "-a", "cursor"]);
    expect(targetErrText.exitCode).toBe(1);
    expect(targetErrText.stdout).toContain("symlink:");
    expect(targetErrText.stdout).toContain("Refusing symlink");
    expect(targetErrText.stdout).not.toContain("Opt-in skills available:");
    expect(targetErrText.stdout).not.toContain("Ask your agent:");

    // Per-target symlink error in JSON mode sets exitCode=1 and returns structured errors.
    const targetErrJson = runCmd(env, ["skills", "postgresai", "-a", "cursor", "--json"]);
    expect(targetErrJson.exitCode).toBe(1);
    expect(JSON.parse(targetErrJson.stdout).errors).toHaveLength(1);

    // Thrown validation error in text mode logs to stderr and sets exitCode=1.
    const badAgentText = runCmd(env, ["skills", "-a", "invalid-agent"]);
    expect(badAgentText.exitCode).toBe(1);
    expect(badAgentText.stderr).toContain("Error: Unknown agent 'invalid-agent'");

    // Thrown validation error in JSON mode prints JSON { error } to stdout and sets exitCode=1.
    const conflictJson = runCmd(env, ["skills", "-g", "install", "-p", "--json"]);
    expect(conflictJson.exitCode).toBe(1);
    expect(JSON.parse(conflictJson.stdout).error).toContain("either --global or --project");
  });

  test("root --uninstall flag removes all skills including postgres-hacking with dry-run, skill filter, and text/JSON output", () => {
    const env = sandbox();
    const installed = runCmd(env, ["skills", "--all", "-a", "claude"]);
    expect(installed.exitCode).toBe(0);
    const hackingDir = path.join(env.home, ".claude/skills/postgres-hacking");
    const coreDir = path.join(env.home, ".claude/skills/postgresai");
    expect(fs.existsSync(hackingDir)).toBe(true);
    expect(fs.existsSync(coreDir)).toBe(true);

    // Dry-run --uninstall formats "would remove:" and omits install/opt-in hints.
    const dryUninstall = runCmd(env, ["skills", "--uninstall", "-a", "claude", "--dry-run"]);
    expect(dryUninstall.exitCode).toBe(0);
    expect(dryUninstall.stdout).toContain("PostgresAI skills -- global (dry run)");
    expect(dryUninstall.stdout).toContain("would remove:");
    expect(dryUninstall.stdout).not.toContain("Opt-in skills available:");
    expect(dryUninstall.stdout).not.toContain("Ask your agent:");
    expect(fs.existsSync(hackingDir)).toBe(true);

    // Targeted --uninstall --skill removes only the selected skill.
    const partial = runCmd(env, ["skills", "--uninstall", "-a", "claude", "--skill", "postgres-hacking"]);
    expect(partial.exitCode).toBe(0);
    expect(partial.stdout).toContain("removed:");
    expect(partial.stdout).not.toContain("Ask your agent:");
    expect(fs.existsSync(hackingDir)).toBe(false);
    expect(fs.existsSync(coreDir)).toBe(true);

    // Re-install all, then --uninstall cleans up every bundled skill including postgres-hacking.
    expect(runCmd(env, ["skills", "--include-hacking", "-a", "claude"]).exitCode).toBe(0);
    expect(fs.existsSync(hackingDir)).toBe(true);
    const removedAll = runCmd(env, ["skills", "--uninstall", "-a", "claude"]);
    expect(removedAll.exitCode).toBe(0);
    expect(removedAll.stdout).toContain("removed:");
    expect(removedAll.stdout).not.toContain("Opt-in skills available:");
    expect(removedAll.stdout).not.toContain("Ask your agent:");
    expect(fs.existsSync(hackingDir)).toBe(false);
    expect(fs.existsSync(coreDir)).toBe(false);

    // Project scope + JSON mode and conflicting subcommand guard.
    const projJson = runCmd(env, ["skills", "--uninstall", "-p", "-a", "claude", "--json"]);
    expect(projJson.exitCode).toBe(0);
    const parsed = JSON.parse(projJson.stdout);
    expect(parsed.action).toBe("remove");
    expect(parsed.scope).toBe("project");
    expect(parsed.skills).toEqual([...ALL_SKILLS]);

    const badSubcmd = runCmd(env, ["skills", "--uninstall", "list", "-a", "claude"]);
    expect(badSubcmd.exitCode).toBe(1);
    expect(badSubcmd.stderr).toContain("Error: Cannot combine --uninstall with 'list'");
  });

  test("CLI preserves user-edited SKILL.md without --force, overwrites with --force, and never prints npx pgai init", () => {
    const env = sandbox();
    const first = runCmd(env, ["skills", "install", "postgresai", "-a", "claude"]);
    expect(first.exitCode).toBe(0);
    expect(first.stdout).not.toContain("npx pgai init");
    const file = path.join(env.home, ".claude/skills/postgresai/SKILL.md");
    fs.writeFileSync(file, "custom team prompt");

    const preserved = runCmd(env, ["skills", "postgresai", "-a", "claude"]);
    expect(preserved.exitCode).toBe(0);
    expect(preserved.stdout).toContain("preserved:");
    expect(preserved.stdout).toContain("pass --force to overwrite");
    expect(preserved.stdout).not.toContain("npx pgai init");
    expect(fs.readFileSync(file, "utf8")).toBe("custom team prompt");

    // Parent-level --force before subcommand also overwrites.
    const forced = runCmd(env, ["skills", "--force", "install", "postgresai", "-a", "claude"]);
    expect(forced.exitCode).toBe(0);
    expect(forced.stdout).toContain("updated:");
    expect(forced.stdout).not.toContain("npx pgai init");
    expect(fs.readFileSync(file, "utf8")).toBe(canonical);
  });

  test("CLI upgrade updates unmodified older bundled file and prunes stale dropped file so remove exits 0", () => {
    const env = sandbox();
    expect(runCmd(env, ["skills", "install", "postgres-migrations", "-a", "claude"]).exitCode).toBe(0);
    const skillDir = path.join(env.home, ".claude/skills/postgres-migrations");
    const skillFile = path.join(skillDir, "SKILL.md");
    const staleRel = "references/legacy/dropped-guide.md";
    const stalePath = path.join(skillDir, ...staleRel.split("/"));
    const oldSkillContent = "# old v1 bundled skill\n";
    const staleContent = "# old dropped reference\n";

    fs.mkdirSync(path.dirname(stalePath), { recursive: true });
    fs.writeFileSync(skillFile, oldSkillContent);
    fs.writeFileSync(stalePath, staleContent);
    const manifestPath = path.join(skillDir, MANIFEST_FILE);
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as Record<string, string>;
    manifest["SKILL.md"] = sha256(oldSkillContent);
    manifest[staleRel] = sha256(staleContent);
    fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2));

    // Re-install without --force upgrades old bundled file and prunes unmodified stale file + empty subdir.
    const upgraded = runCmd(env, ["skills", "install", "postgres-migrations", "-a", "claude"]);
    expect(upgraded.exitCode).toBe(0);
    expect(upgraded.stdout).toContain("updated:");
    expect(fs.readFileSync(skillFile, "utf8")).toBe(BUNDLED_SKILLS["postgres-migrations"]);
    expect(fs.existsSync(stalePath)).toBe(false);
    expect(fs.existsSync(path.dirname(stalePath))).toBe(false);
    const nextManifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as Record<string, string>;
    expect(nextManifest[staleRel]).toBeUndefined();
    expect(nextManifest["SKILL.md"]).toBe(sha256(BUNDLED_SKILLS["postgres-migrations"]));

    // Subsequent remove succeeds cleanly with exit 0 and deletes skill directory.
    const removed = runCmd(env, ["skills", "remove", "postgres-migrations", "-a", "claude"]);
    expect(removed.exitCode).toBe(0);
    expect(removed.stdout).toContain("removed:");
    expect(fs.existsSync(skillDir)).toBe(false);
  });
});

describe("manifest upgrades, preservation, and safety edge cases", () => {
  test("preserves pre-existing SKILL.md without manifest unless --force is passed", () => {
    const env = sandbox();
    const skillDir = path.join(env.home, ".claude/skills/postgresai");
    const file = path.join(skillDir, "SKILL.md");
    fs.mkdirSync(skillDir, { recursive: true });
    fs.writeFileSync(file, "hand-crafted local skill");

    const preserved = runSkills("install", { agent: "claude", skill: "postgresai" }, env);
    expect(preserved.errors).toEqual([]);
    expect(preserved.preserved).toEqual([file]);
    expect(preserved.installed).toEqual([]);
    expect(fs.readFileSync(file, "utf8")).toBe("hand-crafted local skill");
    expect(fs.existsSync(path.join(skillDir, MANIFEST_FILE))).toBe(false);

    const forced = runSkills("install", { agent: "claude", skill: "postgresai", force: true }, env);
    expect(forced.errors).toEqual([]);
    expect(forced.updated).toEqual([file]);
    expect(fs.readFileSync(file, "utf8")).toBe(canonical);
    expect(fs.existsSync(path.join(skillDir, MANIFEST_FILE))).toBe(true);
  });

  test("backfills manifest on identical pre-manifest install without rewriting SKILL.md", () => {
    const env = sandbox();
    const skillDir = path.join(env.home, ".claude/skills/postgresai");
    const file = path.join(skillDir, "SKILL.md");
    fs.mkdirSync(skillDir, { recursive: true });
    fs.writeFileSync(file, canonical);
    const mtime = fs.statSync(file).mtimeMs;

    const result = runSkills("install", { agent: "claude", skill: "postgresai" }, env);
    expect(result.errors).toEqual([]);
    expect(result.skipped).toEqual([file]);
    expect(fs.statSync(file).mtimeMs).toBe(mtime);
    const manifest = JSON.parse(fs.readFileSync(path.join(skillDir, MANIFEST_FILE), "utf8")) as Record<string, string>;
    expect(manifest["SKILL.md"]).toBe(sha256(canonical));
  });

  test("preserves user-edited stale dropped file on upgrade and refuses its deletion on remove", () => {
    const env = sandbox();
    runSkills("install", { agent: "claude", skill: "postgres-migrations" }, env);
    const skillDir = path.join(env.home, ".claude/skills/postgres-migrations");
    const staleRel = "references/dropped.md";
    const stalePath = path.join(skillDir, ...staleRel.split("/"));
    fs.writeFileSync(stalePath, "user customized dropped file");
    const manifestPath = path.join(skillDir, MANIFEST_FILE);
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as Record<string, string>;
    manifest[staleRel] = sha256("original dropped content");
    fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2));

    // Also delete one current ref so install has real work to do alongside preserving the edited stale file.
    const refFile = path.join(skillDir, "references/batched-backfills.md");
    fs.unlinkSync(refFile);
    const upgraded = runSkills("install", { agent: "claude", skill: "postgres-migrations" }, env);
    expect(upgraded.errors).toEqual([]);
    expect(fs.existsSync(refFile)).toBe(true);
    expect(fs.readFileSync(stalePath, "utf8")).toBe("user customized dropped file");

    // Remove refuses to delete the user-edited dropped file.
    const removed = runSkills("remove", { agent: "claude", skill: "postgres-migrations" }, env);
    expect(removed.errors).toHaveLength(1);
    expect(removed.errors[0].message).toContain(`Preserving modified ${staleRel}`);
    expect(fs.readFileSync(stalePath, "utf8")).toBe("user customized dropped file");
  });

  test("remove directly cleans unmodified older bundled file and unmodified stale dropped file", () => {
    const env = sandbox();
    runSkills("install", { agent: "claude", skill: "postgres-migrations" }, env);
    const skillDir = path.join(env.home, ".claude/skills/postgres-migrations");
    const skillFile = path.join(skillDir, "SKILL.md");
    const staleRel = "references/old-ref.md";
    const stalePath = path.join(skillDir, ...staleRel.split("/"));
    fs.writeFileSync(skillFile, "older v1 skill");
    fs.writeFileSync(stalePath, "older dropped ref");
    const manifestPath = path.join(skillDir, MANIFEST_FILE);
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as Record<string, string>;
    manifest["SKILL.md"] = sha256("older v1 skill");
    manifest[staleRel] = sha256("older dropped ref");
    fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2));

    const removed = runSkills("remove", { agent: "claude", skill: "postgres-migrations" }, env);
    expect(removed.errors).toEqual([]);
    expect(removed.removed).toEqual([skillFile]);
    expect(fs.existsSync(skillDir)).toBe(false);
  });

  test("handles corrupt manifest safely, refuses symlinked manifest, and cleans leftover manifest on remove", () => {
    const env = sandbox();
    const skillDir = path.join(env.home, ".claude/skills/postgresai");
    const file = path.join(skillDir, "SKILL.md");
    const manifestPath = path.join(skillDir, MANIFEST_FILE);
    runSkills("install", { agent: "claude", skill: "postgresai" }, env);

    // Corrupt JSON manifest degrades safely: user edit is still preserved.
    fs.writeFileSync(manifestPath, "{not valid json");
    fs.writeFileSync(file, "edited with corrupt manifest");
    const preserved = runSkills("install", { agent: "claude", skill: "postgresai" }, env);
    expect(preserved.errors).toEqual([]);
    expect(preserved.preserved).toEqual([file]);
    expect(fs.readFileSync(file, "utf8")).toBe("edited with corrupt manifest");

    // Non-object JSON manifest also degrades safely.
    fs.writeFileSync(manifestPath, "[]");
    expect(runSkills("install", { agent: "claude", skill: "postgresai" }, env).preserved).toEqual([file]);

    // Leftover manifest after manual SKILL.md deletion is tidied on remove.
    fs.unlinkSync(file);
    const cleaned = runSkills("remove", { agent: "claude", skill: "postgresai" }, env);
    expect(cleaned.errors).toEqual([]);
    expect(cleaned.skipped).toEqual([file]);
    expect(fs.existsSync(skillDir)).toBe(false);

    // Symlinked manifest is refused.
    fs.mkdirSync(skillDir, { recursive: true });
    fs.symlinkSync(path.join(env.cwd, "outside.json"), manifestPath);
    const bad = runSkills("install", { agent: "claude", skill: "postgresai" }, env);
    expect(bad.targets[0].status).toBe("symlink");
    expect(bad.errors).toHaveLength(1);
  });
});
