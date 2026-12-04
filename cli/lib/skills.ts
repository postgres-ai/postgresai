/** Offline installation of the skills bundled in this CLI. */
import * as fs from "node:fs";
import * as path from "node:path";
import * as os from "node:os";
import { randomUUID } from "node:crypto";
import { Command, Option } from "commander";
import { BUNDLED_SKILLS } from "./skills-embedded";

const AGENTS = {
  claude: { home: ".claude", global: ".claude/skills", project: ".claude/skills", bin: "claude" },
  antigravity: { home: ".gemini", global: ".gemini/config/skills", project: ".agents/skills", bin: "agy" },
  codex: { home: ".codex", global: ".codex/skills", project: ".agents/skills", bin: "codex" },
  cursor: { home: ".cursor", global: ".cursor/skills", project: ".cursor/skills", bin: "cursor" },
  universal: { home: ".agents", global: ".agents/skills", project: ".agents/skills", bin: "" },
} as const;
export type Agent = keyof typeof AGENTS;
export type SkillsAction = "install" | "list" | "remove";
export interface SkillsOptions { global?: boolean; project?: boolean; agent?: string; dryRun?: boolean; json?: boolean }
export interface SkillsEnvironment { home: string; cwd: string; path: string }
interface Target { skill: string; agents: Agent[]; path: string; status: "installed" | "missing" | "different" | "symlink" | "error"; error?: string }

function stat(file: string): fs.Stats | undefined {
  try { return fs.lstatSync(file); } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
}

export function validateSkillName(name: string): void {
  if (!/^[a-z0-9-]+$/.test(name) || !Object.hasOwn(BUNDLED_SKILLS, name)) {
    throw new Error(`Unknown bundled skill: ${name}`);
  }
}

export function detectAgents(env: SkillsEnvironment): Agent[] {
  const found = (Object.keys(AGENTS) as Agent[]).filter((agent) => {
    const spec = AGENTS[agent];
    const directories = agent === "antigravity"
      ? [".gemini/antigravity-cli", ".gemini/config", ".gemini/antigravity"] : [spec.home];
    for (const dir of directories) {
      try { if (fs.statSync(path.join(env.home, dir)).isDirectory()) return true; } catch { /* optional */ }
    }
    if (!spec.bin) return false;
    return env.path.split(path.delimiter).filter(Boolean).some((dir) => {
      const extensions = process.platform === "win32" ? ["", ".exe", ".cmd", ".bat"] : [""];
      return extensions.some((ext) => {
        try {
          const file = path.join(dir, spec.bin + ext);
          fs.accessSync(file, fs.constants.X_OK);
          return fs.statSync(file).isFile();
        } catch { return false; }
      });
    });
  });
  return found.length ? found : ["claude", "universal"];
}

function selectAgents(value: string | undefined, env: SkillsEnvironment): Agent[] {
  if (value === undefined) return detectAgents(env);
  const selected = value.split(",").map((s) => s.trim()).map((s) => s === "agy" ? "antigravity" : s);
  for (const name of selected) {
    if (name !== "all" && !Object.hasOwn(AGENTS, name)) {
      throw new Error(`Unknown agent '${name}'. Choose claude, antigravity (agy), codex, cursor, universal, or all.`);
    }
  }
  return [...new Set(selected.flatMap((name) => name === "all" ? Object.keys(AGENTS) as Agent[] : [name as Agent]))];
}

class SymlinkError extends Error {}

/** lstat every existing component, not just the final file (including dangling links). */
function checkPath(file: string): void {
  const absolute = path.resolve(file);
  const root = path.parse(absolute).root;
  let current = root;
  const components = path.relative(root, absolute).split(path.sep);
  for (const [index, component] of components.entries()) {
    current = path.join(current, component);
    const info = stat(current);
    if (!info) continue;
    if (info.isSymbolicLink()) throw new SymlinkError(`Refusing symlink: ${current}. Use --agent universal for the shared path, or remove the symlink explicitly.`);
    if (index < components.length - 1 ? !info.isDirectory() : !info.isFile()) {
      throw new Error(`Expected ${index < components.length - 1 ? "directory" : "regular file"}: ${current}`);
    }
  }
}

/** Only old, regular temp files bearing our exact generated name are safe to clean. */
function removalTemps(directory: string): string[] {
  if (!stat(directory)) return [];
  return fs.readdirSync(directory).filter((name) => name !== "SKILL.md").map((name) => {
    const file = path.join(directory, name);
    const info = stat(file);
    if (!/^\.SKILL\.md\.[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.tmp$/.test(name)
      || !info?.isFile() || info.isSymbolicLink() || Date.now() - info.mtimeMs < 86400000) {
      throw new Error(`Refusing to remove non-bundled or active temporary files in ${directory}; move them out first.`);
    }
    return file;
  });
}

export function runSkills(action: SkillsAction, options: SkillsOptions = {}, env: SkillsEnvironment = {
  home: os.homedir(), cwd: process.cwd(), path: process.env.PATH ?? "",
}) {
  if (options.global && options.project) throw new Error("Choose either --global or --project, not both.");
  const scope = options.project ? "project" : "global";
  const agents = selectAgents(options.agent, env);
  // Home/cwd is the trusted root. Resolve OS aliases (e.g. macOS /tmp) once;
  // destination components below it must never be symlinks.
  const root = fs.realpathSync(scope === "project" ? env.cwd : env.home);
  const byPath = new Map<string, Target>();
  for (const skill of Object.keys(BUNDLED_SKILLS)) {
    validateSkillName(skill);
    for (const agent of agents) {
      const file = path.resolve(root, AGENTS[agent][scope], skill, "SKILL.md");
      const relative = path.relative(root, file);
      if (relative.startsWith("..") || path.isAbsolute(relative)) throw new Error("Skill path escapes its root");
      const existing = byPath.get(file);
      if (existing) { existing.agents.push(agent); continue; }
      byPath.set(file, { skill, agents: [agent], path: file, status: "missing" });
    }
  }
  const targets = [...byPath.values()];
  const result = { action, scope, agents, installed: [] as string[], updated: [] as string[], skipped: [] as string[], removed: [] as string[], errors: [] as { path: string; message: string }[], dry_run: !!options.dryRun, skills: Object.keys(BUNDLED_SKILLS), targets };
  for (const target of targets) {
    const { path: file, skill } = target;
    try {
      checkPath(file);
      target.status = !stat(file) ? "missing" : fs.readFileSync(file, "utf8") === BUNDLED_SKILLS[skill] ? "installed" : "different";
      if (action === "list") continue;
      if (action === "remove" && target.status === "different") {
        throw new Error(`Preserving modified SKILL.md: ${file}. Remove it manually only if you intend to discard your changes.`);
      }
      const staleTemps = action === "remove" ? removalTemps(path.dirname(file)) : [];
      if ((action === "install" && target.status === "installed")
        || (action === "remove" && target.status === "missing" && !stat(path.dirname(file)))) {
        result.skipped.push(file); continue;
      }
      if (options.dryRun) continue;
      checkPath(file);
      if (action === "install") {
        fs.mkdirSync(path.dirname(file), { recursive: true });
        checkPath(file);
        const temp = path.join(path.dirname(file), `.SKILL.md.${randomUUID()}.tmp`);
        try {
          fs.writeFileSync(temp, BUNDLED_SKILLS[skill], { flag: "wx", mode: 0o644 });
          checkPath(file);
          fs.renameSync(temp, file);
        } finally {
          // Cleanup must never replace the original write/rename error.
          try { fs.unlinkSync(temp); } catch { /* already renamed or inaccessible */ }
        }
        if (target.status === "different") result.updated.push(file);
        result.installed.push(file);
        target.status = "installed";
      } else {
        // Revalidate extras and paths immediately before deleting, never recurse.
        const currentTemps = removalTemps(path.dirname(file));
        if (currentTemps.some((temp) => !staleTemps.includes(temp))) throw new Error(`Directory changed during removal: ${path.dirname(file)}; retry.`);
        checkPath(file);
        for (const temp of currentTemps) fs.unlinkSync(temp);
        if (stat(file)) fs.unlinkSync(file);
        fs.rmdirSync(path.dirname(file));
        result.removed.push(file);
        target.status = "missing";
      }
    } catch (error) {
      target.error = error instanceof Error ? error.message : String(error);
      if (error instanceof SymlinkError) target.status = "symlink";
      else if (target.status === "missing") target.status = "error";
      result.skipped.push(file);
      // Listing a link is useful status, not a failed mutation.
      if (action !== "list" || !(error instanceof SymlinkError)) result.errors.push({ path: file, message: target.error });
    }
  }
  return result;
}

export function registerSkillsCommand(program: Command): void {
  const command = program.command("skills").alias("skill").description("install bundled PostgresAI agent skills (offline, no login)");
  function configure(cmd: Command, action: SkillsAction) {
    cmd.addOption(new Option("-g, --global", "use home-directory agent paths (default)"))
      .addOption(new Option("-p, --project", "use current-directory project paths"))
      .option("-a, --agent <agents>", "comma-separated claude, antigravity/agy, codex, cursor, universal, all (default: auto-detect)")
      .option("--dry-run", "show paths without writing")
      .option("--json", "output machine-readable JSON")
      .action((_opts, cmd: Command) => {
        const opts = cmd.optsWithGlobals<SkillsOptions>();
        try {
          const result = runSkills(action, opts);
          if (result.errors.length) process.exitCode = 1;
          if (opts.json) { console.log(JSON.stringify(result)); return; }
          console.log(`PostgresAI skills — ${result.scope}${result.dry_run ? " (dry run)" : ""}`);
          for (const target of result.targets) {
            if (target.error) { console.log(`${target.status}: ${target.path} — ${target.error}`); continue; }
            const status = action === "list" ? target.status : result.skipped.includes(target.path) ? "unchanged" : result.dry_run ? `would ${action === "install" && target.status === "different" ? "update" : action}` : action === "install" ? result.updated.includes(target.path) ? "updated" : "installed" : "removed";
            console.log(`${status}: ${target.path} (${target.agents.join(", ")})`);
          }
          if (action === "install") console.log('Ask your agent: "Check my Postgres with PostgresAI" or run "npx pgai init".');
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          if (opts.json) console.log(JSON.stringify({ error: message }));
          else console.error(`Error: ${message}`);
          process.exitCode = 1;
        }
      });
  }
  configure(command, "install");
  for (const action of ["install", "list", "remove"] as const) {
    const aliases = action === "install" ? ["add"] : action === "list" ? ["ls"] : ["rm", "uninstall"];
    configure(command.command(action).aliases(aliases).description(`${action} bundled skills`), action);
  }
}
