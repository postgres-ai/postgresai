/** Offline installation of the skills bundled in this CLI. */
import * as fs from "node:fs";
import * as path from "node:path";
import * as os from "node:os";
import { createHash, randomUUID } from "node:crypto";
import { Command, Option } from "commander";
import { BUNDLED_SKILL_FILES, BUNDLED_SKILLS } from "./skills-embedded";

export const MANIFEST_FILE = ".pgai-manifest.json";

const AGENTS = {
  claude: { home: ".claude", global: ".claude/skills", project: ".claude/skills", bin: "claude" },
  antigravity: { home: ".gemini", global: ".gemini/config/skills", project: ".agents/skills", bin: "agy" },
  codex: { home: ".codex", global: ".codex/skills", project: ".agents/skills", bin: "codex" },
  cursor: { home: ".cursor", global: ".cursor/skills", project: ".cursor/skills", bin: "cursor" },
  opencode: { home: ".config/opencode", global: ".config/opencode/skills", project: ".agents/skills", bin: "opencode" },
  universal: { home: ".agents", global: ".agents/skills", project: ".agents/skills", bin: "" },
} as const;

export const OPT_IN_SKILLS: readonly string[] = ["postgres-hacking"];
const OPT_IN_SKILL_SET = new Set<string>(OPT_IN_SKILLS);
export const ALL_SKILLS: readonly string[] = Object.keys(BUNDLED_SKILL_FILES);
export const DEFAULT_SKILLS: readonly string[] = ALL_SKILLS.filter((name) => !OPT_IN_SKILL_SET.has(name));

export type Agent = keyof typeof AGENTS;
export type SkillsAction = "install" | "list" | "remove";
export interface SkillsOptions {
  global?: boolean;
  project?: boolean;
  agent?: string;
  skill?: string;
  all?: boolean;
  includeHacking?: boolean;
  force?: boolean;
  dryRun?: boolean;
  json?: boolean;
}
export interface SkillsEnvironment { home: string; cwd: string; path: string }
interface Target {
  skill: string;
  agents: Agent[];
  path: string;
  files: string[];
  status: "installed" | "missing" | "different" | "preserved" | "symlink" | "linked" | "error";
  preserved?: string[];
  error?: string;
}

function stat(file: string): fs.Stats | undefined {
  try { return fs.lstatSync(file); } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
}

export function validateSkillName(name: string): void {
  if (!/^[a-z0-9-]+$/.test(name) || !Object.hasOwn(BUNDLED_SKILLS, name) || !Object.hasOwn(BUNDLED_SKILL_FILES, name)) {
    throw new Error(`Unknown bundled skill: ${name}`);
  }
}

export function selectSkills(options: SkillsOptions, action: SkillsAction = "install"): string[] {
  const hasExplicitSkill = options.skill !== undefined;
  const wantAll = Boolean(options.all);
  const wantHacking = Boolean(options.includeHacking);
  if (hasExplicitSkill && (wantAll || wantHacking)) {
    throw new Error("Choose either specific skill(s) or --all/--include-hacking, not both.");
  }
  if (hasExplicitSkill) {
    const parts = options.skill!.split(",");
    const selected: string[] = [];
    for (const part of parts) {
      const name = part.trim();
      validateSkillName(name);
      if (!selected.includes(name)) selected.push(name);
    }
    return selected;
  }
  if (wantAll || action === "list" || action === "remove") return [...ALL_SKILLS];
  if (wantHacking) {
    return ALL_SKILLS.filter((name) => !OPT_IN_SKILL_SET.has(name) || name === "postgres-hacking");
  }
  return [...DEFAULT_SKILLS];
}

export function detectAgents(env: SkillsEnvironment): Agent[] {
  const found = (Object.keys(AGENTS) as Agent[]).filter((agent) => {
    const spec = AGENTS[agent];
    // Dotfile managers may link either OpenCode config ancestor. Do not select
    // a destination that the installer refuses, or suppress the safe fallback.
    // Explicit --agent opencode still reports the ordinary symlink error.
    if (agent === "opencode") {
      try {
        if ([".config", spec.home].some((dir) => stat(path.join(env.home, dir))?.isSymbolicLink())) return false;
      } catch { return false; /* inaccessible or non-directory config ancestor */ }
    }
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
  const selected = value.split(",").map((s) => s.trim().toLowerCase()).map((s) => s === "agy" ? "antigravity" : s);
  for (const name of selected) {
    if (name !== "all" && !Object.hasOwn(AGENTS, name)) {
      throw new Error(`Unknown agent '${name}'. Choose claude, antigravity (agy), codex, cursor, opencode, universal, or all.`);
    }
  }
  return [...new Set(selected.flatMap((name) => name === "all" ? Object.keys(AGENTS) as Agent[] : [name as Agent]))];
}

class SymlinkError extends Error {}

/** lstat every existing component, not just the final file (including dangling links). */
function checkPath(file: string, directory = false): void {
  const absolute = path.resolve(file);
  const root = path.parse(absolute).root;
  let current = root;
  const components = path.relative(root, absolute).split(path.sep);
  for (const [index, component] of components.entries()) {
    current = path.join(current, component);
    const info = stat(current);
    if (!info) continue;
    if (info.isSymbolicLink()) throw new SymlinkError(`Refusing symlink: ${current}. Use --agent universal for the shared path, or remove the symlink explicitly.`);
    if ((directory || index < components.length - 1) ? !info.isDirectory() : !info.isFile()) {
      throw new Error(`Expected ${directory || index < components.length - 1 ? "directory" : "regular file"}: ${current}`);
    }
  }
}

interface BundledFileEntry {
  relPath: string;
  fullPath: string;
  content: string;
}

function sha256(content: string): string {
  return createHash("sha256").update(content, "utf8").digest("hex");
}

function resolveSafeSkillFile(skillDir: string, relPath: string): string {
  const parts = relPath.split("/");
  if (!relPath || relPath === MANIFEST_FILE || relPath.startsWith("/") || relPath.includes("\\") || relPath.includes("\0") || parts.some((p) => !p || p === "." || p === "..")) {
    throw new Error(`Invalid bundled file path: ${relPath}`);
  }
  const fullPath = path.resolve(skillDir, ...parts);
  const relCheck = path.relative(skillDir, fullPath);
  if (!relCheck || relCheck.startsWith("..") || path.isAbsolute(relCheck)) {
    throw new Error("Bundled file path escapes skill directory");
  }
  return fullPath;
}

function getBundledEntries(skillDir: string, skill: string): BundledFileEntry[] {
  const files = BUNDLED_SKILL_FILES[skill];
  return Object.entries(files).map(([relPath, content]) => ({
    relPath,
    fullPath: resolveSafeSkillFile(skillDir, relPath),
    content,
  }));
}

function getRelativeSubdirs(relPaths: string[]): string[] {
  const subdirs = new Set<string>([""]);
  for (const relPath of relPaths) {
    const parts = relPath.split("/");
    for (let i = 1; i < parts.length; i++) {
      subdirs.add(parts.slice(0, i).join("/"));
    }
  }
  return [...subdirs];
}

function checkSkillPaths(skillDir: string, entries: BundledFileEntry[]): void {
  checkPath(skillDir, true);
  checkPath(path.join(skillDir, MANIFEST_FILE));
  for (const { fullPath } of entries) {
    checkPath(fullPath);
  }
}

function readManifest(skillDir: string): Record<string, string> {
  const manifestPath = path.join(skillDir, MANIFEST_FILE);
  checkPath(manifestPath);
  if (!stat(manifestPath)) return {};
  try {
    const parsed = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const manifest: Record<string, string> = {};
    for (const [relPath, hash] of Object.entries(parsed)) {
      if (typeof hash !== "string") continue;
      resolveSafeSkillFile(skillDir, relPath);
      manifest[relPath] = hash;
    }
    return manifest;
  } catch {
    return {};
  }
}

function serializeManifest(manifest: Record<string, string>): string {
  const sorted: Record<string, string> = {};
  for (const key of Object.keys(manifest).sort()) sorted[key] = manifest[key];
  return `${JSON.stringify(sorted, null, 2)}\n`;
}

function writeAtomicFile(fullPath: string, content: string): void {
  const entryDir = path.dirname(fullPath);
  fs.mkdirSync(entryDir, { recursive: true });
  checkPath(fullPath);
  const temp = path.join(entryDir, `.${path.basename(fullPath)}.${randomUUID()}.tmp`);
  try {
    fs.writeFileSync(temp, content, { flag: "wx", mode: 0o644 });
    checkPath(fullPath);
    fs.renameSync(temp, fullPath);
  } finally {
    // Cleanup must never replace the original write/rename error.
    try { fs.unlinkSync(temp); } catch { /* already renamed or inaccessible */ }
  }
}

/** Only old, regular temp files bearing our exact generated name are safe to clean. */
function removalTemps(skillDir: string, relPaths: string[]): string[] {
  if (!stat(skillDir)) return [];
  const expectedFilesByDir = new Map<string, Set<string>>();
  const expectedSubdirsByDir = new Map<string, Set<string>>();
  const ensureDir = (relDir: string) => {
    if (!expectedFilesByDir.has(relDir)) expectedFilesByDir.set(relDir, new Set());
    if (!expectedSubdirsByDir.has(relDir)) expectedSubdirsByDir.set(relDir, new Set());
  };
  ensureDir("");
  for (const relPath of relPaths) {
    const parts = relPath.split("/");
    for (let i = 0; i < parts.length - 1; i++) {
      const parent = parts.slice(0, i).join("/");
      const child = parts[i];
      ensureDir(parent);
      expectedSubdirsByDir.get(parent)!.add(child);
      ensureDir(parts.slice(0, i + 1).join("/"));
    }
    const parent = parts.slice(0, -1).join("/");
    ensureDir(parent);
    expectedFilesByDir.get(parent)!.add(parts[parts.length - 1]);
  }

  const temps: string[] = [];
  for (const relDir of expectedFilesByDir.keys()) {
    const absDir = relDir ? path.join(skillDir, ...relDir.split("/")) : skillDir;
    const dirInfo = stat(absDir);
    if (!dirInfo) continue;
    if (dirInfo.isSymbolicLink()) {
      throw new SymlinkError(`Refusing symlink: ${absDir}. Use --agent universal for the shared path, or remove the symlink explicitly.`);
    }
    if (!dirInfo.isDirectory()) {
      throw new Error(`Expected directory: ${absDir}`);
    }
    const expectedFiles = expectedFilesByDir.get(relDir)!;
    const expectedSubdirs = expectedSubdirsByDir.get(relDir)!;
    for (const name of fs.readdirSync(absDir)) {
      if (expectedFiles.has(name)) continue;
      if (expectedSubdirs.has(name)) {
        const subInfo = stat(path.join(absDir, name));
        if (subInfo?.isSymbolicLink()) {
          throw new SymlinkError(`Refusing symlink: ${path.join(absDir, name)}. Use --agent universal for the shared path, or remove the symlink explicitly.`);
        }
        if (!subInfo?.isDirectory()) {
          throw new Error(`Expected directory: ${path.join(absDir, name)}`);
        }
        continue;
      }
      const file = path.join(absDir, name);
      const info = stat(file);
      const match = /^\.(.+)\.[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.tmp$/.exec(name);
      if (!match || !expectedFiles.has(match[1]) || !info?.isFile() || info.isSymbolicLink() || Date.now() - info.mtimeMs < 86400000) {
        throw new Error(`Refusing to remove non-bundled or active temporary files in ${absDir}; move them out first.`);
      }
      temps.push(file);
    }
  }
  return temps;
}

export function runSkills(action: SkillsAction, options: SkillsOptions = {}, env: SkillsEnvironment = {
  home: os.homedir(), cwd: process.cwd(), path: process.env.PATH ?? "",
}) {
  if (options.global && options.project) throw new Error("Choose either --global or --project, not both.");
  const scope = options.project ? "project" : "global";
  const agents = selectAgents(options.agent, env);
  const skills = selectSkills(options, action);
  // Home/cwd is the trusted root. Resolve OS aliases (e.g. macOS /tmp) once;
  // destination components below it must never be symlinks.
  const root = fs.realpathSync(scope === "project" ? env.cwd : env.home);
  const byPath = new Map<string, Target>();
  for (const skill of skills) {
    validateSkillName(skill);
    const bundledFiles = Object.keys(BUNDLED_SKILL_FILES[skill]);
    for (const agent of agents) {
      const file = path.resolve(root, AGENTS[agent][scope], skill, "SKILL.md");
      const relative = path.relative(root, file);
      if (relative.startsWith("..") || path.isAbsolute(relative)) throw new Error("Skill path escapes its root");
      const existing = byPath.get(file);
      if (existing) { existing.agents.push(agent); continue; }
      byPath.set(file, { skill, agents: [agent], path: file, files: bundledFiles, status: "missing" });
    }
  }
  const targets = [...byPath.values()];
  const result = {
    action,
    scope,
    agents,
    installed: [] as string[],
    updated: [] as string[],
    skipped: [] as string[],
    preserved: [] as string[],
    removed: [] as string[],
    errors: [] as { path: string; message: string }[],
    dry_run: !!options.dryRun,
    skills,
    targets,
  };
  // Only a skill-directory link (or SKILL.md link for single-file skills) whose whole
  // chain resolves to a selected managed destination with no symlink in its own path is
  // eligible. Hops may be outside the root: pgai never writes through the link.
  // Never trust symlinked agent/base directories.
  const linked = new Map<Target, Target>();
  for (const target of targets) {
    try {
      const directory = path.dirname(target.path);
      const isSingleFile = target.files.length === 1;
      const link = stat(directory)?.isSymbolicLink()
        ? directory
        : isSingleFile && stat(target.path)?.isSymbolicLink()
          ? target.path
          : undefined;
      if (!link) continue;
      checkPath(path.dirname(link), true);
      const resolved = fs.realpathSync(link);
      const destination = link === directory ? path.join(resolved, "SKILL.md") : resolved;
      const managed = byPath.get(destination);
      if (!managed || managed === target || managed.skill !== target.skill) continue;
      checkSkillPaths(path.dirname(destination), getBundledEntries(path.dirname(destination), managed.skill));
      linked.set(target, managed);
    } catch { /* ordinary path validation reports unsafe/broken links */ }
  }
  for (const target of targets.filter((target) => !linked.has(target))) {
    const { path: file, skill } = target;
    const skillDir = path.dirname(file);
    try {
      const entries = getBundledEntries(skillDir, skill);
      const manifestPath = path.join(skillDir, MANIFEST_FILE);
      checkSkillPaths(skillDir, entries);
      const prevManifest = readManifest(skillDir);
      const bundledRelSet = new Set(entries.map((entry) => entry.relPath));

      let existingCount = 0;
      let matchingCount = 0;
      let firstModified: { relPath: string; fullPath: string } | undefined;
      const toWrite: BundledFileEntry[] = [];
      const preservedFiles: string[] = [];
      const nextManifest: Record<string, string> = {};

      for (const entry of entries) {
        const prevHash = prevManifest[entry.relPath];
        if (!stat(entry.fullPath)) {
          toWrite.push(entry);
          nextManifest[entry.relPath] = sha256(entry.content);
          continue;
        }
        existingCount++;
        const onDisk = fs.readFileSync(entry.fullPath, "utf8");
        if (onDisk === entry.content) {
          matchingCount++;
          nextManifest[entry.relPath] = sha256(entry.content);
        } else if (prevHash !== undefined && sha256(onDisk) === prevHash) {
          toWrite.push(entry);
          nextManifest[entry.relPath] = sha256(entry.content);
        } else {
          if (!firstModified) firstModified = entry;
          if (options.force) {
            toWrite.push(entry);
            nextManifest[entry.relPath] = sha256(entry.content);
          } else {
            preservedFiles.push(entry.relPath);
            if (prevHash !== undefined) nextManifest[entry.relPath] = prevHash;
          }
        }
      }

      const staleUnmodified: { relPath: string; fullPath: string }[] = [];
      const staleModified: { relPath: string; fullPath: string }[] = [];
      for (const [relPath, prevHash] of Object.entries(prevManifest)) {
        if (bundledRelSet.has(relPath)) continue;
        const fullPath = resolveSafeSkillFile(skillDir, relPath);
        checkPath(fullPath);
        if (!stat(fullPath)) continue;
        existingCount++;
        const onDisk = fs.readFileSync(fullPath, "utf8");
        if (sha256(onDisk) === prevHash) {
          staleUnmodified.push({ relPath, fullPath });
        } else {
          staleModified.push({ relPath, fullPath });
          if (!firstModified) firstModified = { relPath, fullPath };
          nextManifest[relPath] = prevHash;
        }
      }

      target.status = existingCount === 0
        ? "missing"
        : existingCount === entries.length && matchingCount === entries.length && staleUnmodified.length === 0 && staleModified.length === 0
          ? "installed"
          : "different";
      if (action === "list") continue;
      if (action === "remove" && firstModified) {
        throw new Error(`Preserving modified ${firstModified.relPath}: ${firstModified.fullPath}. Remove it manually only if you intend to discard your changes.`);
      }
      const managedRelPaths = [
        ...entries.map((entry) => entry.relPath),
        ...staleUnmodified.map((entry) => entry.relPath),
        ...staleModified.map((entry) => entry.relPath),
      ];
      if (action === "remove" && target.status === "missing") {
        // No managed files: preserve unrelated contents; optionally tidy leftover manifest and empty bundled dirs.
        if (!options.dryRun && stat(skillDir)) {
          if (stat(manifestPath)) {
            checkPath(manifestPath);
            fs.unlinkSync(manifestPath);
          }
          const subdirs = getRelativeSubdirs(managedRelPaths).sort((a, b) => b.length - a.length);
          for (const relDir of subdirs) {
            const absDir = relDir ? path.join(skillDir, ...relDir.split("/")) : skillDir;
            const info = stat(absDir);
            if (info && !info.isSymbolicLink() && info.isDirectory() && fs.readdirSync(absDir).length === 0) {
              checkPath(absDir, true);
              fs.rmdirSync(absDir);
            }
          }
        }
        result.skipped.push(file);
        continue;
      }
      const expectedForRemoval = [...managedRelPaths, MANIFEST_FILE];
      const staleTemps = action === "remove" ? removalTemps(skillDir, expectedForRemoval) : [];
      if (action === "install") {
        const nextManifestContent = serializeManifest(nextManifest);
        const manifestMatches = Boolean(stat(manifestPath)) && fs.readFileSync(manifestPath, "utf8") === nextManifestContent;
        const willMutateContent = toWrite.length > 0 || staleUnmodified.length > 0;
        if (preservedFiles.length > 0) {
          target.preserved = preservedFiles;
          result.preserved.push(file);
        }
        if (!willMutateContent && preservedFiles.length === 0) {
          if (!options.dryRun && !manifestMatches) writeAtomicFile(manifestPath, nextManifestContent);
          result.skipped.push(file);
          continue;
        }
        if (!willMutateContent) {
          target.status = "preserved";
          continue;
        }
        if (options.dryRun) continue;
        checkSkillPaths(skillDir, entries);
        // Write references before SKILL.md so a partial failure never leaves a router pointing at missing refs.
        const writeOrder = [
          ...toWrite.filter((entry) => entry.relPath !== "SKILL.md"),
          ...toWrite.filter((entry) => entry.relPath === "SKILL.md"),
        ];
        for (const entry of writeOrder) {
          writeAtomicFile(entry.fullPath, entry.content);
        }
        if (staleUnmodified.length > 0) {
          for (const stale of staleUnmodified) {
            checkPath(stale.fullPath);
            if (stat(stale.fullPath)) fs.unlinkSync(stale.fullPath);
          }
          const staleDirs = getRelativeSubdirs(staleUnmodified.map((entry) => entry.relPath))
            .filter((dir) => dir !== "")
            .sort((a, b) => b.length - a.length);
          for (const relDir of staleDirs) {
            const absDir = path.join(skillDir, ...relDir.split("/"));
            const info = stat(absDir);
            if (info && !info.isSymbolicLink() && info.isDirectory() && fs.readdirSync(absDir).length === 0) {
              checkPath(absDir, true);
              fs.rmdirSync(absDir);
            }
          }
        }
        if (!manifestMatches) writeAtomicFile(manifestPath, nextManifestContent);
        if (target.status === "different") result.updated.push(file);
        result.installed.push(file);
        if (preservedFiles.length === 0 && staleModified.length === 0) target.status = "installed";
      } else {
        if (options.dryRun) continue;
        // Revalidate extras and paths immediately before deleting, never recurse.
        const currentTemps = removalTemps(skillDir, expectedForRemoval);
        if (currentTemps.some((temp) => !staleTemps.includes(temp))) {
          throw new Error(`Directory changed during removal: ${skillDir}; retry.`);
        }
        checkSkillPaths(skillDir, entries);
        for (const stale of staleUnmodified) checkPath(stale.fullPath);
        for (const temp of currentTemps) fs.unlinkSync(temp);
        for (const entry of entries) {
          if (stat(entry.fullPath)) fs.unlinkSync(entry.fullPath);
        }
        for (const stale of staleUnmodified) {
          if (stat(stale.fullPath)) fs.unlinkSync(stale.fullPath);
        }
        if (stat(manifestPath)) fs.unlinkSync(manifestPath);
        const subdirs = getRelativeSubdirs(managedRelPaths).sort((a, b) => b.length - a.length);
        for (const relDir of subdirs) {
          const absDir = relDir ? path.join(skillDir, ...relDir.split("/")) : skillDir;
          if (stat(absDir)) fs.rmdirSync(absDir);
        }
        result.removed.push(file);
        target.status = "missing";
      }
    } catch (error) {
      target.error = error instanceof Error ? error.message : String(error);
      if (error instanceof SymlinkError) target.status = "symlink";
      else if (target.status === "missing") target.status = "error";
      // Failures are not successful skips, and list never mutates anything.
      // Listing a link is useful status, not a failed mutation.
      if (action !== "list" || !(error instanceof SymlinkError)) result.errors.push({ path: file, message: target.error });
    }
  }
  for (const [target, managed] of linked) {
    target.status = "linked";
    if (managed.error) {
      target.error = `Managed destination failed: ${managed.path}: ${managed.error}`;
      result.errors.push({ path: target.path, message: target.error });
    }
    // User links are always left untouched, including on remove.
  }
  return result;
}

export function registerSkillsCommand(program: Command): void {
  type SkillsCommandOptions = SkillsOptions & { uninstall?: boolean };
  const command = program.command("skills").alias("skill").description("install bundled PostgreSQL and PostgresAI agent skills (offline, no login)");
  function configure(cmd: Command, action: SkillsAction) {
    cmd.argument("[skill]", "bundled skill name (comma-separated; default: core skills)")
      .addOption(new Option("-g, --global", "use home-directory agent paths (default)"))
      .addOption(new Option("-p, --project", "use current-directory project paths"))
      .option("-a, --agent <agents>", "comma-separated claude, antigravity/agy, codex, cursor, opencode, universal, all (repeatable; default: auto-detect)", (value: string, previous?: string) => previous === undefined ? value : `${previous},${value}`)
      .option("-s, --skill <skills>", "comma-separated bundled skill names, e.g. postgres-hacking (repeatable)", (value: string, previous?: string) => previous === undefined ? value : `${previous},${value}`)
      .option("--all", "include opt-in skills (postgres-hacking)")
      .option("--include-hacking", "include the opt-in postgres-hacking skill alongside core skills")
      .option("--json", "output machine-readable JSON")
      .action((skillArg: string | undefined, _opts, cmd: Command) => {
        const parentOpts = cmd === command ? {} : command.opts<SkillsCommandOptions>();
        const localOpts = cmd.opts<SkillsCommandOptions>();
        const opts = cmd.optsWithGlobals<SkillsCommandOptions>();
        const agentValues = [parentOpts.agent, localOpts.agent].filter((value): value is string => value !== undefined);
        opts.agent = agentValues.length ? agentValues.join(",") : undefined;
        const skillValues = [parentOpts.skill, localOpts.skill, skillArg].filter((value): value is string => value !== undefined);
        opts.skill = skillValues.length ? skillValues.join(",") : undefined;
        opts.all = Boolean(parentOpts.all || localOpts.all);
        opts.includeHacking = Boolean(parentOpts.includeHacking || localOpts.includeHacking);
        opts.force = Boolean(parentOpts.force || localOpts.force);
        const effectiveAction: SkillsAction = cmd === command && localOpts.uninstall ? "remove" : action;
        if (effectiveAction === "list") opts.dryRun = false;
        try {
          if (parentOpts.uninstall && action !== "remove") {
            throw new Error(`Cannot combine --uninstall with '${action}'. Use 'pgai skills --uninstall' or 'pgai skills remove'.`);
          }
          const result = runSkills(effectiveAction, opts);
          if (result.errors.length) process.exitCode = 1;
          if (opts.json) { console.log(JSON.stringify(result)); return; }
          console.log(`PostgresAI skills -- ${result.scope}${result.dry_run ? " (dry run)" : ""}`);
          for (const target of result.targets) {
            if (target.error) { console.log(`${target.status}: ${target.path} -- ${target.error}`); continue; }
            const status = target.status === "linked"
              ? "linked"
              : effectiveAction === "list"
                ? target.status
                : result.skipped.includes(target.path)
                  ? "unchanged"
                  : result.dry_run
                    ? effectiveAction === "install" && target.status === "preserved"
                      ? "would preserve"
                      : `would ${effectiveAction === "install" && target.status === "different" ? "update" : effectiveAction}`
                    : effectiveAction === "install"
                      ? result.updated.includes(target.path)
                        ? "updated"
                        : target.status === "preserved"
                          ? "preserved"
                          : "installed"
                      : "removed";
            const fileNote = target.files.length > 1 ? `, ${target.files.length} files` : "";
            const preservedNote = target.preserved?.length
              ? `; preserved ${target.preserved.join(", ")}, pass --force to overwrite`
              : "";
            console.log(`${status}: ${target.path} (${target.agents.join(", ")}${fileNote}${preservedNote})`);
          }
          const shouldCheckOptIn = !opts.all && !opts.includeHacking && !opts.skill && OPT_IN_SKILLS.length > 0;
          const hasUninstalledOptIn = shouldCheckOptIn && (
            effectiveAction === "list"
              ? result.targets.some((t) => OPT_IN_SKILL_SET.has(t.skill) && t.status === "missing")
              : effectiveAction === "install" && !result.dry_run && result.errors.length === 0 && runSkills("list", {
                global: opts.global,
                project: opts.project,
                agent: opts.agent,
                skill: OPT_IN_SKILLS.join(","),
              }).targets.some((t) => OPT_IN_SKILL_SET.has(t.skill) && t.status === "missing")
          );
          if (hasUninstalledOptIn) {
            console.log(`Opt-in skills available: ${OPT_IN_SKILLS.join(", ")} (install with --include-hacking, --skill ${OPT_IN_SKILLS[0]}, or --all).`);
          }
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          if (opts.json) console.log(JSON.stringify({ error: message }));
          else console.error(`Error: ${message}`);
          process.exitCode = 1;
        }
      });
    if (cmd === command) cmd.option("--uninstall", "remove bundled skills (alias for skills remove)");
    if (action === "install") cmd.option("--force", "overwrite user-modified skill files");
    if (action !== "list") cmd.option("--dry-run", "show paths without writing");
  }
  configure(command, "install");
  for (const action of ["install", "list", "remove"] as const) {
    const aliases = action === "install" ? ["add"] : action === "list" ? ["ls"] : ["rm", "uninstall"];
    configure(command.command(action).aliases(aliases).description(`${action} bundled skills`), action);
  }
}
