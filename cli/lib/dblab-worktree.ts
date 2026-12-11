/**
 * Git branch / worktree / PR ↔ DBLab branch binding (G2, database-lab#825).
 *
 * A repo-local mapping in `.dblab/branches.json` at the MAIN worktree's root,
 * so every `git worktree` of one repo sees the same bindings:
 *
 *   { "version": 1, "bindings": [ { git_branch, worktree_path, pr_number,
 *     dblab_branch, clone_id, ... } ] }
 *
 * `resolveBinding` answers "which DBLab branch/clone belongs to where I am":
 * this worktree first, then this git branch, then this PR. Git state comes
 * from `git rev-parse` through an injectable runner (tests use a fake).
 *
 * The file holds names and ids only, never credentials, so it may be
 * committed; most teams will gitignore it.
 */

import * as fs from "fs";
import * as path from "path";
import { execFileSync } from "child_process";
import { validationError } from "./dblab-exit-codes";

export const BINDINGS_FILE_VERSION = 1;
export const BINDINGS_DIR = ".dblab";
export const BINDINGS_FILE = "branches.json";

export interface BranchBinding {
  git_branch: string;
  worktree_path: string;
  pr_number: number | null;
  dblab_branch: string;
  clone_id: string | null;
  /** Optional Cloud project the branch/clone lives on. */
  project: string | null;
  /** Optional normalized direct-engine origin (e.g. `https://dblab.example.com`) the branch/clone lives on. */
  engine_origin?: string | null;
  created_at: string;
  updated_at: string;
}

export interface BindingsFile {
  version: number;
  bindings: BranchBinding[];
}

export interface GitContext {
  /** Root of the current worktree. */
  worktreePath: string;
  /** Root of the main worktree (where `.dblab/` lives). */
  repoRoot: string;
  /** Current branch, or null on a detached HEAD. */
  gitBranch: string | null;
  /** PR/MR number from CI env, if any. */
  prNumber: number | null;
}

export type GitRunner = (args: string[], cwd: string) => string;

export const defaultGitRunner: GitRunner = (args, cwd) =>
  execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();

/** PR/MR number from GitHub Actions / GitLab CI / generic env. */
export function prNumberFromEnv(env: Record<string, string | undefined> = process.env): number | null {
  const candidates = [
    env.PGAI_PR_NUMBER,
    env.PR_NUMBER,
    env.CI_MERGE_REQUEST_IID,
    env.GITHUB_REF?.match(/^refs\/pull\/(\d+)\//)?.[1],
  ];
  for (const c of candidates) {
    if (c && /^\d+$/.test(c.trim())) return Number(c.trim());
  }
  return null;
}

export function detectGitContext(
  cwd: string = process.cwd(),
  run: GitRunner = defaultGitRunner,
  env: Record<string, string | undefined> = process.env
): GitContext {
  let worktreePath: string;
  try {
    worktreePath = run(["rev-parse", "--show-toplevel"], cwd);
  } catch {
    throw validationError("not inside a git repository (git rev-parse --show-toplevel failed)", "not_a_git_repo");
  }
  let commonDir = run(["rev-parse", "--git-common-dir"], cwd);
  if (!path.isAbsolute(commonDir)) commonDir = path.resolve(cwd, commonDir);
  // `<main>/.git` for normal repos and worktrees; a bare repo's common dir is itself.
  const repoRoot = path.basename(commonDir) === ".git" ? path.dirname(commonDir) : worktreePath;
  let gitBranch: string | null = run(["rev-parse", "--abbrev-ref", "HEAD"], cwd);
  if (gitBranch === "HEAD") gitBranch = null;
  // CI checks out a detached HEAD; the branch name is in the env.
  if (!gitBranch) {
    gitBranch = env.GITHUB_HEAD_REF || env.CI_MERGE_REQUEST_SOURCE_BRANCH_NAME || env.CI_COMMIT_REF_NAME || null;
  }
  return { worktreePath, repoRoot, gitBranch, prNumber: prNumberFromEnv(env) };
}

export function bindingsPath(repoRoot: string): string {
  return path.join(repoRoot, BINDINGS_DIR, BINDINGS_FILE);
}

export function readBindings(repoRoot: string): BindingsFile {
  const file = bindingsPath(repoRoot);
  if (!fs.existsSync(file)) return { version: BINDINGS_FILE_VERSION, bindings: [] };
  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(file, "utf8"));
  } catch (err) {
    throw validationError(`${file} is not valid JSON: ${(err as Error).message}`, "bindings_corrupt");
  }
  const obj = parsed as Partial<BindingsFile>;
  if (!obj || typeof obj !== "object" || !Array.isArray(obj.bindings)) {
    throw validationError(`${file} has no "bindings" array`, "bindings_corrupt");
  }
  if (typeof obj.version === "number" && obj.version > BINDINGS_FILE_VERSION) {
    throw validationError(`${file} is version ${obj.version}; this CLI reads up to ${BINDINGS_FILE_VERSION} — upgrade pgai`, "bindings_version");
  }
  return { version: BINDINGS_FILE_VERSION, bindings: obj.bindings as BranchBinding[] };
}

/** Atomic write: a reader never sees half a file, two writers never interleave bytes. */
export function writeBindings(repoRoot: string, data: BindingsFile): void {
  const file = bindingsPath(repoRoot);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", { mode: 0o644 });
  fs.renameSync(tmp, file);
}

/** DBLab branch names: letters, digits, `-`, `_`, `.`; up to 128 chars. */
export const DBLAB_BRANCH_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

export function assertDblabBranchName(name: string): void {
  if (!DBLAB_BRANCH_RE.test(name)) {
    throw validationError(
      `invalid DBLab branch name "${name}": use letters, digits, '.', '_' or '-' (max 128, starting with a letter or digit)`,
      "invalid_branch_name"
    );
  }
}

/** `feature/Add-Users` → `feature-add-users`; `pr-42` when only a PR is known. */
export function suggestDblabBranchName(gitBranch: string | null, prNumber: number | null = null): string {
  if (gitBranch) {
    const s = gitBranch.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/-+/g, "-").replace(/^[-._]+|[-._]+$/g, "").slice(0, 128);
    if (s) return s;
  }
  if (prNumber !== null) return `pr-${prNumber}`;
  throw validationError("no git branch (detached HEAD) and no PR number: pass --dblab-branch", "no_branch");
}

export interface BindInput {
  dblabBranch?: string;
  cloneId?: string | null;
  project?: string | null;
  engineOrigin?: string | null;
  prNumber?: number | null;
  /** Override git detection. */
  gitBranch?: string | null;
  worktreePath?: string;
}

export function normalizeBindingEngineOrigin(raw: string): string {
  const trimmed = raw.trim();
  let u: URL;
  try {
    u = new URL(trimmed);
  } catch {
    throw validationError(`invalid engine URL "${trimmed}"`, "invalid_engine_url");
  }
  if (u.protocol !== "http:" && u.protocol !== "https:") {
    throw validationError(`engine URL must be http(s): "${trimmed}"`, "invalid_engine_url");
  }
  if (u.username || u.password) {
    throw validationError("engine URL must not embed credentials; pass --token or DBLAB_TOKEN", "invalid_engine_url");
  }
  return u.origin;
}

const CLONE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

function sameSlot(b: BranchBinding, gitBranch: string, worktreePath: string): boolean {
  return b.git_branch === gitBranch && b.worktree_path === worktreePath;
}

/** Bind (upsert) the current worktree+branch to a DBLab branch. Returns the stored binding. */
export function bindBranch(ctx: GitContext, input: BindInput = {}, now: () => Date = () => new Date()): BranchBinding {
  const gitBranch = input.gitBranch ?? ctx.gitBranch;
  const prNumber = input.prNumber ?? ctx.prNumber;
  if (!gitBranch) {
    throw validationError("detached HEAD: pass --git-branch (or check out a branch) to bind", "no_branch");
  }
  const worktreePath = input.worktreePath ?? ctx.worktreePath;
  const dblabBranch = input.dblabBranch ?? suggestDblabBranchName(gitBranch, prNumber);
  assertDblabBranchName(dblabBranch);
  if (input.cloneId && !CLONE_ID_RE.test(input.cloneId)) {
    throw validationError(`invalid clone id "${input.cloneId}"`, "invalid_clone_id");
  }
  if (prNumber !== null && prNumber !== undefined && (!Number.isInteger(prNumber) || prNumber <= 0)) {
    throw validationError("--pr must be a positive integer", "invalid_pr");
  }
  if (input.project && input.engineOrigin) {
    throw validationError("pass --project or --engine-url, not both", "conflicting_target");
  }
  const file = readBindings(ctx.repoRoot);
  const ts = now().toISOString();
  const idx = file.bindings.findIndex((b) => sameSlot(b, gitBranch, worktreePath));
  const prev = idx >= 0 ? file.bindings[idx] : undefined;
  let project: string | null = prev?.project ?? null;
  let engineOrigin: string | null = prev?.engine_origin ?? null;
  if (input.engineOrigin !== undefined) {
    engineOrigin = input.engineOrigin ? normalizeBindingEngineOrigin(input.engineOrigin) : null;
    if (engineOrigin) project = null;
  } else if (input.project !== undefined) {
    project = input.project ? input.project.trim() || null : null;
    if (project) engineOrigin = null;
  }
  const binding: BranchBinding = {
    git_branch: gitBranch,
    worktree_path: worktreePath,
    pr_number: prNumber ?? prev?.pr_number ?? null,
    dblab_branch: dblabBranch,
    clone_id: input.cloneId !== undefined ? input.cloneId : prev?.clone_id ?? null,
    project,
    engine_origin: engineOrigin,
    created_at: prev?.created_at ?? ts,
    updated_at: ts,
  };
  if (idx >= 0) file.bindings[idx] = binding;
  else file.bindings.push(binding);
  writeBindings(ctx.repoRoot, file);
  return binding;
}

export interface UnbindInput {
  gitBranch?: string;
  prNumber?: number;
  worktreePath?: string;
  /** Remove every binding of this DBLab branch. */
  dblabBranch?: string;
}

/** Remove matching bindings; default is the current worktree+branch. Returns what was removed. */
export function unbindBranch(ctx: GitContext, input: UnbindInput = {}): BranchBinding[] {
  const file = readBindings(ctx.repoRoot);
  let match: (b: BranchBinding) => boolean;
  if (input.dblabBranch) match = (b) => b.dblab_branch === input.dblabBranch;
  else if (input.prNumber !== undefined) match = (b) => b.pr_number === input.prNumber;
  else {
    const gb = input.gitBranch ?? ctx.gitBranch;
    const wt = input.worktreePath ?? ctx.worktreePath;
    if (!gb) throw validationError("detached HEAD: pass --git-branch, --pr or --dblab-branch to unbind", "no_branch");
    match = input.gitBranch && !input.worktreePath ? (b) => b.git_branch === gb : (b) => sameSlot(b, gb, wt);
  }
  const removed = file.bindings.filter(match);
  if (removed.length > 0) {
    file.bindings = file.bindings.filter((b) => !match(b));
    writeBindings(ctx.repoRoot, file);
  }
  return removed;
}

export function listBindings(ctx: Pick<GitContext, "repoRoot">): BranchBinding[] {
  return readBindings(ctx.repoRoot).bindings;
}

export type ResolvedVia = "worktree" | "git_branch" | "pr_number";

/** The binding for where we are: this worktree+branch, then this branch, then this PR. */
export function resolveBinding(ctx: GitContext): { binding: BranchBinding; via: ResolvedVia } | null {
  const all = readBindings(ctx.repoRoot).bindings;
  if (ctx.gitBranch) {
    const exact = all.find((b) => sameSlot(b, ctx.gitBranch!, ctx.worktreePath));
    if (exact) return { binding: exact, via: "worktree" };
  }
  const byWorktree = all.filter((b) => b.worktree_path === ctx.worktreePath);
  if (!ctx.gitBranch && byWorktree.length === 1) return { binding: byWorktree[0], via: "worktree" };
  if (ctx.gitBranch) {
    const byBranch = all.find((b) => b.git_branch === ctx.gitBranch);
    if (byBranch) return { binding: byBranch, via: "git_branch" };
  }
  if (ctx.prNumber !== null) {
    const byPr = all.find((b) => b.pr_number === ctx.prNumber);
    if (byPr) return { binding: byPr, via: "pr_number" };
  }
  return null;
}

export function formatBindingsTable(bindings: BranchBinding[]): string {
  if (bindings.length === 0) return "no bindings (pgai dblab branch bind)";
  const header = ["GIT_BRANCH", "PR", "DBLAB_BRANCH", "CLONE", "WORKTREE"];
  const rows = bindings.map((b) => [b.git_branch, b.pr_number === null ? "-" : `#${b.pr_number}`, b.dblab_branch, b.clone_id ?? "-", b.worktree_path]);
  const widths = header.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i].length)));
  const pad = (cells: string[]) => cells.map((c, i) => (i === cells.length - 1 ? c : c.padEnd(widths[i]))).join("  ");
  return [pad(header), ...rows.map(pad)].join("\n");
}
