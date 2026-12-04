/**
 * Monitoring v4 (the postgresai 4.x CLI) replaces this stack with pgai-mon.
 * This CLI knows only the old stack: run on a v4 install, its `mon update`,
 * `mon update-config` and `mon local-install` put the old stack's
 * docker-compose.yml over the v4 one while PGAI_TAG stays 4.x, then fail to
 * pull, and leave the box half-switched (postgresai#572). These helpers tell
 * such an install apart and say what to run instead, without touching it.
 */
import * as fs from "fs";
import * as path from "path";
import * as yaml from "js-yaml";
import { parseEnvValue } from "./util";

/** The service only a v4 compose file defines. */
const PGAI_MON_SERVICE = "pgai-mon";

/** The service whose presence marks a compose file as the old stack's. */
const OLD_STACK_KEYSTONE = "sink-prometheus";

/** A key every old-stack .env sets (since 0.15) and a 4.x .env does not. */
const OLD_STACK_ENV_KEY = "VM_AUTH_USERNAME";

/**
 * The old stack's keys the 4.x local-install drops (OLD_STACK_ENV_KEYS in the
 * 4.x CLI): VM basic auth and the VictoriaMetrics admin-endpoint keys.
 */
const OLD_STACK_ENV_KEYS = [
  OLD_STACK_ENV_KEY,
  "VM_AUTH_PASSWORD",
  "VM_DELETE_AUTH_KEY",
  "VM_SNAPSHOT_AUTH_KEY",
  "VM_FORCE_MERGE_AUTH_KEY",
  "VM_PPROF_AUTH_KEY",
];

const COMPOSE_BACKUP_PREFIX = "docker-compose.yml.bak-";
const ENV_BACKUP_PREFIX = ".env.bak-";

/** Backups are a few KiB: anything larger is not one, and is not read. */
const MAX_BACKUP_BYTES = 1024 * 1024;

/** Where the CLI fetches a version's compose file from (as refreshBundledComposeIfStale does). */
const COMPOSE_URL = "https://gitlab.com/postgres-ai/postgres_ai/-/raw";

/**
 * Does this compose document define `service`? False for anything that is not
 * a parseable compose document with a `services` map.
 */
function composeDefinesService(text: string | null | undefined, service: string): boolean {
  if (!text || !text.trim()) return false;
  let doc: unknown;
  try {
    doc = yaml.load(text);
  } catch {
    return false;
  }
  const services = (doc as { services?: unknown } | null)?.services;
  return !!services && typeof services === "object" && Object.prototype.hasOwnProperty.call(services, service);
}

/** The major version an image tag starts with (`4.0.0-rc.3`, `v4.1.0`), or null when it is not a version. */
function tagMajor(tag: string | null | undefined): number | null {
  const m = /^v?(\d+)\.\d+\.\d+/.exec((tag ?? "").trim());
  return m ? Number(m[1]) : null;
}

/** Does this image tag start with a monitoring v4 (or later) version? */
export function isV4Tag(tag: string | null | undefined): boolean {
  const major = tagMajor(tag);
  return major !== null && major >= 4;
}

/**
 * The tag when it is a whole, plain version (`0.19.0-rc.5`), safe to print in
 * a command; else null.
 */
function versionTag(tag: string | null | undefined): string | null {
  const t = (tag ?? "").trim();
  return /^v?\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(t) ? t : null;
}

/** An old-stack release: a plain version below 4, and not a local dev build (0.0.0-dev). */
function oldStackRelease(tag: string | null | undefined): string | null {
  const t = versionTag(tag);
  return t !== null && !isV4Tag(t) && !/^v?0\.0\.0(?:-|$)/.test(t) ? t : null;
}

/** A value quoted for display: JSON, with DEL and C1 controls escaped too. */
function quoted(s: string | null | undefined): string {
  return JSON.stringify(s ?? null).replace(/[\x7f-\x9f]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

/** A path or name as one shell word: as it is when that is safe, else single-quoted. */
function shellWord(s: string): string {
  return /^[A-Za-z0-9_\/.,:@%+=-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`;
}

/**
 * The compose project name: COMPOSE_PROJECT_NAME when set, else the directory
 * name lower-cased, with every character but [a-z0-9_-] dropped and leading
 * '_' and '-' trimmed (as compose derives it). Null when that is not a valid
 * project name.
 */
function projectName(projectDir: string, explicit: string | null): string | null {
  const name = explicit && explicit.trim()
    ? explicit.trim()
    : path.basename(projectDir).toLowerCase().replace(/[^a-z0-9_-]/g, "").replace(/^[_-]+/, "");
  return /^[a-z0-9][a-z0-9_-]*$/.test(name) ? name : null;
}

/**
 * Does this .env text hold the old stack's keys? The 4.x `mon local-install`
 * drops them when it switches (its `mon update` keeps them); VM_AUTH_USERNAME
 * stands for them all, as every old-stack .env since 0.15 sets it.
 */
function hasOldStackKeys(text: string): boolean {
  return parseEnvValue(text, OLD_STACK_ENV_KEY) !== undefined;
}

/**
 * A backup's mtime and text, read through one descriptor that refuses links
 * and never blocks (a FIFO), so what is checked is what is read; null for
 * anything but a regular file of at most MAX_BACKUP_BYTES.
 */
function readBackup(file: string): { mtime: number; text: string } | null {
  let fd: number;
  try {
    fd = fs.openSync(file, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW | fs.constants.O_NONBLOCK);
  } catch {
    return null;
  }
  try {
    const st = fs.fstatSync(fd);
    if (!st.isFile() || st.size > MAX_BACKUP_BYTES) return null;
    const buf = Buffer.alloc(MAX_BACKUP_BYTES + 1);
    const n = fs.readSync(fd, buf, 0, buf.length, 0);
    return n > MAX_BACKUP_BYTES ? null : { mtime: st.mtimeMs, text: buf.toString("utf8", 0, n) };
  } catch {
    return null;
  } finally {
    fs.closeSync(fd);
  }
}

/**
 * The newest backup in `projectDir` whose name starts with `prefix` and whose
 * text `accept` takes: a regular file (never a link), small, with a plain name.
 */
function newestBackup(projectDir: string, prefix: string, accept: (name: string, text: string) => boolean): string | null {
  let names: string[];
  try {
    names = fs.readdirSync(projectDir);
  } catch {
    return null;
  }
  let best: { name: string; mtime: number } | null = null;
  for (const name of names) {
    if (!name.startsWith(prefix) || !/^[A-Za-z0-9._-]+$/.test(name)) continue;
    const backup = readBackup(path.join(projectDir, name));
    if (!backup || !accept(name, backup.text)) continue;
    const { mtime } = backup;
    if (!best || mtime > best.mtime || (mtime === best.mtime && name > best.name)) best = { name, mtime };
  }
  return best ? path.join(projectDir, best.name) : null;
}

interface Backup {
  file: string;
  /** The old-stack version the backup is of, when known. */
  tag: string | null;
}

/**
 * The old stack's compose file as a switch to v4 kept it: the newest backup
 * that defines sink-prometheus and not pgai-mon. The 0.19 refresh and the 4.x
 * `mon update` name it `docker-compose.yml.bak-<version>-<hash>`; the 4.x CLI
 * names it `docker-compose.yml.bak-old-stack-<hash>` on a git checkout.
 */
export function oldStackComposeBackup(projectDir: string): Backup | null {
  const file = newestBackup(projectDir, COMPOSE_BACKUP_PREFIX, (_name, text) =>
    composeDefinesService(text, OLD_STACK_KEYSTONE) && !composeDefinesService(text, PGAI_MON_SERVICE));
  if (!file) return null;
  const m = /^docker-compose\.yml\.bak-(.+)-[0-9a-f]{8}$/.exec(path.basename(file));
  return { file, tag: m ? oldStackRelease(m[1]) : null };
}

/**
 * The old stack's .env as the 4.x `mon local-install` kept it before dropping
 * the old keys (`.env.bak-<the PGAI_TAG it found>`, or `.env.bak-old-stack`):
 * the newest `.env.bak-*` that holds those keys, whatever its name says (on a
 * half-switched box the tag it found was already 4.x). Its tag is its
 * PGAI_TAG when that is an old-stack release.
 */
export function oldStackEnvBackup(projectDir: string): Backup | null {
  const tags = new Map<string, string | null>();
  const file = newestBackup(projectDir, ENV_BACKUP_PREFIX, (name, text) => {
    if (!hasOldStackKeys(text)) return false;
    tags.set(name, oldStackRelease(parseEnvValue(text, "PGAI_TAG")));
    return true;
  });
  return file ? { file, tag: tags.get(path.basename(file)) ?? null } : null;
}

/**
 * The lines to print when `mon local-install --tag <tag>` asks this CLI for a
 * monitoring v4 version, which it cannot install; null for any other tag.
 */
export function v4TagRefusal(tag: string | null | undefined, cliVersion: string): string[] | null {
  if (!isV4Tag(tag)) return null;
  const version = versionTag(tag);
  return [
    `✗ --tag ${version ?? quoted(tag)} is a monitoring v4 version, and postgresai ${cliVersion} installs only the old stack. Nothing was changed.`,
    "  Use the 4.x CLI:",
    `    npm i -g postgresai@${version ?? "<4.x-version>"}`,
    "    then run 'postgresai mon local-install' again, with the same options",
  ];
}

/**
 * A shell step that appends the old stack's keys to `envFile`, each secret 32
 * random bytes in hex, made with head, od and tr as the old compose's own
 * `rand_key` makes them (no openssl needed).
 */
function newKeysStep(envFile: string): string {
  const format = OLD_STACK_ENV_KEYS.map((k) => k === OLD_STACK_ENV_KEY ? `${k}=vmauth` : `${k}=%s`).join("\\n");
  const secrets = Array.from({ length: OLD_STACK_ENV_KEYS.length - 1 }, (_v, i) => i + 1).join(" ");
  return `printf '\\n${format}\\n' $(for i in ${secrets}; do head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \\n'; echo; done) >> ${envFile}`;
}

export interface V4InstallState {
  projectDir: string;
  /** The deployed docker-compose.yml's text ("" when unreadable). */
  composeText: string;
  /** PGAI_TAG as the project's .env sets it. */
  pgaiTag: string | null;
  /** The project's .env text: "" when there is none, null when it cannot be read. */
  envText: string | null;
  /** COMPOSE_PROJECT_NAME as compose would read it, when set. */
  explicitProjectName: string | null;
  /** This CLI's version. */
  cliVersion: string;
  /** The `mon` subcommand that was refused, e.g. "update". */
  command: string;
}

/**
 * The lines to print when `state` is a monitoring v4 install (its compose file
 * defines pgai-mon, or its PGAI_TAG is 4.x), or null when it is the old stack.
 * They say how to stay on v4 with the 4.x CLI, and how to go back to the old
 * stack: based on the steps the 4.x CLI prints after its switch, with the old
 * compose file and PGAI_TAG always taken from one version, and the old
 * stack's keys restored from a backup or, when no .env holds them, appended
 * fresh. Every value printed in a command is a plain version, a valid project
 * name or a quoted path. When a step needs a value not known here (a
 * <placeholder>), every step is printed as a comment under a note, so pasting
 * them runs nothing; when the .env cannot be read, no steps are printed, only
 * a note to run the command as its owner.
 */
export function v4InstallRefusal(state: V4InstallState): string[] | null {
  const composeIsV4 = composeDefinesService(state.composeText, PGAI_MON_SERVICE);
  const tagIsV4 = isV4Tag(state.pgaiTag);
  if (!composeIsV4 && !tagIsV4) return null;

  const projectDir = path.resolve(state.projectDir);
  // A directory name with control characters (a newline, an escape) would
  // draw lines of its own: it is shown quoted, and the steps name it
  // <project-dir>.
  const oddDir = /[\x00-\x1f\x7f-\x9f]/.test(projectDir);
  const word = (p: string): string => oddDir ? p.replace(projectDir, "<project-dir>") : shellWord(p);
  const dir = word(projectDir);
  const composeFile = word(path.join(projectDir, "docker-compose.yml"));
  const envFile = word(path.join(projectDir, ".env"));
  const shownTag = versionTag(state.pgaiTag) ?? quoted(state.pgaiTag);
  const why = [
    ...(composeIsV4 ? [`its docker-compose.yml defines the ${PGAI_MON_SERVICE} service`] : []),
    ...(tagIsV4 ? [`PGAI_TAG=${shownTag} in its .env`] : []),
  ].join(", and ");
  const v4Version = tagIsV4 ? versionTag(state.pgaiTag) : null;

  // The old compose file and its version, from one source: the backup the
  // switch kept, else this CLI's own version fetched as the refresh does.
  const composeBackup = oldStackComposeBackup(projectDir);
  // A .env that still has the old stack's keys (the 4.x `mon update` keeps
  // them) is kept: only one the 4.x local-install rewrote is restored.
  // An .env this user cannot read says nothing about its keys: the steps
  // become a template, and nothing is copied over it or appended to it.
  const envUnread = state.envText === null;
  const keysKept = state.envText !== null && hasOldStackKeys(state.envText);
  const envBackup = keysKept || envUnread ? null : oldStackEnvBackup(projectDir);
  const release = oldStackRelease(state.cliVersion);
  let restoreCompose: string;
  let oldTag: string | null;
  if (composeBackup) {
    restoreCompose = `cp ${word(composeBackup.file)} ${composeFile}`;
    oldTag = composeBackup.tag;
  } else if (release) {
    restoreCompose = `curl -fsSL -o ${composeFile} ${COMPOSE_URL}/${release}/docker-compose.yml`;
    oldTag = release;
  } else {
    restoreCompose = `cp <old-stack-docker-compose.yml> ${composeFile}`;
    oldTag = null;
  }
  const project = projectName(projectDir, state.explicitProjectName);
  // A restored .env names its own version: the one to set when no other is
  // known (a compose backup named without its version, bak-old-stack-<hash>,
  // was written by the same 4.x switch as the .env backup).
  oldTag ??= envBackup?.tag ?? null;

  const steps = [
    "postgresai mon stop",
    // The volume holds v4's Grafana provisioning; the old stack's config-init
    // adds its files and removes none, and Grafana refuses two default
    // datasources. The old stack fills it again. (No trailing comment on the
    // line: zsh without interactivecomments would pass its words as names.)
    `docker volume rm ${project ?? "<compose-project>"}_postgres_ai_configs`,
    restoreCompose,
    // The .env the 4.x local-install replaced keeps the old stack's keys.
    ...(envBackup ? [`cp ${word(envBackup.file)} ${envFile}`] : []),
    // No .env holds them (a fresh v4 install, or one the 4.x local-install
    // rewrote without a backup): new ones, or the old compose refuses to
    // start (VM_AUTH_USERNAME:?).
    ...(keysKept || envBackup ? [] : [newKeysStep(envFile)]),
    // Every PGAI_TAG line is replaced by one: compose reads the last, the
    // CLIs' backup naming the first (sed -i.bak works in GNU and BSD sed; the
    // leading newline ends a last line that has none).
    oldTag
      ? `sed -i.bak '/^PGAI_TAG=/d' ${envFile} && printf '\\nPGAI_TAG=${oldTag}\\n' >> ${envFile}`
      : `set PGAI_TAG=<old-stack-version> in ${envFile}`,
    `cd ${dir} && docker compose up -d`,
  ];
  // A step that needs a value not known here makes the whole list a template:
  // pasted, it does nothing (not a `mon stop` with no way back up).
  const template = steps.some((step) => /<[a-z0-9.-]+>/.test(step));
  // No old compose, .env or keys here: the stack never ran the old one.
  const fresh = !envUnread && !composeBackup && !envBackup && !keysKept;
  // An .env this user cannot read: which .env steps are needed is unknown,
  // so no steps at all (a partial list could stop a stack it cannot restart).
  const wayBack = envUnread
    ? [`    ${envFile} could not be read: run 'postgresai mon ${state.command}' again as its owner, with the same options, to see the steps.`]
    : [
      ...(template ? ["    (fill in each <...> value, remove the leading '# ', then run the steps)"] : []),
      ...steps.map((step) => `    ${template ? "# " : ""}${step}`),
    ];

  return [
    `✗ ${oddDir ? quoted(projectDir) : projectDir} runs PostgresAI monitoring v4: ${why}.`,
    `  postgresai ${state.cliVersion} manages only the old stack, so 'mon ${state.command}' stopped. Nothing was changed.`,
    "  To stay on v4, use the 4.x CLI:",
    v4Version
      ? `    npm i -g postgresai@${v4Version}`
      : "    npm i -g postgresai@<4.x-version>   # 'npm view postgresai dist-tags' lists them",
    `    then run 'postgresai mon ${state.command}' again, with the same options`,
    fresh
      ? "  To run the old stack here instead (no old-stack files were found, so it starts with no data):"
      : "  To go back to the old stack (its data is still there unless you removed the old stack's Docker volumes):",
    ...wayBack,
  ];
}
