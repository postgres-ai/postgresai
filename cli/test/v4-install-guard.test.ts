import { describe, test, expect, beforeAll, afterAll } from "bun:test";
import { resolve, join } from "path";
import * as fs from "fs";
import * as os from "os";
import { isV4Tag, oldStackComposeBackup, oldStackEnvBackup, v4InstallRefusal, v4TagRefusal, type V4InstallState } from "../lib/v4-install";

/**
 * postgresai#572: on a box switched to monitoring v4, this (old-stack) CLI's
 * `mon update` put the old compose file over the v4 one, kept PGAI_TAG=4.x and
 * failed on the pull, leaving the box half-switched. It must refuse instead,
 * say what to run, and change nothing.
 */

const TEST_TIMEOUT = 30000;

const V4_COMPOSE = [
  "services:",
  "  pgai-mon:",
  "    image: postgresai/pgai-mon:${PGAI_TAG}",
  "  grafana:",
  "    image: grafana/grafana:12.0.0",
  "",
].join("\n");

// The old stack's compose: what `mon update` fetches as its target (PGAI_COMPOSE_SOURCE).
const OLD_COMPOSE = [
  "services:",
  "  sink-prometheus:",
  "    image: victoriametrics/victoria-metrics:v1.140.0",
  "    environment:",
  "      - VM_AUTH_USERNAME=${VM_AUTH_USERNAME:-}",
  "  grafana:",
  "    image: grafana/grafana:11.0.0",
  "",
].join("\n");

const OLD_BACKUP = "docker-compose.yml.bak-0.19.0-rc.5-abcdef12";

let tempDir: string;
let oldComposePath: string;

/** Runs the CLI with a private, empty HOME; `env` adds to (or, with undefined, removes from) the environment. */
function runCli(args: string[], cwd: string, env: Record<string, string | undefined> = {}) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const bunBin = typeof process.execPath === "string" && process.execPath.length > 0 ? process.execPath : "bun";
  const home = resolve(tempDir, "home");
  const result = Bun.spawnSync([bunBin, cliPath, ...args], {
    env: {
      ...process.env,
      HOME: home,
      XDG_CONFIG_HOME: resolve(home, ".config"),
      NODE_ENV: "test",
      PGAI_TAG: undefined,
      PGAI_API_KEY: undefined,
      PGAI_DB_URL: undefined,
      COMPOSE_PROJECT_NAME: undefined,
      PGAI_PROJECT_DIR: undefined,
      PGAI_SKIP_COMPOSE_REFRESH: undefined,
      PGAI_COMPOSE_SOURCE: oldComposePath,
      // No pulls from a test, whether or not the host runs Docker.
      DOCKER_HOST: "unix:///nonexistent/docker.sock",
      ...env,
    },
    cwd,
  });
  return {
    status: result.exitCode,
    stdout: new TextDecoder().decode(result.stdout),
    stderr: new TextDecoder().decode(result.stderr),
  };
}

/** Every entry under `dir` (itself included): type, mode, size, mtime, and file bytes or link target. */
function snapshot(dir: string): Record<string, string> {
  const out: Record<string, string> = {};
  const add = (full: string, key: string) => {
    const st = fs.lstatSync(full);
    const meta = `${st.mode} ${st.size} ${st.mtimeMs}`;
    if (st.isSymbolicLink()) out[key] = `link ${meta} ${fs.readlinkSync(full)}`;
    else if (st.isDirectory()) {
      out[`${key}/`] = `dir ${meta}`;
      for (const name of fs.readdirSync(full).sort()) add(join(full, name), key ? `${key}/${name}` : name);
    } else out[key] = `file ${meta} ${fs.readFileSync(full, "utf8")}`;
  };
  add(dir, "");
  return out;
}

/** A project directory named `monitoring` inside `<tempDir>/<name>`, as `mon local-install` makes it. */
function install(name: string, compose: string, env: string, extra: Record<string, string> = {}): string {
  const dir = resolve(tempDir, name, "monitoring");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(resolve(dir, "docker-compose.yml"), compose);
  fs.writeFileSync(resolve(dir, ".env"), env);
  fs.writeFileSync(resolve(dir, "instances.yml"), "- name: keep-me\n");
  for (const [file, text] of Object.entries(extra)) fs.writeFileSync(resolve(dir, file), text);
  return dir;
}

/**
 * A box switched to v4 by the 4.x `mon update`: v4 compose, PGAI_TAG=4.x, the
 * old stack's keys still in .env, the old compose kept as a backup.
 */
function v4Install(name: string): string {
  return install(name, V4_COMPOSE, "PGAI_TAG=4.0.0-rc.3\nVM_AUTH_USERNAME=vmauth\nGF_SECURITY_ADMIN_PASSWORD=secret-1\n", { [OLD_BACKUP]: OLD_COMPOSE });
}

/** An empty directory with no docker-compose.yml in it or above it. */
function outside(name: string): string {
  const dir = resolve(tempDir, name);
  fs.mkdirSync(dir, { recursive: true });
  for (let d = dir; d !== resolve(d, ".."); d = resolve(d, "..")) {
    expect(fs.existsSync(resolve(d, "docker-compose.yml"))).toBe(false);
  }
  return dir;
}

/** The printed step that sets PGAI_TAG in `dir`'s .env, as a refusal line. */
function tagStep(dir: string, tag: string): string {
  const env = resolve(dir, ".env");
  return `    sed -i.bak '/^PGAI_TAG=/d' ${env} && printf '\\nPGAI_TAG=${tag}\\n' >> ${env}`;
}

/** The way back printed for a v4Install() at `dir`. */
function wayBack(dir: string): string {
  return [
    "postgresai mon stop",
    "docker volume rm monitoring_postgres_ai_configs",
    `cp ${resolve(dir, OLD_BACKUP)} ${resolve(dir, "docker-compose.yml")}`,
    tagStep(dir, "0.19.0-rc.5").trim(),
    `cd ${dir} && docker compose up -d`,
  ].map((s) => `    ${s}`).join("\n");
}

/** Runs the CLI and checks it changed nothing in the install's parent, the cwd or HOME. */
function expectUnchanged(dir: string, args: string[], cwd: string, env: Record<string, string | undefined> = {}) {
  const parent = resolve(dir, "..");
  // What is in HOME, less Bun's own transpiler cache (whose creation also
  // moves HOME's mtime: anything else added shows as an entry of its own).
  const home = () => Object.fromEntries(Object.entries(snapshot(resolve(tempDir, "home"))).filter(([k]) => k !== "/" && !k.startsWith(".bun/")));
  const before = snapshot(parent);
  const cwdBefore = snapshot(cwd);
  const homeBefore = home();
  const r = runCli(args, cwd, env);
  expect(snapshot(parent)).toEqual(before);
  expect(snapshot(cwd)).toEqual(cwdBefore);
  expect(home()).toEqual(homeBefore);
  return r;
}

/** As expectUnchanged, and the CLI refused: exit 1, nothing on stdout. */
function expectRefused(dir: string, args: string[], cwd: string, env: Record<string, string | undefined> = {}) {
  const r = expectUnchanged(dir, args, cwd, env);
  expect(r.stdout).toBe("");
  expect(r.status).toBe(1);
  return r;
}

beforeAll(() => {
  tempDir = fs.realpathSync(fs.mkdtempSync(resolve(os.tmpdir(), "pgai-v4-guard-")));
  oldComposePath = resolve(tempDir, "old-compose.yml");
  fs.writeFileSync(oldComposePath, OLD_COMPOSE);
  fs.mkdirSync(resolve(tempDir, "home"));
});

afterAll(() => {
  if (tempDir && fs.existsSync(tempDir)) fs.rmSync(tempDir, { recursive: true, force: true });
});

describe("old-stack CLI on a monitoring v4 install (postgresai#572)", () => {
  const commands = [["mon", "update"], ["mon", "update-config"], ["mon", "local-install", "--db-url", "postgresql://u:p@h:5432/d", "--yes"]];

  for (const args of commands) {
    const command = args[1]!;
    test(`'mon ${command}' refuses, prints the way back, exits 1 and changes nothing`, () => {
      const dir = v4Install(`v4-${command}`);

      const r = expectRefused(dir, args, dir);

      expect(r.stderr).toContain(`${dir} runs PostgresAI monitoring v4: its docker-compose.yml defines the pgai-mon service, and PGAI_TAG=4.0.0-rc.3 in its .env.`);
      expect(r.stderr).toContain(`'mon ${command}' stopped. Nothing was changed.`);
      expect(r.stderr).toContain(`    npm i -g postgresai@4.0.0-rc.3\n    then run 'postgresai mon ${command}' again, with the same options`);
      expect(r.stderr).toContain(wayBack(dir));
    }, { timeout: TEST_TIMEOUT });

    test(`'mon ${command}' run from outside the project finds the install through PGAI_PROJECT_DIR and refuses`, () => {
      const dir = v4Install(`v4-outside-${command}`);
      const cwd = outside(`cwd-outside-${command}`);

      const r = expectRefused(dir, args, cwd, { PGAI_PROJECT_DIR: dir });

      expect(r.stderr).toContain(wayBack(dir));
    }, { timeout: TEST_TIMEOUT });
  }

  test("run from a subdirectory of the install, it finds the install above and refuses", () => {
    const dir = v4Install("v4-subdir");
    const sub = resolve(dir, "sub");
    fs.mkdirSync(sub);

    const r = expectRefused(dir, ["mon", "update"], sub);

    expect(r.stderr).toContain(wayBack(dir));
  }, { timeout: TEST_TIMEOUT });

  test("'mon deploy --self-hosted' refuses before it touches the database, as a deploy result on stdout", () => {
    const dir = v4Install("v4-deploy");

    const r = expectUnchanged(dir, ["mon", "deploy", "postgresql://u:p@db.invalid:5432/d", "--self-hosted", "--yes", "--json"], dir);

    // The deploy contract: one JSON result on stdout, exit 3 for action_required.
    const result = JSON.parse(r.stdout) as { status: string; name: string; next: string };
    expect(result.status).toBe("action_required");
    expect(result.name).toBe("db.invalid/d");
    expect(result.next).toContain("'mon deploy --self-hosted' stopped. Nothing was changed.");
    expect(result.next).toContain(wayBack(dir));
    expect(r.status).toBe(3);
  }, { timeout: TEST_TIMEOUT });

  test("a cloud 'mon deploy' (no --self-hosted) from a v4 install is not refused", () => {
    const dir = v4Install("v4-cloud-deploy");

    const r = expectUnchanged(dir, ["mon", "deploy", "postgresql://u:p@db.invalid:5432/d", "--yes", "--json"], dir);

    expect(r.stdout + r.stderr).not.toContain("monitoring v4");
    expect((JSON.parse(r.stdout) as { next: string }).next).toContain("Sign in");
  }, { timeout: TEST_TIMEOUT });

  test("an install in the default directory ($XDG_CONFIG_HOME/postgresai/monitoring) is found from anywhere and refused", () => {
    const dir = resolve(tempDir, "xdg", "postgresai", "monitoring");
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(resolve(dir, "docker-compose.yml"), V4_COMPOSE);
    fs.writeFileSync(resolve(dir, ".env"), "PGAI_TAG=4.0.0-rc.3\nVM_AUTH_USERNAME=vmauth\n");
    fs.writeFileSync(resolve(dir, OLD_BACKUP), OLD_COMPOSE);
    const cwd = outside("cwd-default-dir");

    const r = expectRefused(dir, ["mon", "update"], cwd, { XDG_CONFIG_HOME: resolve(tempDir, "xdg") });

    expect(r.stderr).toContain(wayBack(dir));
  }, { timeout: TEST_TIMEOUT });

  test("a half-switched box (old compose, PGAI_TAG=4.x in the project's .env) is refused, and the way back restores compose and tag from one backup", () => {
    const dir = install("half-switched", OLD_COMPOSE.replace("v1.140.0", "v1.150.0"), "PGAI_TAG=4.0.0-rc.3\nVM_AUTH_USERNAME=vmauth\n", {
      [OLD_BACKUP]: OLD_COMPOSE,
      "docker-compose.yml.bak-4.0.0-rc.3-ee035a1c": V4_COMPOSE,
    });
    // From outside: Bun does not load the project's .env, so only the file read sees the tag.
    const cwd = outside("cwd-half-switched");

    const r = expectRefused(dir, ["mon", "update"], cwd, { PGAI_PROJECT_DIR: dir });

    expect(r.stderr).toContain(`${dir} runs PostgresAI monitoring v4: PGAI_TAG=4.0.0-rc.3 in its .env.`);
    expect(r.stderr).toContain(wayBack(dir));
  }, { timeout: TEST_TIMEOUT });

  test("the project's .env decides the .env step: one that kept the old keys is not overwritten by a backup", () => {
    const dir = v4Install("env-kept");
    fs.writeFileSync(resolve(dir, ".env.bak-0.18.0"), "PGAI_TAG=0.18.0\nVM_AUTH_USERNAME=vmauth\n");
    const cwd = outside("cwd-env-kept");

    const r = expectRefused(dir, ["mon", "update"], cwd, { PGAI_PROJECT_DIR: dir });

    expect(r.stderr).not.toContain(".env.bak-");
    expect(r.stderr).toContain(wayBack(dir));
  }, { timeout: TEST_TIMEOUT });

  test("the project's .env decides the .env step: one the 4.x local-install rewrote gets the backup back, then the tag", () => {
    const dir = install("env-rewritten", V4_COMPOSE, "PGAI_TAG=4.0.0-rc.3\nPGAI_MON_TOKEN=x\n", {
      [OLD_BACKUP]: OLD_COMPOSE,
      ".env.bak-0.18.0": "PGAI_TAG=0.18.0\nVM_AUTH_USERNAME=vmauth\n",
    });

    const r = expectRefused(dir, ["mon", "update"], dir);

    expect(r.stderr).toContain(`    cp ${resolve(dir, ".env.bak-0.18.0")} ${resolve(dir, ".env")}\n${tagStep(dir, "0.19.0-rc.5")}\n`);
  }, { timeout: TEST_TIMEOUT });

  test("PGAI_TAG in the cwd's .env does not count: an old-stack project is not refused", () => {
    const dir = install("old-with-v4-cwd", OLD_COMPOSE, "PGAI_TAG=0.19.0-rc.5\n");
    const cwd = outside("cwd-with-v4-env");
    fs.writeFileSync(resolve(cwd, ".env"), "PGAI_TAG=4.0.0-rc.3\n");

    const r = runCli(["mon", "update"], cwd, { PGAI_PROJECT_DIR: dir });

    expect(r.stderr).not.toContain("monitoring v4");
    expect(r.stdout).toContain("Updating Docker images...");
  }, { timeout: TEST_TIMEOUT });

  for (const [label, env] of [
    ["double-quoted", 'PGAI_TAG="4.0.0-rc.3"\n'],
    ["single-quoted", "PGAI_TAG='4.0.0-rc.3'\n"],
    ["with a comment", "PGAI_TAG=4.0.0-rc.3 # v4\n"],
    ["assigned twice, 4.x last", "PGAI_TAG=0.19.0-rc.5\nPGAI_TAG=4.0.0-rc.3\n"],
  ] as const) {
    test(`a ${label} PGAI_TAG=4.x is read as compose reads it, and refused`, () => {
      const dir = install(`tag-${label.replace(/\W+/g, "-")}`, OLD_COMPOSE, env, { [OLD_BACKUP]: OLD_COMPOSE });

      const r = expectRefused(dir, ["mon", "update"], dir);

      expect(r.stderr).toContain("PGAI_TAG=4.0.0-rc.3 in its .env.");
      expect(r.stderr).toContain("    npm i -g postgresai@4.0.0-rc.3\n");
    }, { timeout: TEST_TIMEOUT });
  }

  test("a v4 compose is refused even when PGAI_TAG was set back to an old version", () => {
    const dir = install("v4-compose-old-tag", V4_COMPOSE, "PGAI_TAG=0.19.0-rc.5\n", { [OLD_BACKUP]: OLD_COMPOSE });

    const r = expectRefused(dir, ["mon", "update"], dir);

    expect(r.stderr).toContain("runs PostgresAI monitoring v4: its docker-compose.yml defines the pgai-mon service.");
    expect(r.stderr).toContain("    npm i -g postgresai@<4.x-version>   # 'npm view postgresai dist-tags' lists them");
  }, { timeout: TEST_TIMEOUT });

  test("an unreadable compose file with PGAI_TAG=4.x is refused, with the compose restore step", () => {
    const dir = install("unreadable-compose", OLD_COMPOSE, "PGAI_TAG=4.0.0-rc.3\n", { [OLD_BACKUP]: OLD_COMPOSE });
    fs.rmSync(resolve(dir, "docker-compose.yml"));
    fs.mkdirSync(resolve(dir, "docker-compose.yml"));

    const r = expectRefused(dir, ["mon", "update"], dir);

    expect(r.stderr).toContain("runs PostgresAI monitoring v4: PGAI_TAG=4.0.0-rc.3 in its .env.");
    expect(r.stderr).toContain(`    cp ${resolve(dir, OLD_BACKUP)} ${resolve(dir, "docker-compose.yml")}`);
  }, { timeout: TEST_TIMEOUT });

  test("an unreadable .env with a v4 compose is refused on the compose alone, with no steps but a note", () => {
    const dir = install("unreadable-env", V4_COMPOSE, "", { [OLD_BACKUP]: OLD_COMPOSE });
    fs.rmSync(resolve(dir, ".env"));
    fs.mkdirSync(resolve(dir, ".env"));

    const r = expectRefused(dir, ["mon", "update"], dir);

    expect(r.stderr).toContain("runs PostgresAI monitoring v4: its docker-compose.yml defines the pgai-mon service.");
    expect(r.stderr).toContain(`    ${resolve(dir, ".env")} could not be read: run 'postgresai mon update' again as its owner, with the same options, to see the steps.`);
    expect(r.stderr).not.toContain("mon stop");
  }, { timeout: TEST_TIMEOUT });

  test("no .env at all is an empty one, not an unreadable one", () => {
    const dir = install("no-env", V4_COMPOSE, "", { [OLD_BACKUP]: OLD_COMPOSE });
    fs.rmSync(resolve(dir, ".env"));

    const r = expectRefused(dir, ["mon", "update"], dir);

    expect(r.stderr).not.toContain("could not be read");
    expect(r.stderr).toContain("    postgresai mon stop\n");
  }, { timeout: TEST_TIMEOUT });

  test("the volume is named after COMPOSE_PROJECT_NAME: from the environment first, then the project's .env", () => {
    const dir = install("project-name", V4_COMPOSE, "PGAI_TAG=4.0.0-rc.3\nCOMPOSE_PROJECT_NAME=from_env_file\n", { [OLD_BACKUP]: OLD_COMPOSE });
    const cwd = outside("cwd-project-name");

    const fromFile = expectRefused(dir, ["mon", "update"], cwd, { PGAI_PROJECT_DIR: dir });
    expect(fromFile.stderr).toContain("    docker volume rm from_env_file_postgres_ai_configs");

    const fromEnv = expectRefused(dir, ["mon", "update"], cwd, { PGAI_PROJECT_DIR: dir, COMPOSE_PROJECT_NAME: "from_shell" });
    expect(fromEnv.stderr).toContain("    docker volume rm from_shell_postgres_ai_configs");
  }, { timeout: TEST_TIMEOUT });

  test("COMPOSE_PROJECT_NAME in the cwd's .env (loaded by Bun) does not name another install's volume", () => {
    const dir = v4Install("project-name-cwd-env");
    const cwd = outside("cwd-other-project");
    fs.writeFileSync(resolve(cwd, ".env"), "COMPOSE_PROJECT_NAME=other\n");

    const r = expectRefused(dir, ["mon", "update"], cwd, { PGAI_PROJECT_DIR: dir });

    expect(r.stderr).toContain("    docker volume rm monitoring_postgres_ai_configs");
  }, { timeout: TEST_TIMEOUT });

  test("an unreadable cwd .env does not drop the shell's COMPOSE_PROJECT_NAME", () => {
    const dir = v4Install("project-name-cwd-env-dir");
    const cwd = outside("cwd-env-is-a-dir");
    fs.mkdirSync(resolve(cwd, ".env"));

    const r = expectRefused(dir, ["mon", "update"], cwd, { PGAI_PROJECT_DIR: dir, COMPOSE_PROJECT_NAME: "from_shell" });

    expect(r.stderr).toContain("    docker volume rm from_shell_postgres_ai_configs");
  }, { timeout: TEST_TIMEOUT });

  test("'mon local-install --tag 4.x' is refused on an old-stack install, which stays unchanged", () => {
    const dir = install("local-install-v4-tag", OLD_COMPOSE, "PGAI_TAG=0.19.0-rc.5\n");

    const r = expectRefused(dir, ["mon", "local-install", "--tag", "4.0.0-rc.3", "--db-url", "postgresql://u:p@h:5432/d", "--yes"], dir);

    expect(r.stderr).toContain("--tag 4.0.0-rc.3 is a monitoring v4 version");
    expect(r.stderr).toContain("    npm i -g postgresai@4.0.0-rc.3\n    then run 'postgresai mon local-install' again, with the same options");
  }, { timeout: TEST_TIMEOUT });

  test("an old-stack 0.19 install still updates: its compose is refreshed", () => {
    const stale = OLD_COMPOSE.replace("v1.140.0", "v1.115.0").replace("      - VM_AUTH_USERNAME=${VM_AUTH_USERNAME:-}\n", "");
    const dir = install("old-stack", stale, "PGAI_TAG=0.19.0-rc.5\n");

    const r = runCli(["mon", "update"], dir);

    expect(r.stderr).not.toContain("monitoring v4");
    expect(r.stdout).toContain("Updating Docker images...");
    expect(fs.readFileSync(resolve(dir, "docker-compose.yml"), "utf8")).toBe(OLD_COMPOSE);
    expect(fs.readdirSync(dir).filter((f) => f.startsWith("docker-compose.yml.bak-0.19.0-rc.5-")).length).toBe(1);
  }, { timeout: TEST_TIMEOUT });
});

describe("v4-install helpers", () => {
  let n = 0;
  /** A fresh directory with these files, each given an mtime (seconds since epoch) when one is set. */
  const dirWith = (files: Record<string, [string, number?]>): string => {
    const dir = resolve(tempDir, `helpers-${++n}`);
    fs.mkdirSync(dir);
    for (const [name, [text, mtime]] of Object.entries(files)) {
      const file = resolve(dir, name);
      fs.writeFileSync(file, text);
      if (mtime !== undefined) fs.utimesSync(file, mtime, mtime);
    }
    return dir;
  };
  /** The way-back steps of a refusal: the lines after its "To go back" heading. */
  const wayBackOf = (lines: string[]): string => lines.slice(lines.findIndex((l) => /^  To (go back|run the old stack)/.test(l)) + 1).join("\n");
  /** The way-back step lines (without the template note). */
  const stepsOf = (lines: string[]): string[] => wayBackOf(lines).split("\n").filter((l) => !l.startsWith("    (fill in"));
  const state = (projectDir: string, over: Partial<V4InstallState> = {}): V4InstallState => ({
    projectDir,
    composeText: V4_COMPOSE,
    pgaiTag: "4.0.0-rc.3",
    // As the 4.x local-install leaves it: without the old stack's keys.
    envText: "PGAI_TAG=4.0.0-rc.3\n",
    explicitProjectName: null,
    cliVersion: "0.19.0-rc.17",
    command: "update",
    ...over,
  });

  test("isV4Tag: 4.x and later only", () => {
    expect(isV4Tag("4.0.0-rc.3")).toBe(true);
    expect(isV4Tag("v4.1.0")).toBe(true);
    expect(isV4Tag("5.0.0")).toBe(true);
    expect(isV4Tag("0.19.0-rc.16")).toBe(false);
    expect(isV4Tag("3.9.9")).toBe(false);
    expect(isV4Tag("latest")).toBe(false);
    expect(isV4Tag(undefined)).toBe(false);
  });

  test("the newest old-stack compose backup is chosen by mtime, not by name; v4 backups are skipped", () => {
    const dir = dirWith({
      "docker-compose.yml.bak-0.9.0-11111111": [OLD_COMPOSE, 1_000_000_000],
      "docker-compose.yml.bak-0.19.0-rc.5-22222222": [OLD_COMPOSE, 1_500_000_000],
      "docker-compose.yml.bak-4.0.0-rc.3-33333333": [V4_COMPOSE, 1_700_000_000],
    });
    expect(oldStackComposeBackup(dir)).toEqual({ file: resolve(dir, "docker-compose.yml.bak-0.19.0-rc.5-22222222"), tag: "0.19.0-rc.5" });
  });

  test("equal mtimes: the largest name wins, whatever order the directory lists them in", () => {
    for (const order of [["rc.4", "rc.6", "rc.5"], ["rc.5", "rc.6", "rc.4"], ["rc.6", "rc.4", "rc.5"]]) {
      const dir = dirWith(Object.fromEntries(order.map((rc, i) => [`docker-compose.yml.bak-0.19.0-${rc}-${String(i).repeat(8)}`, [OLD_COMPOSE, 1_500_000_000]])));
      expect(oldStackComposeBackup(dir)?.tag).toBe("0.19.0-rc.6");
    }
  });

  test("a FIFO named like a backup does not block the scan (non-blocking open)", () => {
    const dir = dirWith({ [OLD_BACKUP]: [OLD_COMPOSE, 1_000_000_000] });
    const fifo = resolve(dir, "docker-compose.yml.bak-0.19.0-rc.9-99999999");
    expect(Bun.spawnSync(["mkfifo", fifo]).exitCode).toBe(0);
    expect(oldStackComposeBackup(dir)?.file).toBe(resolve(dir, OLD_BACKUP));
  });

  test("a deployed compose that is not valid YAML is judged on PGAI_TAG alone", () => {
    expect(v4InstallRefusal(state(dirWith({}), { composeText: "services: [", pgaiTag: "0.19.0-rc.5" }))).toBeNull();
    expect(v4InstallRefusal(state(dirWith({}), { composeText: "services: [", pgaiTag: "4.0.0-rc.3" }))?.[0]).toContain("PGAI_TAG=4.0.0-rc.3 in its .env.");
  });

  test("a backup whose name carries no old-stack release has no tag", () => {
    expect(oldStackComposeBackup(dirWith({ "docker-compose.yml.bak-0.0.0-dev.0-abcdef12": [OLD_COMPOSE] }))?.tag).toBeNull();
    expect(oldStackComposeBackup(dirWith({ "docker-compose.yml.bak-old-stack-abcdef12": [OLD_COMPOSE] }))?.tag).toBeNull();
    expect(oldStackComposeBackup(dirWith({ "docker-compose.yml.bak-0.19.0-nohash": [OLD_COMPOSE] }))?.tag).toBeNull();
  });

  test("links, oversized files, odd names and unparseable YAML are not backups", () => {
    const dir = dirWith({
      "docker-compose.yml.bak-0.19.0-bad name-abcdef12": [OLD_COMPOSE],
      "docker-compose.yml.bak-0.19.0-rc.1-aaaaaaaa": [`${OLD_COMPOSE}#${"x".repeat(1024 * 1024)}\n`],
      "docker-compose.yml.bak-0.19.0-rc.2-bbbbbbbb": ["services: ["],
    });
    fs.symlinkSync(oldComposePath, resolve(dir, "docker-compose.yml.bak-0.19.0-rc.3-cccccccc"));
    expect(oldStackComposeBackup(dir)).toBeNull();
  });

  test("an .env backup counts when it holds the old stack's keys, whatever its name; its tag is an old-stack release or null", () => {
    expect(oldStackEnvBackup(dirWith({ ".env.bak-0.19.0-rc.5": ["PGAI_TAG=0.19.0-rc.5\nVM_AUTH_USERNAME=vmauth\n"] }))?.tag).toBe("0.19.0-rc.5");
    // A half-switched box: the 4.x local-install named it after the 4.x tag it found.
    expect(oldStackEnvBackup(dirWith({ ".env.bak-4.0.0-rc.3": ["PGAI_TAG=4.0.0-rc.3\nVM_AUTH_USERNAME=vmauth\n"] }))?.tag).toBeNull();
    expect(oldStackEnvBackup(dirWith({ ".env.bak-old-stack": ["VM_AUTH_USERNAME=vmauth\n"] }))?.tag).toBeNull();
    // Without the keys it is no old-stack .env, whatever its name says.
    expect(oldStackEnvBackup(dirWith({ ".env.bak-0.19.0-rc.5": ["PGAI_TAG=0.19.0-rc.5\n"] }))).toBeNull();
  });

  test("an .env backup's PGAI_TAG is read as compose reads it", () => {
    for (const env of ['export PGAI_TAG="0.19.0-rc.5"\n', "PGAI_TAG='0.19.0-rc.5'\n", "PGAI_TAG=0.19.0-rc.5 # old\n", "PGAI_TAG=4.0.0\nPGAI_TAG=0.19.0-rc.5\n"]) {
      expect(oldStackEnvBackup(dirWith({ ".env.bak-old-stack": [`VM_AUTH_USERNAME=vmauth\n${env}`] }))?.tag).toBe("0.19.0-rc.5");
    }
  });

  test("a newer .env.bak-* without the old keys does not hide an older one with them", () => {
    const dir = dirWith({
      ".env.bak-0.19.0-rc.5": ["PGAI_TAG=0.19.0-rc.5\nVM_AUTH_USERNAME=vmauth\n", 1_500_000_000],
      ".env.bak-2026-12-01": ["PGAI_TAG=4.0.0-rc.3\n", 1_600_000_000],
    });
    expect(oldStackEnvBackup(dir)).toEqual({ file: resolve(dir, ".env.bak-0.19.0-rc.5"), tag: "0.19.0-rc.5" });
  });

  test("a .env that still has the old keys (switched by the 4.x mon update) is kept: no .env backup is copied", () => {
    const dir = dirWith({ [OLD_BACKUP]: [OLD_COMPOSE], ".env.bak-0.18.0": ["PGAI_TAG=0.18.0\nVM_AUTH_USERNAME=vmauth\n"] });
    const lines = v4InstallRefusal(state(dir, { envText: "PGAI_TAG=4.0.0-rc.3\nVM_AUTH_USERNAME=vmauth\n" }))!;
    expect(wayBackOf(lines)).not.toContain(".env.bak-");
    expect(lines).toContain(tagStep(dir, "0.19.0-rc.5"));
  });

  test("a .env the 4.x local-install rewrote: the backup with the keys is copied back, then PGAI_TAG is set to the compose's", () => {
    const dir = dirWith({ [OLD_BACKUP]: [OLD_COMPOSE], ".env.bak-0.18.0": ["PGAI_TAG=0.18.0\nVM_AUTH_USERNAME=vmauth\n"] });
    const lines = v4InstallRefusal(state(dir, { explicitProjectName: "custom_name" }))!;
    const cp = lines.indexOf(`    cp ${resolve(dir, ".env.bak-0.18.0")} ${resolve(dir, ".env")}`);
    expect(cp).toBeGreaterThan(-1);
    expect(lines[cp + 1]).toBe(tagStep(dir, "0.19.0-rc.5"));
    expect(lines).toContain("    docker volume rm custom_name_postgres_ai_configs");
  });

  test("a half-switched box's .env.bak-4.x with the old keys is copied back, and the tag set after it", () => {
    const dir = dirWith({ [OLD_BACKUP]: [OLD_COMPOSE], ".env.bak-4.0.0-rc.3": ["PGAI_TAG=4.0.0-rc.3\nVM_AUTH_USERNAME=vmauth\n"] });
    const lines = v4InstallRefusal(state(dir))!;
    const cp = lines.indexOf(`    cp ${resolve(dir, ".env.bak-4.0.0-rc.3")} ${resolve(dir, ".env")}`);
    expect(cp).toBeGreaterThan(-1);
    expect(lines[cp + 1]).toBe(tagStep(dir, "0.19.0-rc.5"));
  });

  test("a compose backup named without its version takes the version of the .env backup", () => {
    const dir = dirWith({ "docker-compose.yml.bak-old-stack-abcdef12": [OLD_COMPOSE], ".env.bak-0.19.0-rc.5": ["PGAI_TAG=0.19.0-rc.5\nVM_AUTH_USERNAME=vmauth\n"] });
    const lines = v4InstallRefusal(state(dir))!;
    expect(lines).toContain(`    cp ${resolve(dir, "docker-compose.yml.bak-old-stack-abcdef12")} ${resolve(dir, "docker-compose.yml")}`);
    expect(lines).toContain(tagStep(dir, "0.19.0-rc.5"));
  });

  test("a compose backup named without its version and no .env backup: the tag is left to the user, never this CLI's", () => {
    const dir = dirWith({ "docker-compose.yml.bak-old-stack-abcdef12": [OLD_COMPOSE] });
    const lines = v4InstallRefusal(state(dir))!;
    expect(lines).toContain(`    # set PGAI_TAG=<old-stack-version> in ${resolve(dir, ".env")}`);
    expect(wayBackOf(lines)).not.toContain("0.19.0-rc.17");
  });

  test("no compose backup, a dev build, an .env backup without a PGAI_TAG: the tag step is still there", () => {
    const dir = dirWith({ ".env.bak-old-stack": ["VM_AUTH_USERNAME=vmauth\n"] });
    const lines = v4InstallRefusal(state(dir, { cliVersion: "0.0.0-dev.0" }))!;
    expect(lines).toContain(`    # cp ${resolve(dir, ".env.bak-old-stack")} ${resolve(dir, ".env")}`);
    expect(lines).toContain(`    # set PGAI_TAG=<old-stack-version> in ${resolve(dir, ".env")}`);
  });

  test("no backup, a released CLI: fetch that version's compose, add new keys, set PGAI_TAG; worded as a fresh old stack", () => {
    const dir = dirWith({});
    const lines = v4InstallRefusal(state(dir))!;
    expect(lines).toContain("  To run the old stack here instead (no old-stack files were found, so it starts with no data):");
    const steps = stepsOf(lines);
    expect(steps).toEqual([
      "    postgresai mon stop",
      "    docker volume rm helpers-" + dir.split("helpers-")[1] + "_postgres_ai_configs",
      `    curl -fsSL -o ${resolve(dir, "docker-compose.yml")} https://gitlab.com/postgres-ai/postgres_ai/-/raw/0.19.0-rc.17/docker-compose.yml`,
      `    printf '\\nVM_AUTH_USERNAME=vmauth\\nVM_AUTH_PASSWORD=%s\\nVM_DELETE_AUTH_KEY=%s\\nVM_SNAPSHOT_AUTH_KEY=%s\\nVM_FORCE_MERGE_AUTH_KEY=%s\\nVM_PPROF_AUTH_KEY=%s\\n' $(for i in 1 2 3 4 5; do head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \\n'; echo; done) >> ${resolve(dir, ".env")}`,
      tagStep(dir, "0.19.0-rc.17"),
      `    cd ${dir} && docker compose up -d`,
    ]);
  });

  test("an old compose backup but no old keys in any .env: the keys are added, and it is still 'go back'", () => {
    const dir = dirWith({ [OLD_BACKUP]: [OLD_COMPOSE] });
    const lines = v4InstallRefusal(state(dir))!;
    expect(lines.some((l) => l.startsWith("  To go back to the old stack"))).toBe(true);
    const steps = stepsOf(lines);
    const keys = steps.findIndex((l) => l.includes("VM_AUTH_USERNAME=vmauth"));
    expect(keys).toBeGreaterThan(steps.indexOf(`    cp ${resolve(dir, OLD_BACKUP)} ${resolve(dir, "docker-compose.yml")}`));
    expect(keys).toBeLessThan(steps.indexOf(`    cd ${dir} && docker compose up -d`));
  });

  test("the generated key step, run by sh with only head, od and tr on PATH, appends every old-stack key with its own secret", () => {
    const dir = dirWith({});
    const envFile = resolve(dir, ".env");
    fs.writeFileSync(envFile, "PGAI_TAG=4.0.0-rc.3");
    const tools = resolve(dir, "tools");
    fs.mkdirSync(tools);
    for (const tool of ["head", "od", "tr"]) {
      fs.symlinkSync(Bun.which(tool)!, resolve(tools, tool));
    }
    const step = stepsOf(v4InstallRefusal(state(dir))!).find((l) => l.includes("/dev/urandom"))!.trim();
    Bun.spawnSync([Bun.which("sh")!, "-c", step], { env: { PATH: tools } });
    const env = fs.readFileSync(envFile, "utf8");
    expect(env).toStartWith("PGAI_TAG=4.0.0-rc.3\nVM_AUTH_USERNAME=vmauth\n");
    const secrets = ["VM_AUTH_PASSWORD", "VM_DELETE_AUTH_KEY", "VM_SNAPSHOT_AUTH_KEY", "VM_FORCE_MERGE_AUTH_KEY", "VM_PPROF_AUTH_KEY"]
      .map((key) => new RegExp(`^${key}=([0-9a-f]{64})$`, "m").exec(env)?.[1]);
    for (const secret of secrets) expect(secret).toBeDefined();
    expect(new Set(secrets).size).toBe(secrets.length);
  });

  test("the heading says 'go back' whenever there are old-stack files: an .env backup alone, or old keys alone", () => {
    const withEnvBackup = v4InstallRefusal(state(dirWith({ ".env.bak-old-stack": ["VM_AUTH_USERNAME=vmauth\n"] })))!;
    expect(withEnvBackup.some((l) => l.startsWith("  To go back to the old stack"))).toBe(true);
    const withKeys = v4InstallRefusal(state(dirWith({}), { envText: "PGAI_TAG=4.0.0-rc.3\nVM_AUTH_USERNAME=vmauth\n" }))!;
    expect(withKeys.some((l) => l.startsWith("  To go back to the old stack"))).toBe(true);
  });

  test("an .env this user cannot read: never 'fresh', and no steps at all, only a note to run as its owner", () => {
    for (const dir of [dirWith({ ".env.bak-old-stack": ["VM_AUTH_USERNAME=vmauth\n"] }), dirWith({})]) {
      const lines = v4InstallRefusal(state(dir, { envText: null }))!;
      expect(lines.some((l) => l.startsWith("  To go back to the old stack"))).toBe(true);
      expect(stepsOf(lines)).toEqual([`    ${resolve(dir, ".env")} could not be read: run 'postgresai mon update' again as its owner, with the same options, to see the steps.`]);
      expect(lines.join("\n")).not.toContain("fill in");
    }
    // A deploy needs its URL again: the note says to keep the options.
    const deploy = v4InstallRefusal(state(dirWith({}), { envText: null, command: "deploy --self-hosted" }))!;
    expect(deploy.join("\n")).toContain("run 'postgresai mon deploy --self-hosted' again as its owner, with the same options, to see the steps.");
  });

  test("no backup, a dev build: placeholder steps are comments, never the dev version", () => {
    const dir = dirWith({});
    const lines = v4InstallRefusal(state(dir, { cliVersion: "0.0.0-dev.0" }))!;
    expect(lines).toContain(`    # cp <old-stack-docker-compose.yml> ${resolve(dir, "docker-compose.yml")}`);
    expect(lines).toContain(`    # set PGAI_TAG=<old-stack-version> in ${resolve(dir, ".env")}`);
    expect(wayBackOf(lines)).not.toContain("0.0.0-dev");
  });

  test("when any step needs a placeholder, every step is a comment, so pasting them stops nothing", () => {
    const odd = resolve(tempDir, "mon\u009bitoring");
    for (const [label, s] of [
      ["dev build, no backup", state(dirWith({}), { cliVersion: "0.0.0-dev.0" })],
      ["invalid project name", state(dirWith({ [OLD_BACKUP]: [OLD_COMPOSE] }), { explicitProjectName: "Bad Name" })],
      ["control character in the directory", state(odd)],
      ["compose backup without its version", state(dirWith({ "docker-compose.yml.bak-old-stack-abcdef12": [OLD_COMPOSE] }))],
    ] as const) {
      const lines = v4InstallRefusal(s)!;
      expect(lines, label).toContain("    (fill in each <...> value, remove the leading '# ', then run the steps)");
      const steps = stepsOf(lines);
      expect(steps.some((l) => /<[a-z0-9.-]+>/.test(l)), label).toBe(true);
      for (const line of steps) expect(line, label).toStartWith("    # ");
    }
  });

  test("a directory name with control characters is shown quoted, and the steps name it <project-dir>", () => {
    const dir = resolve(tempDir, "x\n    rm -rf ~ #\u001b[2K\u009b", "monitoring");
    const lines = v4InstallRefusal(state(dir))!;
    expect(lines[0]).toStartWith(`✗ ${JSON.stringify(dir).replace("\u009b", "\\u009b")} runs`);
    for (const line of lines) expect(line).not.toMatch(/[\x00-\x1f\x7f-\x9f]/);
    expect(lines).toContain("    # cd <project-dir> && docker compose up -d");
  });

  test("a directory name with only a C1 control is handled like any control character", () => {
    const dir = resolve(tempDir, "mon\u009bitoring");
    const lines = v4InstallRefusal(state(dir))!;
    for (const line of lines) expect(line).not.toMatch(/[\x00-\x1f\x7f-\x9f]/);
    expect(lines[0]).toContain("\\u009b");
    expect(lines).toContain("    # cd <project-dir> && docker compose up -d");
  });

  test("a relative project directory is printed absolute", () => {
    const lines = v4InstallRefusal(state("rel/monitoring"))!;
    expect(lines).toContain(`    cd ${resolve("rel/monitoring")} && docker compose up -d`);
  });

  test("values in printed commands are plain versions, valid project names, or quoted paths", () => {
    const parent = resolve(tempDir, "odd dir's");
    fs.mkdirSync(parent);
    const dir = resolve(parent, "Monitoring");
    fs.mkdirSync(dir);
    const lines = v4InstallRefusal(state(dir, { pgaiTag: "4.0.0 evil-pkg", composeText: OLD_COMPOSE, explicitProjectName: "Bad Name;rm" }))!;
    const text = lines.join("\n");
    expect(text).toContain('PGAI_TAG="4.0.0 evil-pkg" in its .env.');
    expect(text).toContain("    npm i -g postgresai@<4.x-version>");
    expect(text).not.toContain("evil-pkg\n");
    expect(text).toContain("    # docker volume rm <compose-project>_postgres_ai_configs");
    // The invalid project name makes the steps a template, hence the "# ".
    expect(text).toContain(`    # cd '${parent.replace(/'/g, "'\\''")}/Monitoring' && docker compose up -d`);
  });

  test("the directory name gives the project name as compose derives it", () => {
    const dir = resolve(tempDir, "_My.Stack");
    fs.mkdirSync(dir);
    expect(v4InstallRefusal(state(dir))).toContain("    docker volume rm mystack_postgres_ai_configs");
  });

  test("v4TagRefusal: only for a 4.x tag, which is printed only when it is a plain version", () => {
    expect(v4TagRefusal("0.19.0-rc.17", "0.19.0-rc.17")).toBeNull();
    expect(v4TagRefusal(undefined, "0.19.0-rc.17")).toBeNull();
    expect(v4TagRefusal("4.0.0", "0.19.0-rc.17")).toContain("    npm i -g postgresai@4.0.0");
    expect(v4TagRefusal("4.0.0;x", "0.19.0-rc.17")).toContain("    npm i -g postgresai@<4.x-version>");
    const odd = v4TagRefusal("4.0.0\n✓ ok\u001b[2K", "0.19.0-rc.17")!;
    expect(odd[0]).toContain('--tag "4.0.0\\n✓ ok\\u001b[2K" is a monitoring v4 version');
    for (const line of odd) expect(line).not.toMatch(/[\x00-\x1f\x7f-\x9f]/);
  });

  test("an old-stack install is not refused", () => {
    expect(v4InstallRefusal(state(tempDir, { composeText: OLD_COMPOSE, pgaiTag: "0.19.0-rc.16" }))).toBeNull();
  });
});
