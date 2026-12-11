import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { randomUUID } from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import type { Command } from "commander";
import { normalizeMcpSurface } from "./mcp-server";

const clients = ["cursor", "claude-code", "antigravity", "codex", "opencode"] as const;
// Keep Cursor/Claude/Codex menu positions used by existing scripts.
const labels = ["Cursor", "Claude Code", "Antigravity", "Codex", "OpenCode"];
type Client = typeof clients[number];
type Dependencies = {
  home?: string;
  platform?: NodeJS.Platform;
  surface?: string;
  run?: (command: string, args: string[], options: { shell: boolean }) => Promise<{ stdout: string; stderr: string }>;
};

/** Match skills.ts: inspect every existing component, including dangling links. */
function checkPath(file: string): void {
  const absolute = path.resolve(file);
  let current = path.parse(absolute).root;
  const parts = path.relative(current, absolute).split(path.sep);
  for (const [index, part] of parts.entries()) {
    current = path.join(current, part);
    let stat: fs.Stats;
    try { stat = fs.lstatSync(current); } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") continue;
      throw error;
    }
    if (stat.isSymbolicLink()) throw new Error(`Refusing symlink: ${current}. Remove the symlink explicitly before installing.`);
    if (index < parts.length - 1 ? !stat.isDirectory() : !stat.isFile()) {
      throw new Error(`Expected ${index < parts.length - 1 ? "directory" : "regular file"}: ${current}`);
    }
  }
}

function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export async function installMcp(input: string, deps: Dependencies = {}): Promise<string> {
  const name = input.toLowerCase();
  const client = name === "claude" ? "claude-code" : name === "agy" ? "antigravity" : name;
  if (!clients.includes(client as Client)) {
    throw new Error(`Unsupported client: ${input}. Supported clients: ${clients.join(", ")} (aliases: claude, agy)`);
  }
  const args = ["-y", "pgai", "mcp", "start"];
  if (deps.surface !== undefined) {
    const surface = normalizeMcpSurface(deps.surface);
    if (!surface) {
      throw new Error("--surface must be one of: all, dblab, monitoring (or pgai)");
    }
    args.push("--surface", surface);
  }
  if (client === "claude-code" || client === "codex") {
    const executable = client === "claude-code" ? "claude" : "codex";
    const prefix = client === "claude-code" ? ["mcp", "add", "-s", "user", "postgresai"] : ["mcp", "add", "postgresai"];
    // npm-installed client CLIs use .cmd shims on Windows. All command words
    // below are fixed literals, never user input; Unix keeps shell execution off.
    const run = deps.run ?? (async (command, argv, options) =>
      promisify(execFile)(command, argv, { ...options, encoding: "utf8" }));
    try {
      await run(executable, [...prefix, "--", "npx", ...args], { shell: (deps.platform ?? process.platform) === "win32" });
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") {
        throw new Error(`Install the '${executable}' CLI and make sure it is in your PATH, then run MCP install again.`);
      }
      throw error;
    }
    return `PostgresAI MCP server configured for ${client}. Restart your AI coding tool to activate it.`;
  }
  const relative = client === "cursor" ? ".cursor/mcp.json"
    : client === "antigravity" ? ".gemini/config/mcp_config.json" : ".config/opencode/opencode.json";
  // Match skills.ts: HOME is the trusted root; resolve OS aliases once.
  // All config-path components beneath it remain subject to symlink refusal.
  const home = fs.realpathSync(deps.home ?? os.homedir());
  const file = path.join(home, relative);
  checkPath(file);
  let config: Record<string, unknown>;
  try {
    const parsed: unknown = JSON.parse(fs.readFileSync(file, "utf8"));
    if (!object(parsed)) throw new Error(`Expected a JSON object in ${file}`);
    config = parsed;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    config = client === "opencode" ? { $schema: "https://opencode.ai/config.json" } : {};
  }
  const key = client === "opencode" ? "mcp" : "mcpServers";
  if (Object.hasOwn(config, key) && !object(config[key])) throw new Error(`Expected an object at ${key} in ${file}`);
  config[key] = {
    ...(config[key] as Record<string, unknown> | undefined),
    postgresai: client === "opencode" ? { type: "local", command: ["npx", ...args], enabled: true } : { command: "npx", args },
  };
  fs.mkdirSync(path.dirname(file), { recursive: true });
  checkPath(file);
  const temp = path.join(path.dirname(file), `.mcp-install-${randomUUID()}.tmp`);
  try {
    fs.writeFileSync(temp, JSON.stringify(config, null, 2) + "\n", { encoding: "utf8", flag: "wx", mode: 0o600 });
    checkPath(file);
    fs.renameSync(temp, file);
  } finally {
    if (fs.existsSync(temp)) fs.unlinkSync(temp);
  }
  return `PostgresAI MCP server configured for ${client}\nConfig file: ${file}\nRestart your AI coding tool to activate it.`;
}

export function registerMcpInstall(mcp: Command, deps: Dependencies & {
  question: (prompt: string) => Promise<string>;
  log?: (message: string) => void;
  error?: (message: string) => void;
}): void {
  mcp.command("install [client]")
    .description("install MCP configuration (claude-code, antigravity, codex, cursor, opencode; aliases: claude, agy)")
    .option("--surface <surface>", "tools to expose: all, dblab (18 DBLab + Joe tools), monitoring (PostgresAI tools; alias: pgai)")
    .action(async (client?: string, opts?: { surface?: string }) => {
      const log = deps.log ?? console.log;
      try {
        if (!client) {
          log("Available AI coding tools:");
          labels.forEach((label, index) => log(`  ${index + 1}. ${label}`));
          const answer = (await deps.question("Select your AI coding tool (1-5): ")).trim();
          if (!/^[1-5]$/.test(answer)) throw new Error("Invalid selection");
          client = clients[Number(answer) - 1];
        }
        log(await installMcp(client!, { ...deps, ...(opts?.surface !== undefined ? { surface: opts.surface } : {}) }));
      } catch (error) {
        (deps.error ?? console.error)(`Failed to install MCP server: ${error instanceof Error ? error.message : String(error)}`);
        process.exitCode = 1;
      }
    });
}
