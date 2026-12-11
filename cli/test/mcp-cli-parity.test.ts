/**
 * postgresai#597: every user-facing `pgai` command has an MCP tool or is listed as CLI-only with a
 * reason (lib/mcp-parity.ts), and the README's tool list is tools/list.
 */
import { describe, expect, test } from "bun:test";
import * as fs from "fs";
import * as path from "path";
import type { Command } from "commander";
import { program } from "../bin/postgres-ai";
import { CLI_MCP_PARITY, MCP_ONLY_TOOLS } from "../lib/mcp-parity";
import { mcpTools } from "../lib/mcp-server";

/** Commands a person runs: leaves, and parents with an action of their own (`pgai orgs`); not `help`. */
function userCommands(): string[] {
  const out: string[] = [];
  const walk = (c: Command, prefix: string) => {
    const here = prefix ? `${prefix} ${c.name()}` : c.name();
    const subs = c.commands as Command[];
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const ownAction = !!(c as any)._actionHandler;
    if (here !== "help" && !here.endsWith(" help") && (subs.length === 0 || ownAction)) out.push(here);
    for (const s of subs) walk(s, here);
  };
  for (const s of program.commands as Command[]) walk(s, "");
  return out.sort();
}

const toolNames = () => mcpTools().map((t) => t.name).sort();

describe("CLI ↔ MCP parity (postgresai#597)", () => {
  test("every user-facing pgai command has a tool or a CLI-only reason, and nothing else is listed", () => {
    const commands = userCommands();
    expect(commands.filter((c) => !(c in CLI_MCP_PARITY))).toEqual([]);
    expect(Object.keys(CLI_MCP_PARITY).filter((c) => !commands.includes(c)).sort()).toEqual([]);
    for (const [command, p] of Object.entries(CLI_MCP_PARITY)) {
      if ("cliOnly" in p) expect({ command, reason: p.cliOnly.trim().length > 20 }).toEqual({ command, reason: true });
    }
  });

  test("each tool named in the map exists, and each tool maps from a command or is listed as MCP-only", () => {
    const tools = toolNames();
    const mapped = Object.values(CLI_MCP_PARITY).flatMap((p) => ("tool" in p ? [p.tool] : []));
    expect(mapped.filter((t) => !tools.includes(t))).toEqual([]);
    expect(tools.filter((t) => !mapped.includes(t) && !(t in MCP_ONLY_TOOLS))).toEqual([]);
    expect(Object.keys(MCP_ONLY_TOOLS).filter((t) => !tools.includes(t) || mapped.includes(t))).toEqual([]);
  });

  test("the README's tool list is tools/list", () => {
    const readme = fs.readFileSync(path.join(import.meta.dir, "..", "README.md"), "utf8");
    const section = readme.slice(readme.indexOf("Tools exposed"), readme.indexOf("#### `attachments` parameter"));
    const listed = [...section.matchAll(/^- `([a-z_]+)`:/gm)].map((m) => m[1]).sort();
    expect(listed).toEqual(toolNames());
    expect(section).toContain(`Tools exposed (${toolNames().length};`);
    // The detailed reference has a line for every tool too.
    const doc = fs.readFileSync(path.join(import.meta.dir, "..", "docs", "mcp-tools.md"), "utf8");
    expect([...doc.matchAll(/^- `([a-z_]+)`:/gm)].map((m) => m[1]).sort()).toEqual(toolNames());
  });
});
