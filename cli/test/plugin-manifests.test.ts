import { describe, expect, test } from "bun:test";
import { existsSync, lstatSync, readFileSync, readdirSync, statSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dir, "../..");
const read = (file: string) => readFileSync(resolve(root, file), "utf8");
const claudePluginNames = ["postgres-skills", "pgai", "dblab"];
const claudePluginFiles = claudePluginNames.map((name) => `plugins/${name}/.claude-plugin/plugin.json`);
const manifestFiles = [
  ".claude-plugin/marketplace.json", ".antigravity-plugin/plugin.json", "mcp_config.json",
  ".codex-plugin/plugin.json", ".agents/plugins/marketplace.json", ...claudePluginFiles,
];
const [marketplace, antigravity, mcp, codex, codexMarketplace, ...claudePlugins] =
  manifestFiles.map((file) => JSON.parse(read(file)));
const claudePlugin = (name: string) => claudePlugins[claudePluginNames.indexOf(name)];
const standaloneSkills = [
  "postgres-migrations", "postgres-query-tuning", "postgres-schema-design",
  "postgres-operations", "postgres-testing", "postgres-hacking",
];
const expectedSkills: Record<string, string[]> = {
  "postgres-skills": standaloneSkills,
  pgai: [...standaloneSkills, "postgresai"],
  dblab: ["dblab-cloud-setup", "dblab-daily-agent"],
};
const postgresaiServer = { command: "npx", args: ["-y", "pgai", "mcp", "start"] };

describe("official agent plugin manifests", () => {
  test("all manifests parse and new text contains no Unicode em-dashes", () => {
    for (const file of manifestFiles) expect(JSON.parse(read(file))).toBeObject();
    const readmeFiles = claudePluginNames.map((name) => `plugins/${name}/README.md`);
    for (const file of [...manifestFiles, ...readmeFiles, "cli/test/plugin-manifests.test.ts"]) {
      expect(read(file)).not.toContain("\u2014");
    }
  });

  test("each Claude plugin has its own root and identity", () => {
    // A shared root plugin.json renames every entry that uses it.
    expect(existsSync(resolve(root, ".claude-plugin/plugin.json"))).toBe(false);
    expect(marketplace.name).toBe("postgresai");
    expect(marketplace.plugins.map((plugin: any) => plugin.name)).toEqual(claudePluginNames);
    for (const entry of marketplace.plugins) {
      expect(entry.source).toBe(`./plugins/${entry.name}`);
      expect(claudePlugin(entry.name).name).toBe(entry.name);
      expect(claudePlugin(entry.name).description).toBe(entry.description);
      expect(statSync(resolve(root, entry.source, "README.md")).isFile()).toBe(true);
    }
    expect(codex.name).toBe("pgai");
    expect(antigravity.name).toBe("postgresai");
    for (const plugin of [codex, antigravity, marketplace.metadata, ...marketplace.plugins, ...claudePlugins]) {
      expect(plugin.version).toBe("1.2.0");
    }
    for (const plugin of [codex, antigravity, ...claudePlugins]) {
      expect(plugin.description.length).toBeGreaterThan(0);
      expect(plugin.author.name).toBe("PostgresAI");
      expect(plugin.homepage).toBe("https://postgres.ai");
      expect(plugin.repository).toBe("https://github.com/postgres-ai/postgresai");
    }
    for (const plugin of [codex, ...claudePlugins]) {
      expect(plugin.author.email).toBe("team@postgres.ai");
      expect(plugin.license).toBe("Apache-2.0");
    }
  });

  test("Claude plugin roots hold exact copies of every skill folder", () => {
    const covered = new Set<string>();
    for (const entry of marketplace.plugins) {
      // Under default strict mode, plugin.json and the plugin root are the authority.
      expect(entry).not.toHaveProperty("strict");
      expect(entry).not.toHaveProperty("skills");
      const dir = resolve(root, entry.source, "skills");
      const skills = readdirSync(dir).sort();
      expect(skills).toEqual([...expectedSkills[entry.name]].sort());
      for (const skill of skills) {
        // Real folders, not symlinks: the directory profile and Git without
        // core.symlinks do not read links. To resync a copy, run:
        // rsync -a --delete skills/<name>/ plugins/<plugin>/skills/<name>/
        const copy = resolve(dir, skill);
        const source = resolve(root, "skills", skill);
        expect(lstatSync(copy).isDirectory()).toBe(true);
        const files = readdirSync(copy, { recursive: true }).map(String).sort();
        expect(files).toEqual(readdirSync(source, { recursive: true }).map(String).sort());
        for (const file of files) {
          const stat = lstatSync(resolve(copy, file));
          expect(stat.isSymbolicLink()).toBe(false);
          if (stat.isFile()) expect(readFileSync(resolve(copy, file)).equals(readFileSync(resolve(source, file)))).toBe(true);
        }
        expect(files).toContain("SKILL.md");
        covered.add(skill);
      }
    }
    const directories = readdirSync(resolve(root, "skills"), { withFileTypes: true })
      .filter((entry) => entry.isDirectory()).map((entry) => entry.name);
    expect([...covered].sort()).toEqual(directories.sort());
  });

  test("only the pgai plugin root wires MCP", () => {
    expect(existsSync(resolve(root, ".mcp.json"))).toBe(false);
    for (const name of claudePluginNames) {
      expect(existsSync(resolve(root, "plugins", name, ".mcp.json"))).toBe(false);
      if (name === "pgai") {
        expect(claudePlugin(name).mcpServers).toEqual({ postgresai: postgresaiServer });
      } else {
        expect(claudePlugin(name)).not.toHaveProperty("mcpServers");
      }
    }
    for (const entry of marketplace.plugins) expect(entry).not.toHaveProperty("mcpServers");
    expect(mcp).toEqual({ mcpServers: { postgresai: postgresaiServer } });
  });

  test("native manifests reference existing skills, MCP config, and icons", () => {
    expect(codex.skills).toBe("./skills/");
    expect(statSync(resolve(root, codex.skills)).isDirectory()).toBe(true);
    expect(codex.mcpServers).toBe("./mcp_config.json");
    expect(JSON.parse(read(codex.mcpServers))).toEqual(mcp);
    expect(statSync(resolve(root, antigravity.logo)).isFile()).toBe(true);
    expect(antigravity.logo).toBe("assets/icon.png");
    expect(codex.interface.logo).toBe("./assets/icon.png");
    const icon = readFileSync(resolve(root, "assets/icon.png"));
    for (const name of claudePluginNames) {
      // The directory profile rejects a symlinked icon (ICON_INVALID), so each root holds a copy.
      const pluginIcon = resolve(root, "plugins", name, "assets/icon.png");
      expect(claudePlugin(name).icon).toBe("./assets/icon.png");
      expect(lstatSync(pluginIcon).isFile()).toBe(true);
      expect(readFileSync(pluginIcon).equals(icon)).toBe(true);
    }
    expect(icon.subarray(0, 8).toString("hex")).toBe("89504e470d0a1a0a");
    expect(icon.readUInt32BE(16)).toBe(600);
    expect(icon.readUInt32BE(20)).toBe(600);
  });

  test("Codex marketplace resolves the local plugin and exposes its install policy", () => {
    expect(codexMarketplace.name).toBe("postgresai");
    expect(codexMarketplace.interface).toEqual({ displayName: "PostgresAI" });
    expect(codexMarketplace.plugins).toEqual([{
      name: codex.name,
      source: { source: "local", path: "./" },
      policy: { installation: "AVAILABLE", authentication: "ON_INSTALL" },
      category: "Developer Tools",
    }]);
    expect(codex.interface).toMatchObject({
      displayName: "PostgresAI", developerName: "PostgresAI",
      category: "Developer Tools", capabilities: ["Read", "Write"],
      websiteURL: "https://postgres.ai",
    });
    expect(codex.interface.shortDescription.length).toBeGreaterThan(0);
  });
});
