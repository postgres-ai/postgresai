# pgai: PostgresAI CLI shorthand

`pgai` is the short-command wrapper for [`postgresai`](https://www.npmjs.com/package/postgresai): free PostgreSQL 17-19 engineering skills (`npx pgai skills`), continuous Postgres health analysis, Cliffs & Walls problem forecasting, enterprise Active Session History (ASH / AAS), AI-assisted root-cause analysis (RCA), thin-cloned database experiments (DBLab / Joe), v4 Parquet + DuckDB SQL telemetry (`pgai-mon`), and a 29-tool MCP server (+ 18 DBLab/Joe tools via `--surface dblab|all`). Both packages expose the same CLI; `pgai` depends on the matching `postgresai` release.

## Use with AI agents

PostgresAI works directly with **Antigravity, OpenCode, Claude Code, Codex, and Cursor**.

### Free PostgreSQL 17-19 agent skills

Install the bundled Apache-2.0 skills offline without login or a PostgresAI account (requires Node.js 18+):

```bash
# Install 5 core PG 17-19 production skills + scoped postgresai platform skill
npx pgai skills

# Include postgres-hacking (PostgreSQL C core) or target the current repository
npx pgai skills --include-hacking
npx pgai skills --all
npx pgai skills --project

# Preview paths, check status, or remove cleanly (modified/unrelated files preserved)
npx pgai skills --dry-run
npx pgai skills list
npx pgai skills remove            # aliases: rm, uninstall, --uninstall
```

`npx pgai skills` installs five standalone PostgreSQL engineering skills (`postgres-migrations`, `postgres-query-tuning`, `postgres-schema-design`, `postgres-operations`, `postgres-testing`) plus the scoped [`postgresai`](https://gitlab.com/postgres-ai/postgresai/-/blob/main/skills/postgresai/SKILL.md) platform skill across detected agents (Antigravity, OpenCode, Claude Code, Codex, Cursor, and universal `.agents/skills`). Pass `--skill <names>` to customize selection or `--force` to overwrite locally modified files.

Want only the standalone PostgreSQL skills without the platform skill? Pick them interactively via `npx skills add postgres-ai/postgresai`, or install the Claude Code plugin (`claude plugin marketplace add postgres-ai/postgresai` then `claude plugin install postgres-skills@postgresai`).

### PostgresAI Console & monitoring onboarding

Start at [PostgresAI Console](https://console.postgres.ai/addorg), create or pick an organization, and choose **Set up with your AI agent**. Follow the generated prompt to connect your PostgreSQL database and deploy monitoring (for a billed monitoring box, confirm the subscription price and add a payment method before deployment).

Pair the skills with [postgres.ai/llms.txt](https://postgres.ai/llms.txt) and [PostgresAI SKILL.md](https://gitlab.com/postgres-ai/postgresai/-/blob/main/skills/postgresai/SKILL.md) for telemetry setup, database health analysis, Cliffs & Walls forecasting, AI-assisted RCA with wait events and Active Session History (ASH), and prioritized Issues with recommendations.

### MCP setup

Register the 29-tool stdio MCP server with one command (pass `--surface dblab` for the 18 DBLab/Joe tools, or `--surface all` for all 47; requires Node.js 18+ and `npx` in your client's `PATH`; no global npm install needed):

```bash
# Interactive menu
npx pgai mcp install

# Or register directly for your client
npx pgai mcp install antigravity   # alias: agy
npx pgai mcp install opencode
npx pgai mcp install claude-code   # alias: claude
npx pgai mcp install codex
npx pgai mcp install cursor
```

Each client launches `npx -y pgai mcp start` directly rather than caching a temporary binary path. Restart your client after installation, then sign in with `npx pgai auth login` and list organizations with `npx pgai orgs` (under a global token, pass `org_id` to org-scoped tools; a per-organization token supplies its own org).

<details>
<summary>Client config paths and manual stdio setup</summary>

- **Antigravity:** writes `~/.gemini/config/mcp_config.json`.
- **OpenCode:** writes `~/.config/opencode/opencode.json`.
- **Cursor:** writes `~/.cursor/mcp.json`.
- **Claude Code / Codex:** requires their own CLI installed; runs `claude mcp add -s user postgresai -- npx -y pgai mcp start` and `codex mcp add postgresai -- npx -y pgai mcp start`.
- **Safety:** Existing unrelated keys and servers are preserved. Malformed configs and symlinked config files (or symlinked parent directories under home) are refused without overwriting.
- **Manual stdio config:** command `npx`, arguments `["-y", "pgai", "mcp", "start"]`.

</details>

See the [getting-started guide](https://postgres.ai/docs/monitoring/getting-started) and [PostgresAI monitoring](https://postgres.ai/products/monitoring).

## Installation and CLI usage

Requires Node.js 18 or higher. Run without a global installation:

```bash
npx pgai --help
```

For reproducible installs, pin the package version approved for your environment.
Docker and Docker Compose are needed for self-hosted monitoring, not for displaying
CLI help or connecting an MCP client to the PostgresAI API.

## Reference and support

- [Full CLI reference](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/README.md)
- [Documentation](https://postgres.ai/docs)
- [Agent documentation index](https://postgres.ai/llms.txt)
- [Source repository](https://gitlab.com/postgres-ai/postgresai)
- [Report an issue](https://gitlab.com/postgres-ai/postgresai/-/issues)

Licensed under Apache-2.0.
