# pgai — PostgresAI CLI shorthand

`pgai` is the short-command wrapper for [`postgresai`](https://www.npmjs.com/package/postgresai):
AI-native PostgreSQL observability, monitoring, wait-event/ASH analysis, daily
checkups, and an MCP server for humans and AI agents. Both packages expose the
same CLI; the wrapper depends on the matching `postgresai` release.

## Use with AI agents

### Free PostgreSQL 17-19 agent skills

Install the bundled Apache-2.0 skills offline without login or a PostgresAI account (requires Node.js 18+):

```bash
# Install 5 core PG 17-19 production skills + scoped postgresai platform skill
npx pgai skills

# Include the opt-in postgres-hacking skill (PostgreSQL C core development)
npx pgai skills --include-hacking

# Preview paths, check status, or uninstall cleanly (modified/unrelated files preserved)
npx pgai skills --dry-run
npx pgai skills list
npx pgai skills --uninstall
```

`npx pgai skills` installs five standalone PostgreSQL engineering skills (`postgres-migrations`, `postgres-query-tuning`, `postgres-schema-design`, `postgres-operations`, `postgres-testing`) plus the scoped [`postgresai`](https://gitlab.com/postgres-ai/postgresai/-/blob/main/skills/postgresai/SKILL.md) platform skill across detected agents (Claude Code, Codex, Cursor, OpenCode, Antigravity, universal `.agents/skills`). Pass `--all` or `--skill <names>` to customize selection, `--force` to overwrite locally modified files, or `--project` to target the current repository.

Prefer only the standalone PostgreSQL skills with zero platform skill? Pick interactively via `npx skills add postgres-ai/postgresai`, or install the Claude Code plugin (`claude plugin marketplace add postgres-ai/postgresai` then `claude plugin install postgres-skills@postgresai`).

### PostgresAI Console & monitoring onboarding

Start at [PostgresAI Console](https://console.postgres.ai/addorg): create or select
an organization, then choose **Set up with your AI agent**. Follow the generated
prompt to connect your PostgreSQL database and set up monitoring. For a billed monitoring box,
confirm the subscription price and provide a payment method before deployment.

Pair the skills with the [agent documentation index](https://postgres.ai/llms.txt)
and [PostgresAI SKILL.md](https://gitlab.com/postgres-ai/postgresai/-/blob/main/skills/postgresai/SKILL.md)
for monitoring setup, wait events, Active Session History (ASH), daily checkups,
and prioritized Issues with recommendations.

### MCP setup

No global npm installation is required. Each client launches `npx -y pgai mcp start`, not a resolved executable inside npm's temporary cache. Node.js 18+ and `npx` must be available in the client's PATH.

- Claude Code: `npx pgai mcp install claude-code` (alias: `claude`)
- Antigravity: `npx pgai mcp install antigravity` (alias: `agy`)
- Codex: `npx pgai mcp install codex`
- Cursor: `npx pgai mcp install cursor`
- OpenCode: `npx pgai mcp install opencode`

Run `npx pgai mcp install` for the interactive menu. Claude Code and Codex must have their own CLI installed; registration uses `claude mcp add -s user postgresai -- npx -y pgai mcp start` and `codex mcp add postgresai -- npx -y pgai mcp start` respectively.
Antigravity writes `~/.gemini/config/mcp_config.json`, Cursor writes `~/.cursor/mcp.json`, and OpenCode writes `~/.config/opencode/opencode.json`. Existing unrelated keys and servers are preserved; malformed configs and symlinked config files or ancestors beneath the resolved home directory are refused without overwriting them. Restart your client after installation.

Manual stdio configuration: command `npx`, arguments `["-y", "pgai", "mcp", "start"]`.

Use `npx pgai auth login` to sign in. For organization-scoped tools, supply
`org_id` when using a global token; a per-organization token supplies its own
organization. Discover organizations with `npx pgai orgs`.

See the [getting-started guide](https://postgres.ai/docs/monitoring/getting-started)
and [PostgresAI monitoring](https://postgres.ai/products/monitoring).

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
