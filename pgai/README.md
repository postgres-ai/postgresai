# pgai — PostgresAI CLI shorthand

`pgai` is the short-command wrapper for [`postgresai`](https://www.npmjs.com/package/postgresai):
AI-native PostgreSQL observability, monitoring, wait-event/ASH analysis, daily
checkups, and an MCP server for humans and AI agents. Both packages expose the
same CLI; the wrapper depends on the matching `postgresai` release.

## Free PostgreSQL 17-19 agent skills

Install 5 default Apache-2.0 PostgreSQL 17, 18, and 19 engineering skills (`postgres-migrations`, `postgres-query-tuning`, `postgres-schema-design`, `postgres-operations`, `postgres-testing`) plus the optional scoped `postgresai` monitoring skill in Claude Code, Codex, Cursor, OpenCode, or Google Antigravity (requires Node.js 18+; standalone skills require no PostgresAI account or monitoring stack):

```bash
# Install 5 default PG 17-19 skills + scoped postgresai skill
npx pgai skills

# Optional: include postgres-hacking for PostgreSQL C core development
npx pgai skills --include-hacking

# Preview paths, check status, or uninstall cleanly anytime
npx pgai skills --dry-run
npx pgai skills list
npx pgai skills --uninstall
```

Browse all skills at [github.com/postgres-ai/postgresai/tree/main/skills](https://github.com/postgres-ai/postgresai/tree/main/skills) or read the [skills overview](https://postgres.ai/skills) and [installation guide](https://postgres.ai/docs/postgresai-howtos/how-to-install-skills).

## Use with AI agents (monitoring and Console)

Start at [PostgresAI Console](https://console.postgres.ai/addorg): create or select
an organization, then choose **Set up with your AI agent**. Follow the generated
prompt to connect your PostgreSQL database and set up monitoring. For a billed monitoring box,
confirm the subscription price and provide a payment method before deployment.

The scoped [`postgresai` skill](https://gitlab.com/postgres-ai/postgresai/-/blob/main/skills/postgresai/SKILL.md)
and [agent documentation index](https://postgres.ai/llms.txt) guide monitoring setup and
diagnosis using wait events, Active Session History (ASH), daily checkups, and prioritized
Issues with recommendations.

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
