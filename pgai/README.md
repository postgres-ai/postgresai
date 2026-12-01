# pgai — PostgresAI CLI shorthand

`pgai` is the short-command wrapper for [`postgresai`](https://www.npmjs.com/package/postgresai):
AI-native PostgreSQL observability, monitoring, wait-event/ASH analysis, daily
checkups, and an MCP server for humans and AI agents. Both packages expose the
same CLI; the wrapper depends on the matching `postgresai` release.

## Use with AI agents

Start at [PostgresAI Console](https://console.postgres.ai/addorg): create or select
an organization, then choose **Set up with your AI agent**. Follow the generated
prompt to connect your PostgreSQL database and set up monitoring. For a billed monitoring box,
confirm the subscription price and provide a payment method before deployment.

Give Claude Code, Codex, or another coding agent the
[PostgresAI SKILL.md](https://gitlab.com/postgres-ai/postgresai/-/blob/main/.claude/skills/postgresai/SKILL.md)
and the [agent documentation index](https://postgres.ai/llms.txt).
The skill guides monitoring setup and diagnosis using wait events, Active Session
History (ASH), daily checkups, and prioritized Issues with recommendations.

Install the skill for your agent (the `skills` installer requires Node.js 22.20+):

```bash
npx skills add postgres-ai/postgresai --skill postgresai
```

### MCP setup

Install the CLI globally. The MCP client then runs a fixed executable, not a file
in npm’s temporary npx cache:

```bash
npm install -g postgresai
```

Then add the MCP server to your AI coding tool:

- Claude Code: `postgresai mcp install claude-code`
- Cursor: `postgresai mcp install cursor`
- Codex: `codex mcp add postgresai -- postgresai mcp start`
- Other clients: add a stdio server with the command `postgresai mcp start`

Use `npx postgresai auth login` to sign in. For organization-scoped tools, supply
`org_id` when using a global token; a per-organization token supplies its own
organization. Discover organizations with `npx postgresai orgs`.

See the [getting-started guide](https://postgres.ai/docs/monitoring/getting-started)
and [PostgresAI monitoring](https://postgres.ai/products/monitoring).

## Installation and CLI usage

Requires Node.js 18 or higher. Run without a global installation:

```bash
npx pgai --help
```

This is equivalent to `npx postgresai --help`. For MCP installation, use the
global setup above. For a global installation, install the canonical
package, which provides both the `postgresai` and `pgai` command aliases:

```bash
npm install -g postgresai
pgai --help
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
