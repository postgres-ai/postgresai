# pgai

Claude Code plugin with the 6 free PostgreSQL 17-19 engineering skills, the `postgresai` platform skill, and the PostgresAI MCP server (`npx -y pgai mcp start`).
The MCP server gives monitoring, health checks, and root cause analysis. It needs Node.js 18+.

```bash
claude plugin marketplace add postgres-ai/postgresai
claude plugin install pgai@postgresai
```

The skill folders are copies of [`skills/`](../../skills). License: Apache-2.0.
