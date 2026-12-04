# syntax=docker/dockerfile:1
# Multi-stage container for the PostgresAI MCP server (stdio transport).
# Build from repository root:
#   docker build -f cli/Dockerfile -t postgresai-mcp .

FROM oven/bun:1-slim AS bun-bin

FROM node:22-slim AS builder
COPY --from=bun-bin /usr/local/bin/bun /usr/local/bin/bun
WORKDIR /src

# Copy minimal repository-root inputs required by cli build scripts.
COPY reporter/schemas ./reporter/schemas
COPY mon/metrics.yml ./mon/metrics.yml
COPY instances.demo.yml ./instances.demo.yml
COPY .claude/skills/postgresai/SKILL.md ./.claude/skills/postgresai/SKILL.md

# Install production dependencies with npm (avoids Bun container install stalls)
# and bundle the Node-targeted CLI/MCP entrypoint.
COPY cli/package.json ./cli/
WORKDIR /src/cli
RUN npm install --omit=dev --no-audit --no-fund

COPY cli/ ./
RUN bun run build

FROM node:22-alpine AS runtime
LABEL org.opencontainers.image.title="PostgresAI MCP Server" \
      org.opencontainers.image.description="AI-native PostgreSQL observability MCP server for checkup reports, Issues, action items, and monitoring deployment" \
      org.opencontainers.image.source="https://github.com/postgres-ai/postgresai" \
      org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /app

COPY --from=builder /src/cli/dist ./dist
COPY --from=builder /src/cli/package.json ./package.json

USER node
ENTRYPOINT ["node", "/app/dist/bin/postgres-ai.js", "mcp", "start"]
