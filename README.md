<div align="center">

# PostgresAI

### AI-native PostgreSQL observability

[![npm](https://img.shields.io/npm/v/postgresai?style=flat-square&logo=npm)](https://www.npmjs.com/package/postgresai)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue?style=flat-square)](LICENSE)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14--18-336791?style=flat-square&logo=postgresql&logoColor=white)](https://postgresql.org)
[![CLI Coverage](https://img.shields.io/gitlab/pipeline-coverage/postgres-ai%2Fpostgresai?branch=main&job_name=cli%3Anode%3Atests&label=CLI%20coverage&style=flat-square)](https://gitlab.com/postgres-ai/postgresai/-/pipelines)
[![Reporter Coverage](https://img.shields.io/gitlab/pipeline-coverage/postgres-ai%2Fpostgresai?branch=main&job_name=reporter%3Atests&label=Reporter%20coverage&style=flat-square)](https://gitlab.com/postgres-ai/postgresai/-/pipelines)

**Monitoring, health checks, and root cause analysis — built for humans and AI agents**

[PostgresAI Console](https://console.postgres.ai/addorg) ·
[Documentation](https://postgres.ai/docs) ·
[Get started](#get-started)

</div>

<div align="center">
<img src="assets/postgresai.png" alt="postgresai" width="500">
</div>


Battle-tested in PostgresAI team's work with [companies like GitLab, Miro, Chewy, Suno, Supabase, Gadget, and more](https://postgres.ai) — now packaged for easy use by humans and AI agents.

## Why PostgresAI?

Traditional monitoring tools give you dashboards. **`postgresai` gives AI agents the context they need to actually fix problems.**

- **Structured for AI** — Reports and metrics designed for LLM consumption
- **Issues workflow** — Track problems from detection to resolution
- **45+ health checks** — Bloat, indexes, queries, settings, security
- **Active Session History** — Postgres's answer to Oracle ASH
- **Expert dashboards** — Four Golden Signals methodology

Part of [Self-Driving Postgres](https://postgres.ai/blog/20250725-self-driving-postgres) — PostgresAI's open-source initiative to make Postgres autonomous.

## Get started

### 1. Open PostgresAI Console

Go to [PostgresAI Console](https://console.postgres.ai/addorg), create or select
an organization, and choose **Set up with your AI agent**.

### 2. Give your AI agent the setup prompt

Follow the Console's generated prompt with Claude Code, Codex, or another coding
agent. The [PostgresAI SKILL.md](.claude/skills/postgresai/SKILL.md) guides database
connection, monitoring setup, and diagnosis from PostgresAI's reports and Issues.
The [agent documentation index](https://postgres.ai/llms.txt) provides additional
context. See the [getting-started guide](https://postgres.ai/docs/monitoring/getting-started)
for the full flow.

### 3. Confirm your plan and price

[Cloud plans](https://postgres.ai/pricing) include **Starter at $16/cluster/month**
and **Scale at $512/cluster/month**. Confirm the actual subscription quote,
including any coupon, and provide a payment method before a billed deployment.
The monitoring stack is also available for **self-hosting under Apache 2.0**;
you operate and pay for your own infrastructure.

### 4. Review findings

Your agent sets up monitoring and reports findings from PostgresAI. Use
[PostgresAI Console](https://console.postgres.ai) for reports, prioritized Issues,
and remediation tracking. Ask the agent to explain recommendations before
approving changes to your database.

For MCP integration, see [MCP setup](#mcp-server-claude-code-cursor-windsurf).

## Self-hosted monitoring stack

For continuous monitoring with dashboards, install the full stack on a Linux machine with Docker:

```bash
# Quick demo with sample data
npx postgresai mon local-install --demo
# → Open http://localhost:3000

# Production setup (Linux + Docker required)
npx postgresai prepare-db postgresql://admin@host:5432/dbname  # Create monitoring role with minimal permissions
npx postgresai mon local-install --api-key=YOUR_TOKEN --db-url="postgresql://..."
```

Get your API key at [console.postgres.ai](https://console.postgres.ai) — or use the fully managed version there.

### Production-safe

All diagnostic queries are carefully designed to avoid the [observer effect](https://en.wikipedia.org/wiki/Observer_effect_(information_technology)) — they use timeouts, row limits, and non-blocking approaches. Battle-tested on production databases with dozens of TiB of data, hundreds of kTPS, and millions of DB objects.

Preview the setup SQL before running:

```bash
npx postgresai prepare-db --print-sql postgresql://...   # Review what will be created
```

The `prepare-db` step creates a read-only `postgres_ai_mon` user with minimal permissions, enables `pg_stat_statements`, and creates `postgres_ai` schema with a few helper views.

## What's inside

| Component | Purpose |
|-----------|---------|
| **Standalone checkup** | Instant health checks — no setup needed |
| **Grafana dashboards** | 13+ expert views: Node Overview, Query Analysis, Wait Events, Indexes, Tables, Replication, and more |
| **Scheduled reports** | 45+ metrics collected continuously via pgwatch |
| **Metrics collection** | pgwatch v3 + VictoriaMetrics |
| **AI-ready output** | Structured JSON for Claude, GPT, and other agents |
| **Claude Code plugin** | Slash commands for health checks in your IDE |
| **MCP server** | Work with Issues from [console.postgres.ai](https://console.postgres.ai) in AI coding tools |

## For AI developers

`postgresai` is designed to feed AI agents with structured PostgreSQL diagnostics.

### Claude Code plugin

Install from the marketplace:

```bash
claude plugin marketplace add postgres-ai/postgresai
claude plugin install pgai@postgresai
```

Then ask Claude to check your database. The `postgresai` skill
([SKILL.md](.claude/skills/postgresai/SKILL.md)) deploys PostgresAI
monitoring and reports the problems with exact fixes. Other agents
install the skill with `npx skills add postgres-ai/postgresai --skill postgresai`.

Work with Issues from [console.postgres.ai](https://console.postgres.ai):

```
/pgai:issues
```

<details>
<summary>See demo</summary>
<div align="center">
<img src="assets/demo-claude-code.gif" alt="Claude Code plugin demo" width="700">
</div>
</details>

### MCP server (Claude Code, Cursor, Windsurf)

The CLI supports `npx postgresai mcp install` and `npx postgresai mcp start`.
For persistent client configuration, install globally first so the client does
not depend on a temporary npx cache path:

```bash
npm install -g postgresai
postgresai mcp install claude-code
# Or: postgresai mcp install cursor
```

For a client with manual stdio configuration, use `postgresai mcp start` as the
server command. Sign in with `npx postgresai auth login`. See the
[CLI MCP setup guide](cli/README.md#mcp-setup) for client-specific commands.

<details>
<summary>See demo</summary>
<div align="center">
<img src="assets/demo-mcp.gif" alt="MCP install demo" width="700">
</div>
</details>

This enables AI agents to work with Issues and Action Items from [console.postgres.ai](https://console.postgres.ai) directly within your IDE.

### Optional: standalone CLI checkups

For an ad hoc local report instead of the primary Console + AI agent setup:

```bash
npx postgresai checkup --no-upload --json --check-id H002 postgresql://user@host:5432/dbname
```

This runs locally and uploads nothing. `--json` prints the JSON reports; add
`--output <dir>` to save them as files. Without either option, the CLI prints
a summary, not JSON reports. See the
[CLI reference](cli/README.md) for advanced checkup usage.

## Requirements

**For standalone checkups:**
- Node.js 18+ (includes npm/npx)
- Network access to PostgreSQL 14-18

**For full monitoring stack:**
- Linux machine with Docker
- `pg_stat_statements` extension enabled

## Tips

- **Short alias:** `pgai` is also provided by the `postgresai` package
- **Can I use it without registration on console.postgres.ai?** Yes, both standalone checkups and self-hosted monitoring are open-source and can be used without any connection to console.postgres.ai. For offline use:
    - Standalone checkup: use `--no-upload`
    - Full monitoring: omit `--api-key`
- **Managed version:** Standalone checkups find problems. The managed version at [console.postgres.ai](https://console.postgres.ai) also explains how to fix them and provides an Issues workflow to track fixes

## Links

| | |
|---|---|
| **Console** | [Set up with your AI agent](https://console.postgres.ai/addorg) |
| **Agent skill** | [SKILL.md](.claude/skills/postgresai/SKILL.md) · [llms.txt](https://postgres.ai/llms.txt) |
| **Plans** | [Pricing](https://postgres.ai/pricing) |
| **Docs** | [postgres.ai/docs](https://postgres.ai/docs) |
| **Issues** | [GitLab](https://gitlab.com/postgres-ai/postgresai/-/issues) |
| **Community** | [Postgres.FM](https://postgres.fm) · [Postgres.TV](https://postgres.tv) |

---

<div align="center">

**[PostgresAI](https://postgres.ai)** — Self-Driving Postgres

</div>

## 🎯 Use cases

**For developers:**
```bash
postgresai mon local-install --demo
```
Get a complete monitoring setup with demo data in under 2 minutes.

**For production:**
```bash
postgresai mon local-install --api-key=your_key
# Then add your databases
postgresai mon targets add "postgresql://user:pass@host:port/DB"
```

## 🔧 Management commands

```bash
# Instance management
postgresai mon targets add "postgresql://user:pass@host:port/DB"
postgresai mon targets list
postgresai mon targets test my-DB

# Service management
postgresai mon status
postgresai mon logs
postgresai mon restart

# Health check
postgresai mon health
```

## 🔄 Upgrading

> ⚠️ **Breaking change in 0.15.0 — bundled PostgreSQL 15 → 17 requires a data migration.**
>
> 0.15.0 upgrades the stack's bundled PostgreSQL from 15 to 17 (`sink-postgres`, and on the
> demo `target-db` / `target-standby`). PostgreSQL's on-disk format is not compatible across major
> versions, so the new images **refuse to start** on a PostgreSQL 15 data directory — an in-place
> upgrade will not come up until you migrate the data. Nothing is deleted automatically, and your
> externally-monitored databases are unaffected, but you must act on the bundled databases before
> bringing the stack up.
>
> **`sink-postgres`** stores your historical monitoring measurements, so choose one:
> - **Preserve history** — while still on the old images, dump it, then restore after the upgrade:
>   ```bash
>   # before `mon stop`/upgrade, with sink-postgres (PG15) running:
>   docker compose exec sink-postgres pg_dumpall -U postgres > sink-pg15.sql
>   # after the stack is on PG17 (sink-postgres recreated empty):
>   docker compose exec -T sink-postgres psql -U postgres < sink-pg15.sql
>   ```
> - **Start fresh** — remove its volume so PostgreSQL 17 initializes a clean data directory.
>   This **discards all previously collected monitoring measurements** (new metrics accumulate
>   from scratch); find the volume with `docker volume ls | grep sink_postgres_data`, then
>   `docker volume rm <name>` while the stack is stopped.
>
> The demo `target-db` / `target-standby` hold only throwaway sample data — just reset their
> volumes the same way (or re-run `postgresai mon local-install --demo` to recreate them).
>
> Keep the old PostgreSQL 15 volume as a backup until you have verified PostgreSQL 17. The full
> upgrade steps are below; see also the
> [monitoring upgrade docs](https://postgres.ai/docs/monitoring/getting-started).

To upgrade PostgresAI monitoring to a newer version:

### Step 1: Update the CLI

```bash
npm install -g postgresai@0.15.0
```

Or if you're using npx:
```bash
npx postgresai@0.15.0 --version  # verify the new version
```

### Step 2: Stop running services

```bash
postgresai mon stop
```

### Step 3: Pull new Docker images and restart

`mon update` migrates `.env` (adds any newly-required keys), refreshes `docker-compose.yml` to the new stack version, and pulls images — all while preserving your user-managed `instances.yml`. It does **not** change `PGAI_TAG`, so set the new image tag yourself first — otherwise `mon update` just re-pulls and restarts the *old* version:

```bash
# In your monitoring directory (typically ~/.postgres_ai/), edit .env and set
# PGAI_TAG to the version you are upgrading to (it should match your new CLI
# version), e.g. for the 0.15 line:  PGAI_TAG=0.15.0
postgresai mon update
postgresai mon start
```

This will:
- Add any newly required `.env` keys for the newer stack (existing values, your secrets, and `instances.yml` targets are preserved)
- Refresh `docker-compose.yml` to match the new stack version on non-git installs (e.g. npx / `npm install -g`), backing up the old file as `docker-compose.yml.bak-<oldtag>-<hash>` (the original is never overwritten on repeated runs) — this is what wires newly-required service config such as `VM_AUTH_*` on `sink-prometheus`. The fetched compose is validated before it replaces your working one, so a network proxy/login page can never clobber it. Git checkouts already get this via `git pull`, so it is skipped for them.
- Pull the Docker images for the `PGAI_TAG` you set
- Start the services on the new images

Monitoring v4 (`pgai-mon`) is a different stack, installed and updated by the 4.x CLI (`npm i -g postgresai@<4.x-version>`, then its `mon update`; `npm view postgresai dist-tags` lists the versions). Do not set `PGAI_TAG` to a 4.x version for this CLI. On a v4 install, this CLI's `mon update`, `mon update-config`, `mon local-install` and `mon deploy --self-hosted` change nothing, printing how to stay on v4 and the steps back to the old stack; `mon local-install --tag 4.x` is refused the same way.

> **Note:** The `.env` file contains configuration for the monitoring stack, including `PGAI_TAG` (the Docker image version tag), `REPLICATOR_PASSWORD` (generated password for the demo standby replication user), `VM_AUTH_USERNAME`, `VM_AUTH_PASSWORD`, and optionally `GF_SECURITY_ADMIN_PASSWORD` (Grafana admin password) and `PGAI_REGISTRY` (custom Docker registry). `postgresai mon local-install` preserves existing `REPLICATOR_PASSWORD` and `VM_AUTH_*` values or generates new ones when they are missing; Docker Compose requires these values and does not use known default passwords. It also holds the VictoriaMetrics admin-endpoint keys `VM_DELETE_AUTH_KEY`, `VM_SNAPSHOT_AUTH_KEY`, `VM_FORCE_MERGE_AUTH_KEY` and `VM_PPROF_AUTH_KEY` (added in 0.17, see #359), which follow the same preserve-or-generate lifecycle and guard the endpoints that can destroy the metrics store.

> **In-place upgrade note:** Newer stack versions can require both additional `.env` keys and a matching `docker-compose.yml` (e.g., `VM_AUTH_USERNAME` / `VM_AUTH_PASSWORD` and the `sink-prometheus` auth wiring were added in 0.15 for VictoriaMetrics basic auth). `postgresai mon local-install -y`, `postgresai mon update`, and `postgresai mon update-config` all perform a purely-additive `.env` migration on every run (existing values preserved verbatim; newly-required keys appended with safe random defaults) **and** refresh `docker-compose.yml` to the new stack version on non-git installs (npx / `npm install -g`), backing up the old compose as `docker-compose.yml.bak-<oldtag>-<hash>` (the pristine original is preserved across repeated runs; the fetched compose is validated as a real stack file before it replaces yours). This closes the prior gap where npx upgrades kept a stale 0.14 compose and `sink-prometheus` crashed with `missing "VM_AUTH_USERNAME" env var`. If you run `docker compose` directly and maintain `.env` yourself, add `VM_AUTH_USERNAME=vmauth` and a non-empty `VM_AUTH_PASSWORD` before upgrading, or run `postgresai mon update-config` once to have the CLI fill them in (and refresh the compose) for you. To rotate the VictoriaMetrics auth password, run `VM_AUTH_PASSWORD="$(openssl rand -base64 18)" ./scripts/rotate-vm-auth.sh` from the monitoring directory; the script updates `.env` and recreates `sink-prometheus` plus `grafana` together so datasource provisioning cannot reinsert stale credentials on restart. 0.17 added the VictoriaMetrics admin-endpoint keys the same way (`VM_DELETE_AUTH_KEY`, `VM_SNAPSHOT_AUTH_KEY`, `VM_FORCE_MERGE_AUTH_KEY`, `VM_PPROF_AUTH_KEY`); because those flags live on the `sink-prometheus` command line, `mon update` and `mon update-config` bring that one service in line with the compose file after adding them — a plain `mon restart` is `docker compose restart` and would report success while leaving the old, keyless container running. `rotate-vm-auth.sh` does not touch the admin keys: to rotate one, edit `.env` and run `docker compose up -d --no-deps sink-prometheus` on a running stack (`--no-deps` avoids re-running `config-init`, which would re-seed `prometheus.yml` from the image).

**Alternative: Manual upgrade**

If you prefer more control:

```bash
# Update the PGAI_TAG in .env to match your target stack version
# Edit .env and set PGAI_TAG=0.15.0

# Migrate .env to add any newly-required keys (e.g. VM_AUTH_* for 0.15+)
postgresai mon update-config

# Pull new images
docker compose pull

# Start services
postgresai mon start
```

### Verify the upgrade

After upgrading, verify services are running correctly:

```bash
postgresai mon status
postgresai mon health
```

Check Grafana dashboards at http://localhost:3000 to confirm metrics are being collected.

## ☸️ Kubernetes deployment

Deploy PostgresAI monitoring to Kubernetes using helm:

```bash
# Install from the helm chart directory
helm install postgres-ai-monitoring ./postgres_ai_helm

# Or install from a release (replace <VERSION> with the desired release, e.g. 0.14.0)
curl -LO https://gitlab.com/postgres-ai/postgresai/-/releases/helm-v<VERSION>/downloads/postgres-ai-monitoring-chart.tgz
helm install postgres-ai-monitoring postgres-ai-monitoring-chart.tgz

# Customize installation
helm install postgres-ai-monitoring ./postgres_ai_helm -f custom-values.yaml
```

### Helm chart features

- Complete monitoring stack for Kubernetes
- pgwatch, VictoriaMetrics, and Grafana
- Automated report generation via CronJobs
- Node exporter and cAdvisor for system metrics
- Configurable resource limits and persistence

### Helm chart documentation

- [README](./postgres_ai_helm/README.md): Quick start and overview
- [INSTALLATION_GUIDE](./postgres_ai_helm/INSTALLATION_GUIDE.md): Detailed installation instructions
- [RELEASE](./postgres_ai_helm/RELEASE.md): Release process for maintainers

### Creating helm releases

For maintainers creating new helm chart releases:

```bash
cd postgres_ai_helm

# Test the chart locally
./test-release.sh

# Create a new release (e.g. 0.14.0)
./release.sh <VERSION>
```

This automatically:
- Updates Chart.yaml with the new version
- Creates a git tag
- Triggers GitLab CI/CD to package and publish the chart
- Creates a GitLab release with the packaged chart

## 📋 Checkup reports

PostgresAI monitoring generates automated health check reports based on [postgres-checkup](https://gitlab.com/postgres-ai/postgres-checkup). Each report has a unique check ID and title:

### A. General / Infrastructural
| Check ID | Title |
|----------|-------|
| A001 | System information |
| A002 | Version information |
| A003 | Postgres settings |
| A004 | Cluster information |
| A005 | Extensions |
| A006 | Postgres setting deviations |
| A007 | Altered settings |
| A008 | Disk usage and file system type |

A005 reads every database that accepts connections, each over its own connection with
the checkup's credentials (at most 100 databases, within 60 seconds): installed
extensions with versions, index counts per access method and the extension of their
operator classes, row security policies, extended statistics and deferrable unique or
primary-key constraints. From the connected
database it adds the logical slots with their plugin, the non-superuser roles with
CREATE on each database, and the roles that can use replication. MD5 password hashes
(pg_authid) and pg_hba.conf rules need a superuser: for any other role they are
recorded as unknown, with the reason, never as none. A database that is not read is
listed with the reason.

A monitoring box writes A005 too: its reporter reads each monitored node once a day with
the connection pgwatch uses (the node's `conn_str`), each query in its own read-only
transaction. A node it cannot reach is listed with the reason and no database.

### D. Monitoring / Troubleshooting
| Check ID | Title |
|----------|-------|
| D004 | pg_stat_statements and pg_stat_kcache settings |

### F. Autovacuum, Bloat
| Check ID | Title |
|----------|-------|
| F001 | Autovacuum: current settings |
| F004 | Autovacuum: heap bloat (estimated) |
| F005 | Autovacuum: index bloat (estimated) |
| F009 | Xmin horizon and blockers |

F009 includes a 500-character query preview only when the checkup role can read all
statistics. Disable preview capture with
`PGOPTIONS='-c postgresai.capture_query_preview=off' postgresai checkup ...`.

### G. Performance / Connections / Memory-related settings
| Check ID | Title |
|----------|-------|
| G001 | Memory-related settings |

### H. Index analysis
| Check ID | Title |
|----------|-------|
| H001 | Invalid indexes |
| H002 | Unused indexes |
| H004 | Redundant indexes |

### K. SQL query analysis
| Check ID | Title |
|----------|-------|
| K001 | Globally aggregated query metrics |
| K003 | Top queries by total time (total_exec_time + total_plan_time) |
| K004 | Top queries by temp bytes written |
| K005 | Top queries by WAL generation |
| K006 | Top queries by shared blocks read |
| K007 | Top queries by shared blocks hit |

### M. SQL query analysis (top queries)
| Check ID | Title |
|----------|-------|
| M001 | Top queries by mean execution time |
| M002 | Top queries by rows (I/O intensity) |
| M003 | Top queries by I/O time |

### N. Wait events analysis
| Check ID | Title |
|----------|-------|
| N001 | Wait events grouped by type and query |

## 🌐 Access points

After running local-install:

- **🚀 MAIN: Grafana Dashboard**: http://localhost:3000 (login: `monitoring`; password is shown at the end of local-install)

Technical URLs (for advanced users):
- **Demo DB**: postgresql://postgres:postgres@localhost:55432/target_database
- **Monitoring**: http://localhost:58080 (pgwatch)
- **Metrics**: http://localhost:59090 (VictoriaMetrics)

## 📖 Help

```bash
postgresai --help
postgresai mon --help
```

## 🔑 PostgresAI access token
Get your access token at [PostgresAI Console](https://console.postgres.ai) for automated report uploads and advanced analysis.

## 🛣️ Roadmap

- Host stats for on-premise and managed Postgres setups
- `pg_wait_sampling` and `pg_stat_kcache` extension support
- Additional expert dashboards: autovacuum, checkpointer, lock analysis
- Query plan analysis and automated recommendations
- Enhanced AI integration capabilities

## 🧪 Testing

Python-based report generation lives under `reporter/` and now ships with a pytest suite.

### Installation

Install dev dependencies (includes `pytest`, `pytest-postgresql`, `psycopg`, etc.):
```bash
python3 -m pip install -r reporter/requirements-dev.txt
```

### Running tests

#### Unit tests only (fast, no external services required)

Run only unit tests with mocked Prometheus interactions:
```bash
pytest tests/reporter
```

This automatically skips integration tests. Or run specific test files:
```bash
pytest tests/reporter/test_generators_unit.py -v
pytest tests/reporter/test_formatters.py -v
```

#### All tests: unit + integration (requires PostgreSQL)

Run the complete test suite (both unit and integration tests):
```bash
pytest tests/reporter --run-integration
```

Integration tests create a temporary PostgreSQL instance automatically and require PostgreSQL binaries (`initdb`, `postgres`) on your PATH. No manual database setup or environment variables are required - the tests create and destroy their own temporary PostgreSQL instances.

**Summary:**
- `pytest tests/reporter` → **Unit tests only** (integration tests skipped)
- `pytest tests/reporter --run-integration` → **Both unit and integration tests**

### Test coverage

Generate coverage report:
```bash
pytest tests/reporter -m unit --cov=reporter --cov-report=html
```

View the coverage report by opening `htmlcov/index.html` in your browser.

## 🤝 Contributing

We welcome contributions from Postgres experts! Please check our [GitLab repository](https://gitlab.com/postgres-ai/postgresai) for:
- Code standards and review process
- Dashboard design principles
- Testing requirements for monitoring components

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🏢 About PostgresAI

PostgresAI monitoring is developed by [PostgresAI](https://postgres.ai), bringing years of Postgres expertise into automated monitoring and analysis tools. We provide enterprise consulting and advanced Postgres solutions for fast-growing companies.

## 📞 Support & community

- 💬 [Get support](https://postgres.ai/contact)
- 📺 [Postgres.TV (YouTube)](https://postgres.tv)
- 🎙️ [Postgres FM Podcast](https://postgres.fm)
- 🐛 [Report issues](https://gitlab.com/postgres-ai/postgresai/-/issues)
- 📧 [Enterprise support](https://postgres.ai/consulting)

## Visualization standard

Wait-event charts in monitoring and supporting materials follow the
[PostgresAI color scheme](docs/COLOR_SCHEME.md).
