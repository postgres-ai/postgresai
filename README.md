<div align="center">

<img src="assets/postgresai.png" alt="PostgresAI Monitoring v4" width="460">

# PostgresAI

### Open-source PostgreSQL Monitoring v4 — built for humans and AI agents

[![npm](https://img.shields.io/npm/v/postgresai?style=flat-square&logo=npm)](https://www.npmjs.com/package/postgresai)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue?style=flat-square)](LICENSE)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14--19-336791?style=flat-square&logo=postgresql&logoColor=white)](https://postgresql.org)
[![CLI Coverage](https://img.shields.io/gitlab/pipeline-coverage/postgres-ai%2Fpostgresai?branch=main&job_name=cli%3Anode%3Atests&label=CLI%20coverage&style=flat-square)](https://gitlab.com/postgres-ai/postgresai/-/pipelines)
[![Reporter Coverage](https://img.shields.io/gitlab/pipeline-coverage/postgres-ai%2Fpostgresai?branch=main&job_name=reporter%3Atests&label=Reporter%20coverage&style=flat-square)](https://gitlab.com/postgres-ai/postgresai/-/pipelines)

**One Rust binary (`pgai-mon`). Parquet on disk or S3. Plain SQL queries via DuckDB. Active Session History (ASH) and continuous Database Health.**

Works with **Supabase** · **AWS RDS (incl. PrivateLink) / Aurora (direct)** · **ClickHouse Managed Postgres** · **Self-hosted PostgreSQL**

[PostgresAI Console](https://console.postgres.ai/addorg) ·
[Docs](https://postgres.ai/docs) ·
[Quick start](#quick-start) ·
[Query in SQL](#query-monitoring-in-plain-sql) ·
[Pricing](https://postgres.ai/pricing)

</div>

---

The commands below target Monitoring v4; see [installation versions](#installation-versions) for release-channel requirements.

Give your AI coding agent (Claude Code, Codex, Cursor, OpenCode, Google Antigravity) one command and let it connect, monitor, and diagnose your Postgres:

```bash
npx pgai skills
```

Or start a local demo with sample Postgres traffic (requires Docker):

```bash
npx pgai mon local-install --demo
```

Battle-tested in the PostgresAI team's work with companies including [GitLab, Miro, Chewy, Suno, Supabase, Gadget, and more](https://postgres.ai).

---

## Why Monitoring v4?

Monitoring v4 combines collection, Parquet storage, and SQL querying in one Rust binary designed for Postgres engineers and AI agents. The legacy v3 stack used 10 containers; the full v4 Compose deployment adds supporting services for dashboards, Database Health, jobs, and host metrics.

| | Legacy stacks (v3 / pgwatch + TSDB) | PostgresAI Monitoring v4 (`pgai-mon`) |
|---|---|---|
| **Footprint** | 10 containers (pgwatch, VictoriaMetrics, sink DB, Flask, vmalert, exporters) | **1 Rust binary** (`pgai-mon`) for collection, storage, and SQL; supporting services in Compose |
| **Storage** | Stateful time-series database + separate Postgres sink | **Parquet files** on local disk or **S3** |
| **Query language** | PromQL | **Plain SQL** via embedded DuckDB (`npx pgai mon sql`) |
| **AI agents** | MCP server for Issues and reports; metrics via PromQL | **1-liner agent skills** (`npx pgai skills`: 5 core PG 17–19 skills + monitoring, +1 opt-in), **17-tool MCP server**, and SQL over metrics |

## Architecture

```mermaid
flowchart LR
  PG["PostgreSQL 14+<br/>Supabase · AWS RDS · ClickHouse · Self-Hosted"] -->|read-only least-privilege| MON["pgai-mon<br/>(single Rust binary)"]
  MON -->|Parquet| STORE["Local volume or S3"]
  STORE --> DUCK["Embedded DuckDB<br/>Read-only SQL engine"]
  DUCK --> AGENT["AI Agents<br/>Skill · MCP · npx pgai mon sql"]
  DUCK --> CONSOLE["PostgresAI Console<br/>Database Health & Issues"]
  DUCK --> GRAF["Grafana (optional)<br/>ASH & Four Golden Signals"]
```

## Quick start

### Installation versions

Choose the CLI release channel required by your environment. Check `npm view pgai dist-tags` before installing; for release-candidate testing use `npx pgai@rc`. MCP registration launches unversioned `npx -y pgai mcp start`; to pin its runtime version or channel, edit the client's command arguments after registration. Installing an agent skill does not select a CLI release channel.

### 1. With your AI coding agent (fastest)

```bash
npx pgai skills
```

Requires Node.js 18+ for `npx pgai skills`. By default it installs the 5 free standalone PostgreSQL 17–19 engineering skills (`postgres-migrations`, `postgres-query-tuning`, `postgres-schema-design`, `postgres-operations`, `postgres-testing`) plus the [`postgresai`](.claude/skills/postgresai/SKILL.md) platform skill (which guides authentication, read-only `postgres_ai_mon` setup, Cloud or self-hosted deployment, and root-cause analysis). Pass `--include-hacking` or `--all` to also install `postgres-hacking` for PostgreSQL C core development.

Prefer starting in the browser? Open [PostgresAI Console](https://console.postgres.ai/addorg) and choose **Set up with your AI agent**.

### 2. Directly from your terminal

```bash
# Preview the setup SQL (creates a role, grants, and supported extensions)
npx pgai prepare-db --print-sql postgresql://admin@host:5432/dbname

# Create the least-privilege postgres_ai_mon role (idempotent)
npx pgai prepare-db postgresql://admin@host:5432/dbname

# Deploy to PostgresAI Cloud (or self-host with: npx pgai mon local-install)
npx pgai auth login
npx pgai mon deploy postgresql://admin@host:5432/dbname
```

### 3. MCP server (Claude Code, Antigravity, Codex, Cursor, OpenCode)

No global npm installation is required. Each client launches `npx -y pgai mcp start`, not a resolved executable inside npm's temporary cache. Node.js 18+ and `npx` must be available in the client's PATH.

- Claude Code: `npx pgai mcp install claude-code` (alias: `claude`)
- Antigravity: `npx pgai mcp install antigravity` (alias: `agy`)
- Codex: `npx pgai mcp install codex`
- Cursor: `npx pgai mcp install cursor`
- OpenCode: `npx pgai mcp install opencode`

Run `npx pgai mcp install` for the interactive menu. Claude Code and Codex must have their own CLI installed; registration uses `claude mcp add -s user postgresai -- npx -y pgai mcp start` and `codex mcp add postgresai -- npx -y pgai mcp start` respectively.
Antigravity writes `~/.gemini/config/mcp_config.json`, Cursor writes `~/.cursor/mcp.json`, and OpenCode writes `~/.config/opencode/opencode.json`. Existing unrelated keys and servers are preserved; malformed configs and symlinked config files or ancestors beneath the resolved home directory are refused without overwriting them. Restart your client after installation.

Manual stdio configuration: command `npx`, arguments `["-y", "pgai", "mcp", "start"]`.

## Query monitoring in plain SQL

No PromQL required. Query live or historical metrics, wait events, and normalized `pg_stat_statements` text straight from your terminal or agent with `npx pgai mon sql` (pass `--project <name>` for Cloud or `--local` for self-hosted):

**Top 10 collected queries by execution time over the last hour:**

```bash
npx pgai mon sql --local "
select
  s.labels['datname'] as datname,
  s.labels['queryid'] as queryid,
  coalesce(q.query, s.labels['queryid']) as query,
  round(sum(s.value) / 1000.0, 2) as exec_sec
from prom_increase_pure(
  'pgwatch_pg_stat_statements_exec_time_total', [],
  epoch_ms(now()), epoch_ms(now()), 60000, 3600000
) s
left join query_text_names q
  on q.dbname = s.labels['datname']
 and cast(q.queryid as varchar) = s.labels['queryid']
where isfinite(s.value)
group by 1, 2, 3
order by exec_sec desc
limit 10
"
```

A series with no sample before the one-hour window is counted from zero by `prom_increase_pure`; during the first hour of collection, that can include execution time accumulated before monitoring started.

**Active Session History (top wait events over the last hour):**

```bash
npx pgai mon sql --local "
select
  labels['wait_event_type'] as wait_type,
  labels['wait_event'] as wait_event,
  round(sum(value), 2) as sum_observed_series_avg
from prom_avg_over_time(
  'pgwatch_wait_events_total', [],
  epoch_ms(now()), epoch_ms(now()), 60000, 3600000
)
where isfinite(value)
group by 1, 2
order by sum_observed_series_avg desc
limit 15
"
```

The ASH example sums per-series averages over recorded samples. Missing wait-event series are not zero-filled, so this is not a wall-clock average active-session count; use the ASH dashboards for that view. Both examples aggregate across the selected monitoring instance and need collected data.

## Supported platforms

| Platform | Connection | Host CPU / RAM / Disk metrics |
|---|---|---|
| **Supabase** | OAuth consent via Supabase Management API (no DB password needed) | Supabase metrics endpoint; self-hosted installs need the [host-metrics relay](docs/host-metrics.md) enabled |
| **AWS RDS & Aurora** | Direct URL; private **AWS PrivateLink** for RDS instances (not Aurora or RDS Proxy endpoints) | CloudWatch / Enhanced Monitoring with AWS permissions configured |
| **ClickHouse Managed Postgres** | Standard URL + `--ip-first` allowlist flow | Built-in via ClickHouse Cloud API (`--clickhouse-key`) |
| **Self-hosted / Bare metal / Docker** | Direct URL or self-hosted `mon local-install` | Bundled exporters cover the monitoring host only. [Custom scrapes](mon/README.md#scrape) expose raw `node_*` metrics for SQL; remote self-hosted database nodes have no normalized `host_*` panels |

## Cloud vs. Self-Hosted

- **Self-Hosted (Apache 2.0):** Run the full `pgai-mon` + Grafana + reporter stack on your own Linux/Docker host with zero account required (`npx pgai mon local-install`). Store Parquet history on local disk or in your own S3 bucket (`PGAI_MON_STORE=s3://bucket/prefix`).
- **PostgresAI Cloud:** Fully managed monitoring boxes, continuous Database Health analysis, prioritized Issues workflow, and team Console — **Starter at $16/cluster/month** and **Scale at $512/cluster/month** ([pricing](https://postgres.ai/pricing)). Confirm your exact quote before any billed deployment.

## Repository map

| Path | What lives here |
|---|---|
| [`mon/`](mon/) | `pgai-mon` Rust binary: Postgres collector (`mon/metrics.yml`), Parquet/S3 store, DuckDB SQL engine, and v4 Grafana dashboards |
| [`cli/`](cli/) | `pgai` / `postgresai` CLI and 17-tool stdio MCP server ([CLI reference](cli/README.md)) |
| [`reporter/`](reporter/) | Continuous Database Health insight generator reading from `pgai-mon` |
| [`.claude/skills/`](.claude/skills/) | 6 free PostgreSQL 17–19 engineering skills (`postgres-*`) + official [`postgresai`](.claude/skills/postgresai/SKILL.md) platform skill |
| [`docs/COLOR_SCHEME.md`](docs/COLOR_SCHEME.md) | Wait-event visualization color standard |

<details>
<summary><strong>Upgrading from Monitoring v3 (pgwatch + VictoriaMetrics) &amp; self-hosted configuration</strong></summary>

- **Upgrading from v3 starts metric history fresh.** `npx pgai mon update` switches an existing v3 compose stack to `pgai-mon`, keeps a backup of your old compose file, and leaves old volumes untouched so you can roll back if needed. Legacy v3 maintenance lives on [`GEN3_STABLE`](https://gitlab.com/postgres-ai/postgresai/-/tree/GEN3_STABLE).
  ```bash
  npx pgai@latest mon update
  ```
- **Key `.env` knobs for self-hosted installs:** `PGAI_MON_STORE=s3://bucket/prefix` (S3 Parquet storage), `GRAFANA_PORT` / `PGAI_MON_PORT` (default bound to `127.0.0.1:3000` and `127.0.0.1:8765`), `GRAFANA_BIND_HOST=0.0.0.0:` (expose behind TLS), `PGAI_MON_TOKEN` (bearer token for the local API), `GRAFANA_SCALE=0` (headless mode, also set by `mon local-install --no-grafana`). See [`.env.example`](.env.example).
- **Kubernetes:** The archived Helm chart targets v3, not `pgai-mon`; it is retained in [`old/postgres_ai_helm`](old/postgres_ai_helm) for reference.
- `mon update` prints the backup-specific rollback commands. Full CLI commands and storage options: [`cli/README.md`](cli/README.md) and [`mon/README.md`](mon/README.md).

</details>

## Links & community

[PostgresAI Console](https://console.postgres.ai/addorg) ·
[Documentation](https://postgres.ai/docs) ·
[llms.txt](https://postgres.ai/llms.txt) ·
[Pricing](https://postgres.ai/pricing) ·
[GitLab (source & issues)](https://gitlab.com/postgres-ai/postgresai) ·
[Postgres.FM](https://postgres.fm) ·
[Postgres.TV](https://postgres.tv) ·
[Contact](https://postgres.ai/contact)

---

Apache License 2.0 — see [LICENSE](LICENSE). Built by [PostgresAI](https://postgres.ai) as part of [Self-Driving Postgres](https://postgres.ai/blog/20250725-self-driving-postgres).
