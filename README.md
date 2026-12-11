<div align="center">

<img src="assets/postgresai.png" alt="PostgresAI" width="460">

# PostgresAI

### PostgreSQL 17-19 agent skills, database health, problem forecasting, AI RCA, and thin-clone experiments

[![skills.sh](assets/badges/skills-sh.svg)](https://skills.sh/postgres-ai/postgresai)
[![npm pgai](assets/badges/npm-pgai.svg)](https://www.npmjs.com/package/pgai)
[![PostgreSQL 14-19](assets/badges/postgresql-14-19.svg)](https://postgresql.org)
[![PG 17-19 checks](assets/badges/pg-checks-361.svg)](https://postgres.ai/blog/20261207-postgres-agent-skills)
[![License](assets/badges/license-apache-2.0.svg)](LICENSE)

**Free PG 17-19 agent skills** (`npx pgai skills`) · **Database health & Cliffs & Walls forecasting** · **AI-assisted RCA** · **DBLab / Joe thin-clone experiments** · **Open-source v4 Parquet + DuckDB SQL telemetry (`pgai-mon`)**

[Agent skills](#free-postgresql-17-19-agent-skills) ·
[Telemetry v4](#monitoring-v4-pgai-mon) ·
[MCP server](#mcp-server) ·
[Query in SQL](#query-monitoring-in-plain-sql) ·
[Console](https://console.postgres.ai/addorg) ·
[Docs](https://postgres.ai/docs) ·
[Pricing](https://postgres.ai/pricing)

</div>

---

PostgresAI is an AI-native PostgreSQL engineering platform for humans and coding agents (Claude Code, Codex, Cursor, OpenCode, and Google Antigravity). It works with Supabase, AWS RDS / Aurora, ClickHouse Managed Postgres, and self-hosted PostgreSQL 14-19:

- **Free PostgreSQL 17-19 agent skills (`npx pgai skills`):** Modular, vendor-agnostic engineering guardrails for migrations, query tuning, schema design, production operations, testing, and core hacking. No account or extra stack required.
- **Continuous database health analysis and Cliffs & Walls forecasting:** Automated health checks across bloat, indexes, autovacuum, queries, and settings, paired with proactive forecasting of upcoming capacity and reliability cliffs before they cause outages.
- **AI-assisted root-cause analysis (RCA):** Prioritized Issues, Active Session History (ASH) and wait-event diagnostics, and SQL-backed investigation workflows over CLI and a 17-tool stdio MCP server.
- **Thin-cloned database experiments (DBLab / Joe):** Provision instant, copy-on-write database clones (`npx pgai dblab deploy`) to test migrations, indexes, and query plans against production-sized data safely.
- **Open-source v4 telemetry engine (`pgai-mon`):** One Rust binary collecting PostgreSQL metrics into Parquet (local disk or S3) with embedded DuckDB SQL querying (`npx pgai mon sql`).

## Free PostgreSQL 17-19 agent skills

**Use these skills standalone with your coding agent.** No PostgresAI account, monitoring stack, MCP server, or extra tools required.

```bash
# Install 5 core PG 17-19 production skills + scoped postgresai platform skill
npx pgai skills

# Optional: add postgres-hacking for PostgreSQL C core development
npx pgai skills --include-hacking

# Or pick any individual skill interactively via skills.sh
npx skills add postgres-ai/postgresai

# Or install as a native Claude Code plugin (pure PG skills only, or full bundle)
claude plugin marketplace add postgres-ai/postgresai
claude plugin install postgres-skills@postgresai
```

```bash
# Preview paths, inspect installed skills, or uninstall cleanly (modified and unrelated files are preserved)
npx pgai skills --dry-run
npx pgai skills list
npx pgai skills uninstall          # or: npx pgai skills --uninstall
```

Six modular, vendor-agnostic PostgreSQL engineering skills (Apache 2.0) give coding agents production PostgreSQL 17, 18, and 19 discipline. Every SQL snippet, catalog query, and version-specific claim passes `361/361` automated checks on live Postgres servers across PostgreSQL 17.12, 18.7, and 19.0. In our 13-arm blind benchmark (covering Pre-PG 19 and PG 19 production tasks), these skills ranked `#1` overall at `93.8%` average (`17/18 Strong`, `11/18 Perfect`) and averaged `90.6%` across Claude, Codex/GPT, and Gemini.

Read the [launch writeup and benchmark methodology](https://postgres.ai/blog/20261207-postgres-agent-skills) or the [skills installation docs](https://postgres.ai/docs/postgresai-howtos/how-to-install-skills).

### What is included and when to use each skill

Each skill in [`skills/`](skills/) opens with a compact `SKILL.md` router and a `Never generate` blocklist, then loads deeper version-tagged reference guides only when the task needs them.

| Skill | Use cases | Key guardrails and PG 17-19 coverage |
|---|---|---|
| [`postgres-migrations`](skills/postgres-migrations/SKILL.md) | Adding columns, constraints, indexes, or FKs on live tables; ORM migrations; major upgrades | `lock_timeout` retry loops (never `100ms` vs `1s` `deadlock_timeout`), `NOT NULL ... NOT VALID`, never combining `SET NOT NULL` + `DROP CONSTRAINT` (full-table scan on PG 12-19), `ADD COLUMN` + `ANALYZE`, `DETACH PARTITION CONCURRENTLY`, `int4` to `int8` PK swaps, `pg_upgrade` and logical upgrades |
| [`postgres-query-tuning`](skills/postgres-query-tuning/SKILL.md) | Fixing slow SQL, designing indexes, reading `EXPLAIN` plans, triaging `pg_stat_statements` | Buffer-first `EXPLAIN (ANALYZE, BUFFERS)`, partial/composite/covering/GIN/GiST/BRIN indexes, `OR` + `LIMIT` and `OFFSET` traps, prepared-statement generic plan cliffs, PG 18 AIO and `PARAM_EXTERN` squashing, PG 19 `pg_stat_statements` 1.13 (`generic_plan_calls`/`custom_plan_calls`), `pg_plan_advice`/`pg_stash_advice` |
| [`postgres-schema-design`](skills/postgres-schema-design/SKILL.md) | Modeling new tables, picking keys and types, partitioning, JSONB/TOAST, Row-Level Security | `BIGINT` identity vs PG 18 `uuidv7()`, column alignment, virtual generated columns, temporal constraints, 64-subtransaction SLRU limits, partition lock budgets, index-friendly RLS |
| [`postgres-operations`](skills/postgres-operations/SKILL.md) | Triaging production incidents, bloat, disk/connection exhaustion, replication lag, backups | Autovacuum tuning, `pg_repack` and PG 19 `REPACK (CONCURRENTLY)`, XID/MultiXact wraparound and `xmin` blockers, PG 19 `Buffer:*` waits and `io_min_workers`/`io_max_workers`, `pg_stat_io`, PgBouncer, WAL/checkpoints, pgBackRest/PITR |
| [`postgres-testing`](skills/postgres-testing/SKILL.md) | Proving migration locks and query plans before deploying to production | Lock-mode proofs, three-state migration checks, PG 18+ `pg_restore_*_stats()`, cold vs warm cache runs, `pg_stat_statements` diffs, `pgbench` harnesses, vendor-neutral thin clones |
| [`postgres-hacking`](skills/postgres-hacking/SKILL.md) *(opt-in)* | Building PostgreSQL from source, debugging C internals, submitting core patches | Meson/autotools builds with assertions and ASan/UBSan, regress/isolation/TAP tests, injection points, minimal reproducers, `pgindent`, CommitFest, `pgsql-hackers` etiquette |

```text
skills/
├── postgres-migrations/     # Live DDL safety, lock queues, ORM migrations, upgrades
│   ├── SKILL.md             # Trigger router + "Never generate" blocklist
│   └── references/          # 12 focused topic guides loaded on demand
├── postgres-query-tuning/   # Slow SQL, EXPLAIN (ANALYZE, BUFFERS), indexes, PG 18/19 planner
├── postgres-schema-design/  # New schemas, keys/types, partitioning, subtransactions, RLS
├── postgres-operations/     # Production triage, VACUUM/bloat, PG 19 REPACK, waits, WAL, PITR
├── postgres-testing/        # Lock proofs, 3-state migration tests, stats cloning, pgbench
├── postgres-hacking/        # Opt-in (--include-hacking): PostgreSQL C core development
└── postgresai/              # Scoped: activates only when you ask for PostgresAI monitoring/checkups
```

**Safe installer behavior:** `npx pgai skills` auto-detects installed agents (Claude Code, Codex, Cursor, OpenCode, Antigravity, plus universal `.agents/skills`), preserves user-modified files on re-install (unless `--force` is passed), prunes stale files on upgrade, and removes cleanly with `npx pgai skills --uninstall`.

<p align="center">
  <a href="https://postgres.ai/blog/20261207-postgres-agent-skills">
    <img src="assets/skills-benchmark-13way.png" alt="13-arm PostgreSQL 17-19 agent skills benchmark leaderboard" width="760">
  </a>
</p>

**Scoped platform skill:** `npx pgai skills` (requires Node.js 18+) installs the 5 core production skills above plus [`postgresai`](skills/postgresai/SKILL.md), which activates only when you ask to onboard, monitor, or check a database with PostgresAI (never on standalone PostgreSQL questions). Prefer only the standalone PostgreSQL skills with zero platform skill? Pick them interactively via `npx skills add postgres-ai/postgresai` (which lists all 7 skills in `skills/`), or install the standalone Claude Code plugin (`claude plugin marketplace add postgres-ai/postgresai` then `claude plugin install postgres-skills@postgresai`).

Battle-tested in the PostgresAI team's work with [GitLab, Miro, Chewy, Suno, Supabase, Gadget, and more](https://postgres.ai). Spotted a PostgreSQL 19 edge case or want to add a production pattern? Open an issue or pull request.

---

## Monitoring v4 (`pgai-mon`)

Monitoring v4 is the open-source telemetry engine behind PostgresAI database health analysis, Cliffs & Walls problem forecasting, and AI-assisted RCA. One Rust binary (`pgai-mon`) replaces the legacy 10-service v3 stack for metric collection, Parquet storage (local disk or S3), Active Session History (ASH), and plain SQL querying through embedded DuckDB. Optional Compose services add Database Health reports, scheduled jobs, host metrics, and Grafana.

| | Legacy v3 (pgwatch + TSDB) | PostgresAI Monitoring v4 (`pgai-mon`) |
|---|---|---|
| **Footprint** | 10 services (pgwatch, VictoriaMetrics, sink DB, Flask, vmalert, exporters) | **1 Rust binary** (`pgai-mon`) for collection, storage, and SQL; optional Compose services |
| **Storage** | Stateful time-series database + separate Postgres sink | **Parquet files** on local disk or **S3** |
| **Query language** | PromQL | **Plain SQL** via embedded DuckDB (`npx pgai mon sql`) |
| **AI agents** | MCP server for Issues and reports; metrics via PromQL | **Agent skills** (`npx pgai skills`), **19-tool MCP server**, dashboard inspection (`npx pgai mon dashboard`), and SQL over metrics |

### Monitoring architecture

```mermaid
flowchart LR
  PG["PostgreSQL 14+<br/>Supabase · AWS RDS · ClickHouse · Self-Hosted"] -->|read-only least-privilege| MON["pgai-mon<br/>(single Rust binary)"]
  MON -->|Parquet| STORE["Local volume or S3"]
  STORE --> DUCK["Embedded DuckDB<br/>Read-only SQL engine"]
  DUCK --> AGENT["AI Agents<br/>Skill · MCP · mon dashboard · mon sql"]
  DUCK --> CONSOLE["PostgresAI Console<br/>Database Health & Issues"]
  DUCK --> GRAF["Grafana (optional)<br/>ASH & Four Golden Signals"]
```

### Quick start

Check `npm view pgai dist-tags` before installing and use `npx pgai@rc` for release-candidate testing. Installing an agent skill does not select a CLI release channel.

**1. Try a local demo with sample Postgres traffic (requires Docker):**

```bash
npx pgai mon local-install --demo
```

**2. Set up from your terminal (Cloud or self-hosted):**

```bash
# Preview the setup SQL (creates a role, grants, and supported extensions)
npx pgai prepare-db --print-sql postgresql://admin@host:5432/dbname

# Create the least-privilege postgres_ai_mon role (idempotent)
npx pgai prepare-db postgresql://admin@host:5432/dbname

# Deploy to PostgresAI Cloud (or self-host with: npx pgai mon local-install)
npx pgai auth login
npx pgai mon deploy postgresql://admin@host:5432/dbname
```

Prefer starting in the browser? Open [PostgresAI Console](https://console.postgres.ai/addorg) and choose **Set up with your AI agent**.

## MCP server

Install the 19-tool stdio MCP server with one command (requires Node.js 18+ and `npx` in your client's PATH; no global npm install needed):

| Client | Install command | Config target |
|---|---|---|
| **Claude Code** | `npx pgai mcp install claude-code` (alias: `claude`) | `claude mcp add -s user postgresai -- npx -y pgai mcp start` |
| **Antigravity** | `npx pgai mcp install antigravity` (alias: `agy`) | `~/.gemini/config/mcp_config.json` |
| **Codex** | `npx pgai mcp install codex` | `codex mcp add postgresai -- npx -y pgai mcp start` |
| **Cursor** | `npx pgai mcp install cursor` | `~/.cursor/mcp.json` |
| **OpenCode** | `npx pgai mcp install opencode` | `~/.config/opencode/opencode.json` |

Run `npx pgai mcp install` for an interactive menu, then restart your client. Claude Code and Codex require their own CLIs to be installed. Each client runs unversioned `npx -y pgai mcp start` directly rather than pinning a temporary npm cache path (edit the client's command arguments to pin a release channel). File-based installers preserve unrelated keys and servers, and refuse malformed configs or symlinks beneath your home directory without overwriting them.

Manual stdio configuration: command `npx`, arguments `["-y", "pgai", "mcp", "start"]`.

## Query monitoring in plain SQL

Query live or historical metrics, wait events, and normalized `pg_stat_statements` text straight from your terminal or agent with `npx pgai mon sql` (pass `--project <name>` for Cloud or `--local` for self-hosted), or inspect a Console monitoring dashboard or panel URL directly with `npx pgai mon dashboard "<console-url>"` to get a cached metric digest and editable DuckDB SQL.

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

When a series has no sample before the one-hour window, `prom_increase_pure` counts from zero, so the first hour of collection can include execution time accumulated before monitoring started.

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

This ASH query sums per-series averages over recorded samples without zero-filling missing wait-event series, so it is not a wall-clock average active-session count (use the ASH dashboards for that view). Both examples aggregate across the selected monitoring instance and require collected data.

## Supported platforms

| Platform | Connection | Host CPU / RAM / Disk metrics |
|---|---|---|
| **Supabase** | OAuth consent via Supabase Management API (no DB password needed) | Supabase metrics endpoint; self-hosted installs need the [host-metrics relay](docs/host-metrics.md) enabled |
| **AWS RDS & Aurora** | Direct URL; private **AWS PrivateLink** for RDS instances (not Aurora or RDS Proxy endpoints) | CloudWatch / Enhanced Monitoring with AWS permissions configured |
| **ClickHouse Managed Postgres** | Standard URL + `--ip-first` allowlist flow | Built-in via ClickHouse Cloud API (`--clickhouse-key`) |
| **Self-hosted / Bare metal / Docker** | Direct URL or self-hosted `mon local-install` | Bundled exporters cover the monitoring host only; [custom scrapes](mon/README.md#scrape) expose raw `node_*` metrics for SQL (remote self-hosted DB nodes have no normalized `host_*` panels) |

## Cloud vs. self-hosted

- **Self-Hosted (Apache 2.0):** Run `pgai-mon`, Grafana, and the reporter on your own Linux or Docker host with no account required (`npx pgai mon local-install`). Store Parquet history on local disk or in your own S3 bucket (`PGAI_MON_STORE=s3://bucket/prefix`).
- **PostgresAI Cloud:** Managed v4 telemetry, continuous Database Health analysis, Cliffs & Walls problem forecasting, AI-assisted RCA, prioritized Issues workflow, DBLab / Joe thin-clone experiments, and team Console. **Starter is $16/cluster/month** and **Scale is $512/cluster/month** ([pricing](https://postgres.ai/pricing)). Confirm your exact quote before any billed deployment.

## Repository map

| Path | What lives here |
|---|---|
| [`skills/`](skills/) | 6 free PostgreSQL 17-19 engineering skills (`postgres-*`) + scoped [`postgresai`](skills/postgresai/SKILL.md) platform skill |
| [`mon/`](mon/) | `pgai-mon` Rust binary: Postgres collector (`mon/metrics.yml`), Parquet/S3 store, DuckDB SQL engine, and v4 Grafana dashboards |
| [`cli/`](cli/) | `pgai` / `postgresai` CLI and 19-tool stdio MCP server ([CLI reference](cli/README.md)) |
| [`reporter/`](reporter/) | Continuous Database Health insight generator reading from `pgai-mon` |
| [`docs/COLOR_SCHEME.md`](docs/COLOR_SCHEME.md) | Wait-event visualization color standard |

<details>
<summary><strong>Upgrading from Monitoring v3 (pgwatch + VictoriaMetrics) &amp; self-hosted configuration</strong></summary>

- **Upgrading from v3 starts metric history fresh.** `npx pgai mon update` switches an existing v3 Compose stack to `pgai-mon`, saves a backup of your old Compose file, and leaves old volumes untouched for rollback. Legacy v3 maintenance lives on [`GEN3_STABLE`](https://gitlab.com/postgres-ai/postgresai/-/tree/GEN3_STABLE).
  ```bash
  npx pgai@latest mon update
  ```
- **Key `.env` knobs for self-hosted installs:** `PGAI_MON_STORE=s3://bucket/prefix` (S3 Parquet storage), `GRAFANA_PORT` / `PGAI_MON_PORT` (bound to `127.0.0.1:3000` and `127.0.0.1:8765` by default), `GRAFANA_BIND_HOST=0.0.0.0:` (expose behind TLS), `PGAI_MON_TOKEN` (bearer token for the local API), and `GRAFANA_SCALE=0` (headless mode, also set by `mon local-install --no-grafana`). See [`.env.example`](.env.example).
- **Kubernetes:** The archived Helm chart targets legacy v3 only and stays in [`old/postgres_ai_helm`](old/postgres_ai_helm) for reference.
- `mon update` prints backup-specific rollback commands. Full CLI and storage reference: [`cli/README.md`](cli/README.md) and [`mon/README.md`](mon/README.md).

</details>

## Links & community

[Skills launch post](https://postgres.ai/blog/20261207-postgres-agent-skills) ·
[PostgresAI Console](https://console.postgres.ai/addorg) ·
[Documentation](https://postgres.ai/docs) ·
[llms.txt](https://postgres.ai/llms.txt) ·
[Pricing](https://postgres.ai/pricing) ·
[GitLab (source & issues)](https://gitlab.com/postgres-ai/postgresai) ·
[Postgres.FM](https://postgres.fm) ·
[Postgres.TV](https://postgres.tv) ·
[Contact](https://postgres.ai/contact)

---

Apache License 2.0 (see [LICENSE](LICENSE)). Built by [PostgresAI](https://postgres.ai) as part of [Self-Driving Postgres](https://postgres.ai/blog/20250725-self-driving-postgres).
