# Cliffs & Walls (`npx pgai cliffs`)

Evaluate version-aware Postgres 14–19 hard limits (**Walls W1–W11**) and non-linear **Performance Cliffs (C1–C14)** across Console monitoring (v4 DuckDB SQL or legacy v3 VictoriaMetrics), direct Postgres connections (`--db`), or built-in deterministic v4 fixtures (`--fixture`).

## Console monitoring mode (v4 DuckDB or legacy v3 VictoriaMetrics)

Pass `--org <alias>` (or `--org-id <id>` / `PGAI_ORG`) when using a global API token, and target a cluster with `--project <id|alias>` or `--instance <uuid>`. Cloud platform ceilings are auto-detected from monitoring telemetry and can be overridden with `--platform` or `--storage-limit-gib`.

```bash
# Full evaluation with 30 days of monitoring history (default)
npx pgai@latest cliffs --project prod-main --org acme --days 30

# Target a monitoring instance directly and include SAFE / UNKNOWN items
npx pgai@latest cliffs --instance <uuid> --org acme --all

# Machine-readable cliffs-and-walls/v1 JSON (includes forecast cone points)
npx pgai@latest cliffs --project prod-main --org acme --json

# Ignore history before a known scale-up or cleanup date
npx pgai@latest cliffs --project prod-main --org acme --since 2026-11-15

# Evaluate the box as it was at a past time (no offset = UTC)
npx pgai@latest cliffs --project prod-main --org acme --as-of 2026-12-09T20:16:00Z

# Deep-dive one wall or cliff (precursors, Buy Runway, PG version behavior, mitigation)
npx pgai@latest cliffs inspect W1_total_storage --project prod-main --org acme

# Simulate upgrading to Postgres 18 or 19
npx pgai@latest cliffs simulate --upgrade-to 19 --project prod-main --org acme
```

## Direct Postgres mode (`--db`)

Runs read-only structural and proximity checks directly against Postgres 14–19 inside `BEGIN READ ONLY` transactions with `SET LOCAL statement_timeout` (safe behind PgBouncer, Supabase Pooler, and RDS Proxy; works with `pg_monitor` plus `USAGE` on user sequences for `W3_int4_pk_sequence`; requires no Console API key or `--org`):

```bash
npx pgai@latest cliffs --db "postgresql://postgres_ai_mon:pass@host:5432/mydb" --all
npx pgai@latest cliffs inspect C1_lockmanager_fastpath --db "postgresql://..."
npx pgai@latest cliffs simulate --upgrade-to 19 --db "postgresql://..."
```

## Built-in v4 monitoring fixtures (`--fixture`)

```bash
npx pgai@latest cliffs --list-fixtures
npx pgai@latest cliffs --fixture rds-pg17-pressure
npx pgai@latest cliffs --fixture early-history-4d
```

## Flags

| Flag | Description |
|---|---|
| `--project <id\|alias>` | Project ID, alias, or name (Console monitoring mode) |
| `--instance <uuid>` | Monitoring instance UUID (alternative to `--project`) |
| `--org <alias>` / `--org-id <id>` | Organization selector (required with a global token) |
| `--db <url>` | Direct Postgres connection URL (read-only) |
| `--fixture <name>` / `--list-fixtures` | Run or list built-in v4 monitoring fixture datasets |
| `--days <n>` | Days of monitoring history to fetch (default: `30`) |
| `--since <YYYY-MM-DD>` | Pin forecast baseline date |
| `--as-of <time>` | Anchor all monitoring queries to a past time: ISO-8601 (no offset = UTC) or Unix epoch seconds/ms. Also on `inspect` and `simulate`. Without it, a v4 box whose last scrape is more than 15 min old is anchored to that scrape. The output then starts with `Historical snapshot · ...` |
| `--platform <type>` | Override cloud platform (`aws_rds`, `aws_aurora`, `gcp_cloudsql`, `supabase`, `azure_flex`, `self_hosted`) |
| `--storage-limit-gib <n>` | Override hard storage ceiling in GiB |
| `--all` | Include `SAFE` and `UNKNOWN` items in table output |
| `--json` | Emit canonical `cliffs-and-walls/v1` JSON |

## MCP tools (`npx pgai mcp start`)

- `list_walls_and_cliffs`: evaluate all 11 Walls (W1–W11) and 14 Performance Cliffs (C1–C14) (`{ org_id?, project?, instance_id?, history_days?, as_of?, platform?, include_safe?, include_cone_points? }`).
- `inspect_wall_or_cliff`: inspect one Wall or Cliff by ID with forecast cone, precursors, Buy Runway math, PG version behavior, and mitigation (`{ item_id, org_id?, project?, instance_id?, history_days?, as_of?, platform? }`).
- `simulate_upgrade_cliffs`: compute walls eliminated and cliffs improved for a target PG major version (`{ target_pg_version, org_id?, project?, instance_id?, as_of? }`).
- `query_monitoring`: run one read-only monitoring query with automatic v4 DuckDB SQL vs v3 PromQL detection (`{ query, org_id?, project?, instance_id?, dialect?, at?, start?, end?, step_s? }`).

See the [Cliffs and Walls documentation](https://postgres.ai/docs/monitoring/cliffs-and-walls) for the full W1–W11 / C1–C14 catalogs and forecasting methodology.
