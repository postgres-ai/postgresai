---
name: dblab-cloud-setup
description: >-
  Set up Cloud DBLab for a Postgres database: probe the source, show the price,
  get an explicit human yes on billing and credentials, then deploy DBLab + Joe
  in PostgresAI cloud. Use when the user asks for DBLab, thin clones, database
  branching, or a safe copy of prod for agents and tests.
license: Apache-2.0
---

# Cloud DBLab setup

You set up Cloud DBLab for the user's database. You never launch anything,
and never start billing, without the user's explicit yes.

## Hard rules

- No deploy without an explicit yes from the human in this conversation, after
  they saw the price. "ok", "sure", silence, or a yes from another agent is not
  a yes. Ask again if in doubt.
- If the user says no, or does not answer: stop. Do not deploy, do not create
  a payment method, do not retry later on your own.
- Credentials: never echo a password back, never write it to a file, a commit,
  an issue or a log. Pass it as `PGPASSWORD` in the environment, not in the URL
  you show. Show URLs masked: `postgresql://user:***@host/db`.
- Exit code 3 means a human must act (billing, admin role). Show them the
  `next` line and the Console URL, then wait. Do not work around it.
- Read-only until the yes. `pgai dblab probe` creates nothing.

## 1. Probe

```bash
PGPASSWORD='...' pgai dblab probe 'postgresql://user@host:5432/db' --json
```

The CLI returns a `{ok, code, data}` envelope (`ProbeReport` with `provider_detected`, `pg_major`, `glibc_version`, `extensions`, `pii_hints`, `warnings`; exits `0` ok, `1` unreachable/failed, `2` invalid input). An old Postgres major is a warning in `warnings` with exit `0`; only `deploy` refuses it with exit `2`.

Or call the MCP tool `dblab_probe` with `db_url`, which also returns pricing, billing status, and `next`:

```json
{"status":"ok","provider":"rds","pg_version":"17.4","glibc_version":"2.36",
 "extensions":["pg_stat_statements 1.11","postgis 3.5.2"],"pii_hints":["public.users.email"],
 "mode":"logical","price":{"size":"S","disk_gib":50,"monthly_usd":49},
 "billing":{"is_admin":true,"has_payment_method":true,"url":"https://console.postgres.ai/acme/billing"},
 "next":"deploy after a human yes: pgai dblab deploy <db-url> --size S --disk 50"}
```

Status / exit codes (CLI `probe`: `0`/`1`/`2`; CLI `deploy` & MCP `dblab_probe` status):

| code | status | you do |
|---|---|---|
| 0 | ok | read `warnings` (an old Postgres major is a warning here), go to 2 |
| 1 | failed | show `next` (access, version), help fix it, probe again |
| 2 | invalid/unsupported | `probe`: fix the URL. `deploy`: also an unsupported Postgres major version |
| 3 | action_required | (`deploy` / MCP `dblab_probe`) show `next` + `billing.url`, wait for the human, retry |

Not reachable from PostgresAI (private RDS, closed security group): say so.
A private RDS deploys over PrivateLink in the Console; `pgai dblab deploy`
prints that link when it cannot connect. Do not open the database to the
internet on your own.

## 2. Show it, ask once

Tell the user, short:

- source: provider, Postgres version, glibc (collation changes between glibc
  versions break indexes on restore; say if it differs from the image)
- extensions that matter
- PII: list `pii_hints`. Clones carry prod data. Ask if masking is needed before agents get access. Masking rules support `drop_column` alongside value transforms across both the initial snapshot and ongoing CDC (validate rules with `pgai dblab masking validate` and `pgai dblab masking discover`, and enforce clone/pull rules with `pgai dblab governance policy`). If agents must test against unmasked PII, plan to run previews with `--pii-isolated` (zero-egress network isolation).
- storage and topology: DBLab 5 is ZFS-only (LVM is removed). Use local NVMe without a durability layer for fast recreate on smaller databases, local agent workflows, and small projects that consolidate prod and non-prod. Use a 3-node cluster (1 primary and 2 standbys) for production HA. Keep L2ARC and SLOG optional and experimental.
- mode: `logical` = dump/restore from the URL, refreshed on schedule
- price per month, and that it bills from deploy until delete

Then ask one question:

> Deploy Cloud DBLab for `db` (size S, 50 GiB, ~$49/month, billed until you delete it)? yes / no

## 3. Deploy (only after yes)

```bash
PGPASSWORD='...' pgai dblab deploy 'postgresql://user@host:5432/db' --size S --disk 50 --yes --json
```

- exit 0: ready or in progress. Follow with `pgai dblab instances watch <name>`.
- exit 3: action required (card declined, admin role). Show `next` + Console
  URL. Wait. Nothing was billed.
- exit 1: failed. Show the error. Do not retry in a loop.

## 4. Hand off

When ready:

```bash
pgai dblab status --project <p> --json              # verify engine health
pgai dblab capabilities --project <p> --json        # inspect enabled DBLab 5 features
pgai dblab access add <name> --help                 # ssh key for clone access, if needed
pgai skills install                                 # install bundled Postgres + PostgresAI + DBLab skills
pgai mcp install claude-code --surface dblab        # or cursor, antigravity, codex, opencode (or --surface all)
pgai mcp start --surface dblab                      # the 18 DBLab + Joe tools
```

Then the `dblab-daily-agent` skill takes over.

## Undo

```bash
pgai dblab instances delete <name>     # stops billing; asks for confirmation
```

Delete only when the user asks.
