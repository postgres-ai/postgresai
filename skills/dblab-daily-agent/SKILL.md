---
name: dblab-daily-agent
description: >-
  Daily agent work on DBLab 5 thin clones: inspect engine capabilities, manage
  branches/clones/snapshots/subclones, test migrations safely (static analyze,
  savepoint, verify, diff, rewind), run continuous logical CDC and PII masking
  validation/discovery/subsetting, sync snapshots via ZFS pull/push/remotes,
  enforce governance policies and provenance, optimize slow queries with Joe
  sessions and evidence bundles, and test Supabase Auth/RLS with Mailpit. Use
  when changing schema, tuning queries, managing clones/CDC/masking, or testing
  RLS against prod-like data.
license: Apache-2.0
---

# DBLab daily agent

Work on a clone, never on prod. Clones are cheap: make one per task, reset or
destroy it when done.

Tools (MCP, `pgai mcp start --surface dblab` — 18 tools):

- Discovery & lifecycle: `dblab_probe`, `dblab_status`, `dblab_branch`,
  `dblab_clone`, `dblab_snapshot`, `dblab_subclone`, `dblab_checkpoint`
- Schema & migrations: `dblab_verify_migration` (`verify` and `analyze`), `dblab_diff`
- CDC, masking & sync: `dblab_cdc`, `dblab_masking`, `dblab_pull`
- Governance & Supabase: `dblab_governance`, `dblab_supabase`
- Embedded Joe & query tuning: `joe_sessions`, `joe_explain`, `joe_exec`, `joe_optimize`

Replies are compact JSON: `{"ok":true,...}` or `{"ok":false,"error":...,"hint":...}`.

## Hard rules

- Never point `dsn`, `joe_exec`, or `joe_optimize` at prod. Only use the clone's
  recorded endpoint (or an explicit per-clone tunnel in `PGAI_CLONE_TUNNEL_MAP`).
- Create a savepoint before anything you might want to undo. Rewind after a test.
- A migration ships only with verdict `safe`, or with `risky` explained to the
  human and accepted by them. `dangerous` (data loss) needs an explicit yes.
- Indexes go to prod as `create index concurrently`. Use `concurrently_sql`
  from the bundle as is.
- Never put passwords in CDC payloads over Cloud or in repo files (`.dblab/config.json`);
  pass engine env var names (`--source-password-env`, `--target-password-env`).
- Do not destroy clones, snapshots, or branches you did not create.

## Discovery & start of a task

Check engine health and supported DBLab 5 features first:

```bash
pgai dblab status --json
pgai dblab capabilities --json
```

Or via MCP:

```
dblab_status action=capabilities project=<p>
dblab_branch action=bind_worktree project=<p> worktree_path=<path>   # branch = git branch
dblab_clone  action=create project=<p> branch=<branch>               # → clone.id, safe connection fields
```

Protect important clones, branches, or snapshots against auto-deletion:

```bash
pgai dblab clone create --project <p> --branch <branch> --db-user <user> [--subclones 4] [--savepoint base]
pgai dblab clone protect <clone-id> [--duration-minutes 120 | --unprotect]
pgai dblab branch protect <branch> [--duration-minutes 120 | --delete-at <rfc3339> | --unprotect]
pgai dblab snapshot protect <snapshot-id> [--duration-minutes 120 | --delete-at <rfc3339> | --unprotect]
```

PG18 in-clone database subclones (shares parent state, isolated writes):

```bash
pgai dblab subclone create <clone-id> --name sub_worker_1 --template-db app_template
pgai dblab subclone list <clone-id>
pgai dblab subclone reset <clone-id> sub_worker_1
pgai dblab subclone delete <clone-id> sub_worker_1
```

Or via MCP: `dblab_subclone action=create|list|reset|delete project=<p> clone_id=<c> ...`.

## Safe migration loop

Run static analysis first (no clone needed), then verify on a clone:

```bash
pgai dblab verify-analyze --file migrations/0042.sql --json
pgai dblab savepoint create <c> --name base
pgai dblab verify <c> --file migrations/0042.sql --max-lock-ms 500
pgai dblab diff branch:main <c> --include-data
pgai dblab savepoint rewind <c> --name base
```

Or via MCP:

```
dblab_checkpoint       action=create project=<p> clone_id=<c> name=base   # savepoint (tool name kept for compatibility)
dblab_verify_migration mode=verify project=<p> clone_id=<c> sql=<migration> rewind=false
dblab_diff             project=<p> from=<c> to=savepoint:base
dblab_checkpoint       action=rewind project=<p> clone_id=<c> name=base
```

For fast read-only static analysis before touching a clone, call `dblab_verify_migration mode=analyze project=<p> sql=<migration>`.

Keep `rewind=false` on `dblab_verify_migration` so `dblab_diff` inspects the
migrated clone before `dblab_checkpoint action=rewind` resets it.

Read the verdict:

- `safe` — ship.
- `risky` — locks or rewrites. Each finding has a `fix`. Typical:
  - `create index` → `create index concurrently`
  - `set not null` → `add constraint ... check (col is not null) not valid;`
    `validate constraint ...;` then `set not null`
  - `add constraint ... foreign key` → `... not valid;` then `validate constraint`
  - type change → new column, backfill in batches, swap
  - always `set lock_timeout = '2s';` before DDL, and retry
- `dangerous` — data loss (`drop column`, `drop table`, `truncate`). Stop, ask.

`dblab_diff` `postgrest.breaking > 0`: the API changes for clients (dropped or
renamed column, table, rpc). Say which, before shipping.

## Slow query → evidence bundle

1. Manage persistent per-user Joe sessions or inspect plans:

```bash
pgai joe create --branch <branch> --name perf-work
pgai joe sessions
pgai joe session <session-id>
pgai joe branch <other-branch>
pgai joe plan 'select ...' --passes 2
pgai joe explain 'select ...' --clone <c> --passes 2
pgai joe history --limit 20
pgai joe format plan.json
```

Or via MCP: `joe_sessions action=list|get|create|switch_branch|delete|history|plan|reset|format` and `joe_explain`.

2. Try candidate indexes or rewrites on a clone and capture an evidence bundle:

```bash
pgai joe optimize --clone <c> --dsn "$PGAI_CLONE_DSN" \
  --query "select ... from orders where customer_id = 42 order by created_at desc limit 20" \
  --candidate "idx_orders_customer_created=create index idx_orders_customer_created on orders (customer_id, created_at desc)"
```

Or via MCP:

```
joe_optimize action=run project=<p> clone_id=<c> dsn=<clone dsn>
  query="select ..."
  candidates=[
    {"name":"idx_orders_customer_created","sql":"create index idx_orders_customer_created on orders (customer_id, created_at desc)"},
    {"name":"rewrite_lateral","query":"select ... (rewritten)"}
  ]
```

It creates a savepoint, runs baseline cold + warm, applies each candidate on the base
savepoint, measures it, rewinds between candidates, leaves the clone as it
found it, and returns the bundle (`speedup_factor`, `buffer_reduction_pct`,
`lock_impact`, `index_size_bytes`, `concurrently_sql`, `markdown`). Render a
saved bundle again with `pgai joe optimize --format bundle.json` or
`joe_optimize action=format bundle=<json>`.

No winner (`winner` absent): say so. Do not ship an index that did not help.

## Continuous logical CDC & PII masking

Validate masking rules (including value transforms and `drop_column` across both the initial snapshot and ongoing CDC), discover PII columns, and build subsetting plans before starting CDC:

```bash
pgai dblab masking discover --schema schema.json
pgai dblab masking validate --config masking.yml --schema schema.json
pgai dblab masking subset-plan --config masking.yml --schema schema.json
```

Run CDC preflight checks, start/stop logical replication, and approve held columns:

```bash
pgai dblab cdc check --source-dsn 'postgresql://repl@src/db' --target-dsn 'postgresql://dblab@localhost:5432/db' \
  --source-password-env DBLAB_CDC_SOURCE_PASSWORD --target-password-env DBLAB_CDC_TARGET_PASSWORD \
  --masking-config masking.yml
pgai dblab cdc start --config cdc.json
pgai dblab cdc status
pgai dblab cdc approve-column public.users tax_id_no --rule hash --resume
# Shorthand also works: pgai dblab cdc approve-column public.users.tax_id_no --rule hash --resume
# Or approve explicitly without masking: pgai dblab cdc approve-column public.users.notes --allow-unmasked --resume
pgai dblab cdc stop
```

Or via MCP: `dblab_masking` (`validate|discover|subset_plan`) and `dblab_cdc` (`status|check|start|stop|approve_column`).

## Governance & provenance

Inspect masking provenance, check quotas/policies before cloning or pulling, and view/update engine policy:

```bash
pgai dblab governance policy
pgai dblab governance policy set --file policy.json
pgai dblab governance provenance <snapshot-or-clone-id>
pgai dblab governance evaluate --action clone --snapshot <snapshot-id> --agent claude
```

Or via MCP: `dblab_governance action=policy_get|policy_set|provenance|evaluate`.

## Supabase: auth as a user, check RLS, read the inbox

```bash
pgai dblab supabase up <branch-id> --tier api [--pii-isolated --app-image ghcr.io/org/app:pr-42]
pgai dblab supabase status <branch-id>
pgai dblab supabase auth-as <branch-id> --user-id <uuid> --email a@example.com
pgai dblab supabase inbox <branch-id> --limit 10
pgai dblab supabase down <branch-id>
```

Or via MCP:

```
dblab_supabase action=start   project=<p> clone_id=<c> tier=api pii_isolated=true app_container_image=ghcr.io/org/app:pr-42
dblab_supabase action=auth_as project=<p> clone_id=<c> user_id=<uuid> email=a@example.com
dblab_supabase action=inbox   project=<p> clone_id=<c> email=a@example.com
```

`auth_as` returns `jwt`, `headers`, and `rls_session_sql`. Plan under RLS:

```
joe_explain project=<p> clone_id=<c> dsn=<clone dsn> query="select * from documents" jwt_claims={"sub":"<uuid>","role":"authenticated"}
```

RLS policies that call functions per row (`auth.uid()` not wrapped in
`(select auth.uid())`) show up here as slow plans. Fix:

```sql
create policy p on documents using (owner_id = (select auth.uid()));
```

Mail never leaves the clone (Mailpit).

## Bidirectional ZFS pull, push & remotes

DBLab 5 is ZFS-only (LVM is removed). Manage remotes, inspect branch manifests,
pull remote snapshots, push branches back, or abort partial receives:

```bash
pgai dblab pull remotes list
pgai dblab pull remotes add cloud https://dblab.example.com --token-env DBLAB_REMOTE_TOKEN
pgai dblab pull remotes remove cloud
pgai dblab pull manifest main
pgai dblab pull cloud main --dry-run --json
pgai dblab pull cloud main [--snapshot <id|guid>] [--timeout 0]
pgai dblab push cloud main --dry-run --json
pgai dblab push cloud main [--resume-token <tok>] [--timeout 0]
pgai dblab pull-abort [--target-dataset <dataset>]
```

Or via MCP: `dblab_pull action=remotes_list|remotes_add|remotes_remove|manifest|sync|push|abort_receive`.

For production HA, use a 3-node cluster (1 primary and 2 standbys); treat L2ARC and SLOG as optional and experimental.

## End of a task

```
dblab_clone action=destroy project=<p> clone_id=<c>
```

Keep the clone only if the human asked to.
