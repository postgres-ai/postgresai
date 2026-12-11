# DBLab 5 CLI & MCP reference (`pgai`)

`pgai` talks directly to a DBLab 5 engine (`--engine-url` / `DBLAB_ENGINE_URL`) or routes through PostgresAI Cloud (`--project`) for engine discovery, source probing, dry-run deploy planning, clones/branches/snapshots/subclones, ZFS savepoints, schema/data diffs, migration verification and static analysis, continuous logical CDC with PII masking, bidirectional ZFS pull/push, governance & provenance, Supabase companion stacks, git-branch bindings, and embedded Joe sessions and optimization loops.

## CLI reference

### Engine discovery & source probe

```bash
pgai dblab status
pgai dblab capabilities
pgai dblab probe 'postgresql://<user>@<host>:5432/<db>'   # <10s: version, glibc, extensions, PII hints, cost, config
pgai dblab deploy --dry-run --dsn 'postgresql://...' --provider rds --region us-east-1 --arch arm64
```

### Clones, branches, snapshots & protection

```bash
pgai dblab clone list|create|status|reset|destroy --project <p> ...
pgai dblab clone create --project <p> --db-user <u> [--subclones <1..64>] [--savepoint <name>]
pgai dblab clone protect <clone-id> [--duration-minutes <n> | --unprotect]

pgai dblab branch list|create|delete|log --project <p> ...
pgai dblab branch protect <branch> [--duration-minutes <n> | --delete-at <rfc3339> | --unprotect]
pgai dblab branch bind [--clone <id>] [--pr <n>] [--project <p> | --engine-url <url>]   # git branch/worktree -> DBLab branch and target, in .dblab/branches.json
pgai dblab branch current | bindings | unbind

pgai dblab snapshot list|create|destroy --project <p> ...
pgai dblab snapshot protect <snapshot-id> [--duration-minutes <n> | --delete-at <rfc3339> | --unprotect]
```

### PG18 in-clone subclones

```bash
pgai dblab subclone create <clone-id> [--name <db>] [--count <n>] [--template-db <db>] [--target-db <db>]
pgai dblab subclone list <clone-id>
pgai dblab subclone reset <clone-id> <db>
pgai dblab subclone delete <clone-id> <db>
```

### Savepoints, diff & migration verification

```bash
pgai dblab savepoint create|list <clone-id> [--name base]              # alias: checkpoint
pgai dblab savepoint rewind|delete <clone-id> --name base
pgai dblab diff branch:main pr-42 [--include-data]   # selectors: clone:<id> (default), branch:<name>; the target also takes savepoint:<name> (or checkpoint:<name>)
pgai dblab verify-analyze --file migrations/0042.sql                   # static-only analysis (no clone needed)
pgai dblab verify pr-42 --file migrations/0042.sql --max-lock-ms 500   # exit 4 when the policy fails
```

### Continuous logical CDC & standalone PII masking

```bash
pgai dblab masking validate --config masking.yml [--schema schema.json]
pgai dblab masking discover --schema schema.json [--base-config masking.yml]
pgai dblab masking subset-plan --config masking.yml --schema schema.json

pgai dblab cdc status
pgai dblab cdc check --source-dsn ... --target-dsn ... --source-password-env DBLAB_CDC_SOURCE_PW --target-password-env DBLAB_CDC_TARGET_PW
pgai dblab cdc start --config cdc.json
pgai dblab cdc approve-column <table> <column> [--rule <rule>] [--allow-unmasked] [--resume]
pgai dblab cdc approve-column <table>.<column> [--rule <rule>] [--allow-unmasked] [--resume]   # shorthand
pgai dblab cdc stop [--drop-slot] [--drop-publication] [--uninstall-ddl-trigger]
```

### Bidirectional ZFS pull, push & remotes

```bash
pgai dblab pull remotes list
pgai dblab pull remotes add <name> <url> [--token-env <VAR>]
pgai dblab pull remotes remove <name>
pgai dblab pull manifest <branch>
pgai dblab pull <remote> <branch> [--dry-run] [--snapshot <id|guid>] [--target-dataset <ds>] [--require-masked] [--resume] [--force] [--timeout <sec>]
pgai dblab push <remote> <branch> [--dry-run] [--snapshot <name>] [--base-guid <guid>] [--resume-token <tok>] [--target-dataset <ds>] [--require-masked] [--force] [--timeout <sec>]
pgai dblab pull-abort [--target-dataset <ds>]
```

`--timeout 0` (the default for streaming `pull` and `push`) disables the client timeout for multi-GiB ZFS transfers.

### Governance & provenance

```bash
pgai dblab governance policy                  # GET /governance/policy (or `policy get`)
pgai dblab governance policy set --file policy.json
pgai dblab governance provenance <snapshot-or-clone-id>
pgai dblab governance evaluate --action clone|pull [--snapshot <id>] [--user <u>] [--agent <a>] [--storage-bytes <n>]
```

### Supabase companion stack

```bash
pgai dblab supabase up <branch-id> [--tier db|api|full] [--pii-isolated] [--app-image <image>]
pgai dblab supabase status <branch-id>
pgai dblab supabase auth-as <branch-id> [--user-id <uuid>] [--email <addr>] [--role authenticated] [--ttl 3600] [--claims '<json>']
pgai dblab supabase inbox <branch-id> [--limit 10] [--latest]
pgai dblab supabase down <branch-id>
```

### Embedded Joe sessions & query optimization

```bash
pgai joe create [--branch <branch>] [--name <name>] [--clone <id> | --snapshot <id>]
pgai joe sessions
pgai joe session <id>
pgai joe switch <id> [--clone <clone-id>] [--project <p> | --engine-url <url>]
pgai joe branch <branch> [--session <id>]
pgai joe delete <id>
pgai joe plan 'select ...' --clone pr-42 --passes 2
pgai joe explain 'select ...' --clone pr-42 --passes 2
pgai joe exec 'create index ...' --clone pr-42
pgai joe reset [--session <id>]
pgai joe history [--session <id>] [--limit 50]
pgai joe format plan.json                                              # EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) -> text, offline
pgai joe optimize --clone pr-42 --dsn "$PGAI_CLONE_DSN" --query "select ..." --candidate "idx=create index ..."
pgai joe optimize --format bundle.json                                 # render saved evidence bundle as markdown, offline
```

## MCP surface (`--surface dblab` / `--surface all`)

`pgai mcp start --surface dblab` (stdio) exposes 18 tools with explicit `readOnlyHint`/`destructiveHint` safety annotations:

- `dblab_probe`, `dblab_status` (`status|capabilities|healthz`)
- `dblab_branch` (`list|create|delete|log|bind_worktree|protect`)
- `dblab_clone` (`list|status|create|reset|destroy|protect`)
- `dblab_snapshot` (`list|get|create|destroy|protect`)
- `dblab_subclone` (`list|create|reset|delete`)
- `dblab_checkpoint` (`create|list|rewind|delete` -- clone savepoints; tool name kept for backward compatibility)
- `dblab_verify_migration` (`mode=verify|analyze`)
- `dblab_diff`
- `dblab_cdc` (`status|check|start|stop|approve_column`)
- `dblab_masking` (`validate|discover|subset_plan`)
- `dblab_pull` (`remotes_list|remotes_add|remotes_remove|manifest|sync|push|abort_receive`)
- `dblab_governance` (`policy_get|policy_set|provenance|evaluate`)
- `dblab_supabase` (`start|status|stop|auth_as|inbox`)
- `joe_sessions` (`list|get|create|switch_branch|delete|history|plan|reset|format`)
- `joe_explain`, `joe_exec`, `joe_optimize` (`run|format`)

For `joe_explain` and `joe_exec`, targeting a specific clone by `clone_id` requires a direct DBLab engine (`DBLAB_ENGINE_URL`) or a clone DSN on the local MCP surface. The Cloud Joe backend accepts a project or instance target.

### Streamable HTTP server (`pgai mcp serve`)

For cloud agents that cannot spawn a local stdio process, serve the 18-tool `dblab` surface over Streamable HTTP behind OAuth bearer tokens:

```bash
pgai mcp serve [--host 127.0.0.1] [--port 8787] [--resource-url <url>] [--auth-server <url>...] [--allowed-origin <origin>...]
```

- **Defaults:** listens on `127.0.0.1:8787` (`--surface dblab`, `/mcp` endpoint, RFC 9728 metadata at `/.well-known/oauth-protected-resource/mcp`).
- **TLS:** `pgai mcp serve` speaks plain HTTP; place a TLS-terminating reverse proxy in front before exposing it beyond localhost.
- **Auth & scopes:** `dblab:read` and `dblab:write` OAuth scopes are enforced only on `pgai mcp serve` (not on local stdio `pgai mcp start`). With the default verifier, any valid PostgresAI API key sent as `Authorization: Bearer <token>` is validated against the Platform and granted both `dblab:read` and `dblab:write` (with separate valid and rejected token caches).

Install bundled skills (`postgresai`, `dblab-cloud-setup`, `dblab-daily-agent`, and the 5 core PG 17-19 skills; add `--include-hacking` or `--all` for `postgres-hacking`) offline:

```bash
pgai skills install
```

## Target selection & security

- `--engine-url <url>` (or `DBLAB_ENGINE_URL`, token in `DBLAB_TOKEN`) connects to a DBLab 5 engine directly.
- `--project <id|alias>` connects through PostgresAI Cloud.
- `.dblab/config.json` may store `engine_url` or `project` (never a token). Untrusted repo `engine_url` is always refused unless trusted via `DBLAB_TRUST_REPO_CONFIG=1` or `DBLAB_TRUSTED_ENGINES`. Mutating operations against a repo-configured `project` require explicit `--project`, `DBLAB_PROJECT`, `DBLAB_TRUST_REPO_CONFIG=1`, `DBLAB_TRUSTED_PROJECTS`, or a locally configured default `projectName`.
- Plain `http://` is accepted only for localhost or when `DBLAB_ALLOW_HTTP=1` is set. Redirects on authenticated fetches are refused (`redirect: "error"`).
- `branch bind` and `joe switch` save a target with the clone or session. They take it from `--project` or `--engine-url`, else from `DBLAB_ENGINE_URL`, else from `.dblab/config.json`. A later command on that clone or session with a different target exits 2. The reason is `worktree_project_mismatch` for a worktree clone bound to another Cloud project, and `target_mismatch` in all other cases. The error names the fix: pass the clone or session explicitly, or bind again with the target flag.
- `joe_explain`, `joe_exec`, and `joe_optimize` verify DSNs against the clone's recorded host and port unless an explicit per-clone tunnel is configured in `PGAI_CLONE_TUNNEL_MAP`.

## Non-interactive contract

With `--json`, `--non-interactive`, `CI=true`, or no TTY, these commands print one JSON envelope `{ok, code, action_required_url?, data?, error?, warnings?}` and never prompt or open a browser:

- `0`: success
- `1`: runtime failure
- `2`: invalid input or incompatible engine/version
- `3`: a human must act (`action_required_url` tells where; nothing was launched or billed)
- `4`: a migration or governance policy check failed

`pgai joe format` prints plain text into a pipe too; pass `--json` to wrap it in an envelope.

## PR previews

Drop-in GitHub Actions and GitLab CI templates are in [`docs/ci-templates/README.md`](./ci-templates/README.md).
