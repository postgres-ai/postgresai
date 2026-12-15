# PostgresAI CLI

Supported database versions: **PostgreSQL 14-19**.

CLI and 39-tool MCP server (+ 18 DBLab/Joe tools via `--surface dblab|all`) for PostgresAI: free PostgreSQL 17-19 engineering skills (`npx pgai skills`), continuous Postgres health analysis, Cliffs & Walls problem forecasting, enterprise Active Session History (ASH / AAS), AI-assisted root-cause analysis (RCA), and thin-cloned database experiments (DBLab / Joe). Monitoring runs on open-source v4 Parquet + DuckDB SQL telemetry (`pgai-mon`).

## Agent skills

Install the bundled Apache-2.0 PostgreSQL 17-19 and PostgresAI skills offline, with no login or account:

```bash
# Install 8 defaults: 5 PG 17-19 production skills + postgresai + 2 DBLab 5 skills
npx pgai skills

# Include postgres-hacking (PostgreSQL C core) or pick specific skills
npx pgai skills --include-hacking
npx pgai skills --all
npx pgai skills --skill postgres-migrations,postgres-query-tuning

# Install into the current repository instead of global agent directories
npx pgai skills --project

# Preview paths, check status, or remove cleanly
npx pgai skills --dry-run --json
npx pgai skills list
npx pgai skills remove            # aliases: rm, uninstall, --uninstall
```

Global install is the default. The installer auto-detects **Antigravity, OpenCode, Claude Code, Codex, and Cursor** (falling back to Claude + universal `.agents/skills`), updates unmodified bundled files, and leaves your locally modified files alone unless you pass `--force`.

<details>
<summary>Installer flags, agent paths, and symlink rules</summary>

- **Select agents explicitly:** `-a claude,agy,codex,cursor,opencode,universal` (or `-a all`; repeatable, case-insensitive).
- **Command aliases:** `add` (install), `ls` (list), `rm` / `uninstall` / `--uninstall` (remove).
- **Agent paths:** OpenCode uses `~/.config/opencode/skills` globally and `.agents/skills` in projects (symlinked OpenCode config dirs are skipped on auto-detect). Shared project paths write once. Bare `~/.gemini` alone does not imply Antigravity.
- **Symlink safety:** Links to another selected managed target in the same scope are reported as `linked` and left untouched (including on remove). Other symlinked targets are refused; healthy targets continue, and the command exits nonzero if any install or removal target fails. `skills list` shows symlinks without failing.
- **Upgrades and removal:** Re-running install prunes stale dropped bundled files while keeping user-modified files (unless `--force` is set). `skills remove` deletes only managed files and preserves modified or unrelated files.

</details>

## Use with AI agents

PostgresAI works directly with **Antigravity, OpenCode, Claude Code, Codex, and Cursor**.

Start at [PostgresAI Console](https://console.postgres.ai/addorg), create or pick an organization, and choose **Set up with your AI agent**. Follow the generated prompt to connect your database and deploy monitoring (for a billed monitoring box, confirm the price and add a payment method before deployment).

Point your agent to [PostgresAI SKILL.md](https://gitlab.com/postgres-ai/postgresai/-/blob/main/skills/postgresai/SKILL.md) and [postgres.ai/llms.txt](https://postgres.ai/llms.txt), or install the bundled skills with `npx pgai skills`. The platform skill covers telemetry setup, database health analysis, Cliffs & Walls forecasting, AI-assisted RCA with wait events and Active Session History (ASH), and prioritized Issues with recommendations.

### MCP setup

Register the 39-tool stdio MCP server with one command (pass `--surface dblab` for the 18 DBLab/Joe tools, or `--surface all` for all 56; requires Node.js 18+ and `npx` in your client's `PATH`; no global npm install needed):

```bash
# Interactive menu
npx pgai mcp install

# Or register directly for your client
npx pgai mcp install antigravity   # alias: agy
npx pgai mcp install opencode
npx pgai mcp install claude-code   # alias: claude
npx pgai mcp install codex
npx pgai mcp install cursor
```

Each client launches `npx -y pgai mcp start` directly rather than caching a temporary binary path. Restart your client after installation, then sign in with `npx pgai auth login` and list available organizations with `npx pgai orgs` (under a global token, pass `org_id` to organization-scoped tools; a per-organization token supplies its own org).

<details>
<summary>Client config paths and manual stdio setup</summary>

- **Antigravity:** writes `~/.gemini/config/mcp_config.json`.
- **OpenCode:** writes `~/.config/opencode/opencode.json`.
- **Cursor:** writes `~/.cursor/mcp.json`.
- **Claude Code / Codex:** requires their own CLI installed; runs `claude mcp add -s user postgresai -- npx -y pgai mcp start` and `codex mcp add postgresai -- npx -y pgai mcp start`.
- **Safety:** Existing unrelated keys and servers are preserved. Malformed configs and symlinked config files (or symlinked parent directories under home) are refused without overwriting.
- **Manual stdio config:** command `npx`, arguments `["-y", "pgai", "mcp", "start"]`.

</details>

See the [getting-started guide](https://postgres.ai/docs/monitoring/getting-started) and [PostgresAI monitoring](https://postgres.ai/products/monitoring).

## Installation

### From npm

```bash
npx pgai --help
```

For reproducible installs, pin the package version approved for your environment.

Note: in this repository, `cli/package.json` uses a placeholder version (`0.0.0-dev.0`). The real published version is set by the git tag in CI when publishing to npm.

### From Homebrew (macOS)

```bash
# Add the PostgresAI tap
brew tap postgres-ai/tap https://gitlab.com/postgres-ai/homebrew-tap.git

# Install postgresai
brew install postgresai
```

## Usage

Run the CLI without a global installation:

```bash
npx pgai --help
```

## prepare-db (create monitoring user in Postgres)

Create or update the `postgres_ai_mon` user and its monitoring permissions.
The command is idempotent and enables supported observability extensions.
Use it to print SQL, configure managed Postgres, verify access, or reset passwords.
See the [prepare-db guide](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/prepare-db.md) for commands and options.

## Quick start

### One command: `npx pgai mon deploy`

```bash
npx pgai mon deploy 'postgresql://postgres:<password>@<host>:5432/postgres'
```

It signs you in if needed, creates the `postgres_ai_mon` role (or prints the SQL if you pass a non-admin URL), provisions monitoring in PostgresAI Cloud, waits, and prints two links: Database health in the console (`<console>/<org>/projects/<project>/health-preview`) and Grafana (`https://<box>/login/generic_oauth?redirectTo=%2F`).

Key behaviors:
- **Re-runs:** Safe to re-run; a `--clickhouse-key <key-id>:<key-secret>` (Basic Service API Reader key, for ClickHouse Managed Postgres CPU/memory/disk) is validated on re-run and returns `action_required` if rejected.
- **Self-hosted & JSON:** Pass `--self-hosted` to run the stack locally instead. When stdout is not a terminal, output is JSON with `status`, `health_url`, `dashboard_url`, and `next`.
- **Instance management:** `npx pgai mon instances list`, `watch <id-or-name>`, `delete <id-or-name>`, and `set <id-or-name> --vcpus <n>` (org admin; AAS starts within a minute).

To use a direct PostgreSQL connection (not a pooler), select `--provider generic`:

```bash
npx pgai mon deploy "$DATABASE_URL" --provider generic --org <alias> --json --no-wait
```

`--provider generic` is the clearer name for `--provider self-managed` (both work, and the JSON `provider` field stays `self-managed` for compatibility). It works with any reachable PostgreSQL endpoint where the supplied user can create the monitoring role and grant privileges.

**IP allowlisting:** Your machine prepares the database, while the monitoring box connects from its own static IP. If PostgresAI hits a timeout, refused connection, or missing `pg_hba.conf` entry (or if you pass `--ip-first`), deploy reserves the box's static IP for 7 days and pauses. At a terminal, press Enter to continue or `s` to stop; non-interactive runs exit 3 with `"step":"allow_ip"` and `ip`, `cidr`, `host`, `port`, and `reserved_until`. Allow the IP, then run `npx pgai mon deploy <url> --yes --ip-allowed`. A re-run never reserves a second IP; if the box still cannot connect after 90 minutes, the box is removed while the IP stays reserved.

**Private Amazon RDS (AWS PrivateLink):** A non-public RDS instance is monitored over AWS PrivateLink without making it public or opening ports:

```bash
npx pgai mon deploy 'postgresql://postgres:<password>@<instance>.<id>.<region>.rds.amazonaws.com:5432/app'
```

Where the database is reachable (in its VPC), deploy runs and verifies the setup SQL directly; otherwise it writes 0600 files under `~/.config/postgresai/prepare/` (`"step":"prepare_db"` with `sql_file`, `env_file`, `nonce`) so you can run `sql_file` as the master user and re-run deploy.

<details>
<summary>AWS PrivateLink details (CloudFormation, Terraform, IAM, flags)</summary>

- Deploy reads the RDS instance via read-only `aws` CLI calls (`sts get-caller-identity`, `rds describe-db-instances`, `cloudformation describe-stacks`, `ec2 describe-instance-types`; pick a profile with `--aws-profile` or skip with `--no-aws`). Without AWS access, it checks public DNS to detect whether the RDS is public.
- It prints the price and a pre-filled CloudFormation link (or writes a Terraform module with `--terraform`), creates `postgres_ai_mon`, launches the box in the RDS region, and verifies connectivity over PrivateLink.
- At a terminal, deploy waits up to 30 minutes for the stack (found by `RdsInstanceIdentifier`; press `[o]` to open the link). Scripts and agents get exit 3 with `"step":"privatelink_stack"` and `cfn_url`; re-run with `--vpce-service <name>` when AWS is not readable locally.
- Pass `--host-stats` to add host CPU, memory, disk, and IOPS via a read-only role created by the stack. Use `--privatelink` or `--no-privatelink` to force PrivateLink or direct mode.
- Both `sql_file` and `env_file` are deleted once the box is created (delete `env_file` to regenerate SQL). Aurora and RDS Proxy endpoints are not supported over PrivateLink; publicly accessible RDS instances are monitored directly.

</details>

**Supabase:** Run `npx pgai mon deploy --provider supabase` (no URL needed) to connect your Supabase organization and pick a project interactively, or pass `--supabase-project <name or project ID>` for scripts and agents. Without a selection in non-interactive mode (or with `--yes`), it exits 3 with a `projects` list (`selectable` and `reason`). vCPUs are read from the project's compute size. Supabase hostnames passed as URLs also route to the Supabase consent flow.

`generic` does not configure AWS PrivateLink, open firewalls, or skip TLS, permission, or payment checks. Private non-RDS endpoints need a network path or `--self-hosted`.

`npx pgai mon deploy` and `npx pgai dblab deploy` share their options (`--db-url`, `--name`, `--cloud`, `--location`, `--wait`, `--no-wait`, `--yes`, `--json`), status words, exit codes, and `instances list | watch | delete` commands (taking an id or unique name; `watch` is also `status`). With `--json` (or non-TTY stdout), stderr emits newline-delimited JSON progress events (`{"event":"log","level":"error"|"warn"|"info"|"debug","message":...}`, including `--self-hosted` lines with masked credentials; run `npx pgai mon show-grafana-credentials` to view them).

`npx pgai init` wraps `mon deploy` for interactive terminals: it signs in, prompts for the database URL (and ClickHouse API key, hidden while typing), and starts deployment. Outside a terminal or with `--json`, it prints the `npx pgai mon deploy` command instead.

| Option | |
|---|---|
| `--provider <provider>` | `generic` (direct PostgreSQL; `self-managed` remains an alias), `clickhouse`, `rds` or `supabase`; default: detected from the host |
| `--clickhouse-key <key-id>:<key-secret>` | ClickHouse Cloud API key, for CPU, memory and disk |
| `--self-hosted` | run the stack on this machine (`mon local-install`) instead of PostgresAI Cloud |
| `--reset-password` | the monitoring role exists and its password is lost: set a new one (see below) |
| `--monitoring-user <name>` | monitoring role to create or use (default `postgres_ai_mon`, max 63 bytes; MCP: `monitoring_user`). Custom roles carry their own password via `PGAI_MON_PASSWORD` (or a role URL) and must be unprivileged monitoring-only roles; refused for PrivateLink RDS and Supabase (see details below) |
| `--db-url <url>` | the database URL, instead of the argument |
| `--name <name>` | the instance's name (default: `host[:port]/database`); ignored, with a note, for a database already monitored |
| `--privatelink` / `--no-privatelink` | RDS: over AWS PrivateLink (not publicly accessible) or directly; default: decided from AWS, else public DNS (see the PrivateLink paragraph above) |
| `--vpce-service <name>` | RDS over PrivateLink: the stack's `VpceServiceName` output, when AWS is not read here |
| `--host-stats` / `--host-stats-role <arn>` | RDS over PrivateLink: host CPU, memory, disk and IOPS through the stack's read-only role (its `HostStatsRoleArn` output, when not read from AWS) |
| `--aws-profile <name>` / `--no-aws` | RDS: the aws CLI profile that reads the instance and its stack (read-only); `--no-aws` skips AWS |
| `--terraform` | RDS over PrivateLink: write the stack as a Terraform module (`./postgresai-privatelink-<instance>/`) instead of the CloudFormation link |
| `--cloud <cloud>` | `mon deploy`: `aws` or `hetzner`; default: the database's cloud (its RDS, Aurora, EC2 or Supabase region), else AWS. `dblab deploy`: `hetzner`, `aws` or `gcp` (default `hetzner`) |
| `--location <location>` | a location of that cloud: an AWS region, or a Hetzner location (`fsn1`, `nbg1`, `hel1`, `ash`, `hil`). `mon deploy` default: the database's region, else us-east-1 on AWS; a location of another cloud is refused before anything is created |
| `--vcpus <n>` | `mon deploy` only: the database server's vCPUs. Without it there is no AAS (database load) data; at a terminal you are asked. On a database already monitored, it sets missing vCPUs (a set value is changed with `mon instances set`) |
| `--wait <minutes>` | how long to wait for the monitoring box; `0` does not wait (default 20) |
| `--no-wait` | the same as `--wait 0` |
| `-y, --yes` | never prompt: deploy where shown and accept the price (`mon deploy` does not start the browser sign-in; `mon instances delete` does not ask). Without it, `mon deploy` asks before creating any box, free or billed, and at a terminal lets you choose another cloud and location; not at a terminal it stops (exit 3) with the place, the price and `choices` |
| `--coupon <code>` | promotion code for the organization's monitoring subscription |
| `--json` | JSON output, also on a terminal |

Without `--yes`, a non-interactive run for a billed box returns `action_required` with the price
and asks you to re-run with `--yes` to accept it.

| Environment | |
|---|---|
| `PGAI_API_KEY` | the API key, instead of signing in (agents, CI) |
| `PGAI_MON_NONCE` | RDS over PrivateLink: with `PGAI_MON_PASSWORD`, the password and nonce of a setup SQL that ran (`"step":"prepare_db"`), instead of the saved `env_file` |
| `PGAI_MON_PASSWORD` | the password of `postgres_ai_mon`. For a new role it is set; for an existing role it is checked by logging in, and never changed. Without it a new role gets a generated password. Not needed for another database on a server PostgresAI already monitors for the organization, with `sslmode=require` or `verify-*` in the URL (see below) |
| `PGPASSWORD` | the password for a URL without one. With a `postgres_ai_mon` URL it is the password the monitoring box gets, once the server has checked it |
| `PGSSLMODE` | the `sslmode` for a URL without one (`sslmode` in the URL wins, as in libpq) |
| `CLICKHOUSE_KEY_ID` + `CLICKHOUSE_KEY_SECRET` | instead of `--clickhouse-key`; read for ClickHouse hosts only |

<details>
<summary>Monitoring role, password reset, TLS, and URL details</summary>

- **Password resets (`--reset-password`):** The monitoring role (`postgres_ai_mon`, or `--monitoring-user`) is shared across the server, so `mon deploy` never overwrites an existing password automatically. If the password is lost, run `npx pgai mon deploy <admin-url> --reset-password` (uses `PGAI_MON_PASSWORD`, or generates one). Refused while another database on the same server is monitored with that role, with `--self-hosted`, or for an already-monitored database. After price acceptance, deploy holds a 15-minute server lock until the box request completes (concurrent resets exit 3).
- **Reusing stored passwords across databases on the same server:** For a second database on a server PostgresAI already monitors in the same org, pass `sslmode=require` or `verify-*` in the URL and PostgresAI reuses the kept `postgres_ai_mon` password automatically. Without TLS, set `PGAI_MON_PASSWORD` explicitly.
- **Custom `--monitoring-user` rules:** Names containing `'`, `$`, `%`, `\`, or control characters are refused. The role cannot be a superuser, cannot have `CREATEDB`, `CREATEROLE`, `REPLICATION`, or `BYPASSRLS`, cannot own objects, cannot belong to roles outside `pg_monitor`, `pg_read_all_stats`, `pg_read_all_settings`, and `pg_stat_scan_tables`, and cannot hold extra grants or `WITH GRANT/ADMIN OPTION` (application `SELECT` grants on tables/views are allowed). Refused on private RDS over PrivateLink and Supabase.
- **Password-check probe:** When preparing an existing role with a supplied password, `mon deploy` probes with a random password to check whether the server enforces password auth. Cloud deploy makes up to 2 probes, `--self-hosted` makes 1, and creating/resetting with an admin URL or reusing a stored password makes 0. Each probe logs one failed auth line and counts toward fail2ban/credcheck; on `trust` servers, put the password in the URL rather than `PGPASSWORD`.
- **Non-superuser preparation:** A non-superuser role creates `postgres_ai_mon` only if it has `CREATEROLE`, `CREATE` on the database, `pg_stat_statements` installed, and on PG 16+ `ADMIN OPTION` on `pg_monitor` and `pg_read_all_stats`; otherwise deploy prints the SQL without modifying the database.
- **URL handling and cleanup:** `host`/`port` query params are refused. Only `sslmode` and `application_name` are forwarded to the monitoring box (`channel_binding` is stripped per the [collector rule](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/prepare-db.md#clickhouse-managed-postgres)); local `sslrootcert`/`sslcert`/`sslkey` files apply only to local connections. If preparation fails or the platform refuses launch, a newly generated role is rolled back automatically (on 5xx/timeouts the role stays in case the box started). Admin URLs without a database fall back to `PGDATABASE` or the username.

</details>

`npx pgai mon deploy`, `npx pgai mon instances watch` and `npx pgai mon instances list` use the same words, and so
do `npx pgai dblab deploy` and `npx pgai dblab instances`:

| `status` | Meaning | Exit code |
|---|---|---|
| `ready` | monitoring works; `health_url` (when the project is found) and `dashboard_url` are set | 0 |
| `in_progress` | the monitoring box is being set up (`npx pgai mon deploy --no-wait`; also when the `--wait` of `npx pgai mon instances watch` or `npx pgai dblab deploy` ran out); follow it with the `next` command (`npx pgai mon instances watch <id>`; for DBLab, `npx pgai dblab instances watch <id>`) | 0 |
| `deleting` | a delete is in progress, also the result of `npx pgai mon instances delete` | 0 |
| `deleted` | it is gone | 0 |
| `inactive` | deactivated (billing) | 1 |
| `action_required` | do what `next` says, then re-run; also when the `--wait` of `npx pgai mon deploy` ran out with the box still starting (`next`: "Still in progress ... resume with npx pgai mon instances watch <id>") | 3 |
| `failed` | `next` has the reason | 1 |

When PostgresAI is slow to answer the box request for a database URL, `npx pgai mon deploy` says it is still
creating the monitoring box and looks for the box for up to 5 minutes (30 seconds from the MCP tool)
before `--wait` starts, also with `--no-wait`; then it follows the box as usual. If no box appears, it
stops with `action_required` and says to check `npx pgai mon instances list` before running deploy again.

`npx pgai init` exits with 130 when cancelled at a prompt (Ctrl-C, Ctrl-D).

`--self-hosted` starts `mon local-install` with the monitoring URL, the API key and the ClickHouse
key in its environment (`PGAI_DB_URL`, `PGAI_API_KEY`, `CLICKHOUSE_*`), not in its arguments.
`mon local-install` reads `PGAI_DB_URL` like `--db-url`, and `PGAI_API_KEY` only together with
`PGAI_DB_URL`: an exported `PGAI_API_KEY` alone does not change a plain or `--demo` install.
`mon targets add [name]` reads `PGAI_DB_URL` when argv has no `postgres://` / `postgresql://` URL
(a URL in argv wins); with it set, a lone argument other than a plain name (ASCII letters,
digits, `.`, `_`, `=`, `-`, with no `password=` / `pwd=`) is refused. Its default name is
`<host>-<database>`. Percent-encode the user name and the password one at a time (all but ASCII
letters, digits, `-`, `.`, `_` and `~`), and an `@` in the database name or the query. A user name
or password that pgx would misread or refuse is refused; an `@` after the host is refused, since it
cannot be told apart from one in a password; so is a control character anywhere in the URL.
Under sudo, pass `PGAI_DB_URL` on stdin, not with `--preserve-env`: sudo logs the variables it keeps.
Where sudoers enables I/O logging (`log_input`), sudo records stdin too: read the URL from a file
of mode 0600 inside the root shell instead.

### Authentication

Authenticate via browser to obtain API key:
```bash
npx pgai auth
```

This will:
- Open your browser for authentication
- Prompt you to select an organization, or **All my organizations** (which mints a *global token*)
- Automatically save your API key to `~/.config/postgresai/config.json`

#### Token kinds

|  | Per-organization token | Global token (`pai_global_...`) |
|---|---|---|
| Reaches | one organization | every organization you belong to |
| Org selection | implied by the token | **named on every org-specific command** |
| Lifetime | 1 year by default¹ | **at most** 1 year² |

¹ The Console pre-fills one year from today and accepts a later date; the
platform enforces no maximum on per-organization tokens.

² A hard cap: the platform refuses a global token expiring more than a year
out ("A global token may not be valid for more than 1 year"). Both limits are
the platform's, not the CLI's (see
[platform-all#629](https://gitlab.com/postgres-ai/platform-all/-/issues/629) /
[!709](https://gitlab.com/postgres-ai/platform-all/-/merge_requests/709)).

A global token is bound to *you* rather than a single organization, so switching companies does not require re-running browser login. Because the CLI cannot guess which organization you mean, pass it explicitly:

```bash
npx pgai issues list --org acme          # by alias
npx pgai reports list --org-id 5225      # by numeric id (same on every org-scoped command)
PGAI_ORG=acme npx pgai checkup ...       # for scripts and agents

npx pgai orgs                            # which organizations can this token reach?
npx pgai orgs create --name "My team" --alias my-team --json  # global user token required
```

`--org` always means an alias and `--org-id` always means a numeric id.
Organization aliases have no format restriction, so an all-digit alias is
legal; one flag accepting both forms would have to guess, and guessing wrong
writes into the wrong organization.

Nothing is stored: there is no "current organization" to get out of sync, and
no shared state for parallel agents to race. Per-organization tokens are
unaffected and need no flag.

The MCP server follows the same rule: under a global token, `org_id` becomes a
required tool argument instead of falling back to a stored default.

### DBLab in PostgresAI cloud: `npx pgai dblab deploy`

```bash
PGPASSWORD=<password> npx pgai dblab deploy 'postgresql://<user>@<host>:5432/<db>'
```

The same options as `npx pgai mon deploy` (`--db-url`, `--name`, `--location`, `--wait`, `--no-wait`, `--yes`, `--json`),
plus `--size S|M|L` (default `S`), `--disk <GiB>` (default 50), `--cloud hetzner|aws|gcp` and
`--provider generic|rds|supabase` (default: detected; `self-managed` remains an alias of `generic`). `--name` defaults to
the database's name; `--wait` to 120 minutes.
It shows the estimated monthly cost before asking; with no payment method it stops with the billing page (exit 3).
`npx pgai dblab instances list | watch (status) | delete` take an id or a name.

The server gets no SSH keys of yours: clones are reached through an SSH tunnel as `dblab-tunnel`, a user that can only
forward to the clone ports. Allow your key after the deploy (organization admins; it applies within a minute):

```bash
npx pgai dblab access add <id or name> --public-key-file ~/.ssh/id_ed25519.pub   # or --ssh-key <org key name or id>
npx pgai dblab access list <id or name>      # the allowed keys, and the tunnel command
npx pgai dblab access remove <id or name> --ssh-key <org key name or id>
ssh -N -L 6000:127.0.0.1:6000 dblab-tunnel@<server ip>   # then: psql "host=127.0.0.1 port=6000 ..."
```

`--ssh-key` on `npx pgai dblab deploy` puts organization keys on the server itself, only in an environment that allows
that.

DBLab 5 commands (probe, savepoints, diff, verify, CDC, branch bindings, Joe): see [docs/dblab-v5.md](../docs/dblab-v5.md).

### Start monitoring

Start monitoring with demo database:
```bash
npx pgai mon local-install --demo
```

Start monitoring with your own database:
```bash
npx pgai mon local-install --db-url postgresql://user:pass@host:5432/db
```

Complete automated setup with API key and database:
```bash
npx pgai mon local-install --api-key your_key --db-url postgresql://user:pass@host:5432/db -y
```

This will:
- Configure API key for automated report uploads (if provided)
- Add PostgreSQL instance to monitor (if provided)
- Generate secure Grafana and replication passwords
- Start all monitoring services
- Open Grafana at http://localhost:3000

For a new target URL without TLS parameters (`sslmode`, `sslrootcert` or another `ssl*` key),
`mon local-install` and `mon targets add` check the server certificate and host name with a TLS
handshake only; no credentials are sent. The check trusts the public root CAs that ship with Node.js.
If they verify, the target is saved with `sslmode=verify-full`. Otherwise the URL is saved as given
and the TLS check warning tells how to turn on verification (`sslmode=verify-full`). There is no check,
and the URL is saved as given without the TLS check warning, when the URL has a TLS parameter, a
`host`, `hostaddr` or `port` parameter, a `#`, a whitespace character, several hosts, a socket path,
an IP address as host, or a host name that ends with a dot. For a URL saved without `sslmode`,
`mon local-install` also prints its `sslmode=(unset): TLS chain is NOT verified` line. A URL with
`channel_binding=require` keeps its existing check, which connects and logs in.

## Commands

### Monitoring services management (`mon` group)

#### Service lifecycle
```bash
# Complete setup with various options
npx pgai mon local-install                                  # Interactive setup for production
npx pgai mon local-install --demo                           # Demo mode with sample database
npx pgai mon local-install --api-key <key>                  # Setup with API key
npx pgai mon local-install --db-url <url>                   # Setup with database URL
npx pgai mon local-install --api-key <key> --db-url <url>   # Complete automated setup
npx pgai mon local-install -y                               # Auto-accept all defaults

# Service management
npx pgai mon start                  # Start monitoring services
npx pgai mon stop                   # Stop monitoring services
npx pgai mon restart [service]      # Restart all services, or re-create one (applies new settings)
npx pgai mon status                 # Show monitoring services status
npx pgai mon health [--wait <sec>]  # Check monitoring services health
```

##### local-install options
- `--demo` - Demo mode with sample database (testing only, cannot use with --api-key)
- `--api-key <key>` - PostgresAI API key for automated report uploads
- `--db-url <url>` - PostgreSQL connection URL to monitor (format: `postgresql://user:pass@host:port/db`)
- `--instance-id <uuid>` - Adopt a console-provisioned monitoring instance (also via the `PGAI_INSTANCE_ID` env var)
- `-y, --yes` - Accept all defaults and skip interactive prompts

When `--instance-id <uuid>` (or `PGAI_INSTANCE_ID`) is set, `local-install` forwards the id to the platform, which **adopts** the already-provisioned monitoring instance instead of self-registering a duplicate under an auto-created `postgres-ai-monitoring` project. The CLI then persists the adopted instance's real project to `.pgwatch-config`, so checkup reports upload alongside the rest of that instance's health data. Adoption is awaited (with one automatic retry); if it fails, the CLI warns and reports fall back to the default project until you re-run `local-install`. Without the flag, the legacy self-registration path is byte-for-byte unchanged.

`local-install` writes `.env` in the monitoring directory. It keeps existing `REPLICATOR_PASSWORD`, `PGAI_MON_TOKEN` (the bearer token for `pgai-mon`), and `PGAI_MON_READ_TOKEN` (the read-only token used by Grafana, the reporter, and instance-jobs), or generates random values when missing. Legacy `VM_AUTH_*` and `VM_*_AUTH_KEY` keys are dropped during `local-install` (`mon update` leaves them alone). If you run `docker compose` directly or maintain `.env` yourself, run `npx pgai mon update-config` once to add `PGAI_MON_TOKEN`.

##### Project name and ports

Compose names the containers after the project: `<project>-<service>-1`. The project is
`COMPOSE_PROJECT_NAME` in `.env`, or else the name of the monitoring directory. Every `mon`
command finds the containers through that project, so another stack on the same host is
never touched. Grafana's host port is `GRAFANA_PORT` (3000) and pgai-mon's is
`PGAI_MON_PORT` (8765), both on 127.0.0.1. `local-install` keeps these keys, and the CLI
reads them for `mon health`, `mon sql --local` and the Grafana URL it prints. To run a second
stack on one host (for example monitoring v4 beside the old stack), give it its own directory,
project name and Grafana port; see "Monitoring v4 beside the old stack on one host" in
[CONTRIBUTING.md](../CONTRIBUTING.md).

##### Metrics store (`PGAI_MON_STORE`)

pgai-mon keeps metric history in the Docker volume `pgai_mon_data` unless
`PGAI_MON_STORE` is set in the monitoring directory's `.env`:

```bash
PGAI_MON_STORE=s3://<bucket>/<prefix>
AWS_REGION=<region>
```

`local-install` prints where history goes (the store URL, no credentials).
pgai-mon reads S3 credentials through the AWS SDK's default chain. On EC2
with an instance role, containers reach the instance metadata service only with
an IMDS hop limit of 2 (`aws ec2 modify-instance-metadata-options --instance-id <id>
--http-put-response-hop-limit 2`); with the hardened limit of 1, set
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` (and `AWS_SESSION_TOKEN` for
temporary credentials) in `.env` instead, which compose passes to pgai-mon.
Without either, pgai-mon cannot reach the bucket and the install fails with
pgai-mon unhealthy.

##### Retention (`PGAI_MON_RETENTION_DAYS`)

pgai-mon keeps 14 days of metrics and 30 days of query texts, as the previous
stack did. Change it in the monitoring directory's `.env` (`0` keeps everything):

```bash
PGAI_MON_RETENTION_DAYS=60
PGAI_MON_TEXTS_RETENTION_DAYS=90
```

Files older than that are deleted from the store, in the bucket too. Monthly
rollup files are deleted once their whole month is older, so coarse (1 h and
1 d) history can outlive the setting by up to a month. An install upgraded from
the previous stack keeps its `VM_RETENTION_PERIOD` and `QUERYID_RETENTION_HOURS`
(rounded up to days) until the variables above are set.

#### Monitoring target databases (`mon targets` subgroup)
```bash
npx pgai mon targets list                       # List databases to monitor
npx pgai mon targets add <conn-string> <name> [--cluster <name>] # Default cluster: default
# Same, URL kept out of argv and out of the sudo log (read from stdin, not exported),
# unless sudoers enables I/O logging (log_input), which records stdin:
printf '%s\n' "$URL" | sudo -H sh -c 'IFS= read -r PGAI_DB_URL; export PGAI_DB_URL; exec npx -y pgai mon targets add <name>'
# With log_input, read it from a file of mode 0600 inside the root shell:
sudo -H sh -c 'IFS= read -r PGAI_DB_URL < /path/to/db-url; export PGAI_DB_URL; exec npx -y pgai mon targets add <name>'
npx pgai mon targets remove <name>              # Remove monitoring target
npx pgai mon targets test <name>                # Test target connectivity
```

The sudo examples require Node.js and `npx` in root's PATH. `sudo -H` keeps npm's cache in root's home, separate from your user cache; `-y` avoids an npm install prompt on redirected stdin. Pin `pgai@<approved-version>` when the root invocation must use a specific release.

`targets add` saves a new target with `sslmode=verify-full` when its URL has no TLS parameters and the TLS check passes (see [the TLS check](#start-monitoring)).

The first report after startup ends its window at run time; later reports end at the previous full hour.
Failed attempts keep the current-time window until a report succeeds.
Targets in one replication cluster should share `--cluster`; use different names for unrelated servers.
Adding a new target to a cluster that already has targets prints a note naming up to three of them.
For existing targets, edit `custom_tags.cluster` in `instances.yml`. An add with a different cluster
is refused; an add without `--cluster` preserves an existing target's cluster.
When a label contains several confirmed primaries, monitoring v4 generates a separate report for each.
Standbys join the primary with the same PostgreSQL system identifier (`sys_id`), if exactly one matches.
Unassignable standbys and nodes with unknown roles stay with the first primary by node name; a warning names them.
Split units use `<cluster>/<primary node>` in per-query `cluster_id`, with URL-encoded file prefixes
(for example, `default%2Fnode-01_A002.json`), and each gets a separate platform report.
Ordinary cluster prefixes stay unchanged. If a split prefix collides, it gets a deterministic
numeric suffix (`_2`, `_3`, ...), shared by its report files, query files, and upload filenames.
A label with one primary keeps its existing names and node grouping. With no confirmed primary,
the first unknown-role node fills the primary slot and the rest are listed as standbys.

An empty check result includes `available` and `reason`. Without source rows, it says what could be
missing rather than claiming there are no issues. Index checks say `available: true` with "nothing
found" only when their source returned rows for every covered database and all were excluded as
system indexes. A failed, missing, or empty source result for any database keeps it unavailable.

For ClickHouse Cloud host metrics, see the [setup and credential storage guide](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/prepare-db.md#clickhouse-cloud-host-metrics): the key secret is stored in plaintext in `host-metrics/clickhouse-<name>.secret` (mode 0600).

#### Configuration and maintenance
```bash
npx pgai mon config                         # Show monitoring configuration
npx pgai mon update-config                  # Apply configuration changes
npx pgai mon update                         # Update monitoring stack
npx pgai mon reset [service]                # Remove all data, or re-create one service (its named volumes are kept)
npx pgai mon clean                          # Remove this install's containers and data
npx pgai mon check                          # System readiness check
npx pgai mon shell <service>                # Open shell to monitoring service
```

`mon clean` removes this project's containers, volumes, unused networks, and dangling images (pass `--keep-volumes` to keep data). With either default project name (`monitoring` or `postgres_ai_configs`), it also removes listed historical volumes from both names; with a custom `COMPOSE_PROJECT_NAME`, it keeps them and prints a `docker volume rm` command. Use a custom project name and separate `GRAFANA_PORT` / `PGAI_MON_PORT` values in `.env` when running beside another install.

### SQL queries (`mon sql`)

Ask a monitoring instance a read-only SQL question about its own metric store
(pgai-mon) through the platform. The platform never connects to the instance: it
queues the query as a job, the instance picks it up on its next poll, runs it
against its own store, and posts the answer back.

```bash
npx pgai mon sql "select metric, count(*) from series group by 1 order by 2 desc limit 10" \
  --instance <instance-uuid>

# by project id, alias or name instead of the instance id; one metric's last hour
npx pgai mon sql "select ts, labels['dbname'] as dbname, value
  from pgai_samples('pgwatch_db_size_size_b', [], epoch_ms(now() - interval 1 hour), epoch_ms(now()))
  order by ts desc limit 20" --project my-db

# on the box itself, --instance is read from .pgwatch-config
npx pgai mon sql "select 1"

# on the box itself, straight to pgai-mon (127.0.0.1:8765 or PGAI_MON_PORT, token from .env):
# no API key, no platform, no instance-jobs needed
npx pgai mon sql --local "select metric, count(*) from series group by 1 order by 2 desc limit 10"
```

The views (`series`, `query_texts`, ...) are defined in
`mon/schema/views.sql`; `GET /schema` on pgai-mon lists them. Read raw samples
with `pgai_samples(metric, matchers, start_ms, end_ms)` (columns `series_id`,
`labels`, `ts`, `value`, `stale`): it works on every store, while the `samples`
and `metrics` views raise an error on an S3 store. `--json` prints
the raw result payload. The wait is sized from the instance's
poll pacing; `--timeout` overrides it. A query error is printed as the instance
reported it and the command exits 1.

When writing queries:

- `pgai_samples` returns `ts` as a timestamp; the `prom_*` functions return `t` in Unix
  milliseconds (`to_timestamp(t / 1000)`). The time arguments of both are milliseconds and
  take an expression such as `epoch_ms(now() - interval 1 hour)`, not a subquery.
- A series that ended (a dropped index, a closed session) ends with a staleness marker: a
  row with `stale = true` and `value = NaN`. Filter raw samples with `WHERE NOT stale`
  before aggregating: `max()` and `avg()` over a NaN return NaN, and `NaN > 0` is true.
- `queryid` is BIGINT in `query_texts` and text in a series' labels, so a join needs a cast
  (`labels['queryid'] = queryid::varchar`). Wait-event series carry it as `query_id`.
- In the labels, `dbname` is the monitored source (the node) and `datname` the database.
  The collector also supplies `real_dbname`; redundant-index metrics use this database label.
- `information_schema.columns` lists the views and their columns; `metric_dict` lists the
  metrics.
- `objects` is a snapshot of definitions every `collector.objects_interval_s` (600 s by
  default): `valid_from` and `valid_to` are snapshot times, and an object that existed for
  less than that may be missing.
- `logs`, `plans` and `plan_events` are empty unless Postgres logs are collected.

`--local` and the platform path print the result as a text table with the row count under
it; `--json` prints the result as JSON (`columns`, `rows`, `truncated`, ...). There is no
other output format.

Limits, set in pgai-mon's config (defaults shown):

| Limit | Default | What happens |
|---|---|---|
| Query time (`http.timeout_ms`) | 15 s | The query fails with `timeout`. |
| Rows (`http.max_rows`) | 100,000 | The result is cut and marked truncated. |
| Bytes (`http.max_bytes`) | 16 MiB | The result is cut and marked truncated. |

A truncated result has `"truncated": true` in the JSON, and the table output ends with a
`TRUNCATED` line. Through the platform the result is also cut to the job channel's size
budget, which is smaller. Add `LIMIT` or narrow the time range.

pgai-mon refuses:

- anything but one `SELECT` (or `WITH ... SELECT`): no DDL, no writes, no `SET`, no second
  statement (`not_read_only`);
- table functions outside its allowlist, such as `read_csv`, `read_text`, `glob` and `query`
  (`forbidden`). Functions named `prom_*` and `pgai_*`, `range`, `generate_series`, `unnest`,
  `read_parquet` (inside the store only), `parquet_*`, `json_each`, `json_tree` and the
  `duckdb_*` catalog functions are allowed.

With `--local` a refused query is printed as `Query refused (HTTP 403)` with the reason.

#### PromQL to SQL

Query monitoring metrics with the `prom_*` SQL functions.
See the [PromQL-to-SQL reference](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/promql-to-sql.md) for conventions and examples.
`npx pgai promql` was removed with VictoriaMetrics; use `npx pgai mon sql` instead.

### Dashboard inspection (`mon dashboard`)

Fetch a Monitoring v4 dashboard or panel (cached time-series digest + filled DuckDB SQL) from a Console URL or flags:

```bash
npx pgai mon dashboard "https://console.postgres.ai/<org>/monitoring/instances/<uuid>/dashboards/<uid>?from=now-6h&to=now&panel=14"
npx pgai mon dashboard --org acme --project my-db --uid node-overview --panel 14 --var db_name=app --json
```

Flags (`--instance`, `--uid`, `--panel`, `--from`, `--to`, `--var`, `--no-sql`, `--raw`, `--timeout`, `--json`) override URL values (defaults: 6 h window, first dashboard, up to 12 panels, top 8 series). Without `--org`/`--org-id`/`PGAI_ORG`/`PGAI_ORG_ID`, the org alias comes from the URL. Exits 1 if any panel query fails or is unanswered.

### Cliffs & Walls forecasting (`cliffs` group)

Evaluate Postgres 14–19 hard limits (W1–W11) and performance cliffs (C1–C14) via Console monitoring, direct `--db`, or `--fixture`:

```bash
npx pgai@latest cliffs --project prod-main --org acme
npx pgai@latest cliffs inspect W1_total_storage --project prod-main --org acme
npx pgai@latest cliffs simulate --upgrade-to 19 --project prod-main --org acme
```

See the [Cliffs & Walls CLI guide](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/cliffs.md) and [docs](https://postgres.ai/docs/monitoring/cliffs-and-walls) for all flags (`--instance`, `--db`, `--days`, `--since`, `--as-of`, `--platform`, `--all`, `--json`).

### Forge (`forge` group)

Request database experiments for a Console issue, follow them, and download their results. Requires Forge Private Beta access.

```bash
npx pgai forge request --issue <issue-id> --prompt "Compare shared_buffers 4GB and 8GB" --max-usd 10
npx pgai forge runs --issue <issue-id>
npx pgai forge run <run-id>                                    # status, cost, links to the archives
npx pgai forge cancel <run-id>                                 # while it is still queued; organization admins
npx pgai forge artifacts <run-id>                              # list the archived files
npx pgai forge artifacts <run-id> --get flamegraph.svg --out flamegraph.svg
```

- `request` spends money, up to `--max-usd`. If no confirmation arrives, it is not repeated: the error prints the command that retries with the same `--idempotency-key`, which never starts a second run.
- `artifacts` waits up to `--timeout-s` (default 120). If that is not enough, the error prints the command that keeps waiting for the same job (`--job-id`). Binary files need `--out` at a terminal.
- A run can have several archives. `artifacts` reads the one that `forge run` marks as the default and says so on stderr; `--instance <id>` reads another.

### MCP server (`mcp` group)

```bash
npx pgai mcp start                 # Start MCP stdio server exposing tools
```

Cursor configuration example (Settings → MCP):

```json
{
  "mcpServers": {
    "postgresai": {
      "command": "npx",
      "args": ["-y", "pgai", "mcp", "start"],
      "env": {
        "PGAI_API_BASE_URL": "https://postgres.ai/api/general/"
      }
    }
  }
}
```

Every org-scoped tool takes an `org_id` argument. Under a per-organization
token it is optional (the token supplies the org); under a **global token it is
required**, because the server will not assume an organization. Call `orgs_list` to
discover the available ids. Errors of the monitoring tools (`deploy_monitoring`,
the `*_monitoring_instance*` tools, `list_projects`, `billing_status`) come back
as the same JSON as their results: `{ status: "failed", next }`.

Tools exposed (39; arguments and results: [docs/mcp-tools.md](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/mcp-tools.md); `test/mcp-cli-parity.test.ts` keeps this list equal to `tools/list`):
- `orgs_list`: organizations the token can reach (no `org_id`); call first with a global token
- `analyze_explain_plan`: `pgai plan analyze`: offline `pgprism` analysis of EXPLAIN JSON/text
- `joe_add_query`: `pgai joe add-query`: upload query, plan, stats, PG version, and table context
- `joe_explain`: `pgai joe explain`: run Joe `explain`/`plan` enriched with `pgprism` insights
- `joe_result`: `pgai joe result`: fetch Joe command output enriched with `pgprism` insights
- `mon_sql`: one read-only DuckDB query against a Monitoring v4 box
- `mon_dashboard`: a Monitoring v4 dashboard or panel, digested
- `deploy_monitoring`: `pgai mon deploy`: put a database under monitoring (Supabase: by project, no URL)
- `list_monitoring_instances`: `pgai mon instances list`
- `monitoring_instance_status`: `pgai mon instances watch` (`wait_seconds` up to 50), no database credentials
- `delete_monitoring_instance`: `pgai mon instances delete` (destructive; needs `yes: true`)
- `set_monitoring_instance`: `pgai mon instances set --vcpus`
- `list_projects`: `pgai projects`: the `project` values `mon_sql` / `mon_dashboard` take
- `billing_status`: `pgai billing status`
- `forge_runs_list`: `pgai forge runs`: list past and active Forge Private Beta waves
- `forge_run_get`: `pgai forge run`: show one Forge wave and the Console links of its archives
- `forge_run_request`: `pgai forge request`: submit a Forge wave request with a USD spend cap
- `forge_run_cancel`: `pgai forge cancel`: cancel a Forge wave that is still queued (organization admins)
- `forge_artifacts_list`: `pgai forge artifacts`: list archived monitoring artifacts for a Forge run
- `forge_artifact_get`: `pgai forge artifacts --get`: fetch one archived Forge artifact by path
- `list_walls_and_cliffs`: `pgai cliffs` ([cliffs.md](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/cliffs.md))
- `inspect_wall_or_cliff`: `pgai cliffs inspect`
- `simulate_upgrade_cliffs`: `pgai cliffs simulate`
- `query_monitoring`: one read-only monitoring query, SQL or PromQL
- `list_issues`: `pgai issues list` (all statuses unless `status` is given)
- `view_issue`: `pgai issues view`
- `create_issue`: `pgai issues create`
- `update_issue`: `pgai issues update`
- `post_issue_comment`: `pgai issues post-comment`
- `update_issue_comment`: `pgai issues update-comment`
- `upload_file`: `pgai issues files upload`
- `download_file`: `pgai issues files download`
- `list_action_items`: `pgai issues action-items`
- `view_action_item`: `pgai issues view-action-item`
- `create_action_item`: `pgai issues create-action-item` (proposed SQL / configs, never executed)
- `update_action_item`: `pgai issues update-action-item`
- `list_reports`: `pgai reports list` (`kind`: checkup or health)
- `list_report_files`: `pgai reports files`
- `get_report_data`: `pgai reports data`

#### `attachments` parameter (issue/comment tools)

`create_issue`, `update_issue`, `post_issue_comment`, and `update_issue_comment` accept an
optional `attachments: string[]` of local file paths. Each file is uploaded to PostgresAI
storage and the resulting markdown link is appended to the comment body or issue
description (image extensions `.png .jpg .jpeg .gif .webp .svg .bmp .ico` render
inline as `![](url)`; everything else as `[](url)`).

For `post_issue_comment` and `update_issue_comment`, either `content` or `attachments`
must be non-empty (attachments alone are allowed). For `update_issue` with `attachments`
but no `description`, the existing description is fetched first and the new links are
appended to it.

#### Threat model

The MCP server runs in your local user account with your PostgresAI API key and treats the connected agent as **trusted**:

- `upload_file`, issue/comment `attachments`, and `download_file` are confined to the current working directory (plus any directories explicitly listed in `PGAI_MCP_ALLOWED_DIRS`). `download_file` also rejects symlinks and refuses to overwrite existing files unless `overwrite: true`.
- Uploaded files become visible to anyone with access to the issue or comment.

Do not expose this MCP server to an agent processing untrusted text (issue bodies, web pages, third-party docs) without running the agent and server inside a sandbox or restricted container that holds no sensitive files.


### Issues management (`issues` group)

```bash
npx pgai issues list                                       # List OPEN issues (shows: id, title, status, priority, labels, created_at, updated_at, project_id, comment_count; is_hidden only when set)
npx pgai issues list --priority P1,P2 --sort updated --updated-after 2026-11-01T09:00:00Z  # P1/P2 issues updated since a time (no offset = UTC). --priority matches any listed P label; priority shows the most urgent one. Not for watching: a newly published issue keeps its creation time and new comments do not change updated_at; to watch, list without --updated-after and compare updated_at and comment_count per id
npx pgai issues list --status closed                       # Only closed issues (--status all for both)
npx pgai issues list --hidden-only                         # Only hidden issues (PostgresAI staff)
npx pgai issues list --offset 50                           # Next page (50 per page by default, --limit up to 500)
npx pgai issues view <issueId>                             # View issue details and comments
npx pgai issues create --org-id <id> <title>               # Create a new issue
npx pgai issues create --org-id <id> <title> --hidden      # Create a hidden issue (PostgresAI staff)
npx pgai issues update <issueId> [--title ... --status ...]# Update an existing issue
npx pgai issues update <issueId> --hidden|--no-hidden      # Hide / unhide an issue (PostgresAI staff)
npx pgai issues update <issueId> --no-hidden --notify      # Unhide and send the new-issue email + Slack post (first time only)
npx pgai issues post-comment <issueId> <content>           # Post a comment to an issue
npx pgai issues update-comment <commentId> <content>       # Update an existing comment
npx pgai issues files upload <path>                        # Upload a file, print URL + markdown
npx pgai issues files download <url> [-o <path>]           # Download a file
# Common options:
#   --parent <uuid>  Parent comment ID (for replies on post-comment)
#   --debug          Enable debug output
#   --json           Output raw JSON (overrides default YAML)
```

`issues list` and MCP `list_issues` call `POST /rpc/issues_list` (https://gitlab.com/postgres-ai/platform-all/-/merge_requests/1680).
If the server answers 404, they use `GET /issues`.
A `--limit` above 500 asks for 500, below 1 for 1. A negative `--offset` asks for 0.

#### Hidden issues (PostgresAI staff)

Hidden issues are staff-internal. `issues list` and `issues view` mark them
with `is_hidden: true`; the key is omitted entirely otherwise, so ordinary
issues look exactly as they always have. `--hidden-only` lists just the hidden
ones, filtered server-side. `issues create --hidden` creates one, and
`issues update --hidden` / `--no-hidden` hides or unhides an existing issue
(MCP: `is_hidden` on `create_issue` / `update_issue`). The CLI does no staff
check of its own: the platform refuses a visibility change for a non-staff
credential with a plain error, and the CLI prints it and exits non-zero.

Making a hidden issue visible is silent unless you add `--notify` (MCP:
`notify: true`): then the organization gets the new-issue email and Slack post,
as when staff pick "Make visible and notify" in the Console. The platform sends
them only the first time an issue becomes visible, and a plain `--no-hidden`
also uses up that one chance. So the CLI reads the issue first and says what
happened, on stderr (`--json` output also carries `notify`):

- `Notifications requested: the new-issue email and Slack post go out now.`
- `Nothing sent: this issue was visible before (<time>); the email and Slack post go out only the first time.`
- `Nothing sent: the issue is already visible.`

`--notify` needs `--no-hidden`, and a platform without notify support refuses it
with a message (nothing is unhidden).

Staff access is granted per credential, not per person, and a credential that
does not qualify simply sees nothing: `--hidden-only` returns an empty list
and `is_hidden` never appears, with no error, which is indistinguishable from
"there are no hidden issues". The token must be personal, not revoked, not
expired, and (for per-organization tokens rather than global ones)
issued on or after 2026-08-14. Re-issue the token if `--hidden-only` comes
back unexpectedly empty.

#### Attaching files to issues and comments (`--attach`)

`create`, `update`, `post-comment`, and `update-comment` accept a repeatable
`--attach <path>` flag. Each file is uploaded to PostgresAI storage and a
markdown link is appended to the comment body (or issue description). Image
extensions (`.png .jpg .jpeg .gif .webp .svg .bmp .ico`) render inline as
`![](url)`; everything else renders as `[](url)`. Multiple `--attach` flags preserve
order; each link goes on its own line.

```bash
# Attach a screenshot to a new comment
npx pgai issues post-comment <issueId> "Saw this in prod" --attach screenshot.png

# Attach multiple files to a new issue
npx pgai issues create --org-id 4 --title "Slow query" \
  --description "Plan attached" --attach plan.txt --attach flame.svg

# Attach a file to an existing issue without changing the description.
# The current description is fetched and the link is appended to it.
npx pgai issues update <issueId> --attach trace.log
```

#### Output format for issues commands

By default, issues commands print human-friendly YAML when writing to a terminal. For scripting, you can:

- Use `--json` to force JSON output:

```bash
npx pgai issues list --json | jq '.[] | {id, title}'
```

- Rely on auto-detection: when stdout is not a TTY (e.g., piped or redirected), output is JSON automatically:

```bash
npx pgai issues view <issueId> > issue.json
```

#### Grafana management
```bash
npx pgai mon generate-grafana-password      # New Grafana password; a running Grafana gets it at once
npx pgai mon show-grafana-credentials       # Show Grafana credentials
```

### Authentication and API key management
```bash
npx pgai auth                    # Authenticate via browser (OAuth)
npx pgai auth --set-key <key>    # Store API key directly
npx pgai show-key                # Show stored key (masked)
npx pgai remove-key              # Remove stored key
```

### Create an organization

```bash
npx pgai auth login                                   # choose "All my organizations (global token)"
npx pgai orgs create --name "My team" --alias my-team --json
```

- Choose the name explicitly. An agent should ask the user to approve its proposed name first.
- At login, choose "All my organizations (global token)". A token for one organization cannot create organizations.
- This works before you belong to any organization. The consent page then offers only the global token.
- Alternatively, create a global token at https://console.postgres.ai/profile/global-tokens, then run `npx pgai auth --set-key <token>` or set `PGAI_API_KEY`.
- Organization and instance tokens cannot create organizations. The CLI refuses them before sending anything.
- The alias is normalized like the Console does it: lowercase, and spaces and reserved characters become `-`. Omit `--alias` to derive it from the name. It must be ASCII because `--org` sends it as a header.
- You become the owner and an Admin member. No organization selection is sent, and your saved configuration does not change. Use the returned alias with `--org` afterwards.
- Requires the Platform change https://gitlab.com/postgres-ai/platform-all/-/merge_requests/1157 to be deployed.

### Check for a payment method on file

```bash
npx pgai billing status --org my-team          # Payment method on file for my-team.
npx pgai billing status --org my-team --json   # {"org", "has_payment_method", "billing_url"}
```

- Exit 0: a payment method is on file. Exit 3: none; add one at `billing_url`. Exit 1: an error, or it could not be checked just now.
- It is the check `npx pgai mon deploy` and `npx pgai dblab deploy` make before they create anything. Any member of the organization can run it.
- Read-only and safe to repeat, so a script or an agent can wait for the card while you add it. It checks no promo code: a coupon is checked only by the deploy.

## Configuration

The CLI stores configuration in `~/.config/postgresai/config.json` including:
- API key
- Base URL
- Organization ID

### Configuration priority

API key resolution order:
1. Command line option (`--api-key`)
2. Environment variable (`PGAI_API_KEY`)
3. User config file (`~/.config/postgresai/config.json`)
4. Legacy project config (`.pgwatch-config`)

Base URL resolution order:
- API base URL (`apiBaseUrl`):
  1. Command line option (`--api-base-url`)
  2. Environment variable (`PGAI_API_BASE_URL`)
  3. User config file `baseUrl` (`~/.config/postgresai/config.json`)
  4. Default: `https://postgres.ai/api/general/`
- UI base URL (`uiBaseUrl`):
  1. Command line option (`--ui-base-url`)
  2. Environment variable (`PGAI_UI_BASE_URL`)
  3. Default: `https://console.postgres.ai`

Normalization:
- A single trailing `/` is removed to ensure consistent path joining.

### Environment variables

- `PGAI_API_KEY` - API key for PostgresAI services
- `PGAI_ORG` - organization alias for org-specific commands (equivalent to `--org`; required with a global token)
- `PGAI_ORG_ID` - organization id for org-specific commands (equivalent to `--org-id`)
- `PGAI_API_BASE_URL` - API endpoint for backend RPC (default: `https://postgres.ai/api/general/`)
- `PGAI_UI_BASE_URL` - UI endpoint for browser routes (default: `https://console.postgres.ai`)

A flag beats the matching environment variable. Setting both `PGAI_ORG` and
`PGAI_ORG_ID` (or passing both flags) is an error rather than a silent
precedence win.

### Per-command options

Place these flags **after** the subcommand (`npx pgai projects --org acme`), since
they are registered on each org-scoped command (`npx pgai --org acme projects`
is an error):

- `--org <alias>` - organization alias; overrides `PGAI_ORG`
- `--org-id <id>` - organization id; overrides `PGAI_ORG_ID`

### CLI options

- `--api-base-url <url>` - overrides `PGAI_API_BASE_URL`
- `--ui-base-url <url>` - overrides `PGAI_UI_BASE_URL`

### Examples

```bash
# Staging/dev via env (or pass --api-base-url / --ui-base-url to override)
export PGAI_API_BASE_URL=https://v2.postgres.ai/api/general/
export PGAI_UI_BASE_URL=https://console-dev.postgres.ai
npx pgai auth --debug
```

## Embedding checkup

Embed Express checkup via JSON output and versioned report schemas; see [Embedding PostgresAI checkup](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/embedding-checkup.md).

## Development

### Publishing to the official MCP Registry

Root `server.json` keeps `0.0.0-dev.0` placeholders (npm CI derives the version from the Git tag). After publishing an npm release with `mcpName`, set both versions in `server.json` to `X.Y.Z`, verify `npm view postgresai@X.Y.Z mcpName` returns `io.github.postgres-ai/postgresai`, run `mcp-publisher validate`, `mcp-publisher login github --token "$GITHUB_TOKEN"` (GitHub Owner PAT with `read:org` or Organization Members read-only), and `mcp-publisher publish`, then revert the version edits in `server.json`. See the [MCP Registry quickstart](https://modelcontextprotocol.io/registry/quickstart) and [authentication guide](https://modelcontextprotocol.io/registry/authentication).

### Testing

Tests run with [Bun](https://bun.sh/) (`bunfig.toml`): `bun run test` (with coverage in `coverage/`), `bun run test:fast`, or `bun run test:coverage`.

## Requirements

- Node.js 18 or higher
- Docker and Docker Compose for self-hosted monitoring; not required for CLI help
  or connecting an MCP client to the PostgresAI API.

## Learn more

- Documentation: https://postgres.ai/docs
- Issues: https://gitlab.com/postgres-ai/postgresai/-/issues
