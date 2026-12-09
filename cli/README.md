# PostgresAI CLI

Supported database versions: **PostgreSQL 14–19**.

AI-native PostgreSQL observability: monitoring, wait-event/ASH analysis, daily
checkups, and an MCP server for humans and AI agents.

## Agent skills

Run `npx pgai skills` to install the bundled PostgresAI skills offline, without login (6 defaults: `postgresai` + 5 core PG 17-19 skills; add `--include-hacking`, `--all`, or `--skill <names>` for `postgres-hacking` or specific skills).
Global install is the default; installed agents auto-detect (fallback: Claude + universal). Use `--project` or `-a claude,agy,codex,cursor,opencode,universal` (`all` selects all; repeatable, case-insensitive).
OpenCode uses `~/.config/opencode/skills` globally and `.agents/skills` in projects (symlinked OpenCode config dirs skipped on auto-detect). Shared project paths write once; `skills list` checks status, `skills remove` (or `skills --uninstall`) deletes managed files.
Use `--dry-run --json` to inspect exact paths without writing. Links to another selected managed target inside the same scope are reported as `linked` and left untouched (including on remove). Other symlinked targets are refused;
healthy targets continue, with a nonzero exit if any install/removal target fails. `list` shows symlinks without failing.
Install updates unmodified older bundled files (pruning stale dropped ones) and preserves user-modified files unless `--force` is passed; remove preserves modified and unrelated files.
Aliases: `add` (install), `ls` (list), `rm` / `uninstall` / `--uninstall` (remove). Bare `~/.gemini` alone does not imply Antigravity.

## Use with AI agents

Start at [PostgresAI Console](https://console.postgres.ai/addorg): create or select
an organization, then choose **Set up with your AI agent**. Follow the generated
prompt to connect your PostgreSQL database and set up monitoring. For a billed monitoring box,
confirm the subscription price and provide a payment method before deployment.

Give Claude Code, Codex, Cursor, OpenCode, or Google Antigravity the
[PostgresAI SKILL.md](https://gitlab.com/postgres-ai/postgresai/-/blob/main/skills/postgresai/SKILL.md)
and the [agent documentation index](https://postgres.ai/llms.txt).
The skill guides monitoring setup and diagnosis using wait events, Active Session
History (ASH), daily checkups, and prioritized Issues with recommendations.

Install the bundled skills with `npx pgai skills` (see [Agent skills](#agent-skills)).

### MCP setup

No global npm installation is required. Each client launches `npx -y pgai mcp start`, not a resolved executable inside npm's temporary cache. Node.js 18+ and `npx` must be available in the client's PATH.

- Claude Code: `npx pgai mcp install claude-code` (alias: `claude`)
- Antigravity: `npx pgai mcp install antigravity` (alias: `agy`)
- Codex: `npx pgai mcp install codex`
- Cursor: `npx pgai mcp install cursor`
- OpenCode: `npx pgai mcp install opencode`

Run `npx pgai mcp install` for the interactive menu. Claude Code and Codex must have their own CLI installed; registration uses `claude mcp add -s user postgresai -- npx -y pgai mcp start` and `codex mcp add postgresai -- npx -y pgai mcp start` respectively.
Antigravity writes `~/.gemini/config/mcp_config.json`, Cursor writes `~/.cursor/mcp.json`, and OpenCode writes `~/.config/opencode/opencode.json`. Existing unrelated keys and servers are preserved; malformed configs and symlinked config files or ancestors beneath the resolved home directory are refused without overwriting them. Restart your client after installation.

Manual stdio configuration: command `npx`, arguments `["-y", "pgai", "mcp", "start"]`.

Use `npx pgai auth login` to sign in. For organization-scoped tools, supply
`org_id` when using a global token; a per-organization token supplies its own
organization. Discover organizations with `npx pgai orgs`.

See the [getting-started guide](https://postgres.ai/docs/monitoring/getting-started)
and [PostgresAI monitoring](https://postgres.ai/products/monitoring).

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

It signs you in if needed, creates the `postgres_ai_mon` role (with an admin URL; otherwise it
prints the SQL), provisions monitoring in PostgresAI Cloud, waits, and prints two links: the project's Database health in the console
(`<console>/<org>/projects/<project>/health-preview`, the next step) and Grafana, which signs you in
with your PostgresAI account (`https://<box>/login/generic_oauth?redirectTo=%2F`). Safe to re-run; a `--clickhouse-key` given on a
re-run is checked, and a rejected one is `action_required`. For ClickHouse Managed Postgres add `--clickhouse-key <key-id>:<key-secret>`
(a Basic Service API Reader key) for CPU, memory and disk. `--self-hosted` runs the stack on this
machine instead. When stdout is not a terminal the result is JSON with `status`, `health_url`,
`dashboard_url` and `next`. Then: `npx pgai mon instances list`, `npx pgai mon instances watch <id-or-name>`, `npx pgai mon instances delete <id-or-name>`,
and `npx pgai mon instances set <id-or-name> --vcpus <n>` to add or change the database server's vCPUs later (an org admin; AAS starts within a minute).

To use a direct PostgreSQL connection, explicitly select `--provider generic`:

```bash
npx pgai mon deploy "$DATABASE_URL" --provider generic --org <alias> --json --no-wait
```

This is the existing `--provider self-managed` path under a clearer name; both spellings work,
and the result's `provider` remains `self-managed` for compatibility. It works with any reachable
PostgreSQL endpoint where the supplied user can create the monitoring role and grant privileges.
Use a direct endpoint, not a pooler.

The endpoint must be reachable from this machine, which prepares the database. The monitoring
box connects from its own static IP. When PostgresAI can't reach the database the way an IP
allowlist refuses (a timeout, a refused connection, no `pg_hba.conf` entry), deploy reserves the
box's IP before the box exists and stops at it: at a terminal it shows the IP and waits (Enter
continues, `s` stops); elsewhere it exits 3 with `"step":"allow_ip"` and `ip`, `cidr`, `host`,
`port`, `reserved_until`. Allow the IP on the database, then run `npx pgai mon deploy <url> --yes
--ip-allowed` to create the box with it. `--ip-first` asks for the IP first even when PostgresAI
can reach the database. A re-run never reserves a second IP; the IP is held 7 days and stays the
box's for its life. If the box still can't connect, it waits for up to 90 minutes, then is removed
and its IP kept: allow it, and run with `--ip-allowed` again. Any database can also use self-hosted
monitoring (`--self-hosted`).

An Amazon RDS that is not publicly accessible is monitored over AWS PrivateLink: nothing becomes public and no port is
opened. Run the deploy anywhere: where the database is reachable (in its VPC) it runs the setup SQL itself and checks it
before the box exists; where it is not, it prints the SQL to run as the master user on a machine that reaches the
database, and the box checks it over PrivateLink:

```bash
npx pgai mon deploy 'postgresql://postgres:<password>@<instance>.<id>.<region>.rds.amazonaws.com:5432/app'
```

It reads the instance with the aws CLI when it can (read-only: `sts get-caller-identity`, `rds describe-db-instances`,
`cloudformation describe-stacks`, `ec2 describe-instance-types`; the profile it uses is printed, `--aws-profile`
picks one, `--no-aws` skips AWS), else asks public DNS whether the RDS is public (inside the VPC, AWS resolves even a
public RDS to a private address). Then: the price; a CloudFormation link that creates the stack in your AWS account,
filled in with what AWS said (`--terraform` writes the same as a Terraform module); the `postgres_ai_mon` role; the box
on AWS in the RDS's region; and its check of the database over PrivateLink. At a terminal it waits up to 30 minutes for
the stack, under any name: it is found by its `RdsInstanceIdentifier` (with several for the RDS, you pick one; scripts get
them listed in `stacks`). `[o]` opens the link where a browser can open. Without AWS, the link leaves the VPC, subnets and
security group to choose in the form (listed above it), and deploy asks for the stack's `VpceServiceName`. Scripts and agents get
exit 3 with `"step":"privatelink_stack"` and `cfn_url`: create the stack, then re-run (with `--vpce-service <name>`
when AWS is not read here). When the URL's user can't create the role, the SQL comes back (`"step":"prepare_db"` with
`sql`, `nonce`, `monitoring_password`): run it as the master user in that database, then re-run with
`PGAI_MON_PASSWORD` and `PGAI_MON_NONCE` set to those. `--host-stats` adds host CPU, memory, disk and IOPS through a
read-only role the stack creates. `--privatelink` / `--no-privatelink` decide public or private instead. Aurora and RDS
Proxy endpoints are not supported over PrivateLink. A publicly accessible RDS is monitored directly.

Supabase hostnames go to the Supabase consent flow (`npx pgai mon deploy` for Supabase).

A Supabase project needs no URL at all: `npx pgai mon deploy --provider supabase` connects the Supabase organization
if needed and lists its projects. At a terminal you pick one; agents and scripts pass
`--supabase-project <name or project ID>`. Without either, with `--yes`, or not at a terminal, it stops (exit 3) with the list
in the JSON result (`projects`, each with `selectable` and `reason`). The vCPUs come from the project's compute size.

`generic` does not configure AWS PrivateLink (`rds` does, for a private RDS), open a firewall, or remove TLS, permission, or
payment checks. A private endpoint needs a network path, or monitoring hosted in that network
(`--self-hosted`).

`npx pgai mon deploy` and `npx pgai dblab deploy` share their options and results: the database URL as the
argument (or `--db-url`), `--name` (default: from the database), `--cloud` and `--location` (where the box
runs; see the table), `--wait <minutes>` / `--no-wait`, `--yes` (never prompt), `--json`, the
`status` words and exit codes below, and `instances list | watch | delete`, which take an id or a name
(a name two instances have is refused, with their ids). `watch` is also `status`.

With JSON output (`--json`, or stdout not a terminal) stderr is the progress stream: one JSON
object a line, each with `event`. Besides the steps, any other text is
`{"event":"log","level":"error"|"warn"|"info"|"debug","message":...}`: an error (also a missing
argument or a bad option; an unknown option is named without its value), a warning (`warn`: a line
with `Warning:`, also after a `[F001] ` prefix), the `--debug` request log (`debug`), and with
`--self-hosted` each line of `mon local-install`
(`"source":"mon local-install"`; `info` from its stdout, `error` from its stderr; the logins it
prints at its end are masked: `npx pgai mon show-grafana-credentials` shows them).

`npx pgai init` is the same for a person at a terminal: it signs in, asks for the database URL (and,
for ClickHouse, the API key; neither is shown as typed), then runs `npx pgai mon deploy`. Without a
terminal, or with `--json`, it only points to `npx pgai mon deploy`.

| Option | |
|---|---|
| `--provider <provider>` | `generic` (direct PostgreSQL; `self-managed` remains an alias), `clickhouse`, `rds` or `supabase`; default: detected from the host |
| `--clickhouse-key <key-id>:<key-secret>` | ClickHouse Cloud API key, for CPU, memory and disk |
| `--self-hosted` | run the stack on this machine (`mon local-install`) instead of PostgresAI Cloud |
| `--reset-password` | the monitoring role exists and its password is lost: set a new one (see below) |
| `--monitoring-user <name>` | the monitoring role to create or use (default `postgres_ai_mon`; at most 63 bytes; MCP: `monitoring_user`). A custom role always carries its own password: PostgresAI keeps only `postgres_ai_mon`'s, so creating or resetting a custom role needs `PGAI_MON_PASSWORD` (an agent passes the role's URL). A name with `'`, `$`, `%`, backslash or a control character is refused, and so is a role that is a superuser or has `CREATEDB`, `CREATEROLE`, `REPLICATION` or `BYPASSRLS`, is a member of a role other than `pg_monitor`, `pg_read_all_stats`, `pg_read_all_settings` and `pg_stat_scan_tables` (directly or through other roles, also through `pg_monitor` itself), owns objects, has grants in another database of the server, or has grants in the database beyond `CONNECT`, `USAGE` on schemas other than `pg_toast`, `SELECT` outside `pg_catalog` and `pg_toast`, and the grants pgai makes, or holds any grant `WITH GRANT OPTION` or a membership `WITH ADMIN OPTION`. So a custom role used for databases on one server is refused for the second one. `SELECT` on application tables and views is allowed, including a view over `pg_authid`: what a role may read through views is the owner's choice. Refused for a private RDS over AWS PrivateLink (the box uses `postgres_ai_mon`) and for Supabase, where PostgresAI creates `postgres_ai_mon` through the Supabase Management API |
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
| `PGAI_MON_NONCE` | RDS over PrivateLink: with `PGAI_MON_PASSWORD`, the printed SQL (`"step":"prepare_db"`) ran: deploy goes on with its password and nonce, without a new SQL |
| `PGAI_MON_PASSWORD` | the password of `postgres_ai_mon`. For a new role it is set; for an existing role it is checked by logging in, and never changed. Without it a new role gets a generated password. Not needed for another database on a server PostgresAI already monitors for the organization, with `sslmode=require` or `verify-*` in the URL (see below) |
| `PGPASSWORD` | the password for a URL without one. With a `postgres_ai_mon` URL it is the password the monitoring box gets, once the server has checked it |
| `PGSSLMODE` | the `sslmode` for a URL without one (`sslmode` in the URL wins, as in libpq) |
| `CLICKHOUSE_KEY_ID` + `CLICKHOUSE_KEY_SECRET` | instead of `--clickhouse-key`; read for ClickHouse hosts only |

The monitoring role (`postgres_ai_mon`, or `--monitoring-user`) is one role for the whole server, so
`mon deploy` never changes the password of an existing one. If the role exists and you do not have its password (a deployment after
`npx pgai mon instances delete`, say), `npx pgai mon deploy <admin-url> --reset-password` sets a new one
(`PGAI_MON_PASSWORD`, else generated). It is refused while another database on the same server (the same host name, in this
organization) is monitored with the role, while a box's server is not known (it was created before
the platform kept it, under a name that does not say it), with `--self-hosted`, and for a database
already monitored. After the price is accepted, the run takes the platform's lock on the server (its host
name and port, in this organization) until the box is requested. A second `--reset-password` for
the same server exits 3 meanwhile. A run that stopped, or whose box request got no answer, frees the
server 15 minutes after it took the lock. A platform without the lock answers "set
`PGAI_MON_PASSWORD`" instead. Anything else that logs in as the role (another organization,
another host name for the same server, a deploy without `--reset-password` running at the same
time) needs the new password.

Another database on a server PostgresAI already monitors for the organization needs neither: with
`sslmode=require` or `verify-*` in the URL, the role keeps its password, the box's URL carries
none, and PostgresAI fills in the one it kept from the first `mon deploy` (only over TLS, each query
parameter once, and only while a box on that server is not deleted, being deleted, or failed to
delete). On a server without TLS the kept password cannot be
used: set `PGAI_MON_PASSWORD`, or turn TLS on; if nobody has the password, delete the server's
other instances, then `--reset-password` with `PGAI_MON_PASSWORD` set to a new one, and deploy
them again with it (`mon deploy` names them).

When preparing an existing role with a supplied password (an admin URL with `PGAI_MON_PASSWORD`,
or the role's own URL), `mon deploy` also tries a random password as `postgres_ai_mon` to learn
whether the server checks passwords for this host. Successful PostgresAI Cloud preparation makes
two attempts: one in the check before the price, and one in preparation. Stopping after the check
(for example, without accepting the price) makes one. Successful `--self-hosted` preparation
makes one. Creating or resetting the role with an admin URL, using the platform's stored password,
or returning an existing box's status makes no random-password attempts. A rejected supplied
password stops before the random-password probe; that rejection is itself a failed login.
On a server that checks passwords, each random-password attempt adds one
`password authentication failed for user "postgres_ai_mon"` line to the server log and counts
toward failed-login policies (credcheck, fail2ban). On a server that does not (`trust`), `next`
says that the password was not checked; a password from `PGPASSWORD` is then not used: put it
in the URL.

A role that is not a superuser creates `postgres_ai_mon` only if it can run the whole
preparation: `CREATEROLE`, `CREATE` on the database, `pg_stat_statements` already installed, and
on PostgreSQL 16+ `ADMIN OPTION` on `pg_monitor` and `pg_read_all_stats`. Otherwise the SQL is
printed and nothing is created.

The host and the port are the ones in the URL: `host` or `port` in the query string is refused.
Of the query string, the monitoring box gets `sslmode` and `application_name`; `channel_binding`
is removed using the [collector rule](https://gitlab.com/postgres-ai/postgresai/-/blob/main/cli/docs/prepare-db.md#clickhouse-managed-postgres), before a price is quoted or anything is changed.
Certificate files (`sslrootcert`, `sslcert`, `sslkey`) are used for the connections from this
machine only; with `sslmode=verify-ca` or `verify-full` and a private CA in `sslrootcert`, `next`
says that the box has no copy of that CA.

A run that fails does not leave such a role behind. The ClickHouse key and the service state are
checked before the database is touched. If the platform refuses the launch, or a later step of the
preparation fails, a role that this run created with a generated password is dropped again, so the
same command can be run again. (After a platform error that is not a refusal, such as a 5xx or a
timeout, the role stays: a monitoring box may be starting with it.)

An admin URL without a database connects to `PGDATABASE`, or else to the database named like the
user; the name of the connected database (`<host>[:<port>]/<database>`) uses that database.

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
- Prompt you to select an organization — or **All my organizations**, which mints a *global token*
- Automatically save your API key to `~/.config/postgresai/config.json`

#### Token kinds

|  | Per-organization token | Global token (`pai_global_…`) |
|---|---|---|
| Reaches | one organization | every organization you belong to |
| Org selection | implied by the token | **named on every org-specific command** |
| Lifetime | 1 year by default¹ | **at most** 1 year² |

¹ The Console pre-fills one year from today and accepts a later date; the
platform enforces no maximum on per-organization tokens.

² A hard cap: the platform refuses a global token expiring more than a year
out ("A global token may not be valid for more than 1 year"). Both limits are
the platform's, not the CLI's — see
[platform-all#629](https://gitlab.com/postgres-ai/platform-all/-/issues/629) /
[!709](https://gitlab.com/postgres-ai/platform-all/-/merge_requests/709).

A global token is bound to *you*, not to an organization, so working across
several companies no longer means re-running the browser login each time you
switch. The trade-off is that it cannot guess which organization a command
means, so it makes you say:

```bash
npx pgai issues list --org acme          # by alias
npx pgai reports list --org-id 5225      # by numeric id — same on every org-scoped command
PGAI_ORG=acme npx pgai checkup ...       # for scripts and agents

npx pgai orgs                            # which organizations can this token reach?
npx pgai orgs create --name "My team" --alias my-team --json  # global user token required
```

`--org` always means an alias and `--org-id` always means a numeric id.
Organization aliases have no format restriction, so an all-digit alias is
legal — one flag accepting both forms would have to guess, and guessing wrong
writes into the wrong organization.

Nothing is stored: there is no "current organization" to get out of sync, and
no shared state for parallel agents to race. Per-organization tokens are
unaffected and need no flag.

The MCP server follows the same rule — under a global token, `org_id` becomes a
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

`local-install` writes `.env` in the monitoring directory. It preserves existing `REPLICATOR_PASSWORD`, `PGAI_MON_TOKEN` (the bearer token pgai-mon requires) and `PGAI_MON_READ_TOKEN` (the read-only token Grafana, the reporter and instance-jobs send) or generates new random ones when missing, and drops the old stack's `VM_AUTH_*` and `VM_*_AUTH_KEY` keys, which nothing reads any more (`mon update` leaves them in place). The replication password is used by the demo PostgreSQL standby replication user. If you run `docker compose` directly or maintain `.env` yourself, run `npx pgai mon update-config` once to add `PGAI_MON_TOKEN`.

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

`mon clean` removes this project's containers, volumes and unused networks. Use
`--keep-volumes` to keep its data. Of images, only dangling ones are removed. With either default
project name (`monitoring` or `postgres_ai_configs`), it also removes listed historical
volumes from both names. With a custom `COMPOSE_PROJECT_NAME`, it keeps all those
historical volumes and prints a `docker volume rm` command for deliberate removal.
Use a custom project name and different `GRAFANA_PORT` / `PGAI_MON_PORT` values in `.env`
when running beside another install.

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

Evaluate version-aware PostgreSQL 14–19 hard limits (**Walls W1–W11**) and non-linear **Performance Cliffs (C1–C14)** from Console monitoring (v4 DuckDB SQL or legacy v3 VictoriaMetrics), directly against a PostgreSQL connection (`--db`), or from built-in deterministic v4 fixtures (`--fixture`):

```bash
# Console monitoring mode (add --org <alias> when using a global token)
npx pgai@latest cliffs --project prod-main --org acme --days 30
npx pgai@latest cliffs --instance <uuid> --org acme --all
npx pgai@latest cliffs --project prod-main --org acme --since 2026-11-15 --json

# Inspect one wall or cliff in detail (precursors, Buy Runway, PG version behavior, remediation)
npx pgai@latest cliffs inspect W1_total_storage --project prod-main --org acme

# Simulate how upgrading to PostgreSQL 18 or 19 eliminates or improves active limits
npx pgai@latest cliffs simulate --upgrade-to 19 --project prod-main --org acme

# Zero-setup direct PostgreSQL mode (read-only; no Console API key or --org needed)
npx pgai@latest cliffs --db "postgresql://postgres_ai_mon:pass@host:5432/mydb" --all
npx pgai@latest cliffs inspect C1_lockmanager_fastpath --db "postgresql://..."
npx pgai@latest cliffs simulate --upgrade-to 19 --db "postgresql://..."

# Built-in v4 monitoring fixture datasets (offline)
npx pgai@latest cliffs --list-fixtures
npx pgai@latest cliffs --fixture rds-pg17-pressure
```

Flags: `--project <id|alias>`, `--instance <uuid>`, `--org <alias>` / `--org-id <id>`, `--db <url>`, `--fixture <name>`, `--list-fixtures`, `--days <n>` (default `30`), `--since <YYYY-MM-DD>`, `--platform <aws_rds|aws_aurora|gcp_cloudsql|supabase|azure_flex|self_hosted>` (auto-detected when omitted), `--storage-limit-gib <n>`, `--all`, `--json`. Direct `--db` mode uses `SET LOCAL statement_timeout` inside `BEGIN READ ONLY` transactions so it works safely behind PgBouncer, Supabase Pooler, and RDS Proxy.

See the [Cliffs and Walls documentation](https://postgres.ai/docs/monitoring/cliffs-and-walls) for the full W1–W11 / C1–C14 catalogs and forecasting model.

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
required** — the server will not assume an organization. Call `orgs_list` (or
run `npx pgai orgs`) to discover the available ids.

Tools exposed:
- `orgs_list`: list accessible organizations (args: `{ debug? }`; no `org_id`). Returns `{ org_id, alias, name, is_active }[]`, or `[]` if none. Use first with a global token.
- `mon_sql`: query the Monitoring v4 telemetry store with one read-only DuckDB SQL statement (args: `{ query, project?, instance_id?, org_id?, limit?, timeout_seconds? }`). Pass exactly one `project` (ID, alias, or name) or `instance_id`; the MCP server does not infer a monitoring box from its working directory. Returns lossless JSON (`columns`, `rows`, `truncated`, and optional row count/timing). `limit` caps returned rows and sets `truncated`; use SQL `LIMIT` or aggregation to reduce remote work within the 1 MB result budget. The default wait matches `npx pgai mon sql` poll pacing, with an 11-minute fallback (explicit `timeout_seconds`: 1–1800); configure the MCP client's request timeout accordingly. A client timeout does not cancel an already queued query; retrying queues another read-only job. An `unknown_kind` error points to a v3 VictoriaMetrics box that needs upgrading to v4.
- `mon_dashboard`: inspect a Monitoring v4 dashboard or panel by Console URL or flags (args: `{ url?, project?, instance_id?, org_id?, uid?, panel?, from?, to?, vars?, include_sql?, raw?, format?, timeout_seconds? }`). Returns a compact Markdown digest (or JSON with `format: "json"`) with p50, peak, server-filled DuckDB SQL for `mon_sql` follow-ups, plus a downsampled timeline and sibling panel IDs for single-panel views. Exception to the `org_id` rule above: when `url` is given without `org_id`, the organization alias is inferred from the URL; explicit `org_id` overrides it.
- `list_walls_and_cliffs`: evaluate all 11 PostgreSQL Walls (W1–W11) and 14 Performance Cliffs (C1–C14) for a monitored cluster (args: `{ org_id?, project?, instance_id?, history_days?, platform?, include_safe?, include_cone_points? }`).
- `inspect_wall_or_cliff`: inspect one Wall or Performance Cliff by ID (e.g., `W1_total_storage`, `C1_lockmanager_fastpath`) with forecast cone, precursors, Buy Runway math, PG version behavior, and remediation steps (args: `{ item_id, org_id?, project?, instance_id?, history_days?, platform? }`).
- `simulate_upgrade_cliffs`: simulate which Walls are eliminated and which Cliffs improve when upgrading to a target PostgreSQL major version (`18` or `19`) (args: `{ target_pg_version, org_id?, project?, instance_id? }`).
- `query_monitoring`: run one read-only monitoring query with automatic v4 DuckDB SQL vs legacy v3 PromQL dialect detection (args: `{ query, org_id?, project?, instance_id?, dialect?, at?, start?, end?, step_s? }`).
- `list_issues`: returns the same JSON as `npx pgai issues list` (args: `{ org_id, status?, hidden_only?, limit?, offset?, debug? }`; 50 issues by default, at most 500), plus a second text block with the total and how to get the next page (`Showing 1–50 of 120 open issues. Use offset=50 for the next page, or limit=120 for all.`). Unlike the CLI, omitting `status` returns open and closed issues; pass `status: "open"` to match the CLI default.
- `view_issue`: view a single issue with its comments (args: `{ issue_id, org_id, debug? }`).
- `create_issue`: create a new issue (args: `{ title, description?, org_id, project_id?, labels?, attachments?, is_hidden?, debug? }`).
- `update_issue`: update title/description/status/labels/is_hidden (args: `{ issue_id, org_id, title?, description?, status?, labels?, attachments?, is_hidden?, notify?, debug? }`). `notify: true` with `is_hidden: false` asks for the new-issue email and Slack post (see `--notify` below); a second text item says whether they were requested.
- `post_issue_comment`: post a comment (args: `{ issue_id, org_id, content?, parent_comment_id?, attachments?, debug? }`).
- `update_issue_comment`: update an existing comment (args: `{ comment_id, org_id, content?, attachments?, debug? }`).
- `upload_file`: upload a local file and return the storage URL plus a ready-to-paste markdown link (args: `{ path, org_id, debug? }`).
- `download_file`: download a file from storage (args: `{ url, org_id, output_path?, debug? }`).
- `deploy_monitoring`: `npx pgai mon deploy` as a tool (args: `{ database_url, org_id, provider?, clickhouse_key?, yes?, coupon?, monitoring_user?, debug? }`). Returns the same JSON (`status`: `ready`, `in_progress`, `deleting`, `deleted`, `inactive`, `action_required` or `failed`; `health_url`; `dashboard_url`; `next`). For a billed box, the tool first returns the price with `action_required`; an explicit call with `yes: true` accepts it. `coupon` supplies a promotion code. It does not wait for the monitoring box: call it again to see the status. Supabase needs no password (PostgresAI prepares the database through the Supabase Management API): the first time, the result is `action_required` with a consent link in `next`; the user opens and approves it, then the tool is called again. Elsewhere `database_url` must carry its password, and only the query parameters `sslmode`, `channel_binding`, `application_name` (and `password`); `PGAI_MON_PASSWORD`, `PGPASSWORD` and `CLICKHOUSE_KEY_ID` + `CLICKHOUSE_KEY_SECRET` of the server process are not used, a TLS failure is not retried in plaintext, and `--self-hosted` is CLI-only. For another database on a server PostgresAI already monitors for the organization, an admin `database_url` with `sslmode=require` (or `verify-*`) is enough: PostgresAI fills in the password of `postgres_ai_mon` it keeps.

#### `attachments` parameter (issue/comment tools)

`create_issue`, `update_issue`, `post_issue_comment`, and `update_issue_comment` accept an
optional `attachments: string[]` of local file paths. Each file is uploaded to PostgresAI
storage and the resulting markdown link is appended to the comment body or issue
description (image extensions — `.png .jpg .jpeg .gif .webp .svg .bmp .ico` — render
inline as `![](url)`; everything else as `[](url)`).

For `post_issue_comment` and `update_issue_comment`, either `content` or `attachments`
must be non-empty (attachments alone are allowed). For `update_issue` with `attachments`
but no `description`, the existing description is fetched first and the new links are
appended to it.

#### Threat model

The MCP server runs in your local user account with your PostgresAI API key. It
treats the connected MCP client (the LLM agent) as **trusted** — the same way the
CLI treats you when you type a command. In particular:

- `upload_file` and the `attachments: string[]` parameter on the issue/comment tools
  read **any local file the CLI process can read**, including secrets like
  `~/.ssh/id_rsa`, `~/.aws/credentials`, or `~/.config/postgresai/config.json` (which
  contains your own API key). The file's bytes are uploaded to PostgresAI storage
  and the resulting URL becomes visible to anyone with read access to the issue or
  comment it ends up in.
- `download_file` writes to **any path the CLI process can write to** when
  `output_path` is supplied (`~/.ssh/authorized_keys`, `~/.bashrc`, etc. are all
  fair game). When `output_path` is omitted, downloads are restricted to the
  current working directory.

This is fine when the agent and the upstream context the agent is reading are
trusted. It is **not** safe to run this MCP server against an agent that is
processing untrusted text (issue bodies, comments, web pages, third-party docs)
without additional sandboxing — a prompt-injection in any input the agent reads
could be used to exfiltrate local secrets or write arbitrary files. If you need
to expose this MCP server to such an agent, run the agent (and this server) in a
container or restricted user account that doesn't have access to anything
sensitive.


### Issues management (`issues` group)

```bash
npx pgai issues list                                       # List OPEN issues (shows: id, title, status, created_at; is_hidden only when set)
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
does not qualify simply sees nothing — `--hidden-only` returns an empty list
and `is_hidden` never appears, with no error, which is indistinguishable from
"there are no hidden issues". The token must be personal, not revoked, not
expired, and — if it is a per-organization token rather than a global one —
issued on or after 2026-08-14. Re-issue the token if `--hidden-only` comes
back unexpectedly empty.

#### Attaching files to issues and comments (`--attach`)

`create`, `update`, `post-comment`, and `update-comment` accept a repeatable
`--attach <path>` flag. Each file is uploaded to PostgresAI storage and a
markdown link is appended to the comment body (or issue description). Image
extensions — `.png .jpg .jpeg .gif .webp .svg .bmp .ico` — render inline as
`![](url)`; everything else as `[](url)`. Multiple `--attach` flags preserve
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

Placed **after** the subcommand (`npx pgai projects --org acme`), not before it —
they are registered on each org-scoped command, so `npx pgai --org acme projects`
is an error.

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
