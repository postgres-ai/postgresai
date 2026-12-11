# prepare-db (create monitoring user in Postgres)

This command creates (or updates) the `postgres_ai_mon` user, creates the required view(s), and grants the permissions described in the root `README.md` (it is idempotent). Where supported, it also enables observability extensions described there.

Run without installing (positional connection string):

```bash
npx postgresai prepare-db postgresql://admin@host:5432/dbname
```

It also accepts libpq "conninfo" syntax:

```bash
npx postgresai prepare-db "dbname=dbname host=host user=admin"
```

And psql-like options:

```bash
npx postgresai prepare-db -h host -p 5432 -U admin -d dbname
```

Password input options (in priority order):
- `--password <password>`
- `PGAI_MON_PASSWORD` environment variable
- if not provided: a new role gets a strong generated password; an existing role keeps its password (re-running `prepare-db` is safe). To set a new password on an existing role, pass `--reset-password` (with `--password`/`PGAI_MON_PASSWORD`, or without to generate one).

`--json` output has `passwordChanged`: whether this run set the role's password.

If `prepare-db` creates the role with a generated password and a later step fails, it drops the role again, so a re-run starts clean (if the drop fails, the `--json` error carries `generatedPassword`). If the role appears or disappears while `prepare-db` runs, the role step fails: re-run it.

Monitoring passwords must use printable ASCII characters; non-ASCII passwords are rejected until SASLprep normalization is supported. Role creation and password resets send a SCRAM-SHA-256 verifier instead of the cleartext password, including when the server uses `password_encryption=md5`. Printed SQL redacts the verifier as well. Server statement logging can still record the verifier; treat it as sensitive.

By default, the generated password is printed **only in interactive (TTY) mode**, with `--json` too (`generatedPassword`). In non-interactive mode, you must either provide the password explicitly, or opt-in to printing it:
- `--print-password` (dangerous in CI logs)

Optional permissions (RDS/self-managed extras from the root `README.md`) are enabled by default. To skip them:

```bash
npx postgresai prepare-db postgresql://admin@host:5432/dbname --skip-optional-permissions
```

### Print SQL / dry run

To see what SQL would be executed (passwords redacted by default; no monitoring password is needed):

```bash
npx postgresai prepare-db postgresql://admin@host:5432/dbname --print-sql
```

### Supabase mode

For Supabase projects, you can use the Management API instead of direct PostgreSQL connections. This is useful when direct database access is restricted.

```bash
# Using environment variables
export SUPABASE_ACCESS_TOKEN='your_management_api_token'
export SUPABASE_PROJECT_REF='your_project_ref'
npx postgresai prepare-db --supabase

# Using command-line options
npx postgresai prepare-db --supabase \
  --supabase-access-token 'your_token' \
  --supabase-project-ref 'your_project_ref'

# Auto-detect project ref from a Supabase database URL
npx postgresai prepare-db postgresql://postgres:password@db.abc123.supabase.co:5432/postgres \
  --supabase --supabase-access-token 'your_token'
```

The Supabase access token can be created at https://supabase.com/dashboard/account/tokens.

Options:
- `--supabase` - Enable Supabase Management API mode
- `--supabase-access-token <token>` - Supabase Management API access token (or use `SUPABASE_ACCESS_TOKEN` env var)
- `--supabase-project-ref <ref>` - Supabase project reference (or use `SUPABASE_PROJECT_REF` env var)

Notes:
- The project reference can be auto-detected from Supabase database URLs
- All standard options work with Supabase mode (`--verify`, `--print-sql`, `--skip-optional-permissions`, etc.)
- When using `--verify`, the tool checks if all required setup is in place

### ClickHouse Managed Postgres

Hosts ending in `.pg.clickhouse.cloud` are auto-detected; `--provider clickhouse` forces it.
The plan is the same superuser plan as self-managed Postgres (`--print-sql` shows it).

```bash
npx postgresai prepare-db 'postgres://postgres:...@xxx.pg.clickhouse.cloud:5432/postgres?channel_binding=require'
```

Before any grant runs, one `-- scope:` line lists exactly what the run grants the
monitoring role, derived from the steps about to run (so it shrinks under `--skip-optional-permissions`
and is not printed on `--reset-password`, which grants nothing). With `--json` it goes to stderr.

For `prepare-db`, `channel_binding=require` in a URI or conninfo string enables SCRAM-SHA-256-PLUS when the server
offers it, disables the plaintext retry that `sslmode=prefer` would otherwise do, and is rejected
together with `sslmode=disable`. The mechanism actually negotiated is not enforced by the driver.

The collector cannot do channel binding. `mon targets add`, `mon local-install --db-url`, and
`pgai mon deploy` remove `channel_binding` from the saved/box URL. With `require`, they refuse
`sslmode=disable` or `allow`; keep `verify-full` with a warning; and upgrade `require`, `prefer`,
`verify-ca` or unset to `verify-full` after testing certificate and hostname verification with
Node's default trust store (or the CA file in `sslrootcert`). Authentication or other errors after
a verified TLS handshake do not block the upgrade. If verification fails, the CLI warns, removes
`channel_binding`, and keeps TLS (`sslmode=require` or the given `sslmode=verify-ca`); pass
`sslrootcert=<CA file>` with `sslmode=verify-full` to verify the server certificate. Successful upgrades
print the collector warning and `upgraded to sslmode=verify-full`. `channel_binding=prefer` or `disable`
is removed with a note.

Without `channel_binding=require`, `mon targets add` and `mon local-install --db-url` check a new
URL that has no TLS parameters with a TLS handshake only. They save it with `sslmode=verify-full` when
the certificate and host name verify against the public root CAs that ship with Node.js.
`NODE_EXTRA_CA_CERTS` does not count. See [the TLS check](../README.md#start-monitoring).

### ClickHouse Cloud host metrics

For a ClickHouse Managed Postgres target, `mon local-install --db-url` and `mon targets add` also set up
host metrics (CPU, memory, disk, I/O) from the ClickHouse Cloud Prometheus endpoint when these are set:

```bash
export CLICKHOUSE_ORG_ID='<org-id>' CLICKHOUSE_KEY_ID='<key-id>' CLICKHOUSE_KEY_SECRET='<key-secret>'
npx postgresai mon local-install --db-url 'postgres://postgres_ai_mon:...@xxx.pg.clickhouse.cloud:5432/postgres?sslmode=require'
```

Use an organization API key with the **Basic Service API Reader** role: it is the least privilege that
works (it can list Postgres services and read `/prometheus`, and cannot change anything or create keys).
The CLI does not need an Admin key.

The key secret is stored in plaintext in `host-metrics/clickhouse-<name>.secret` in the monitoring
project directory (file 0600, directory 0700), because pgai-mon's scraper reads it from a file
(`password_file`) for basic auth. It is never printed or logged. `mon targets remove <name>` deletes it. To rotate the key, re-run
`mon targets add` with the new key.

### Verify and password reset

Verify that everything is configured as expected (no changes):

```bash
npx postgresai prepare-db postgresql://admin@host:5432/dbname --verify
```

Reset monitoring user password only (no other changes):

```bash
npx postgresai prepare-db postgresql://admin@host:5432/dbname --reset-password --password 'new_password'
```
