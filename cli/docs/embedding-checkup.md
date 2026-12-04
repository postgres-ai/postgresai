# Embedding PostgresAI checkup

Express checkup is designed to be embedded by **host applications** — for
example Rails/Django/Node applications and database-diagnostics admin UIs that
want to run PostgreSQL health checks and render the findings themselves. The
supported integration surface is the CLI's machine contract: run the checkup
command, read a single JSON document from stdout, and parse it against the
published JSON schemas.

### The `--no-upload --json` ABI

```bash
PGPASSWORD=... postgresai checkup \
  postgresql://monitoring_user@host:5432/dbname \
  --no-upload --json
```

- **stdout** carries **exactly one JSON object**, keyed by check ID:

  ```json
  {
    "H002": { "contract_version": "1.12.0", "checkId": "H002", "...": "..." },
    "F003": { "contract_version": "1.12.0", "checkId": "F003", "...": "..." }
  }
  ```

  It is a single document (not newline-delimited JSON). Each value is a report
  that validates against the schema shipped at
  `postgresai/schemas/<CHECK_ID>.schema.json`.
- Restrict the run to one check with `--check-id <ID>` (or the positional form
  `postgresai checkup <ID> <conn>`); stdout is then a one-key object.
- **stderr** carries only human-readable diagnostics (progress, warnings,
  errors). It never contains report JSON — machine consumers should read stdout
  only. Do not parse stderr of `checkup` as JSON (that of `pgai mon deploy` is JSON lines, see above).
- **Exit codes** (also in `postgresai checkup --help`):
  - `0`: all checks completed. Findings (warnings) do not change the exit code.
  - `1`: error: bad arguments, connection failure, insufficient permissions,
    an unknown/unavailable check ID, an upload failure, or some checks failed.
- **stdout on exit `1`**: when some checks failed, stdout still holds the report
  object of the checks that completed (partial results). When the output
  directory, API key, connection, permissions, check ID or upload fails before
  any report, stdout holds one error object instead (argument errors and a
  missing `--org` print to stderr only, with stdout empty):

  ```json
  { "success": false, "error": { "message": "..." } }
  ```
- Pass `--no-upload` to keep the run fully local (no network calls to the
  PostgresAI API, no API key and no organization required, even with a stored
  global token).

### Passing credentials

Pass the database password via the **`PGPASSWORD`** environment variable (the
libpq standard), never on the command line. Credentials in `argv` are visible to
other processes (e.g. `ps`); `PGPASSWORD` is not. All other libpq environment
variables (`PGHOST`, `PGPORT`, `PGUSER`, `PGDATABASE`, `PGSSLMODE`) are also
honored.

### Permissions the connection needs

The checkup command runs a permissions preflight and expects a prepared
monitoring role. Provision it once with `prepare-db` (run as an admin/superuser):

```bash
PGPASSWORD=<admin-pw> postgresai prepare-db \
  postgresql://admin@host:5432/dbname \
  --monitoring-user postgres_ai_mon \
  --password <monitoring-pw>
```

This creates the monitoring role, the `postgres_ai` schema and helper
function(s), and grants the required read-only privileges (`pg_monitor`
membership, `SELECT` on the relevant catalogs/views, and the appropriate
`search_path`). Host applications then run checkup as that role. See
[prepare-db](../README.md#prepare-db-create-monitoring-user-in-postgres) for details and
provider-specific behavior.

A005 (Extensions) also opens one connection to each other database of the server
with the same credentials, so the role needs CONNECT there (the default for
PUBLIC); a database it cannot read is listed in the report with the reason.

### What runs locally vs. server-side

| Output | Where it is produced | Available offline (`--no-upload`) |
|--------|----------------------|-----------------------------------|
| Schema-valid JSON reports | Local (CLI) | Yes |
| Severity summaries (`summary`: `status` + `message`) | Local (CLI) | Yes |
| Local conclusions/recommendations for the checks that implement them (e.g. F003, H001) | Local (CLI) | Yes |
| Issues with findings and recommendations | **Server-side** (PostgresAI) | No — requires an API key |

In short: the local embed gives you structured JSON, per-check severity, and
the conclusions each check implements today. Issues with findings are a
PostgresAI capability on the server side. Embedders that only need structured findings and severity
never have to call the API.

For every new or updated check, local JSON must include `conclusions` and
`recommendations`. Server-side issues can enrich those verdicts, but must never
be their only source. The coverage checklist in
[work item #285](https://gitlab.com/postgres-ai/postgresai/-/work_items/285)
tracks which existing checks have completed this migration.

### Loading a check schema

Every published `postgresai` package contains the JSON Schemas used by that
exact CLI build. Resolve schemas through the public package subpath instead of
depending on the tarball layout:

```js
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const schemaPath = require.resolve("postgresai/schemas/H002.schema.json");
const schema = JSON.parse(await readFile(schemaPath, "utf8"));
```

Schemas are generated during build and package lifecycle hooks. For an unbuilt
linked checkout or workspace dependency, run `npm run sync-schemas` first.

Replace `H002` with the report's `checkId`. The package ships one
`*.schema.json` file per check, plus `query.schema.json`. These files follow the
`contract_version` policy below: additive schema changes require a minor
contract-version bump, while breaking changes require a major bump.

### The versioned JSON contract

Every report envelope carries a **`contract_version`** (semver). This is the
public compatibility surface — the report envelope plus the per-check JSON
schemas shipped in `postgresai/schemas/` plus this stdout/stderr/exit-code ABI. It is
independent of the CLI/package `version`: the CLI can be released many times
without the contract changing.

Compatibility policy (semver applied to the contract, not the code):

- **PATCH** (`x.y.Z`) — editorial/no-op changes that cannot affect a consumer.
- **MINOR** (`x.Y.0`) — **additive, backward-compatible** changes: new optional
  fields in the envelope or a report, new checks, new schema files. Existing
  valid reports stay valid and existing consumers keep working untouched.
- **MAJOR** (`X.0.0`) — **breaking** changes: removing/renaming a field,
  tightening a type, making an optional field required, or changing the JSON ABI
  in a way that could break a consumer parsing the previous format.

A consumer should accept any report whose `contract_version` shares its **major**
and has a **minor ≥** the minimum it was built against. Pin the major, tolerate
additive minors, and treat a major bump as a required review.

The current contract version is **`1.12.0`** (1.1.0: A014 `observed_size`; 1.2.0: A005 and K006–K008 facts and chart data, box only; 1.3.0: in full mode, a node result without data carries `available` and `reason`; 1.4.0: F004 `bloat_size_at_window_start_bytes` / `_at` per table, box only; 1.5.0: A005 `database_sizes`, and A005/K006–K008 `hourly_timestamps` per node, box only; 1.6.0: A002 `server_version_nums_in_window` / `versions_window_seconds` per node, box only; 1.7.0: F002 `wraparound_window` per node, box only; 1.8.0: F001 `autovacuum_workers_hourly` per node, box only; 1.9.0: K004 `database_temp.bytes.rate_10m` per database, box only; 1.10.0: F005 `bloat_window` per database, box only; 1.11.0: K005 `wal.rate_10m` per node, box only; 1.12.0: G003 `lock_waits.hourly` per node, box only).

### Envelope fields

Beyond the check-specific `results`, every report includes:

| Field | Meaning |
|-------|---------|
| `contract_version` | Version of the JSON report contract (see above). |
| `checkId` / `checkTitle` | The check identifier and its human title. |
| `generation_mode` | `"express"` for CLI-generated reports. |
| `summary` | Optional `{ "status": "ok" \| "warning" \| "info", "message": string }` severity summary. |
| `timestamptz` | Report generation time (ISO 8601). |
| `nodes` | `{ "primary": string, "standbys": string[] }`. |
| `version` / `build_ts` | CLI/package version and build timestamp (may be null). |

### Node result fields

`results` maps each node name to a node result:

| Field | Meaning |
|-------|---------|
| `data` | The check's findings, usually keyed by database. `{}` when there are none. |
| `postgres_version` | `{ version, server_version_num, server_major_ver, server_minor_ver }` (most checks). |
| `available` | Full mode only, and only when `data` is empty (contract 1.3.0). `false`: the report cannot say — not collected yet, the query failed, or a metric that records only findings has none. `true`: the check's metric had rows for the node and none was a finding. |
| `reason` | Full mode only, next to `available`: one plain sentence for the reader. |

Express mode does not emit `available` or `reason`: it queries the database directly, and its
H00x/F00x results list each database with empty lists when nothing is found. I001 on PostgreSQL < 16
also has `data.available: false` (no `pg_stat_io`); that field describes the data, not the node.
