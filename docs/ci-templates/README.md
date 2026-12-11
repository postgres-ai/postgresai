# DBLab PR preview templates

One DBLab branch and thin clone per pull request, every pending migration checked by `pgai dblab verify`, one
comment on the PR that is updated on every push, and the clone and branch removed when the PR is closed.

| CI | Template | Cleanup |
|----|----------|---------|
| GitHub Actions | [`github-actions/dblab-pr-preview.yml`](github-actions/dblab-pr-preview.yml) | `cleanup` job on `pull_request: closed` |
| GitLab CI | [`gitlab-ci/dblab-pr-preview.gitlab-ci.yml`](gitlab-ci/dblab-pr-preview.gitlab-ci.yml) | `dblab_stop_review` (`environment: action: stop`), run when the MR is merged or closed |

The variables each template needs are listed at its top.

- **`PGAI_VERSION` (required):** set this to an exact pinned `postgresai` semver version published on npm that ships DBLab 5 verbs (`dblab savepoint` / `dblab checkpoint`, `dblab verify`) -- minimum the first release containing DBLab 5 support (check `npm view postgresai versions`). Both templates fail closed if `PGAI_VERSION` is empty or not a pinned semver (never use `@latest`).
- **PostgresAI Cloud (`--project`):** both templates target PostgresAI Cloud because `pgai dblab branch` and `pgai dblab clone` require `--project`. For a self-hosted DBLab 5 engine, replace those branch/clone lifecycle calls with direct engine API calls and point the v5 verbs (`savepoint`, `verify`) at `DBLAB_ENGINE_URL` + `DBLAB_TOKEN`.

## What a run does

1. Creates (or reuses) the branch and clone `pr-<n>` / `mr-<iid>`. A new clone gets a `base` savepoint.
2. Rewinds a reused clone to `base`, so every push tests the migrations on the same data.
3. Runs `pgai dblab verify <clone> --file <migration> --max-lock-ms <budget> --json` for each `.sql` file the PR adds
   or changes under the migrations path.
4. Writes the comment: connection details (host, port, user; never the password), per-statement lock mode, lock time,
   table rewrite and verdict, and Joe links.
5. Fails the job when any migration fails the policy (exit 4) or cannot be checked (exit 1/2).

## Exit codes the templates rely on

| Code | Meaning |
|------|---------|
| 0 | ok |
| 1 | failure (engine unreachable, engine error) |
| 2 | invalid input, or the engine is too old for the verb |
| 3 | a human must act; `action_required_url` in the JSON says where; nothing was launched or billed |
| 4 | the migration failed the policy |

In CI (`CI=true`) `pgai` never prompts and never opens a browser.
