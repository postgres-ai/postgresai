# AGENTS.md

AI-native PostgreSQL observability — monitoring, health checks, and root cause analysis.

## Non-trivial changes (PostgresAI team)

For any non-trivial change (a new feature, a behaviour change, or anything spanning several repos),
use the `/feature-loop:feature-loop` skill (`/feature-loop` if you copied the file by hand). It
passes every story end to end before review and caps REV at 3 rounds (about 1 hour per repo), so it
replaces a separate open-ended REV loop. Skip it for typos, docs-only edits, routine version bumps
with no expected behaviour change, and small fixes covered by one test.

The skill lives in [postgres-ai/air](https://gitlab.com/postgres-ai/air/-/tree/main/skills)
(team access only). Install it with:

```bash
claude plugin install feature-loop --marketplace git@gitlab.com:postgres-ai/air.git
```

Then turn on auto-update, which Claude Code leaves off for this marketplace: run `/plugin`, open
**Marketplaces**, select `air`, and choose **Enable auto-update**. Without it you keep the version
you first installed.

If the skill isn't installed, carry on without it.

## Development Guidelines

### Rules and Standards

This project uses shared rules from the `.cursor` submodule. Always follow these rules and keep the submodule updated:

```bash
# Update the rules submodule to latest
git submodule update --remote .cursor
```

### Documentation

- **README.md** — Project overview, features, and quick start
- **CONTRIBUTING.md** — Local development workflow, Docker setup, debugging
- **quality/QUALITY_ENGINEERING_GUIDE.md** — Quality standards, processes, automated gates
- **quality/pr-review-prompt.md** — AI PR review system prompt (PostgreSQL-specific)
- **quality/failure-modes.md** — Critical failure modes with required test coverage
- **quality/checklists/** — PR review and release checklists
- **mon/grafana/dashboards/README.md** — dashboard conventions: tags, titles,
  terminology, units, and legend sorting. Read it before editing any dashboard
  JSON; `tests/grafana_dashboards/` enforces the mechanical parts on every MR.

### Commands

- `/pgai:issues [id]` — Work with Issues from console.postgres.ai
- `/pgai:checkup <connection>` — Run health checks

The command files live in `.agents/commands/`. Claude Code reads project
commands only from `.claude/commands/`, so each file there is a symlink to
its `.agents/commands/` file. When you add a command, add its symlink too.
Other agents do not load these files as commands: give the agent the file
as a prompt instead.

The `postgresai` skill (`skills/postgresai/SKILL.md`) is for users'
agents: it deploys monitoring and relays what PostgresAI produces (the
box's reports and issues), with no research of its own. Keep it in
sync when `mon deploy`, `reports`, `issues` or `auth login` change their
output, or when the box's reporter changes its schedule.

## CLI

```bash
# Health check (no Docker required)
postgresai checkup postgresql://user@host:5432/db

# Specific check (e.g., unused indexes)
postgresai checkup --check-id H002 postgresql://...

# Full monitoring stack
postgresai mon local-install --demo
```

## Checks

| ID | Finds |
|----|-------|
| H002 | Unused indexes |
| H004 | Redundant indexes |
| F004 | Table bloat |
| F003 | Dead tuples, autovacuum activity |

(K003 "Top queries" exists in the full monitoring reporter only — not in express mode.)

## Quality

```bash
# Run release readiness check
./quality/scripts/release-readiness.sh

# Full check (includes integration tests)
./quality/scripts/release-readiness.sh --full
```

See `quality/QUALITY_ENGINEERING_GUIDE.md` for the full quality framework.

### Wait-event color standard

Use [docs/COLOR_SCHEME.md](docs/COLOR_SCHEME.md) and its canonical JSON palette
for ASH/wait-event charts and all supporting materials. Do not choose ad-hoc
colors. Dashboard changes must pass the palette checks in `tests/grafana_dashboards/`.
