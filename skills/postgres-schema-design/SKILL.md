---
name: postgres-schema-design
description: >-
  Design and review PostgreSQL schemas for OLTP and analytical workloads across PG 17, 18, and 19.
  Use when modeling new tables and relationships, choosing primary keys (BIGINT identity vs UUIDv7),
  picking data types (timestamptz vs timestamp, text + CHECK, numeric vs bigint, PG 18 virtual generated
  columns) or collations, ordering columns for alignment, designing foreign keys or temporal constraints,
  deciding on table partitioning, avoiding subtransaction and multixact stalls, modeling JSONB, TOAST, or
  arrays, writing index-friendly Row-Level Security (RLS) policies, or enforcing naming hygiene.
  Use postgres-migrations when altering busy existing tables, and postgres-testing when proving lock
  behavior or query plans before deployment.
license: Apache-2.0
---

# PostgreSQL schema design

Schema choices lock in storage layout, planner behavior, and migration cost for years. Use this skill when modeling new tables, keys, types, and relationships for PostgreSQL 17, 18, and 19. Hand off changes on busy existing tables to `postgres-migrations`, and lock or plan verification to `postgres-testing`.

## Never generate

- `int4`, `SERIAL`, or random `uuidv4` primary keys on growing or hot tables (use `BIGINT GENERATED ALWAYS AS IDENTITY` or PG 18+ `uuidv7()`).
- `money`, `real`, or `double precision` for currency (use `numeric(p, s)` or `bigint` minor units).
- `timestamp without time zone` for UTC instants (use `timestamptz`).
- `varchar(N)` or `char(N)` for business length limits (use `text` with `CHECK (char_length(col) <= N)`).
- Bare `current_setting(...)` or session helper calls in RLS policies without `(SELECT ...)` wrapping.
- Nested `SAVEPOINT` or PL/pgSQL `BEGIN ... EXCEPTION` write loops in hot OLTP paths (use `ON CONFLICT`).
- `SECURITY DEFINER` functions without `SET search_path = pg_catalog, pg_temp`, minimal `NOLOGIN` ownership, and single-transaction `REVOKE`/`GRANT`.

## Core design rules

1. **Reserve `timestamp without time zone` for civil wall-clock schedules** paired with an explicit IANA timezone column.
2. **Evaluate indexes for referencing foreign keys.** PostgreSQL does not auto-index referencing columns; add or reuse a matching leading-column index where parent deletes/updates or child joins need it.
3. **Use unquoted lowercase `snake_case` identifiers.** Avoid reserved SQL words (`user`, `order`, `group`, `table`, `check`, `select`) and quoted mixed-case names.
4. **Partition for operational drivers, not small tables or blind size thresholds.** Base partitioning on bulk time-retention drops, hot working-set size, or maintenance windows, and size partition counts against fast-path lock budgets.
5. **Respect RLS trust boundaries.** `app.*` custom GUCs are caller-settable; for untrusted SQL callers, derive identity from `session_user` via an isolated `SECURITY DEFINER` helper or verified tokens.

## Reference guide

Load only the reference file that matches your current decision or symptom:

| Decision or Symptom | Reference |
|---|---|
| Choosing a PK (`BIGINT` identity vs `uuidv7()`), `SERIAL` quirks, or `int4` overflow risk | [references/primary-keys-bigint-vs-uuidv7.md](references/primary-keys-bigint-vs-uuidv7.md) |
| Picking `timestamptz` vs `timestamp`, currency types, `text` + `CHECK`, PG 18 `VIRTUAL` columns, or OS-independent collations | [references/data-types-and-gotchas.md](references/data-types-and-gotchas.md) |
| Ordering columns on `CREATE TABLE` ("Column Tetris"), sizing heap tuples, or diagnosing alignment padding bloat | [references/column-order-alignment.md](references/column-order-alignment.md) |
| Unindexed foreign keys, slow parent deletes, `UNIQUE NULLS NOT DISTINCT`, PG 18 temporal constraints, `num_nonnulls()`, or `CHECK` vs `ENUM` | [references/foreign-keys-and-constraints.md](references/foreign-keys-and-constraints.md) |
| Partitioning decisions, `LWLock:LockManager` fast-path lock overflow (PG 17/18/19), or `DETACH CONCURRENTLY` errors | [references/partitioning-decisions.md](references/partitioning-decisions.md) |
| Subtransaction `LWLock:SubtransSLRU` stalls, standby slowdowns, `ON CONFLICT` / PG 19 `DO SELECT`, or `MultiXact` growth | [references/subtransactions-and-multixact.md](references/subtransactions-and-multixact.md) |
| Modeling `jsonb` vs relational columns, `jsonb_path_ops` GIN, TOAST and PG 19 `lz4` default, `JSON_TABLE`, or array bounds | [references/jsonb-toast-and-arrays.md](references/jsonb-toast-and-arrays.md) |
| Slow RLS sequential scans, `app.*` GUC trust boundaries, `FORCE ROW LEVEL SECURITY` bypasses, or hardening `SECURITY DEFINER` | [references/rls-and-security-patterns.md](references/rls-and-security-patterns.md) |
| Quoted mixed-case identifiers, reserved keywords, constraint/index naming, PG 18 FK collations, or collation-version drift | [references/naming-and-schema-hygiene.md](references/naming-and-schema-hygiene.md) |

## Schema review checklist

1. **Keys and types:** Confirm new tables use `BIGINT` identity or `uuidv7()`, `timestamptz` for instants, `text` + `CHECK`, and `numeric` or `bigint` for money.
2. **Alignment and storage:** Put 8-byte, 4-byte, 2-byte, and 1-byte fixed columns first on `CREATE TABLE`, and put `text`, `jsonb`, and arrays last.
3. **Integrity and indexes:** Review structural unindexed `FOREIGN KEY` candidates against workload needs, and confirm `UNIQUE` constraints handle `NULL`s as intended.
4. **Scale and concurrency:** Check partition-tree lock estimates against fast-path budgets, reject `SAVEPOINT` upsert loops, and verify RLS trust boundaries and `(SELECT ...)` wrapping.
5. **Version awareness:** Use native `uuidv7()` / `uuid_extract_timestamp()` for v7, `VIRTUAL` generated columns, and temporal constraints on PG 18+; `lz4` TOAST defaults and `ON CONFLICT DO SELECT` on PG 19+; and built-in `C.UTF-8` (PG 17+) or `PG_UNICODE_FAST` (PG 18+) collations.
