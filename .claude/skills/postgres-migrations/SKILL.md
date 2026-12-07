---
name: postgres-migrations
description: >-
  Plan, write, review, and troubleshoot zero-downtime schema changes, ORM
  migrations (Rails, Prisma, Alembic, Flyway), and major upgrades on existing
  production PostgreSQL tables across PG 17, 18, and 19. Use for constraints,
  foreign keys, concurrent indexes, DETACH PARTITION CONCURRENTLY, column drops
  or renames, int4-to-int8 PK swaps, type changes, batched backfills, lock
  timeout retries, blocking DDL triage, ADD COLUMN ANALYZE traps, and
  pg_upgrade or physical-to-logical upgrades. Use postgres-schema-design for
  new schema modeling and postgres-testing to prove locks or plans on a clone.
license: Apache-2.0
---

# PostgreSQL zero-downtime migrations

Safe schema change patterns for live production PostgreSQL (PG 17, 18, and 19). Load only the reference file matching the DDL decision or incident.

## Never generate

- Bare `ALTER TABLE` or `DROP` on live tables without a short `lock_timeout` and a client-side retry loop.
- `CREATE INDEX` or `DROP INDEX` without `CONCURRENTLY` on live tables, or inside a transaction block.
- Direct `ALTER TABLE ... ALTER COLUMN ... SET NOT NULL` or `ALTER COLUMN ... TYPE` that scans or rewrites a live table.
- `ADD COLUMN` followed by queries that filter, join, or sort on the new column without standalone `ANALYZE`.
- `DROP COLUMN ... CASCADE` or `DROP TABLE ... CASCADE`.
- DDL retries inside an outer transaction or PL/pgSQL `EXCEPTION` block, or unscoped `statement_timeout = 0`.

## Core rules

1. **Wrap `ALTER TABLE` and `DROP` in a short `lock_timeout` and client-side retry loop.** Even metadata DDL queues behind long queries and stalls reads and writes.
2. **Use `CONCURRENTLY` for `CREATE INDEX` and `DROP INDEX` on live tables.** Run outside any transaction block, on a direct or session-pooled connection, with an explicit index name.
3. **Avoid plain `ALTER COLUMN ... SET NOT NULL` on large tables.** Add `NOT VALID`, then run `VALIDATE CONSTRAINT` (or native `NOT NULL ... NOT VALID` on PG 18+).
4. **Index child FK columns before adding a foreign key when parents are deleted/updated or the child is filtered/joined by FK, and add the FK `NOT VALID` first.** Match opclass and collation, and lock tables in your workload's lock order (typically parent before child) inside the retry tx.
5. **Avoid `ALTER COLUMN ... TYPE` when it rewrites a live table.** Use `text` + `CHECK` for length limits, or expand-contract with a shadow column for type changes.
6. **Run standalone `ANALYZE` before deploying queries that filter, join, or sort on a newly added column (especially `OR` + `LIMIT`).** Missing stats fall back to `0.005` selectivity and cause sequential scans.
7. **Drop or rename columns across 3 releases, and never run `DROP COLUMN ... CASCADE`.** Audit views, triggers, policies, and ORM caches first; `DROP COLUMN` already removes local indexes and constraints.
8. **Backfill by PK range in ~100ms sub-batches, not `OFFSET` or one transaction.** Throttle on target-table vacuum, lag, and archiving; run a final mismatch sweep after `SKIP LOCKED`.
9. **Never retry DDL inside an outer transaction or PL/pgSQL `EXCEPTION` block.** Subtransaction retries hold prior locks and can trigger `SubtransSLRU` contention.
10. **Do not leave `statement_timeout = 0` set on a session.** Scope it strictly to non-blocking DDL (`CREATE INDEX CONCURRENTLY`, `VALIDATE CONSTRAINT`, `ANALYZE`) and reset right after.

## Reference routing

| Decision or Symptom | Reference |
|---|---|
| DDL lock matrix by object/phase, lock queues, skip no-op DDL | [references/lock-matrix-and-queues.md](references/lock-matrix-and-queues.md) |
| `lock_timeout` retry loops, subtransactions, log blockers (`deadlock_timeout < lock_timeout`) | [references/lock-timeout-and-retries.md](references/lock-timeout-and-retries.md) |
| Add columns (PG 11+ defaults, PG 18+ virtual), missing-stats `OR` + `LIMIT 1` Seq Scan trap | [references/add-column-and-analyze-trap.md](references/add-column-and-analyze-trap.md) |
| Concurrent indexes, `INVALID` recovery, partitions, `DETACH PARTITION CONCURRENTLY` (no `DEFAULT` partition, non-tx, `FINALIZE`), parallel `REINDEX` | [references/indexes-concurrently.md](references/indexes-concurrently.md) |
| Add/drop `NOT NULL` safely (PG 12-17 `CHECK`, PG 18+ native `NOT NULL NOT VALID`) | [references/not-null-constraints.md](references/not-null-constraints.md) |
| Safe FKs without AB-BA deadlocks, index order, PG 18+ referencing partitioned FKs | [references/foreign-keys-safe.md](references/foreign-keys-safe.md) |
| 3-release column drops/renames, `pg_repack` / PG 19 `REPACK`, defaults, table renames | [references/drop-and-rename-columns.md](references/drop-and-rename-columns.md) |
| `int4` -> `int8` PK/FK swaps, type changes, trigger/nullability/`attnum` swap traps | [references/pk-int4-to-int8-and-type-swaps.md](references/pk-int4-to-int8-and-type-swaps.md) |
| PK-range batched backfills (~100ms), health throttling, `SKIP LOCKED` sweep, `ANALYZE` | [references/batched-backfills.md](references/batched-backfills.md) |
| `text` + `CHECK` length limits, `VALIDATE CONSTRAINT`, PG 18/19 `NOT ENFORCED` | [references/text-limits-and-check-constraints.md](references/text-limits-and-check-constraints.md) |
| Live blocking DDL triage (`pg_blocking_pids()`), 2PC locks, `idle in transaction` | [references/blocking-ddl-triage.md](references/blocking-ddl-triage.md) |
| Zero-downtime major upgrades (physical-to-logical, fenced sequence sync, `pg_upgrade`) | [references/zero-downtime-upgrades.md](references/zero-downtime-upgrades.md) |

## Adjacent skills and verification

- **New table/key/partition design:** `postgres-schema-design`, `references/partitioning-decisions.md`.
- **Proving lock behavior or plan parity:** `postgres-testing`. **Other runtime incidents** (bloat, wraparound, lag, pools): `postgres-operations`.
- **Verify before production:** Test migrations and affected plans on an isolated production-sized restore with `psql`; dev tables hide lock queues, backfill duration, and missing-stats scans. If PostgresAI DBLab is installed in your environment, you can also verify on a snapshot-pinned thin clone via the `pgai dblab` or `pgai joe` CLI.
