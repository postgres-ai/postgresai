---
name: postgres-query-tuning
description: >-
  Write, review, or optimize slow PostgreSQL SQL queries and indexes across PG
  17, 18, and 19. Use when designing or fixing partial, composite, covering, or
  expression indexes, optimizing WHERE ... ORDER BY ... LIMIT or OR/LIMIT
  queries, reading EXPLAIN (ANALYZE, BUFFERS) plans, analyzing
  pg_stat_statements, replacing OFFSET pagination or N+1 loops, fixing Seq Scan
  or Nested Loop regressions, adding CREATE STATISTICS, stabilizing plans with
  pg_plan_advice or pg_stash_advice, choosing B-tree/GIN/GiST/BRIN/Hash or
  auditing unused indexes, debugging prepared-statement generic plan lock
  storms, or tuning work_mem and PG 18 AIO. For live DDL lock safety use
  postgres-migrations; for modeling new tables or RLS use
  postgres-schema-design; for benchmark harnesses or lock proofs use
  postgres-testing.
license: Apache-2.0
---

# PostgreSQL query tuning

Query optimization workflow for PostgreSQL 17, 18, and 19. Rank workload impact in `pg_stat_statements` first, then tune single queries with `EXPLAIN (ANALYZE, BUFFERS)`, disciplined indexing, and targeted SQL rewrites.

## Never generate

- `EXPLAIN ANALYZE` on mutating (`INSERT`/`UPDATE`/`DELETE`) or volatile prod statements (use plain `EXPLAIN` on prod; run mutating `EXPLAIN ANALYZE` only on an isolated clone).
- Tuning advice from raw ms alone without `BUFFERS` (`shared hit + read`), temp I/O, and worker counts.
- Deep `OFFSET` pagination (`OFFSET 100000 LIMIT 20`) instead of keyset cursors on non-null sort keys.
- No-op `ON CONFLICT DO UPDATE` writes on hot tables just to return existing rows.
- `CREATE INDEX` or `DROP INDEX` without `CONCURRENTLY` on live tables (or inside a transaction).
- `DROP INDEX CONCURRENTLY` without verifying zero scans on primary and **all** read replicas over a full cycle and saving a `CREATE INDEX CONCURRENTLY` rollback.

## Hard rules

- **Build/drop live indexes concurrently:** run outside transactions, with `SET statement_timeout = 0;` / `RESET statement_timeout;` for large builds.
- **Run `ANALYZE` after adding columns or expression indexes:** missing stats trigger `OR` + `LIMIT` `Seq Scan`s and hide new expression indexes.
- **Protect constraint and FK indexes before dropping:** check PG19 per-index `stats_reset` where available, and keep `PRIMARY KEY`, `UNIQUE`, exclusion, replica-identity, and FK indexes.
- **Keep index counts lean on hot tables:** PG17-19 allow HOT updates only when changed columns appear in summarizing indexes (BRIN) alone; indexing an updated column in any non-summarizing index (including `INCLUDE` and partial B-tree `WHERE`) breaks HOT across **all** indexes, adds planning CPU, and risks `LWLock:LockManager`.
- **Order composite keys equality first, range/sort last:** match `ORDER BY` direction and `NULLS`; check PG18 Skip Scan `Index Searches` instead of relying on it over high-cardinality leading columns.
- **Use keyset cursors and batching:** replace `OFFSET` with `(created_at, id) < ($1, $2)` (or `>`). Replace N+1 loops with `= ANY($1::bigint[])` or validated `unnest()`. Use select-first CTE (PG17-18) or `ON CONFLICT DO SELECT` (PG19+, keeping leading `SELECT` if sequence burn matters).
- **Prepared-statement generic plans on partitioned tables:** open [references/prepared-statements-and-generic-plans.md](references/prepared-statements-and-generic-plans.md) before diagnosing `LWLock:LockManager` storms, call-6 transitions, PG 17/18/19 fast-path limits, or `plan_cache_mode` fixes.
- **Keep global `work_mem` conservative, then raise per session/role:** account for `hash_mem_multiplier`, parallel workers, autovacuum, and cgroup limits; tune locally for measured spills, lossy bitmaps, or `Memoize` evictions.

## Reference guide

Load only the reference needed for your current step:

| Decision or Symptom | Reference |
|---|---|
| Slow query, high `Rows Removed by Filter`, bad row estimates, PG19 `IO` / `pg_plan_advice` | [references/explain-buffer-triage.md](references/explain-buffer-triage.md) |
| High DB CPU/I/O or WAL, workload ranking via `pg_stat_statements` (`dM/dt`, `dM/dc`, `%M`) | [references/pg-stat-statements-macro-triage.md](references/pg-stat-statements-macro-triage.md) |
| Composite B-tree order, `ORDER BY` direction, time-first `LIMIT`, PG17 SAOP, PG18 Skip Scan | [references/composite-index-order.md](references/composite-index-order.md) |
| Skewed `WHERE` slice or expression scan, partial/expression indexes, PG17 safe `search_path` | [references/partial-and-expression-indexes.md](references/partial-and-expression-indexes.md) |
| High heap I/O on `Index Scan`, `INCLUDE` covering indexes, VM `Heap Fetches`, HOT tradeoffs | [references/covering-indexes-include.md](references/covering-indexes-include.md) |
| Choosing B-tree vs GIN, GiST, BRIN, Hash; tuple sparseness via `ctid` / PG19 `tid_block()` | [references/index-types-selection.md](references/index-types-selection.md) |
| Write amplification, low HOT ratio, unused/redundant index audit, safe concurrent drop | [references/over-indexing-and-audit.md](references/over-indexing-and-audit.md) |
| `Seq Scan` on `OR` + `LIMIT`, `UNION ALL` top-N rewrites, PG18 same-column `OR` to `= ANY()` | [references/or-and-limit-traps.md](references/or-and-limit-traps.md) |
| Slow deep `OFFSET`, N+1 loops (`unnest()`), dead-tuple bloat on find-or-insert (PG17-19) | [references/pagination-and-find-or-insert.md](references/pagination-and-find-or-insert.md) |
| `LWLock:LockManager` storms, call-6 generic plans, `EXPLAIN (GENERIC_PLAN)`, PG17/18/19 slots | [references/prepared-statements-and-generic-plans.md](references/prepared-statements-and-generic-plans.md) |
| Temp disk spills, lossy bitmaps, `Memoize` evictions, `work_mem`, PG18 memory, PG18/19 AIO | [references/work-mem-sorts-and-aio.md](references/work-mem-sorts-and-aio.md) |

## Cross-skill handoffs

- **Live DDL lock safety** (adding FKs, columns, `NOT NULL`, concurrent detach): use `postgres-migrations`.
- **New table modeling, PK choice, partitioning, RLS**: use `postgres-schema-design`.
- **Benchmark harnesses, cold/warm cache tests, DDL lock proofs**: use `postgres-testing`.
