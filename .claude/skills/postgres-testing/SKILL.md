---
name: postgres-testing
description: >-
  Verify PostgreSQL migrations, DDL lock behavior, and query plans before
  deployment across PG 17, 18, and 19. Use when proving lock modes and
  lock_timeout retries, testing new columns across three migration states,
  running EXPLAIN (ANALYZE, BUFFERS), imitating production planner stats,
  comparing cold and warm cache runs, diffing pg_stat_statements snapshots, or
  running reproducible pgbench benchmarks and thin-clone checks. Use for
  verification and benchmarking; for diagnosing slow queries or rewriting SQL,
  use postgres-query-tuning.
license: Apache-2.0
---

# PostgreSQL testing and plan verification

Workflow for testing schema changes, DDL lock footprints, SQL rewrites, and index changes across PostgreSQL 17, 18, and 19 before they reach production.

## Never generate

- **`EXPLAIN ANALYZE` on mutating or volatile prod statements.** It runs the query; `statement_timeout` cannot stop a fast commit, and `ROLLBACK` cannot undo sequences, WAL, locks, or triggers.
- **Prod plan claims from `< 200`-row CI fixtures.** `DEFAULT_NUM_DISTINCT = 200` caps at `ntuples`, hiding missing-stat `Seq Scan` regressions, skew, and I/O crossovers.
- **`pg_restore_*_stats()` on 0-page empty heaps for plan parity.** `table_relation_estimate_size()` scales by physical `RelationGetNumberOfBlocks()`, so 0-page heaps plan as empty.
- **`pg_stat_reset()`, `pg_ctl restart`, or host `drop_caches` / `purge` on shared hosts.** Resetting wipes autovacuum counters and OS cache drops hit every neighbor; use counter deltas on shared instances.
- **`pg_dump --schema-only --statistics`.** PG 18 and 19 reject that flag combination; use `--no-data --statistics` or `--statistics-only`.

## Hard rules

- **Match prod scale, skew, and planner GUCs.** Pair restored stats with real heap/index sizes, or test on a prod-sized restore or thin clone.
- **Default to plain `EXPLAIN` on prod.** Run `EXPLAIN (ANALYZE, BUFFERS, SETTINGS, WAL)` for writes or volatile queries on an isolated copy; compare buffer visits (`shared hit + read`) alongside latency, temp I/O, and workers.
- **Test new queried columns across three states.** Verify plans (1) post-DDL with missing stats, (2) post-`ANALYZE` on all-`NULL`/default rows (matching and non-matching predicates), and (3) post-partial and post-full backfill + `ANALYZE`.
- **Audit DDL locks, rewrites, scans, and canary delay independently.** Unchanged `relfilenode` proves only no heap rewrite, not no full scan under `ACCESS EXCLUSIVE`. Measure `pg_locks`, `\timing`, and max canary delay during `lock_timeout` retries.
- **Run cold then 2-3 warm passes.** Name every cache layer flushed (`shared_buffers`, TOAST, OS cache, storage); restrict destructive flushes and resets to a dedicated disposable host.
- **Diff the full workload before and after.** Compare `pg_stat_statements` keyed by `(dbid, userid, queryid, toplevel)` plus `pg_stat_user_tables` (`n_tup_hot_upd`) for WAL and HOT regressions.
- **Change one variable per benchmark.** Use an isolated host, pin one snapshot across thin clones, and verify zero hidden errors.

## Reference guide

Load only the reference matching your decision or symptom:

| Decision or Symptom | Reference |
|---|---|
| Plan passed on `< 200`-row CI fixture but regressed in prod, or auditing fixture size, VM, and missing stats | [references/why-small-tables-lie.md](references/why-small-tables-lie.md) |
| Adding a queried column/index and preventing post-DDL `OR` + `LIMIT 1` `Seq Scan` across 3 migration states | [references/three-state-migration-testing.md](references/three-state-migration-testing.md) |
| Reading `EXPLAIN (ANALYZE, BUFFERS, SETTINGS, WAL)`, PG 16-19 flags (`GENERIC_PLAN`, `MEMORY`, `SERIALIZE`, `IO`), or execution safety | [references/explain-analyze-buffers.md](references/explain-analyze-buffers.md) |
| Reproducing prod plans without prod data (planner GUCs, PG 18+ `pg_restore_*_stats()`, PG 19 extended stats, PG 17 fallbacks) | [references/imitate-prod-planner-stats.md](references/imitate-prod-planner-stats.md) |
| Proving DDL lock modes (`pg_locks`), heap/partition rewrites (`relfilenode`), scan duration, `lock_timeout` canary delay, or `INVALID` indexes | [references/testing-ddl-locks.md](references/testing-ddl-locks.md) |
| Separating cold vs warm I/O, evicting `shared_buffers` + TOAST (PG 17 vs PG 18+), dropping OS cache safely, or prewarming | [references/cold-vs-warm-and-cache-flushing.md](references/cold-vs-warm-and-cache-flushing.md) |
| Catching workload regressions, write amplification, WAL spikes, lost HOT updates, or PG 19 plan shifts via `pg_stat_statements` diffs | [references/pgss-workload-diffs.md](references/pgss-workload-diffs.md) |
| Running reproducible `pgbench` benchmarks, avoiding hidden errors, or comparing isolated restores and DBLab thin clones | [references/benchmark-hygiene-and-thin-clones.md](references/benchmark-hygiene-and-thin-clones.md) |

## Quick verification flow

1. **Match planner and scale.** Copy non-default prod GUCs (`effective_cache_size`, `random_page_cost`, `work_mem`). Run on an isolated physical restore + `psql` or a snapshot-pinned DBLab thin clone (`pgai dblab`); pair PG 18+ restored stats with representative physical sizes for skew checks.
2. **Audit DDL safety.** Inspect `pg_locks`, check leaf `relfilenode` and `\timing`, measure max canary delay under `lock_timeout` retries, and verify no `INVALID` indexes remain.
3. **Run 3-state plan checks.** Capture `EXPLAIN (ANALYZE, BUFFERS)` post-DDL, post-`ANALYZE`, post-partial-backfill + `ANALYZE`, and post-full-backfill + `ANALYZE`.
4. **Test cold and warm.** Flush caches on a dedicated test instance (noting layers flushed), run 2-3 warm passes, and compare `shared hit + read`, latency, temp I/O, `Rows Removed by Filter`, and `Heap Fetches`.
5. **Diff the workload.** Compare before/after `pg_stat_statements` (`total_exec_time`, shared blocks, `wal_bytes`) and `pg_stat_user_tables` (`n_tup_hot_upd`).
