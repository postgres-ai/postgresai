# Bug hunting methods

Focus effort on methods that find concrete, reproducible defects: assertion failures, crashes, wrong query results, catalog corruption, and behavior mismatches on `master` and supported stable branches (PG 17, 18, 19).

Methods below are ordered roughly by yield per hour invested.

## 1. Adversarial review of recent commits

Review features and refactors committed in the last 6 to 12 months (`git log --since="12 months ago" --stat`), one subsystem or commit at a time. Read whole modified functions and their callers rather than skimming only the diff hunks, then write targeted SQL on an assertion build to prove each suspicion.

Highest-yield failure classes to probe:

- **Error paths and partial cleanup:** Allocations, lock acquisitions, catalog inserts, or shared-memory entries left behind when an `ereport(ERROR, ...)` fires mid-operation.
- **Memory-context lifetime:** Pointers stored in long-lived caches (`CacheMemoryContext`, `TopMemoryContext`) that reference memory allocated in `CurrentMemoryContext` or per-tuple contexts.
- **Cache invalidation:** Missing `CacheInvalidate*` calls or missing dependency tracking across sessions after `ALTER`, `DROP`, `REPLACE`, or `REASSIGN OWNED`.
- **Subtransaction abort:** Operations that mutate backend-local state, shared memory, or on-disk files before a `ROLLBACK TO SAVEPOINT`.
- **Permission checks:** Alternate entry points (`COPY`, `MERGE`, `GENERATED` columns, views, `SECURITY DEFINER`, triggers, partitions) that bypass an ACL or RLS check.
- **Partitions and inheritance:** Detached, attached, default, or multi-level partitions with dropped columns, different `attnum` orders, or foreign partitions.
- **Concurrent DDL:** Running `ALTER TABLE`, `DROP INDEX CONCURRENTLY`, or `REPACK` / `VACUUM` while another session holds a snapshot or prepares a plan.
- **Integer overflow and boundary values:** `INT_MIN`, `INT_MAX`, empty arrays, zero-column tables, `NULL` inputs, and max-length identifiers.

## 2. Metamorphic and differential query testing

Generate randomized schemas and queries with an independent correctness oracle, then shrink every failure into a minimal deterministic SQL reproducer.

### Metamorphic oracles (single version)

- **TLP (Ternary Logic Partitioning):** For a query with predicate `P`, the union of rows matching `WHERE P`, `WHERE NOT P`, and `WHERE P IS NULL` must equal the unpartitioned result (handling `DISTINCT` and duplicates accurately).
- **GUC flips:** Run the same query under different planner flags (`enable_seqscan`, `enable_indexscan`, `enable_indexonlyscan`, `enable_bitmapscan`, `enable_hashjoin`, `enable_mergejoin`, `enable_nestloop`, `enable_memoize`, `enable_material`, `enable_incremental_sort`, `parallel_setup_cost = 0`, `jit = on/off`) and compare canonicalized result sets.
- **NoREC (Non-Optimizing Reference Engine Construction):** Compare `SELECT count(*) FROM t WHERE P` against `SELECT coalesce(sum((P IS TRUE)::int), 0) FROM t` (or `SELECT count(*) FILTER (WHERE P IS TRUE) FROM t` as a semantic cross-check) to catch index and planner filter bugs. On a nonempty table where `P` evaluates to `UNKNOWN` for every row, `SUM((P IS TRUE)::int)` already returns `0`, while on an empty table it returns `NULL` instead of `0`, which is why `COALESCE(SUM((P IS TRUE)::int), 0)` is needed.
- **Algebraic identities:** Test `INTERSECT`, `EXCEPT`, `UNION ALL`, `LATERAL`, `EXISTS` vs `IN`, and CTE `MATERIALIZED` vs `NOT MATERIALIZED` equivalences.

### Differential testing (`master` vs latest stable)

Run identical schemas, `ANALYZE` runs, and query streams against `master` and the latest stable release (for example, PG 18 or PG 19). Target newly added planner transformations such as self-join removal, `GROUP BY` reordering, eager aggregation, `OR`-to-`ANY` conversion, and partitionwise join/aggregate changes.

Canonicalize output ordering (`ORDER BY` all columns or sort externally) and filter out intentional version differences (error wording, new reserved words, documented semantic changes) before triaging mismatches.

## 3. WAL consistency checking and crash recovery

Test new WAL-logged features and index access methods with `wal_consistency_checking` enabled. For recovery TAP test `027_stream_regress`, use the supported `PG_TEST_EXTRA=wal_consistency_checking` opt-in so the test configures `wal_consistency_checking = all` on its primary:

```bash
# Meson
PG_TEST_EXTRA=wal_consistency_checking \
  meson test -C build recovery/027_stream_regress

# Autotools
PG_TEST_EXTRA=wal_consistency_checking \
  make -C src/test/recovery check PROVE_TESTS="t/027_stream_regress.pl"
```

Verify in the test's primary log or generated `postgresql.conf` that `wal_consistency_checking` took effect rather than assuming `PGOPTIONS` or an unverified config edit applied.

Combine this with immediate-shutdown crash-recovery loops (`pg_ctl stop -m immediate` followed by restart and `amcheck` verification) on workloads exercising new WAL records, page splits, truncation, and `VACUUM` paths.

## 4. Sanitizers (ASan and UBSan)

Build with AddressSanitizer and UndefinedBehaviorSanitizer to catch out-of-bounds reads, use-after-free, and signed integer overflow that assertions alone miss:

```bash
meson setup build-san \
  -Dbuildtype=debugoptimized \
  -Dcassert=true \
  -Db_sanitize=address,undefined \
  -Dc_args="-fno-omit-frame-pointer -fno-sanitize-recover=all"
```

Run targeted suites with `ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=0:abort_on_error=1` (disabling stack use-after-return detection prevents stack-depth misfires, matching upstream CI) and `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`. Separate PostgreSQL defects from known environment or third-party library sanitizer noise (for example, dynamic loader or readline quirks) before reporting.

## 5. Scoped static analysis

Run static analyzers (`clang-tidy`, `cppcheck`, `-fanalyzer`) narrowly on files touched in the past year rather than the entire tree. Triage every warning by hand against PostgreSQL idioms:

- `ereport(ERROR, ...)` and `elog(ERROR, ...)` jump via `siglongjmp` and never return.
- Memory allocated with `palloc()` is often freed in bulk when its `MemoryContext` resets, which looks like a leak to generic analyzers.

## 6. Documentation vs behavior checks

Compare documented guarantees against live server behavior:

- Execute SQL examples from `doc/src/sgml/func/func-*.sgml` (`doc/src/sgml/func.sgml` on PG 17-18) and related reference pages against the built server.
- Compare client binary `--help` output against `doc/src/sgml/ref/*.sgml`.
- Cross-check GUC names, defaults, contexts, and units across `src/backend/utils/misc/guc_parameters.dat` (`src/backend/utils/misc/guc_tables.c` on PG 17-18), `postgresql.conf.sample`, and `doc/src/sgml/config.sgml`.

## Triage discipline

Before treating any finding as confirmed:

1. Challenge your oracle and verify documented semantics.
2. Re-run the minimized reproducer on a fresh cluster with assertions enabled.
3. Check whether the same behavior occurs on stable branches and whether an existing thread or commit already covers it.
