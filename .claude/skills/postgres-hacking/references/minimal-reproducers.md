# Minimal Reproducers

Turn every suspected defect into a small, falsifiable, deterministic reproducer that any PostgreSQL developer can run on a fresh cluster.

## Design Falsifiable Tests

Define four elements before running a test:

1. **Setup:** Exact objects, GUCs, roles, extensions, and initial data.
2. **Action:** The SQL statements, session schedule, or server operations under test.
3. **Expected behavior:** What PostgreSQL must do, backed by the SQL standard, documentation, or source-level invariants.
4. **Observable failure condition:** The exact wrong row set, `SQLSTATE`, assertion failure, or catalog state that disproves correctness.

Check query outputs, catalog state, and post-error invariants rather than relying only on process survival or zero exit status. A query that finishes without crashing can still return wrong rows or leave broken catalog metadata behind.

## Isolate Baseline vs Patched Behavior

Pick a comparison that isolates your specific claim:

- **Regression check:** Compare the suspect commit against its immediate parent commit (`<sha>^`).
- **Patch review:** Compare the unpatched branch head against the exact patch series applied to that head.
- **Query correctness:** Compare an optimized execution path against a forced baseline path (for example, `enable_memoize = off` or `enable_indexscan = off`).

Explain why your comparison holds. Two paths returning the same answer can still both be wrong when they share an upstream planner bug or catalog state error.

## Self-Contained SQL Reproducers

Write the smallest runnable SQL script that reproduces the failure on a clean cluster via `psql -X` (ignoring user `~/.psqlrc` settings):

```sql
-- Run with: psql -X -v ON_ERROR_STOP=1 -f repro.sql
create table t (id int primary key, val text);
insert into t values (1, 'a'), (2, 'b');
analyze t;

set enable_seqscan = off;
select id, val from t where id = 1;
```

Rules for clean minimization:

- Strip unrelated tables, columns, indexes, and GUC tweaks until removing any remaining line stops the bug from firing.
- Do not shorten a script by hiding required prerequisites such as `ANALYZE`, custom roles, extensions, publications, or `postgresql.conf` parameters.
- Keep `-v ON_ERROR_STOP=1` on by default and never disable it for an entire reproducer script, or a failed setup step can masquerade as the expected error. When an intentional `ERROR` is part of the reproducer, disable `ON_ERROR_STOP` strictly around that single statement, capture and assert `:SQLSTATE`, turn `ON_ERROR_STOP` back on immediately, and follow with a query proving the damaged state:

```sql
-- Run with: psql -X -v ON_ERROR_STOP=1 -f repro.sql
-- Setup runs under ON_ERROR_STOP=1 so setup errors fail immediately.
\set ON_ERROR_STOP off
select failing_call();
\set got_sqlstate :SQLSTATE
\set ON_ERROR_STOP on

select set_config('repro.sqlstate', :'got_sqlstate', false);
do $$
begin
  if current_setting('repro.sqlstate') <> '42P01' then
    raise exception 'expected SQLSTATE 42P01, got %', current_setting('repro.sqlstate');
  end if;
end
$$;

-- Post-error query proving the damaged state
select * from target_table;
```

- For random or generated workloads, record the RNG seed and shrink the failing sequence into a deterministic standalone script before reporting.

## Avoid Sleep-Based Concurrency Races

Never rely on `pg_sleep()` to hit a race window in a test or reproducer. Sleep-based tests flake across hardware and fail review.

- Use **isolation tests** (`src/test/isolation`) when standard heavyweight locks, snapshots, or `SELECT` / DDL barriers synchronize the sessions.
- Use **injection points** (`INJECTION_POINT(...)` with `injection_points_attach('name', 'wait')` and `injection_points_wakeup('name')`) when you need to pause a backend at an exact C code path, such as mid-`VACUUM`, mid-index-build, or before `COMMIT`.
  - Build with `-Dinjection_points=true` (Meson) or `--enable-injection-points` (autotools).
  - Because `injection_points` is a test-only module, install it under autotools with `make -C src/test/modules/injection_points install`. Under Meson, run `meson test -C build --suite setup` and test against the matching `build/tmp_install` directly; on PG 18+, you can alternatively point `dynamic_library_path` and `extension_control_path` to `build/tmp_install` (PG 17 does not have `extension_control_path`).
  - Load it in the test database with `CREATE EXTENSION injection_points;` before attaching points.
- Keep bounded timeouts on wait loops and capture diagnostic logs (`pg_stat_activity`, `pg_locks`, server log) on failure.

## Warmed vs Fresh Session Cache Checks

Catalog, relation, plan, and type-cache bugs often hide when tested in a single fresh session. When testing invalidation or cache lifetime, compare three states:

1. **Warmed session:** Populate the relevant cache (`syscache`, `relcache`, `plancache`, `typcache`), apply the DDL or invalidating change in another session (or same session), and re-run the operation.
2. **Fresh session:** Open a brand-new connection after the change and run the exact same query to establish the uncached ground truth.
3. **Direct operation:** Bypass prepared statements, views, or cached expression wrappers to verify the underlying result.

Confirm that your setup reaches the claimed code path on every branch you test (`EXPLAIN`, debug logs, or debugger breakpoint). Keep custom operator, cast, and index definitions internally consistent (and `REINDEX` when required) so broken test metadata does not produce a false positive.

## Independent Clean-Cluster Verification

Before calling a bug confirmed, validate the exact final reproducer from scratch:

1. Run `initdb` into a new empty data directory using the pinned assertion-enabled binaries.
2. Execute the exact reproducer verbatim without relying on leftover tables, roles, GUCs, or prior session state.
3. Capture exact expected-versus-actual output, server log excerpts (including any `TRAP:` assertion message and backtrace), and exact Git commit SHA.
4. Try to disprove the finding: challenge your reading of the docs, check whether the test oracle itself is flawed, and verify whether a newer commit already fixed it.

## Regressions vs Pre-Existing Bugs

Run the final reproducer on the relevant baseline before classifying scope:

- Fails on `master` at `<sha>` and passes on `<sha>^`: regression introduced by `<sha>`.
- Fails on `master` and also fails on `REL_18_STABLE` and `REL_17_STABLE`: pre-existing bug needing backpatch evaluation.
- Fails on a proposed patch and fails identically on the unpatched parent commit: pre-existing limitation, not a regression introduced by the patch.

Record runtime reproduction separately from source-inspection scope. Seeing similar code on `REL_17_STABLE` suggests exposure, while executing the reproducer on a built `REL_17_STABLE` server proves it.
