# Build and Test Suites

Build PostgreSQL with assertions enabled from the start so internal invariant violations fail loudly instead of silently corrupting state.

## Assertion Builds

Use Meson on PG 16+ (the primary upstream build system) or autotools when matching an older branch or packaging layout.

### Meson (Recommended)

```bash
meson setup build \
  --prefix="$PWD/inst" \
  -Dbuildtype=debugoptimized \
  -Dcassert=true \
  -Dtap_tests=enabled \
  -Dinjection_points=true

ninja -C build
ninja -C build install
```

Enable `-Dinjection_points=true` whenever writing or running deterministic concurrency and crash-recovery tests. On macOS, pass `-Dextra_include_dirs` / `-Dextra_lib_dirs` if Homebrew OpenSSL, ICU, or Readline sit in `/opt/homebrew`.

### Autotools

```bash
./configure \
  --prefix="$PWD/inst" \
  --enable-cassert \
  --enable-debug \
  --enable-tap-tests \
  --enable-injection-points \
  CFLAGS="-O2 -g"

make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
make install
```

Verify the exact binary you invoke rather than relying on `PATH` or a directory name:

```bash
"$PWD/inst/bin/postgres" --version
"$PWD/inst/bin/psql" --version
```

## Disposable Clusters

Run every investigation against an isolated cluster in a private `mktemp -d` scratch directory with its own worker-specific port and Unix socket directory. Enable `set -euo pipefail` so an `initdb` failure stops before `pg_ctl` runs:

```bash
set -euo pipefail
WORKDIR=$(mktemp -d "${TMPDIR:-/tmp}/pg-hack.XXXXXX")
PGDATA="$WORKDIR/data"
PGSOCK="$WORKDIR/sock"
PGLOG="$WORKDIR/pg.log"
# Pick a worker-specific unused port (override PGPORT per worker if running in parallel)
PGPORT="${PGPORT:-$((55000 + ($$ % 5000)))}"

mkdir -p "$PGSOCK"
"$PWD/inst/bin/initdb" -D "$PGDATA" --no-locale --encoding=UTF8
"$PWD/inst/bin/pg_ctl" -D "$PGDATA" -l "$PGLOG" \
  -o "-p $PGPORT -k $PGSOCK -c listen_addresses=''" start

"$PWD/inst/bin/psql" -X -h "$PGSOCK" -p "$PGPORT" -d postgres -c "select version();"
```

Stop only the server you started, then remove the scratch directory:

```bash
"$PWD/inst/bin/pg_ctl" -D "$PGDATA" stop -m fast
rm -rf "$WORKDIR"
```

Never run `pkill postgres` or `killall`, which can terminate unrelated clusters or test runs on the same host.

## Choosing the Right Test Suite

Match the test suite to the failure mode:

- **Regression (`regress`):** Single-session SQL semantics, planner choices, executor results, DDL behavior, and error messages. Fast and deterministic.
- **Isolation (`isolation`):** Multi-session concurrency, locking, snapshots, MVCC visibility, and cross-session cache invalidation. Uses explicit step permutations instead of timing assumptions.
- **TAP (`perl` / `prove`):** Multi-process orchestration, server restarts, crash recovery, WAL replay, streaming/logical replication, `pg_dump`, `pg_upgrade`, and CLI tools.

### Running Focused vs Full Suites

Run targeted checks while iterating, then run full affected suites before finalizing a patch. Name the exact suites you ran in your report instead of calling a subset `check-world`.

```bash
# Meson: setup, full schedules, single TAP test, and combined suites
meson test -C build --suite setup
meson test -C build regress/regress
meson test -C build isolation/isolation
meson test -C build recovery/027_stream_regress
meson test -C build --suite regress --suite isolation

# Autotools: self-contained regression test (check-tests, not check) and single TAP test
make -C src/test/regress check-tests TESTS="boolean"
make -C src/test/recovery check PROVE_TESTS="t/027_stream_regress.pl"

# Single isolation spec against your running disposable server (Meson build path shown;
# under autotools the binary is src/test/isolation/pg_isolation_regress)
./build/src/test/isolation/pg_isolation_regress \
  --bindir="$PWD/inst/bin" \
  --inputdir=src/test/isolation \
  --outputdir="$WORKDIR/iso_out" \
  --host="$PGSOCK" --port="$PGPORT" \
  deadlock-simple
```

Do not pass `TESTS=...` to `make -C src/test/regress check` or `make -C src/test/isolation check`: both `check` targets run their full schedules and ignore `TESTS`. Tests that rely on shared regression fixtures (such as `join`) fail on a fresh database unless you include their prerequisites from `src/test/regress/parallel_schedule` for your branch (for example, `TESTS="test_setup create_index create_misc join"`). For a single regression test under Meson, run `build/src/test/regress/pg_regress` with `--bindir`, `--dlpath=build/src/test/regress` (so `test_setup` can load `regress.so`), `--inputdir=src/test/regress`, `--outputdir`, `--host`, and `--port` against your disposable server (or pass a custom schedule). Report the exact target you actually ran.

## Registering New Tests

Register every new test file where the build system expects it, or Meson and autotools runs will silently skip it:

- **Core regression (`src/test/regress/`):** Add the test name to `src/test/regress/parallel_schedule`. Its `meson.build` reads `parallel_schedule` directly.
- **Core isolation (`src/test/isolation/`):** Add the spec name to `src/test/isolation/isolation_schedule`. Its `meson.build` reads `isolation_schedule` directly.
- **`contrib/` and `src/test/modules/`:** Update both the module `Makefile` (`REGRESS =` or `ISOLATION =`) and `meson.build` (`'regress': {'sql': [...]}` or `'isolation': {'specs': [...]}`).
- **TAP tests:** List the test in the directory's `meson.build` under `'tap': {'tests': [...]}`. In `Makefile`, ensure `TAP_TESTS = 1` (PGXS) or a `check` target invoking `$(prove_check)` runs `t/*.pl`.
- **New test module directory:** Add the directory to the parent `Makefile` (`SUBDIRS`) and parent `meson.build` (`subdir(...)`).
- **Injection points:** Guard tests that rely on injection points cleanly and note the `-Dinjection_points=true` requirement in your patch submission.

## Style and Hygiene Checks

PostgreSQL enforces strict formatting and header hygiene. Run these checks before generating final patch files:

```bash
# Whitespace and conflict markers
git diff --check

# C formatting on touched files (requires pg_bsd_indent)
src/tools/pgindent/pgindent path/to/touched.c path/to/touched.h

# Perl TAP test formatting (requires perltidy)
src/tools/pgindent/pgperltidy path/to/t/001_test.pl

# Header standalone compilation check (when headers change)
# Meson (PG 19+ only):
ninja -C build headerscheck
ninja -C build cpluspluscheck

# Autotools (all supported branches, including PG 17 and PG 18):
make -s headerscheck
make -s cpluspluscheck
```

Never invoke `src/tools/pginclude/cpluspluscheck` directly, because that standalone script was deleted in PG 17. Native Meson `headerscheck` and `cpluspluscheck` targets exist only on PG 19+. On PG 17 and PG 18, configure an Autoconf build (which generates `src/Makefile.global`) and run `make -s headerscheck` and `make -s cpluspluscheck`, or invoke `src/tools/pginclude/headerscheck [srcdir builddir]` and `src/tools/pginclude/headerscheck --cplusplus [srcdir builddir]` against that Autoconf build directory. Direct `headerscheck` invocation fails against a Meson `build/` directory.

When adding a new C `typedef`, add its name alphabetically to `src/tools/pgindent/typedefs.list` before running `pgindent` so pointer declarations format cleanly (`Foo *bar`, not `Foo * bar`). Check compiler output for zero new warnings across all modified translation units.
