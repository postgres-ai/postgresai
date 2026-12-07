---
name: postgres-hacking
description: >-
  Build PostgreSQL from source with Meson or autotools and assertions (or ASan/UBSan),
  write and run regress/isolation/TAP tests and injection points, create minimal bug
  reproducers, hunt core bugs on master and stable branches, format committer-ready
  patches with pgindent for cfbot and CommitFest, and follow pgsql-hackers mailing-list
  etiquette. Use when asked to "review this PostgreSQL patch", check "which stable
  PostgreSQL branches are affected", "draft a pgsql-hackers reply", debug a PostgreSQL
  assertion failure, or prepare a core patch.
license: Apache-2.0
---

# PostgreSQL core hacking

Workflow for PostgreSQL core work on `master` and stable branches (PG 17, 18, 19): source builds, bug investigation, patch authoring or review, test suites, and mailing-list posts.

## Never generate

- **`pg_sleep()` synchronization in concurrency tests.** Use isolation specs (`src/test/isolation`) or injection points instead.
- **Validation on non-assert builds.** Always test core fixes and bug investigations with `-Dcassert=true` or `--enable-cassert`.
- **Standalone `src/tools/pginclude/cpluspluscheck` commands.** Deleted in PG 17; use Autoconf `make -s cpluspluscheck`, `headerscheck --cplusplus`, or PG 19+ `ninja -C build cpluspluscheck`.
- **Unapproved active security triage details on `pgsql-hackers`.** Keep private-triage details off public lists until the security team clears disclosure.
- **HTML mail, Markdown formatting, or top-posted replies on PostgreSQL lists.** Send plain text, quote selectively, and reply inline or at the bottom.
- **`pkill postgres` or `killall`.** Stop only servers you started via `pg_ctl stop -D <datadir>`.

## Hard rules

- **Pin exact binaries and commits.** Record the full Git commit SHA and verify `postgres --version`; never infer version from a directory name.
- **Isolate every cluster.** Use disposable data directories, unique ports, and private socket directories.
- **Prove every fix red and green.** A new native test must fail on the unfixed tree for the intended mechanism and pass with the patch applied.
- **Test the baseline before blaming a patch.** Run failing schedules on the unpatched parent commit so pre-existing defects are not misclassified as regressions.
- **Keep patches minimal and single-purpose.** Put one actionable defect per patch, run `pgindent`, and avoid unrelated reformatting.
- **Protect cfbot on active threads.** Suffix backbranch files with `.patch.txt` alongside `master`, and prefix third-party review diffs with `nocfbot-` so cfbot keeps the author's series.
- **Check prior work before posting.** Search `pgsql-hackers`, `pgsql-bugs`, Git history, and the live open CommitFest page (`postgresql.org/search` lags behind recent posts).
- **Prefer short commit hashes on lists.** Cite short Git hashes and numbered URLs rather than raw gitweb URLs.
- **Route security issues privately.** Send ordinary bugs publicly, and send plausible privilege or data-boundary security issues to `security@postgresql.org`, including when released-branch exposure is uncertain.

## Reference guide

Load only the references for your current step. When submitting a patch and mailing-list email together, read [build-and-test-suites.md](references/build-and-test-suites.md), [committer-ready-patches.md](references/committer-ready-patches.md), and [mailing-list-etiquette.md](references/mailing-list-etiquette.md); also read [minimal-reproducers.md](references/minimal-reproducers.md) for concurrency races, injection points, or bug reproducers.

| Decision or Symptom | Reference |
|---|---|
| Need an assertion build (Meson or autotools), disposable cluster, regress/isolation/TAP runner or registration, `pgindent`, or `headerscheck` / `cpluspluscheck` | [build-and-test-suites.md](references/build-and-test-suites.md) |
| Need a deterministic reproducer, concurrency test without `pg_sleep()` (isolation specs or injection points), warmed vs fresh cache check, or clean-cluster baseline check (read alongside `build-and-test-suites.md`, `committer-ready-patches.md`, and `mailing-list-etiquette.md` for patch submissions) | [minimal-reproducers.md](references/minimal-reproducers.md) |
| Hunting core bugs via commit review, metamorphic or differential queries, `wal_consistency_checking`, sanitizers, static analysis, or doc checks | [bug-hunting-methods.md](references/bug-hunting-methods.md) |
| Formatting minimal patches (`git format-patch`), cfbot backbranch/review naming, commit messages, SGML docs, or CommitFest updates (also load `mailing-list-etiquette.md` and `build-and-test-suites.md` for patch + email) | [committer-ready-patches.md](references/committer-ready-patches.md) |
| Drafting plain-text `pgsql-hackers` or `pgsql-bugs` emails, citing commits, checking duplicates, or handling security disclosure (also load `committer-ready-patches.md` when attaching patches) | [mailing-list-etiquette.md](references/mailing-list-etiquette.md) |

## Quick workflow

1. **Establish the target.** Fetch the official PostgreSQL remote, check out a clean worktree (`master` or `REL_XX_STABLE`), and record the base SHA.
2. **Build with assertions.** Configure Meson or autotools with assertions and TAP tests enabled, then confirm the binary path and version.
3. **Reproduce cleanly.** Reduce the issue to the smallest SQL script, isolation spec, or TAP test and verify on a fresh disposable cluster.
4. **Check baseline and scope.** Run the reproducer on the parent commit and relevant stable branches to separate regressions from pre-existing bugs.
5. **Fix and verify.** Write a minimal fix and native red-to-green test, run `pgindent` and style checks, and run focused plus full affected suites.
6. **Check duplicates and draft.** Check recent list archives and CommitFest, verify clean `git am` apply, and draft a plain-text review or submission. A review ends with the review; send list email only when authorized.
