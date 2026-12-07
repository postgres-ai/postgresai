# Committer-Ready Patches

Deliver minimal, clean, well-tested patches that a PostgreSQL committer can read, verify, and apply with minimal rework.

## Scope and Test Proof

- Keep **one independently actionable defect per patch**. Split refactors, test cleanups, or separate bug fixes into distinct patches in a series (`0001`, `0002`, ...).
- Avoid unrelated formatting changes or drive-by edits outside the lines your fix requires.
- Add a focused native test (`regress`, `isolation`, or `TAP`) and prove both sides:
  1. **Red:** Run the new test against the unpatched base and confirm it fails for the exact defect you are fixing.
  2. **Green:** Apply the fix and confirm the new test passes along with the full affected suites.
- Isolate the new mechanism. For example, when fixing a missing cache invalidation dependency, ensure the test triggers only the missing path rather than an already-covered invalidation trigger.

For cache, ownership, or lifetime fixes, audit partial construction, error cleanup, transaction and subtransaction abort, reentry, and cross-session invalidation before formatting the patch.

## Formatting Patches with `git format-patch`

Fetch the latest official upstream branch head first, rebase cleanly onto it, and record the exact base commit SHA:

```bash
git fetch upstream
git rebase upstream/master
BASE_SHA=$(git rev-parse upstream/master)

# First submission (v1); increment -v N on each revision
git format-patch -v 1 --base="$BASE_SHA" "$BASE_SHA"..HEAD
```

This creates numbered files such as `v1-0001-Fix-null-handling-in-foo.patch`.

Verify the full ordered attachment set on a clean worktree before sending:

```bash
TESTED_SHA=$(git rev-parse HEAD)
git worktree add ../clean-apply "$BASE_SHA"
git -C ../clean-apply am /path/to/v1-*.patch

# Exits non-zero on any drift: proves the applied patch series matches the tested commit
git -C ../clean-apply diff --exit-code "$TESTED_SHA" HEAD
```

Apply the entire ordered series (`v1-*.patch`), not just `0001`, and compare the resulting `HEAD` tree directly against `$TESTED_SHA` using `git diff --exit-code` (or assert matching tree IDs with `git rev-parse "$TESTED_SHA^{tree}"` and `git -C ../clean-apply rev-parse HEAD^{tree}`) so automation fails on any drift. Running bare `git diff` inside `../clean-apply` only checks unstaged edits and stays empty even when `0002+` are missing. Confirm zero diff, a warning-free build, and passing focused and full affected suites, then remove the temporary worktree (`git worktree remove ../clean-apply`).

## Backbranch Files and `cfbot` Naming Rules

The PostgreSQL CommitFest bot (`cfbot`) automatically picks up the **last message** in a thread that has an attachment ending in `.patch` or `.diff` (optionally compressed or archived) and applies every matching file, sorted by filename, to `master`.

Follow these naming rules so `cfbot` keeps testing `master` cleanly:

- **Backbranch adaptations:** Supply separate backbranch patches only for branches where the `master` series does not apply cleanly or needs code adjustments.
- **Attach them in the same message as the `master` series** with a `.txt` suffix, for example `v3-0001-Fix-foo-REL_18.patch.txt`. Never post backbranch `.patch` files alone in a follow-up message, and never bundle them inside a `.tar.gz` or `.zip` archive.
- **Third-party review diffs on someone else's CommitFest thread:** Prefix your attachment with `nocfbot-` (such as `nocfbot-test-case.diff`) or use a `.txt` suffix. `cfbot` skips files starting with `nocfbot`, preserving the original author's patch set.
- State clearly in the email body which attachment applies to which branch.

## Commit Message Format

Write the commit message as a concise proposal (committers edit it before pushing):

```text
Fix missing cache invalidation in ALTER FOO

When ALTER FOO updates bar, it did not register a syscache invalidation
for dependent baz entries. Sessions with warmed caches continued using
the stale definition until reconnect.

Add the missing CacheInvalidateRelcache() call and an isolation test
covering a warmed concurrent session.

Reported-by: ...
Discussion: https://postgr.es/m/<Message-ID>
Backpatch-through: 17
```

Guidelines:

- **Subject:** 64 characters or fewer, imperative mood, no trailing period.
- **Body:** 1 to 2 short paragraphs (~4 to 10 lines for a standard bug fix) explaining the root cause and why this fix is right. Skip line-by-line narration of the diff.
- **Trailers:** Include `Discussion: https://postgr.es/m/<Message-ID>` and `Backpatch-through:` naming the oldest affected supported branch (omit `Backpatch-through:` for `master`-only features).
- **Credits:** Include `Author:`, `Reviewed-by:`, `Tested-by:`, and `Reported-by:` lines only for verified contributors who actually did that work.

## Documentation and Catalog Checks

- Update SGML documentation (`doc/src/sgml/`) whenever user-visible behavior, SQL syntax, system views, or GUCs change.
- Verify the docs build cleanly:

```bash
# Meson
ninja -C build docs

# Autotools
make -C doc/src/sgml html
```

- If your patch changes system catalog layouts, `pg_proc.dat` entries, or binary catalog representations, note in the thread that a `catversion` bump (`CATALOG_VERSION_NO` in `src/include/catalog/catversion.h`) will be needed at commit time (committers usually bump it themselves to avoid merge conflicts).

## CommitFest Hygiene

- Register new feature patches or unfixed bugs needing review in the **currently Open** CommitFest, never in the `In Progress` one. Use the Drafts CommitFest for work not yet ready for review.
- Bug fixes for released branches do not strictly require a CommitFest entry, though adding one gives automated cross-platform `cfbot` coverage.
- Move status accurately: `Needs review`, `Waiting on Author`, or `Ready for Committer`. Only a reviewer who actually read the code, built the patch, and ran tests should set `Ready for Committer`, stating the commit SHA, build status, suites run, and docs check in the email.
- Check `https://cfbot.cputube.org/` shortly after posting to confirm clean apply and CI green across Linux, macOS, and Windows.
- Verify CommitFest status and Git commit history separately, because a CommitFest entry can lag behind an actual commit or revert.
- Plan around minor release and RC wraps, which happen on the Monday before the Thursday release date.
