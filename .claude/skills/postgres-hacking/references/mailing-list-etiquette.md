# Mailing-List Etiquette

Follow PostgreSQL community conventions on `pgsql-hackers` and `pgsql-bugs` so committers and reviewers can read your technical point quickly and apply your patches cleanly.

## Choose the Right Venue

- **`pgsql-hackers`:** Bugs on `master` or unreleased betas/RCs, all patch submissions, code reviews, and design discussions.
- **`pgsql-bugs` (or the Submit Bug form):** Bug reports on released PostgreSQL versions when you are not submitting a patch directly to `pgsql-hackers`.
- **`security@postgresql.org`:** Any plausible privilege or data-boundary security issue, including when released-branch exposure is still uncertain or under investigation (see Security Disclosure below).

## Plain Text Only

PostgreSQL lists expect pure plain-text email:

- Send in **plain text mode** with no HTML part.
- Never use Markdown syntax in an email body: no backticks, no fenced code blocks, no `#` headings, no Markdown tables, and no `[text](url)` links.
- Hard-wrap prose at 72 to 75 columns. Never reflow SQL snippets, terminal output, quoted lines, or URLs.
- Put SQL and decisive output directly in plain text with clean indentation (avoid tabs or non-breaking spaces that break copy-paste).
- Leave one blank line between paragraphs and before your sign-off.

## Quoting, Threading, and Bottom-Posting

Preserve list threading and make replies easy to follow out of context:

- Reply directly to the specific message (preserving `In-Reply-To` and `References` headers) and use **Reply All** so the list plus everyone in `To`/`CC` stays included. Matching the subject line alone breaks threading.
- Precede every quote with the standard attribution line (`On YYYY-MM-DD HH:MM, <reviewer> <address> wrote:`).
- Prefix quoted lines with `>` and keep enough uninterrupted passage to preserve the claim or question you are answering. Trim unrelated text cleanly.
- **Bottom-post or interleave** replies directly beneath each quoted point. Never top-post and never leave the entire unedited thread quoted below your signature.

## Brevity and Technical Precision

Keep messages tight and hacker-to-hacker:

- Lead with the conclusion, bug mechanism, review verdict, or summary of changes in the new patch revision.
- State each technical fact once. Do not repeat the same explanation across the intro, reproducer notes, patch summary, and commit message.
- As a practical community convention, keep reviews and follow-ups brief (roughly 80 to 200 words of prose) and new bug reports concise (roughly 120 to 250 words plus a minimal inline reproducer); write more when a complex root cause or design discussion needs it.
- State exact tested facts: branch, short commit hash, patch version (`v3`, `0001`), build options (such as assertions), and the exact test suites you ran.
- Do not paste SHA-256 digests, redundant full `.patch` filenames, or massive raw test logs into the email body. Attach only the reviewed patch files.

## Commits and Reference URLs

Practical community conventions for readable plain-text references (not rigid upstream mandates):

- Cite PostgreSQL Git commits by short hash (commonly 9 to 11 hex characters, for example `a1b2c3d4e5`, or another unambiguous short prefix) rather than long gitweb or GitHub commit URLs.
- When external URLs are needed (another thread, CommitFest entry, documentation page, or external issue), a common style is numbering them `[1]`, `[2]` in order of first use in prose and listing the full URLs at the bottom before your sign-off so long links do not break line wrapping.

Example structure:

```text
On 2026-10-14 09:12, <reviewer> <address> wrote:
> Does v2 still fail when the table is partitioned?

Yes, I reproduced the same assertion failure on master at a1b2c3d4e5
with a hash-partitioned table. The attached v3 extends the check in
foo.c and adds a regression test in [1].

Tested on master (a1b2c3d4e5) with -Dcassert=true: regress and
isolation suites pass.

[1] https://commitfest.postgresql.org/patch/12345/

Regards,
<sender>
```

## Prior-Work Duplicate Check

Before posting a new bug report or patch, verify nobody already reported or fixed it:

1. Search `pgsql-hackers` and `pgsql-bugs` archives by symptom, error message, function name, and subsystem (including renamed or split threads).
2. Inspect the **live open CommitFest page** (`https://commitfest.postgresql.org/<cf_id>/`) directly by keyword. Do not rely only on `postgresql.org/search`, which lags behind recent posts and CommitFest additions.
3. Fetch and check current Git history on `master` and affected `REL_XX_STABLE` branches.
4. Read the full flat thread and newest attachments of any matching discussion before deciding whether to start a new thread or reply to the existing one.

## Thread Etiquette

- **Do not speak for an active patch author.** If a committer just asked design or status questions directed at an active author within the last few workdays, wait for the author to answer instead of jumping in on their behalf.
- **Frame your role upfront.** When joining an existing thread for the first time as a reviewer or tester, state that role in your first sentence rather than replying cold with "Agreed." or "Yes."
- **Deliver concrete value.** Post when you have compiled-server test results, a minimal reproducer, a code review finding, or a tested patch. Avoid noise replies that merely restate the thread.

## Security Disclosure

Before posting a bug that might cross a privilege or data boundary:

1. Check the [PostgreSQL Security Policy](https://www.postgresql.org/support/security/) and evaluate privilege boundaries: can an unprivileged user read unauthorized data, escalate privileges, bypass RLS/ACLs, or execute arbitrary code?
2. Ordinary development bugs with no security boundary impact follow the public `pgsql-hackers` or `pgsql-bugs` path; not every crash, wrong result, or assertion failure is a security vulnerability.
3. Route any plausible privilege or data-boundary security issue privately to `security@postgresql.org`, including when released-branch exposure is still uncertain or under investigation. Keep reproducers, patches, and discussions private while triage is open.
4. Post publicly on `pgsql-hackers` only for ordinary non-security bugs, or after the security team explicitly clears public disclosure. Once an issue is in private triage with `security@postgresql.org`, never publish on `pgsql-hackers` based solely on your own confirmation that it affects only unreleased branches.
