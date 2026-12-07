# Subtransactions and MultiXact pitfalls

Avoid subtransactions in high-TPS OLTP code paths. They look harmless in application frameworks and PL/pgSQL functions, but they create severe lock cliffs under load.

## Where hidden subtransactions come from

A subtransaction starts whenever a transaction creates a partial rollback boundary:
- Explicit SQL `SAVEPOINT sp_name` / `ROLLBACK TO SAVEPOINT sp_name`.
- Nested ORM transaction blocks, such as nested `transaction.atomic()` in Django or `transaction(requires_new: true)` in Rails ActiveRecord.
- Every `BEGIN ... EXCEPTION WHEN ... END` block in a PL/pgSQL function or trigger.

Each subtransaction that performs a write (or takes a row lock) consumes its own transaction ID (`subxid`).

## Why subtransactions stall production

1. **The 64-subxid `PGPROC` overflow cliff (not nesting depth):** Each backend caches at most 64 `subxid` values in its shared-memory `PGPROC` array. A sequential loop of 65 `SAVEPOINT` -> write -> `RELEASE SAVEPOINT` blocks has nesting depth 1, yet every subcommitted write savepoint keeps its `subxid` slot until top-level `COMMIT` or `ROLLBACK`. Before a backend overflows those 64 entries, rolling back a savepoint pops and frees its cached `subxid` slot. Once the cache overflows (`subxidStatus.overflowed`), the overflow state persists until top-level `COMMIT` or `ROLLBACK`, even if later savepoints roll back.
2. **`LWLock:SubtransSLRU` contention:** Overflow does not force every tuple visibility check into `pg_subtrans`. Only visibility checks for XIDs inside a snapshot's active window that cannot be resolved from the non-overflowed array must look up parent XIDs in the `pg_subtrans` SLRU cache. Under high TPS with concurrent writers, those lookups queue on `LWLock:SubtransSLRU` (and `LWLock:SubtransBuffer` during SLRU I/O waits) and throughput collapses.
3. **Standby and replica degradation (`KnownAssignedXids` overflow):** Hot standbys reconstruct snapshots from WAL using `KnownAssignedXids`. When primary transactions overflow their 64-subxid cache (or long-running primary transactions overlap with heavy subtransaction traffic and overflow `KnownAssignedXids`), standby snapshot checks fall back to repeated `pg_subtrans` SLRU lookups to map subxids to top-level parents. Read-only replicas can suffer severe query stalls and `LWLock:SubtransSLRU` waits even while the primary appears only moderately loaded.
4. **Unexpected `MultiXactId` growth:** Subtransactions combined with row locking (`SELECT ... FOR UPDATE` or `SELECT ... FOR SHARE`) do not invariably allocate a `MultiXactId`. MultiXacts are created when **overlapping lockers** lock the same tuple, for example when multiple concurrent sessions hold `FOR SHARE` / `FOR KEY SHARE`, or when a top-level transaction and its own subtransaction both lock the same row. Heavy overlapping locks drive contention in `MultiXactOffset` and `MultiXactMember` SLRUs.

## Schema and query fixes

### Replace `SAVEPOINT` upsert loops with bloat-free find-or-insert

Avoid catching `unique_violation` inside a `BEGIN ... EXCEPTION` loop or ORM `SAVEPOINT` retry. Also avoid replacing it with a bare `INSERT ... ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name RETURNING id`: that dummy `UPDATE` writes a dead tuple, generates WAL, and burns a sequence value on every conflict hit even when nothing changed. Even PG 19 `ON CONFLICT DO SELECT` still burns sequence values on conflict because `DEFAULT`/`IDENTITY` evaluates before conflict detection.

On **PG 17 and PG 18**, use a select-first CTE so existing rows trigger zero writes, keeping `ON CONFLICT DO UPDATE` only as the race-safe fallback (see `postgres-query-tuning/references/pagination-and-find-or-insert.md`):

```sql
-- Bad: creates a subtransaction per iteration
-- begin
--   insert into tags (name) values (p_name);
-- exception when unique_violation then
--   select id into v_id from tags where name = p_name;
-- end;

-- Good (PG 17-18): zero subtransactions and zero write bloat on existing rows
with input_val(name) as (
  values ('postgres'::text)
),
existing as (
  select t.id, t.name
  from tags t
  join input_val v using (name)
),
inserted as (
  insert into tags (name)
  select name from input_val
  except
  select name from existing
  on conflict (name) do update
    set name = excluded.name
  returning id
)
select id from existing
union all
select id from inserted;
```

On **PostgreSQL 19+**, native `INSERT ... ON CONFLICT DO SELECT` eliminates dead tuples and dummy `UPDATE` WAL bloat on conflict hits, **but still burns sequence values** because `DEFAULT`/`IDENTITY` evaluates before conflict detection. Use the select-first CTE pattern above when avoiding sequence burn matters too:

```sql
-- Good (PG 19+): zero dummy UPDATE bloat on conflict (still burns sequence values on hit)
insert into tags (name)
values ('postgres')
on conflict (name) do select
returning id;
```

Add `FOR UPDATE` or `FOR SHARE` after `DO SELECT` when the caller must lock the existing row in the same transaction.

### Move checks before DML and disable nested savepoints

- Validate foreign keys, input bounds, and state transitions before writing rather than relying on `BEGIN ... EXCEPTION` rollback paths.
- In Django, pass `savepoint=False` to nested `transaction.atomic(savepoint=False)` calls when partial rollback is not needed.
- Do not wrap `lock_timeout` DDL retries inside a `SAVEPOINT` loop; run each DDL attempt as its own top-level transaction outside any outer `BEGIN`.

## Monitoring SLRU pressure and version changes

Run this read-only catalog query on PG 17+ twice over a fixed interval (for example, 60 seconds apart) and compare **deltas** rather than relying on lifetime totals:

```sql
-- verify: pg17+ (catalog)
select
  name,
  blks_zeroed,
  blks_hit,
  blks_read,
  blks_written,
  flushes,
  truncates
from pg_stat_slru
where name ilike '%subtrans%'
   or name ilike '%multixact%'
order by name;
```

Note: PG 17 renamed `pg_stat_slru.name` values from TitleCase (`'Subtrans'`, `'MultiXactMember'`, `'MultiXactOffset'`) to lowercase (`'subtransaction'`, `'multixact_member'`, `'multixact_offset'`), so keep `ILIKE '%subtrans%'` / `'%multixact%'` to avoid silently returning 0 rows on PG 17–19.

Use interval SLRU deltas together with wait events (`LWLock:SubtransSLRU`, `LWLock:MultiXactOffsetSLRU`, `LWLock:MultiXactMemberSLRU`) and overlapping row-lock inspection to distinguish subtransaction overflow from genuine MultiXact lock sharing: rising `subtransaction` SLRU hits/reads point to `subxid` overflow (on primaries or standbys), while rising `multixact` SLRU activity points to overlapping row lockers.

Version improvements to know:
- **PG 17:** Adds configurable SLRU buffer GUCs. `subtransaction_buffers`, `transaction_buffers`, and `commit_timestamp_buffers` all default to `0` and auto-scale with `shared_buffers`, while `multixact_member_buffers` (default `32` blocks) and `multixact_offset_buffers` (default `16` blocks) use fixed defaults. Larger buffers reduce disk I/O during bursts, but they do **not** raise the 64-slot `PGPROC` cache or remove `LWLock:SubtransSLRU` contention.
- **PG 19:** Introduces **64-bit multixact member offsets** (eliminating 2^32 multixact member exhaustion errors) and adds `pg_get_multixact_stats()` for direct multixact inspection (primary only; errors during recovery and on standbys):

```sql
-- verify: pg19+ (catalog)
select *
from pg_get_multixact_stats();
```
