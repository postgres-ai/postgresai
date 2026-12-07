# Zero-Downtime `int4` to `int8` PK/FK Swaps and Type Changes

Running `ALTER TABLE t ALTER COLUMN id TYPE bigint` rewrites the table and every index on `id` under `ACCESS EXCLUSIVE`. On large production tables, replace it with an expand-contract shadow column swap.

## Step-by-Step `int4` to `int8` Primary Key Swap

### 1. Add Shadow Column

For a non-null primary key, add the shadow column with `NOT NULL DEFAULT 0`. On PG 11+, this is metadata-only and sets `pg_attribute.attnotnull = true` right away, so later `ADD PRIMARY KEY USING INDEX` skips the `SET NOT NULL` full-table verification scan (promoting a nullable column instead triggers an `ACCESS EXCLUSIVE` table scan):

```sql
-- run inside client lock_timeout retry loop
alter table events add column id_bigint bigint not null default 0;
```

For **nullable child FKs**, omit `NOT NULL DEFAULT 0` (`event_id_bigint bigint`) so `NULL` rows stay `NULL` and never turn into `0`.

### 2. Install Unconditional Sync Trigger and Backfill in Batches

Install an unconditional trigger copying `NEW.id` into `NEW.id_bigint` on every `INSERT` and `UPDATE` before backfilling. Do **not** guard with `if new.id_bigint = 0`, because that skips nonzero supplied values and cannot distinguish a legitimate `id = 0`:

```sql
create or replace function sync_events_id_bigint()
returns trigger
language plpgsql as $$
begin
  new.id_bigint := new.id;
  return new;
end;
$$;

-- run inside client lock_timeout retry loop (takes SHARE ROW EXCLUSIVE)
create trigger trg_sync_events_id_bigint
  before insert or update on events
  for each row execute function sync_events_id_bigint();
```

Backfill `WHERE id_bigint IS DISTINCT FROM id` in PK-range batches of 200-1,000 rows (~100ms per transaction) with a ~100ms throttle pause between commits ([batched-backfills.md](batched-backfills.md)), using the same unconditional trigger and `IS DISTINCT FROM` filter on child FK tables. Confirm zero mismatched rows in parent and child tables before advancing.

### 3. Build Indexes and Replacement Foreign Keys Concurrently

Outside any transaction on a direct or session-pooled connection, build the new unique PK index and secondary indexes referencing `id`:

```sql
set statement_timeout = 0;
create unique index concurrently idx_events_id_bigint_pk on events (id_bigint);
reset statement_timeout;
```

On child tables referencing `events(id)`, widen the FK column (`event_id_bigint`, preserving nullability), build supporting indexes `CONCURRENTLY`, and add + validate FKs pointing to `events(id_bigint)` (`NOT VALID` -> `VALIDATE CONSTRAINT` in workload lock order).

### 4. Audit `attnum` Bindings and All Column Dependencies Before Swapping

PostgreSQL binds column-specific triggers (`UPDATE OF`, `WHEN`), `CHECK` constraints, views, RLS policies, generated columns, publication column lists, and `REPLICA IDENTITY` indexes to `pg_attribute.attnum` or relation/index OIDs. Renaming `id` -> `id_old` and `id_bigint` -> `id` leaves them bound to `id_old`.

This query finds `UPDATE OF` and `WHEN` triggers (inspect `pg_proc.prosrc` separately for trigger bodies referencing `NEW.id` by name):

```sql
-- verify: pg17+ (catalog)
select
  c.relname as table_name,
  t.tgname as trigger_name,
  t.tgenabled as enabled_state,
  pg_get_triggerdef(t.oid) as trigger_def
from pg_trigger t
join pg_class c on c.oid = t.tgrelid
where not t.tgisinternal
  and (cardinality(t.tgattr::smallint[]) > 0 or t.tgqual is not null)
order by c.relname, t.tgname;
```

Also inventory `CHECK` constraints (`pg_constraint`), views/matviews (`pg_depend`/`pg_rewrite`), RLS policies (`pg_policy`), generated expressions (`pg_attrdef`), publication column lists (`pg_publication_rel.prattrs`), and `REPLICA IDENTITY` (`relreplident`/`indisreplident`). Record `tgenabled` (`O`, `D`, `R`, `A`) and definitions to recreate on the new `id` and compare before dropping `id_old`.

### 5. Atomic Swap Transaction

Preconditions: app and ORM types for `id` must already be 64-bit, and pools must reconnect/flush right after cutover because cached prepared statements returning `id` fail with `"cached plan must not change result type"`.

Run inside one `lock_timeout`-retried transaction. You **must** drop or replace `trg_sync_events_id_bigint` **and** drop `NOT NULL` on `id_old` before `COMMIT` (otherwise inserts fail on missing `NEW.id_bigint` or `id_old NOT NULL`).

```sql
begin;
-- optional: see lock-timeout-and-retries.md for deadlock_timeout grant
set local lock_timeout = '100ms';
lock table events in access exclusive mode;

-- drop old child FKs pointing to events(id) first (or in prior retried txs)
-- alter table event_items drop constraint fk_event_items_event_id;

drop trigger trg_sync_events_id_bigint on events;
alter table events rename column id to id_old;
alter table events rename column id_bigint to id;

-- drop old PK before DROP NOT NULL on id_old
alter table events drop constraint events_pkey;
alter table events add constraint events_pkey primary key using index idx_events_id_bigint_pk;

alter table events alter column id_old drop not null;
alter table events alter column id_old drop default;

-- SERIAL / sequence-default upgrade and ownership move
alter sequence events_id_seq as bigint;
alter sequence events_id_seq owned by events.id;
alter table events alter column id set default nextval('events_id_seq');

-- recreate attnum-bound triggers, CHECKs, policies, or REPLICA IDENTITY on new `id` here
commit;
```

Swap notes:
- **`GENERATED ... AS IDENTITY` alternative:** Replace **both** the `id_old` nullability/default statements and the `SERIAL` sequence statements in the swap transaction above with:
  ```sql
  alter table events alter column id_old drop identity;
  alter table events alter column id_old drop not null;
  alter table events alter column id drop default;
  alter table events alter column id add generated by default as identity (start with 1800000001);
  ```
  Capture sequence allocation state (`last_value`, `is_called`), increment, direction, and bounds under `LOCK TABLE ... IN ACCESS EXCLUSIVE MODE` before dropping identity. Drop identity **before** `DROP NOT NULL`, match the original mode (`BY DEFAULT` vs `ALWAYS`), increment, cache, and direction, widen bounds to `bigint` (`NO MAXVALUE` / `NO MINVALUE`), and set `START WITH` to the next safe value in the sequence direction.
- **Child-table FK cutover:** Swap the child FK column, drop its sync trigger, drop `NOT NULL` (and any default) on the retired `event_id_old` column for required FKs so new child inserts omitting `event_id_old` do not fail with `23502`, and preserve nullability on nullable FKs. For required FKs added with `NOT NULL DEFAULT 0`, also run `ALTER TABLE child ALTER COLUMN event_id DROP DEFAULT;` on the promoted shadow column inside the swap transaction; otherwise inserts omitting the FK column silently insert `0` and fail with `23503` (or link to a bogus `id = 0` row).
- **Optional reverse sync (`id` -> `id_old`):** Install only if legacy readers still read `id_old`. Check both `int4` bounds (`if new.id between -2147483648 and 2147483647 then new.id_old := new.id; end if;`) and end the legacy-reader/rollback window before either bound is crossed.
- **Post-swap smoke check:** Flush pools/prepared statements, then test real parent and child `INSERT`/`UPDATE` writes, including values above `2147483647`.

### 6. Next-Release Cleanup

After verifying traffic and comparing the post-swap object inventory, drop the old trigger function and `id_old` in a later release via `ALTER TABLE events DROP COLUMN id_old` without `CASCADE` ([drop-and-rename-columns.md](drop-and-rename-columns.md)).

## General Type Changes

Use the same shadow-column pattern for any heap-rewriting type change (e.g., `json` -> `jsonb`, narrowing numeric precision). Check heap rewrites and index rebuilds under actual session settings:
- `varchar(N)` -> `varchar(M)` (`M > N`) or `text` is metadata-only; narrowing (`M < N`) rewrites the table.
- `timestamp` -> `timestamptz` avoids a heap rewrite only when no timezone conversion occurs (e.g., session `TimeZone = UTC`), and may still rebuild indexes.
