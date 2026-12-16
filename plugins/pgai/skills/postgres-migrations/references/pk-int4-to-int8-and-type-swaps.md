# Zero-downtime `int4` to `int8` PK/FK swaps and type changes

Running `ALTER TABLE t ALTER COLUMN id TYPE bigint` rewrites the table and every index on `id` under `ACCESS EXCLUSIVE`. On large production tables, replace it with an expand-contract shadow column swap.

## Step-by-step `int4` to `int8` PK swap (ordinary tables only)

**Ordinary tables only:** `CREATE UNIQUE INDEX CONCURRENTLY` and `ADD CONSTRAINT ... PRIMARY KEY USING INDEX` fail on partitioned parents, even after attaching concurrent leaf indexes (`ALTER INDEX ... ATTACH PARTITION`). For partitioned tables, migrate to a new `bigint` partitioned table (dual-write or logical replication cutover) instead.

### 1. Add shadow column

For a non-null PK, add `bigint NOT NULL DEFAULT 0` (metadata-only on PG 11+, sets `attnotnull = true` so `ADD PRIMARY KEY USING INDEX` skips a full-table scan):

```sql
-- run inside client lock_timeout retry loop
alter table events add column id_bigint bigint not null default 0;
```

For **nullable child FKs**, omit `NOT NULL DEFAULT 0` (`event_id_bigint bigint`) so `NULL` stays `NULL`.

### 2. Unconditional sync trigger and batched backfill

Copy `NEW.id` into `NEW.id_bigint` unconditionally on every `INSERT`/`UPDATE` (do **not** guard with `if new.id_bigint = 0`, which breaks nonzero supplied values and legitimate `id = 0`):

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

Backfill `WHERE id_bigint IS DISTINCT FROM id` in PK-range batches of 200-1,000 rows (~100ms/tx) with ~100ms pauses ([batched-backfills.md](batched-backfills.md)), applying the same trigger and filter to child FK tables. Verify zero mismatched rows before advancing.

### 3. Build indexes and replacement FKs concurrently

Outside any transaction on a direct or session-pooled connection, build the unique PK index and secondary indexes:

```sql
set statement_timeout = 0;
create unique index concurrently idx_events_id_bigint_pk on events (id_bigint);
reset statement_timeout;
```

On child tables, widen FK columns, build supporting indexes `CONCURRENTLY`, and add + validate replacement FKs (`NOT VALID` -> `VALIDATE CONSTRAINT` in workload lock order).

### 4. Audit `attnum` bindings and validate `CHECK`s before cutover

Column-specific triggers (`UPDATE OF`, `WHEN`), `CHECK` constraints, views, RLS policies, generated columns, publication column lists, and `REPLICA IDENTITY` indexes bind to `pg_attribute.attnum` or OIDs, staying on `id_old` after rename.

Find `UPDATE OF` and `WHEN` triggers (inspect `pg_proc.prosrc` separately for `NEW.id` references):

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

Also inventory `CHECK`s (`pg_constraint`), views/matviews (`pg_depend`/`pg_rewrite`), RLS policies (`pg_policy`), generated expressions (`pg_attrdef`), publication columns (`pg_publication_rel.prattrs`), and `REPLICA IDENTITY`, recording `tgenabled` (`O`/`D`/`R`/`A`).

**Never validate `CHECK` constraints inside the `ACCESS EXCLUSIVE` cutover:** Add replacement `CHECK`s on `id_bigint` **before** cutover with `NOT VALID` and run `VALIDATE CONSTRAINT` under `SHARE UPDATE EXCLUSIVE` (they stay on the column across rename), or add `NOT VALID` in cutover and run `VALIDATE CONSTRAINT` **after `COMMIT`**. Adding a default-validated `CHECK` inside cutover scans the full table while blocking reads and writes.

### 5. Atomic swap transaction

Preconditions: app/ORM types for `id` are 64-bit, and pools will reconnect/flush after cutover (`"cached plan must not change result type"`). Drop `trg_sync_events_id_bigint` and `NOT NULL` on `id_old` before `COMMIT`:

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

-- recreate attnum-bound triggers, policies, or REPLICA IDENTITY on new `id` here
-- any CHECK added here MUST be NOT VALID (run VALIDATE CONSTRAINT after COMMIT)
commit;
```

Swap notes:
- **`GENERATED ... AS IDENTITY`:** Capture `last_value`, `is_called`, increment, direction, cache, and bounds under `ACCESS EXCLUSIVE`, then replace the `id_old` nullability/default and `SERIAL` lines above with:
  ```sql
  alter table events alter column id_old drop identity;
  alter table events alter column id_old drop not null;
  alter table events alter column id drop default;
  alter table events alter column id add generated by default as identity (start with 1800000001);
  ```
  Drop identity before `DROP NOT NULL`, match `BY DEFAULT`/`ALWAYS`, increment, cache, and direction, widen bounds to `bigint` (`NO MAXVALUE`/`NO MINVALUE`), and set `START WITH` to the next safe value.
- **Child FK cutover:** Swap the child column, drop its trigger, drop `NOT NULL`/default on retired required `event_id_old` (avoids `23502`), keep nullability on nullable FKs, and run `ALTER TABLE child ALTER COLUMN event_id DROP DEFAULT;` on promoted required shadow FKs (otherwise omitted inserts write `0` and fail `23503`).
- **Optional reverse sync (`id` -> `id_old`):** Only for legacy readers; guard `between -2147483648 and 2147483647` and retire before crossing bounds.
- **Post-swap check:** Flush pools/prepared statements; test parent and child writes above `2147483647`.

### 6. Next-release cleanup

Compare post-swap objects, then drop the old trigger function and `id_old` in a later release via `ALTER TABLE events DROP COLUMN id_old` without `CASCADE` ([drop-and-rename-columns.md](drop-and-rename-columns.md)).

## General type changes

Use the same shadow-column pattern for heap-rewriting type changes (`json` -> `jsonb`, narrowing numeric). Check actual session settings: `varchar(N)` -> `varchar(M)` (`M > N`) or `text` is metadata-only (narrowing rewrites); `timestamp` -> `timestamptz` avoids heap rewrite only with no timezone conversion (e.g., `TimeZone = UTC`), and may still rebuild indexes.
