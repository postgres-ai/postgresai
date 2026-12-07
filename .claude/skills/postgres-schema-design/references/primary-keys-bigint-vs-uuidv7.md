# Primary keys: BIGINT identity vs UUIDv7

Pick the primary key type once at `CREATE TABLE` time. Changing a primary key on a large production table requires an expand-contract migration across every referencing foreign key.

## When to use a `BIGINT` identity key

Use a 64-bit identity column as the default primary key for OLTP tables:

```sql
create table orders (
  id bigint generated always as identity primary key,
  customer_id bigint not null,
  created_at timestamptz not null default now()
);
```

Key properties for internal keys:
- **Size:** 8 bytes per key (half the size of `uuid`). Unrelated PostgreSQL secondary indexes store their indexed columns plus a 6-byte heap TID (`ctid`), not the primary key. Smaller PKs shrink the PK index itself, every referencing FK column and FK index, and composite indexes that include the PK.
- **Sequential B-tree inserts:** Monotonic values append to the rightmost leaf page, keeping B-tree density high and WAL full-page writes low.
- **Headroom:** Signed `bigint` reaches 9.22e18, avoiding sequence exhaustion in practice.
- **Safety over `SERIAL`:** `GENERATED ALWAYS AS IDENTITY` is SQL standard and blocks accidental manual ID inserts unless the query specifies `OVERRIDING SYSTEM VALUE`.

## Why to avoid `SERIAL` and `int4`

- **`int4` (`integer`, `serial`) overflows at 2,147,483,647.** Deleted rows and rolled-back inserts still consume sequence values. High-churn tables hit the limit far earlier than row counts suggest.
- **`SERIAL` has ownership and permission quirks.** Copying a table with `LIKE` or granting `INSERT` requires separate sequence `USAGE` permissions in older setups, and `SERIAL` silently allows manual inserts that fall out of sync with the sequence.

## When to use `UUIDv7` (PG 18+ native)

Use `uuid` when keys must be globally unique across shards, generated safely in distributed writers, or exposed in URLs without revealing row counts. Store UUIDs in the native 16-byte `uuid` type rather than `text` (which costs 37-40 bytes with varlena header).

On **PostgreSQL 18+**, generate time-ordered UUIDv7 values natively with `uuidv7()`:

```sql
create table api_events (
  id uuid primary key default uuidv7(),
  tenant_id bigint not null,
  created_at timestamptz not null default now()
);
```

`uuidv7()` vs random `uuidv4` (`gen_random_uuid()`):
- **Random `uuidv4` hurts hot tables:** Inserts scatter across leaf pages; once the index exceeds `shared_buffers`, inserts drive random reads, 50/50 page splits, bloat, and heavy post-checkpoint WAL full-page writes.
- **Time-ordered `uuidv7()` preserves locality:** 48 leading Unix millisecond bits plus sub-millisecond monotonicity keep inserts near the right edge of the B-tree, close to `bigint` locality with global uniqueness.
- **Timestamp extraction:** On **PG 17**, `uuid_extract_timestamp(uuid)` supports **UUIDv1 only** and returns `NULL` for UUIDv7. **PG 18+** adds UUIDv7 support to `uuid_extract_timestamp()` alongside native `uuidv7()`.
- **Privacy note:** UUIDv7 embeds creation time in the ID. If creation timestamps must stay hidden from external callers, keep `BIGINT` identity as the internal `PRIMARY KEY` and expose a separate `uuidv4` (`gen_random_uuid()`) public identifier with a `UNIQUE` index.

### PG 17 workaround for UUIDv7

If you run PG 17 and need server-side UUIDv7 before upgrading to PG 18, generate UUIDv7 in the application layer (preferred) or use a pure SQL helper function. Note that this SQL helper is millisecond-ordered only and does not provide PG 18's sub-millisecond monotonicity within the same millisecond:

```sql
create or replace function uuid_generate_v7() returns uuid
language sql volatile as $$
  select encode(
    set_bit(set_bit(
      overlay(
        uuid_send(gen_random_uuid())
        placing substring(int8send(floor(extract(epoch from clock_timestamp()) * 1000)::bigint) from 3)
        from 1 for 6
      ),
      52, 1),
    53, 1),
    'hex'
  )::uuid;
$$;
```

## Detect `int2` and `int4` primary key overflow risk

Run this read-only catalog query to find single-column `int2` or `int4` primary keys and owned sequence capacity without scanning table data. Unallocated or freshly restarted sequences have `pg_sequences.last_value IS NULL`, so `remaining_allocations` and `pct_used` return `NULL` (inspect `SELECT last_value, is_called FROM <seq>` directly):

```sql
-- verify: pg17+ (catalog)
with single_pk as (
  select
    i.indrelid as table_oid,
    n.nspname as schema_name,
    c.relname as table_name,
    c.relpages,
    a.attnum,
    a.attname as pk_column,
    t.typname as data_type,
    case t.typname when 'int2' then 32767::bigint when 'int4' then 2147483647::bigint end as type_max,
    case t.typname when 'int2' then -32768::bigint when 'int4' then -2147483648::bigint end as type_min
  from pg_index i
  join pg_class c on c.oid = i.indrelid
  join pg_namespace n on n.oid = c.relnamespace
  join pg_attribute a
    on a.attrelid = i.indrelid
   and a.attnum = (string_to_array(i.indkey::text, ' ')::smallint[])[1]
  join pg_type t on t.oid = a.atttypid
  where i.indisprimary
    and i.indnkeyatts = 1
    and t.typname in ('int2', 'int4')
    and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
),
seq_state as (
  select
    pk.*,
    seq.relname as sequence_name,
    ps.seqstart as start_value,
    ps.seqincrement as increment_by,
    ps.seqmin as seq_min,
    ps.seqmax as seq_max,
    coalesce(has_sequence_privilege(seq.oid, 'SELECT,USAGE'), false) as can_read,
    case
      when seq.oid is not null and has_sequence_privilege(seq.oid, 'SELECT,USAGE')
      then pg_sequence_last_value(seq.oid)
    end as last_value
  from single_pk pk
  left join (
    pg_depend d
    join pg_class seq on seq.oid = d.objid and seq.relkind = 'S'
    join pg_sequence ps on ps.seqrelid = seq.oid
  ) on d.classid = 'pg_class'::regclass
   and d.refclassid = 'pg_class'::regclass
   and d.refobjid = pk.table_oid
   and d.refobjsubid = pk.attnum
   and d.objsubid = 0
   and d.deptype in ('a', 'i')
)
select
  s.schema_name, s.table_name, s.pk_column, s.data_type,
  s.sequence_name, s.increment_by, s.last_value,
  b.eff_limit as effective_limit,
  r.remaining_allocations,
  case
    when not s.can_read or s.last_value is null then null
    when c.total_allocations = 0 then 100.00
    else round(100.0 * greatest(0, c.total_allocations - r.remaining_allocations) / c.total_allocations::numeric, 2)
  end as pct_used
from seq_state s
cross join lateral (
  select
    case when s.increment_by > 0 then least(s.seq_max, s.type_max)
         when s.increment_by < 0 then greatest(s.seq_min, s.type_min)
         else s.type_max end as eff_limit,
    case when s.increment_by > 0 then greatest(least(s.start_value, coalesce(s.last_value, s.start_value)), greatest(s.seq_min, s.type_min))
         when s.increment_by < 0 then least(greatest(s.start_value, coalesce(s.last_value, s.start_value)), least(s.seq_max, s.type_max)) end as eff_start
) b
cross join lateral (
  select
    case
      when not s.can_read or s.last_value is null then null
      when s.increment_by > 0 and b.eff_limit >= b.eff_start then ((b.eff_limit - b.eff_start) / s.increment_by) + 1
      when s.increment_by < 0 and b.eff_start >= b.eff_limit then ((b.eff_start - b.eff_limit) / (-s.increment_by)) + 1
      else 0::bigint
    end as total_allocations
) c
cross join lateral (
  select
    case
      when not s.can_read or s.last_value is null then null
      when s.increment_by > 0 then greatest(0::bigint, (b.eff_limit - s.last_value) / s.increment_by)
      when s.increment_by < 0 then greatest(0::bigint, (s.last_value - b.eff_limit) / (-s.increment_by))
    end as remaining_allocations
) r
order by pct_used desc nulls last, s.relpages desc;
```

Alert when `pct_used` passes 50% (or `remaining_allocations` drops below runway). Inspect `NULL` rows directly (`SELECT last_value, is_called FROM <seq>`), since `last_value` is `NULL` for unallocated sequences, after `ALTER SEQUENCE ... RESTART WITH <n>` (where `start_value` stays unchanged), and for unowned/unreadable sequences. Plan the `int4` to `int8` expand-contract migration before 70%.
