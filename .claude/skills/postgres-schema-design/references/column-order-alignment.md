# Column Order and Alignment Padding ("Column Tetris")

Column order in `CREATE TABLE` directly affects heap tuple size, table bloat, and cache efficiency. Apply optimal ordering on every new table; do not rewrite existing live tables solely to reorder columns.

## How PostgreSQL Pads Heap Tuples

PostgreSQL aligns column values to CPU word boundaries on 64-bit hardware (`MAXALIGN = 8` bytes). When a smaller fixed-size column precedes a column that requires stricter alignment, PostgreSQL inserts zero-byte padding between them.

Every heap page (8,192 bytes by default) has fixed overhead:
- **Page header (`PageHeaderData`):** 24 bytes once per page.
- **Line pointer (`ItemIdData`):** 4 bytes per tuple.
- **Tuple header (`HeapTupleHeaderData`) + null bitmap:** 23 bytes fixed header, followed immediately by an optional `NULL` bitmap (1 bit per column, present only if at least one column in the row is `NULL`) **before** header alignment. The combined header (`t_hoff`) is then padded up to an 8-byte (`MAXALIGN`) boundary before column data starts (so a row with 1-8 columns and a `NULL` still fits in `23 + 1 = 24` bytes; 9+ columns with a `NULL` push the header to `32` bytes).
- **Tuple allocation on the page:** The stored tuple (header + payload) is rounded up to an 8-byte boundary when allocated on the heap page.

Because every row payload pads to a multiple of 8 bytes, a single-column table of `boolean` (1 byte), `smallint` (2 bytes), `int4` (4 bytes), or `bigint` (8 bytes) fits the exact same number of tuples per 8 KiB page:

```text
floor((8192 - 24) / (4 + 24 + 8)) = 226 tuples per page
```

## Ordering Rule for `CREATE TABLE`

Group fixed-size columns in descending alignment order, then put `uuid` and variable-length (`varlena`) columns last:

1. **8-byte aligned (`typalign = 'd'`):** `bigint`, `timestamptz`, `double precision`, `interval`
2. **4-byte aligned (`typalign = 'i'`):** `integer`, `date`, `real`, `oid`, `macaddr8` (8 bytes wide, 4-byte aligned)
3. **2-byte aligned (`typalign = 's'`):** `smallint`
4. **1-byte aligned (`typalign = 'c'`):** `uuid` (16 bytes, `typalign = 'c'`, no alignment padding needed), `boolean`
5. **Variable-length (`varlena`, `attlen = -1`):** `text`, `jsonb`, `bytea`, `numeric`, `inet`, arrays

Ordering descending (8B -> 4B -> 2B -> 1B -> varlena) eliminates internal padding between fixed columns and lets PostgreSQL access fixed offsets quickly without scanning past variable-length fields.

## Concrete Storage Impact (~28-30% Saved)

Consider a 1-million-row table with alternating small and 8-byte columns:

```sql
-- Poorly ordered: 1M rows ~= 81 MB
create table events_bad (
  id int4 primary key,          -- 4 bytes + 4 bytes padding
  created_at timestamptz,       -- 8 bytes
  is_public boolean,            -- 1 byte  + 7 bytes padding
  modified_at timestamptz,      -- 8 bytes
  verified boolean,             -- 1 byte  + 7 bytes padding
  published_at timestamptz,     -- 8 bytes
  score int2                    -- 2 bytes + 6 bytes trailing padding
);                              -- payload = 56 bytes (+ 24B header = 80B/row)

-- Well ordered: 1M rows ~= 57 MB (~30% smaller)
create table events_good (
  created_at timestamptz,       -- 8 bytes
  modified_at timestamptz,      -- 8 bytes
  published_at timestamptz,     -- 8 bytes
  id int4 primary key,          -- 4 bytes
  score int2,                   -- 2 bytes
  is_public boolean,            -- 1 byte
  verified boolean              -- 1 byte (no trailing padding!)
);                              -- payload = 32 bytes (+ 24B header = 56B/row)
```

Note: `id` uses `int4` above solely to show the 4-byte alignment gap. In production tables, use `bigint` (`8` bytes) at the top with the other 8-byte columns.

## Check Tuple Size and Column Alignment

Separate logical tuple size from allocated page space:
- `pg_column_size(t.*)` reports the logical tuple size (tuple header + payload), **excluding** the 4-byte line pointer (`ItemIdData`) and full page allocation rounding (`MAXALIGN` / per-page free-space remainder).
- To verify real storage savings on disk, populate both table layouts with representative rows under the **same `fillfactor`** and compare `pg_relation_size('events_bad')` against `pg_relation_size('events_good')`.

```sql
-- Logical tuple size vs actual heap size under equal fillfactor:
-- select pg_column_size(t.*) as logical_tuple_bytes from events_good as t limit 5;
-- select pg_size_pretty(pg_relation_size('events_bad')) as bad_heap,
--        pg_size_pretty(pg_relation_size('events_good')) as good_heap;
```

Run this read-only catalog query to inspect column order, physical lengths (`attlen`), and alignment requirements (`typalign`) across user tables:

```sql
-- verify: pg17+ (catalog)
with cols as (
  select
    n.nspname as schema_name,
    c.relname as table_name,
    a.attnum,
    a.attname as column_name,
    t.typname as data_type,
    a.attlen,
    case t.typalign
      when 'd' then 8
      when 'i' then 4
      when 's' then 2
      else 1
    end as align_bytes
  from pg_attribute a
  join pg_class c on c.oid = a.attrelid
  join pg_namespace n on n.oid = c.relnamespace
  join pg_type t on t.oid = a.atttypid
  where c.relkind = 'r'
    and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
    and a.attnum > 0
    and not a.attisdropped
),
gaps as (
  select
    schema_name,
    table_name,
    column_name,
    attnum,
    attlen,
    align_bytes,
    lag(align_bytes) over (partition by schema_name, table_name order by attnum) as prev_align,
    lag(attlen) over (partition by schema_name, table_name order by attnum) as prev_len
  from cols
)
select
  schema_name,
  table_name,
  count(*) filter (
    where (prev_len = -1 and attlen > 0)
       or (prev_len > 0 and attlen > 0 and (prev_align < align_bytes or attlen > prev_len))
  ) as alignment_jumps
from gaps
group by schema_name, table_name
having count(*) filter (
  where (prev_len = -1 and attlen > 0)
     or (prev_len > 0 and attlen > 0 and (prev_align < align_bytes or attlen > prev_len))
) > 0
order by alignment_jumps desc, schema_name, table_name;
```

## When Column Tetris Matters (and When It Does Not)

- **Apply on `CREATE TABLE`.** Reordering columns in a new migration costs zero effort and saves 10-30% of heap storage and buffer cache space on wide, fixed-column tables.
- **Avoid rewriting a live table solely for column order.** `ALTER TABLE` appends new columns at the end and cannot reorder columns in place. Only fold column reordering into a table rebuild you are already performing (for example, during a logical migration or major schema rewrite).
- **Expect small gains on wide text/JSONB tables.** If every row stores 1,500 bytes of `text` or `jsonb`, saving 16 bytes of header padding changes total size by ~1%.
