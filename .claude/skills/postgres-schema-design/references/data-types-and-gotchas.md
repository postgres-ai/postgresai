# Data Types, Virtual Generated Columns, and Collations

Choose data types that avoid silent truncation, locale bugs, and table rewrites.

## Use `timestamptz` for Instants and `timestamp` for Civil Schedules

Distinguish **points in time (instants)** from **civil wall-clock schedules**:

- Both `timestamptz` (`timestamp with time zone`) and `timestamp` (`timestamp without time zone`) occupy 8 bytes on disk and store microsecond precision.
- **Use `timestamptz` for instants** (events, logs, `created_at`, billing timestamps). PostgreSQL stores an exact UTC instant internally and renders it in the session `TimeZone`, preventing ambiguity across daylight saving transitions and multi-region clients.
- **Reserve `timestamp without time zone` for civil wall-clock schedules.** It preserves the exact civil date and time and does not itself break replication across time zones. Pair it with an explicit IANA timezone column (`text`, such as `'America/New_York'`) for future local schedules like "09:00 local time" whose UTC instant shifts if timezone or DST rules change.
- **Use `date` (4 bytes)** for calendar dates with no time component (such as a birth date or invoice date).

## Prefer `text` + `CHECK` Over `varchar(N)` and `char(N)`

In PostgreSQL, `text` and `varchar(N)` share the same storage format and execution speed.

- **Avoid `char(N)` (`bpchar`).** It pads short strings with spaces up to `N` characters, wastes disk space, and causes subtle trailing-space comparison bugs.
- **Avoid `varchar(N)` for business length limits.** Decreasing `N` (or changing types) requires an `ACCESS EXCLUSIVE` full-table rewrite.
- **Use `text` with an explicit `CHECK` constraint instead:**

```sql
create table customers (
  id bigint generated always as identity primary key,
  email text not null,
  country_code text not null,
  constraint customers_email_len_check check (char_length(email) <= 320),
  constraint customers_country_code_check check (char_length(country_code) = 2)
);
```

When a length limit must change later, add the new `CHECK` constraint with `NOT VALID`, run `VALIDATE CONSTRAINT` under `SHARE UPDATE EXCLUSIVE` (no read/write blocking), and drop the old constraint.

## Currency and Exact Decimals: `numeric` or `bigint`

- **Avoid `money`.** Its formatting and decimal scale depend on `lc_monetary`. Moving dumps or queries across locales can shift values silently.
- **Avoid `real` (`float4`) or `double precision` (`float8`) for currency.** IEEE-754 binary floats cannot represent values like `0.10` exactly and accumulate rounding drift in sums.
- **Use `numeric(p, s)`** when arbitrary decimal scale or exact SQL arithmetic matters (for example, `numeric(19, 4)` for multi-currency accounting).
- **Use `bigint` minor units** (cents, satoshis) when fixed precision is guaranteed and you want fast 8-byte integer math and compact indexes. Store the ISO currency code alongside the amount.

## Generated Columns: PG 18+ `VIRTUAL` Default vs `STORED`

PostgreSQL 18 adds **virtual generated columns** and makes `VIRTUAL` the default when neither `VIRTUAL` nor `STORED` is specified:

```sql
-- PG 18+: virtual by default (zero storage, metadata-only ADD COLUMN)
alter table customers
  add column email_domain text generated always as (split_part(email, '@', 2));
```

Key differences across versions:
- **PG 17:** Only `STORED` generated columns exist. You must write `STORED` explicitly, and `ALTER TABLE ... ADD COLUMN ... GENERATED ALWAYS AS (...) STORED` rewrites the entire table under `ACCESS EXCLUSIVE`.
- **PG 18+:** `VIRTUAL` generated columns compute values on read, occupy zero heap space, and make `ADD COLUMN` a metadata-only operation with no table rewrite. Specify `STORED` only when you need precomputed physical values or direct indexing on the generated column itself (for virtual columns, create an expression index on the underlying expression).

## OS-Independent Collations (Prevent glibc Upgrade Corruption)

Default database collations on Linux rely on OS `libc` (`glibc`). Upgrading `glibc` during an OS upgrade or replica migration can change sort order for `text` and `varchar`, silently corrupting B-tree indexes, `UNIQUE` constraints, and range partitions.

Use PostgreSQL's built-in collation provider (`builtin`) to remove OS collation drift:
- **PG 17+:** `C.UTF-8` (`LOCALE_PROVIDER = builtin`, `BUILTIN_LOCALE = 'C.UTF-8'`). Sorts by Unicode code point order with proper UTF-8 character classes (`upper`, `lower`). Fast and completely immune to OS library changes.
- **PG 18+:** `PG_UNICODE_FAST` (`BUILTIN_LOCALE = 'PG_UNICODE_FAST'`). Adds full Unicode character classification and case mapping while keeping code-point sort speed and zero OS dependency.
- Use ICU collations (`icu`) when you need language-specific linguistic sorting (such as German or Swedish dictionary order), and pin the ICU version explicitly.

```sql
-- PG 18+ database creation with OS-independent built-in collation
create database app_db
  locale_provider = builtin
  builtin_locale = 'PG_UNICODE_FAST'
  template = template0;
```

## Audit Risky Data Types in Existing Schemas

Run this read-only catalog query to find `money`, `timestamp without time zone`, `char(N)` (`bpchar`), and floating-point columns in user tables (review `timestamp` hits to verify they model civil wall-clock schedules rather than UTC instants):

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  a.attname as column_name,
  format_type(a.atttypid, a.atttypmod) as data_type
from pg_attribute a
join pg_class c on c.oid = a.attrelid
join pg_namespace n on n.oid = c.relnamespace
join pg_type t on t.oid = a.atttypid
where c.relkind in ('r', 'p')
  and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
  and a.attnum > 0
  and not a.attisdropped
  and t.typname in ('money', 'timestamp', 'bpchar', 'float4', 'float8')
order by n.nspname, c.relname, a.attnum;
```
