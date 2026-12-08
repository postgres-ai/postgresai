# Row-level security (RLS) and security patterns

Row-Level Security enforces tenant and user isolation inside PostgreSQL when an application query misses a `WHERE` clause. Poorly written policies cause per-row function calls, sequential scans, or silent bypasses.

## Wrap session lookups in `(SELECT ...)`

Do not call `current_setting(...)` or a helper like `auth.uid()` bare inside an RLS policy expression. Calling it directly can force per-row evaluation and block index usage.

Wrap stable session-level lookups inside a scalar subquery `(SELECT ...)` so the planner lifts the call into a single-execution `InitPlan` and passes the constant value into an index scan:

```sql
alter table invoices enable row level security;

create policy invoices_tenant_isolation on invoices
  for all
  to app_user
  using (
    tenant_id = (select nullif(current_setting('app.tenant_id', true), '')::bigint)
  )
  with check (
    tenant_id = (select nullif(current_setting('app.tenant_id', true), '')::bigint)
  );
```

Key details in this pattern:
- Pass `true` (`missing_ok`) as the second argument to `current_setting('app.tenant_id', true)` so unset variables return `NULL` (zero rows matched) instead of raising an error.
- Use `nullif(..., '')` because once a custom GUC has been set in a session, `SET LOCAL` reverts it to `''` (empty string) at transaction end rather than `NULL`, which would fail the `::bigint` cast.
- Set the tenant context inside each transaction with `SET LOCAL app.tenant_id = '...'` so values do not leak across pooled connections (in autocommit outside `BEGIN ... COMMIT`, `SET LOCAL` emits only a `WARNING` with 0 SQL errors and skips applying, leaving the variable unset or at an earlier session value).

## Trust boundary for `app.*` custom settings

`app.tenant_id` and `app.user_id` are caller-settable custom GUCs. `SET LOCAL` limits their lifetime to the current transaction, not their authenticity.

- **Trusted application servers:** Custom `app.*` GUCs add defense-in-depth when trusted server code runs as `app_user` and sets `SET LOCAL` at tx start, catching omitted `WHERE` predicates.
- **Untrusted SQL clients:** Any client that can run arbitrary SQL as `app_user` can run `SET LOCAL app.tenant_id = ...` and choose any identity for both the RLS policy and helper functions that read those GUCs.
- **Database-enforced isolation:** When SQL callers are not fully trusted, derive identity from the authenticated database role (`session_user`, or `current_user` outside `SECURITY DEFINER`) plus a protected membership mapping table, or verify a cryptographically signed token inside trusted database code before deriving the tenant ID.

## Index every RLS filter column

RLS adds the policy predicate to every query against the table. Without an index on the policy column, tenant lookups fall back to sequential scans:
- Put `tenant_id` as the **leading column** of composite indexes (`(tenant_id, created_at)`, `(tenant_id, status)`).
- Include `WHERE tenant_id = ...` in application queries too, so planner estimates and partition pruning stay sharp even when testing with privileged roles.
- Verify plans as the actual `app_user` role because superusers bypass RLS and see different plans. `SET LOCAL ROLE app_user; EXPLAIN (ANALYZE, BUFFERS) ...` works for `current_user`-based and GUC-based policies, **not** for `session_user`-based policies (`session_user` ignores `SET ROLE` and returns 0 rows). When testing `session_user`-based helpers, connect directly as `app_user` or run `SET SESSION AUTHORIZATION app_user`.

## `FORCE ROW LEVEL SECURITY` and bypass traps

Enabling RLS alone (`ENABLE ROW LEVEL SECURITY`) does **not** apply policies to:
1. **The table owner**, unless you also run `ALTER TABLE t FORCE ROW LEVEL SECURITY;`.
2. **Superusers** (`rolsuper = true`), who bypass RLS even with `FORCE`.
3. **Roles with `BYPASSRLS`** (`rolbypassrls = true`), who also bypass RLS even with `FORCE`.
4. **Default views (`security_invoker = false`):** views execute as the view owner and bypass caller RLS policies unless created `WITH (security_invoker = true)` (PG 15+).

Follow this role separation pattern:
- **Owner / migration role (`app_migrator`):** Owns tables, runs DDL migrations, has `NOBYPASSRLS` unless specifically needed for maintenance dumps.
- **Runtime application role (`app_user`):** Non-owner, `NOSUPERUSER`, `NOBYPASSRLS`, granted only `SELECT`, `INSERT`, `UPDATE`, `DELETE` on application tables and `USAGE` on required schemas and sequences.
- Enable `FORCE ROW LEVEL SECURITY` on multi-tenant tables as defense-in-depth so an accidental connection as the table owner still cannot leak cross-tenant rows.
- Revoke `CREATE` on schema `public` from `PUBLIC` (the default since PG 15).

## Safe `SECURITY DEFINER` functions

A `SECURITY DEFINER` function runs with the privileges of its owner, which can be abused via `search_path` hijacking if a caller creates shadowing objects in `pg_temp` or another writable schema.

An empty `SET search_path = ''` does **not** omit `pg_temp`. In PostgreSQL, when `pg_temp` is not listed explicitly, PostgreSQL searches `pg_temp` **first** for relation and type names, allowing a caller to shadow tables or types in their temporary schema.

Follow PostgreSQL's `SECURITY DEFINER` hardening rules:
1. Pin `SET search_path = pg_catalog, pg_temp` in the function header so `pg_catalog` is searched first and `pg_temp` is forced **last**.
2. Schema-qualify every non-catalog table, type, and function call inside the body.
3. Place protected helper objects in a dedicated schema owned by a minimally privileged `NOLOGIN` role (not a superuser), revoke direct table access from `PUBLIC` and `app_user`, and grant only schema `USAGE` plus function `EXECUTE` to `app_user`.
4. Wrap schema/table/function creation, `OWNER TO`, `REVOKE ALL`, and `GRANT EXECUTE` in a **single transaction** so `PUBLIC` has no execution window between autocommit statements.

```sql
create role app_secdef_owner nologin nosuperuser nocreatedb nocreaterole noinherit;

begin;

create schema app_security authorization app_secdef_owner;
revoke all on schema app_security from public;
grant usage on schema app_security to app_user;

create table app_security.role_tenants (
  db_role name primary key,
  tenant_id bigint not null
);
alter table app_security.role_tenants owner to app_secdef_owner;
revoke all on table app_security.role_tenants from public, app_user;

create or replace function app_security.current_tenant_id()
returns bigint
language sql
stable
security definer
set search_path = pg_catalog, pg_temp
as $$
  select m.tenant_id
  from app_security.role_tenants as m
  where m.db_role = session_user;
$$;

alter function app_security.current_tenant_id() owner to app_secdef_owner;
revoke all on function app_security.current_tenant_id() from public;
grant execute on function app_security.current_tenant_id() to app_user;

commit;
```

Inside a `SECURITY DEFINER` function, `current_user` resolves to the function owner (definer), not the caller; `session_user` resolves to the authenticated login role and ignores `SET ROLE`. For multi-tenant roles, return `SETOF bigint` and filter with `tenant_id = ANY (SELECT ...)`. On shared login pools, verify the tenant claim in trusted code.

If a `SECURITY DEFINER` helper reads `app.tenant_id` or `app.user_id` instead of `session_user`, it inherits the same caller-settable GUC trust boundary described above.

## Audit RLS coverage and privileged roles

Run this read-only catalog query to inspect RLS flags, policy counts on user tables, and roles that bypass RLS:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  c.relrowsecurity as rls_enabled,
  c.relforcerowsecurity as rls_forced,
  count(p.polname) as policy_count
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
left join pg_policy p on p.polrelid = c.oid
where c.relkind in ('r', 'p')
  and n.nspname not in ('pg_catalog', 'information_schema', 'pg_toast')
group by n.nspname, c.relname, c.relrowsecurity, c.relforcerowsecurity
order by c.relrowsecurity desc, n.nspname, c.relname;
```

```sql
-- verify: pg17+ (catalog)
select
  rolname,
  rolsuper,
  rolbypassrls,
  rolcanlogin
from pg_roles
where rolsuper or rolbypassrls
order by rolsuper desc, rolname;
```
