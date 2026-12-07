# Zero-Downtime Major Version Upgrades

Standard `pg_upgrade` requires stopping writes on the primary for the full upgrade duration (plus post-upgrade statistics rebuild on PG 17). For seconds-level cutover downtime, use physical-to-logical replication combined with PG 17, 18, and 19 upgrade capabilities.

## Physical-to-Logical Major Upgrade Pattern

Instead of copying the entire database over logical replication from scratch, seed the target from a physical standby and switch it to logical replication:

1. **Pre-flight inventory on the primary (old major version):**
   - Confirm every replicated table has a `PRIMARY KEY` (or `REPLICA IDENTITY`). **Hard pre-publication gate:** run the readiness query below before creating or modifying the publication. Once a table without replica identity is in a publication that publishes updates or deletes, `UPDATE` and `DELETE` on the production primary **fail with an error**.
   - Inventory everything logical replication does **not** copy or stream: **large objects** (`pg_largeobject`), **unlogged table** data, **DDL** changes, and any tables excluded from the publication. Plan a separate transfer or rebuild step for each.
   - Ensure `wal_level = logical` on PG 17 and PG 18 (requires a restart if currently `replica`). On **PG 19**, `wal_level = replica` activates logical decoding on demand when a logical slot is created, removing that restart.
   - Size `max_replication_slots`, `max_wal_senders`, and `max_logical_replication_workers` with headroom.
2. **Provision a physical standby** on the old major version (from base backup or volume snapshot) so the primary takes no extra logical `COPY` load.
3. **Convert the physical standby to a logical subscriber:**
   - **PG 17+ (`pg_createsubscriber`):** Run `pg_createsubscriber` against the stopped physical standby to convert it in place into a logical replica of the primary without re-copying table data.
   - **Upgrade the subscriber with `pg_upgrade`:** Stop the logical subscriber, run `pg_upgrade` to the target major version, and re-enable the subscription to catch up. When the **old cluster is PG 17+** and meets PostgreSQL's upgrade prerequisites, `pg_upgrade` preserves logical replication slots (on publishers) and subscriptions (on subscribers); it does **not** transfer arbitrary physical replication slots.
4. **Fenced cutover and sequence synchronization:**
   - **Freeze DDL during the upgrade window**, or apply additive DDL to the subscriber before the publisher so apply workers do not fail on missing columns or tables.
   - **Sequence sync is NOT continuous on any version (including PG 19).** PG 19 logical sequence replication (`CREATE PUBLICATION ... FOR ALL SEQUENCES` and `ALTER SUBSCRIPTION <subname> REFRESH SEQUENCES;`) is **on-demand**, requires a **PG 19+ publisher** with published sequences known to the subscription, and requires waiting for the sequence sync worker to finish. Upgrading from a **PG 17 or PG 18 publisher to PG 19** still requires **manual sequence synchronization** right before cutover.
   - Execute cutover in strict order:
     1. Fence every writer on the old primary (read-only mode or connection drain).
     2. Prove final logical apply is complete: commit a published marker row on the old primary and wait until that row is visible on the subscriber (or confirm `pg_replication_origin_status.remote_lsn` on the subscriber reaches the final primary commit LSN alongside `pg_stat_replication` / `pg_stat_subscription` checks).
     3. Sync and verify every expected sequence's allocation state (`last_value`, `is_called`, increment, direction, and bounds) before opening writes (manual copy with safety headroom on PG 17/18 publishers; `ALTER SUBSCRIPTION <subname> REFRESH SEQUENCES;` plus sync completion and value verification on PG 19+ publishers).
     4. Open application writes on the new primary.
   - **Fallback boundary:** Falling back to the old primary stays lossless only while the target has accepted zero writes. Once the new primary accepts writes, rollback requires active, pre-tested reverse logical replication (or accepting data loss since cutover).

## Version-Specific Upgrade Features (PG 17, 18, 19)

- **PG 17:**
  - `pg_createsubscriber` converts a physical standby into a logical replica without initial table copies.
  - `pg_upgrade` preserves logical replication slots (on PG 17+ publishers) and subscriptions (on PG 17+ subscribers), but not arbitrary physical slots.
- **PG 18:**
  - `pg_upgrade --swap` moves data directories in place (faster than `--link` or `--clone` on the same filesystem). **Rollback boundary:** `--swap` alters the old cluster's data directories in place, so you cannot restart the old cluster to roll back; keep a verified backup or standby beforehand.
  - `pg_upgrade` preserves planner statistics (`pg_statistic`) via `pg_dump --statistics-only` and `pg_restore_*_stats()`, preventing the post-upgrade cold-stats cliff. Still run `ANALYZE` for extended statistics (`pg_statistic_ext_data`) on PG 18.
  - `initdb` enables **data checksums by default** in PG 18. When upgrading from a non-checksum PG 17 cluster, migrate via logical replication, enable checksums offline (`pg_checksums --enable`) first, or pass `--no-data-checksums` to `initdb`.
  - Audit OS/glibc collation versions before upgrading; consider PG 17+ built-in `C.UTF-8` or PG 18+ `PG_UNICODE_FAST` for new clusters to avoid glibc index corruption.
- **PG 19:**
  - On-demand logical decoding under `wal_level = replica` (no primary restart required to create a logical slot; `effective_wal_level` reports `'logical'` once active).
  - On-demand logical sequence replication (`FOR ALL SEQUENCES` + `ALTER SUBSCRIPTION <subname> REFRESH SEQUENCES;`, PG 19+ publisher only).
  - Table exclusions in publications: `CREATE PUBLICATION pub_upgrade FOR ALL TABLES EXCEPT (TABLE staging_events, scratch_tmp);` (note the required `TABLE` keyword).
  - `pg_upgrade` and `pg_dump` preserve **extended statistics** in addition to relation/attribute stats (`pg_restore_extended_stats()`).

## Pre-Upgrade Logical Replication Readiness Check

Find tables with `REPLICA IDENTITY NOTHING` or default identity without a primary key, plus unlogged tables:

```sql
-- verify: pg17+ (catalog)
select
  n.nspname as schema_name,
  c.relname as table_name,
  c.relpersistence as persistence,
  c.relreplident as replica_identity
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
where n.nspname not in ('pg_catalog', 'information_schema')
  and c.relkind = 'r'
  and (
    c.relpersistence = 'u'
    or c.relreplident = 'n'
    or (
      c.relreplident = 'd'
      and not exists (
        select 1
        from pg_index i
        where i.indrelid = c.oid
          and i.indisprimary
      )
    )
  )
order by n.nspname, c.relname;
```

```sql
-- verify: pg17+ (catalog; effective_wal_level appears on pg19+ and shows 'logical' when on-demand decoding activates under wal_level = replica)
select name, setting
from pg_settings
where name in (
  'wal_level',
  'effective_wal_level',
  'max_replication_slots',
  'max_wal_senders',
  'max_logical_replication_workers',
  'data_checksums'
)
order by name;
```
