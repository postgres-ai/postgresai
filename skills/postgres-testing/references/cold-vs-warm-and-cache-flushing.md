# Cold vs warm runs and cache flushing

A single `EXPLAIN (ANALYZE, BUFFERS)` run misleads in either direction. A cold run inflates latency with one-time disk reads, while a warm run hides random I/O regressions behind RAM hits.

## Safety boundary: dedicated disposable host only

Restrict `pg_ctl restart`, host-level `drop_caches` / `purge`, and cluster-wide `pg_stat_reset()` / `pg_stat_reset_shared(null)` to a **positively identified disposable test instance on a dedicated host**:

- **Shared hosts and thin clones:** Thin clones often share the host OS page cache and underlying storage or ZFS ARC cache with other clones or databases. Dropping OS caches disrupts neighbors, and shared storage caches still stay warm. Record exactly which cache layers you controlled (`shared_buffers`, host OS page cache, storage cache).
- **Autovacuum impact of `pg_stat_reset()`:** Resetting database stats wipes `n_live_tup`, `n_dead_tup`, and `n_mod_since_analyze` counters that autovacuum and autoanalyze rely on. On any shared or long-lived instance, **do not call `pg_stat_reset()`**; take before/after counter deltas instead.

## The cold + warm test discipline

Run every candidate query through the same sequence before drawing conclusions:

1. **Cold pass (run 1):** Flush the targeted cache layers, then run `EXPLAIN (ANALYZE, BUFFERS)`. Record `shared read`, `shared hit`, I/O timing (`track_io_timing = on`), temp I/O, and execution time.
2. **Warm passes (runs 2-4):** Re-run 2-3 times without flushing; confirm `shared read` drops near zero and compare `hit + read` and latency across plans.
3. **Name the cache layers flushed:** Evicting only PostgreSQL `shared_buffers` leaves pages warm in the OS page cache ("cold PG buffer pool, warm OS cache"), which is useful for buffer-pool sizing tests and much faster than cold storage reads.

## Flushing PostgreSQL `shared_buffers`

### PostgreSQL 18+ (online relation or full eviction)

Install `pg_buffercache` in your test database and evict buffers online without restarting (superuser required). **TOAST & partition caveat:** `pg_buffercache_evict_relation('public.orders')` evicts only the main heap and skips regular indexes, `reltoastrelid`, and its TOAST index, leaving TOAST pages warm. On partitioned parents (`relkind = 'p'`), `pg_buffercache_evict_relation()` silently returns `(0,0,0)` and `pg_prewarm()` errors; expand leaf partitions via `pg_partition_tree(...) where isleaf` first, or call `pg_buffercache_evict_all()` on a dedicated disposable instance. Inspect `buffers_skipped` to verify no pinned buffers resisted eviction:

```sql
create extension if not exists pg_buffercache;

-- Evict heap, indexes, TOAST table (reltoastrelid), and TOAST index together
-- Returns (buffers_evicted, buffers_flushed, buffers_skipped) per relation
with rels(oid) as (
  select oid from pg_class where oid = 'public.orders'::regclass
  union
  select reltoastrelid from pg_class
  where oid = 'public.orders'::regclass and reltoastrelid <> 0
  union
  select i.indexrelid
  from pg_class c
  join pg_index i on i.indrelid in (c.oid, nullif(c.reltoastrelid, 0))
  where c.oid = 'public.orders'::regclass
)
select r.oid::regclass as relation, e.*
from rels r
cross join lateral pg_buffercache_evict_relation(r.oid) e;

-- Or clear the entire shared buffer pool online (dedicated disposable instance only)
select * from pg_buffercache_evict_all();
```

If `buffers_skipped > 0`, active sessions held buffer pins on the relation; close competing sessions and re-run eviction before taking cold measurements.

### PostgreSQL 17 (single-buffer eviction or restart)

PG 17 provides `pg_buffercache_evict(bufferid)`, which returns `boolean`. Matching only `public.orders` skips indexes, `pg_class.reltoastrelid`, and its TOAST index, leaving out-of-line `text` and `jsonb` pages warm. Include the heap, indexes, TOAST table, and TOAST index, and match `relfilenode`, `reldatabase`, **and `reltablespace`** so relations in non-default tablespaces cannot collide:

```sql
-- PG 17 only: evict heap, indexes, TOAST table, and TOAST index in the current database
-- Note: PG 18+ changed pg_buffercache_evict(int) to return a 2-column record
-- (buffer_evicted boolean, buffer_flushed boolean); use pg_buffercache_evict_relation() on PG 18+.
with rels(oid) as (
  select oid from pg_class where oid = 'public.orders'::regclass
  union
  select reltoastrelid from pg_class
  where oid = 'public.orders'::regclass and reltoastrelid <> 0
  union
  select i.indexrelid
  from pg_class c
  join pg_index i on i.indrelid in (c.oid, nullif(c.reltoastrelid, 0))
  where c.oid = 'public.orders'::regclass
),
target as (
  select
    pg_relation_filenode(c.oid) as relfilenode,
    d.oid as reldatabase,
    case when c.reltablespace = 0 then d.dattablespace else c.reltablespace end as reltablespace
  from rels r
  join pg_class c on c.oid = r.oid
  cross join pg_database d
  where d.datname = current_database()
    and pg_relation_filenode(c.oid) is not null
)
select
  count(*) as buffers_matched,
  count(*) filter (where ev) as buffers_evicted,
  count(*) filter (where not ev) as buffers_skipped
from pg_buffercache b
join target t
  on b.relfilenode = t.relfilenode
  and b.reldatabase = t.reldatabase
  and b.reltablespace = t.reltablespace
cross join lateral pg_buffercache_evict(b.bufferid) as ev;
```

On a positively identified disposable PG 17 instance, you can also restart PostgreSQL cleanly to clear all shared buffers:

```bash
pg_ctl restart -D "$PGDATA" -m fast
```

### PostgreSQL 19 (dirty-buffer eviction testing)

PG 19 adds `pg_buffercache_mark_dirty_relation('public.orders')` and `pg_buffercache_mark_dirty_all()` for deterministic dirty-buffer writeback and checkpoint tests without a large `UPDATE`.

## Flushing the OS page cache (dedicated host only)

Evicting `shared_buffers` alone lets `shared read` return in microseconds from kernel RAM. On a dedicated single-tenant test host, drop the OS page cache right after flushing `shared_buffers`:

```bash
# Linux (dedicated host only: flush dirty pages, then drop pagecache, dentries, inodes)
sync
echo 3 | sudo tee /proc/sys/vm/drop_caches
free -m

# macOS (local dev host only)
sync
sudo purge
vm_stat
```

## Warming caches consistently with `pg_prewarm`

When testing steady-state warm performance across iterations, pre-load the target table explicitly instead of relying on accidental warmup. Just like eviction, `pg_prewarm('public.orders', 'buffer')` skips indexes, TOAST relations, and leaf partitions (erroring on `relkind = 'p'`); resolve leaf partitions via `pg_partition_tree(...) where isleaf` and prewarm heap, indexes, and TOAST together:

```sql
create extension if not exists pg_prewarm;

-- Load heap, indexes, TOAST table, and TOAST index into shared_buffers ('buffer') or OS cache ('read')
with rels(oid) as (
  select oid from pg_class where oid = 'public.orders'::regclass
  union
  select reltoastrelid from pg_class
  where oid = 'public.orders'::regclass and reltoastrelid <> 0
  union
  select i.indexrelid
  from pg_class c
  join pg_index i on i.indrelid in (c.oid, nullif(c.reltoastrelid, 0))
  where c.oid = 'public.orders'::regclass
)
select r.oid::regclass as relation, pg_prewarm(r.oid, 'buffer') as blocks_loaded
from rels r;
```

## Resetting vs diffing cumulative statistics

- **Shared or long-lived instances:** Take before and after snapshots of `pg_stat_statements`, `pg_stat_user_tables`, and `pg_stat_io`, and subtract the deltas (see [pgss-workload-diffs.md](pgss-workload-diffs.md)).
- **Disposable dedicated benchmark instances only:** Reset cumulative stats between iterations and record reset timestamps:

```sql
-- Disposable benchmark instance ONLY
select pg_stat_reset();
select pg_stat_reset_shared(null);  -- PG 17+: resets all shared stats
select pg_stat_statements_reset();
```

Verify reset timestamps before collecting post-run numbers:

```sql
-- verify: pg17+ (catalog)
select 'database' as scope, stats_reset
from pg_stat_database
where datname = current_database()
union all
select 'checkpointer' as scope, stats_reset
from pg_stat_checkpointer
union all
select 'pg_stat_statements' as scope, stats_reset
from pg_stat_statements_info;
```
