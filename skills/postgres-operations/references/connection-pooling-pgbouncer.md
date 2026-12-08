# Connection pooling with PgBouncer

PostgreSQL spawns one OS process per client connection. Past a few hundred active sessions, process memory overhead, snapshot array scans, and CPU context switching degrade throughput. Place PgBouncer in front of OLTP applications to multiplex thousands of client connections onto a bounded pool of server backends.

## Transaction pooling vs session pooling

PgBouncer's product default is `pool_mode = session`. Choose the pool mode explicitly per database or role:

- **`pool_mode = transaction` (recommended for OLTP):** A server backend is assigned only while a transaction is open and returns to the pool on `COMMIT` or `ROLLBACK`. This gives the highest connection multiplexing and keeps PostgreSQL `max_connections` small.
- **`pool_mode = session` (PgBouncer default):** A server backend stays pinned to the client for the entire client session. Use a separate session-pooled or direct endpoint for migrations, `pg_dump`, reporting tools, `LISTEN` subscribers, or legacy apps that depend on session-level state.
- **`pool_mode = statement`:** Breaks multi-statement transactions. Avoid for standard applications.

## Prepared statements in transaction mode

Protocol-level prepared statements are scoped to a PostgreSQL backend process. If a client prepares a statement on backend A and executes it on backend B, PostgreSQL raises `prepared statement "..." does not exist`.

- **PgBouncer 1.21+:** Set `max_prepared_statements` to a positive integer (for example, `100` or `200`, matching your app's prepared statement count per client). PgBouncer tracks client prepared statements transparently across pooled server connections, so modern drivers work in transaction mode without disabling prepares.
- **PgBouncer < 1.21:** `max_prepared_statements` is unavailable; disable protocol-level prepared statements in your application driver (for example, `prepareThreshold=0` in JDBC, `prepared_statements: false` in Rails, or simple query protocol in `pgx`/`psycopg`).

Watch PgBouncer memory when setting `max_prepared_statements` high across thousands of clients; start at `100` and check `SHOW LISTS` and process RSS.

## Session-state hazards in transaction mode

In `transaction` mode, state attached to the backend can leak to the next client or disappear on the next transaction. Fix or isolate these patterns:

| Hazard in transaction mode | Safe replacement |
|---|---|
| `SET work_mem = '64MB'` or `SET search_path` | Use `SET LOCAL` inside an explicit `BEGIN ... COMMIT` block (in autocommit, `SET LOCAL` raises only a `WARNING` with 0 SQL errors and skips applying, risking stale tenant context) |
| `CREATE TEMP TABLE ...` | Create inside a transaction with `ON COMMIT DROP` (high-frequency use bloats `pg_attribute`), or route to a session pool |
| `pg_advisory_lock()` / `pg_advisory_unlock()` | Use transaction-scoped `pg_advisory_xact_lock()` |
| `LISTEN` (subscriber) | Use a dedicated direct or session-pooled connection (`NOTIFY` senders work in `transaction` mode) |
| `DECLARE ... CURSOR WITH HOLD` | Use regular cursors inside a transaction, or route to a session pool |
| `PREPARE` / `EXECUTE` SQL commands | Use protocol-level prepares with PgBouncer 1.21+ `max_prepared_statements`, unnamed queries, or a session pool (never rely on `DEALLOCATE` in the same tx: SQL `PREPARE` is session-scoped and survives `ROLLBACK`, so an earlier error leaks it and triggers `SQLSTATE 42P05` collisions) |

`server_reset_query` defaults to `DISCARD ALL` and runs on client disconnect in `session` mode. In `transaction` mode, it does **not** run between transactions unless `server_reset_query_always = 1`, so do not rely on it to clean up session-scoped `SET` statements.

## Sizing PgBouncer and PostgreSQL

Size PostgreSQL server pools for hardware concurrency rather than client count, and count every `(database, user)` pool accurately:

- **Active server pool (`default_pool_size`):** Start at `2x` to `4x` server vCPUs for SSD/NVMe OLTP workloads (for example, `40-80` on a 16-vCPU host). Benchmark before going higher; over-sizing pools shifts queuing from PgBouncer into PostgreSQL CPU and lock contention.
- **Sum of `(database, user)` pools vs `max_connections`:** PgBouncer creates one pool per **(database, user)** pair per PgBouncer instance. Verify:
  `(sum over active (database, user) pairs of (default_pool_size + reserve_pool_size)) * pgbouncer_instances` (or explicit `max_db_connections` / `max_user_connections` caps summed across instances) stays below PostgreSQL `max_connections - superuser_reserved_connections - reserved_connections`, leaving extra headroom for monitoring, replication, and direct admin/migration sessions.
- **Client side (`max_client_conn`) and file descriptors:** Size `max_client_conn` for peak app pods/workers (for example, `2000-10000`). Raise OS `nofile` (`LimitNOFILE`) above `max_client_conn` plus total server connections across **all `(database, user)` pools** on that PgBouncer instance, plus headroom for listening sockets and logs.
- **Single-threaded PgBouncer CPU:** One PgBouncer process uses one CPU core and typically saturates around ~30k-36k statements/s (earlier than 50k-100k QPS under TLS/auth). For higher throughput, run multiple PgBouncer processes with `so_reuseport = 1` or deploy PgBouncer per app tier, dividing per-instance pool sizes accordingly.

Baseline `pgbouncer.ini` snippet for OLTP:

```ini
[pgbouncer]
pool_mode = transaction
max_client_conn = 4000
default_pool_size = 50
min_pool_size = 10
reserve_pool_size = 15
reserve_pool_timeout = 3
max_prepared_statements = 200
server_idle_timeout = 300
server_lifetime = 3600
query_wait_timeout = 30
ignore_startup_parameters = extra_float_digits
```

Do **not** add `options` to `ignore_startup_parameters` casually: PgBouncer silently drops client startup GUCs passed via `options` (such as `-c search_path=...` or `-c statement_timeout=...`), causing queries to run against the wrong schema or without expected timeouts.

## Live admin inspection and planned switchovers

Connect to the virtual `pgbouncer` database to inspect queues and coordinate failovers:

- `SHOW POOLS;`: check `cl_waiting` (clients queued for a backend) and `maxwait` (seconds the oldest client waited). Sustained `cl_waiting > 0` points to slow queries, `idle in transaction` leaks, or an undersized pool.
- `SHOW STATS;`: track `avg_xact_time`, `avg_query_time`, and `avg_wait_time`.
- **Planned primary switchover with `PAUSE`:** `PAUSE <db>;` holds new transactions routed through that PgBouncer instance, but it **cannot** fence direct non-PgBouncer clients (migrations, batch jobs, monitoring writers) and cannot guarantee zero client errors (in-flight transactions, `query_wait_timeout`, or dropped sockets can still fail). Follow a fenced cutover: pause PgBouncer pools, fence all direct writers (via HA controller / read-only or role controls), verify the target standby has replayed up to the primary's final LSN, promote the standby, update PgBouncer routing and run `RELOAD;`, then run `RESUME <db>;`.
