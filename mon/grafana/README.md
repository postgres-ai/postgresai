# SQL dashboards for pgai-mon

`dashboards/` holds the 16 ported dashboards plus the standalone PostgreSQL 19 dashboard, with one ported dashboard per dashboard in `old/config/grafana/dashboards/`.
They are generated; do not edit them by hand. Each file is one line of JSON, so a recompile
does not add thousands of lines to a diff; `python3 -m json.tool <file>` prints one for reading. Each keeps the original's panels, layout, units
and legends, and the original's uid and title, so links and bookmarks keep working, except for what
`compile.py` adds to the original first (`source()`, #566):
- `ADDED_PANELS`: panels with no original, Dashboard 10's "Invalid indexes" row and table
  (`../sql/reports/panels/invalid_indexes.sql`); the panels below them move down;
- `NOT_EXPOSED`: an empty-state text (`noValue`) on the host panels a provider does not expose
  (Dashboards 01 and 99);
- an organize transformation in its columns' order on a `TABLE_PANELS` table that has none
  (Dashboard 8's table stats, Dashboard 10's "Invalid indexes"): Infinity returns the fields of a
  `format=objects` row in name order.

The exception is the self-monitoring dashboard (below).

## PostgreSQL 19 observability

`pg19.py` writes `Dashboard_15_PostgreSQL_19_pgai_mon.json` (uid
`postgresql-19-observability`), independently of the legacy parity list. `compile.py`
also runs this standard-library generator. Its six rows cover lock fast-path overflows
and waits; query plans, parallel workers and WAL buffers; WAL full-page image bytes
and share; autovacuum priorities; REPACK/CLUSTER/VACUUM FULL progress; recovery, slot sync and replication.
Cluster/node/database selectors follow the node overview dashboard. Instance-wide panels
ignore the database selector. Query-plan/worker totals describe collected statements
(the collector's bounded top queries), not every statement executed.

Unsupported metrics render **No data**, including generic/custom plans before
`pg_stat_statements` 1.13. PG 18 can display parallel-worker and WAL-buffer metrics.
Primary nodes have no recovery state; idle databases have no REPACK rows. Instant tables use a five-minute lookback, except autovacuum scores (ten minutes to
allow slack around its five-minute collection interval). Finished rewrite operations clear
at the next collection through staleness markers. Lock/statement/WAL counters use rates;
rare slot/subscription/conflict events use increases over at least two minutes. Rewrite
fields remain gauges; scanned percentage is NULL when total blocks is zero. Recovery
includes byte-offset replay positions, timeline and last transaction timestamp in UTC. Empty/zero WAL denominators produce no FPI percentage. All axes are linear from
zero, throughput uses IEC units, and panels have no one-sided accent borders.

Regenerate with `python3 mon/grafana/pg19.py`; validate with
`python3 mon/grafana/test_compile.py` and `pytest tests/grafana_dashboards` with
`PGAI_MON_BIN` set. The fixture suite executes both populated and absent PG 19 metrics
through the real SQL endpoint; its synthetic data is not a live workload capture.

## Self-monitoring

The original charted components the pgai-mon stack does not run (postgres-exporter,
VictoriaMetrics, the sink Postgres, the Flask backend), so `self_monitoring.py` writes `Self_Monitoring_Dashboard_pgai_mon.json` (uid
`self-monitoring`) from what pgai-mon records about itself: `pgai_mon_source_up`,
`pgai_mon_source_last_success_epoch_s`, `pgai_mon_connect_failures_total` {cluster, dbname, node_name};
`pgai_mon_errors_total`, `pgai_mon_timeouts_total`, `pgai_mon_skipped_slots_total` {cluster, dbname, node_name,
metric};
`pgai_mon_metric_duration_ms`, `pgai_mon_series_cut_total`, `pgai_mon_rows_cut_total` {base labels,
metric}; `up`, `scrape_duration_seconds`, `scrape_samples_scraped` per scrape target; and the
`series` view (series and metric counts). Kept from the original: "Time series in store" (was
Victoria Metrics time series) and "Scrape duration by target". Dropped (`DROPPED` there): the
VictoriaMetrics and sink Postgres panels.

The version banner (panel 200, full width at the top) is back: the original read the Flask
backend's `/version`; it now shows "PostgresAI <version>" from the `version` label of
`pgai_mon_build_info` (value 1), which pgai-mon writes with its process series below. During
the 5 minutes after an upgrade the banner can show both versions (stacked, in label order).

The process itself (selfmon.rs: GET /health written as series every
`collector.self_metrics_interval_s`, no labels) is charted in the "pgai-mon process" row: ingest rate
(`pgai_mon_ingest_samples_total`, `pgai_mon_ingest_records_total`), flush duration, WAL and Parquet
bytes, store files and known series, process and reader RSS, process CPU, reader restarts and memory
kills, late flushes, S3 upload lag, backlog and failed rounds (`pgai_mon_s3_*`, S3 stores only), cache
hit rate by cache (`pgai_mon_cache_hits_total`, `pgai_mon_cache_misses_total`) and query admission. Kept
for them: "Application memory usage" (3), "Victoria Metrics ingestion rate" (20) and "storage size" (22).
The monitoring host itself is charted in the "Host" and "Containers" rows, with the original's
panels, from the compose services `self-node-exporter` and `self-cadvisor`, which pgai-mon scrapes
every 30 s (jobs of the same names in `../docker/pgai-mon.yml`, keeping only the series charted):
CPU by mode, memory, filesystems and disk I/O from `node_*`; the host's network from cAdvisor's
root container (`id="/"`), since node-exporter outside the host network namespace sees only its
own; per container CPU, memory, network and disk I/O from `container_*`. `pgai_mon_source_*` also carry the source's
`cluster` and `node_name` (when set), so two sources with the same database label are told apart.

## Datasource

Every target uses the Infinity datasource `pgai-mon` (`yesoreyeram-infinity-datasource`, uid
`pgai-mon`, provisioned by `config/grafana/provisioning/datasources/pgai-mon.yml` with the bearer
token from `PGAI_MON_TOKEN`). A target POSTs its SQL as a `text/plain` body to
`http://pgai-mon:8765/sql?format=csv` for time-series targets, or `format=objects` for tables,
with Grafana variables (`${__from}`, `${__to}`,
`${__interval_ms}`, `${cluster_name:sqlstring}`, `${db_name:regex}`, ...) interpolated into the
SQL. A variable holding one value is written `${x:sqlstring}`, so Grafana quotes it and doubles a
quote inside it; a filter matched as a regex is written `'${x:regex}'`. No panel calls the Flask backend
or the pgwatch Postgres sink: the four tables that did (Dashboard 2's pg_stat_statements table,
Dashboard 3's query text, Dashboard 8's table stats, Dashboard 10's B-tree bloat) run the SQL in
`../sql/reports/panels/` (`TABLE_PANELS` in `compile.py`), keeping their column names. Dashboard 10's
"Invalid indexes" table (`ADDED_PANELS`) is one too, with no original.

Compiled PromQL targets begin with `-- pgai-window-v1 from to interval range|instant`.
pgai-mon expands `$__pgai_*` window parameters into BIGINT literals before cache lookup and
execution. Equal aligned windows therefore reuse results even when Grafana's raw times move.
The five raw SQL tables keep their exact bounds. Deploy regenerated dashboards with the matching
pgai-mon binary; older binaries do not understand these parameters.

The grouped ASH charts use `ash_by.sql`'s `r(k,t,value)` and `names(k,labels)` relations.
The compiler formats each group's legend in a materialized `rendered` relation before joining
the time grid. Keep that work before the join: formatting every point is costly for many query IDs.
The SQL template's final SELECT is also used directly by the evaluator comparison cases.

Every time-series target, including stat panels and self-monitoring, uses Infinity's backend
CSV parser with an empty root selector. Infinity keeps each response in frame metadata; a CSV
string costs less memory than parsed JSON objects. Table targets still use JSON.

The three grouped wait-event charts (dashboard 03 panel 19, dashboard 04 panels 2 and 3) keep
the 20 series with the largest total over the range (`max_groups` in `cases.py`; with one
exporter instance and no time coarsening, the legend's Mean order; ties go to the smaller label
values) and sum the rest per wait event type into one series whose other labels are `$other$`,
as in the collector's own top-N aggregates: `IO - $other$`, and `IO - $other$ - $other$` on
panel 3, whose Query Analysis link then opens dashboard 03 for no query. A type with a single
series past the top 20 keeps it under its own name, at the same cost. The stack keeps its height
and its colors (`docs/COLOR_SCHEME.md`), and the kept series keep their values. This happens
before the zero fill, so on a node with thousands of query IDs the fill holds at most
(20 + types) x steps rows per exporter instance instead of groups x steps; the full fill ran the
SQL reader out of memory at 24 h and 7 d on the largest nodes (#545). Reading and ranking the
sparse samples still grows with the number of groups. The panels keep the original's titles and
descriptions (the compiler's contract) and these dashboards have no `$top_n` variable, so the
cut is fixed; the original PromQL dashboards keep every series. The charts then coarsen time
when the series count times the step count exceeds 32,000 rows. Each bucket starts at its first
grid step and shows the mean of the existing per-step average active sessions, including
zero-filled values; steps without successful scrapes stay absent. Whole buckets must fit the
budget, including a partial last bucket. Below the budget the rows and values are unchanged.
The budget is lower than 80,000 because panel 3 repeats the query ID in its legend and link
label: a long PostgreSQL 17 event name makes a CSV row about 120 bytes, so 80,000 rows exceed
the 5 MiB response limit. No Grafana setting change is needed. Unusually long custom labels can
still hit the byte limit.

The legend column is `__series`, and the display-name override reads that label. Targets that
need a separate identity emit `__sid`: a dense integer rank of the full label-set text, computed
once per series. Infinity reads it as a string label. Ranks use leading zeros up to the widest
rank in the result, so `10` cannot sort before `2`. Label keys sort `__series` < `__sid` < link
labels: fields (and stacks) sort by legend text, then by label-set order. SQL still orders points
by time so Infinity can build a wide frame; query-link columns stay present.

The compiler omits `__sid` only when a known `by` grouping is fully named in the legend.
Missing grouping metadata, incomplete legends and ungrouped top-k queries keep it. Self-monitoring
has no grouping metadata and keeps it too. This gives 348 targets with `__sid` and 33 without it.
Only those 33 targets number equal legends (` #2`), avoiding an extra identity column. If a literal
legend already ends in a numeric suffix, numbering uses more `#` characters than any existing
suffix, so two names cannot collide. Targets with `__sid` leave equal legends unchanged.

The generic wrapper selects distinct label and display columns, formats them in a materialized
dictionary, ranks them, then joins points with null-safe equality. Full label text stays inside
the dictionary instead of repeating as a `label_set` column on the wire. Automatic legends still
use that text in `__series` (dashboard 02 panels 38 and 32, dashboard 04 panel 1); no panel
transformation or data link consumes `label_set`. Queries
with no label columns use a constant identity. The grouped ASH targets keep their pre-grid
dictionary. IDs are local to each query result and can change when its series set changes.

Chart responses are capped by `http.chart_max_bytes` (5 MiB):
narrow the range or filter, or raise that limit together with Grafana's `GRAFANA_MEM`.


## Inputs

- `old/config/grafana/dashboards/Dashboard_<n>_*.json`: the PromQL originals (read only);
- `compile.py`'s `ADDED_PANELS`, `NOT_EXPOSED` and `TABLE_PANELS`: what it adds to an original
  before porting it (`source()`; `test_compile.py` holds the emitted dashboards to that);
- `cases.py`: maps each PromQL target to its ported SQL file and parameters;
- `../sql/reports/`: the ported SQL (`panels/`: the tables that were not PromQL, and the added
  invalid-indexes table).

## Recompile

`compile.py` needs a running pgai-mon with some data (for the committed dashboards, the fixture
store below): it runs each target's SQL
once with `LIMIT 0` to learn its output columns, and reads a metric's label keys for table
panels and time-series field references. Time-series targets also carry labels their panel's
links and field settings reference, when the result columns or label keys support them.
Standard library Python only. A table panel's columns are the label keys its metric
has in the probe store (plus the fields its transformations name), so the emitted JSON depends
on the probe: collect with the tags a deployment has (`instances.yml` adds
`sink_type: prometheus`, which Dashboards 5 and 6 show as a column). A metric without series
in the probe gets only Time, Value and the named fields. The committed dashboards are compiled
against the fixture store (`tests/reporter/mon_fixture/`, built by `mon_harness.build_store`, as
`tests/grafana_dashboards/test_compiled_dashboards_current.py` does), so to give such a metric
its columns: add its series to `tests/reporter/mon_fixture/synthetic.py`, run that script to
rewrite `synthetic.jsonl.gz`, and recompile against a pgai-mon serving the rebuilt fixture
store. `tests/grafana_dashboards/test_table_targets_have_label_columns.py` fails a table target
that is only Time and Value (#340).

```bash
# from the repository root, with pgai-mon serving on 127.0.0.1:8765
# (its bearer token in PGAI_MON_TOKEN, or pgai-mon started with --no-auth)
python3 mon/grafana/compile.py --probe-url http://127.0.0.1:8765
#   --target-url URL   the URL baked into targets (default http://pgai-mon:8765/sql?format=objects)
#   --out DIR          default mon/grafana/dashboards

# run the parity-compiled queries and variables against the probe and compare with the
# reference inlining of cases.py (exit 1 on any failure)
python3 mon/grafana/compile.py --probe-url http://127.0.0.1:8765 --check \
    [--instance cluster,node,db,second_db]

# compile.py also writes both standalone dashboards; alone (no pgai-mon needed):
python3 mon/grafana/self_monitoring.py
python3 mon/grafana/pg19.py
# Dashboard 15 SQL execution is covered by tests/grafana_dashboards/test_sql_panels_run.py,
# not the parity compiler's --check loop.

# offline checks of the emitted JSON (no pgai-mon, no Grafana)
python3 mon/grafana/test_compile.py
```

Ranges of 7 days or more pin the step to the 1 h rollup tier (90 days or more: 1 d), so long
ranges read rollups instead of raw samples; there `$__rate_interval` equals the step.

Instant targets (stat and table panels) evaluate one point at the range end (aligned down to
`$__interval`) with a step of 5 minutes: Grafana's Prometheus datasource sends an instant query
without a step and VictoriaMetrics then uses 5 minutes, so a bare selector looks back 5 minutes
(settings are sampled every 5 minutes, most metrics every 30-60 s). `$__interval` and
`$__rate_interval` written in the PromQL keep their values.

## Check every panel

`check_panels.py` runs each panel the way Grafana would: the dashboard's default range ending at
`--now-ms` (default: the newest sample), `$__interval` from the range and the panel's
`maxDataPoints` / min interval, the template variables in order (each query variable through
`/sql`, its current value if among the options, else the first one; All as Grafana expands it),
then every target's SQL with the variables interpolated. Each panel is classified `data`,
`empty` or `error`; the exit status is 1 on any error (or on a mismatch with `--expect`).

```bash
python3 mon/grafana/check_panels.py --url http://127.0.0.1:8765 [--range 7d] \
    [--var db_name=mydb --var query_id=123] [--only Dashboard_8_:45] [--json out.json]
```

CI runs it against a small fixture store (`tests/grafana_dashboards/test_sql_panels_run.py`,
with `PGAI_MON_BIN` pointing at a built binary); every panel must show data there.
