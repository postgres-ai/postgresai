#!/usr/bin/env python3
"""PostgreSQL 19 observability, generated independently of the legacy dashboards.

python3 mon/grafana/pg19.py [--out DIR]
Only stored metrics are queried: unsupported views/extensions produce No data, not SQL errors.
"""
import argparse
import copy
import json
import os

import compile as C
import self_monitoring as S

OUT = "Dashboard_15_PostgreSQL_19_pgai_mon.json"
UID = "postgresql-19-observability"
M = "[['cluster', '=', getvariable('cluster')], ['node_name', '=', getvariable('node')]]"
DB = M[:-1] + ", ['datname', '=~', getvariable('db_re')]]"
R = S.R
# These counters are collected every 30 seconds by the full preset, not every 5
# seconds like the compiler's generic scrape default. Keep four samples in range.
RI = f"greatest({S.RI}, 120000)"


def query(metric, operation="last", database=False, group=None):
    matchers = DB if database else M
    if group is not None:
        return (f"SELECT labels, t, value FROM prom_agg('sum', '{operation}', '{metric}', "
                f"{matchers}, {R}, {RI}, p_by := {group!r})")
    args = f"'{metric}', {matchers}, {R}" + (f", {RI}" if operation in ("rate", "increase") else "")
    return f"SELECT labels, t, value FROM prom_{operation}({args})"


def rate(metric, label, database=False, group=None):
    return query(metric, "rate", database, group), label


def events(metric, label, database=False):
    return query(metric, "increase", database), label


def ratio(numerator, denominator, database=False):
    return (f"WITH a AS ({query(numerator, 'rate', database)}), "
            f"b AS ({query(denominator, 'rate', database)}) "
            "SELECT a.labels, a.t, 100 * a.value / b.value AS value FROM a JOIN b "
            "ON a.labels = b.labels AND a.t = b.t WHERE b.value > 0")


def table_sql(prefix, fields, labels, order=None, database=True, computed=None, scales=None):
    # Pivot at one aligned instant, preserving the complete source identity. Missing optional
    # fields stay NULL; they must not erase a relation that has the other fields.
    rows = "\nUNION ALL\n".join(
        f"SELECT labels, t, '{field}' AS field, value FROM ({query(prefix + field, database=database)})"
        for field in fields)
    cols = [f"labels['{label}'] AS \"{label}\"" for label in labels]
    cols += [f"max(value) FILTER (WHERE field = '{field}') * {(scales or {}).get(field, 1)} AS \"{field}\""
             for field in fields]
    sql = "WITH samples AS (" + rows + ") SELECT " + ", ".join(cols) + " FROM samples GROUP BY labels, t"
    if computed:
        sql = "SELECT *, " + ", ".join(f'{expr} AS "{name}"' for name, expr in computed.items()) + " FROM (" + sql + ")"
    ordering = ([f'"{order}" DESC NULLS LAST'] if order else []) + [f'"{label}"' for label in labels]
    sql += " ORDER BY " + ", ".join(ordering)

    return sql + " LIMIT 100"


def build():
    # Reuse the established selectors/navigation, not any legacy panels.
    with open(os.path.join(C.DASH_DIR, "Dashboard_1_Node_performance_overview.json")) as f:
        src = json.load(f)
    d = {"uid": UID, "title": "15. PostgreSQL 19 Observability", "tags": ["postgres-ai", "postgresql-19"],
         "id": None, "version": 1, "schemaVersion": 41, "editable": True, "timezone": "utc",
         "time": {"from": "now-1h", "to": "now"}, "refresh": "1m", "graphTooltip": 1,
         "description": "PostgreSQL 19 native observability. Unavailable metrics show No data. "
                        "Parallel worker and WAL buffer counters are also available with pg_stat_statements on PG 18. "
                        "Progress and recovery panels require an active operation or a standby.",
         "links": copy.deepcopy(src.get("links", [])),
         "templating": {"list": [C.compile_variable(v) for v in src["templating"]["list"]
                                  if v["name"] in ("cluster_name", "node_name", "db_name")]}, "panels": []}
    gp_range, gp_inst = C.dashboard_params(d)
    panels = d["panels"]

    def row(pid, title, y):
        panels.append({"id": pid, "type": "row", "title": title, "collapsed": False, "panels": [],
                       "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}})

    def chart(pid, title, description, y, x, width, unit, targets, maximum=None):
        defaults = S.ts_defaults(unit, min=0, noValue="No data")
        if maximum is not None:
            defaults["max"] = maximum
        panels.append({"id": pid, "type": "timeseries", "title": title, "description": description,
                       "datasource": dict(C.INFINITY), "gridPos": {"h": 8, "w": width, "x": x, "y": y},
                       "fieldConfig": {"defaults": defaults, "overrides": [
                           {"matcher": {"id": "byFrameRefID", "options": chr(65+i)}, "properties": [
                               {"id": "displayName", "value": "${__field.labels.__series}"}]}
                           for i in range(len(targets))]},
                       "options": S.legend("Max", ["mean", "max", "last"]),
                       "targets": [S.target(chr(65+i), sql, label, False, gp_range, gp_inst)
                                   for i, (sql, label) in enumerate(targets)]})

    def table(pid, title, description, y, sql, labels, fields, height=9, lookback_ms=300000, units=None):
        params = dict(gp_inst, step_ms=f"CAST({lookback_ms} AS BIGINT)")
        body = C.window_header(C.inline(sql, {}, params), True)
        target = C.infinity_target("A", body, False, [], table_keys=[])
        target["columns"] = ([{"selector": k, "text": k, "type": "string"} for k in labels] +
                             [{"selector": k, "text": k, "type": "number"} for k in fields])
        panels.append({"id": pid, "type": "table", "title": title, "description": description,
                       "datasource": dict(C.INFINITY), "gridPos": {"h": height, "w": 24, "x": 0, "y": y},
                       "fieldConfig": {"defaults": {"unit": "short", "min": 0, "noValue": "No data",
                           "custom": {"align": "auto", "cellOptions": {"type": "auto"}, "filterable": True}},
                                       "overrides": [{"matcher": {"id": "byName", "options": k.replace("_", " ")},
                                                      "properties": [{"id": "unit", "value": v}]}
                                                     for k, v in (units or {}).items()]},
                       "options": {"showHeader": True, "cellHeight": "sm"},
                       "transformations": [{"id": "organize", "options": {
                           "indexByName": {k: i for i, k in enumerate(labels + fields)},
                           "renameByName": {k: k.replace("_", " ") for k in labels + fields},
                           "excludeByName": {}}}], "targets": [target]})

    row(100, "Lock manager and fast-path", 0)
    for i, (field, title, unit, desc) in enumerate([
        ("fastpath_exceeded", "Fast-path overflows", "ops", "Lock requests exceeding fast-path capacity per second. If these rise, consider raising "
         "max_locks_per_transaction, on standbys first."),
        ("waits", "Lock waits", "ops", "Waits exceeding deadlock_timeout per second."),
        ("wait_time", "Lock wait time", "suffix:ms/s", "Accumulated lock wait milliseconds per second; concurrent waits can overlap.")]):
        chart(101+i, title, desc + " PG 19; by lock type.", 1, i*8, 8, unit,
              [rate("pgwatch_pg_stat_lock_" + field, "{{locktype}}")])

    row(200, "Query plans, parallel workers and WAL buffers", 9)
    pgss = "pgwatch_pg_stat_statements_"
    chart(201, "Generic and custom plans", "Calls per second, summed across collected statements per database. "
          "Requires pg_stat_statements 1.13; older extension versions show No data.", 10, 0, 8, "ops",
          [rate(pgss + k + "_plan_calls", "{{datname}} " + k, True, ["datname"]) for k in ("generic", "custom")])
    chart(202, "Parallel workers", "Workers requested and launched per second, summed across collected statements per database. PG 18+.",
          10, 8, 8, "ops", [rate(pgss + "parallel_workers_" + k, "{{datname}} " + label, True, ["datname"])
                             for k, label in (("to_launch", "requested"), ("launched", "launched"))])
    chart(203, "WAL buffer full events", "WAL buffer full events per second, summed across collected statements per database. PG 18+.",
          10, 16, 8, "ops", [rate(pgss + "wal_buffers_full", "{{datname}}", True, ["datname"])])

    row(300, "WAL full-page images", 18)
    chart(301, "WAL and full-page image bytes", "Total WAL and full-page image byte rates; both counters require PG 19.",
          19, 0, 12, "binBps", [rate("pgwatch_wal_" + k, "{{instance}} " + label) for k, label in
                             (("wal_bytes", "total WAL"), ("wal_fpi_bytes", "full-page images"))])
    chart(302, "Full-page image share", "FPI byte rate / total WAL byte rate. No data when total WAL rate is zero "
          "or FPI bytes are unavailable.", 19, 12, 12, "percent",
          [(ratio("pgwatch_wal_wal_fpi_bytes", "pgwatch_wal_wal_bytes"), "{{instance}} FPI share")], 100)

    row(400, "Autovacuum priority queue", 27)
    fields = ["score", "xid_score", "mxid_score", "vacuum_score", "vacuum_insert_score", "analyze_score",
              "do_vacuum", "do_analyze", "for_wraparound"]
    labels = ["datname", "schemaname", "relname"]
    table(401, "Highest-scoring relations", "Latest collected PG 19 autovacuum candidates, highest score first "
          "(up to 100; 10-minute lookback for the 5-minute collection interval). Boolean flags: 1 = yes, 0 = no. The collector retains the top 100 per database.",
          28, table_sql("pgwatch_pg_stat_autovacuum_scores_", fields, labels, "score"), labels, fields, lookback_ms=600000)

    row(500, "REPACK / CLUSTER / VACUUM FULL progress", 37)
    fields = ["heap_blks_scanned", "heap_blks_total", "heap_tuples_scanned", "heap_tuples_inserted",
              "heap_tuples_updated", "heap_tuples_deleted", "index_rebuild_count"]
    labels = ["datname", "relname", "phase", "command"]
    table(501, "REPACK / CLUSTER / VACUUM FULL operations", "Latest collected PG 19 rewrite progress, up to 100 rows. "
          "Scanned percentage is unavailable when total blocks is zero. Tuple counts and index rebuilds are gauges. "
          "Finished operations clear on the next collection (30 seconds in the full preset).",
          38, table_sql("pgwatch_pg_stat_progress_repack_", fields, labels,
                        computed={"scanned_pct": "round(100.0 * heap_blks_scanned / nullif(heap_blks_total, 0), 1)"}),
          labels, ["scanned_pct"] + fields, units={"scanned_pct": "percent"})

    row(600, "Standby recovery, slot sync and logical replication", 47)
    fields = ["promote_triggered", "last_replayed_end_lsn", "replay_end_lsn", "last_replayed_tli",
              "recovery_last_xact_time"]
    labels = ["pause_state"]
    table(601, "Recovery state and replay progress", "PG 19 standby state and replay positions (byte offsets). "
          "promote_triggered: 1 = promotion requested, 0 = no. Primary nodes show No data. "
          "Last transaction time is shown in UTC; compare replay positions across refreshes to see progress.", 48,
          table_sql("pgwatch_pg_stat_recovery_", fields, labels, database=False,
                    scales={"recovery_last_xact_time": 1000}), labels, fields, height=4,
          units={"last_replayed_end_lsn": "none", "replay_end_lsn": "none", "last_replayed_tli": "none",
                 "recovery_last_xact_time": "dateTimeAsIso"})

    chart(602, "Replication slot events", "Slot memory-limit exceedances and standby synchronization skips per interval (at least 2 minutes). "
          "The standby collector stores these under replication_slots.", 52, 0, 8, "short",
          [events("pgwatch_replication_slots_" + k, "{{slot_name}} " + label) for k, label in
           (("mem_exceeded_count", "memory exceeded"), ("slotsync_skip_count", "sync skipped"))])
    chart(603, "Subscription errors and conflicts", "PG 19 apply errors, sequence/table synchronization errors and update-deleted "
          "conflicts per interval (at least 2 minutes), by database and subscription.", 52, 8, 8, "short",
          [events("pgwatch_pg_stat_subscription_stats_" + k, "{{datname}} / {{subname}} " + label, True)
           for k, label in (("apply_error_count", "apply"), ("sync_seq_error_count", "sequence sync"), ("sync_table_error_count", "table sync"),
                            ("confl_update_deleted", "update deleted"))])
    chart(604, "Active logical-slot recovery conflicts", "PG 19 recovery conflicts with active logical slots per interval (at least 2 minutes).",
          52, 16, 8, "short", [events("pgwatch_pg_stat_database_conflicts_confl_active_logicalslot", "{{datname}}", True)])
    return d


def write(out_dir, target_url=None):
    path = os.path.join(out_dir, OUT)
    dashboard = build()
    if target_url is not None:
        targets = [t for p in dashboard["panels"] for t in p.get("targets", [])]
        targets += [v["query"]["infinityQuery"] for v in dashboard["templating"]["list"] if v["type"] == "query"]
        for target in targets:
            target["url"] = C.response_url(target_url, "csv" if target["type"] == "csv" else "objects")
    C.write_dashboard(dashboard, path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(C.HERE, "dashboards"))
    print(write(ap.parse_args().out))
