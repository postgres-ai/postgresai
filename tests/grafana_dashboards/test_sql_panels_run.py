"""Every panel of the SQL dashboards (mon/grafana/dashboards) runs on pgai-mon and shows data.

The end-to-end test loads tests/grafana_dashboards/fixtures/panel_store.jsonl.gz (2 hours of a
recorded store plus synthetic series for what it lacks; see make_panel_store.py there) into a
temporary store, serves it with the pgai-mon binary named by PGAI_MON_BIN, and runs
mon/grafana/check_panels.py: Grafana's variable resolution and interpolation, then each panel's
SQL. It fails on any error and on any panel without data. Without PGAI_MON_BIN it is skipped, or fails when CI is set.

The other tests cover check_panels' reproduction of Grafana (formats, intervals, filters) and
need nothing.
"""
from __future__ import annotations

import csv
import io
import gzip
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "mon" / "grafana"))
import check_panels as CP  # noqa: E402
import compile as DC  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "panel_store.jsonl.gz"
FIXTURE_END_MS = 1794206700000  # make_panel_store.py --end-ms
QUERY_ID = "3821806407744617563"  # make_panel_store.QUERY_ID


# --------------------------------------------------------------------------------------------
# Grafana's part, reproduced
# --------------------------------------------------------------------------------------------
def test_formats_match_grafana():
    assert CP.fmt_value(["a.b"], "regex", "v") == r"a\.b"
    assert CP.fmt_value(["a", "b-c"], "regex", "v") == r"(a|b\-c)"
    assert CP.fmt_value(["a", "b"], None, "v") == "{a,b}"
    assert CP.fmt_value(["a"], None, "v") == "a"
    assert CP.fmt_value(["o'k", "x"], "sqlstring", "v") == "'o''k','x'"
    assert CP.fmt_value(["a", "b"], "queryparam", "db") == "var-db=a&var-db=b"
    assert CP.fmt_value(["a", "b"], "csv", "v") == "a,b"
    # a custom allValue is not escaped (Grafana skips formatting it)
    assert CP.fmt_value([CP.CustomAll(".+")], "regex", "v") == ".+"


def test_interpolation():
    b = CP.builtin_vars(1_000_000, 4_600_000, 5000)
    out, left = CP.interpolate("${__from} ${__to} ${__interval_ms} $db [[db]] ${db:regex} ${__from:date} ${x}",
                               {"db": ["a.b"]}, b)
    assert out.split()[:6] == ["1000000", "4600000", "5000", "a.b", "a.b", r"a\.b"]
    assert out.split()[6] == "1970-01-01T00:16:40.000Z"
    assert left == ["${x}"]
    # panel field references are not query variables
    out, left = CP.interpolate("${__field.labels.series}", {}, b)
    assert out == "${__field.labels.series}" and not left


def test_interval_is_grafanas():
    assert CP.round_interval(3600) == 5000          # 1 h / 1000 points
    assert CP.round_interval(86_400) == 60_000      # 24 h
    assert CP.round_interval(604_800) == 600_000    # 7 d
    assert CP.interval_ms(3_600_000, {}) == 5000
    assert CP.interval_ms(3_600_000, {"interval": "20s"}) == 20_000  # the panel's min interval
    assert CP.interval_ms(3_600_000, {"maxDataPoints": 100}) == 30_000


def test_filter_expression():
    f = CP.row_filter("is_na<1 && bloat_pct>0")
    assert f({"is_na": 0, "bloat_pct": 3.5})
    assert not f({"is_na": 1, "bloat_pct": 3.5})
    assert not f({"is_na": 0, "bloat_pct": None})
    with pytest.raises(ValueError):
        CP.row_filter("__import__('os')")


def test_variable_resolution_without_a_server():
    d = {"templating": {"list": [
        {"name": "top_n", "type": "custom", "query": "5, 10, 20", "current": {"value": "10"}},
        {"name": "mode", "type": "custom", "query": "Smart : a, Raw : b", "current": {"value": "zz"}},
        {"name": "q", "type": "textbox", "query": "", "current": {"value": "42"}},
    ]}}
    vars_, report = CP.resolve_variables(d, "http://127.0.0.1:9", 0, 3_600_000, {})
    assert vars_ == {"top_n": ["10"], "mode": ["a"], "q": ["42"]} and report == []


# --------------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------------
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def pgai_mon(tmp_path_factory, request):
    binary = os.environ.get("PGAI_MON_BIN")
    if not binary:
        # CI builds the binary (mon:build) for this test: a missing one is an error there.
        (pytest.fail if os.environ.get("CI") else pytest.skip)(
            "PGAI_MON_BIN is not set (path to a built pgai-mon)")
    store = tmp_path_factory.mktemp("panel_store") / "store"
    with gzip.open(FIXTURE, "rb") as src:
        data = src.read()
    if getattr(request, "param", None) == "pg18":
        # PG18/pgss1.12 fixture: generic/custom and PG19-only families absent,
        # while supported PG18 worker/buffer counters remain present.
        series = [json.loads(line) for line in data.splitlines()]
        absent = ("pgwatch_pg_stat_lock_", "pgwatch_pg_stat_autovacuum_scores_",
                  "pgwatch_pg_stat_progress_repack_", "pgwatch_pg_stat_recovery_",
                  "pgwatch_pg_stat_database_conflicts_", "pgwatch_pg_stat_subscription_stats_",
                  "pgwatch_replication_slots_mem_exceeded_count", "pgwatch_replication_slots_slotsync_skip_count",
                  "pgwatch_pg_stat_statements_generic_plan_calls", "pgwatch_pg_stat_statements_custom_plan_calls",
                  "pgwatch_wal_wal_fpi_bytes", "pgwatch_wal_wal_bytes")
        data = "".join(json.dumps(s) + "\n" for s in series
                       if not s["metric"]["__name__"].startswith(absent)).encode()
    if getattr(request, "param", None) == "delayed_scores":
        series = [json.loads(line) for line in data.splitlines()]
        for item in series:
            if item["metric"]["__name__"].startswith("pgwatch_pg_stat_autovacuum_scores_"):
                item.update(timestamps=[FIXTURE_END_MS - 420_000], values=[item["values"][-1]])
        data = "".join(json.dumps(s) + "\n" for s in series).encode()
    if getattr(request, "param", None) == "slow":
        series = [json.loads(line) for line in data.splitlines()]
        series = [s for s in series if "bloat" in s["metric"]["__name__"]]
        for s in series:
            s.update(timestamps=[FIXTURE_END_MS - 5_400_000], values=[s["values"][-1]])
        data = "".join(json.dumps(s) + "\n" for s in series).encode()
    subprocess.run([binary, "load", "--store", str(store), "--input", "-"], input=data,
                   check=True, capture_output=True, timeout=300)
    port = _free_port()
    log = open(store.parent / "serve.log", "wb")
    # "small_memory": half the default reader limit (96MB). The ASH query without the cut fails at
    # either; a fill moved back before the cut spills and succeeds at 96MB, but fails here (#545).
    extra = ["--memory-limit", "48MB"] if getattr(request, "param", None) == "small_memory" else []
    proc = subprocess.Popen(
        [binary, "serve", "--store", str(store), "--listen", f"127.0.0.1:{port}", "--no-compact", "--no-auth",
         "--metrics-yml", str(REPO_ROOT / "mon" / "metrics.yml"),
         "--macros-sql", str(REPO_ROOT / "mon" / "sql" / "macros.sql"), *extra],
        stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while True:
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            break
        except OSError:
            if proc.poll() is not None or time.time() > deadline:
                proc.kill()
                pytest.fail("pgai-mon did not start: " + (store.parent / "serve.log").read_text()[-2000:])
            time.sleep(0.2)
    yield url
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.close()
    shutil.rmtree(store, ignore_errors=True)


def pg19_targets(url, end_ms=FIXTURE_END_MS, absent=False, interval_ms=30_000):
    path = REPO_ROOT / "mon/grafana/dashboards/Dashboard_15_PostgreSQL_19_pgai_mon.json"
    d = json.loads(path.read_text())
    variables, _ = CP.resolve_variables(d, url, end_ms - 3_600_000, end_ms, {})
    if absent:
        # Keep real selector identities; ask for a time before ANY metric in the store.
        end_ms -= 86_400_000
    for p in CP.walk(d["panels"]):
        for target in p.get("targets", []):
            sql, left = CP.interpolate(target["url_options"]["data"], variables,
                                       CP.builtin_vars(end_ms - 3_600_000, end_ms, interval_ms))
            assert not left
            result = CP.post(url, sql, fmt="csv" if target["type"] == "csv" else "objects",
                             columns=target["columns"])
            assert "error" not in result, (p["id"], result)
            yield p["id"], target["refId"], result["rows"]


def test_pg19_missing_metrics_are_empty_not_errors(pgai_mon):
    results = list(pg19_targets(pgai_mon, absent=True))
    assert results
    assert all(not rows for _, _, rows in results)


@pytest.mark.parametrize("pgai_mon", ["pg18"], indirect=True)
def test_pg18_optional_metrics(pgai_mon):
    results = {(pid, ref): rows for pid, ref, rows in pg19_targets(pgai_mon)}
    for (pid, ref), rows in results.items():
        assert bool(rows) == (pid in (202, 203)), (pid, ref, rows[:1])


@pytest.mark.parametrize("pgai_mon", ["delayed_scores"], indirect=True)
def test_pg19_scores_tolerate_a_late_scrape(pgai_mon):
    rows = next(rows for pid, ref, rows in pg19_targets(pgai_mon) if pid == 401)
    assert [(r["relname"], r["score"]) for r in rows] == [("t120", 7), ("t119", 3)]


def test_pg19_rates_at_five_second_grafana_resolution(pgai_mon):
    expected = {(101, "A"): 0.1, (102, "A"): 0.2, (103, "A"): 0.3,
                (201, "A"): 0.2, (201, "B"): 0.3, (202, "A"): 0.1,
                (202, "B"): 2 / 30, (203, "A"): 1 / 30}
    seen = set()
    for pid, ref, rows in pg19_targets(pgai_mon, interval_ms=5000):
        if (pid, ref) in expected:
            seen.add((pid, ref))
            assert rows and len(rows) == 721
            assert all(r["value"] == pytest.approx(expected[pid, ref]) for r in rows)
            if pid >= 201:
                assert all("other_database" not in r["__series"] for r in rows)
    assert seen == set(expected)


def test_pg19_values_and_identity(pgai_mon):
    results = {(pid, ref): rows for pid, ref, rows in pg19_targets(pgai_mon)}
    assert all(results.values())
    shares = results[302, "A"]
    assert {round(row["value"], 6) for row in shares} == {25, 50}
    assert len(shares) == 2 * len({r["time"] for r in shares})  # no cross-identity join
    scores = results[401, "A"]
    assert [(r["relname"], r["score"]) for r in scores] == [("t120", 7), ("t119", 3)]
    assert scores[0]["schemaname"] == "app"
    assert scores[0]["for_wraparound"] == 0
    repack = results[501, "A"][0]
    assert repack["heap_blks_scanned"] == 500
    assert repack["heap_blks_total"] == 1000
    assert repack["phase"] == "seq scanning heap"
    assert repack["relname"] == "app.t119" and repack["scanned_pct"] == 50
    other = results[501, "A"][1]
    assert other["relname"] == "app.t120" and other["scanned_pct"] is None
    assert other["heap_blks_scanned"] == 1000
    recovery = results[601, "A"][0]
    assert recovery["pause_state"] == "not paused" and recovery["promote_triggered"] == 0
    assert recovery["last_replayed_end_lsn"] == 102590
    assert recovery["replay_end_lsn"] == 102690
    assert recovery["last_replayed_tli"] == 2
    assert recovery["recovery_last_xact_time"] == FIXTURE_END_MS
    assert all(r["value"] == pytest.approx(4) for r in results[603, "A"])
    assert all(row["value"] >= 0 for row in results[101, "A"])



def test_every_panel_has_data(pgai_mon, tmp_path):
    out = tmp_path / "panels.json"
    rc = CP.main(["--url", pgai_mon, "--now-ms", str(FIXTURE_END_MS), "--var", f"query_id={QUERY_ID}",
                  "--json", str(out), "--quiet"])
    results = json.loads(out.read_text())
    assert len(results) == 17
    bad = [(r["file"], p["panel"], p["title"], p["class"],
            [t.get("error") for t in p["targets"] if t.get("error")])
           for r in results for p in r["panels"] if p["class"] not in ("data", "none")]
    assert not bad, json.dumps(bad, indent=1)
    verr = [(r["file"], v) for r in results for v in r["variable_queries"] if v["class"] != "data"]
    assert not verr, verr
    assert rc == 0
    # every query panel ran (only rows and text panels have no targets)
    assert sum(1 for r in results for p in r["panels"] if p["class"] == "data") >= 180


@pytest.mark.parametrize("dashboard,panel_id,expected", [
    (4, 3, {"query_id": QUERY_ID}),
    (8, 5, {"schema": "app", "table_name": "t119"}),
])
def test_data_link_labels_have_values(pgai_mon, dashboard, panel_id, expected):
    path = next((REPO_ROOT / "mon/grafana/dashboards").glob(f"Dashboard_{dashboard}_*.json"))
    panel = next(p for p in CP.walk(json.loads(path.read_text())["panels"]) if p.get("id") == panel_id)
    variables, _ = CP.resolve_variables(
        json.loads(path.read_text()), pgai_mon, FIXTURE_END_MS - 3_600_000, FIXTURE_END_MS, {})
    for target in panel["targets"]:
        sql, left = CP.interpolate(target["url_options"]["data"], variables,
                                   CP.builtin_vars(FIXTURE_END_MS - 3_600_000, FIXTURE_END_MS, 30_000))
        assert not left
        result = CP.post(pgai_mon, sql, fmt="csv" if target["type"] == "csv" else "objects", columns=target["columns"])
        assert "error" not in result, result
        assert set(expected) <= set(result["columns"])
        assert result["rows"]
        # Some wait events have no query ID; the fixture's known query must still reach the link.
        assert all(label in row for row in result["rows"] for label in expected)
        assert any(all(row[label] == value for label, value in expected.items()) for row in result["rows"])


def with_series_ids(rows):
    labels = sorted({r["label_set"] or "" for r in rows})
    ids = {label: str(i).zfill(len(str(len(labels)))) for i, label in enumerate(labels, 1)}
    return [{**{k: v for k, v in r.items() if k != "label_set"},
             "__sid": ids[r["label_set"] or ""]} for r in rows]


def test_ash_label_dictionary_matches_per_row_formatting(pgai_mon):
    # Empty, missing and unusual labels must keep exactly the same Grafana series identity.
    labels = """SELECT row_number() OVER () AS k, labels FROM (VALUES
      (map(['wait_event_type','wait_event','query_id'], ['IO','DataFileRead','42'])),
      (map(['wait_event_type','wait_event'], ['IO','DataFileRead'])),
      (map(['wait_event_type','wait_event'], ['', 'é\"\\event'])),
      (map(['query_id'], ['42'])),
      (map()), (NULL::MAP(VARCHAR,VARCHAR))
    ) s(labels)"""
    sql = f"""WITH names AS MATERIALIZED ({labels}), r AS MATERIALIZED (
      SELECT k, t, value FROM names
      CROSS JOIN (VALUES (30000::BIGINT, 1.0), (60000, 0.0)) v(t,value)
    )
    SELECT labels, t, value FROM r JOIN names USING (k)"""
    cols = ["labels", "t", "value"]
    legend = "{{wait_event_type}} - {{wait_event}} - {{query_id}}"
    plain = CP.post(pgai_mon, f"WITH q AS ({sql}) SELECT CAST(t AS BIGINT) AS time, "
                    f"CAST(value AS DOUBLE) AS value, {DC.legend_expr(legend, cols)} AS __series, "
                    f"{DC.auto_legend(cols)} AS label_set FROM q")
    once = CP.post(pgai_mon, DC.wrap(sql, cols, legend, [], ash=True))
    assert "error" not in plain and "error" not in once, (plain, once)
    assert once["columns"] == ["time", "value", "__series", "__sid"]
    ordered = lambda rows: sorted(rows, key=lambda r: json.dumps(r, sort_keys=True))
    assert len(plain["rows"]) == 12
    assert ordered(with_series_ids(plain["rows"])) == ordered(once["rows"])
    generic = CP.post(pgai_mon, DC.wrap(sql, cols, legend, []))
    assert "error" not in generic, generic
    assert ordered(generic["rows"]) == ordered(with_series_ids(plain["rows"]))
    compact = CP.post(pgai_mon, DC.wrap(sql, cols, legend, [], ash=True,
                      legend_column="__series", series_id=False,
                      by=["wait_event_type", "wait_event", "query_id"]))
    assert "error" not in compact, compact
    # Without label_set, groups with equal legends (here: no labels, and NULL labels) are numbered.
    plain_name = lambda s: re.sub(r" #\d+$", "", s)
    renamed = [dict(time=r["time"], value=r["value"], __series=plain_name(r["__series"])) for r in compact["rows"]]
    expected = [{k: v for k, v in r.items() if k != "label_set"} for r in plain["rows"]]
    assert ordered(renamed) == ordered(expected)
    assert len({r["__series"] for r in compact["rows"]}) == 6



@pytest.mark.parametrize("dashboard,panel_id", [(3, 19), (4, 2), (4, 3), (1, 38), (1, 7),
                                               (2, 4), (8, 5), (8, 7), (14, 11)])
def test_csv_matches_objects(pgai_mon, dashboard, panel_id):
    path = next((REPO_ROOT / "mon/grafana/dashboards").glob(f"Dashboard_{dashboard}_*.json"))
    dash = json.loads(path.read_text())
    panel = next(p for p in CP.walk(dash["panels"]) if p.get("id") == panel_id)
    variables, _ = CP.resolve_variables(dash, pgai_mon, FIXTURE_END_MS - 3_600_000,
                                        FIXTURE_END_MS, {"query_id": [QUERY_ID]})
    nonempty = 0
    for target in panel["targets"]:
        assert target["type"] == "csv"
        sql, left = CP.interpolate(target["url_options"]["data"], variables,
                                   CP.builtin_vars(FIXTURE_END_MS - 3_600_000, FIXTURE_END_MS, 30_000))
        assert not left
        req = urllib.request.Request(pgai_mon + "/sql?format=csv", sql.encode(),
                                     {"Content-Type": "text/plain"})
        with urllib.request.urlopen(req) as response:
            assert response.headers["Content-Type"] == "text/csv; charset=utf-8"
            body = response.read()
        assert len(body) <= 5 * 1024 * 1024
        parsed = csv.DictReader(io.StringIO(body.decode()))
        rows = list(parsed)
        assert parsed.fieldnames == [c["selector"] for c in target["columns"]]
        assert "__series" in parsed.fieldnames
        nonempty += bool(rows)
        times = [int(r["time"]) for r in rows]
        assert times == sorted(times)
        for row in rows:
            row.update(time=int(row["time"]), value=float(row["value"]))
        objects = CP.post(pgai_mon, sql)
        assert "error" not in objects, objects
        # Ties in time may arrive in a different order across executions.
        ordered = lambda rs: sorted(rs, key=lambda r: json.dumps(r, sort_keys=True))
        # CSV represents SQL NULL as an empty field, including an absent query_id link label.
        expected = [{k: "" if v is None else v for k, v in row.items()} for row in objects["rows"]]
        assert ordered(rows) == ordered(expected)
    assert nonempty, "the panel fixture must exercise points, not only empty responses"


@pytest.mark.parametrize("ash", [False, True])
@pytest.mark.parametrize("literal_suffix", [False, True])
@pytest.mark.parametrize("series_id", [False, True])
def test_equal_legends_stay_apart(pgai_mon, ash, literal_suffix, series_id):
    """Equal legends use IDs when emitted, otherwise collision-safe numbering."""
    tail = "SELECT labels, t, value FROM r JOIN names USING (k)"
    literal = "IO - a - b #2" if literal_suffix else "Lock - x"
    suffix_group = "['IO', 'a - b #2']" if literal_suffix else "['Lock', 'x']"
    inner = ("WITH r AS (SELECT k, t, value FROM (VALUES (['IO', 'a - b'], 1.0), (['IO - a', 'b'], 2.0), "
             f"({suffix_group}, 3.0)) v(k, value) CROSS JOIN (VALUES (1000), (2000)) ts(t)), "
             "names AS (SELECT k, map(['wait_event_type', 'wait_event'], k) AS labels "
             "FROM (SELECT DISTINCT k FROM r))\n" + tail)
    by = ["wait_event_type", "wait_event"]
    sql = DC.wrap(inner, ["labels", "t", "value"], "{{wait_event_type}} - {{wait_event}}", [], ash=ash,
                  legend_column="__series", series_id=series_id, by=by)
    got = CP.post(pgai_mon, sql)
    assert "error" not in got, got
    numbered = "IO - a - b ##2" if literal_suffix else "IO - a - b #2"
    if series_id:
        numbered = "IO - a - b"
        assert len({r["__sid"] for r in got["rows"]}) == 3
    assert len(got["rows"]) == 6
    for t in (1000, 2000):
        assert sorted((r["__series"], r["value"]) for r in got["rows"] if r["time"] == t) == sorted([
            ("IO - a - b", 1.0), (numbered, 2.0), (literal, 3.0)])


@pytest.mark.parametrize("mapped", [False, True])
def test_dictionary_preserves_nullable_labels_and_equal_legends(pgai_mon, mapped):
    labels = "map(['a', 'b'], [a, b]) AS labels" if mapped else "a, b"
    cols = ["labels", "t", "value"] if mapped else ["a", "b", "t", "value"]
    inner = (f"SELECT {labels}, t, value FROM (VALUES ('same', 'x', 1.0), ('same', NULL, 2.0), "
             "(NULL, 'y', 3.0)) v(a, b, value) CROSS JOIN (VALUES (1000), (2000)) ts(t)")
    got = CP.post(pgai_mon, DC.wrap(inner, cols, "{{a}}", ["b"]))
    # The old per-point projection is an independent oracle for the dictionary join.
    expected = CP.post(pgai_mon, f"WITH q AS ({inner}) SELECT t AS time, CAST(value AS DOUBLE) AS value, "
                       f"{DC.legend_expr('{{a}}', cols)} AS __series, {DC.label_expr(cols, 'b')} AS b, "
                       f"{DC.auto_legend(cols)} AS label_set FROM q")
    assert "error" not in got and "error" not in expected, (got, expected)
    ordered = lambda rows: sorted(rows, key=lambda r: json.dumps(r, sort_keys=True))
    assert len(got["rows"]) == 6
    assert ordered(got["rows"]) == ordered(with_series_ids(expected["rows"]))


@pytest.mark.parametrize("ash", [False, True])
def test_series_ids_sort_after_legend_before_link_labels(pgai_mon, ash):
    # More than nine equal legends catch lexicographic rank sorting (1, 10, 11, 2).
    inner = ("WITH names AS (SELECT i AS k, map(['id', 'link', 'legend'], "
             "[lpad(CAST(i AS VARCHAR), 2, '0'), CAST(20 - i AS VARCHAR), "
             "CASE WHEN i = 1 THEN 'z' ELSE 'a' END]) AS labels FROM range(1, 13) v(i)), "
             "r AS (SELECT k, t, CAST(k AS DOUBLE) AS value FROM names "
             "CROSS JOIN (VALUES (1000), (2000)) ts(t))\n"
             "SELECT labels, t, value FROM r JOIN names USING (k)")
    sql = DC.wrap(inner, ["labels", "t", "value"], "{{legend}}", ["link"], ash=ash)
    target = DC.infinity_target("A", sql, False, ["link"])
    got = CP.post(pgai_mon, sql, fmt="csv", columns=target["columns"])
    assert "error" not in got, got
    assert len(got["rows"]) == 24
    keys = sorted(c["selector"] for c in target["columns"] if c["type"] == "string")
    assert keys == ["__series", "__sid", "link"]
    for t in (1000, 2000):
        rows = sorted((r for r in got["rows"] if r["time"] == t),
                      key=lambda r: tuple(r[k] for k in keys))
        assert [r["value"] for r in rows] == list(range(2, 13)) + [1]
        assert [r["__sid"] for r in rows] == [f"{i:02}" for i in range(2, 13)] + ["01"]
        assert [r["link"] for r in rows] == [str(20 - i) for i in list(range(2, 13)) + [1]]


def test_series_id_without_label_columns(pgai_mon):
    sql = DC.wrap("SELECT t, 1.0 AS value FROM (VALUES (1000), (2000)) v(t)",
                  ["t", "value"], "total", [])
    got = CP.post(pgai_mon, sql)
    assert "error" not in got, got
    assert got["rows"] == [dict(time=t, value=1.0, __series="total", __sid="1")
                           for t in (1000, 2000)]


def test_grafana_e2e_sends_csv_target_unchanged(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("grafana_panels", REPO_ROOT / "tests/e2e/grafana_panels.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = next((REPO_ROOT / "mon/grafana/dashboards").glob("Dashboard_4_*.json"))
    target = next(p for p in CP.walk(json.loads(path.read_text())["panels"]) if p.get("id") == 3)["targets"][0]
    sent = []
    def request(path, body):
        sent.append(body["queries"][0])
        return 200, {"results": {"A": {"frames": [{"data": {"values": [[1], [2]]}}]}}}
    monkeypatch.setattr(module, "req", request)
    assert module.ds_query(target, DC.INFINITY)[0] == "data"
    assert target["type"] == "csv"
    assert all(sent[0][key] == value for key, value in target.items())


def test_ash_panel_moving_times_within_step_hit_cache(pgai_mon):
    path = next((REPO_ROOT / "mon/grafana/dashboards").glob("Dashboard_4_*.json"))
    panel = next(p for p in CP.walk(json.loads(path.read_text())["panels"]) if p.get("id") == 3)
    variables = {k: [v] for k, v in dict(
        cluster_name="local", node_name="node-01", db_name="target_database",
        wait_event_type=CP.CustomAll(".*"), wait_event=CP.CustomAll(".*"),
    ).items()}
    def request(offset):
        end = FIXTURE_END_MS - FIXTURE_END_MS % 30000 + offset
        sql, left = CP.interpolate(panel["targets"][0]["url_options"]["data"], variables,
                                   CP.builtin_vars(end - 6420000, end, 30000))
        assert not left
        # Isolate this request from other fixture queries in the module's shared server.
        sql += "\n-- moving-window regression"
        return urllib.request.Request(pgai_mon + "/sql?format=csv", sql.encode(),
                                      {"Content-Type": "text/plain"})
    with urllib.request.urlopen(request(1)) as response:
        assert response.headers["x-pgai-cache"] == "miss"
        first = response.read()
    with urllib.request.urlopen(request(2)) as response:
        assert response.headers["x-pgai-cache"] == "hit"
        assert response.read() == first
    with urllib.request.urlopen(request(30001)) as response:
        assert response.headers["x-pgai-cache"] == "miss"
    assert len(list(csv.DictReader(io.StringIO(first.decode())))) > 0


@pytest.mark.parametrize("budget,start,expected", [
    (32000, 0, [(0, 0.5, "IO"), (10, 3.0, "IO"), (20, 0.0, "IO")]),
    (4, 0, [(0, 1.75, "IO"), (20, 0.0, "IO")]),
    (4, -10, [(-10, 1.75, "IO"), (20, 0.0, "IO")]),
])
def test_ash_group_names_preserve_sparse_instance_normalization(pgai_mon, budget, start, expected):
    sql = DC.case_sql({"sql_file": "sql/reports/dash/ash_by.sql"})
    sql = sql.replace("32000::BIGINT", f"{budget}::BIGINT")
    # Feed the aggregation stage directly; evaluator bucket semantics have their own tests.
    for metric, relation in (("pgwatch_wait_events_total", "waits"), ("up", "up_rows")):
        sql, count = re.subn(
            rf"prom_sum_over_time\('{metric}',[\s\S]*?getvariable\('interval_ms'\)\)",
            f"(SELECT labels, t, value FROM {relation})", sql,
        )
        assert count == 1
    inputs = """WITH waits AS (
      SELECT map(['instance','wait_event_type','wait_event','query_id'],
                 [instance,wet,'DataFileRead','42']) AS labels, t, value
      FROM (VALUES ('a','IO',0,1.0), ('a','IO',20,2.0), ('b','IO',10,9.0),
                   ('orphan','Lock',0,100.0)) v(instance,wet,t,value)
    ), up_rows AS (
      SELECT map(['instance'], [instance]) AS labels, t, value
      FROM (VALUES ('a',0,2.0), ('a',10,2.0), ('a',20,0.0),
                   ('b',0,4.0), ('b',10,3.0), ('b',20,2.0)) v(instance,t,value)
    ), sampled AS ("""
    sql = sql.replace("WITH sampled AS (", inputs, 1)
    sql = DC.inline(sql, dict(by=["wait_event_type", "wait_event", "query_id"], max_groups=ASH_ALL,
                              start_ms=start, end_ms=30, step_ms=10), None)
    result = CP.post(pgai_mon, DC.wrap(sql, ["labels", "t", "value"], "{{wait_event_type}}", [], ash=True))
    assert "error" not in result, result
    assert [(r["time"], r["value"], r["__series"]) for r in result["rows"]] == expected


@pytest.mark.parametrize("pgai_mon", ["slow"], indirect=True)
@pytest.mark.parametrize("dashboard,panel_id", [(8, 8), (8, 2), (9, 33), (9, 32), (10, 2), (10, 22)])
def test_slow_bloat_chart_has_last_run_on_short_range(pgai_mon, dashboard, panel_id):
    path = next((REPO_ROOT / "mon/grafana/dashboards").glob(f"Dashboard_{dashboard}_*.json"))
    panel = next(p for p in CP.walk(json.loads(path.read_text())["panels"]) if p.get("id") == panel_id)
    target = next(t for t in panel["targets"] if t["refId"] == "A")
    variables = {k: [v] for k, v in dict(
        cluster_name="local", node_name="node-01", db_name="target_database",
        datname="target_database", schema_name="app", table_name="t119",
        index_name="t119_unused", top_n="10",
    ).items()}
    sql, left = CP.interpolate(target["url_options"]["data"], variables,
                               CP.builtin_vars(FIXTURE_END_MS - 3_600_000, FIXTURE_END_MS, 30_000))
    assert not left
    result = CP.post(pgai_mon, sql)
    assert "error" not in result, result
    assert result["rows"], f"D{dashboard:02d} {panel_id}A is empty with a 90-minute-old sample"


ASH_BUDGET = 32_000
ASH_ALL = 2 ** 62  # max_groups that keeps every group: the query before #545


def _ash_query(dashboard, panel_id, start, end, step, interval, max_groups=ASH_ALL):
    by = ["wait_event_type", "wait_event"] + (["query_id"] if panel_id == 3 else [])
    selection = "query" if dashboard == 3 else "wet_we" if panel_id == 3 else "wet"
    sql = DC.inline(DC.case_sql({"sql_file": "sql/reports/dash/ash_by.sql"}), dict(
        by=by, filter=selection, cluster="local", node="node-01",
        db_re="target_database", wet_re=".*", we_re=".*", query_id=QUERY_ID, max_groups=max_groups,
        start_ms=start, end_ms=end, step_ms=step, interval_ms=interval,
    ), None)
    # The pre-budget query: the original per-step aggregation and names, without coarsening.
    original = sql.split(", sizing AS (", 1)[0].replace(", fine AS (", ", r AS (")
    original += "\nSELECT labels, t, value FROM r JOIN names USING (k)"
    legend = " - ".join("{{" + k + "}}" for k in by)
    def wrap(q):
        return DC.wrap(q, ["labels", "t", "value"], legend,
                       ["query_id"] if panel_id == 3 else [], ash=True,
                       legend_column="__series", series_id=False, by=by)
    return wrap(sql), wrap(original)


def _csv_body(url, sql):
    req = urllib.request.Request(url + "/sql?format=csv", sql.encode(), {"Content-Type": "text/plain"})
    with urllib.request.urlopen(req) as response:
        return response.read()


@pytest.mark.parametrize("dashboard,panel_id", [(3, 19), (4, 2), (4, 3)])
def test_ash_below_budget_preserves_csv_bytes(pgai_mon, dashboard, panel_id):
    sql, original = _ash_query(dashboard, panel_id, FIXTURE_END_MS - 3_600_000,
                               FIXTURE_END_MS, 30_000, 30_000)
    got, fine = _csv_body(pgai_mon, sql), _csv_body(pgai_mon, original)
    assert len(got.splitlines()) > 1
    # SQL orders by time only; ties may arrive in a different order.
    assert sorted(got.splitlines()) == sorted(fine.splitlines())


@pytest.mark.parametrize("dashboard,panel_id", [(3, 19), (4, 2), (4, 3)])
def test_ash_over_budget_preserves_series_and_bucket_means(pgai_mon, dashboard, panel_id):
    from collections import defaultdict
    from math import ceil

    end, span = FIXTURE_END_MS - 300_000, 3_600_000
    probe, _ = _ash_query(dashboard, panel_id, end - span, end, 30_000, 30_000)
    groups = len({r["__series"] for r in csv.DictReader(io.StringIO(_csv_body(pgai_mon, probe).decode()))})
    assert groups > 0
    steps = ASH_BUDGET // groups + 3
    steps += steps % 2 == 0  # Leave a partial last bucket.
    step = span // (steps - 1)
    start = end - (steps - 1) * step
    # A fine evaluation grid with the fixture's 30 s scrape window keeps this fixture small.
    sql, original = _ash_query(dashboard, panel_id, start, end, step, 30_000)
    fine = list(csv.DictReader(io.StringIO(_csv_body(pgai_mon, original).decode())))
    got = list(csv.DictReader(io.StringIO(_csv_body(pgai_mon, sql).decode())))
    assert groups * steps > ASH_BUDGET
    assert len(fine) > ASH_BUDGET
    assert 0 < len(got) <= ASH_BUDGET
    assert {r["__series"] for r in got} == {r["__series"] for r in fine}
    assert [int(r["time"]) for r in got] == sorted(int(r["time"]) for r in got)
    factor = ceil(steps / (ASH_BUDGET // groups))
    expected = defaultdict(list)
    for row in fine:
        bucket = start + ((int(row["time"]) - start) // step // factor) * step * factor
        expected[(row["__series"], row.get("query_id"), bucket)].append(float(row["value"]))
    actual = {(r["__series"], r.get("query_id"), int(r["time"])): float(r["value"]) for r in got}
    assert len(actual) == len(got)
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        assert actual[key] == pytest.approx(sum(values) / len(values)), key
    assert any(v == 0 for values in expected.values() for v in values)
    assert any(v > 0 for values in expected.values() for v in values)
    assert any(len(v) < factor for v in expected.values())  # Partial last bucket or telemetry gap.


def _ash_rows(url, sql):
    """{(legend, query_id): {time: value}} of a chart response."""
    from collections import defaultdict
    out = defaultdict(dict)
    for r in csv.DictReader(io.StringIO(_csv_body(url, sql).decode())):
        out[(r["__series"], r.get("query_id") or "")][int(r["time"])] = float(r["value"])
    return out


def _other(kind, with_query_id):
    """The (legend, query_id) of a type's aggregate: every label but the type is '$other$'."""
    return (f"{kind} - $other$" + (" - $other$" if with_query_id else ""), "$other$" if with_query_id else "")


def _check_top_n(every, got, n, with_query_id, folded_types=None):
    """`got` (max_groups = n) against `every` (every group): the n largest groups by their total,
    point for point; the rest summed per wait event type into '<type> - $other$' groups, except a
    type with one cut group, which keeps it as it is (#545). Returns the folded types."""
    from collections import defaultdict
    totals = sorted(((sum(v.values()), s) for s, v in every.items()), reverse=True)
    assert totals[n - 1][0] > totals[n][0], "a tie at the boundary: choose another n"
    top, rest = [s for _, s in totals[:n]], [s for _, s in totals[n:]]
    by_kind = defaultdict(list)
    for s in rest:
        by_kind[s[0].split(" - ", 1)[0]].append(s)
    kept = top + [ss[0] for ss in by_kind.values() if len(ss) == 1]
    expected = defaultdict(lambda: defaultdict(float))
    for kind, ss in by_kind.items():
        for s in ss if len(ss) > 1 else ():
            for t, v in every[s].items():
                expected[_other(kind, with_query_id)][t] += v
    assert expected, "nothing folded: choose another n"
    if folded_types is not None:
        assert {s[0].split(" - ", 1)[0] for s in expected} == folded_types
    assert set(got) == set(kept) | set(expected)
    for s in kept:
        assert got[s] == every[s], s
    for s, points in expected.items():
        assert got[s].keys() == points.keys(), s
        for t, v in points.items():
            assert got[s][t] == pytest.approx(v), (s, t)
    # The stack keeps its height at every step.
    for t in {t for v in every.values() for t in v}:
        assert sum(v.get(t, 0) for v in got.values()) == \
            pytest.approx(sum(v.get(t, 0) for v in every.values())), t
    return {s[0].split(" - ", 1)[0] for s in expected}


def _ash_synthetic(by, inputs, max_groups, start, end, step, tail=None, budget=None):
    """ash_by.sql over `inputs` (SQL defining relations `waits` and `up_rows`, labels/t/value) in
    place of the store: the chart target (wrapped as compile.py does), or the SQL up to `tail`."""
    sql = DC.case_sql({"sql_file": "sql/reports/dash/ash_by.sql"})
    for metric, relation in (("pgwatch_wait_events_total", "waits"), ("up", "up_rows")):
        sql, count = re.subn(rf"prom_sum_over_time\('{metric}',[\s\S]*?getvariable\('interval_ms'\)\)",
                             f"(SELECT labels, t, value FROM {relation})", sql)
        assert count == 1
    sql = sql.replace("WITH sampled AS (", "WITH " + inputs + ", sampled AS (", 1)
    if budget is not None:
        sql = sql.replace("32000::BIGINT", f"{budget}::BIGINT")
    sql = DC.inline(sql, dict(by=by, max_groups=max_groups, start_ms=start, end_ms=end, step_ms=step), None)
    if tail is not None:
        return sql.split("\nSELECT labels, t, value FROM r JOIN names USING (k)")[0] + "\n" + tail
    legend = " - ".join("{{" + k + "}}" for k in by)
    return DC.wrap(sql, ["labels", "t", "value"], legend, ["query_id"] if "query_id" in by else [], ash=True,
                   legend_column="__series", series_id=False, by=by)


def _values_inputs(waits, ups):
    """`inputs` for _ash_synthetic from (instance, type, event, query_id, t, value) and
    (instance, t, value) tuples."""
    w = ", ".join(f"('{i}','{a}','{b}','{q}',{t},{v!r})" for i, a, b, q, t, v in waits)
    u = ", ".join(f"('{i}',{t},{v!r})" for i, t, v in ups)
    return (f"waits AS (SELECT map(['instance','wait_event_type','wait_event','query_id'], [instance,wet,we,qid]) "
            f"AS labels, t, value FROM (VALUES {w}) v(instance,wet,we,qid,t,value)), "
            f"up_rows AS (SELECT map(['instance'], [instance]) AS labels, t, value "
            f"FROM (VALUES {u}) v(instance,t,value))")


@pytest.mark.parametrize("dashboard,panel_id", [(3, 19), (4, 2), (4, 3)])
def test_ash_top_n_on_the_store(pgai_mon, dashboard, panel_id):
    # #545: the bounded query against the query that keeps every group (#514's), on the fixture store.
    window = (FIXTURE_END_MS - 3_600_000, FIXTURE_END_MS, 30_000, 30_000)
    every = _ash_rows(pgai_mon, _ash_query(dashboard, panel_id, *window)[0])
    assert every
    # max_groups at or above the group count keeps the result as it was.
    assert _ash_rows(pgai_mon, _ash_query(dashboard, panel_id, *window, max_groups=len(every))[0]) == every
    if (dashboard, panel_id) == (4, 3):
        # 4 groups: CPU* with the empty query ID and with QUERY_ID (equal totals), two smaller ones.
        assert len(every) == 4
        # max_groups=2: the 2 cut ones are of 2 types, one each, so they keep their names and values.
        assert _ash_rows(pgai_mon, _ash_query(dashboard, panel_id, *window, max_groups=2)[0]) == every
        # max_groups=1: the tie goes to the smaller key (the empty query ID); the two cut CPU*
        # groups fold, the single cut Client group stays (the real selector and filters, end to end).
        got = _ash_rows(pgai_mon, _ash_query(dashboard, panel_id, *window, max_groups=1)[0])
        cpu = [s for s in every if s[0].startswith("CPU* - ") and s[1]]
        kept = {s for s in every if s not in cpu}
        assert len(cpu) == 2 and ("CPU* - CPU* - ", "") in kept
        assert set(got) == kept | {_other("CPU*", True)}
        for s in kept:
            assert got[s] == every[s], s
        for t in every[cpu[0]]:
            assert got[_other("CPU*", True)][t] == pytest.approx(every[cpu[0]][t] + every[cpu[1]][t])


def _many_groups(with_query_id):
    """60 groups with the query ID (5 without) of 4 wait event types, on 2 exporter instances with
    different scrape counts and a step without scrapes (t=300), sparse points."""
    import random
    rnd = random.Random(545)
    kinds = [("IO", "DataFileRead"), ("IO", "WALSync"), ("Lock", "tuple"), ("LWLock", "BufferMapping"),
             ("CPU*", "CPU*")]
    waits, steps = [], range(0, 600, 10)
    for g in range(60):
        wet, we = kinds[g % len(kinds)]
        qid = str(1000 + g) if with_query_id else ""
        weight = (g + 1) ** -1.2
        for t in steps:
            for instance in ("a", "b"):
                if rnd.random() < 0.6 * weight + 0.02 or (t, instance) == (g * 10, "a"):
                    waits.append((instance, wet, we, qid, t, float(rnd.randint(1, 6))))
    ups = [(i, t, n_up) for t in steps for i, n_up in (("a", 4.0), ("b", 2.0)) if t != 300]
    return _values_inputs(waits, ups), len(steps)


@pytest.mark.parametrize("with_query_id,n,folded", [
    (False, 1, set()), (False, 3, set()), (True, 1, {"IO", "Lock", "LWLock", "CPU*"}),
    (True, 7, {"IO", "Lock", "LWLock", "CPU*"}), (True, 20, {"IO", "Lock", "LWLock", "CPU*"}),
])
def test_ash_top_n_on_many_groups(pgai_mon, with_query_id, n, folded):
    # #545 at the shape of a busy node, against the query that keeps every group (#514's).
    by = ["wait_event_type", "wait_event"] + (["query_id"] if with_query_id else [])
    inputs, steps = _many_groups(with_query_id)
    every = _ash_rows(pgai_mon, _ash_synthetic(by, inputs, ASH_ALL, 0, 590, 10))
    assert len(every) == (60 if with_query_id else 5)
    got = _ash_rows(pgai_mon, _ash_synthetic(by, inputs, n, 0, 590, 10))
    if not folded:  # 5 groups; every type has at most one cut group, so nothing folds
        assert got == every
    else:
        _check_top_n(every, got, n, with_query_id, folded)
    # The cut comes before the zero fill: the fill holds only the kept groups and the aggregates.
    def count(max_groups, tail):
        rows = CP.post(pgai_mon, _ash_synthetic(by, inputs, max_groups, 0, 590, 10, tail=tail))
        assert "error" not in rows, rows
        return rows["rows"][0]["n"]
    filled = count(n, "SELECT count(*) AS n FROM filled")
    assert filled == count(n, "SELECT count(*) AS n FROM (SELECT DISTINCT k, instance FROM w)") * steps
    assert filled <= (n + 4) * 2 * steps
    assert count(ASH_ALL, "SELECT count(*) AS n FROM filled") == \
        count(ASH_ALL, "SELECT count(*) AS n FROM (SELECT DISTINCT k, instance FROM sampled)") * steps


@pytest.mark.parametrize("with_query_id", [False, True])
def test_ash_top_n_ties_keep_the_smaller_key(pgai_mon, with_query_id):
    # Five equal IO groups, one Lock group: the kept ones are the same on every run. Without the
    # query ID (dashboard 04 panel 2, dashboard 03 panel 19) the IO groups are five events.
    def io(x):
        return ("a", "IO", "DataFileRead", str(x), 0, 1.0) if with_query_id else ("a", "IO", f"Ev{x}", "", 0, 1.0)
    waits = [io(x) for x in (1005, 1003, 1001, 1004, 1002)] + [("a", "Lock", "tuple", "7", 10, 9.0)]
    inputs = _values_inputs(waits, [("a", 0, 1.0), ("a", 10, 1.0)])
    by = ["wait_event_type", "wait_event"] + (["query_id"] if with_query_id else [])
    runs = [_ash_rows(pgai_mon, _ash_synthetic(by, inputs, 3, 0, 10, 10)) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    kept = ({("Lock - tuple - 7", "7"), ("IO - DataFileRead - 1001", "1001"), ("IO - DataFileRead - 1002", "1002")}
            if with_query_id else {("Lock - tuple", ""), ("IO - Ev1001", ""), ("IO - Ev1002", "")})
    assert set(runs[0]) == kept | {_other("IO", with_query_id)}
    assert runs[0][_other("IO", with_query_id)] == {0: 3.0, 10: 0.0}


def test_ash_top_n_single_cut_group_and_group_without_scrapes(pgai_mon):
    # A type with one cut group keeps it under its own name. A group whose samples meet no
    # scrape ranks last and is drawn as zeros, as before the cut.
    waits = [("a", "IO", "DataFileRead", "1", 0, 5.0), ("a", "IO", "DataFileRead", "2", 0, 4.0),
             ("a", "IO", "WALSync", "3", 10, 3.0), ("a", "Lock", "tuple", "4", 10, 1.0),
             ("a", "LWLock", "WALWrite", "5", 20, 7.0)]  # t=20: no scrape
    inputs = _values_inputs(waits, [("a", 0, 1.0), ("a", 10, 1.0)])
    by = ["wait_event_type", "wait_event", "query_id"]
    every = _ash_rows(pgai_mon, _ash_synthetic(by, inputs, ASH_ALL, 0, 20, 10))
    assert every[("LWLock - WALWrite - 5", "5")] == {0: 0.0, 10: 0.0}
    got = _ash_rows(pgai_mon, _ash_synthetic(by, inputs, 1, 0, 20, 10))
    # IO: two cut groups fold; Lock and LWLock: one cut group each, kept as they are.
    assert set(got) == {("IO - DataFileRead - 1", "1"), _other("IO", True),
                        ("Lock - tuple - 4", "4"), ("LWLock - WALWrite - 5", "5")}
    assert got[_other("IO", True)] == {0: 4.0, 10: 3.0}
    for s in got:
        if s != _other("IO", True):
            assert got[s] == every[s], s
    assert _ash_rows(pgai_mon, _ash_synthetic(by, inputs, 4, 0, 20, 10)) == every


def _ash_max_groups():
    """cases.ASH_MAX_GROUPS, the limit the dashboards ship with (one value for every ASH case)."""
    limits = {c["params"]["max_groups"] for c in DC.load_cases()
              if c.get("sql_file") == "sql/reports/dash/ash_by.sql"}
    assert len(limits) == 1, limits
    return limits.pop()


# #545's size: 3,000 query IDs of 4 types over 2,880 steps (24 h at 30 s), generated in SQL: half the
# samples go to 37 busy query IDs, half spread over all 3,000.
THOUSANDS_STEPS, THOUSANDS_STEP = 2880, 30_000
THOUSANDS = (
    "waits AS (SELECT map(['instance','wait_event_type','wait_event','query_id'], "
    "['a', ['IO','Lock','LWLock','CPU*'][1 + q % 4], 'ev' || CAST(q % 3 AS VARCHAR), CAST(q AS VARCHAR)]) "
    f"AS labels, (i * 7919 % {THOUSANDS_STEPS}) * {THOUSANDS_STEP} AS t, 1.0 + i % 5 AS value "
    "FROM (SELECT i, CASE WHEN i % 2 = 0 THEN i % 37 ELSE (i // 2) % 3000 END AS q FROM range(60000) r(i))), "
    f"up_rows AS (SELECT map(['instance'], ['a']) AS labels, i * {THOUSANDS_STEP} AS t, 1.0 AS value "
    f"FROM range({THOUSANDS_STEPS}) r(i))")


def _thousands(max_groups, **kw):
    return _ash_synthetic(["wait_event_type", "wait_event", "query_id"], THOUSANDS, max_groups,
                          0, (THOUSANDS_STEPS - 1) * THOUSANDS_STEP, THOUSANDS_STEP, **kw)


def test_ash_top_n_on_a_node_with_thousands_of_query_ids(pgai_mon):
    # Without the cut the fill would hold 3,000 x 2,880 = 8.6 M rows; with the shipped limit n, at
    # most (n + 4) x 2,880, which the 32,000-row budget then coarsens by whole buckets (#514),
    # $other$ included.
    from collections import defaultdict
    from math import ceil
    n, steps, step = _ash_max_groups(), THOUSANDS_STEPS, THOUSANDS_STEP
    sampled = CP.post(pgai_mon, _thousands(n, tail="SELECT count(DISTINCT k) AS n FROM sampled"))
    assert sampled["rows"][0]["n"] == 3000
    filled = CP.post(pgai_mon, _thousands(n, tail="SELECT count(*) AS n FROM filled"))
    assert filled["rows"][0]["n"] <= (n + 4) * steps
    got = list(csv.DictReader(io.StringIO(_csv_body(pgai_mon, _thousands(n)).decode())))
    fine = list(csv.DictReader(io.StringIO(_csv_body(pgai_mon, _thousands(n, budget=10 ** 9)).decode())))
    series = {r["__series"] for r in fine}
    assert len(series) == n + 4 and {_other(k, True)[0] for k in ("IO", "Lock", "LWLock", "CPU*")} <= series
    assert {r["__series"] for r in got} == series
    assert 0 < len(got) <= ASH_BUDGET < len(fine)
    factor = ceil(steps / (ASH_BUDGET // len(series)))
    expected = defaultdict(list)
    for r in fine:
        expected[(r["__series"], (int(r["time"]) // step // factor) * factor * step)].append(float(r["value"]))
    actual = {(r["__series"], int(r["time"])): float(r["value"]) for r in got}
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        assert actual[key] == pytest.approx(sum(values) / len(values)), key


@pytest.mark.parametrize("pgai_mon", ["small_memory"], indirect=True)
def test_ash_shipped_limit_fits_where_the_unbounded_fill_does_not(pgai_mon):
    # The bound itself, at #545's size and half the default reader memory: the shipped limit
    # answers; without the cut (the query before #545) the reader runs out of memory. A fill moved
    # back before the cut under any CTE name fails here, and so does a limit of a few hundred
    # groups (measured: 100 answers, 200 fails). The thousands test above fails from 31: its
    # uncoarsened comparison query then passes http.max_rows (100,000). A limit of 21-30 passes
    # every test; its fill is still (n + types) x steps.
    n = _ash_max_groups()
    assert len(_csv_body(pgai_mon, _thousands(n)).splitlines()) > 1
    with pytest.raises(urllib.error.HTTPError) as exc:
        _csv_body(pgai_mon, _thousands(ASH_ALL))
    assert exc.value.code == 413
    assert b"out_of_memory" in exc.value.read()


def test_ash_cases_bound_the_groups():
    cases = [c for c in DC.load_cases() if c.get("sql_file") == "sql/reports/dash/ash_by.sql"]
    assert sorted(c["id"] for c in cases) == ["D3/19A_ash_query", "D4/2A_ash_by_event", "D4/3A_ash_by_event_query"]
    n = _ash_max_groups()  # cases.ASH_MAX_GROUPS; the thousands and memory tests above bound it
    for path in ("Dashboard_3_Single_query_analysis_pgai_mon.json",
                 "Dashboard_4_Wait_Sampling_Dashboard_pgai_mon.json"):
        dashboard = json.loads((REPO_ROOT / "mon/grafana/dashboards" / path).read_text())
        bodies = [t["url_options"]["data"] for p in CP.walk(dashboard["panels"]) for t in p.get("targets", [])
                  if "pgwatch_wait_events_total" in t.get("url_options", {}).get("data", "")
                  and "list_transform((['wait_event_type', 'wait_event'" in t["url_options"]["data"]]
        assert bodies, path
        for body in bodies:
            # The groups are cut before the zero fill, not after it (the row counts are tested above).
            assert f"rn <= ({n}::BIGINT)" in body
            assert body.index("group_rank AS (") < body.index("group_keep AS (") < body.index(", w AS (") \
                < body.index("filled AS (")
            assert "FROM sampled s JOIN group_keep r USING (k)" in body
            assert "FROM (SELECT DISTINCT k, instance FROM w) d" in body


def test_ash_whole_buckets_fit_budget(pgai_mon):
    sql = DC.case_sql({"sql_file": "sql/reports/dash/ash_by.sql"})
    sizing = sql.split(", sizing AS (", 1)[1].split(", r AS (", 1)[0]
    sql = "WITH names AS (SELECT * FROM range(3)), sizing AS (" + sizing + " SELECT factor FROM coarsening"
    sql = DC.inline(sql.replace("32000::BIGINT", "5::BIGINT"), dict(start_ms=0, end_ms=20, step_ms=10), None)
    got = CP.post(pgai_mon, sql)
    assert "error" not in got, got
    # ceil(3 * 3 / 5) = 2 would emit six rows, above the five-row budget.
    assert got["rows"] == [{"factor": 3}]


def test_ash_long_legend_csv_fits_budget(pgai_mon):
    # PG17's longest combined wait type/event, a signed query ID, and a long numeric value.
    labels = "map(['wait_event_type','wait_event','query_id'], ['Timeout','RecoveryRetrieveRetryInterval','-9223372036854775808'])"
    sql = f"""WITH names AS (SELECT ['x'] AS k, {labels} AS labels),
    r AS (SELECT ['x'] AS k, 1794206700000 + i * 30000 AS t, 1.2345678901234567 AS value
          FROM range({ASH_BUDGET}) v(i))
    SELECT labels, t, value FROM r JOIN names USING (k)"""
    wrapped = DC.wrap(sql, ["labels", "t", "value"],
                      "{{wait_event_type}} - {{wait_event}} - {{query_id}}", ["query_id"], ash=True,
                      legend_column="__series", series_id=False, by=["wait_event_type", "wait_event", "query_id"])
    body = _csv_body(pgai_mon, wrapped)
    assert len(body.splitlines()) == ASH_BUDGET + 1
    row_bytes = len(body.splitlines(keepends=True)[1])
    assert row_bytes * 80_000 > 5 * 1024 * 1024
    assert len(body) < 5 * 1024 * 1024
    with pytest.raises(urllib.error.HTTPError) as exc:
        _csv_body(pgai_mon, wrapped.replace(f"range({ASH_BUDGET})", "range(80000)"))
    assert exc.value.code == 413
    assert b"result_too_large" in exc.value.read()


@pytest.mark.parametrize("shipped", [False, True])
def test_ash_empty_range_keeps_empty_result(pgai_mon, shipped):
    sql, original = _ash_query(4, 3, FIXTURE_END_MS + 3_600_000, FIXTURE_END_MS + 7_200_000, 100, 30_000,
                               max_groups=_ash_max_groups() if shipped else ASH_ALL)
    got = _csv_body(pgai_mon, sql)
    assert got == _csv_body(pgai_mon, original)
    assert len(got.splitlines()) == 1


@pytest.mark.parametrize("span,interval", [
    (60_499, 30_000), (60_500, 30_000), (6 * 86_400_000, 600_000),
    (7 * 86_400_000, 600_000), (30 * 86_400_000, 7_200_001),
    (90 * 86_400_000, 7_200_000),
])
@pytest.mark.parametrize("instant", [False, True])
def test_compiler_window_parameters_match_previous_sql(pgai_mon, span, interval, instant):
    # Compare the new transport against the original DuckDB expressions, not Python rounding.
    old = dict(DC.GRAFANA_PARAMS if instant else DC.GRAFANA_PARAMS_RANGE)
    if instant:
        old["start_ms"] = old["end_ms"]
    new = DC.dashboard_params({})[int(instant)]
    names = ("start_ms", "end_ms", "step_ms", "interval_ms", "rate_interval_ms", "range_ms")
    select = lambda params: "SELECT " + ", ".join(f"{params[k]} AS {k}" for k in names)
    builtins = CP.builtin_vars(FIXTURE_END_MS + 1234 - span, FIXTURE_END_MS + 1234, interval)
    previous, left = CP.interpolate(select(old), {}, builtins)
    assert not left
    current, left = CP.interpolate(DC.window_header(select(new), instant), {}, builtins)
    assert not left
    before = CP.post(pgai_mon, previous)
    after = CP.post(pgai_mon, current)
    assert "error" not in before, before
    assert "error" not in after, after
    assert after["rows"] == before["rows"]
