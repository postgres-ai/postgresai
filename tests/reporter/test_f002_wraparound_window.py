"""F002: the oldest database's XID age, the transaction ID counter and the oldest database's
MultiXact age, hourly over the last 7 days (postgres-ai/postgresai#549).

CheckupLoop's F002 derives the IDs used a day (protocols F002-O2), the age trend and the time to the
freeze maximum from these series instead of asking the monitoring box (postgres-ai/platform-all#1347).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from reporter import postgres_reports
from reporter.postgres_reports import PostgresReportGenerator
from reporter.report_schemas import validate_report

SETTINGS = {"autovacuum_freeze_max_age": 200_000_000, "autovacuum_multixact_freeze_max_age": 400_000_000}
T0 = 1_796_000_400


class _Reply:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code, self._body, self.text = status_code, body, str(body)

    def json(self) -> Any:
        return self._body


def _gen(monkeypatch: pytest.MonkeyPatch, series: Dict[str, Optional[List[Dict[str, Any]]]],
         status_code: int = 200) -> tuple:
    """series: metric name -> range result rows (None: the query fails)."""
    gen = PostgresReportGenerator("http://prom", use_current_time=True)
    asked: List[Dict[str, Any]] = []

    def instant(query: str) -> Dict[str, Any]:
        for name, value in SETTINGS.items():
            if f"pgwatch_pg_settings_wraparound_{name}" in query:
                return {"status": "success", "data": {"result": [{"value": [0, str(value)]}]}}
        if "pgwatch_pg_database_wraparound_age_datfrozenxid" in query:
            return {"status": "success", "data": {"result": [{"metric": {"datname": "db1"}, "value": [0, "1500"]}]}}
        return {"status": "success", "data": {"result": []}}

    def get(url: str, params: Dict[str, Any], auth: Any = None, timeout: Any = None) -> _Reply:
        assert url.endswith("/query_range")
        asked.append(params)
        for metric, rows in series.items():
            if metric in params["query"]:
                if rows is None:
                    return _Reply(200, {"status": "error", "error": "bad_data"})
                return _Reply(status_code, {"status": "success", "data": {"resultType": "matrix", "result": rows}})
        return _Reply(status_code, {"status": "success", "data": {"resultType": "matrix", "result": []}})

    monkeypatch.setattr(gen, "query_instant", instant)
    monkeypatch.setattr(gen, "_get_postgres_version_info", lambda *a, **k: {
        "version": "16.4", "server_version_num": "160004", "server_major_ver": "16", "server_minor_ver": "4"})
    monkeypatch.setattr(postgres_reports.requests, "get", get)
    return gen, asked


def _points(*values: Any) -> List[Dict[str, Any]]:
    return [{"metric": {}, "values": [[T0 + i * 3600, str(v)] for i, v in enumerate(values)]}]


@pytest.mark.unit
def test_f002_carries_the_three_series_over_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, asked = _gen(monkeypatch, {
        "pgwatch_pg_database_wraparound_age_datfrozenxid": _points(1000, 1200, 900),
        "pgwatch_pg_txid_current": _points(5000, 5300, 5600),
        "pgwatch_pg_database_wraparound_age_datminmxid": _points(0, 0, 0),
    })
    report = gen.generate_f002_wraparound_report("prod", 'node-"1"')
    validate_report(report)
    data = report["results"]['node-"1"']["data"]
    assert data["wraparound_window"] == {
        "window_seconds": 604800, "step_seconds": 3600,
        "xid_age": [[T0, 1000], [T0 + 3600, 1200], [T0 + 7200, 900]],
        "txid_current": [[T0, 5000], [T0 + 3600, 5300], [T0 + 7200, 5600]],
        "mxid_age": [[T0, 0], [T0 + 3600, 0], [T0 + 7200, 0]],
    }
    assert "wraparound_window_error" not in data
    sel = 'cluster="prod", node_name="node-\\"1\\""'
    assert [p["query"] for p in asked] == [
        f"max(pgwatch_pg_database_wraparound_age_datfrozenxid{{{sel}}})",
        f"max(pgwatch_pg_txid_current{{{sel}}})",
        f"max(pgwatch_pg_database_wraparound_age_datminmxid{{{sel}}})",
    ]
    # The same window and step CheckupLoop asked the box: 7 days at 1 h.
    assert {p["step"] for p in asked} == {"3600s"}
    assert all(round(p["end"] - p["start"]) == 604800 for p in asked)


@pytest.mark.unit
def test_no_reading_is_an_empty_series_and_a_standby_nan_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, {"pgwatch_pg_txid_current": _points("NaN", 7, "+Inf")})
    report = gen.generate_f002_wraparound_report("local", "node-01")
    validate_report(report)
    window = report["results"]["node-01"]["data"]["wraparound_window"]
    assert window["xid_age"] == [] and window["mxid_age"] == []
    assert window["txid_current"] == [[T0 + 3600, 7]]


@pytest.mark.unit
@pytest.mark.parametrize("failing", ["pgwatch_pg_database_wraparound_age_datfrozenxid", "pgwatch_pg_txid_current",
                                     "pgwatch_pg_database_wraparound_age_datminmxid"])
def test_a_failed_query_gives_no_window_never_a_partial_one(monkeypatch: pytest.MonkeyPatch, failing: str) -> None:
    rows = {m: _points(1, 2) for m in ("pgwatch_pg_database_wraparound_age_datfrozenxid", "pgwatch_pg_txid_current",
                                       "pgwatch_pg_database_wraparound_age_datminmxid")}
    rows[failing] = None
    gen, _ = _gen(monkeypatch, rows)
    report = gen.generate_f002_wraparound_report("local", "node-01")
    validate_report(report)
    data = report["results"]["node-01"]["data"]
    assert data["wraparound_window_error"] == "the monitoring query failed"
    assert "wraparound_window" not in data
    # The rest of the file is written as before.
    assert data["databases"][0]["xid"]["age"] == 1500


@pytest.mark.unit
def test_an_http_error_or_an_exception_is_a_failure_not_an_empty_window(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, {}, status_code=503)
    data = gen.generate_f002_wraparound_report("local", "node-01")["results"]["node-01"]["data"]
    assert data["wraparound_window_error"] == "the monitoring query failed"

    def boom(*a: Any, **k: Any) -> Any:
        raise ConnectionError("refused")

    monkeypatch.setattr(postgres_reports.requests, "get", boom)
    data = gen.generate_f002_wraparound_report("local", "node-01")["results"]["node-01"]["data"]
    assert data["wraparound_window_error"] == "the monitoring query failed"


@pytest.mark.unit
@pytest.mark.parametrize("body", [None, [], "ok", {"status": "success"}, {"status": "success", "data": {"result": {}}}])
def test_a_reply_that_is_not_a_range_result_is_a_failure(monkeypatch: pytest.MonkeyPatch, body: Any) -> None:
    """Never an exception that loses the whole F002 node: the window says why, the rest is written."""
    gen, _ = _gen(monkeypatch, {})
    monkeypatch.setattr(postgres_reports.requests, "get", lambda *a, **k: _Reply(200, body))
    report = gen.generate_f002_wraparound_report("local", "node-01")
    validate_report(report)
    data = report["results"]["node-01"]["data"]
    assert data["wraparound_window_error"] == "the monitoring query failed"
    assert data["databases"][0]["xid"]["age"] == 1500


@pytest.mark.unit
def test_malformed_points_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"metric": {}, "values": [["x", "1"], [T0], [T0 + 3600, "5"], None, {"a": 1}, "12"]}, "junk",
            {"values": "1"}]
    gen, _ = _gen(monkeypatch, {"pgwatch_pg_txid_current": rows})
    window = gen.generate_f002_wraparound_report("local", "node-01")["results"]["node-01"]["data"]["wraparound_window"]
    assert window["txid_current"] == [[T0 + 3600, 5]]
