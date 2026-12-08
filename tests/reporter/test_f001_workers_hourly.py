"""F001: the autovacuum worker pool per hour over the 7-day window (postgres-ai/postgresai#556).

CheckupLoop's F001 draws the "Autovacuum worker pool — active vs max" chart (protocols F001-S2)
from these series instead of asking the monitoring box (postgres-ai/platform-all#1303).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from reporter import postgres_reports
from reporter.postgres_reports import PostgresReportGenerator
from reporter.report_schemas import validate_report

T0 = 1_796_000_400


class _Reply:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code, self._body, self.text = status_code, body, str(body)

    def json(self) -> Any:
        return self._body


def _gen(monkeypatch: pytest.MonkeyPatch, series: Dict[str, Optional[List[Dict[str, Any]]]],
         status_code: int = 200) -> tuple:
    """series: a needle of the hourly query -> range result rows (None: the query fails)."""
    gen = PostgresReportGenerator("http://prom", use_current_time=True)
    asked: List[Dict[str, Any]] = []

    def instant(query: str) -> Dict[str, Any]:
        if "pgwatch_settings_configured" in query and "count by" not in query:
            return {"status": "success", "data": {"result": [
                {"metric": {"setting_name": "autovacuum", "setting_value": "on"}, "value": [0, "1"]}]}}
        return {"status": "success", "data": {"result": []}}

    def get(url: str, params: Dict[str, Any], auth: Any = None, timeout: Any = None) -> _Reply:
        assert url.endswith("/query_range")
        asked.append(params)
        for needle, rows in series.items():
            if needle in params["query"]:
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


PEAK = "max(max_over_time(pgwatch_pg_autovacuum_workers_active_workers"
MEAN = "avg(avg_over_time(pgwatch_pg_autovacuum_workers_active_workers"
LIMIT = "max(max_over_time(pgwatch_pg_autovacuum_workers_max_workers"


@pytest.mark.unit
def test_f001_carries_the_worker_pool_per_hour(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, asked = _gen(monkeypatch, {PEAK: _points(0, 3, 1), MEAN: _points(0, 1.23456, 0.5), LIMIT: _points(3, 3, 3)})
    report = gen.generate_f001_autovacuum_settings_report("prod", 'node-"1"')
    validate_report(report)
    node = report["results"]['node-"1"']
    assert node["autovacuum_workers_hourly"] == {
        "window_seconds": 604800, "step_seconds": 3600,
        "active_peak": [[T0, 0], [T0 + 3600, 3], [T0 + 7200, 1]],
        "active_mean": [[T0, 0], [T0 + 3600, 1.2346], [T0 + 7200, 0.5]],
        "max_workers": [[T0, 3], [T0 + 3600, 3], [T0 + 7200, 3]],
    }
    assert "autovacuum_workers_hourly_error" not in node
    # Each query is scoped to the node (labels escaped), over 7 days at a 1 h step.
    assert len(asked) == 3
    for params in asked:
        assert 'cluster="prod", node_name="node-\\"1\\""' in params["query"]
        assert params["step"] == "3600s"
        assert params["end"] - params["start"] == pytest.approx(604800, abs=1)


@pytest.mark.unit
@pytest.mark.parametrize("failing", [PEAK, MEAN, LIMIT])
def test_f001_a_failed_query_gives_the_error_never_a_partial_window(monkeypatch: pytest.MonkeyPatch,
                                                                     failing: str) -> None:
    series: Dict[str, Optional[List[Dict[str, Any]]]] = {PEAK: _points(1), MEAN: _points(0.5), LIMIT: _points(3)}
    series[failing] = None
    gen, _ = _gen(monkeypatch, series)
    report = gen.generate_f001_autovacuum_settings_report("prod", "node-1")
    validate_report(report)
    node = report["results"]["node-1"]
    assert node["autovacuum_workers_hourly_error"] == "the monitoring query failed"
    assert "autovacuum_workers_hourly" not in node


@pytest.mark.unit
def test_f001_an_http_error_is_a_failure_not_an_empty_window(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, {}, status_code=503)
    node = gen.generate_f001_autovacuum_settings_report("prod", "node-1")["results"]["node-1"]
    assert node["autovacuum_workers_hourly_error"] == "the monitoring query failed"


@pytest.mark.unit
def test_f001_no_readings_is_an_empty_series_and_non_finite_values_are_left_out(
        monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, {PEAK: [{"metric": {}, "values": [[T0, "NaN"], [T0 + 3600, "2"], ["x", "1"]]}]})
    report = gen.generate_f001_autovacuum_settings_report("prod", "node-1")
    validate_report(report)
    hourly = report["results"]["node-1"]["autovacuum_workers_hourly"]
    assert hourly["active_peak"] == [[T0 + 3600, 2]]
    assert hourly["active_mean"] == [] and hourly["max_workers"] == []


@pytest.mark.unit
def test_f001_from_a003_carries_it_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """The normal path (F001 from the A003 settings) adds the same dynamics."""
    gen, _ = _gen(monkeypatch, {PEAK: _points(2), MEAN: _points(0.25), LIMIT: _points(3)})
    a003 = gen.generate_a003_settings_report("prod", "node-1")
    report = gen.generate_f001_from_a003(a003, "node-1", cluster="prod")
    node = report["results"]["node-1"]
    assert node["autovacuum_workers_hourly"]["active_peak"] == [[T0, 2]]
