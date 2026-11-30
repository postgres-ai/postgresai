"""A002: the minor versions each node reported over the last 7 days (postgres-ai/postgresai#544).

CheckupLoop's A013 states "the minor version was stable over the window" (protocols A013-O1) from
these values instead of asking the monitoring box (postgres-ai/platform-all#1334).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from reporter.postgres_reports import PostgresReportGenerator
from reporter.report_schemas import validate_report

VERSION = [
    {"metric": {"setting_name": "server_version", "setting_value": "16.4"}},
    {"metric": {"setting_name": "server_version_num", "setting_value": "160004"}},
]


def _gen(monkeypatch: pytest.MonkeyPatch, window: Optional[List[Dict[str, Any]]],
         tagged: Optional[List[Dict[str, Any]]] = None) -> tuple:
    gen = PostgresReportGenerator("http://prom", use_current_time=True)
    asked: List[str] = []

    def fake(query: str) -> Dict[str, Any]:
        asked.append(query)
        if query.startswith("count by (setting_value)"):
            rows = window
        elif query.startswith("count by (tag_setting_value)"):
            rows = tagged if tagged is not None else []
        elif 'setting_name=~"server_version|server_version_num"' in query:
            rows = VERSION
        else:
            rows = []
        return {} if rows is None else {"status": "success", "data": {"result": rows}}

    monkeypatch.setattr(gen, "query_instant", fake)
    return gen, asked


@pytest.mark.unit
def test_a002_carries_each_version_the_node_reported_over_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, asked = _gen(monkeypatch, [{"metric": {"setting_value": "160004"}, "value": [0, "1"]},
                                    {"metric": {"setting_value": "160003"}, "value": [0, "1"]}])
    report = gen.generate_a002_version_report("prod", 'node-"1"')
    validate_report(report)
    data = report["results"]['node-"1"']["data"]
    assert data["version"]["server_version_num"] == "160004"
    assert data["server_version_nums_in_window"] == ["160003", "160004"]
    assert data["versions_window_seconds"] == 604800
    assert "versions_window_error" not in data
    window = [q for q in asked if q.startswith("count by (setting_value)")]
    assert window == ['count by (setting_value) (max_over_time(pgwatch_settings_configured'
                      '{cluster="prod", node_name="node-\\"1\\"", setting_name="server_version_num"}[7d]))']


@pytest.mark.unit
def test_one_version_over_the_window_is_one_value(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, [{"metric": {"setting_value": "160004"}, "value": [0, "1"]}])
    data = gen.generate_a002_version_report("local", "node-01")["results"]["node-01"]["data"]
    assert data["server_version_nums_in_window"] == ["160004"]


@pytest.mark.unit
def test_the_older_tagged_labels_are_read_too(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, [], tagged=[{"metric": {"tag_setting_value": "150010"}, "value": [0, "1"]}])
    data = gen.generate_a002_version_report("local", "node-01")["results"]["node-01"]["data"]
    assert data["server_version_nums_in_window"] == ["150010"]


@pytest.mark.unit
def test_a_failed_query_gives_no_window_even_when_the_other_schema_has_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """The failed schema may have held another minor version: a partial set must not read as "stable"."""
    gen, _ = _gen(monkeypatch, None, tagged=[{"metric": {"tag_setting_value": "150010"}, "value": [0, "1"]}])
    data = gen.generate_a002_version_report("local", "node-01")["results"]["node-01"]["data"]
    assert data["versions_window_error"] == "the monitoring query failed"
    assert "server_version_nums_in_window" not in data


@pytest.mark.unit
def test_both_label_schemas_count_and_the_values_sort_as_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A box whose labels changed inside the window has values under both; 90624 sorts before 100001."""
    gen, _ = _gen(monkeypatch, [{"metric": {"setting_value": "100001"}, "value": [0, "1"]}],
                  tagged=[{"metric": {"tag_setting_value": "90624"}, "value": [0, "1"]}])
    data = gen.generate_a002_version_report("local", "node-01")["results"]["node-01"]["data"]
    assert data["server_version_nums_in_window"] == ["90624", "100001"]


@pytest.mark.unit
@pytest.mark.parametrize("window, reason", [
    ([], "monitoring has no server_version_num reading in the window"),
    (None, "the monitoring query failed"),
])
def test_no_window_says_why_and_never_claims_stable(monkeypatch: pytest.MonkeyPatch, window, reason) -> None:
    gen, _ = _gen(monkeypatch, window)
    report = gen.generate_a002_version_report("local", "node-01")
    validate_report(report)
    data = report["results"]["node-01"]["data"]
    assert data["versions_window_error"] == reason
    assert "server_version_nums_in_window" not in data and "versions_window_seconds" not in data
