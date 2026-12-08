"""F005: the top indexes' estimated bloat over the 7-day window (postgres-ai/postgresai#559).

CheckupLoop's F005 draws its F005-S1 chart (the top 5 indexes by estimated bloat over the window,
only when a series moved) from this series instead of asking the monitoring box
(postgres-ai/platform-all#1363).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from reporter import postgres_reports
from reporter.postgres_reports import PostgresReportGenerator
from reporter.report_schemas import validate_report

DB = "app"
T0 = 1_796_000_400
STEP = 3 * 3600
INDEXES = [("public", "orders", "orders_pkey", 5_000_000), ("public", "items", "items_pkey", 1_000)]


class _Reply:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code, self._body, self.text = status_code, body, str(body)

    def json(self) -> Any:
        return self._body


def _instant(query: str) -> Dict[str, Any]:
    if "pgwatch_pg_btree_bloat_" in query and "_over_time" in query and "[7d]" not in query and "sum(" not in query:
        return {"status": "success", "data": {"result": [
            {"metric": {"datname": DB, "schemaname": s, "tblname": t, "idxname": i}, "value": [0, str(v)]}
            for s, t, i, v in INDEXES]}}
    return {"status": "success", "data": {"result": []}}


def _gen(monkeypatch: pytest.MonkeyPatch, rows: Optional[List[Dict[str, Any]]], status_code: int = 200) -> tuple:
    """rows: the bloat window's range result (None: the query fails). Every other range query has no rows."""
    gen = PostgresReportGenerator("http://prom", use_current_time=True)
    asked: List[Dict[str, Any]] = []

    def get(url: str, params: Dict[str, Any], auth: Any = None, timeout: Any = None) -> _Reply:
        assert url.endswith("/query_range")
        if "pgwatch_pg_btree_bloat_bloat_size" not in params["query"]:
            return _Reply(200, {"status": "success", "data": {"resultType": "matrix", "result": []}})
        asked.append(params)
        if rows is None:
            return _Reply(200, {"status": "error", "error": "bad_data"})
        return _Reply(status_code, {"status": "success", "data": {"resultType": "matrix", "result": rows}})

    monkeypatch.setattr(gen, "get_all_databases", lambda *a, **k: [DB])
    monkeypatch.setattr(gen, "query_instant", _instant)
    monkeypatch.setattr(gen, "query_range", lambda *a, **k: [])
    monkeypatch.setattr(gen, "_get_postgres_version_info", lambda *a, **k: {
        "version": "16.4", "server_version_num": "160004", "server_major_ver": "16", "server_minor_ver": "4"})
    monkeypatch.setattr(postgres_reports.requests, "get", get)
    return gen, asked


def _row(schema: str, table: str, index: str, values: List[Any], at: int = T0) -> Dict[str, Any]:
    return {"metric": {"schemaname": schema, "tblname": table, "idxname": index},
            "values": [[at + n * STEP, str(v)] for n, v in enumerate(values)]}


def _entry(report: Dict[str, Any], node: str = "node-1") -> Dict[str, Any]:
    return report["results"][node]["data"][DB]


@pytest.mark.unit
def test_f005_carries_the_top_indexes_over_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [_row("public", "orders", "orders_pkey", [4_000_000, "4500000.6", 5_000_000]),
            # in the top 5 at the last step only: points at that step alone
            _row("public", "items", "items_pkey", [1_000], at=T0 + 2 * STEP)]
    gen, asked = _gen(monkeypatch, rows)
    report = gen.generate_f005_btree_bloat_report("prod", 'node-"1"')
    validate_report(report)
    entry = _entry(report, 'node-"1"')
    assert entry["bloat_window"] == {
        "window_seconds": 604800, "step_seconds": STEP, "top": 5,
        "indexes": [
            {"schema_name": "public", "table_name": "items", "index_name": "items_pkey",
             "points": [[T0 + 2 * STEP, 1_000]]},
            {"schema_name": "public", "table_name": "orders", "index_name": "orders_pkey",
             "points": [[T0, 4_000_000], [T0 + STEP, 4_500_001], [T0 + 2 * STEP, 5_000_000]]},
        ],
    }
    assert "bloat_window_error" not in entry
    # The box's F005-S1 query, ranked per database (labels escaped), label variants of one index merged
    # first, catalog indexes and pgwatch's $other$ row left out; 7 days, 3 h step, the end on a step.
    assert len(asked) == 1
    query = asked[0]["query"]
    assert query.startswith("topk(5, max by (schemaname, tblname, idxname) (last_over_time(pgwatch_pg_btree_bloat_bloat_size{")
    assert 'cluster="prod", node_name="node-\\"1\\"", datname="app"' in query
    assert 'schemaname!~"[$]other[$]|pg_catalog|information_schema|pg_toast"' in query and query.endswith("[3h])))")
    assert asked[0]["step"] == f"{STEP}s"
    assert asked[0]["end"] - asked[0]["start"] == pytest.approx(604800, abs=1)
    assert asked[0]["end"] % STEP == 0


@pytest.mark.unit
def test_f005_a_failed_query_gives_the_error_never_a_partial_window(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, None)
    report = gen.generate_f005_btree_bloat_report("prod", "node-1")
    validate_report(report)
    entry = _entry(report)
    assert entry["bloat_window_error"] == "the monitoring query failed"
    assert "bloat_window" not in entry


@pytest.mark.unit
def test_f005_an_http_error_is_a_failure_not_an_empty_window(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, [], status_code=503)
    entry = _entry(gen.generate_f005_btree_bloat_report("prod", "node-1"))
    assert entry["bloat_window_error"] == "the monitoring query failed"


@pytest.mark.unit
def test_f005_no_readings_is_an_empty_window_and_bad_values_are_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    gen, _ = _gen(monkeypatch, [])
    report = gen.generate_f005_btree_bloat_report("prod", "node-1")
    validate_report(report)
    assert _entry(report)["bloat_window"]["indexes"] == []

    rows = [{"metric": {"schemaname": "public", "tblname": "orders", "idxname": "orders_pkey"},
             "values": [[T0, "NaN"], [T0 + STEP, "7"], ["x", "1"], [T0 + 2 * STEP, "+Inf"]]},
            # every value bad: no index at all
            {"metric": {"schemaname": "public", "tblname": "items", "idxname": "items_pkey"}, "values": [[T0, "NaN"]]}]
    gen, _ = _gen(monkeypatch, rows)
    report = gen.generate_f005_btree_bloat_report("prod", "node-1")
    validate_report(report)
    assert _entry(report)["bloat_window"]["indexes"] == [
        {"schema_name": "public", "table_name": "orders", "index_name": "orders_pkey", "points": [[T0 + STEP, 7]]}]


@pytest.mark.unit
def test_f005_every_database_and_node_gets_the_same_step_aligned_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """One end per run, on a step: a run that crosses a 3-hour mark between two databases or two nodes still gives
    them the same stamps (CheckupLoop ranks the databases and nodes together at each stamp)."""
    gen, asked = _gen(monkeypatch, [_row("public", "orders", "orders_pkey", [1])])
    monkeypatch.setattr(gen, "get_all_databases", lambda *a, **k: [DB, "other"])
    clock = iter(range(T0 + STEP - 1, T0 + 1000 * STEP, STEP))  # every read of the clock is one step later
    monkeypatch.setattr(postgres_reports.time, "time", lambda: float(next(clock)))
    report = gen.generate_f005_btree_bloat_report("prod", "node-1")
    validate_report(report)
    gen.generate_f005_btree_bloat_report("prod", "node-2")
    assert len(asked) == 4
    assert [p["query"].count(f'datname="{db}"') for p, db in zip(asked, (DB, "other") * 2)] == [1, 1, 1, 1]
    ends = {p["end"] for p in asked}
    assert len(ends) == 1 and next(iter(ends)) % STEP == 0 and {p["start"] for p in asked} == {next(iter(ends)) - 604800}
