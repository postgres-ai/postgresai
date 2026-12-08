"""H002: the facts a drop decision rests on, as the box's metric store has them.

- supports_fk and idx_is_btree are value series of the unused_indexes metric
  (mon/metrics.yml), not labels; an index the series does
  not cover is unknown (None), never "no foreign key".
- the definition comes from the metric's index_definition label when the sink
  has none (the undo statement needs it).
- stats_reset is labelled database_name on pgwatch's stats_reset metric.
- the window: 0 scans in every monitored reading from the first one in the
  lookback to now (protocols checkup-acceptance-criteria/H002: H002-O2,
  checklist Q1), with restarts and resets inside it flagged; per table, the
  updates and HOT share over that window (H002-O5).
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from reporter.postgres_reports import PostgresReportGenerator
from reporter.report_schemas import validate_report

NOW = 1_793_660_000.0
FIRST = NOW - 3 * 86400  # first monitored reading, three days ago


def _idx(index: str, table: str = "accounts", extra: Dict[str, str] | None = None) -> Dict[str, str]:
    return {"datname": "app", "schema_name": "public", "table_name": table, "index_name": index,
            "reason": "Never Used Indexes", **(extra or {})}


def _gen(monkeypatch: pytest.MonkeyPatch, responses: Dict[str, Any]) -> PostgresReportGenerator:
    gen = PostgresReportGenerator("http://prom", use_current_time=True)
    seen: List[str] = []

    def fake(query: str) -> Dict[str, Any]:
        seen.append(query)
        for needle, rows in responses.items():
            if needle in query:
                rows = rows(query) if callable(rows) else rows
                return {"status": "success", "data": {"result": rows}}
        return {"status": "success", "data": {"result": []}}

    monkeypatch.setattr(gen, "query_instant", fake)
    monkeypatch.setattr(gen, "get_all_databases", lambda *a, **k: ["app"])
    monkeypatch.setattr(gen, "get_index_definitions_from_sink", lambda db: {})
    monkeypatch.setattr(gen, "_get_postgres_version_info", lambda *a, **k: {
        "version": "17.6", "server_version_num": "170006", "server_major_ver": "17", "server_minor_ver": "6"})
    monkeypatch.setattr("reporter.postgres_reports.time.time", lambda: NOW)
    gen.seen = seen  # type: ignore[attr-defined]
    return gen


def _responses(**over: Any) -> Dict[str, Any]:
    labels_a = _idx("idx_a", extra={"index_definition": "CREATE INDEX idx_a ON public.accounts USING btree (a)"})
    labels_b = _idx("idx_b", table="orders")
    base: Dict[str, Any] = {
        "pgwatch_db_size_size_b": [{"metric": {"datname": "app"}, "value": [NOW, "100000000"]}],
        "pgwatch_db_stats_postmaster_uptime_s": [{"metric": {}, "value": [NOW, str(20 * 86400)]}],
        # pgwatch labels stats_reset with database_name, not datname
        "pgwatch_stats_reset_stats_reset_epoch{": lambda q: (
            [{"metric": {"database_name": "app"}, "value": [NOW, str(NOW - 30 * 86400)]}]
            if 'database_name="app"' in q else []),
        "pgwatch_unused_indexes_index_size_bytes": [
            {"metric": labels_a, "value": [NOW, "2097152"]},
            {"metric": labels_b, "value": [NOW, "1048576"]},
        ],
        "pgwatch_unused_indexes_supports_fk": [
            {"metric": labels_a, "value": [NOW, "0"]},
            {"metric": labels_b, "value": [NOW, "1"]},
        ],
        "pgwatch_unused_indexes_idx_is_btree": [
            {"metric": labels_a, "value": [NOW, "1"]},
            {"metric": labels_b, "value": [NOW, "1"]},
        ],
        "min_over_time(timestamp(pgwatch_unused_indexes_idx_scan": [
            {"metric": labels_a, "value": [NOW, str(FIRST)]},
            {"metric": labels_b, "value": [NOW, str(FIRST + 86400)]},
        ],
        "pgwatch_unused_indexes_idx_scan{": [{"metric": {}, "value": [NOW, "0"]}],
        "increase(pgwatch_table_stats_n_tup_upd{": [
            {"metric": {"schema": "public", "table_name": "accounts"}, "value": [NOW, "1000"]},
            {"metric": {"schema": "public", "table_name": "orders"}, "value": [NOW, "0"]},
        ],
        "increase(pgwatch_table_stats_n_tup_hot_upd{": [
            {"metric": {"schema": "public", "table_name": "accounts"}, "value": [NOW, "250"]},
        ],
        "increase(pgwatch_table_stats_n_tup_ins{": [
            {"metric": {"schema": "public", "table_name": "accounts"}, "value": [NOW, "40"]},
        ],
    }
    base.update(over)
    return base


def _db(report: Dict[str, Any]) -> Dict[str, Any]:
    return report["results"]["node-1"]["data"]["app"]


@pytest.mark.unit
def test_h002_flags_come_from_their_series(monkeypatch: pytest.MonkeyPatch) -> None:
    db = _db(_gen(monkeypatch, _responses()).generate_h002_unused_indexes_report("local", "node-1"))
    by = {i["index_name"]: i for i in db["unused_indexes"]}
    assert by["idx_a"]["supports_fk"] is False and by["idx_b"]["supports_fk"] is True
    assert by["idx_a"]["idx_is_btree"] is True


@pytest.mark.unit
def test_h002_flag_unknown_without_its_series(monkeypatch: pytest.MonkeyPatch) -> None:
    db = _db(_gen(monkeypatch, _responses(pgwatch_unused_indexes_supports_fk=[]))
             .generate_h002_unused_indexes_report("local", "node-1"))
    assert all(i["supports_fk"] is None for i in db["unused_indexes"])


@pytest.mark.unit
def test_h002_definition_from_the_metric_label(monkeypatch: pytest.MonkeyPatch) -> None:
    db = _db(_gen(monkeypatch, _responses()).generate_h002_unused_indexes_report("local", "node-1"))
    by = {i["index_name"]: i for i in db["unused_indexes"]}
    assert by["idx_a"]["index_definition"] == "CREATE INDEX idx_a ON public.accounts USING btree (a)"
    assert by["idx_b"]["index_definition"] == "Definition not available"


@pytest.mark.unit
def test_h002_stats_reset_read_by_database_name(monkeypatch: pytest.MonkeyPatch) -> None:
    db = _db(_gen(monkeypatch, _responses()).generate_h002_unused_indexes_report("local", "node-1"))
    assert db["stats_reset"]["stats_reset_epoch"] == NOW - 30 * 86400


@pytest.mark.unit
def test_h002_window_from_monitored_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _gen(monkeypatch, _responses()).generate_h002_unused_indexes_report("local", "node-1")
    db = _db(report)
    w = db["scan_window"]
    assert w["start_epoch"] == FIRST and w["end_epoch"] == NOW
    assert w["days"] == 3.0
    assert w["start_time"].endswith("Z") and w["reading_step"] == "1h"
    assert "missing_hours" not in w  # changes no decision; the counter only grows
    assert w["restart_in_window"] is False and w["reset_in_window"] is False
    by = {i["index_name"]: i for i in db["unused_indexes"]}
    assert by["idx_a"]["zero_scans_since_epoch"] == FIRST
    assert by["idx_b"]["zero_scans_since_epoch"] == FIRST + 86400
    validate_report(report)


@pytest.mark.unit
def test_h002_restart_inside_the_window_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = _responses(pgwatch_db_stats_postmaster_uptime_s=[{"metric": {}, "value": [NOW, str(86400)]}])
    w = _db(_gen(monkeypatch, resp).generate_h002_unused_indexes_report("local", "node-1"))["scan_window"]
    assert w["restart_in_window"] is True


@pytest.mark.unit
def test_h002_table_writes_over_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = _gen(monkeypatch, _responses())
    db = _db(gen.generate_h002_unused_indexes_report("local", "node-1"))
    writes = {(t["schema_name"], t["table_name"]): t for t in db["table_writes"]}
    acc = writes[("public", "accounts")]
    assert acc["n_tup_upd"] == 1000 and acc["n_tup_hot_upd"] == 250 and acc["n_tup_ins"] == 40
    assert acc["hot_share_pct"] == 25.0
    assert writes[("public", "orders")]["hot_share_pct"] is None  # no updates: no share
    assert any("[72h]" in q for q in gen.seen if "increase(pgwatch_table_stats_n_tup_upd" in q)  # type: ignore[attr-defined]


@pytest.mark.unit
def test_h002_restart_before_the_window_is_not_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    # A restart a minute before the first reading: the report's clock alone decides it.
    resp = _responses(pgwatch_db_stats_postmaster_uptime_s=[{"metric": {}, "value": [NOW, str(3 * 86400 + 60)]}])
    w = _db(_gen(monkeypatch, resp).generate_h002_unused_indexes_report("local", "node-1"))["scan_window"]
    assert w["restart_in_window"] is False


@pytest.mark.unit
def test_h002_table_writes_for_quoted_table_names(monkeypatch: pytest.MonkeyPatch) -> None:
    # table_stats labels are quote_ident()ed; unused_indexes labels are raw names.
    resp = _responses(**{
        "pgwatch_unused_indexes_index_size_bytes": [{"metric": _idx("idx_u", table="User"), "value": [NOW, "2097152"]}],
        "increase(pgwatch_table_stats_n_tup_upd{": [
            {"metric": {"schema": "public", "table_name": '"User"'}, "value": [NOW, "10"]}],
        "increase(pgwatch_table_stats_n_tup_hot_upd{": [
            {"metric": {"schema": "public", "table_name": '"User"'}, "value": [NOW, "5"]}],
        "increase(pgwatch_table_stats_n_tup_ins{": [
            {"metric": {"schema": "public", "table_name": '"User"'}, "value": [NOW, "3"]}],
    })
    db = _db(_gen(monkeypatch, resp).generate_h002_unused_indexes_report("local", "node-1"))
    assert [(t["table_name"], t["n_tup_upd"], t["n_tup_hot_upd"], t["n_tup_ins"]) for t in db["table_writes"]] == [
        ("User", 10, 5, 3)]


RESET_METRIC = "pgwatch_pg_stat_all_indexes_stats_reset"


def _reset(epoch: Any, index: str = "idx_a", schema: str = "public",
           table: str = "accounts") -> Dict[str, Any]:
    return {"metric": {"schemaname": schema, "relname": table, "indexrelname": index},
            "value": [NOW, str(epoch)]}


@pytest.mark.unit
@pytest.mark.parametrize("metric", ["pgwatch_unused_indexes_stats_reset", RESET_METRIC, "pgwatch_stat_user_indexes_stats_reset"])
@pytest.mark.parametrize("epoch", [FIRST + 60, FIRST - 86400])
def test_h002_individual_reset_excludes_only_matching_candidate(monkeypatch: pytest.MonkeyPatch, metric: str,
                                                                 epoch: float) -> None:
    # Even before the first listing, a reset inside the lookback matters.
    gen = _gen(monkeypatch, _responses(**{metric: [_reset(epoch)]}))
    db = _db(gen.generate_h002_unused_indexes_report("local", "node-1"))
    assert [i["index_name"] for i in db["unused_indexes"]] == ["idx_b"]
    assert db["total_count"] == 1 and db["total_size_bytes"] == 1048576
    assert 'cluster="local", node_name="node-1", datname="app"' in next(
        q for q in gen.seen if metric in q)


@pytest.mark.unit
@pytest.mark.parametrize("epoch", [0, -1, "NaN", "Inf", "-Inf", "null", None, "invalid",
                                  NOW - 40 * 86400])
def test_h002_absent_or_old_index_reset_preserves_exact_report(monkeypatch: pytest.MonkeyPatch, epoch: Any) -> None:
    baseline = _gen(monkeypatch, _responses()).generate_h002_unused_indexes_report("local", "node-1")
    actual = _gen(monkeypatch, _responses(**{RESET_METRIC: [_reset(epoch)]}))
    assert actual.generate_h002_unused_indexes_report("local", "node-1")["results"] == baseline["results"]


@pytest.mark.unit
@pytest.mark.parametrize("schema,table,index", [
    ("other", "accounts", "idx_a"), ("public", "other", "idx_a"),
    ("public", "accounts", "other"), ("$other$", "$other$", "$other$"),
    ("", "accounts", "idx_a")])
def test_h002_reset_identity_does_not_cross_indexes(monkeypatch: pytest.MonkeyPatch, schema: str, table: str,
                                                   index: str) -> None:
    gen = _gen(monkeypatch, _responses(**{RESET_METRIC: [_reset(NOW - 60, index, schema, table)]}))
    assert _db(gen.generate_h002_unused_indexes_report("local", "node-1"))["total_count"] == 2


@pytest.mark.unit
def test_h002_reset_in_window_even_when_db_reset_is_newer(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = _responses(**{RESET_METRIC: [_reset(FIRST + 60)],
        "pgwatch_stats_reset_stats_reset_epoch{": [{"metric": {}, "value": [NOW, str(NOW - 60)]}]})
    db = _db(_gen(monkeypatch, responses).generate_h002_unused_indexes_report("local", "node-1"))
    assert [i["index_name"] for i in db["unused_indexes"]] == ["idx_b"]


@pytest.mark.unit
def test_h002_reset_at_lookback_start_is_not_newer(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = _gen(monkeypatch, _responses(**{RESET_METRIC: [_reset(NOW - 35 * 86400)]}))
    assert _db(gen.generate_h002_unused_indexes_report("local", "node-1"))["total_count"] == 2


# PG19 pgstat_reset() sets the database stats_reset to the index reset time. The
# collector rounds the database value to whole seconds and keeps the index fraction.
@pytest.mark.unit
@pytest.mark.parametrize("index_reset,db_reset,expected", [
    (FIRST - 3600, None, ["idx_b"]),  # in use, reset, listed 1 h later; no database series
    (FIRST - 3599.3, FIRST - 3599, ["idx_b"]),  # same instant, fraction on the index side
    (NOW - 60 * 86400 + 0.3, NOW - 60 * 86400, ["idx_a", "idx_b"]),  # old pg_stat_reset()
])
def test_h002_index_reset_bound_does_not_use_db_reset(monkeypatch: pytest.MonkeyPatch, index_reset: float,
                                                       db_reset: float | None,
                                                       expected: List[str]) -> None:
    db_rows = [] if db_reset is None else [{"metric": {}, "value": [NOW, str(db_reset)]}]
    report = _gen(monkeypatch, _responses(**{RESET_METRIC: [_reset(index_reset)],
        "pgwatch_stats_reset_stats_reset_epoch{": db_rows})).generate_h002_unused_indexes_report("local", "node-1")
    assert [i["index_name"] for i in _db(report)["unused_indexes"]] == expected


@pytest.mark.unit
def test_h002_reset_without_window_or_db_reset_is_conservative(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = _responses(**{RESET_METRIC: [_reset(NOW - 60), _reset(NOW - 60, "idx_b", table="orders")],
        "pgwatch_stats_reset_stats_reset_epoch{": [],
        "min_over_time(timestamp(pgwatch_unused_indexes_idx_scan": []})
    report = _gen(monkeypatch, responses).generate_h002_unused_indexes_report("local", "node-1")
    node = report["results"]["node-1"]
    assert not node["data"]
    assert node["available"] is False
    validate_report(report)


@pytest.mark.unit
def test_h002_optional_reset_query_failure_preserves_report(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = _gen(monkeypatch, _responses()).generate_h002_unused_indexes_report("local", "node-1")
    gen = _gen(monkeypatch, _responses())
    original = gen.query_instant
    monkeypatch.setattr(gen, "query_instant", lambda q: {"status": "error"} if "indexes_stats_reset" in q else original(q))
    assert gen.generate_h002_unused_indexes_report("local", "node-1")["results"] == baseline["results"]


@pytest.mark.unit
def test_h002_reset_legacy_labels_and_duplicate_series(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"metric": _idx("idx_a"), "value": [NOW, str(NOW - 60)]},
            {"metric": _idx("idx_a"), "value": [NOW, str(NOW - 40 * 86400)]},
            {"metric": _idx("idx_b"), "value": []}]
    gen = _gen(monkeypatch, _responses(pgwatch_stat_user_indexes_stats_reset=rows))
    assert [i["index_name"] for i in _db(gen.generate_h002_unused_indexes_report("local", "node-1"))["unused_indexes"]] == ["idx_b"]


@pytest.mark.unit
def test_h002_candidate_reset_preferred_and_remaining_window_recomputed(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = _responses(**{
        "pgwatch_unused_indexes_stats_reset": [_reset(NOW - 60)],
        RESET_METRIC: [_reset(NOW - 60 * 86400)],
    })
    db = _db(_gen(monkeypatch, responses).generate_h002_unused_indexes_report("local", "node-1"))
    assert [i["index_name"] for i in db["unused_indexes"]] == ["idx_b"]
    assert db["scan_window"]["start_epoch"] == FIRST + 86400
    assert db["table_writes"][0]["table_name"] == "orders"
    # A faster fallback collector can observe a second reset before the candidate metric.
    responses["pgwatch_unused_indexes_stats_reset"] = [_reset(NOW - 60 * 86400)]
    responses[RESET_METRIC] = [_reset(NOW - 60)]
    assert _db(_gen(monkeypatch, responses).generate_h002_unused_indexes_report("local", "node-1"))["total_count"] == 1


@pytest.mark.unit
def test_h002_reset_just_before_first_lookback_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    start = NOW - 35 * 86400
    responses = _responses(**{
        "pgwatch_unused_indexes_stats_reset": [_reset(start - 60)],
        "min_over_time(timestamp(pgwatch_unused_indexes_idx_scan": [
            {"metric": _idx("idx_a"), "value": [NOW, str(start + 60)]},
            {"metric": _idx("idx_b", "orders"), "value": [NOW, str(FIRST)]},
        ],
    })
    db = _db(_gen(monkeypatch, responses).generate_h002_unused_indexes_report("local", "node-1"))
    assert [i["index_name"] for i in db["unused_indexes"]] == ["idx_b"]
    responses["pgwatch_unused_indexes_stats_reset"] = [_reset(start - 7200 - 120)]
    assert _db(_gen(monkeypatch, responses).generate_h002_unused_indexes_report("local", "node-1"))["total_count"] == 2


@pytest.mark.unit
@pytest.mark.parametrize("row", [
    _reset(0), _reset(-1), _reset("NaN"), _reset("Inf"),
    {"metric": _idx("idx_a"), "value": [NOW, None]},
    _reset(NOW - 60, "$other$", "$other$", "$other$"),
    _reset(NOW - 60, schema=""),
])
def test_h002_reset_parser_rejects_non_index_epochs(monkeypatch: pytest.MonkeyPatch, row: Dict[str, Any]) -> None:
    gen = _gen(monkeypatch, _responses(**{"pgwatch_unused_indexes_stats_reset": [row]}))
    assert gen._h002_index_resets('datname="app"') == {}
