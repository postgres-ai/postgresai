"""Dashboard 10 lists invalid indexes; Dashboard 08's table view has no blank rows (#566).

Both run the panel's SQL as Grafana sends it on a pgai-mon serving the reporter's fixture store
(tests/reporter/mon_fixture: invalid indexes from synthetic.py, table metrics of a real box)
plus the few series of EXTRA below. Without a pgai-mon binary the live tests skip (fail with CI
set).

- pgai-mon collects pg_invalid_indexes (mon/metrics.yml, every 2 h) and the H001 report lists
  them, but no dashboard showed them.
- The "Detailed table view" keyed rows by every relation any table metric names. pg_stat_all_tables
  and pg_statio_all_tables also cover pg_toast, information_schema and tables outside the other
  metrics' top-N, so it showed rows with scan or block counters only, the rest blank.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests.grafana_dashboards.conftest import REPO_ROOT, dashboard_file, iter_panels
from tests.reporter import mon_harness

sys.path.insert(0, str(REPO_ROOT / "mon" / "grafana"))
import compile as DC  # noqa: E402

TO_MS = mon_harness.FIXTURE_AT * 1000
SIZES = ("total_size", "table_size", "index_size", "toast_size")
TUPLES = ("n_tup_ins", "n_tup_upd", "n_tup_del", "n_tup_hot_upd")
BASE = {"cluster": "local", "node_name": "node-01", "datname": "target_database", "dbname": "target_database"}


def _series(name: str, labels: dict, value: float, at_ms: int = TO_MS - 60_000) -> dict:
    return {"metric": {"__name__": name, **BASE, **labels}, "values": [value], "timestamps": [at_ms]}


def _invalid(index: str, at_ms: int, other: bool = False, schema: str = "app") -> list[dict]:
    tag = "$other$"
    labels = {"schema_name": tag if other else schema, "table_name": tag if other else "t40",
              "index_name": tag if other else index, "relation_name": tag if other else f"{schema}.t40",
              "index_definition": tag if other else f"CREATE INDEX {index} ON app.t40 USING btree (c)",
              "valid_index_name": tag if other else "", "valid_index_definition": tag if other else "",
              "constraint_name": tag if other else ""}
    return [_series(f"pgwatch_pg_invalid_indexes_{m}", labels, v, at_ms)
            for m, v in (("index_size_bytes", 4096 if other else 65536), ("table_row_estimate", 10),
                         ("supports_fk", 0), ("is_ready", 1), ("build_in_progress", 0))]


# What the fixture lacks: a view, a mixed-case table (table_stats labels it with quote_ident()),
# a partitioned table (table_stats sums its partitions; no size metric reports it), a TOAST
# relation and an information_schema table with counters (table_stats and pg_stat_all_tables
# cover them, no size metric does); an invalid index last reported 3.5 h before the end, one
# in a temporary schema, and the metric's `$other$` row.
EXTRA = [
    _series("pgwatch_pg_class_total_relation_size_bytes", {"relkind": "v", "schemaname": "app", "relname": "v_report"}, 0),
    _series("pgwatch_table_size_detailed_table_main_size_b", {"schema": "app", "table_name": "MixedCase"}, 81920),
    _series("pgwatch_table_stats_n_tup_ins", {"schema": "app", "table_name": '"MixedCase"'}, 10),
    _series("pgwatch_table_stats_n_tup_ins", {"schema": "app", "table_name": "parted"}, 5),
    _series("pgwatch_pg_stat_all_tables_seq_scan", {"schemaname": "pg_toast", "relname": "pg_toast_16999"}, 3),
    _series("pgwatch_table_stats_n_tup_ins", {"schema": "pg_toast", "table_name": "pg_toast_16999"}, 7),
    _series("pgwatch_table_stats_n_tup_ins", {"schema": "information_schema", "table_name": "sql_parts"}, 2),
    *_invalid("t40_old_idx", TO_MS - 12_600_000),
    *_invalid("t40_temp_idx", TO_MS - 60_000, schema="pg_temp_3"),
    *_invalid("", TO_MS - 60_000, other=True),
]


def _panel(number: int, title: str) -> dict:
    d = json.loads(dashboard_file(number).read_text())
    hits = [p for p in iter_panels(d) if p.get("title") == title and p.get("type") != "row"]
    assert len(hits) == 1, f"Dashboard {number}: {len(hits)} panels titled {title!r}"
    return hits[0]


def test_dashboard_10_has_an_invalid_indexes_table():
    p = _panel(10, "Invalid indexes")
    assert p["type"] == "table"
    (t,) = p["targets"]
    assert "pgwatch_pg_invalid_indexes_index_size_bytes" in t["url_options"]["data"]
    assert "invalid" in (p["fieldConfig"]["defaults"].get("noValue") or "")
    # Grafana shows a field's noValue in each empty cell too: a cell says "-", not the panel's text
    cells = [o for o in p["fieldConfig"]["overrides"] if o["matcher"] == {"id": "byType", "options": "string"}]
    assert cells and {"id": "noValue", "value": "-"} in cells[0]["properties"]
    shown = [c["text"] for c in t["columns"]]
    assert shown[:5] == ["Database", "Schema", "Table", "Index", "Index size"]


@pytest.fixture(scope="module")
def mon(tmp_path_factory):
    binary = mon_harness.find_binary()
    if binary is None:
        (pytest.fail if os.environ.get("CI") else pytest.skip)("no pgai-mon binary (PGAI_MON_BIN)")
    store = mon_harness.build_store(binary, tmp_path_factory.mktemp("views") / "store")
    extra = "".join(json.dumps(s) + "\n" for s in EXTRA).encode()
    subprocess.run([binary, "load", "--store", str(store), "--input", "-"], input=extra,
                   check=True, capture_output=True, timeout=300)
    with mon_harness.MonServer(binary, store) as server:
        yield server.url


def _rows(url: str, panel: dict, db_regex: str = "target_database") -> list[dict]:
    vs = DC.sample_vars(TO_MS, 3_600_000, 5_000, db_regex)
    vs["${schema_name:regex}"] = ".*"
    sql = DC.interpolate(panel["targets"][0]["url_options"]["data"], vs)
    j = DC.post(url, sql, "objects")
    assert "error" not in j, j.get("error")
    return [dict(zip(j["columns"], r)) if isinstance(r, list) else r for r in j["rows"]]


def test_invalid_indexes_listed(mon):
    rows = _rows(mon, _panel(10, "Invalid indexes"))
    by_index = {r["index_name"]: r for r in rows}
    # still there at the fixture's end; t30_gone_idx was dropped 4 days before it, t40_old_idx
    # last reported 3.5 h before it (the window is 3 h)
    assert {"pgbench_accounts_abalance_idx_ccnew", "t10_c_idx"} <= set(by_index)
    assert "t30_gone_idx" not in by_index and "t40_old_idx" not in by_index
    # never a system schema (#345), as in H001, even from an older collector's series
    assert "pg_class_bogus_idx" not in by_index and "t40_temp_idx" not in by_index
    ccnew = by_index["pgbench_accounts_abalance_idx_ccnew"]
    assert ccnew["valid_duplicate"] == "pgbench_accounts_abalance_idx"
    assert ccnew["index_size"] == 8 * 1024 ** 2
    assert (ccnew["supports_fk"], ccnew["table_rows"]) == ("no", 100_000)
    t10 = by_index["t10_c_idx"]
    assert (t10["ready"], t10["supports_fk"], t10["valid_duplicate"]) == ("no", "yes", None)
    # the metric's `$other$` row: its size, no duplicate or constraint to act on
    other = by_index["$other$"]
    assert (other["index_size"], other["valid_duplicate"], other["constraint_name"], other["definition"]) == \
        (4096, None, None, None)
    # largest first
    sizes = [r["index_size"] for r in rows]
    assert sizes == sorted(sizes, reverse=True)
    # a database without invalid indexes: no rows, no error
    assert _rows(mon, _panel(10, "Invalid indexes"), db_regex="postgres") == []


def test_table_view_has_no_blank_rows(mon):
    rows = _rows(mon, _d8_table_view(), db_regex=".*")
    by_name = {(r["schema"], r["table_name"]): r for r in rows}
    blank = [k for k, r in by_name.items() if all(r.get(c) is None for c in SIZES + TUPLES)]
    assert not blank, f"rows with neither a size nor tuple counters: {blank}"
    assert ("pg_toast", "pg_toast_16999") not in by_name
    assert ("information_schema", "sql_parts") not in by_name
    assert ("app", "v_report") not in by_name, "a view is not a table"
    # a mixed-case table is one row: its quoted table_stats counters join its sizes
    assert ("app", '"MixedCase"') not in by_name
    assert (by_name[("app", "MixedCase")]["table_size"], by_name[("app", "MixedCase")]["n_tup_ins"]) == (81920, 10)
    # a partitioned table keeps its row: its partitions' summed counters, no size
    assert by_name[("app", "parted")]["n_tup_ins"] == 5
    # the tables themselves are untouched
    accounts = by_name[("public", "pgbench_accounts")]
    assert (accounts["total_size"], accounts["seq_scan"]) == (318332928, 2)
    assert any(r["total_size"] for r in rows if (r["schema"], r["table_name"]) == ("$other$", "$other$"))


def _d8_table_view() -> dict:
    d = json.loads(dashboard_file(8).read_text())
    return next(p for p in iter_panels(d) if p.get("id") == 45)
