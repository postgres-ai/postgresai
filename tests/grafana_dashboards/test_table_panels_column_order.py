"""A SQL table panel shows its columns in the order it lists them, not in name order (#566).

The SQL tables that replaced the Flask CSV endpoints (mon/grafana/compile.py TABLE_PANELS) read
pgai-mon's `format=objects` JSON through Infinity's backend parser, which returns the fields of
a JSON object in name order whatever the target's `columns` say. Dashboard 08's "Detailed table
view" had no organize transformation, so it showed Deletes, HOT Updates, Heap Blks Hit, ... with
Schema and Table Name far to the right. Dashboards 02 and 10 order theirs with an organize
`indexByName`; every such table must.
"""
from __future__ import annotations

import json
from pathlib import Path

from tests.grafana_dashboards.conftest import dashboard_file, iter_panels


def _objects_table_targets(dashboard: dict):
    for panel in iter_panels(dashboard):
        if panel.get("type") != "table":
            continue
        for t in panel.get("targets") or []:
            if t.get("type") == "json" and (t.get("url") or "").endswith("format=objects") and \
                    not any(c.get("selector") == "Time" for c in t.get("columns") or []):
                yield panel, t


def _index_by_name(panel: dict) -> dict:
    out: dict = {}
    for tr in panel.get("transformations") or []:
        if tr.get("id") == "organize":
            out.update((tr.get("options") or {}).get("indexByName") or {})
    return out


def test_sql_tables_order_their_columns(dashboard_path: Path):
    d = json.loads(dashboard_path.read_text())
    bad = []
    for panel, t in _objects_table_targets(d):
        names = [c.get("text") or c["selector"] for c in t.get("columns") or []]
        if len(names) < 2:
            continue
        order = _index_by_name(panel)
        missing = [n for n in names if n not in order]
        if missing:
            bad.append(f"panel {panel.get('id')} {panel.get('title')!r}: no organize position for {missing}")
    assert not bad, f"{dashboard_path.name}: {bad}"


def test_dashboard_8_table_view_reads_like_a_dba_table():
    """The Flask endpoint's order: the table, its sizes, scans, tuple counters, then block I/O."""
    d = json.loads(dashboard_file(8).read_text())
    panel = next(p for p in iter_panels(d) if p.get("id") == 45)
    order = _index_by_name(panel)
    shown = sorted(order, key=order.get)
    assert shown == ["Schema", "Table Name", "Total Size", "Table Size", "Index Size", "TOAST Size",
                     "Seq Scans", "Idx Scans", "Inserts", "Updates", "Deletes", "HOT Updates",
                     "Heap Blks Read", "Heap Blks Hit", "Idx Blks Read", "Idx Blks Hit"]
