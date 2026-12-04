"""A host panel that a provider does not expose says so instead of a bare "No data" (#566).

Dashboards 01 and 99 chart host metrics from RDS/Aurora, Supabase and ClickHouse. Some exist for
one provider only: Performance Insights' DB load (RDS and Aurora), and disk throughput and
latency (not exposed by ClickHouse). Their descriptions say so, but the panel itself showed
Grafana's "No data", which reads the same as broken collection. Such a panel carries an empty
state text (`noValue`, as Dashboards 06 and 07 do for "not collected" and "no standbys") naming
who exposes the metric.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.grafana_dashboards.conftest import dashboard_file, iter_panels

# How a description says that a provider does not expose the panel's metric.
PROVIDER_ONLY = re.compile(r"\b(?:RDS|Aurora|Supabase|ClickHouse): not exposed|empty for other providers",
                           re.IGNORECASE)


def _no_value(panel: dict) -> str:
    return ((panel.get("fieldConfig") or {}).get("defaults") or {}).get("noValue") or ""


def test_provider_only_panels_say_not_exposed(dashboard_path: Path):
    d = json.loads(dashboard_path.read_text())
    bad = [f"panel {p.get('id')} {p.get('title')!r}" for p in iter_panels(d)
           if p.get("type") != "row" and PROVIDER_ONLY.search(p.get("description") or "")
           and "not exposed" not in _no_value(p)]
    assert not bad, f"{dashboard_path.name}: provider-only panels without a 'not exposed' noValue: {bad}"


@pytest.mark.parametrize("number,panel_ids", [
    (1, [62]),
    (99, [62, 106, 107, 109, 110]),
])
def test_the_panels_found_live(number, panel_ids):
    """The panels the live ClickHouse test showed as bare "No data" (#566)."""
    d = json.loads(dashboard_file(number).read_text())
    by_id = {p.get("id"): p for p in iter_panels(d)}
    for pid in panel_ids:
        assert "not exposed" in _no_value(by_id[pid]), f"Dashboard {number} panel {pid}"
