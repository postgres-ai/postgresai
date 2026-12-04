#!/usr/bin/env python3
"""Offline checks of compile.py and of the dashboards it emitted (no pgai-mon, no Grafana).

  python3 mon/grafana/test_compile.py

The emitted SQL itself is checked against a store by `compile.py --check` (every target, two
ranges, two db selections, parity with diff.py-style inlining).
"""
import json
import os
import re
import tempfile
import unittest

import compile as C

ALLOWED_VARS = {"${__from}", "${__to}", "${__interval_ms}", "${cluster_name:sqlstring}", "${node_name:sqlstring}",
                "${db_name:regex}", "${db_name:sqlstring}", "${top_n:sqlstring}",
                # Dashboard_4, 3, 7 filter variables
                "${wait_event_type:regex}", "${wait_event:regex}", "${query_id:sqlstring}", "${schema_name:regex}",
                "${table_name:regex}",
                # Dashboard_9, 11, 6 (matchers on a variable, e.g. index_name=~"$index_name")
                "${schema_name:sqlstring}", "${table_name:sqlstring}", "${index_name:sqlstring}",
                "${index_name:regex}", "${datname:sqlstring}", "${datname:regex}", "${replica:regex}",
                # Dashboard_2's query text mode (its pg_stat_statements table)
                "${legend_label:sqlstring}",
                # Dashboard_6's custom threshold
                "${lag_alert_s:sqlstring}"}


def load(name):
    with open(name) as f:
        return json.load(f)


def panels(d):
    return {p["id"]: p for p in C.walk(d["panels"])}


class Emitted(unittest.TestCase):
    def pairs(self):
        # the original with what the compiler adds to it (C.source; test_source_additions)
        for spec in C.DASHBOARDS:
            src = C.source(spec)
            out = load(os.path.join(C.HERE, "dashboards", spec["out"]))
            yield spec, src, out

    def test_source_additions(self):
        """C.source is the original file plus ADDED_PANELS, NOT_EXPOSED texts and TABLE_PANELS
        column orders (#566), and nothing else."""
        added, texts, orders = 0, 0, 0
        for spec in C.DASHBOARDS:
            orig = load(os.path.join(C.DASH_DIR, spec["src"]))
            src = C.source(spec)
            po, ps = panels(orig), panels(src)
            new = set(ps) - set(po)
            want_new = {p["id"] for p in C.ADDED_PANELS.get(spec["census"], (None, []))[1]}
            self.assertEqual(new, want_new, spec["src"])
            added += len(new)
            top = {p["id"]: p for p in orig["panels"]}
            if new:
                anchor_id, added_panels = C.ADDED_PANELS[spec["census"]]
                below = top[anchor_id]["gridPos"]["y"] + top[anchor_id]["gridPos"]["h"]
                height = sum(p["gridPos"]["h"] for p in added_panels)
                # the added panels themselves sit right below the anchor, one under the other
                ys = [ps[p["id"]]["gridPos"]["y"] for p in added_panels]
                self.assertEqual(ys, [below + sum(p["gridPos"]["h"] for p in added_panels[:n])
                                      for n in range(len(added_panels))])
            for i, a in po.items():
                # a collapsed row's own panels are compared one by one
                a = {k: v for k, v in a.items() if k != "panels"}
                b = {k: v for k, v in json.loads(json.dumps(ps[i])).items() if k != "panels"}
                key = (spec["census"], i)
                if key in C.NOT_EXPOSED:
                    self.assertEqual(b["fieldConfig"]["defaults"].pop("noValue"), C.NOT_EXPOSED[key])
                    self.assertNotIn("noValue", a.get("fieldConfig", {}).get("defaults", {}))
                    texts += 1
                if b.get("transformations") != a.get("transformations"):
                    self.assertIn(key, C.TABLE_PANELS)
                    extra = b["transformations"][len(a.get("transformations") or []):]
                    self.assertEqual([t["id"] for t in extra], ["organize"])
                    b["transformations"] = a.get("transformations")
                    if "transformations" not in a:
                        del b["transformations"]
                    orders += 1
                # the top-level panels below the added ones move down by their height, exactly;
                # nothing else moves (a collapsed row's own panels neither)
                want = a["gridPos"]
                if new and i in top and want["y"] >= below:
                    want = dict(want, y=want["y"] + height)
                self.assertEqual(b.pop("gridPos"), want, f"{spec['src']} panel {i} gridPos")
                a = {k: v for k, v in a.items() if k != "gridPos"}
                self.assertEqual(a, b, f"{spec['src']} panel {i}")
        self.assertEqual((added, texts, orders), (2, len(C.NOT_EXPOSED), 1))

    def test_identity_same_uid_title_and_tags(self):
        uids = set()
        for spec, src, out in self.pairs():
            # the same uid and title as before: /d/<uid> links and bookmarks keep working
            self.assertEqual(out["uid"], src["uid"])
            self.assertEqual(out["uid"], spec["uid"])
            self.assertLessEqual(len(out["uid"]), 40)
            self.assertEqual(out["title"], src["title"])
            self.assertEqual(out["tags"], src["tags"])
            self.assertEqual(out["tags"][0], "postgres-ai")
            uids.add(out["uid"])
        self.assertEqual(len(uids), len(C.DASHBOARDS))

    def test_same_panels_layout_units_legends(self):
        for spec, src, out in self.pairs():
            ps, po = panels(src), panels(out)
            self.assertEqual(sorted(ps), sorted(po))
            for i, a in ps.items():
                b = po[i]
                for k in ("type", "title", "gridPos", "options", "description", "maxDataPoints"):
                    self.assertEqual(a.get(k), b.get(k), f"panel {i} {k}")
                da, db = a.get("fieldConfig", {}).get("defaults"), b.get("fieldConfig", {}).get("defaults")
                self.assertEqual(da, db, f"panel {i} field defaults (units, thresholds)")
                # the original overrides are kept, after the compiler's display-name ones
                oa = a.get("fieldConfig", {}).get("overrides", [])
                ob = b.get("fieldConfig", {}).get("overrides", [])
                self.assertEqual(ob[len(ob) - len(oa):], oa, f"panel {i} overrides")

    def test_ash_incomplete_legend_keeps_identity(self):
        from unittest.mock import patch
        spec = next(s for s in C.DASHBOARDS if s["census"] == "D4")
        cases = {c["id"]: c for c in C.load_cases()}
        with patch.object(C, "probe_columns", return_value=["labels", "t", "value"]):
            complete, _, _ = C.compile_dashboard(spec, cases, "unused")
            # Remove a grouping label from the source legend without changing the grouped query.
            src = load(os.path.join(C.DASH_DIR, spec["src"]))
            panels(src)[3]["targets"][0]["legendFormat"] = "{{wait_event_type}}"
            with patch.object(C.json, "load", return_value=src):
                incomplete, _, _ = C.compile_dashboard(spec, cases, "unused")
        good = panels(complete)[3]["targets"][0]
        fallback = panels(incomplete)[3]["targets"][0]
        self.assertNotIn("__sid", [c["selector"] for c in good["columns"]])
        self.assertIn("__sid", [c["selector"] for c in fallback["columns"]])
        self.assertIn("AS __sid", fallback["url_options"]["data"])
        with self.assertRaises(AssertionError):
            C.wrap("unused", ["labels", "t", "value"], "{{wait_event_type}}", [],
                   ash=True, series_id=False, by=["wait_event_type", "query_id"])
        self.assertEqual(C.response_url("http://mon/sql?foo=1&format=objects", "csv"),
                         "http://mon/sql?foo=1&format=csv")

    def test_every_promql_target_is_an_infinity_target(self):
        counts = {}
        by_id = {c["id"]: c for c in C.load_cases()}
        for spec, src, out in self.pairs():
            ps, po = panels(src), panels(out)
            n = 0
            for i, a in ps.items():
                ta, tb = a.get("targets") or [], po[i].get("targets") or []
                self.assertEqual([t["refId"] for t in ta], [t["refId"] for t in tb], f"panel {i}")
                if (spec["census"], i) in C.TABLE_PANELS:
                    continue  # test_table_panels
                for x, y in zip(ta, tb):
                    if not x.get("expr") or (spec.get("partial") and y.get("expr")):
                        # non-Prometheus targets, and a partial port's unported ones, are copied
                        self.assertEqual(x, y)
                        continue
                    n += 1
                    self.assertNotIn("expr", y)
                    self.assertEqual(y["datasource"], C.INFINITY)
                    # an instant target of a table panel in Prometheus' table format: Time, a
                    # column per label, Value (the panel's transformations name those)
                    table = bool(x.get("instant")) and x.get("format") == "table" and a.get("type") == "table"
                    case = C.match_case(spec["census"], a, x, by_id)
                    self.assertEqual((y["type"], y["source"], y["parser"], y["format"]),
                                     ("json" if table else "csv", "url", "backend", "table" if table else "timeseries"))
                    sel = [c["selector"] for c in y["columns"]]
                    if table:
                        self.assertEqual((sel[0], sel[-1]), ("Time", "Value"))
                        named = set()
                        for tr in a.get("transformations") or []:
                            o = tr.get("options", {})
                            named |= set(o.get("indexByName") or {}) | set((o.get("include") or {}).get("names") or [])
                        self.assertTrue(named <= set(sel), f"panel {i}: {named - set(sel)}")
                    else:
                        self.assertEqual(sel[:3], ["time", "value", "__series"])
                        self.assertEqual("__sid" in sel, not C.legend_covers(x.get("legendFormat"), C.grouping(case)))
                        self.assertEqual(min(sel[2:]), "__series")
                    self.assertTrue(y["url"].endswith(":8765/sql?format=" + ("objects" if table else "csv")), y["url"])
                    self.assertEqual(y["root_selector"], "rows" if table else "")
                    self.assertEqual(y["url_options"]["method"], "POST")
                    self.assertEqual(y.get("hide", False), x.get("hide", False))
                    body = y["url_options"]["data"]
                    self.assertNotIn("getvariable(", body)
                    # no reference-store literal leaks into a matcher (D9 44B-E once kept smatchers')
                    for lit in ("'local'", "'node-01'", "'target_database'", "'t135'", "'pgbench_accounts_pkey'"):
                        self.assertNotIn(lit, body, f"{spec['census']} panel {i}{y['refId']}")
                    self.assertFalse(body.lstrip().startswith("{"), "a JSON-looking body is parsed as JSON")
                    self.assertTrue(set(re.findall(r"\$\{[^}]+\}", body)) <= ALLOWED_VARS, body)
                    self.assertTrue(body.startswith("-- pgai-window-v1 ${__from} ${__to} ${__interval_ms} "))
                    self.assertNotIn("${__to}", body.split("\n", 1)[1])
                    self.assertNotIn("${__from}", body.split("\n", 1)[1])
                    if not x.get("instant"):  # range: aligned to the pinned step
                        self.assertIn("$__pgai_start_ms", body)
                        self.assertIn("$__pgai_end_ms", body)
                    else:
                        self.assertIn("$__pgai_end_ms", body)
                    legend = {"matcher": {"id": "byFrameRefID", "options": y["refId"]},
                              "properties": [{"id": "displayName", "value": "${__field.labels.__series}"}]}
                    if table:
                        self.assertNotIn(legend, po[i].get("fieldConfig", {}).get("overrides", []))
                    else:
                        self.assertIn(legend, po[i]["fieldConfig"]["overrides"])
                if any(t.get("expr") for t in tb):  # a partial port's panel mixes both datasources
                    self.assertEqual(po[i]["datasource"], {"type": "datasource", "uid": "-- Mixed --"})
                    self.assertTrue(spec.get("partial"))
                elif any(t.get("expr") for t in ta):
                    self.assertEqual(po[i]["datasource"], C.INFINITY)
            counts[spec["census"]] = n
        self.assertEqual(counts, {"D2": 79, "D1": 23, "D4": 5, "D3": 16, "D7": 28, "D13": 8, "D12": 7, "D14": 17,
                                  "D5": 13, "D9": 32, "D11": 9, "D6": 24, "D8": 26, "D10": 7, "D99": 35})

    def test_instant_targets_use_a_5_minute_step(self):
        # Grafana sends a Prometheus instant query without a step, so VictoriaMetrics uses 5 min:
        # an instant target passes 300000 wherever its case reads step_ms; a range target never
        step = f"CAST({C.INSTANT_STEP_MS} AS BIGINT)"
        by_id = {c["id"]: c for c in C.load_cases()}
        seen = {True: 0, False: 0}
        for spec, src, out in self.pairs():
            po = panels(out)
            for i, a in panels(src).items():
                if (spec["census"], i) in C.TABLE_PANELS:
                    continue
                for x, y in zip(a.get("targets") or [], po[i].get("targets") or []):
                    if not x.get("expr") or "expr" in y:
                        continue
                    instant = bool(x.get("instant") and not x.get("range"))
                    body = y["url_options"]["data"]
                    case = C.match_case(spec["census"], a, x, by_id, spec.get("partial", False))
                    uses_step = "getvariable('step_ms')" in C.case_sql(case)
                    where = f"{spec['census']} panel {i}{x['refId']}"
                    self.assertEqual(step in body, instant and uses_step, where)
                    seen[instant] += uses_step
        # the targets whose case reads step_ms, by kind
        self.assertEqual(seen, {True: 7, False: 322})
        # self-monitoring: its instant (stat) targets, and only those
        import self_monitoring as S
        out = load(os.path.join(C.HERE, "dashboards", S.OUT))
        ts = {(p["id"], t["refId"]): t["url_options"]["data"] for p in panels(out).values() for t in p.get("targets", [])}
        inst = {(p[0], ref): i and ("step_ms" in sql)
                for p in S.PANELS if p[0] != "row" for ref, sql, _, i in p[-1]}
        self.assertEqual(set(ts), set(inst))
        for k, i in inst.items():
            self.assertEqual(step in ts[k], i, k)
        self.assertEqual(sum(inst.values()), 8)

    def test_table_values_keep_their_prometheus_name(self):
        """A table panel whose targets select `Value` first renames that field back: Grafana shows it
        under the frame's name (the refId, for Infinity), where the panel's own transformations and
        overrides would not find it."""
        seen = 0
        for spec, src, out in self.pairs():
            ps = panels(src)
            for i, b in panels(out).items():
                refs = [t["refId"] for t in b.get("targets", [])
                        if any(c["selector"] == "Value" for c in t.get("columns", []))]
                seen += bool(refs)
                # nothing else changes a panel's transformations
                want = (C.value_field_renames(refs) if refs else []) + (ps[i].get("transformations") or [])
                self.assertEqual(b.get("transformations") or [], want, f"{spec['out']} panel {i}")
        self.assertGreater(seen, 0)
        self.assertEqual(C.value_field_renames(["A"]),
                         [{"id": "renameByRegex", "options": {"regex": "^A$", "renamePattern": "Value"}}])
        self.assertEqual([t["options"]["regex"] for t in C.value_field_renames(["A", "B"])], ["^(A|B)$", "^(.+)$"])

    def test_table_panels(self):
        """The panels that called the Flask backend or the Postgres sink run pgai-mon SQL instead, with
        the original column selectors (the overrides and transformations name them)."""
        seen = set()
        for spec, src, out in self.pairs():
            ps, po = panels(src), panels(out)
            for i, a in ps.items():
                tp = C.TABLE_PANELS.get((spec["census"], i))
                if tp is None:
                    continue
                seen.add((spec["census"], i))
                b = po[i]
                self.assertEqual(b["datasource"], C.INFINITY)
                ta, tb = a["targets"], b["targets"]
                self.assertEqual([t["refId"] for t in ta], [t["refId"] for t in tb])
                for x, y in zip(ta, tb):
                    self.assertEqual(y["datasource"], C.INFINITY)
                    self.assertEqual((y["type"], y["source"], y["parser"], y["format"], y["root_selector"]),
                                     ("json", "url", "backend", "table", "rows"))
                    self.assertTrue(y["url"].endswith(":8765/sql?format=objects"), y["url"])
                    self.assertEqual(y["url_options"]["method"], "POST")
                    if tp["columns"] is None:
                        self.assertEqual(y["columns"], x["columns"])
                    self.assertEqual(y.get("filterExpression"), x.get("filterExpression"))
                    body = y["url_options"]["data"]
                    self.assertNotIn("getvariable(", body)
                    self.assertNotIn("flask", body)
                    self.assertTrue(set(re.findall(r"\$\{[^}]+\}", body)) <= ALLOWED_VARS, body)
                    # every column the panel reads is selected by the SQL (as a quoted name or an alias)
                    for c in y["columns"]:
                        sel = re.escape(c["selector"])
                        self.assertRegex(body, r'(?i)\bAS\s+"%s"|\bAS\s+%s\b|[\s.]%s,' % (sel, sel, sel),
                                         f"{spec['census']} panel {i}: {c['selector']}")
        self.assertEqual(seen, set(C.TABLE_PANELS))
        # nothing calls the Flask backend or the pgwatch Postgres sink any more
        for spec, src, out in self.pairs():
            text = json.dumps(out)
            self.assertNotIn("flask-pgss-api", text)
            self.assertNotIn("P031DD592934B2F1F", text)

    def test_variables(self):
        for spec, src, out in self.pairs():
            vs, vo = src["templating"]["list"], out["templating"]["list"]
            self.assertEqual([v["name"] for v in vs], [v["name"] for v in vo])
            for a, b in zip(vs, vo):
                if a["type"] != "query":
                    self.assertEqual(a, b)
                    continue
                for k in ("multi", "includeAll", "label", "refresh", "allValue"):
                    self.assertEqual(a.get(k), b.get(k), f"{a['name']} {k}")
                self.assertEqual(b, C.compile_variable(a, single_object=spec["census"] in ("D9", "D11")))
                self.assertEqual(b["datasource"], C.INFINITY)
                self.assertEqual(b["query"]["infinityQuery"]["url_options"]["data"], b["definition"])

    def test_plain_variables_are_sql_strings(self):
        """A one-value variable reaches the SQL only as ${x:sqlstring} (Grafana quotes it), never
        inside quotes of the compiler's own, where a ' in the value would end the literal."""
        for spec, src, out in self.pairs():
            bodies = [v["definition"] for v in out["templating"]["list"] if v["type"] == "query"]
            bodies += [(t.get("url_options") or {}).get("data", "")
                       for p in C.walk(out["panels"]) for t in p.get("targets") or []]
            for body in bodies:
                self.assertIsNone(re.search(r"'\$\{(?!__)\w+\}'|CAST\(\$\{(?!__)\w+\} ", body), body)

    def test_filter_variables_only_where_the_dashboard_has_them(self):
        for spec, src, out in self.pairs():
            names = {v["name"] for v in src["templating"]["list"]}
            for p in C.walk(out["panels"]):
                for t in p.get("targets") or []:
                    body = (t.get("url_options") or {}).get("data", "")
                    for var in re.findall(r"\$\{(\w+)(?::\w+)?\}", body):
                        if not var.startswith("__"):
                            self.assertIn(var, names, f"{spec['census']} panel {p['id']}{t['refId']}")


class SelfMonitoring(unittest.TestCase):
    """self_monitoring.py: written, not compiled; its file matches write() and the original's
    panels are each kept or listed as dropped."""

    def setUp(self):
        import self_monitoring as S
        self.S = S
        self.out = load(os.path.join(C.HERE, "dashboards", S.OUT))
        self.src = load(os.path.join(C.DASH_DIR, S.SRC))

    def test_file_is_current(self):
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(self.out, load(self.S.write(out)))

    def test_identity(self):
        self.assertEqual((self.out["uid"], self.out["title"]), (self.S.UID, self.src["title"]))
        self.assertEqual(self.out["tags"], self.src["tags"])
        self.assertEqual(self.out["tags"][0], "postgres-ai")
        self.assertNotIn(self.out["uid"], {spec["uid"] for spec in C.DASHBOARDS})

    def test_every_original_panel_kept_or_dropped(self):
        orig = set(panels(self.src))
        kept = set(self.S.KEPT)
        rows = {i for i, p in panels(self.src).items() if p["type"] == "row"}
        self.assertEqual(orig - rows, kept | set(self.S.DROPPED))
        self.assertFalse(kept & set(self.S.DROPPED))
        self.assertTrue(kept <= set(panels(self.out)))

    def test_version_banner(self):
        """Panel 200, the original's banner: full width under the first row, the release as the
        name of pgai_mon_build_info's one series (its value, 1, hidden)."""
        orig, b = panels(self.src)[200], panels(self.out)[200]
        self.assertNotIn(200, self.S.DROPPED)
        self.assertEqual(b["gridPos"], orig["gridPos"])
        self.assertEqual(b["gridPos"], {"h": 2, "w": 24, "x": 0, "y": 1})
        self.assertEqual(min(p["gridPos"]["y"] for p in self.out["panels"] if p["id"] != 100), 1)
        self.assertEqual((b["type"], b["title"], b.get("transparent")), ("stat", "", True))
        self.assertEqual(b["options"]["textMode"], "name")
        for k in ("colorMode", "justifyMode", "orientation"):
            self.assertEqual(b["options"][k], orig["options"][k], k)
        (t,) = b["targets"]
        body = t["url_options"]["data"]
        self.assertIn("prom_last('pgai_mon_build_info'", body)
        self.assertIn("'PostgresAI ' || coalesce(q.labels['version'], '') AS __series", body)
        self.assertTrue(body.startswith("-- pgai-window-v1 ${__from} ${__to} ${__interval_ms} instant\n"))
        self.assertIn({"id": "displayName", "value": "${__field.labels.__series}"},
                      b["fieldConfig"]["overrides"][0]["properties"])

    def test_targets(self):
        ps = [p for p in panels(self.out).values() if p["type"] != "row"]
        ids = [p["id"] for p in C.walk(self.out["panels"])]
        self.assertEqual(len(ids), len(set(ids)))
        for p in ps:
            self.assertEqual(p["datasource"], C.INFINITY)
            for t in p["targets"]:
                body = t["url_options"]["data"]
                self.assertEqual([c["selector"] for c in t["columns"]][:3], ["time", "value", "__series"])
                self.assertNotIn("getvariable(", body)
                self.assertTrue(set(re.findall(r"\$\{[^}]+\}", body)) <= {"${__from}", "${__to}", "${__interval_ms}"},
                                body)
                self.assertIn({"matcher": {"id": "byFrameRefID", "options": t["refId"]},
                               "properties": [{"id": "displayName", "value": "${__field.labels.__series}"}]},
                              p["fieldConfig"]["overrides"])


class PostgreSQL19(unittest.TestCase):
    def setUp(self):
        import pg19
        self.P = pg19
        self.out = load(os.path.join(C.HERE, "dashboards", pg19.OUT))

    def test_standalone_identity_and_reproducibility(self):
        self.assertEqual(self.out["uid"], "postgresql-19-observability")
        self.assertEqual(self.out["title"], "15. PostgreSQL 19 Observability")
        self.assertEqual(self.out["tags"], ["postgres-ai", "postgresql-19"])
        self.assertNotIn(self.P.OUT, {s["out"] for s in C.DASHBOARDS})
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(self.out, load(self.P.write(out)))
        self.assertEqual(sum(p["type"] == "row" for p in self.out["panels"]), 6)
        ids = [p["id"] for p in self.out["panels"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([v["name"] for v in self.out["templating"]["list"]],
                         ["cluster_name", "node_name", "db_name"])

    def test_custom_target_url(self):
        with tempfile.TemporaryDirectory() as out:
            dashboard = load(self.P.write(out, "http://custom:8765/sql?tenant=demo&format=objects"))
        targets = [t for p in dashboard["panels"] for t in p.get("targets", [])]
        targets += [v["query"]["infinityQuery"] for v in dashboard["templating"]["list"]]
        for target in targets:
            self.assertTrue(target["url"].startswith("http://custom:8765/sql?tenant=demo&format="))
            self.assertTrue(target["url"].endswith("csv" if target["type"] == "csv" else "objects"))

    def test_targets_and_visual_contract(self):
        for panel in self.out["panels"]:
            if panel["type"] == "row":
                continue
            defaults = panel["fieldConfig"]["defaults"]
            self.assertEqual(defaults["min"], 0)
            self.assertEqual(defaults["noValue"], "No data")
            if panel["type"] == "timeseries":
                self.assertEqual(defaults["custom"]["scaleDistribution"], {"type": "linear"})
                self.assertFalse(defaults["custom"]["axisBorderShow"])
            for t in panel["targets"]:
                self.assertEqual(t["datasource"], C.INFINITY)
                body = t["url_options"]["data"]
                self.assertTrue(body.startswith("-- pgai-window-v1 "))
                self.assertNotIn("getvariable(", body)
                self.assertTrue(set(re.findall(r"\$\{[^}]+\}", body)) <= ALLOWED_VARS)
                self.assertIn("${cluster_name:sqlstring}", body)
                self.assertIn("${node_name:sqlstring}", body)
                self.assertEqual(t["type"], "json" if panel["type"] == "table" else "csv")
        self.assertEqual(panels(self.out)[301]["fieldConfig"]["defaults"]["unit"], "binBps")

    def test_stored_aliases_gauges_and_safe_ratios(self):
        ps = panels(self.out)
        sql = lambda pid: " ".join(t["url_options"]["data"] for t in ps[pid]["targets"])
        self.assertIn("pgwatch_replication_slots_slotsync_skip_count", sql(602))
        self.assertNotIn("pgwatch_replication_slots_standby", sql(602))
        self.assertIn("labels['pause_state']", sql(601))
        self.assertIn("pgwatch_pg_stat_recovery_promote_triggered", sql(601))
        self.assertIn("prom_last(", sql(501))
        self.assertNotIn("prom_rate(", sql(501))
        self.assertIn("a.labels = b.labels", sql(302))
        self.assertIn("b.value > 0", sql(302))
        self.assertIn("120000", sql(101))
        self.assertIn('ORDER BY "score" DESC NULLS LAST', sql(401))
        self.assertIn("LIMIT 100", sql(401))
        self.assertIn("GROUP BY labels, t", sql(501))
        self.assertIn('ORDER BY "datname", "relname", "phase", "command" LIMIT 100', sql(501))
        self.assertIn("nullif(heap_blks_total, 0)", sql(501))
        self.assertIn("CAST(600000 AS BIGINT)", sql(401))
        self.assertNotIn("${db_name:regex}", sql(601))
        for pid in (602, 603, 604):
            self.assertIn("prom_increase(", sql(pid))
            self.assertNotIn("prom_rate(", sql(pid))
            self.assertEqual(ps[pid]["fieldConfig"]["defaults"]["unit"], "short")
        self.assertIn("pgwatch_pg_stat_subscription_stats_apply_error_count", sql(603))
        self.assertEqual(ps[401]["transformations"][0]["options"]["indexByName"]["datname"], 0)
        self.assertEqual(ps[501]["transformations"][0]["options"]["indexByName"]["relname"], 1)


class Pieces(unittest.TestCase):
    def test_step_is_pinned_to_the_rollup_tier(self):
        h, d = 3_600_000, 86_400_000
        cases = [(6 * h, 30_000, 30_000), (7 * d - 1, 600_000, 600_000), (7 * d, 600_000, h),
                 (30 * d, 2_400_000, h), (30 * d, 2 * h + 1, 3 * h), (90 * d, 2 * h, d), (365 * d, 3 * d, 3 * d)]
        for span, iv, want in cases:
            self.assertEqual(C.pin_step(span, iv), want, (span, iv))
        self.assertIn("ELSE ${__interval_ms} END", C.STEP)
        # range targets use the pinned step; instants VictoriaMetrics' default of 5 min, their
        # point still aligned to $__interval
        self.assertIn(C.STEP, C.GRAFANA_PARAMS_RANGE["step_ms"])
        self.assertEqual(C.GRAFANA_PARAMS["step_ms"], "CAST(300000 AS BIGINT)")
        self.assertEqual(C.GRAFANA_PARAMS["interval_ms"], "CAST(${__interval_ms} AS BIGINT)")
        self.assertEqual(C.GRAFANA_PARAMS["end_ms"], "CAST((${__to} - ${__to} % ${__interval_ms}) AS BIGINT)")

    def test_rate_interval_is_grafanas(self):
        e = C.GRAFANA_PARAMS["rate_interval_ms"]
        self.assertEqual(e, "CAST(greatest(${__interval_ms} + 5000, 20000) AS BIGINT)")
        # max(interval + scrape, 4 x scrape), scrape 5 s: 1 s -> 20 s, 30 s -> 35 s
        f = lambda iv: max(iv + C.SCRAPE_MS, 4 * C.SCRAPE_MS)  # noqa: E731
        self.assertEqual((f(1000), f(30000)), (20000, 35000))

    def test_label_values(self):
        self.assertEqual(
            C.label_values_sql('label_values(pgwatch_db_size_size_b{cluster="$cluster_name", node_name="$node_name", '
                               'datname!="template1"},datname)'),
            "SELECT DISTINCT labels['datname'] AS value FROM series WHERE metric = 'pgwatch_db_size_size_b' AND "
            "labels['datname'] IS NOT NULL AND coalesce(labels['cluster'], '') = '${cluster_name}' AND "
            "coalesce(labels['node_name'], '') = '${node_name}' AND coalesce(labels['datname'], '') <> 'template1' "
            "ORDER BY 1")
        self.assertIn("regexp_full_match(coalesce(labels['a'], ''), 'x.*')",
                      C.label_values_sql('label_values(m{a=~"x.*"}, b)'))
        # a variable in a regex matcher is interpolated as a regex (multi-value / All -> (a|b))
        self.assertIn("regexp_full_match(coalesce(labels['wait_event_type'], ''), '${wait_event_type:regex}')",
                      C.label_values_sql('label_values(m{wait_event_type=~"$wait_event_type"}, wait_event)'))
        self.assertIn("coalesce(labels['datname'], '') = '${db_name}'",
                      C.label_values_sql('label_values(m{datname="$db_name"}, schema)'))
        # no metric, a __name__ matcher (Dashboard_99): the series view's metric column
        self.assertEqual(C.label_values_sql('label_values({__name__=~"host_.+"},cluster)'),
                         "SELECT DISTINCT labels['cluster'] AS value FROM series WHERE labels['cluster'] IS NOT NULL "
                         "AND regexp_full_match(metric, 'host_.+') ORDER BY 1")

    def test_sqlstring_vars(self):
        self.assertEqual(C.sqlstring_vars("a = '${query_id}' AND n = CAST(${top_n} AS BIGINT)"),
                         "a = ${query_id:sqlstring} AND n = CAST(${top_n:sqlstring} AS BIGINT)")
        # regex-formatted variables and built-ins are left alone
        s = "regexp_full_match(x, '${db_name:regex}') AND t < CAST(${__to} AS BIGINT)"
        self.assertEqual(C.sqlstring_vars(s), s)
        # --check renders ${x:sqlstring} the way Grafana does
        self.assertEqual(C.interpolate("${query_id:sqlstring}", {"${query_id}": "o'k"}), "'o''k'")

    def test_legend(self):
        cols = ["labels", "t", "value"]
        self.assertEqual(C.legend_expr("{{datname}}", cols), "coalesce(q.labels['datname'], '')")
        self.assertEqual(C.legend_expr("Max connections", cols), "'Max connections'")
        self.assertEqual(C.legend_expr("Postgres - {{wait_event_type}}", ["wait_event_type", "t", "value"]),
                         "'Postgres - ' || coalesce(CAST(q.\"wait_event_type\" AS VARCHAR), '')")
        self.assertIn("_displayname_long", C.legend_expr("{{$legend_label}}", ["labels", "t", "value", "_displayname_long"]))
        self.assertEqual(C.legend_expr("__auto", ["t", "value"]), "''")

    def test_matchers_become_variables(self):
        self.assertEqual(
            C.matchers_literal([["cluster", "=", "local"], ["node_name", "=", "node-01"],
                                ["datname", "=~", "target_database"], ["setting_name", "=", "block_size"]]),
            "[['cluster', '=', '${cluster_name}'], ['node_name', '=', '${node_name}'], "
            "['datname', '=~', '${db_name:regex}'], ['setting_name', '=', 'block_size']]")
        self.assertEqual(C.matchers_literal([]), "[]::VARCHAR[][]")


if __name__ == "__main__":
    unittest.main()
