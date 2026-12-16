#!/usr/bin/env python3
"""
PostgreSQL Reports Generator using PromQL

This script generates JSON reports containing Observations for specific PostgreSQL
check types (A002, A003, A004, A005, A007, D004, F001, F004, F005, H001, H002, H004,
I001, K001, K003, K004, K005, K006, K007, K008, M001, M002, M003, N001) by querying
Prometheus metrics using PromQL. A005 is the exception: it reads each monitored node
itself, with the node's pgwatch connection (reporter/a005.py).

IMPORTANT: Scope of this module
-------------------------------
This module ONLY generates JSON reports with raw Observations (data collected
from Prometheus/PostgreSQL). The following are explicitly OUT OF SCOPE:

  - Converting JSON reports to other formats (Markdown, HTML, PDF, etc.)
  - Generating Conclusions based on Observations
  - Generating Recommendations based on Conclusions
  - Any report rendering or presentation logic

These responsibilities are handled by separate components in the system.
The JSON output from this module serves as input for downstream processing.
"""

__version__ = "1.0.2"

# Version of the checkup JSON report contract (the report envelope + the
# per-check JSON schemas in reporter/schemas/). This is the versioned public
# surface that host applications embedding checkup depend on, and is independent
# of __version__ (the module/code version).
#
# Compatibility policy (semver applied to the contract, not the code):
#   - PATCH: editorial/no-op changes that cannot affect a consumer.
#   - MINOR: additive, backward-compatible changes (new optional fields, new
#     checks/schemas). Existing valid reports stay valid.
#   - MAJOR: breaking changes (removing/renaming a field, tightening a type,
#     making an optional field required).
#
# MUST stay identical to CONTRACT_VERSION in cli/lib/checkup.ts. A cross-language
# test (cli/test/contract-version.test.ts) asserts the two sources cannot drift.
CONTRACT_VERSION = "1.12.0"

import requests
import json
import math
import time
import re
import gc
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Any, Optional, Tuple, Sequence
import argparse
import sys
import os
from pathlib import Path
from urllib.parse import quote
try:
    import psycopg2
    import psycopg2.extras
except ImportError:  # pragma: no cover
    psycopg2 = None

import boto3
from requests_aws4auth import AWS4Auth

from reporter import a005 as a005_facts
from reporter import d001 as d001_facts
from reporter import d004 as d004_facts
from reporter import k004 as k004_facts
from reporter import k005 as k005_facts
from reporter import kblocks as kblocks_facts
from reporter import g003 as g003_facts
from reporter.cf_access import cf_access_headers
from reporter.logger import logger
from reporter.mon_client import MonClient
from reporter.wait_ready import read_sources
try:
    from monitoring_flask_backend.promql_utils import escape_promql_label as _promql_escape_label
except ImportError:  # pragma: no cover
    def _promql_escape_label(value: str) -> str:  # type: ignore[misc]
        """Inline fallback when monitoring_flask_backend is not installed."""
        return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


# K003 per-statement window facts: report key -> pg_stat_statements metric (pgwatch).
K003_WINDOW_METRICS = {
    "calls": "pgwatch_pg_stat_statements_calls",
    "rows": "pgwatch_pg_stat_statements_rows",
    "shared_blks_hit_bytes": "pgwatch_pg_stat_statements_shared_bytes_hit_total",
    "shared_blks_read_bytes": "pgwatch_pg_stat_statements_shared_bytes_read_total",
    "wal_bytes": "pgwatch_pg_stat_statements_wal_bytes",
    "temp_bytes_written": "pgwatch_pg_stat_statements_temp_bytes_written",
}
# The collector's pg_stat_statements export (mon/metrics.yml, metric
# pg_stat_statements, preset interval): a K003 reader needs it to say what "all" means.
# tests/reporter/test_k003_window_facts.py checks it against the config.
K003_EXPORT_RULE = {"top_n_per_database": 100, "ranked_by": "total_exec_time", "min_calls": 3,
                    "min_exec_time_ms": 1000, "interval_seconds": 30}
# K004 per-statement window facts: K003's, plus the time and the temp reads a per-call spill reading
# needs (ms per call; reads against writes).
K004_WINDOW_METRICS = {**K003_WINDOW_METRICS,
                       "exec_time_ms": "pgwatch_pg_stat_statements_exec_time_total",
                       "temp_bytes_read": "pgwatch_pg_stat_statements_temp_bytes_read"}
# K005 per-statement window facts: K003's, plus the time, full-page images and WAL records a per-call
# WAL reading needs (K005-O5: images against records).
K005_WINDOW_METRICS = {**K003_WINDOW_METRICS,
                       "exec_time_ms": "pgwatch_pg_stat_statements_exec_time_total",
                       "wal_fpi": "pgwatch_pg_stat_statements_wal_fpi",
                       "wal_records": "pgwatch_pg_stat_statements_wal_records"}
# K006–K008 per-statement window facts (postgresai#534): K003's, plus the time a per-call reading
# needs (ms per call beside blocks per call: K007-O2, K008-O1) and, in K006, the read time (K006-O3,
# left out when track_io_timing is off: a zero would read as no read time).
K007_WINDOW_METRICS = {**K003_WINDOW_METRICS,
                       "exec_time_ms": "pgwatch_pg_stat_statements_exec_time_total"}
K008_WINDOW_METRICS = dict(K007_WINDOW_METRICS)
K006_WINDOW_METRICS = {**K007_WINDOW_METRICS,
                       "blk_read_time_ms": "pgwatch_pg_stat_statements_block_read_total"}
#: The reports that carry the chart data CheckupLoop drew from live queries (postgresai#534).
CHART_DATA_CHECKS = ("A005", "K006", "K007", "K008")
K003_TEXT_CHARS = 200  # a statement's text in K003: enough to name it, small enough for 100 rows
K003_TEXT_FETCH_CHARS = 20000  # read this much to find the monitoring marker (test: every collector SQL fits)
MONITORING_MARKER = "pgwatch_generated"  # the comment every collector statement carries


#: One SQL token: a comment, a string (quoted or dollar-quoted), a quoted name, a word, a parenthesis or
#: punctuation. An unclosed comment, string or name runs to the end (a cut text).
_K003_TOKEN = re.compile(
    r"(?P<skip>/\*.*?(?:\*/|\Z)|--[^\n]*|[Ee]'(?:[^'\\]|\\.|'')*(?:'|\Z)|'(?:[^']|'')*(?:'|\Z)"
    r"|\$(?P<tag>(?:[A-Za-z_]\w*)?)\$.*?(?:\$(?P=tag)\$|\Z))"
    r'|(?P<name>"(?:[^"]|"")*(?:"|\Z)|[A-Za-z_][\w$]*)'
    r"|(?P<punct>[().,;])|(?P<other>\S)", re.S)
#: Words that follow FROM/JOIN/INTO/UPDATE and are not relations (upserts, row locks, LATERAL, subqueries).
_K003_NOT_RELATIONS = frozenset({"lateral", "select", "set", "skip", "of", "nowait", "only", "values", "limit",
                                 "offset", "fetch", "from", "join", "into", "update",
                                 # reserved: never an unquoted relation (a bare "update" alias, trigger/rule text)
                                 "order", "group", "having", "window", "where", "union", "intersect", "except",
                                 "for", "as", "on", "to", "using", "returning"})
#: Words that may follow INTO before the table (SELECT ... INTO TEMP TABLE t, INSERT INTO ONLY t).
_K003_INTO_MODIFIERS = ("only", "temp", "temporary", "unlogged", "table")
#: COPY ... FROM <source>: not relations there (they are legal table names elsewhere).
_K003_COPY_SOURCES = frozenset({"stdin", "program"})
#: Keywords a subquery's "(" follows ("as (", "in (", "exists ("): a "(" after them is not a call.
_K003_SQL_WORDS = frozenset({"as", "in", "exists", "any", "all", "some", "from", "join", "where", "on", "and", "or",
                             "not", "select", "union", "intersect", "except", "values", "lateral", "materialized",
                             "using", "by", "with", "recursive", "then", "else", "when", "case", "set", "returning",
                             "having", "into", "is", "array", "limit", "offset", "between", "like", "ilike"})


def _k003_tokens(text: str) -> List[Tuple[str, str]]:
    """(kind, text) per token: kind "name" (a word or quoted name), "punct" or "other"; comments and strings
    become one "other" token (nothing inside them is SQL)."""
    out: List[Tuple[str, str]] = []
    for m in _K003_TOKEN.finditer(text or ""):
        if m.group("skip") is not None:
            out.append(("other", "'"))
        elif m.group("name") is not None:
            out.append(("name", m.group("name")))
        elif m.group("punct") is not None:
            out.append(("punct", m.group("punct")))
        else:
            out.append(("other", m.group("other")))
    return out


def _k003_ctes(toks: List[Tuple[str, str]]) -> set:
    """The names a statement defines with WITH (`name [(cols)] as [not] [materialized] (`), lower case."""
    names = set()
    for i, (kind, value) in enumerate(toks):
        if kind != "name" or value.lower() != "as":
            continue
        k = i + 1
        while k < len(toks) and toks[k][0] == "name" and toks[k][1].lower() in ("not", "materialized"):
            k += 1
        if k >= len(toks) or toks[k][1] != "(":
            continue
        j = i - 1
        if j >= 0 and toks[j][1] == ")":  # a column list: back to its "("
            depth = 0
            while j >= 0:
                depth += toks[j][1] == ")"
                depth -= toks[j][1] == "("
                if depth == 0:
                    break
                j -= 1
            j -= 1
        if j >= 1 and toks[j][0] == "name" and toks[j - 1][1].lower() in ("with", "recursive", ","):
            names.add(toks[j][1].lower())
    return names


def k003_relations(text: str, limit: int = 3, truncated: bool = False) -> List[str]:
    """The first relations a statement reads or writes (FROM, JOIN, INTO, UPDATE), its own CTE names, functions,
    keywords and anything inside a function call left out: what names a statement whose text is cut (K003 report,
    #499). One pass over the tokens. ``truncated``: the text was cut (the sink's "..."): its last token may be a
    split name and is not read."""
    if truncated and text.endswith("..."):
        text = text[:-3]
    toks = _k003_tokens(text)
    if truncated and toks:  # the last token, and the qualified name it may end, may be split
        if toks.pop()[1] == "." and toks:
            toks.pop()
        while toks and toks[-1][1] == ".":
            toks.pop()
            if toks:
                toks.pop()
    first = next((v.lower() for k, v in toks if k == "name"), "")
    if first in ("fetch", "move"):
        return []  # FETCH/MOVE ... FROM <cursor>: no relation
    ctes = _k003_ctes(toks)
    calls: List[bool] = []  # per open "(": whether it opens a function call
    out: List[str] = []
    for i, (kind, value) in enumerate(toks):
        if value == "(":
            prev = toks[i - 1] if i else ("", "")
            calls.append(prev[0] == "name" and prev[1].lower() not in _K003_SQL_WORDS)
            continue
        if value == ")":
            if calls:
                calls.pop()
            continue
        word = value.lower() if kind == "name" else ""
        if word not in ("from", "join", "into", "update") or (
                word != "update" and i and toks[i - 1][1].lower() == "as"):
            continue  # not a keyword, or a column alias ("as from"); "prepare p as update t" is a statement
        if word == "from" and ((calls and calls[-1]) or (i and toks[i - 1][1].lower() == "distinct")):
            continue  # extract(epoch from x), trim(both $1 from x), a is distinct from b
        j = i + 1
        select_into = word == "into" and not (i and toks[i - 1][1].lower() in ("insert", "merge"))
        while j < len(toks) and toks[j][1].lower() in (_K003_INTO_MODIFIERS if select_into else ("only",)):
            j += 1
        if j >= len(toks) or toks[j][0] != "name":
            continue  # from (select ...), update; at the end
        parts = [toks[j][1]]
        while j + 2 < len(toks) and toks[j + 1][1] == "." and toks[j + 2][0] == "name":
            parts.append(toks[j + 2][1])
            j += 2
        name = ".".join(parts)
        follows = toks[j + 1][1] if j + 1 < len(toks) else ""
        if (parts[0].lower() in _K003_NOT_RELATIONS or (len(parts) == 1 and name.lower() in ctes)
                or (first == "copy" and word == "from" and name.lower() in _K003_COPY_SOURCES)
                or (word in ("from", "join") and follows == "(") or not name.strip('"')):
            continue
        if name not in out:
            out.append(name)
        if len(out) == limit:
            break
    return out


def _one_line(text: str, limit: int) -> str:
    """A statement's text on one line (whitespace collapsed), cut to `limit` characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit - 1] + "…"


# Schemas owned by PostgreSQL itself. Catalog and temp indexes cannot be
# dropped, so H001/H002/H004 must never recommend removing them (#345).
_SYSTEM_SCHEMAS = frozenset({"pg_catalog", "information_schema", "pg_toast"})
_SYSTEM_TEMP_SCHEMA_RE = re.compile(r"^pg_(toast_)?temp_")


# Why a report has no data, in words for its reader (UAT 2026-10-01: an empty
# `data: {}` said nothing). An empty node result gets `available` and `reason`.
# `available: false`: the report cannot tell "nothing found" from "not collected
# yet" or "the query failed". `available: true`: the check's source metric had
# rows for every covered database and the report kept none; the generator passes that
# evidence as `collected=True`.
_QUERY_STATS_REASON = (
    "No query statistics in the window. The monitoring records a query from pg_stat_statements once it has "
    "run at least 3 times and for 1 s in total, so an idle or newly connected database has none yet."
)
EMPTY_REPORT_REASONS = {
    **{check_id: _QUERY_STATS_REASON for check_id in ("K001", "K003", "K004", "K005", "K006", "K007", "K008", "M001", "M002", "M003")},
    "N001": "No active-session samples in the window: no session was active when sampled, or the collection has not run yet.",
    # initdb writes non-default settings, so a server always has some: none means none collected.
    "A007": "No settings in the collected metrics: the collection has not run yet, or the metrics query failed.",
    # The metrics below have a row only for what they find, so no row is also what "nothing found" looks like.
    "F004": "No table bloat estimate in the collected metrics: no table is larger than 1 MiB, the collection has not run yet, or the metrics query failed.",
    "F005": "No index bloat estimate in the collected metrics: no B-tree index is larger than 1 MiB, the collection has not run yet, or the metrics query failed.",
    "H001": "No invalid index in the collected metrics: there is none, the collection has not run yet, or the metrics query failed.",
    "H002": "No unused index in the collected metrics: there is none, the collection has not run yet, or the metrics query failed.",
    "H004": "No redundant index in the collected metrics: there is none, the collection has not run yet, or the metrics query failed.",
}
_DEFAULT_EMPTY_REASON = "No data for this check in the collected metrics yet."
# The source metric had rows for every database, all dropped as system-schema indexes.
# F004/F005 keep every row they read, so for them rows always mean data.
FOUND_NOTHING_REASONS = {
    "H001": "No invalid indexes found in the collected metrics.",
    "H002": "No unused indexes found in the collected metrics.",
    "H004": "No redundant indexes found in the collected metrics.",
}


def is_system_schema(name: Any) -> bool:
    """True for a PostgreSQL-owned schema (#345).

    The metric SQL excludes these, but a fleet still scraping with an older
    metrics.yml keeps shipping pg_catalog rows into Prometheus, so the
    monitoring-mode reporter filters them out again on the way into the report.

    Covers the top-100 rows only. On a stale scraper the metric's `$other$`
    tail row aggregates everything past the cap, so catalog bytes can still
    reach total_size_bytes through it; re-scraping with the fixed SQL is the
    real fix.
    """
    schema = str(name or "")
    return schema in _SYSTEM_SCHEMAS or bool(_SYSTEM_TEMP_SCHEMA_RE.match(schema))


class PostgresReportGenerator:
    # Default databases to always exclude
    DEFAULT_EXCLUDED_DATABASES = {'template0', 'template1', 'rdsadmin', 'azure_maintenance', 'cloudsqladmin', 'ubi_admin'}

    # F002 transaction ID / MultiXact wraparound severity policy. Kept in sync
    # with the express-mode implementation in cli/lib/checkup.ts (same-named
    # constants and evaluateWraparoundRisk). The severity ladder:
    #   - info (guard): emergency_age <= 0. The emergency threshold is unknown
    #     (settings unavailable — a realistic full-mode monitoring gap where the
    #     pg_settings_wraparound series are missing and default to 0). Without
    #     this guard every 2*0 / 1*0 comparison is trivially true and a gap turns
    #     into a false-positive "everything is high" storm; the report-level
    #     settings_available flag additionally forces the whole check to info.
    #   - critical: age >= F002_CRITICAL_AGE (half of the 2^31 wrap limit).
    #   - high: age >= 2 * emergency_age, OR age >= F002_FAILSAFE_HIGH_PCT% of
    #     the failsafe age (PG14+); 2x the soft emergency threshold is where
    #     anti-wraparound autovacuum should be running yet isn't keeping up.
    #   - warning: age >= emergency_age (the per-table/effective
    #     autovacuum_freeze_max_age at which anti-wraparound vacuum starts).
    F002_WRAPAROUND_LIMIT = 2_147_483_648
    F002_CRITICAL_AGE = 1_000_000_000
    F002_FAILSAFE_HIGH_PCT = 80
    F002_TABLE_LIMIT_PER_AGE = 50
    # F002's window (CheckupLoop F002-O2, postgres-ai/postgresai#549): the queries CheckupLoop asked
    # the monitoring box (7 days at a 1 h step), scoped to the node.
    F002_WINDOW_SECONDS = 7 * 86400
    F002_WINDOW_STEP_SECONDS = 3600
    F002_WINDOW_SERIES = (
        ("xid_age", "pgwatch_pg_database_wraparound_age_datfrozenxid"),
        ("txid_current", "pgwatch_pg_txid_current"),
        ("mxid_age", "pgwatch_pg_database_wraparound_age_datminmxid"),
    )

    WAIT_EVENT_SAMPLING_NOTE = (
        "Counts stored active-session gauge observations. Values depend on the "
        "collection cadence and missed scrapes; they are neither distinct "
        "wait-event starts nor Average Active Sessions."
    )

    # Settings filter lists for reports based on A003
    D004_SETTINGS = [
        'pg_stat_statements.max',
        'pg_stat_statements.track',
        'pg_stat_statements.track_utility',
        'pg_stat_statements.save',
        'pg_stat_statements.track_planning',
        'shared_preload_libraries',
        'track_activities',
        'track_counts',
        'track_functions',
        'track_io_timing',
        'track_wal_io_timing'
    ]

    F001_SETTINGS = [
        'autovacuum',
        'autovacuum_analyze_scale_factor',
        'autovacuum_analyze_threshold',
        'autovacuum_freeze_max_age',
        'autovacuum_max_workers',
        'autovacuum_multixact_freeze_max_age',
        'autovacuum_naptime',
        'autovacuum_vacuum_cost_delay',
        'autovacuum_vacuum_cost_limit',
        'autovacuum_vacuum_insert_scale_factor',
        'autovacuum_vacuum_scale_factor',
        'autovacuum_vacuum_threshold',
        'autovacuum_work_mem',
        # Source and newer settings the F001 settings table resolves (protocols
        # F001-S2): what -1 inherits, the insert trigger, PG18's cap and slots,
        # and the autovacuum log setting.
        'autovacuum_vacuum_insert_threshold',
        'autovacuum_vacuum_max_threshold',
        'autovacuum_worker_slots',
        'maintenance_work_mem',
        'log_autovacuum_min_duration',
        'vacuum_cost_delay',
        'vacuum_cost_limit',
        'vacuum_cost_page_dirty',
        'vacuum_cost_page_hit',
        'vacuum_cost_page_miss',
        'vacuum_freeze_min_age',
        'vacuum_freeze_table_age',
        'vacuum_multixact_freeze_min_age',
        'vacuum_multixact_freeze_table_age'
    ]

    # As the CLI's G003 (cli/lib/checkup.ts lockTimeoutSettingNames).
    G003_SETTINGS = [
        'lock_timeout',
        'statement_timeout',
        'idle_in_transaction_session_timeout',
        'idle_session_timeout',
        'deadlock_timeout',
        'max_locks_per_transaction',
        'max_pred_locks_per_transaction',
        'max_pred_locks_per_relation',
        'max_pred_locks_per_page',
        'log_lock_waits',
        'transaction_timeout',
    ]
    #: The window of G003's deadlocks and lock waits.
    G003_WINDOW_DAYS = 7
    #: The window of D001's temporary files and autovacuum runs.
    D001_WINDOW_DAYS = 7
    #: The window over which D004 checks that the statement statistics grow.
    D004_WINDOW_DAYS = 7
    #: The hourly grid of that window holds one reading or none in a box's first one to two hours
    #: (the store aligns the steps to the hour), so such a box is read over this last stretch at
    #: a one-minute step instead.
    D004_YOUNG_BOX_HOURS = 3

    G001_SETTINGS = [
        'shared_buffers',
        'work_mem',
        'maintenance_work_mem',
        'effective_cache_size',
        'autovacuum_work_mem',
        'max_wal_size',
        'min_wal_size',
        'wal_buffers',
        'checkpoint_completion_target',
        'max_connections',
        'max_prepared_transactions',
        'max_locks_per_transaction',
        'max_pred_locks_per_transaction',
        'max_pred_locks_per_relation',
        'max_pred_locks_per_page',
        'logical_decoding_work_mem',
        'hash_mem_multiplier',
        'temp_buffers',
        'shared_preload_libraries',
        'dynamic_shared_memory_type',
        'huge_pages',
        'max_files_per_process',
        'max_stack_depth',
        # The memory model's other inputs (protocols G001-O1): shared memory in
        # all, and the processes that each take their own work memory.
        'shared_memory_size',
        'autovacuum_max_workers',
        'max_worker_processes',
        'max_parallel_workers',
        'max_parallel_workers_per_gather',
        'max_parallel_maintenance_workers',
    ]
    #: G001 also carries every setting of these pg_settings categories (matched whole, as PromQL's
    #: =~; PostgreSQL 18 moved the worker, I/O and vacuum settings, both names are here) and these
    #: memory settings of other categories, per node: what CheckupLoop's live G001 set read from
    #: the box (protocols G001-O1 "every memory setting"; postgresai#537).
    G001_CATEGORIES = (
        "Resource Usage / .*|Autovacuum|Vacuuming / (Automatic Vacuuming|Cost-Based Vacuum Delay)|"
        "Write-Ahead Log / Checkpoints|Lock Management|"
        "Client Connection Defaults / Shared Library Preloading|"
        "Connections and Authentication / Connection Settings"
    )
    G001_NAMES = (
        "effective_cache_size", "wal_buffers", "shared_memory_size", "shared_memory_size_in_huge_pages",
        "huge_pages_status", "wal_decode_buffer_size", "track_activity_query_size", "max_wal_senders",
        "max_replication_slots", "max_logical_replication_workers", "max_active_replication_origins",
    )

    #: G001 window for connection peaks, server starts and host memory.
    G001_WINDOW = "7d"
    G001_WINDOW_SECONDS = 7 * 86400
    #: Applications listed by their own peak connection count.
    G001_APPLICATIONS_MAX = 5

    def __init__(self, prometheus_url: str = "http://sink-prometheus:9090",
                 postgres_sink_url: str = "postgresql://pgwatch@sink-postgres:5432/measurements",
                 excluded_databases: Optional[List[str]] = None,
                 use_current_time: bool = False,
                 sources_path: Optional[str] = None,
                 mon_url: Optional[str] = None,
                 mon_token: Optional[str] = None):
        """
        Initialize the PostgreSQL report generator.

        Args:
            prometheus_url: URL of the Prometheus instance (default: http://sink-prometheus:9090)
            postgres_sink_url: Connection string for the Postgres sink database
                              (default: postgresql://pgwatch@sink-postgres:5432/measurements)
            excluded_databases: Additional databases to exclude from reports
            use_current_time: If True, use current time instead of flooring to hour boundary.
                             Useful for testing with recently collected data.
            mon_url: pgai-mon URL (default: $PGAI_MON_URL). When set, metrics, query texts and
                     index definitions come from pgai-mon's POST /sql, and neither Prometheus nor
                     the Postgres sink is used.
            mon_token: bearer token for pgai-mon (default: $PGAI_MON_TOKEN)
        """
        mon_url = mon_url or os.environ.get('PGAI_MON_URL') or None
        # Instant queries evaluate at this module's clock (tests freeze it).
        self.mon: Optional[MonClient] = MonClient(
            mon_url, mon_token or os.environ.get('PGAI_MON_TOKEN') or None,
            clock=lambda: time.time()) if mon_url else None
        self.prometheus_url = prometheus_url
        self.base_url = f"{prometheus_url}/api/v1"
        self.postgres_sink_url = postgres_sink_url
        self.pg_conn = None
        self.use_current_time = use_current_time
        # The end of this run's hourly window, fixed at its first use (_run_window_end): every
        # report of one run covers the same hours, even when the run crosses an hour boundary.
        self._window_end_s: Optional[int] = None
        self._chart_cache: Dict[Any, Any] = {}
        # The pgwatch sources file: A005 connects to each node with its conn_str.
        self.sources_path = sources_path or os.environ.get(
            'REPORTER_SOURCES_PATH', '/postgres_ai_configs/pgwatch-prometheus/sources.yml')
        # Files that failed to upload, per report id; finish_report reads it.
        self.failed_uploads: Dict[int, List[str]] = {}
        self._build_metadata = self._load_build_metadata()
        # Combine default exclusions with user-provided exclusions
        self.excluded_databases = self.DEFAULT_EXCLUDED_DATABASES.copy()
        if excluded_databases:
            self.excluded_databases.update(excluded_databases)

        # AWS Managed Prometheus Support
        self.auth = None
        if os.environ.get('ENABLE_AMP', 'false').lower() == 'true':
            region = os.environ.get('AWS_REGION', 'us-east-1')
            service = 'aps'

            session = boto3.Session()
            credentials = session.get_credentials()

            if credentials:
                self.auth = AWS4Auth(
                    region=region,
                    service=service,
                    refreshable_credentials=credentials,
                )

        vm_user = os.environ.get('VM_AUTH_USERNAME')
        vm_pass = os.environ.get('VM_AUTH_PASSWORD')
        if not self.auth and vm_user and vm_pass:
            self.auth = (vm_user, vm_pass)

    def _read_text_file(self, path: str) -> Optional[str]:
        """Read and strip a small text file. Returns None if missing/empty/unreadable."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                value = f.read().strip()
            return value or None
        except Exception:
            return None

    def _load_build_metadata(self) -> Dict[str, Optional[str]]:
        """
        Load build metadata from the container filesystem.

        Defaults:
        - VERSION_FILE: /VERSION
        - BUILD_TS_FILE: /BUILD_TS
        Both paths can be overridden for testing via env:
        - PGAI_VERSION_FILE
        - PGAI_BUILD_TS_FILE
        """
        version_path = os.getenv("PGAI_VERSION_FILE", "/VERSION")
        build_ts_path = os.getenv("PGAI_BUILD_TS_FILE", "/BUILD_TS")
        return {
            "version": self._read_text_file(version_path),
            "build_ts": self._read_text_file(build_ts_path),
        }

    @staticmethod
    def _escape_promql_label(value: str) -> str:
        """Escape a value for use inside PromQL label matchers.

        Delegates to the shared implementation in
        monitoring_flask_backend.promql_utils to avoid duplicate logic.
        Coerces the input to str first so callers may pass numeric values.
        """
        return _promql_escape_label(str(value))

    def test_connection(self) -> bool:
        """Test connection to Prometheus (pgai-mon when configured)."""
        if self.mon:
            return self.mon.healthy()
        try:
            response = requests.get(f"{self.base_url}/status/config", timeout=10, auth=self.auth)
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False

    def connect_postgres_sink(self) -> bool:
        """Connect to Postgres sink database."""
        if not self.postgres_sink_url:
            return False
        if psycopg2 is None:
            raise RuntimeError("psycopg2 is required for postgres sink access but is not installed")

        try:
            self.pg_conn = psycopg2.connect(self.postgres_sink_url, connect_timeout=10)
            return True
        except Exception as e:
            logger.error(f"Postgres sink connection failed: {e}")
            return False

    def close_postgres_sink(self):
        """Close Postgres sink connection."""
        if self.pg_conn:
            self.pg_conn.close()
            self.pg_conn = None

    def get_index_definitions_from_sink(self, db_name: str = None) -> Dict[str, str]:
        """
        Get index definitions from the Postgres sink database.

        Args:
            db_name: Optional database name to filter results

        Returns:
            Dictionary mapping index names to their definitions
        """
        if self.mon:
            try:
                return self.mon.index_definitions(db_name)
            except Exception as e:
                logger.error(f"Error fetching index definitions from pgai-mon: {e}")
                return {}
        if not self.pg_conn:
            if not self.connect_postgres_sink():
                return {}

        index_definitions = {}

        try:
            with self.pg_conn.cursor(cursor_factory=psycopg2.extras.DictCursor, name='index_defs_cursor') as cursor:
                # Use server-side cursor for memory efficiency with large result sets
                # PERFORMANCE NOTE: This query will use a Seq Scan on index_definitions table.
                # This is acceptable because:
                # 1. This method is called VERY rarely (only during report generation)
                # 2. The table size is expected to remain small (< 10000 rows per database)
                # 3. Current latency is well under 1 second for typical workloads
                #
                # If the table grows significantly larger (>> 10000 rows) or latency exceeds 1s,
                # consider adding a GIN index on the data JSONB column or materialized view.
                if db_name:
                    query = """
                        select distinct on (data->>'indexrelname')
                            data->>'indexrelname' as indexrelname,
                            data->>'index_definition' as index_definition,
                            dbname
                        from public.index_definitions
                        where dbname = %s
                        order by data->>'indexrelname', time desc
                    """
                    cursor.execute(query, (db_name,))
                else:
                    query = """
                        select distinct on (dbname, data->>'indexrelname')
                            data->>'indexrelname' as indexrelname,
                            data->>'index_definition' as index_definition,
                            dbname
                        from public.index_definitions
                        order by dbname, data->>'indexrelname', time desc
                    """
                    cursor.execute(query)

                # Use iterator to fetch rows in batches instead of loading all at once
                for row in cursor:
                    if row['indexrelname']:
                        # Include database name in the key to avoid collisions across databases
                        key = f"{row['dbname']}.{row['indexrelname']}" if not db_name else row['indexrelname']
                        index_definitions[key] = row['index_definition']

        except Exception as e:
            logger.error(f"Error fetching index definitions from Postgres sink: {e}")

        return index_definitions

    def get_queryid_queries_from_sink(self, query_text_limit: int = 655360, db_names: List[str] = None,
                                      cluster: str = None, node_name: str = None) -> Dict[str, Dict[str, str]]:
        """
        Get queryid-to-query text mappings from the Postgres sink database.

        Args:
            query_text_limit: Maximum number of characters for each query text (default: 655360)
            db_names: Optional list of database names to filter results (default: fetch all)
            cluster, node_name: Optional cluster and node the texts were collected from (pgai-mon
                only; the Postgres sink does not record them)

        Returns:
            Dictionary with database names as keys, containing queryid->query mappings
        """
        if self.mon:
            try:
                return self.mon.query_texts(query_text_limit, db_names, cluster=cluster, node_name=node_name)
            except Exception as e:
                logger.error(f"Error fetching query texts from pgai-mon: {e}")
                return {}
        if not self.pg_conn:
            if not self.connect_postgres_sink():
                return {}

        queries_by_db: Dict[str, Dict[str, str]] = {}

        try:
            # Use server-side cursor for memory efficiency with large result sets
            with self.pg_conn.cursor(cursor_factory=psycopg2.extras.DictCursor, name='queryid_cursor') as cursor:
                # Query unique queryid-to-query mappings
                # The pgss_queryid_queries table stores deduplicated queryid->query mappings
                if db_names:
                    query = """
                        select distinct on (dbname, data->>'queryid')
                            dbname,
                            data->>'queryid' as queryid,
                            data->>'query' as query
                        from public.pgss_queryid_queries
                        where
                            dbname = ANY(%s)
                            and data->>'queryid' is not null
                            and data->>'query' is not null
                        order by dbname, data->>'queryid', time desc
                    """
                    cursor.execute(query, (db_names,))
                else:
                    query = """
                        select distinct on (dbname, data->>'queryid')
                            dbname,
                            data->>'queryid' as queryid,
                            data->>'query' as query
                        from public.pgss_queryid_queries
                        where
                            data->>'queryid' is not null
                            and data->>'query' is not null
                        order by dbname, data->>'queryid', time desc
                    """
                    cursor.execute(query)

                # Use iterator to fetch rows in batches instead of loading all at once
                for row in cursor:
                    db_name = row['dbname']
                    queryid = row['queryid']
                    query_text = row['query']

                    # Skip if queryid is missing
                    if not queryid:
                        continue

                    # Truncate query text if it exceeds the limit
                    if query_text and len(query_text) > query_text_limit:
                        query_text = query_text[:query_text_limit] + '...'

                    # Initialize database dict if needed
                    if db_name not in queries_by_db:
                        queries_by_db[db_name] = {}

                    queries_by_db[db_name][queryid] = query_text or ''

        except Exception as e:
            logger.error(f"Error fetching queryid queries from Postgres sink: {e}")

        return queries_by_db

    def query_instant(self, query: str) -> Dict[str, Any]:
        """
        Execute an instant PromQL query.

        Args:
            query: PromQL query string

        Returns:
            Dictionary containing the query results
        """
        if self.mon:
            return self.mon.query_instant(query)
        params = {'query': query}

        try:
            response = requests.get(f"{self.base_url}/query", params=params, auth=self.auth, timeout=30)
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Query failed with status {response.status_code}: {response.text}")
                return {}
        except Exception as e:
            logger.error(f"Query error: {e}")
            return {}

    def _get_postgres_version_info(self, cluster: str, node_name: str) -> Dict[str, str]:
        """
        Fetch and parse Postgres version information from pgwatch settings metrics.

        Notes:
        - This helper is intentionally defensive: it validates the returned setting_name label
          (tests may stub query responses broadly by metric name substring).
        - Uses a single query with a regex on setting_name to reduce roundtrips.
        """
        # Support both label schemas:
        # - newer/expected-by-tests: setting_name/setting_value
        # - older/pgwatch-tagged:    tag_setting_name/tag_setting_value
        _esc = self._escape_promql_label
        queries = [
            (
                "setting_name",
                f'last_over_time(pgwatch_settings_configured{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", '
                f'setting_name=~"server_version|server_version_num"}}[3h])',
            ),
            (
                "tag_setting_name",
                f'last_over_time(pgwatch_settings_configured{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", '
                f'tag_setting_name=~"server_version|server_version_num"}}[3h])',
            ),
        ]

        version_str = None
        version_num = None

        for label_name, query in queries:
            result = self.query_instant(query)
            if result.get("status") != "success":
                continue
            for item in (result.get("data", {}) or {}).get("result", []) or []:
                metric = item.get("metric", {}) or {}
                setting_name = metric.get("setting_name") or metric.get("tag_setting_name") or ""
                setting_value = metric.get("setting_value") or metric.get("tag_setting_value") or ""

                if setting_name == "server_version" and setting_value and not version_str:
                    version_str = setting_value
                elif setting_name == "server_version_num" and setting_value and not version_num:
                    version_num = setting_value

            if version_str or version_num:
                break

        if not (version_str or version_num):
            logger.warning(f"No version data found (cluster={cluster}, node_name={node_name})")

        server_version = version_str or "Unknown"
        version_info: Dict[str, str] = {
            "version": server_version,
            "server_version_num": version_num or "Unknown",
            "server_major_ver": "Unknown",
            "server_minor_ver": "Unknown",
        }

        if server_version != "Unknown":
            # Handle both formats:
            # - "15.3"
            # - "15.3 (Ubuntu 15.3-1.pgdg20.04+1)"
            version_parts = server_version.split()[0].split(".")
            if len(version_parts) >= 1 and version_parts[0]:
                version_info["server_major_ver"] = version_parts[0]
                if len(version_parts) >= 2:
                    version_info["server_minor_ver"] = ".".join(version_parts[1:])
                else:
                    version_info["server_minor_ver"] = "0"

        return version_info

    def generate_a002_version_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate A002 Version Information report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing version information
        """
        logger.info(f"Generating A002 Version Information report for cluster='{cluster}', node_name='{node_name}'...")
        version_info = self._get_postgres_version_info(cluster, node_name)
        return self.format_report_data(
            "A002", {"version": version_info, **self._a002_versions_window(cluster, node_name)}, node_name)

    def _a002_versions_window(self, cluster: str, node_name: str) -> Dict[str, Any]:
        """The server_version_num values the node reported over F001_WINDOW (CheckupLoop A013-O1:
        one value means the minor version was stable), or why they could not be read."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        failed = False
        seen: set = set()
        # Both label schemas, as _get_postgres_version_info reads them; a box whose labels changed
        # inside the window has values under each.
        for name, value in (("setting_name", "setting_value"), ("tag_setting_name", "tag_setting_value")):
            reply = self.query_instant(
                f'count by ({value}) (max_over_time(pgwatch_settings_configured'
                f'{{{sel}, {name}="server_version_num"}}[{self.F001_WINDOW}]))')
            if reply.get('status') != 'success':
                failed = True
                continue
            seen |= {str((row.get('metric') or {}).get(value) or '')
                     for row in (reply.get('data') or {}).get('result') or []} - {''}
        # A failed query may have held another version: a partial set would read as "stable".
        if seen and not failed:
            return {"server_version_nums_in_window": sorted(seen, key=lambda v: (len(v), v)),
                    "versions_window_seconds": self.F001_WINDOW_SECONDS}
        return {"versions_window_error": "the monitoring query failed" if failed
                else "monitoring has no server_version_num reading in the window"}

    def generate_a003_settings_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate A003 PostgreSQL Settings report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing settings information
        """
        logger.info("Generating A003 PostgreSQL Settings report...")

        # Query all PostgreSQL settings using the pgwatch_settings_configured metric with last_over_time
        # This metric has labels for each setting name
        _esc = self._escape_promql_label
        settings_query = f'last_over_time(pgwatch_settings_configured{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        result = self.query_instant(settings_query)

        settings_data = {}
        if result.get('status') == 'success' and result.get('data', {}).get('result'):
            for item in result['data']['result']:
                # Extract setting name from labels
                setting_name = item['metric'].get('setting_name', '')
                setting_value = item['metric'].get('setting_value', '')

                # Skip if we don't have a setting name
                if not setting_name:
                    continue

                # Get additional metadata from labels
                category = item['metric'].get('category', 'Other')
                unit = item['metric'].get('unit', '')
                context = item['metric'].get('context', '')
                vartype = item['metric'].get('vartype', '')

                settings_data[setting_name] = {
                    "setting": setting_value,
                    "unit": unit,
                    "category": category,
                    "context": context,
                    "vartype": vartype,
                    "pretty_value": self.format_setting_value(setting_name, setting_value, unit)
                }
        else:
            logger.warning(f"A003 - No settings data returned for cluster={cluster}, node_name={node_name}")
            logger.info(f"Query result status: {result.get('status')}")
            logger.info(f"Query result data: {result.get('data', {})}")

        return self.format_report_data("A003", settings_data, node_name, postgres_version=self._get_postgres_version_info(cluster, node_name))

    def generate_a004_cluster_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate A004 Cluster Information report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing cluster information
        """
        logger.info("Generating A004 Cluster Information report...")

        # Query cluster information
        _esc = self._escape_promql_label
        cluster_queries = {
            'active_connections': f'sum(last_over_time(pgwatch_pg_stat_activity_count{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", state="active"}}[3h]))',
            'idle_connections': f'sum(last_over_time(pgwatch_pg_stat_activity_count{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", state="idle"}}[3h]))',
            'total_connections': f'sum(last_over_time(pgwatch_pg_stat_activity_count{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h]))',
            'database_sizes': f'sum(last_over_time(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h]))',
            'cache_hit_ratio': f'sum(last_over_time(pgwatch_db_stats_blks_hit{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])) / clamp_min(sum(last_over_time(pgwatch_db_stats_blks_hit{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])) + sum(last_over_time(pgwatch_db_stats_blks_read{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])), 1) * 100',
            'transactions_per_sec': f'sum(rate(pgwatch_db_stats_xact_commit{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[5m])) + sum(rate(pgwatch_db_stats_xact_rollback{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[5m]))',
            'checkpoints_per_sec': f'sum(rate(pgwatch_pg_stat_bgwriter_checkpoints_timed{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[5m])) + sum(rate(pgwatch_pg_stat_bgwriter_checkpoints_req{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[5m]))',
            'deadlocks': f'sum(last_over_time(pgwatch_db_stats_deadlocks{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h]))',
            'temp_files': f'sum(last_over_time(pgwatch_db_stats_temp_files{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h]))',
            'temp_bytes': f'sum(last_over_time(pgwatch_db_stats_temp_bytes{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h]))',
        }

        cluster_data = {}
        for metric_name, query in cluster_queries.items():
            result = self.query_instant(query)
            if result.get('status') == 'success' and result.get('data', {}).get('result'):
                values = result['data']['result']
                if values:
                    latest_value = values[0].get('value', [None, None])[1]
                    cluster_data[metric_name] = {
                        "value": latest_value,
                        "unit": self.get_cluster_metric_unit(metric_name),
                        "description": self.get_cluster_metric_description(metric_name)
                    }

        # Get database sizes
        db_sizes_query = f'last_over_time(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        db_sizes_result = self.query_instant(db_sizes_query)
        database_sizes = {}

        if db_sizes_result.get('status') == 'success' and db_sizes_result.get('data', {}).get('result'):
            for result in db_sizes_result['data']['result']:
                db_name = result['metric'].get('datname', 'unknown')
                size_bytes = float(result['value'][1])
                database_sizes[db_name] = size_bytes

        return self.format_report_data(
            "A004",
            {
                "general_info": cluster_data,
                "database_sizes": database_sizes,
            },
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    def _node_source(self, cluster: str, node_name: str):
        src = next((s for s in read_sources(self.sources_path)
                    if s["cluster"] == cluster and s["node_name"] == node_name and s["conn_str"]), None)
        if src is None:
            return None, None
        return src["conn_str"], src.get("password_url")

    def generate_a005_extensions_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate A005 Extensions report: catalog facts of every database of the node.

        Unlike the other reports it reads the node itself, not Prometheus: once
        per run, with the connection pgwatch uses (the node's conn_str in the
        sources file), every database that accepts connections. A node that
        cannot be read is listed with the reason and no database
        (postgresai#474). See reporter/a005.py.
        """
        logger.info(f"Generating A005 Extensions report for cluster='{cluster}', node_name='{node_name}'...")
        conn_str, password_url = self._node_source(cluster, node_name)
        if conn_str is None:
            result = a005_facts.unreachable_node(RuntimeError("no connection for this node in the sources file"))
        else:
            try:
                result = a005_facts.node_facts(
                    conn_str, **({"opener": a005_facts.make_opener(password_url)} if password_url else {}))
            except Exception as err:  # the node: recorded in the file, the run goes on
                result = a005_facts.unreachable_node(err, conn_str)
                logger.warning(f"A005: node {node_name} not read: {result['data']['logical_slots_error']}")
        # The chart data CheckupLoop drew from live queries, from monitoring (postgresai#534): beside
        # `data`, never in it (the CLI's twin writes `data` alone).
        result.update(self._kblocks_node(cluster, node_name, self._run_timeline()))
        result.update(self._a005_database_sizes(cluster, node_name, self._run_timeline()))
        return self._attach_scrape_targets(self.format_report_data("A005", {node_name: result}, node_name), cluster)

    def generate_d001_logging_report(self, a003_report: Dict[str, Any], cluster: str = "local",
                                     node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate D001 Logging settings: the logging settings with what a change reaches
        (pg_settings.context), read from the node, plus what a logging decision needs
        (reporter/d001.py): the values stored per role and database, the login roles and
        their open sessions, the longest calls per role against the thresholds, and the
        temporary files and autovacuum runs of the last D001_WINDOW_DAYS from monitoring.
        Without the node the settings come from A003, with no context. A fact that cannot
        be read is left out with its reason, never written as none.
        """
        logger.info(f"Generating D001 report for cluster='{cluster}', node_name='{node_name}'...")
        _esc = self._escape_promql_label
        where = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        node = (a003_report.get('results') or {}).get(node_name) or {}
        settings = {name: dict(info) for name, info in (node.get('data') or {}).items()
                    if re.match(d001_facts.SETTING_PATTERN, name)}
        facts: Dict[str, Any] = {}

        conn_str, password_url = self._node_source(cluster, node_name)
        if conn_str is None:
            facts["node_error"] = "no connection for this node in the sources file"
        else:
            try:
                facts.update(d001_facts.catalog_facts(
                    conn_str, **({"opener": a005_facts.make_opener(password_url)} if password_url else {})))
            except Exception as err:  # the node: recorded in the file, the run goes on
                facts["node_error"] = a005_facts.error_text(err, a005_facts._secrets(conn_str))
                logger.warning(f"D001: node {node_name} not read: {facts['node_error']}")
        read = facts.pop("settings", None)
        if read:
            # The node's values are what a session starts with; the A003 entry is monitoring's.
            settings = {}
            for name, info in read.items():
                settings[name] = {
                    "setting": str(info["setting"]),
                    "unit": info["unit"],
                    "category": info["category"],
                    "context": info["context"],
                    "vartype": info["vartype"],
                    "pretty_value": self.format_setting_value(name, str(info["setting"]), info["unit"]),
                }
                facts.setdefault("setting_sources", {})[name] = {
                    "source": info["source"], "is_default": info["is_default"],
                    "pending_restart": info["pending_restart"]}

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=self.D001_WINDOW_DAYS)
        # Autovacuum, per table: a table the metric skips (under a lock) leaves a gap, where a per-database
        # sum dips and then reads its lifetime count as new runs. No partition root (its row sums its leaves)
        # and no '$other$', which sums whatever ranks past 100, roots included. A floor: runs past rank 100
        # and on a table's first reading are not counted.
        runs = (f'pgwatch_table_stats_autovacuum_count{{{where}, schema!="$other$"}} unless on (datname, schema, table_name) '
                f'(pgwatch_table_stats_is_part_root{{{where}}} == 1)')
        for key, query, labels, floor in (
                ("temp_files", f'pgwatch_db_stats_temp_files{{{where}}}', ("datname",), False),
                ("temp_bytes", f'pgwatch_db_stats_temp_bytes{{{where}}}', ("datname",), False),
                ("autovacuum_runs", runs, ("datname", "schema", "table_name"), True)):
            window = d001_facts.counter_window(self.query_range(query, start, end, step="1h"), labels=labels)
            if window and floor:
                window["floor"] = True
            if window:
                facts[key] = window
            else:
                facts[f"{key}_error"] = "monitoring has fewer than two readings of the counter"

        node_result: Dict[str, Any] = {"data": settings, "logging": facts}
        version = self.extract_postgres_version_from_a003(a003_report, node_name)
        if version:
            node_result["postgres_version"] = version
        return self.format_report_data("D001", {node_name: node_result}, node_name)

    #: G003-S2's series, as CheckupLoop asked the box for it: the blocked/blocking session pairs
    #: (lock-wait series) with a sample in the hour before each point; 0 when there were none.
    G003_HOURLY_QUERY = 'count(max_over_time(pgwatch_lock_waits_blocked_ms{{{where}}}[1h])) or vector(0)'
    G003_HOURLY_STEP_SECONDS = 3600

    def _g003_lock_waits_hourly(self, where: str, end: datetime) -> Dict[str, Any]:
        """The session pairs (lock-wait series, not lock_waits.pairs' statement pairs) in the hour before
        each point, every whole hour of the G003 window up to ``end`` rounded down to the hour, as
        ``[unix_seconds, pairs]`` points: ``hourly``, or ``hourly_error`` when a query failed or answered
        part of the window (never a partial window). One range query a day, (end - (n+1)d, end - nd] of
        the rounded end, as the pairs themselves (#530): one lock-wait series per blocked/blocker pair
        is too many for one 7-day query."""
        query = self.G003_HOURLY_QUERY.format(where=where)
        step = self.G003_HOURLY_STEP_SECONDS
        # Whole hours, as the box answers the 7-day question: VictoriaMetrics (and pgai-mon, which copies
        # it) aligns a range of 50 or more points to the step, but leaves a shorter one, such as a day of
        # hours, where it was asked.
        end = datetime.fromtimestamp(int(end.timestamp()) // step * step, timezone.utc)
        points: Dict[int, int] = {}
        for n in range(self.G003_WINDOW_DAYS):
            day_end = end - timedelta(days=n)
            series = self._query_range_or_none(query, day_end - timedelta(days=1) + timedelta(seconds=step),
                                               day_end, step=f"{step}s")
            if series is None:
                return {"hourly_error": "the monitoring query failed"}
            for item in series:
                values = item.get("values") if isinstance(item, dict) else None
                for pair in values if isinstance(values, list) else []:
                    try:
                        ts, number = float(pair[0]), float(pair[1])
                    except (TypeError, ValueError, IndexError, KeyError):
                        continue
                    if math.isfinite(ts) and math.isfinite(number):
                        points[int(ts)] = max(points.get(int(ts), 0), int(number))
        if len(points) != self.G003_WINDOW_DAYS * 86400 // step:  # a day answered without some of its hours
            return {"hourly_error": "monitoring answered part of the window"}
        return {"hourly": {"window_seconds": self.G003_WINDOW_DAYS * 86400, "step_seconds": step,
                           "pairs": [[ts, points[ts]] for ts in sorted(points)]}}

    def generate_g003_timeouts_report(self, a003_report: Dict[str, Any], cluster: str = "local",
                                      node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate G003 Timeouts, locks, deadlocks: the same file as the CLI's, plus
        what a timeout decision needs (reporter/g003.py): the values stored per role
        and database and the longest call per role, read from the node as for A005,
        and the deadlocks and lock waits of the last G003_WINDOW_DAYS from monitoring.
        A fact that cannot be read is left out with its reason, never written as none.
        """
        logger.info(f"Generating G003 report for cluster='{cluster}', node_name='{node_name}'...")
        _esc = self._escape_promql_label
        where = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        node = (a003_report.get('results') or {}).get(node_name) or {}
        settings = {name: info for name, info in (node.get('data') or {}).items() if name in self.G003_SETTINGS}
        data: Dict[str, Any] = {"settings": settings}

        def latest(query: str) -> Optional[List[Dict[str, Any]]]:
            """The series, or None when the query failed: never read as no series."""
            result = self.query_instant(query)
            return result.get('data', {}).get('result', []) if result.get('status') == 'success' else None

        def total(query: str) -> Optional[int]:
            rows = latest(query)
            return int(float(rows[0]['value'][1])) if rows else None

        deadlocks = total(f'sum(last_over_time(pgwatch_db_stats_deadlocks{{{where}}}[3h]))')
        conflicts = total(f'sum(last_over_time(pgwatch_db_stats_conflicts{{{where}}}[3h]))')
        reset = total(f'min(last_over_time(pgwatch_stats_reset_stats_reset_epoch{{{where}}}[3h]))')
        data["deadlock_stats"] = None if deadlocks is None or conflicts is None else {
            "deadlocks": deadlocks,
            "conflicts": conflicts,
            "stats_reset": datetime.fromtimestamp(reset, timezone.utc).isoformat() if reset else None,
        }
        if data["deadlock_stats"] is None:
            data["deadlock_stats_error"] = "the monitoring counters could not be read"

        end = datetime.now(timezone.utc)
        start = end - timedelta(days=self.G003_WINDOW_DAYS)
        window = g003_facts.deadlock_window(
            self.query_range(f'pgwatch_db_stats_deadlocks{{{where}}}', start, end, step="1h"), step_seconds=3600)
        version = self.extract_postgres_version_from_a003(a003_report, node_name)
        major = str(version.get('server_major_ver') or '')
        if not window:
            data["deadlock_window_error"] = "monitoring has fewer than two readings of the counter"
        else:
            data["deadlock_window"] = window

        def per_day() -> Tuple[Optional[List[List[Dict[str, Any]]]], Optional[List[List[Dict[str, Any]]]]]:
            """max_over_time and tmax_over_time over each day of the window, (t - (n+1)d, t - nd]:
            one series per blocked/blocker pair, too many for one 7-day query (#530). A day's two
            queries run back to back, so both see (nearly) the same day: each query is evaluated
            at its own "now". The maxima are None if a day failed, the times None if a day's
            tmax failed."""
            maxima: List[List[Dict[str, Any]]] = []
            times: Optional[List[List[Dict[str, Any]]]] = []
            for n in range(self.G003_WINDOW_DAYS):
                sel = f'pgwatch_lock_waits_blocked_ms{{{where}}}[1d]{f" offset {n}d" if n else ""}'
                rows = latest(f'max_over_time({sel})')
                if rows is None:
                    return None, None
                maxima.append(rows)
                if times is not None:
                    at_rows = latest(f'tmax_over_time({sel})')
                    times = None if at_rows is None else times + [at_rows]
            return maxima, times

        # Lock waits do not wait for the deadlock counter's window: a box's first upload (one reading, or
        # readings inside the current hour that an hourly grid does not show) has lock waits too, and they
        # are then over the window asked. With no reading at all, monitoring has nothing yet, and "no lock
        # waits" would be written as none. An instant query decides it: a failed range query reads as no
        # readings, and CheckupLoop takes "no readings yet" as final (it then asks the box nothing).
        longest_days, at_days = None, None
        readings = None
        if not (major.isdigit() and int(major) < 14):
            readings = latest(f'count(last_over_time(pgwatch_db_stats_deadlocks{{{where}}}[{self.G003_WINDOW_DAYS}d]))')
        if major.isdigit() and int(major) < 14:  # the metric has SQL from 14 (metrics.yml lock_waits)
            data["lock_waits_error"] = f"the lock-wait metric needs PostgreSQL 14; this is {major}"
        elif readings is None:
            data["lock_waits_error"] = "the monitoring query failed"
        elif not readings:
            data["lock_waits_error"] = "monitoring has no readings yet"
        else:
            longest_days, at_days = per_day()
            if longest_days is None:
                data["lock_waits_error"] = "the monitoring query failed"
        if longest_days is not None:
            longest, at = g003_facts.combine_days(longest_days, at_days)
            texts: Dict[str, str] = {}
            if longest:
                for queries in self.get_queryid_queries_from_sink(cluster=cluster, node_name=node_name).values():
                    texts.update(queries)
            asked = {"start": g003_facts._iso(start.timestamp()), "end": g003_facts._iso(end.timestamp()),
                     "days": float(self.G003_WINDOW_DAYS)}
            data["lock_waits"] = g003_facts.lock_waits(longest, at, window=window or asked, query_text=texts.get)
            data["lock_waits"].update(self._g003_lock_waits_hourly(where, end))

        conn_str, password_url = self._node_source(cluster, node_name)
        if conn_str is None:
            data["roles_error"] = "no connection for this node in the sources file"
        else:
            try:
                data.update(g003_facts.catalog_facts(
                    conn_str, **({"opener": a005_facts.make_opener(password_url)} if password_url else {})))
            except Exception as err:  # the node: recorded in the file, the run goes on
                data["roles_error"] = a005_facts.error_text(err, a005_facts._secrets(conn_str))
                logger.warning(f"G003: node {node_name} not read: {data['roles_error']}")
        # Keyed by node, as A005: format_report_data takes any value holding a `data` key
        # for a node, and a database named `data` can be in database_settings.
        node_result: Dict[str, Any] = {"data": data}
        if version:
            node_result["postgres_version"] = version
        return self.format_report_data("G003", {node_name: node_result}, node_name)

    def generate_a007_altered_settings_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[
        str, Any]:
        """
        Generate A007 Altered Settings report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing altered settings information
        """
        _esc = self._escape_promql_label
        logger.info("Generating A007 Altered Settings report...")

        # Query settings by source using the pgwatch_settings_is_default metric with last_over_time
        # This returns settings where is_default = 0 (i.e., non-default/altered settings)
        settings_by_source_query = f'last_over_time(pgwatch_settings_is_default{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h]) < 1'
        result = self.query_instant(settings_by_source_query)

        altered_settings = {}
        if result.get('status') == 'success' and result.get('data', {}).get('result'):
            for item in result['data']['result']:
                # Extract setting information from labels
                setting_name = item['metric'].get('setting_name', '')
                value = item['metric'].get('setting_value', '')
                unit = item['metric'].get('unit', '')
                category = item['metric'].get('category', 'Other')

                # Skip if we don't have a setting name
                if not setting_name:
                    continue

                pretty_value = self.format_setting_value(setting_name, value, unit)
                altered_settings[setting_name] = {
                    "value": value,
                    "unit": unit,
                    "category": category,
                    "pretty_value": pretty_value
                }
        else:
            logger.warning(f"A007 - No altered settings data returned for cluster={cluster}, node_name={node_name}")
            logger.info(f"Query result status: {result.get('status')}")

        return self.format_report_data("A007", altered_settings, node_name, postgres_version=self._get_postgres_version_info(cluster, node_name))

    # ==================================================================================
    # H001: Invalid Indexes - Observation Data for Decision Tree
    # ==================================================================================
    #
    # This report collects observation data that enables decision tree analysis:
    #   - has_valid_duplicate / valid_duplicate_name: Is there a valid index on same column(s)?
    #   - is_pk / is_unique / constraint_name: Does it back a constraint (UNIQUE / PK)?
    #   - table_row_estimate: Is the table small (< 10K rows)?
    #
    # The JSON report contains ONLY observations (raw data).
    # Recommendations (DROP, RECREATE, UNCERTAIN) are computed at render time:
    #   - CLI: cli/lib/checkup.ts -> getInvalidIndexRecommendation()
    #   - UI: Grafana dashboard or web template applies the same logic
    #
    # ==================================================================================

    def generate_a014_resource_sizing_report(self, cluster: str = "local", node_name: str = "node-01",
                                             window_hours: int = 168) -> Dict[str, Any]:
        """
        Generate A014 Resource sizing report: how much CPU, memory, disk I/O and
        connections the database server used over the last week (or since data
        began). Measurements only: the platform holds the compute tier and makes
        the sizing verdict (platform-all#1051). CPU, memory and disk need host_*
        series (host stats); without them those fields are null.

        Args:
            cluster: Cluster name
            node_name: Node name
            window_hours: How far back to look (at most what the box keeps)

        Returns:
            Dictionary with the A014 measurements and a 5-minute series
        """
        logger.info("Generating A014 Resource sizing report...")
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        step = 300
        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=window_hours)
        grid_start = int(start.timestamp()) // step * step + step
        grid = list(range(grid_start, int(end.timestamp()) + 1, step))

        series_queries = {
            'cpu_pct': f'max_over_time(host_cpu_utilization_percent{{{sel}}}[5m])',
            'mem_available_pct': (f'100 * min_over_time(host_memory_available_bytes{{{sel}}}[5m])'
                                  f' / max_over_time(host_os_memory_total_bytes{{{sel}}}[5m])'),
            # The 5-minute averages: the platform reads a point at the limit as
            # five minutes sustained there, so it must not be the busiest minute.
            'disk_mbps': (f'avg_over_time((host_disk_read_bytes_per_second{{{sel}}}'
                          f' + host_disk_write_bytes_per_second{{{sel}}})[5m:1m]) / 1000000'),
            'disk_iops': (f'avg_over_time((host_disk_read_iops{{{sel}}}'
                          f' + host_disk_write_iops{{{sel}}})[5m:1m])'),
            'backends': f'max_over_time(sum(pgwatch_pg_stat_activity_count{{{sel}}})[5m:1m])',
            # Resource sizing for RDS and ClickHouse (platform-all#1101): the
            # average CPU (a burstable class's baseline is an average), memory
            # available in bytes (RDS without Enhanced Monitoring has no total,
            # the platform divides by the class's RAM), and the credit and
            # burst balances (5-minute metrics; the lowest in each 5 minutes,
            # the surplus at its highest).
            'cpu_avg_pct': f'avg_over_time(host_cpu_utilization_percent{{{sel}}}[5m])',
            'mem_available_bytes': f'min_over_time(host_memory_available_bytes{{{sel}}}[5m])',
            'cpu_credit_balance': f'min_over_time(host_cpu_credit_balance{{{sel}}}[5m])',
            'cpu_surplus_balance': f'max_over_time(host_cpu_surplus_credit_balance{{{sel}}}[5m])',
            'burst_balance_pct': f'min_over_time(host_disk_burst_balance_percent{{{sel}}}[5m])',
            'ebs_io_balance_pct': f'min_over_time(host_ebs_io_balance_percent{{{sel}}}[5m])',
            'ebs_byte_balance_pct': f'min_over_time(host_ebs_byte_balance_percent{{{sel}}}[5m])',
        }
        lowest = {'mem_available_pct', 'mem_available_bytes', 'cpu_credit_balance', 'burst_balance_pct',
                  'ebs_io_balance_pct', 'ebs_byte_balance_pct'}
        series: Dict[str, List[Optional[float]]] = {}
        first_ts: Optional[int] = None
        for name, query in series_queries.items():
            points: Dict[int, float] = {}
            for item in self.query_range(query, start, end, step=f"{step}s"):
                for ts, value in item.get('values', []):
                    try:
                        v = float(value)
                    except (TypeError, ValueError):
                        continue
                    if v != v or v in (float('inf'), float('-inf')):
                        continue
                    t = int(float(ts)) // step * step
                    points[t] = min(points.get(t, v), v) if name in lowest else max(points.get(t, v), v)
            if points:
                first = min(points)
                first_ts = first if first_ts is None else min(first_ts, first)
            series[name] = [round(points[t], 3) if t in points else None for t in grid]

        def _values(name: str) -> List[float]:
            return [v for v in series.get(name, []) if v is not None]

        def _pct(values: List[float], q: float) -> Optional[float]:
            if not values:
                return None
            ordered = sorted(values)
            pos = (len(ordered) - 1) * q
            lo = int(pos)
            hi = min(lo + 1, len(ordered) - 1)
            return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 3)

        def _instant(query: str) -> Optional[float]:
            result = self.query_instant(query)
            if result.get('status') == 'success' and result.get('data', {}).get('result'):
                try:
                    return float(result['data']['result'][0]['value'][1])
                except (KeyError, IndexError, TypeError, ValueError):
                    return None
            return None

        # The value is a label: after a resize (or a tier change) the window holds
        # the old and the new one; the series sampled last is current.
        max_connections = None
        settings = self.query_instant(
            f'tlast_over_time(pgwatch_settings_configured{{{sel}, setting_name="max_connections"}}[3h])')
        if settings.get('status') == 'success' and settings.get('data', {}).get('result'):
            try:
                newest = max(settings['data']['result'], key=lambda r: float(r['value'][1]))
                max_connections = int(newest['metric'].get('setting_value'))
            except (KeyError, IndexError, TypeError, ValueError):
                max_connections = None

        cpu, mem, mbps, iops, backends = (_values(n) for n in
                                          ('cpu_pct', 'mem_available_pct', 'disk_mbps', 'disk_iops', 'backends'))
        cpu_avg = _values('cpu_avg_pct')
        total_bytes = _instant(f'last_over_time(host_os_memory_total_bytes{{{sel}}}[3h])')
        free_bytes = _instant(f'last_over_time(host_disk_free_bytes{{{sel}}}[3h])')
        db_size = _instant(f'sum(last_over_time(pgwatch_db_size_size_b{{{sel}}}[3h]))')
        # The hours with host data (CPU or memory), not the earliest point of any
        # series: pgwatch may run long before host metrics are allowed. Without
        # host metrics, the span of what there is.
        host_points = sum(1 for c, m in zip(series['cpu_pct'], series['mem_available_pct'])
                          if c is not None or m is not None)
        if host_points:
            hours = round(host_points * step / 3600, 2)
        else:
            hours = round((int(end.timestamp()) - first_ts) / 3600, 2) if first_ts is not None else 0

        data = {
            "window_hours": min(hours, float(window_hours)),
            "host_metrics": bool(cpu),
            "cpu": {"cores": None, "p95_pct": _pct(cpu, 0.95), "max_pct": max(cpu) if cpu else None,
                    "avg_pct": round(sum(cpu_avg) / len(cpu_avg), 3) if cpu_avg else None},
            "memory": {
                "total_bytes": int(total_bytes) if total_bytes is not None else None,
                "available_min_pct": min(mem) if mem else None,
                "available_p5_pct": _pct(mem, 0.05),
            },
            "disk": {
                "mbps_p95": _pct(mbps, 0.95), "mbps_max": max(mbps) if mbps else None,
                "iops_p95": _pct(iops, 0.95), "iops_max": max(iops) if iops else None,
                "free_bytes": int(free_bytes) if free_bytes is not None else None,
            },
            "connections": {
                "backends_p95": _pct(backends, 0.95),
                "backends_max": max(backends) if backends else None,
                "max_connections": max_connections,
            },
            "db_size_bytes": int(db_size) if db_size is not None else None,
            "series": {
                "step_seconds": step,
                "start_epoch": grid[0] if grid else None,
                "cpu_pct": series.get('cpu_pct', []),
                "mem_available_pct": series.get('mem_available_pct', []),
                "disk_mbps": series.get('disk_mbps', []),
                "disk_iops": series.get('disk_iops', []),
                # Older reporters sent the busiest minute per point; the
                # platform judges IOPS only when it sees this (platform-all#1086).
                "disk_iops_kind": "avg_5m",
                # The sizing series exist only where the box collects them.
                **{name: series[name] for name in ('cpu_avg_pct', 'mem_available_bytes', 'cpu_credit_balance',
                                                   'cpu_surplus_balance', 'burst_balance_pct', 'ebs_io_balance_pct',
                                                   'ebs_byte_balance_pct') if _values(name)},
            },
        }
        observed = self._a014_observed_size(sel, start, end, step, _instant)
        if observed:
            data["observed_size"] = observed
        return self.format_report_data("A014", data, node_name,
                                       postgres_version=self._get_postgres_version_info(cluster, node_name))

    def _a014_observed_size(self, sel: str, start: datetime, end: datetime, step: int,
                            instant) -> Optional[Dict[str, Any]]:
        """
        What the database server is, for the platform's sizing (platform-all#1101):
        an RDS instance from rds-host-stats' host_instance_info, a ClickHouse
        Managed Postgres service from the ClickHouse Cloud API (with the key the
        box scrapes with) or, failing that, its metrics. None otherwise.
        seen_at_epoch: the last time it was seen; since_epoch: the first point
        of the current size after any other in the window (a resize), else None.
        """
        def history(query: str, key) -> List[Tuple[int, Any]]:
            out: List[Tuple[int, Any]] = []
            for item in self.query_range(query, start, end, step=f"{step}s"):
                for ts, _ in item.get('values', []):
                    out.append((int(float(ts)) // step * step, key(item.get('metric', {}))))
            return sorted(out, key=lambda p: p[0])

        def resize_cut(points: List[Tuple[int, Any]]) -> Optional[int]:
            current = points[-1][1]
            other = [t for t, v in points if v != current]
            if not other:
                return None
            return min((t for t, v in points if v == current and t > max(other)), default=None)

        def last(name: str) -> Optional[float]:
            return instant(f'last_over_time({name}{{{sel}}}[3h])')

        info = history(f'last_over_time(host_instance_info{{{sel}}}[10m])', lambda m: dict(m))
        # Each label set's last sample (tlast_over_time, VictoriaMetrics), over
        # the window plus the grid's 10-minute carry-over and a step: every
        # label set on the grid has one.
        latest = self.query_instant(
            f'tlast_over_time(host_instance_info{{{sel}}}[{int((end - start).total_seconds()) + 600 + step}s])')
        try:
            newest = sorted((latest.get('data') or {}).get('result') or [],
                            key=lambda r: float(r['value'][1]), reverse=True)
            if newest:
                at = int(float(newest[0]['value'][1]))
                labels = {k: v for k, v in newest[0].get('metric', {}).items() if k != '__name__'}
                # After a resize (or a storage change) last_over_time[10m] keeps the
                # old label set on the grid for 10 minutes past its last sample:
                # those points go, so the label set sampled last is current and
                # the resize is where it starts.
                def key(m: Dict[str, Any]) -> frozenset:
                    return frozenset((k, v) for k, v in m.items() if k != '__name__')
                last_seen: Dict[frozenset, float] = {}
                for r in newest:
                    last_seen.setdefault(key(r.get('metric', {})), float(r['value'][1]))
                info = [(t, m) for t, m in info if key(m) == key(labels) or t <= last_seen.get(key(m), t)]
                # The grid ends at the last 5-minute point before now: a box that
                # started minutes ago (its first report runs 3 minutes in) has the
                # info only after it.
                if not info or at > info[-1][0]:
                    info.append((at, labels))
                elif key(info[-1][1]) != key(labels):
                    info.append((info[-1][0], labels))
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        if info:
            labels = info[-1][1]
            size_bytes, max_bytes = last('host_disk_size_bytes'), last('host_disk_max_size_bytes')
            iops, throughput = last('host_disk_provisioned_iops'), last('host_disk_provisioned_throughput_bytes_per_second')
            return {
                "provider": "aurora" if str(labels.get('engine', '')).startswith('aurora') else "rds",
                "size": labels.get('instance_class'),
                "region": labels.get('region'),
                "engine": labels.get('engine'),
                "multi_az": labels.get('multi_az') == 'true' if labels.get('multi_az') else None,
                "storage": {
                    "type": labels.get('storage_type'),
                    "size_gb": round(size_bytes / 2 ** 30, 1) if size_bytes else None,
                    "max_size_gb": round(max_bytes / 2 ** 30, 1) if max_bytes else None,
                    "iops": int(iops) if iops else None,
                    "throughput_mbps": round(throughput / 1e6, 1) if throughput else None,
                },
                "seen_at_epoch": info[-1][0],
                "since_epoch": resize_cut([(t, m.get('instance_class')) for t, m in info]),
            }

        if instant(f'last_over_time(host_provider_info{{{sel}, provider="ClickHouse"}}[3h])') is None:
            return None
        # A resize shows as a change of vCPUs or memory (the API returns only
        # the current size): one series whose value carries both.
        shape_values: List[Tuple[int, Any]] = []
        for item in self.query_range(f'last_over_time(host_cpu_cores{{{sel}}}[10m]) * 1e15'
                                     f' + last_over_time(host_os_memory_total_bytes{{{sel}}}[10m])',
                                     start, end, step=f"{step}s"):
            for ts, v in item.get('values', []):
                shape_values.append((int(float(ts)) // step * step, v))
        shape_values.sort(key=lambda p: p[0])
        vcpus, memory, storage = last('host_cpu_cores'), last('host_os_memory_total_bytes'), last('host_disk_size_bytes')
        observed: Dict[str, Any] = {
            "provider": "clickhouse",
            "size": None, "region": None, "standbys": None, "org_tier": None,
            "vcpus": int(vcpus) if vcpus else None,
            "memory_bytes": int(memory) if memory else None,
            "storage": {"type": "nvme", "size_gb": round(storage / 2 ** 30, 1) if storage else None,
                        "max_size_gb": None, "iops": None, "throughput_mbps": None},
            # No grid point in the last 10 minutes: when the metrics were last scraped.
            "seen_at_epoch": shape_values[-1][0] if shape_values else self._a014_last_sample_epoch(
                f'tlast_over_time(host_os_memory_total_bytes{{{sel}}}[3h])', end),
            "since_epoch": resize_cut(shape_values) if shape_values else None,
            "size_source": "metrics",
        }
        observed.update(self._clickhouse_service_size(sel))
        return observed

    def _a014_last_sample_epoch(self, query: str, default: datetime) -> int:
        """The newest last-sample time a tlast_over_time query returns, else default."""
        try:
            result = (self.query_instant(query).get('data') or {}).get('result') or []
            return max(int(float(r['value'][1])) for r in result) if result else int(default.timestamp())
        except (KeyError, IndexError, TypeError, ValueError):
            return int(default.timestamp())

    def _clickhouse_service_size(self, sel: str = '') -> Dict[str, Any]:
        """
        The ClickHouse Cloud service's size, region, standbys and org tier, read
        with the API key the box scrapes the service's metrics with: the CLI's
        scrape file (host-metrics/clickhouse-<name>.yml, written by js-yaml, so
        its scalars are plain) and the secret beside it. Read-only GETs. {} when
        there is no file, or the API does not answer; the caller then keeps what
        the metrics say.
        """
        directory = Path(os.environ.get('REPORTER_HOST_METRICS_DIR', '/etc/pgai/host-metrics'))
        try:
            files = sorted(directory.glob('clickhouse-*.yml'))
        except OSError:
            return {}
        # The scrape file of this node (its static labels), else the only file: on
        # a box with several services another service's size must not be this one's.
        node = re.search(r'node_name="((?:[^"\\]|\\.)*)"', sel)
        node_name = node.group(1) if node else None

        def for_node(path) -> bool:
            try:
                m = re.search(r'node_name:\s*>?-?\s*[\'"]?([^\s\'"]+)', path.read_text())
            except OSError:
                return False
            return bool(m and node_name and m.group(1) == node_name)
        own = [f for f in files if for_node(f)]
        for scrape in own or (files if len(files) == 1 else []):
            try:
                text = scrape.read_text()
                path = re.search(r'metrics_path:\s*[\'"]?/v1/organizations/([0-9a-f-]{36})/postgres/([0-9a-f-]{36})/prometheus', text)
                user = re.search(r'username:\s*[\'"]?([A-Za-z0-9_-]+)', text)
                scheme = re.search(r'scheme:\s*[\'"]?(https?)\b', text)
                host = re.search(r'targets:\s*\n\s*-\s*[\'"]?([A-Za-z0-9.-]+(?::\d+)?)', text)
                if not (path and user and host):
                    continue
                secret = scrape.with_suffix('.secret').read_text().strip()
                base = f"{scheme.group(1) if scheme else 'https'}://{host.group(1)}/v1/organizations/{path.group(1)}"
                auth = (user.group(1), secret)
                reply = requests.get(f"{base}/postgres/{path.group(2)}", auth=auth, timeout=10, allow_redirects=False)
                if reply.status_code != 200:
                    logger.warning(f"A014: ClickHouse Cloud service read failed ({reply.status_code}); sizing uses metrics")
                    continue
                service = reply.json().get('result') or {}
                out: Dict[str, Any] = {
                    "size": service.get('size') if isinstance(service.get('size'), str) else None,
                    "region": service.get('region') if isinstance(service.get('region'), str) else None,
                    "standbys": {'none': 0, 'async': 1, 'sync': 2}.get(service.get('haType')),
                    "size_source": "api",
                }
                if isinstance(service.get('storageSize'), (int, float)):
                    out["storage"] = {"type": "nvme", "size_gb": float(service['storageSize']),
                                      "max_size_gb": None, "iops": None, "throughput_mbps": None}
                # The org plan prices the size; without it the size still counts.
                day = datetime.now(timezone.utc).date()
                try:
                    costs = requests.get(f"{base}/usageCost", auth=auth, timeout=10, allow_redirects=False,
                                         params={'from_date': str(day - timedelta(days=2)), 'to_date': str(day - timedelta(days=1))})
                    if costs.status_code == 200:
                        tiers = [c.get('organizationTier') for c in (costs.json().get('result') or {}).get('costs') or []
                                 if isinstance(c, dict) and isinstance(c.get('organizationTier'), str)]
                        out["org_tier"] = tiers[-1].lower() if tiers else None
                    else:
                        logger.warning(f"A014: ClickHouse Cloud org plan read failed ({costs.status_code})")
                except Exception as e:
                    logger.warning(f"A014: ClickHouse Cloud org plan not read: {type(e).__name__}")
                return out
            except Exception as e:  # never fail the report over the size
                logger.warning(f"A014: ClickHouse Cloud size not read: {type(e).__name__}")
                continue
        return {}

    # H001-O2 persistence: an invalid index listed in readings over days is a leftover; one reading is not.
    H001_LOOKBACK = "35d"
    H001_STEP = "1h"
    H001_COUNTED = 20  # indexes (largest first) whose readings are counted

    def _h001_persistence(self, invalid_indexes: List[Dict[str, Any]], base_filter: str) -> None:
        """Per index: the first and the last monitored reading that listed it in the lookback, and how many
        hourly steps from the first listed it (``listed_hours``) against how many had a database-size reading
        (``reading_hours``, monitoring up): equal means it was in every reading."""
        series = f'pgwatch_pg_invalid_indexes_index_size_bytes{{{base_filter}}}'
        by = "by (schema_name, table_name, index_name)"
        lb, step = self.H001_LOOKBACK, self.H001_STEP
        invalid_indexes.sort(key=lambda i: -float(i.get("index_size_bytes") or 0))
        first = self._h002_index_values(f'min {by} (min_over_time(timestamp({series})[{lb}:{step}]))')
        last = self._h002_index_values(f'max {by} (max_over_time(timestamp({series})[{lb}:{step}]))')
        listed_by_window: Dict[int, Dict[Tuple[str, str, str], float]] = {}
        for n, idx in enumerate(invalid_indexes):
            key = (idx["schema_name"], idx["table_name"], idx["index_name"])
            if key in first and key in last:
                idx["first_seen_epoch"] = first[key]
                idx["first_seen_time"] = self._h002_utc(first[key])
                idx["last_seen_epoch"] = last[key]
                idx["last_seen_time"] = self._h002_utc(last[key])
                if n >= self.H001_COUNTED:  # the counts cost two queries per window; the largest are enough
                    continue
                hours = max(1, int((time.time() - first[key]) // 3600))
                readings = self._h001_steps_since(base_filter, hours)
                # the same window for both counts; the metric runs every 2 h, so a 3 h window at each
                # hourly step sees the reading before it
                if hours not in listed_by_window:
                    listed_by_window[hours] = self._h002_index_values(
                        f'count_over_time((max {by} (max_over_time({series}[3h])))[{hours}h:{step}])')
                listed = listed_by_window[hours]
                if key in listed and readings is not None:
                    idx["listed_hours"] = int(listed[key])
                    idx["reading_hours"] = readings

    def _h001_steps_since(self, base_filter: str, hours: int) -> Optional[int]:
        """Hourly steps in the last ``hours`` with a database-size reading of the database."""
        result = self.query_instant(
            f'count_over_time((max(max_over_time(pgwatch_db_size_size_b{{{base_filter}}}[3h])))'
            f'[{hours}h:{self.H001_STEP}])')
        rows = (result.get('data') or {}).get('result') or [] if result.get('status') == 'success' else []
        try:
            return int(float(rows[0]['value'][1])) if rows else None
        except (KeyError, IndexError, TypeError, ValueError):
            return None

    def _h001_monitoring_start(self, cluster: str, node_name: str, db_name: str) -> Optional[float]:
        """The first database-size reading in the lookback: an index listed from then on predates monitoring."""
        _esc = self._escape_promql_label
        result = self.query_instant(
            f'min(min_over_time(timestamp(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", '
            f'node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}})[{self.H001_LOOKBACK}:{self.H001_STEP}]))')
        rows = (result.get('data') or {}).get('result') or [] if result.get('status') == 'success' else []
        try:
            return float(rows[0]['value'][1]) if rows else None
        except (KeyError, IndexError, TypeError, ValueError):
            return None

    def _h001_constraint_values(self, query: str) -> Dict[Tuple[str, str, str], Tuple[Dict[str, str], float]]:
        """(schema_name, table_name, constraint_name) -> (labels, value) of a pg_not_valid_constraints series."""
        out: Dict[Tuple[str, str, str], Tuple[Dict[str, str], float]] = {}
        result = self.query_instant(query)
        for row in (result.get('data') or {}).get('result') or [] if result.get('status') == 'success' else []:
            m = row.get('metric') or {}
            try:
                out[(m.get('schema_name', ''), m.get('table_name', ''), m.get('constraint_name', ''))] = (
                    m, float(row['value'][1]))
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        return out

    def _h001_not_valid_constraints(self, base_filter: str) -> Optional[Dict[str, Any]]:
        """H001-O4: the database's NOT VALID constraints (system schemas excluded), or None when the box does
        not collect them (no `$total$` series: never read as "none")."""
        rows = self._h001_constraint_values(
            f'last_over_time(pgwatch_pg_not_valid_constraints_not_valid{{{base_filter}}}[3h])')
        total = rows.pop(("$total$", "$total$", "$total$"), None)
        if total is None:
            return None
        copies = self._h001_constraint_values(
            f'last_over_time(pgwatch_pg_not_valid_constraints_is_partition_copy{{{base_filter}}}[3h])')
        constraints = []
        for key, (m, _) in sorted(rows.items()):
            if is_system_schema(key[0]):
                continue
            constraints.append({
                "schema_name": key[0],
                "table_name": key[1],
                "constraint_name": key[2],
                "constraint_type": m.get('constraint_type', ''),
                "constraint_definition": m.get('constraint_definition', ''),
                # a partition's copy of a parent's constraint can read not valid under a validated parent
                "is_partition_copy": key in copies and copies[key][1] == 1,
            })
        return {"total_count": int(total[1]), "constraints": constraints}

    def generate_h001_invalid_indexes_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[
        str, Any]:
        """
        Generate H001 Invalid Indexes report with observation data for decision tree.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing invalid indexes observation data for decision tree analysis
        """
        logger.info("Generating H001 Invalid Indexes report...")
        _esc = self._escape_promql_label

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        # Get database sizes
        db_sizes_query = f'last_over_time(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        db_sizes_result = self.query_instant(db_sizes_query)
        database_sizes = {}

        if db_sizes_result.get('status') == 'success' and db_sizes_result.get('data', {}).get('result'):
            for result in db_sizes_result['data']['result']:
                db_name = result['metric'].get('datname', 'unknown')
                size_bytes = float(result['value'][1])
                database_sizes[db_name] = size_bytes

        invalid_indexes_by_db = {}
        collected = bool(databases)  # every database needs source rows to support an all-clear
        for db_name in databases:
            # Fetch index definitions from the sink for this database (used to aid remediation)
            index_definitions = self.get_index_definitions_from_sink(db_name)

            # Query all invalid indexes metrics and merge by index key
            # Each field is a separate metric in pgwatch prometheus export
            _esc = self._escape_promql_label
            base_filter = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'

            # Query primary metric (index_size_bytes) - this determines which indexes exist
            size_query = f'last_over_time(pgwatch_pg_invalid_indexes_index_size_bytes{{{base_filter}}}[3h])'
            size_result = self.query_instant(size_query)

            # Build index data keyed by (schema_name, table_name, index_name)
            indexes_data: Dict[tuple, Dict[str, Any]] = {}

            db_collected = size_result.get('status') == 'success' and bool(size_result.get('data', {}).get('result'))
            collected = collected and db_collected
            if db_collected:
                for item in size_result['data']['result']:
                    schema_name = item['metric'].get('schema_name', 'unknown')
                    table_name = item['metric'].get('table_name', 'unknown')
                    index_name = item['metric'].get('index_name', 'unknown')
                    if is_system_schema(schema_name):
                        continue  # #345: never recommend dropping system-catalog indexes
                    key = (schema_name, table_name, index_name)

                    indexes_data[key] = {
                        "schema_name": schema_name,
                        "table_name": table_name,
                        "index_name": index_name,
                        "relation_name": item['metric'].get('relation_name', f"{schema_name}.{table_name}"),
                        "index_size_bytes": float(item['value'][1]) if item.get('value') else 0,
                        # The sink, else the metric's own label (pg_get_indexdef on the database)
                        "index_definition": (index_definitions.get(index_name)
                                             or item['metric'].get('index_definition')
                                             or "Definition not available"),
                        "valid_duplicate_name": item['metric'].get('valid_index_name') or None,
                        "valid_duplicate_definition": item['metric'].get('valid_index_definition') or None,
                        "constraint_name": item['metric'].get('constraint_name') or None,
                        # Defaults for boolean/numeric fields (will be updated from separate metrics)
                        "supports_fk": False,
                        "is_pk": False,
                        "is_unique": False,
                        "has_valid_duplicate": False,
                        "table_row_estimate": 0,
                    }

            # Query additional metrics and merge values
            additional_metrics = [
                ('pgwatch_pg_invalid_indexes_supports_fk', 'supports_fk', lambda v: int(float(v)) == 1),
                ('pgwatch_pg_invalid_indexes_is_pk', 'is_pk', lambda v: int(float(v)) == 1),
                ('pgwatch_pg_invalid_indexes_is_unique', 'is_unique', lambda v: int(float(v)) == 1),
                ('pgwatch_pg_invalid_indexes_has_valid_duplicate', 'has_valid_duplicate', lambda v: int(float(v)) == 1),
                ('pgwatch_pg_invalid_indexes_table_row_estimate', 'table_row_estimate', lambda v: int(float(v))),
                # H001-O1 / O2: set only when the box collects them (an older box has no such series)
                ('pgwatch_pg_invalid_indexes_is_ready', 'is_ready', lambda v: int(float(v)) == 1),
                ('pgwatch_pg_invalid_indexes_build_in_progress', 'build_in_progress', lambda v: int(float(v)) == 1),
            ]

            for metric_name, field_name, converter in additional_metrics:
                query = f'last_over_time({metric_name}{{{base_filter}}}[3h])'
                result = self.query_instant(query)
                if result.get('status') == 'success' and result.get('data', {}).get('result'):
                    for item in result['data']['result']:
                        key = (
                            item['metric'].get('schema_name', 'unknown'),
                            item['metric'].get('table_name', 'unknown'),
                            item['metric'].get('index_name', 'unknown'),
                        )
                        if key in indexes_data and item.get('value'):
                            try:
                                indexes_data[key][field_name] = converter(item['value'][1])
                            except (ValueError, TypeError):
                                pass  # Keep default value

            # Convert to list and calculate totals
            invalid_indexes = []
            total_size = 0
            for data in indexes_data.values():
                data["index_size_pretty"] = self.format_bytes(data["index_size_bytes"])
                invalid_indexes.append(data)
                total_size += data["index_size_bytes"]

            # H001-O2: when monitoring first and last listed each index in the lookback
            if invalid_indexes:
                self._h001_persistence(invalid_indexes, base_filter)
            # H001-O4: constraints added NOT VALID and never validated (None: not collected)
            not_valid = self._h001_not_valid_constraints(base_filter)

            # Skip databases with no invalid indexes and no unvalidated constraint
            if not invalid_indexes and not (not_valid or {}).get("constraints"):
                continue

            db_size_bytes = database_sizes.get(db_name, 0)
            entry = {
                "invalid_indexes": invalid_indexes,
                "total_count": len(invalid_indexes),
                "total_size_bytes": total_size,
                "total_size_pretty": self.format_bytes(total_size),
                "database_size_bytes": db_size_bytes,
                "database_size_pretty": self.format_bytes(db_size_bytes)
            }
            if not_valid is not None:
                entry["not_valid_constraints"] = not_valid
            start = self._h001_monitoring_start(cluster, node_name, db_name)
            if start is not None:
                entry["monitoring_start_epoch"] = start
                entry["monitoring_start_time"] = self._h002_utc(start)
            invalid_indexes_by_db[db_name] = entry

        return self.format_report_data(
            "H001",
            invalid_indexes_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
            collected=collected,
        )

    # H002 window: 0 scans in every monitored reading over the lookback (protocols
    # checkup-acceptance-criteria/H002: H002-O2; checklist Q1, "a monitored delta over
    # stated UTC bounds"). The unused_indexes metric lists only indexes with idx_scan = 0,
    # and idx_scan only grows, so an index in every reading had no scans in between.
    H002_LOOKBACK = "35d"
    H002_STEP = "1h"
    H002_COLLECTION_INTERVAL = 7200  # unused_indexes cadence in mon/metrics.yml

    @staticmethod
    def _h002_utc(epoch: float) -> str:
        return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _h002_index_values(self, query: str) -> Dict[Tuple[str, str, str], float]:
        """(schema_name, table_name, index_name) -> value of an unused_indexes series."""
        out: Dict[Tuple[str, str, str], float] = {}
        result = self.query_instant(query)
        for row in (result.get('data') or {}).get('result') or [] if result.get('status') == 'success' else []:
            m = row.get('metric') or {}
            try:
                out[(m.get('schema_name', 'unknown'), m.get('table_name', 'unknown'),
                     m.get('index_name', 'unknown'))] = float(row['value'][1])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        return out

    def _h002_index_resets(self, selector: str) -> Dict[Tuple[str, str, str], float]:
        """Latest per-(schema, table, index) PG19 reset epochs, querying candidates first.

        The all-index fallback is top-100 by scan count, so it can omit unused
        candidates. The requested stat_user_indexes name supports external sinks.
        """
        out: Dict[Tuple[str, str, str], float] = {}
        for metric in ("pgwatch_unused_indexes_stats_reset",
                       "pgwatch_pg_stat_all_indexes_stats_reset",
                       "pgwatch_stat_user_indexes_stats_reset"):
            result = self.query_instant(f'last_over_time({metric}{{{selector}}}[3h])')
            if result.get("status") != "success":
                continue
            metric_resets: Dict[Tuple[str, str, str], float] = {}
            for row in (result.get("data") or {}).get("result") or []:
                labels = row.get("metric") or {}
                key = (labels.get("schemaname", labels.get("schema_name")),
                       labels.get("relname", labels.get("table_name")),
                       labels.get("indexrelname", labels.get("index_name")))
                try:
                    epoch = float(row["value"][1])
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
                # NULL/zero means never reset; the aggregate tail is not an index.
                if all(key) and "$other$" not in key and math.isfinite(epoch) and epoch > 0:
                    metric_resets[key] = max(metric_resets.get(key, 0), epoch)
            for key, epoch in metric_resets.items():
                # The all-index metric can observe a second reset before the
                # slower candidate metric; never discard a newer known reset.
                out[key] = max(out.get(key, 0), epoch)
        return out

    def _h002_scan_window(self, first_zero: Dict[Tuple[str, str, str], float],
                          stats_reset_epoch: Optional[float], postmaster_startup_epoch: Optional[float]
                          ) -> Optional[Dict[str, Any]]:
        """The window the zero scans cover: the first reading of the list in the lookback to now.
        Hours without a reading are not counted: the counter only grows, so with no restart and no
        reset inside the window the zero covers them."""
        if not first_zero:
            return None
        start, end = min(first_zero.values()), time.time()
        return {
            "start_epoch": start,
            "start_time": self._h002_utc(start),
            "end_epoch": end,
            "end_time": self._h002_utc(end),
            "days": round((end - start) / 86400, 1),
            "lookback": self.H002_LOOKBACK,
            "reading_step": self.H002_STEP,
            "restart_in_window": None if postmaster_startup_epoch is None else postmaster_startup_epoch > start,
            "reset_in_window": None if stats_reset_epoch is None else stats_reset_epoch > start,
        }

    def _h002_table_writes(self, cluster: str, node_name: str, db_name: str,
                           unused_indexes: List[Dict[str, Any]], window: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Updates, HOT updates and inserts over the window on each table holding a candidate (H002-O5)."""
        _esc = self._escape_promql_label
        span = f'{max(1, int((window["end_epoch"] - window["start_epoch"]) // 3600))}h'
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'

        def per_table(column: str) -> Dict[Tuple[str, str], float]:
            result = self.query_instant(f'increase(pgwatch_table_stats_{column}{{{sel}}}[{span}])')
            out: Dict[Tuple[str, str], float] = {}
            for row in (result.get('data') or {}).get('result') or [] if result.get('status') == 'success' else []:
                m = row.get('metric') or {}
                try:
                    # table_stats labels are quote_ident()ed; the unused_indexes ones are raw
                    out[(self._f001_unquote(m.get('schema', '')),
                         self._f001_unquote(m.get('table_name', '')))] = float(row['value'][1])
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
            return out

        upd, hot, ins = per_table("n_tup_upd"), per_table("n_tup_hot_upd"), per_table("n_tup_ins")
        tables = sorted({(i["schema_name"], i["table_name"]) for i in unused_indexes})
        out = []
        for key in tables:
            if key not in upd and key not in ins:
                continue
            n_upd, n_hot = upd.get(key), hot.get(key)
            out.append({
                "schema_name": key[0],
                "table_name": key[1],
                "n_tup_upd": None if n_upd is None else int(round(n_upd)),
                "n_tup_hot_upd": None if n_hot is None else int(round(n_hot)),
                "n_tup_ins": None if key not in ins else int(round(ins[key])),
                "hot_share_pct": round(100.0 * n_hot / n_upd, 1) if n_upd and n_hot is not None else None,
                "window": span,
            })
        return out

    def generate_h002_unused_indexes_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate H002 Unused Indexes report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing unused indexes information
        """
        _esc = self._escape_promql_label
        logger.info("Generating H002 Unused Indexes report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        # Get database sizes
        db_sizes_query = f'last_over_time(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        db_sizes_result = self.query_instant(db_sizes_query)
        database_sizes = {}

        if db_sizes_result.get('status') == 'success' and db_sizes_result.get('data', {}).get('result'):
            for result in db_sizes_result['data']['result']:
                db_name = result['metric'].get('datname', 'unknown')
                size_bytes = float(result['value'][1])
                database_sizes[db_name] = size_bytes

        # Query postmaster uptime to get startup time
        postmaster_uptime_query = f'last_over_time(pgwatch_db_stats_postmaster_uptime_s{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        postmaster_uptime_result = self.query_instant(postmaster_uptime_query)

        postmaster_startup_time = None
        postmaster_startup_epoch = None
        if postmaster_uptime_result.get('status') == 'success' and postmaster_uptime_result.get('data', {}).get('result'):
            uptime_seconds = float(postmaster_uptime_result['data']['result'][0]['value'][1]) if postmaster_uptime_result['data']['result'] else None
            if uptime_seconds:
                # time.time(): the same clock as the H002 scan window's end
                postmaster_startup_epoch = time.time() - uptime_seconds
                postmaster_startup_time = datetime.fromtimestamp(postmaster_startup_epoch).isoformat()

        unused_indexes_by_db = {}
        collected = bool(databases)  # every database needs source rows to support an all-clear
        lookback_start = time.time() - int(self.H002_LOOKBACK.rstrip("d")) * 86400
        for db_name in databases:
            # Get index definitions from Postgres sink database for this specific database
            index_definitions = self.get_index_definitions_from_sink(db_name)
            # Query stats_reset timestamp for this database
            stats_reset_result = {}
            # pgwatch labels this metric database_name; older sinks used datname.
            for db_label in ("datname", "database_name"):
                stats_reset_query = f'last_over_time(pgwatch_stats_reset_stats_reset_epoch{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", {db_label}="{_esc(db_name)}"}}[3h])'
                stats_reset_result = self.query_instant(stats_reset_query)
                if stats_reset_result.get('status') == 'success' and stats_reset_result.get('data', {}).get('result'):
                    break

            stats_reset_epoch = None
            days_since_reset = None
            stats_reset_time = None

            if stats_reset_result.get('status') == 'success' and stats_reset_result.get('data', {}).get('result'):
                stats_reset_epoch = float(stats_reset_result['data']['result'][0]['value'][1]) if stats_reset_result['data']['result'] else None
                if stats_reset_epoch:
                    stats_reset_time = datetime.fromtimestamp(stats_reset_epoch).isoformat()
                    days_since_reset = (datetime.now() - datetime.fromtimestamp(stats_reset_epoch)).days

            # Query unused indexes for each database using last_over_time to get most recent value
            unused_indexes_query = f'last_over_time(pgwatch_unused_indexes_index_size_bytes{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])'
            unused_result = self.query_instant(unused_indexes_query)
            db_sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'
            # supports_fk and idx_is_btree are value series of the metric, not labels.
            supports_fk = self._h002_index_values(f'last_over_time(pgwatch_unused_indexes_supports_fk{{{db_sel}}}[3h])')
            is_btree = self._h002_index_values(f'last_over_time(pgwatch_unused_indexes_idx_is_btree{{{db_sel}}}[3h])')
            first_zero = self._h002_index_values(
                f'min_over_time(timestamp(pgwatch_unused_indexes_idx_scan{{{db_sel}}})[{self.H002_LOOKBACK}:{self.H002_STEP}])')

            index_resets = self._h002_index_resets(db_sel)

            unused_indexes = []
            db_collected = unused_result.get('status') == 'success' and bool(unused_result.get('data', {}).get('result'))
            collected = collected and db_collected
            if db_collected:
                for item in unused_result['data']['result']:
                    schema_name = item['metric'].get('schema_name', 'unknown')
                    table_name = item['metric'].get('table_name', 'unknown')
                    index_name = item['metric'].get('index_name', 'unknown')
                    reason = item['metric'].get('reason', 'Unknown')
                    if is_system_schema(schema_name):
                        continue  # #345: never recommend dropping system-catalog indexes

                    key = (schema_name, table_name, index_name)
                    reset = index_resets.get(key)
                    # Include a reset just before the first reading at the lookback edge.
                    reset_bound = lookback_start
                    if key in first_zero:
                        reset_bound = min(reset_bound, first_zero[key] - self.H002_COLLECTION_INTERVAL)
                    if reset is not None and reset > reset_bound:
                        # A zero counter after a reset in the lookback is not evidence of
                        # disuse. An index in use is listed only after its reset, and PG19
                        # sets the database reset to the same time, so neither bounds it.
                        # Do not turn excluded candidates into an all-clear.
                        collected = False
                        first_zero.pop(key, None)
                        continue

                    # Get the index size from the metric value
                    index_size_bytes = float(item['value'][1]) if item.get('value') else 0

                    # Query other related metrics for this index
                    idx_scan_query = f'last_over_time(pgwatch_unused_indexes_idx_scan{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}", schema_name="{_esc(schema_name)}", table_name="{_esc(table_name)}", index_name="{_esc(index_name)}"}}[3h])'
                    idx_scan_result = self.query_instant(idx_scan_query)
                    idx_scan = float(idx_scan_result['data']['result'][0]['value'][1]) if idx_scan_result.get('data',
                                                                                                              {}).get(
                        'result') else 0

                    # Index definition: the sink, else the metric's own label
                    index_definition = (index_definitions.get(index_name) or item['metric'].get('index_definition')
                                        or "Definition not available")
                    fk_value, btree_value = supports_fk.get(key), is_btree.get(key)

                    index_data = {
                        "schema_name": schema_name,
                        "table_name": table_name,
                        "index_name": index_name,
                        "index_definition": index_definition,
                        "reason": reason,
                        "idx_scan": idx_scan,
                        "index_size_bytes": index_size_bytes,
                        # None: the series did not cover the index (unknown, never "no foreign key")
                        "idx_is_btree": None if btree_value is None else btree_value > 0,
                        "supports_fk": None if fk_value is None else fk_value > 0,
                    }
                    if key in first_zero:
                        index_data["zero_scans_since_epoch"] = first_zero[key]
                        index_data["zero_scans_since_time"] = self._h002_utc(first_zero[key])

                    index_data['index_size_pretty'] = self.format_bytes(index_data['index_size_bytes'])

                    unused_indexes.append(index_data)

            # Sort by index size descending
            unused_indexes.sort(key=lambda x: x['index_size_bytes'], reverse=True)

            # Skip databases with no unused indexes
            if not unused_indexes:
                continue

            total_unused_size = sum(idx['index_size_bytes'] for idx in unused_indexes)

            db_size_bytes = database_sizes.get(db_name, 0)
            unused_indexes_by_db[db_name] = {
                "unused_indexes": unused_indexes,
                "total_count": len(unused_indexes),
                "total_size_bytes": total_unused_size,
                "total_size_pretty": self.format_bytes(total_unused_size),
                "database_size_bytes": db_size_bytes,
                "database_size_pretty": self.format_bytes(db_size_bytes),
                "stats_reset": {
                    "stats_reset_epoch": stats_reset_epoch,
                    "stats_reset_time": stats_reset_time,
                    "days_since_reset": days_since_reset,
                    "postmaster_startup_epoch": postmaster_startup_epoch,
                    "postmaster_startup_time": postmaster_startup_time
                }
            }
            window = self._h002_scan_window(first_zero, stats_reset_epoch, postmaster_startup_epoch)
            if window:
                unused_indexes_by_db[db_name]["scan_window"] = window
                unused_indexes_by_db[db_name]["table_writes"] = self._h002_table_writes(
                    cluster, node_name, db_name, unused_indexes, window)

        return self.format_report_data(
            "H002",
            unused_indexes_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
            collected=collected,
        )

    # H004 readings: the scan counter of each candidate at its first monitored reading in the
    # lookback and at the latest one (protocols checkup-acceptance-criteria/H004: H004-O2,
    # "scan counters at two dated readings and how many rose"), the same lookback as H002.
    H004_LOOKBACK = "35d"
    H004_STEP = "1h"

    @staticmethod
    def _h004_series_labels(metric: Dict[str, str]) -> Tuple[Tuple[str, str], ...]:
        """A series' labels without the metric name: the same row's other columns carry the same."""
        return tuple(sorted((k, v) for k, v in metric.items() if k != '__name__'))

    def _h004_latest_series(self, result: Dict[str, Any], stamps_query: str) -> List[Dict[str, Any]]:
        """One series per (schema, table, index): the one with the latest sample (#483).

        redundant_to_json holds the covering index's size, so a candidate gets a new series
        each time that index grows, and the lookback can hold two. stamps_query gives each
        series' latest sample time; without it, the first series of each index is kept."""
        rows = ((result.get('data') or {}).get('result') or []) if result.get('status') == 'success' else []
        stamped = self.query_instant(stamps_query)
        stamps: Dict[Tuple[Tuple[str, str], ...], float] = {}
        for row in ((stamped.get('data') or {}).get('result') or []) if stamped.get('status') == 'success' else []:
            try:
                stamps[self._h004_series_labels(row.get('metric') or {})] = float(row['value'][1])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        chosen: Dict[Tuple[str, str, str], Tuple[float, Dict[str, Any]]] = {}
        for row in rows:
            m = row.get('metric') or {}
            key = (m.get('schema_name', 'unknown'), m.get('table_name', 'unknown'), m.get('index_name', 'unknown'))
            stamp = stamps.get(self._h004_series_labels(m), float('-inf'))
            if key not in chosen or stamp > chosen[key][0]:
                chosen[key] = (stamp, row)
        return [row for _, row in chosen.values()]

    @staticmethod
    def _h004_qualified(name: str, schema: str) -> str:
        """The schema-qualified index name, with pgwatch's quote_ident() removed: the redundant_indexes labels are
        formatted (no schema for public, quoted when needed), the unused_indexes ones are raw."""
        parts = PostgresReportGenerator._h004_name_parts(name, schema)
        return ".".join(parts) if parts else ""

    @staticmethod
    def _h004_name_parts(name: str, schema: str) -> Tuple[str, ...]:
        """(schema, index) from a formatted redundant_indexes label; () when there is no name."""
        unquote = PostgresReportGenerator._f001_unquote
        parts = [unquote(p) for p in re.findall(r'"(?:[^"]|"")*"|[^.]+', name or "")]
        if len(parts) >= 2:
            return (parts[-2], parts[-1])
        return (schema, parts[0]) if parts else ()

    def _h004_redundant_to(self, labels: Dict[str, str], schema_name: str, reason: str,
                           index_definitions: Dict[str, str]) -> List[Dict[str, Any]]:
        """The indexes that cover a candidate, with definition and size: from the metric's
        redundant_to_json label (pg_get_indexdef and pg_relation_size of each), else the names
        in its reason label."""
        out: List[Dict[str, Any]] = []
        try:
            parsed = json.loads(labels.get("redundant_to_json") or "[]")
        except (TypeError, ValueError):
            parsed = []
        for entry in parsed if isinstance(parsed, list) else []:
            if not isinstance(entry, dict) or not entry.get("index_name"):
                continue
            name = str(entry["index_name"])
            size = entry.get("index_size_bytes")
            size = float(size) if isinstance(size, (int, float)) else 0
            out.append({
                "index_name": name,
                "index_definition": (index_definitions.get(name) or entry.get("index_definition")
                                     or "Definition not available"),
                "index_size_bytes": size,
                "index_size_pretty": self.format_bytes(size) if size else "N/A",
            })
        if out:
            return sorted(out, key=lambda e: e["index_name"])
        return [{"index_name": n, "index_definition": index_definitions.get(n, "Definition not available"),
                 "index_size_bytes": 0, "index_size_pretty": "N/A"}
                for n in [r.strip() for r in reason.split(',') if r.strip()]]

    def _h004_counter_resets(self, cluster: str, node_name: str, db_name: str
                             ) -> Tuple[Optional[float], Optional[float]]:
        """(server start, last statistics reset) as epochs, or None: a restart or a reset between the
        two readings restarts the scan counters, so "rose" would compare two counters."""
        _esc = self._escape_promql_label
        start = None
        uptime = self.query_instant(
            f'last_over_time(pgwatch_db_stats_postmaster_uptime_s{{cluster="{_esc(cluster)}", '
            f'node_name="{_esc(node_name)}"}}[3h])')
        rows = (uptime.get('data') or {}).get('result') or [] if uptime.get('status') == 'success' else []
        if rows:
            try:
                start = time.time() - float(rows[0]['value'][1])
            except (KeyError, IndexError, TypeError, ValueError):
                start = None
        reset = None
        for db_label in ("datname", "database_name"):  # pgwatch labels it database_name
            result = self.query_instant(
                f'last_over_time(pgwatch_stats_reset_stats_reset_epoch{{cluster="{_esc(cluster)}", '
                f'node_name="{_esc(node_name)}", {db_label}="{_esc(db_name)}"}}[3h])')
            rows = (result.get('data') or {}).get('result') or [] if result.get('status') == 'success' else []
            if rows:
                try:
                    reset = float(rows[0]['value'][1]) or None
                except (KeyError, IndexError, TypeError, ValueError):
                    reset = None
                break
        return start, reset

    def generate_h004_redundant_indexes_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[
        str, Any]:
        """
        Generate H004 Redundant Indexes report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing redundant indexes information
        """
        _esc = self._escape_promql_label
        logger.info("Generating H004 Redundant Indexes report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        # Match database sizes by the database name, never the monitoring source name.
        db_sizes_query = f'last_over_time(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        db_sizes_result = self.query_instant(db_sizes_query)
        database_sizes = {}

        if db_sizes_result.get('status') == 'success' and db_sizes_result.get('data', {}).get('result'):
            for result in db_sizes_result['data']['result']:
                db_name = result['metric'].get('datname', 'unknown')
                size_bytes = float(result['value'][1])
                database_sizes[db_name] = size_bytes

        redundant_indexes_by_db = {}
        collected = bool(databases)  # every database needs source rows to support an all-clear
        for db_name in databases:
            # Fetch index definitions from the sink for this database (used to aid remediation)
            index_definitions = self.get_index_definitions_from_sink(db_name)
            # Query redundant indexes for each database using last_over_time to get most recent value
            redundant_indexes_query = f'last_over_time(pgwatch_redundant_indexes_index_size_bytes{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", real_dbname="{_esc(db_name)}"}}[3h])'
            sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", real_dbname="{_esc(db_name)}"'
            candidates = self._h004_latest_series(
                self.query_instant(redundant_indexes_query),
                f'tlast_over_time(pgwatch_redundant_indexes_index_size_bytes{{{sel}}}[3h])')
            # H004-O2: each candidate's first reading in the lookback (time, counter) and its latest.
            # One value per candidate across its series: redundant_to_json is a label holding the
            # covering index's size, so a candidate gets a new series each time that index grows.
            by_index = "by (schema_name, table_name, index_name)"
            first_time = self._h002_index_values(
                f'min {by_index} (min_over_time(timestamp(pgwatch_redundant_indexes_index_usage{{{sel}}})[{self.H004_LOOKBACK}:{self.H004_STEP}]))')
            first_usage = self._h002_index_values(
                f'min {by_index} (min_over_time(pgwatch_redundant_indexes_index_usage{{{sel}}}[{self.H004_LOOKBACK}]))')
            last_time = self._h002_index_values(
                f'max {by_index} (max_over_time(timestamp(pgwatch_redundant_indexes_index_usage{{{sel}}})[6h:{self.H004_STEP}]))')

            redundant_indexes = []
            total_size = 0
            real_db = db_name

            collected = collected and bool(candidates)
            if candidates:
                for item in candidates:
                    schema_name = item['metric'].get('schema_name', 'unknown')
                    table_name = item['metric'].get('table_name', 'unknown')
                    index_name = item['metric'].get('index_name', 'unknown')
                    relation_name = item['metric'].get('relation_name', f"{schema_name}.{table_name}")
                    access_method = item['metric'].get('access_method', 'unknown')
                    reason = item['metric'].get('reason', 'Unknown')
                    # The database's own name (pgwatch's real_dbname); dbname is the source's name.
                    real_db = item['metric'].get('real_dbname') or real_db
                    if is_system_schema(schema_name):
                        continue  # #345: never recommend dropping system-catalog indexes

                    # Get the index size from the metric value
                    index_size_bytes = float(item['value'][1]) if item.get('value') else 0

                    # The same row's other columns: the candidate's series by all its labels (#483),
                    # else by the index alone (a store that labels the columns differently).
                    _idx_filter = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", real_dbname="{_esc(db_name)}", schema_name="{_esc(schema_name)}", table_name="{_esc(table_name)}", index_name="{_esc(index_name)}"'
                    _series_filter = ", ".join(f'{k}="{_esc(v)}"' for k, v in self._h004_series_labels(
                        dict({"cluster": cluster, "node_name": node_name, "real_dbname": db_name}, **item['metric'])))

                    def _column(name: str) -> Optional[float]:
                        for flt in (_series_filter, _idx_filter):
                            res = self.query_instant(f'last_over_time(pgwatch_redundant_indexes_{name}{{{flt}}}[3h])')
                            rows = (res.get('data') or {}).get('result') or []
                            if rows:
                                return float(rows[0]['value'][1])
                        return None

                    table_size_bytes = _column('table_size_bytes') or 0
                    index_usage = _column('index_usage') or 0
                    supports_fk = bool(int(_column('supports_fk') or 0))

                    # The covering indexes, with definitions and sizes, from the metric's own labels.
                    redundant_to = self._h004_redundant_to(item['metric'], schema_name, reason, index_definitions)

                    redundant_index = {
                        "schema_name": schema_name,
                        "table_name": table_name,
                        "index_name": index_name,
                        "relation_name": relation_name,
                        "access_method": access_method,
                        "reason": reason,
                        "index_size_bytes": index_size_bytes,
                        "table_size_bytes": table_size_bytes,
                        "index_usage": index_usage,
                        "supports_fk": supports_fk,
                        # Index definition: the sink, else the metric's own label
                        "index_definition": (index_definitions.get(index_name)
                                             or item['metric'].get('index_definition')
                                             or "Definition not available"),
                        "index_size_pretty": self.format_bytes(index_size_bytes),
                        "table_size_pretty": self.format_bytes(table_size_bytes),
                        "redundant_to": redundant_to
                    }
                    key = (schema_name, table_name, index_name)
                    if key in first_time and key in first_usage:
                        redundant_index["index_usage_first"] = first_usage[key]
                        redundant_index["index_usage_first_epoch"] = first_time[key]
                        redundant_index["index_usage_first_time"] = self._h002_utc(first_time[key])
                    if key in last_time:
                        redundant_index["index_usage_last_epoch"] = last_time[key]
                        redundant_index["index_usage_last_time"] = self._h002_utc(last_time[key])

                    redundant_indexes.append(redundant_index)
                    total_size += index_size_bytes

            # Sort by index size descending
            redundant_indexes.sort(key=lambda x: x['index_size_bytes'], reverse=True)

            # Skip databases with no redundant indexes
            if not redundant_indexes:
                continue

            # H004-O3 / C4: candidates and covering indexes also on the unused-index list (H002).
            unused_result = self.query_instant(
                f'last_over_time(pgwatch_unused_indexes_index_size_bytes{{cluster="{_esc(cluster)}", '
                f'node_name="{_esc(node_name)}", datname="{_esc(real_db)}"}}[3h])')
            unused = None
            if unused_result.get('status') == 'success':
                unused = {self._h004_qualified(r['metric'].get('index_name', ''), r['metric'].get('schema_name', ''))
                          for r in (unused_result.get('data') or {}).get('result') or []}
            if unused is not None:
                for idx in redundant_indexes:
                    idx["also_unused"] = self._h004_qualified(idx["index_name"], idx["schema_name"]) in unused
                    for cover in idx["redundant_to"]:
                        cover["also_unused"] = self._h004_qualified(cover["index_name"], idx["schema_name"]) in unused

            db_size_bytes = database_sizes.get(real_db, 0)
            entry = {
                "redundant_indexes": redundant_indexes,
                "total_count": len(redundant_indexes),
                "total_size_bytes": total_size,
                "total_size_pretty": self.format_bytes(total_size),
                "database_size_bytes": db_size_bytes,
                "database_size_pretty": self.format_bytes(db_size_bytes)
            }
            firsts = [i["index_usage_first_epoch"] for i in redundant_indexes if "index_usage_first_epoch" in i]
            lasts = [i["index_usage_last_epoch"] for i in redundant_indexes if "index_usage_last_epoch" in i]
            if firsts and lasts:
                start, end = min(firsts), max(lasts)
                server_start, reset = self._h004_counter_resets(cluster, node_name, real_db)
                entry["usage_readings"] = {
                    "start_epoch": start, "start_time": self._h002_utc(start),
                    "end_epoch": end, "end_time": self._h002_utc(end),
                    "lookback": self.H004_LOOKBACK, "reading_step": self.H004_STEP,
                    "restart_in_window": None if server_start is None else start < server_start < end,
                    "reset_in_window": None if reset is None else start < reset < end,
                }
            # Keyed by the database's own name, as H002 (one source per database).
            redundant_indexes_by_db[real_db] = entry

        return self.format_report_data(
            "H004",
            redundant_indexes_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
            collected=collected,
        )

    def generate_d004_pgstat_settings_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[
        str, Any]:
        """
        Generate D004 pgstatstatements and pgstatkcache Settings report, plus the node's
        `observability` facts and the calls window (see _d004_report).

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing pg_stat_statements and pg_stat_kcache settings information
        """
        _esc = self._escape_promql_label
        logger.info("Generating D004 pgstatstatements and pgstatkcache Settings report...")

        # Define relevant pg_stat_statements and pg_stat_kcache settings
        pgstat_settings = [
            'pg_stat_statements.max',
            'pg_stat_statements.track',
            'pg_stat_statements.track_utility',
            'pg_stat_statements.save',
            'pg_stat_statements.track_planning',
            'shared_preload_libraries',
            'track_activities',
            'track_counts',
            'track_functions',
            'track_io_timing',
            'track_wal_io_timing'
        ]

        # Query all PostgreSQL settings for pg_stat_statements and related using last_over_time
        settings_query = f'last_over_time(pgwatch_settings_configured{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        result = self.query_instant(settings_query)

        pgstat_data = {}
        if result.get('status') == 'success' and result.get('data', {}).get('result'):
            for item in result['data']['result']:
                setting_name = item['metric'].get('setting_name', '')

                # Skip if no setting name
                if not setting_name:
                    continue

                # Filter for pg_stat_statements and related settings
                if setting_name in pgstat_settings:
                    setting_value = item['metric'].get('setting_value', '')
                    category = item['metric'].get('category', 'Statistics')
                    unit = item['metric'].get('unit', '')
                    context = item['metric'].get('context', '')
                    vartype = item['metric'].get('vartype', '')

                    pgstat_data[setting_name] = {
                        "setting": setting_value,
                        "unit": unit,
                        "category": category,
                        "context": context,
                        "vartype": vartype,
                        "pretty_value": self.format_setting_value(setting_name, setting_value, unit)
                    }
        else:
            logger.warning(f"D004 - No settings data returned for cluster={cluster}, node_name={node_name}")

        # Check if pg_stat_kcache extension is available and working by querying its metrics
        kcache_status = self._check_pg_stat_kcache_status(cluster, node_name)

        # Check if pg_stat_statements is available and working by querying its metrics
        pgss_status = self._check_pg_stat_statements_status(cluster, node_name)

        return self._d004_report(cluster, node_name, pgstat_data, pgss_status, kcache_status,
                                 self._get_postgres_version_info(cluster, node_name))

    def _d004_report(self, cluster: str, node_name: str, settings: Dict[str, Any], pgss_status: Dict[str, Any],
                     kcache_status: Dict[str, Any], postgres_version: Optional[Dict[str, str]]) -> Dict[str, Any]:
        """The D004 file: the monitoring part as before, plus what an extension decision needs
        (reporter/d004.py) under `observability`: read from the node as for A005, and the rise of
        the monitored statements' calls over the last D004_WINDOW_DAYS (while the hourly readings give
        no window, as in a box's first one to two hours: its last D004_YOUNG_BOX_HOURS at one
        minute). A fact that cannot be read is left out with its reason,
        never written as none."""
        facts: Dict[str, Any] = {}
        conn_str = None
        try:
            conn_str, password_url = self._node_source(cluster, node_name)
            if conn_str is None:
                facts["node_error"] = "no connection for this node in the sources file"
            else:
                facts.update(d004_facts.catalog_facts(
                    conn_str, **({"opener": a005_facts.make_opener(password_url)} if password_url else {})))
        except Exception as err:  # the node: recorded in the file, the run and the other reports go on
            facts["node_error"] = a005_facts.error_text(err, a005_facts._secrets(conn_str) if conn_str else None)
            logger.warning(f"D004: node {node_name} not read: {facts['node_error']}")
        statements = facts.get("statements")
        cap = (facts.get("settings") or {}).get("pg_stat_statements.max", {}).get("setting")
        if statements and statements.get("dealloc") and str(cap or "").isdigit():
            # A round runs when the entries reach the maximum (entry_dealloc): what it removes there (D004-O3).
            statements["per_round_at_max"] = d004_facts.per_round(int(cap))
        try:
            _esc = self._escape_promql_label
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=self.D004_WINDOW_DAYS)
            query = f'pgwatch_pg_stat_statements_calls{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}'
            windows = d004_facts.monitored_calls_window(self.query_range(query, start, end, step="1h"),
                                                        d001_facts.counter_window)
            # No hourly window: a young box (the first file is written right after a deploy), or
            # the query failed (query_range answers [] then too).
            if not windows:
                recent = end - timedelta(hours=self.D004_YOUNG_BOX_HOURS)
                windows = d004_facts.monitored_calls_window(self.query_range(query, recent, end, step="1m"),
                                                            d001_facts.counter_window)
        except Exception as err:  # monitoring: recorded, the file and the other reports go on
            windows = None
            facts["monitored_calls_window_error"] = a005_facts.error_text(err)
        if windows:
            facts["monitored_calls_window"] = windows
        elif "monitored_calls_window_error" not in facts:
            # query_range returns [] on a failed query too: never read this as "not collecting".
            facts["monitored_calls_window_error"] = ("monitoring returned fewer than two readings of the statement "
                                                     "calls, or the query failed")
        node_result: Dict[str, Any] = {
            "data": {
                "settings": settings,
                "pg_stat_statements_status": pgss_status,
                "pg_stat_kcache_status": kcache_status,
            },
            "observability": facts,
        }
        if postgres_version:
            node_result["postgres_version"] = postgres_version
        return self.format_report_data("D004", {node_name: node_result}, node_name)

    def _check_pg_stat_kcache_status(self, cluster: str, node_name: str) -> Dict[str, Any]:
        """
        Check if pg_stat_kcache extension is working by querying its metrics.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing pg_stat_kcache status information
        """
        _esc = self._escape_promql_label
        kcache_queries = {
            'exec_user_time': f'last_over_time(pgwatch_pg_stat_kcache_exec_user_time{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])',
            'exec_system_time': f'last_over_time(pgwatch_pg_stat_kcache_exec_system_time{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])',
            'exec_total_time': f'last_over_time(pgwatch_pg_stat_kcache_exec_total_time{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        }

        kcache_status = {
            "extension_available": False,
            "metrics_count": 0,
            "total_exec_time": 0,
            "total_user_time": 0,
            "total_system_time": 0,
            "sample_queries": []
        }

        for metric_name, query in kcache_queries.items():
            result = self.query_instant(query)
            if result.get('status') == 'success' and result.get('data', {}).get('result'):
                kcache_status["extension_available"] = True
                results = result['data']['result']

                for item in results[:5]:  # Get sample of top 5 queries
                    queryid = item['metric'].get('queryid', 'unknown')
                    user = item['metric'].get('tag_user', 'unknown')
                    value = float(item['value'][1]) if item.get('value') else 0

                    # Add to totals
                    if metric_name == 'exec_total_time':
                        kcache_status["total_exec_time"] += value
                        kcache_status["metrics_count"] = len(results)

                        # Store sample query info
                        if len(kcache_status["sample_queries"]) < 5:
                            kcache_status["sample_queries"].append({
                                "queryid": queryid,
                                "user": user,
                                "exec_total_time": value
                            })
                    elif metric_name == 'exec_user_time':
                        kcache_status["total_user_time"] += value
                    elif metric_name == 'exec_system_time':
                        kcache_status["total_system_time"] += value

        return kcache_status

    def _check_pg_stat_statements_status(self, cluster: str, node_name: str) -> Dict[str, Any]:
        """
        Check if pg_stat_statements extension is working by querying its metrics.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing pg_stat_statements status information
        """
        _esc = self._escape_promql_label
        pgss_query = f'last_over_time(pgwatch_pg_stat_statements_calls{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        result = self.query_instant(pgss_query)

        pgss_status = {
            "extension_available": False,
            "metrics_count": 0,
            "total_calls": 0,
            "sample_queries": []
        }

        if result.get('status') == 'success' and result.get('data', {}).get('result'):
            pgss_status["extension_available"] = True
            results = result['data']['result']
            pgss_status["metrics_count"] = len(results)

            # Every monitored statement counts in the total; five of them are the sample.
            pgss_status["total_calls"] = sum(float(i['value'][1]) for i in results if i.get('value'))
            for item in results[:5]:  # Get sample of top 5 queries
                queryid = item['metric'].get('queryid', 'unknown')
                user = item['metric'].get('tag_user', 'unknown')
                datname = item['metric'].get('datname', 'unknown')
                calls = float(item['value'][1]) if item.get('value') else 0

                # Store sample query info
                if len(pgss_status["sample_queries"]) < 5:
                    pgss_status["sample_queries"].append({
                        "queryid": queryid,
                        "user": user,
                        "database": datname,
                        "calls": calls
                    })

        return pgss_status

    def generate_f001_autovacuum_settings_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[
        str, Any]:
        """
        Generate F001 Autovacuum: Current Settings report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing autovacuum settings information
        """
        _esc = self._escape_promql_label
        logger.info("Generating F001 Autovacuum: Current Settings report...")

        # Define autovacuum related settings
        autovacuum_settings = [
            'autovacuum',
            'autovacuum_analyze_scale_factor',
            'autovacuum_analyze_threshold',
            'autovacuum_freeze_max_age',
            'autovacuum_max_workers',
            'autovacuum_multixact_freeze_max_age',
            'autovacuum_naptime',
            'autovacuum_vacuum_cost_delay',
            'autovacuum_vacuum_cost_limit',
            'autovacuum_vacuum_insert_scale_factor',
            'autovacuum_vacuum_scale_factor',
            'autovacuum_vacuum_threshold',
            'autovacuum_work_mem',
            'autovacuum_vacuum_insert_threshold',
            'autovacuum_vacuum_max_threshold',
            'autovacuum_worker_slots',
            'maintenance_work_mem',
            'log_autovacuum_min_duration',
            'vacuum_cost_delay',
            'vacuum_cost_limit',
            'vacuum_cost_page_dirty',
            'vacuum_cost_page_hit',
            'vacuum_cost_page_miss',
            'vacuum_freeze_min_age',
            'vacuum_freeze_table_age',
            'vacuum_multixact_freeze_min_age',
            'vacuum_multixact_freeze_table_age'
        ]

        # Query all PostgreSQL settings for autovacuum using last_over_time
        settings_query = f'last_over_time(pgwatch_settings_configured{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        result = self.query_instant(settings_query)

        autovacuum_data = {}
        if result.get('status') == 'success' and result.get('data', {}).get('result'):
            for item in result['data']['result']:
                setting_name = item['metric'].get('setting_name', 'unknown')

                # Filter for autovacuum and vacuum settings
                if setting_name in autovacuum_settings:
                    setting_value = item['metric'].get('setting_value', '')
                    category = item['metric'].get('category', 'Autovacuum')
                    unit = item['metric'].get('unit', '')
                    context = item['metric'].get('context', '')
                    vartype = item['metric'].get('vartype', '')

                    autovacuum_data[setting_name] = {
                        "setting": setting_value,
                        "unit": unit,
                        "category": category,
                        "context": context,
                        "vartype": vartype,
                        "pretty_value": self.format_setting_value(setting_name, setting_value, unit)
                    }

        report = self.format_report_data("F001", autovacuum_data, node_name, postgres_version=self._get_postgres_version_info(cluster, node_name))
        return self._f001_add_dynamics(report, cluster, node_name)

    def _f001_add_dynamics(self, report: Dict[str, Any], cluster: str, node_name: str) -> Dict[str, Any]:
        """Both F001 generators (from A003, the normal path, and the fallback)
        add the workers, tables and window facts to the node's result."""
        node = report["results"].get(node_name)
        if node is not None:
            workers, tables, scope = self._f001_autovacuum_dynamics(cluster, node_name)
            if workers:
                node["autovacuum_workers"] = workers
            if tables is not None:
                node["autovacuum_tables"] = tables
                node["autovacuum_scope"] = scope
            node.update(self._f001_window_facts(cluster, node_name))
            if "autovacuum_tables" in node or "autovacuum_runs_top" in node:
                node["autovacuum_runs_window_seconds"] = self.F001_WINDOW_SECONDS
            node.update(self._f001_workers_hourly(cluster, node_name))
        return report

    #: F001 window for worker history, runs and settings stability (protocols F001-O1, O3).
    F001_WINDOW = "7d"
    F001_WINDOW_SECONDS = 7 * 86400
    #: The worker pool over the window, per hour (protocols F001-S2 "Autovacuum worker pool — active
    #: vs max", F001-O4 "a low mean does not exclude peaks"; postgres-ai/platform-all#1303):
    #: key -> the hourly query of the node's series.
    F001_HOURLY_STEP_SECONDS = 3600
    F001_HOURLY_SERIES = (
        ("active_peak", "max(max_over_time(pgwatch_pg_autovacuum_workers_active_workers{{{sel}}}[1h]))"),
        ("active_mean", "avg(avg_over_time(pgwatch_pg_autovacuum_workers_active_workers{{{sel}}}[1h]))"),
        ("max_workers", "max(max_over_time(pgwatch_pg_autovacuum_workers_max_workers{{{sel}}}[1h]))"),
    )

    def _f001_workers_hourly(self, cluster: str, node_name: str) -> Dict[str, Any]:
        """The node's busy autovacuum workers per hour over F001_WINDOW (the hour's peak and mean)
        and the limit (``max_workers``), as ``[unix_seconds, value]`` points, each point the end of its
        hour: ``autovacuum_workers_hourly``, or ``autovacuum_workers_hourly_error`` when a query
        failed (never a partial window). A series with no reading is an empty list."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        end = datetime.now(timezone.utc)
        start = end - timedelta(seconds=self.F001_WINDOW_SECONDS)
        hourly: Dict[str, Any] = {"window_seconds": self.F001_WINDOW_SECONDS,
                                  "step_seconds": self.F001_HOURLY_STEP_SECONDS}
        for key, query in self.F001_HOURLY_SERIES:
            series = self._query_range_or_none(query.format(sel=sel), start, end,
                                               step=f"{self.F001_HOURLY_STEP_SECONDS}s")
            if series is None:
                return {"autovacuum_workers_hourly_error": "the monitoring query failed"}
            points: Dict[int, float] = {}
            for item in series:
                values = item.get("values") if isinstance(item, dict) else None
                for pair in values if isinstance(values, list) else []:
                    if not (isinstance(pair, list) and len(pair) == 2):
                        continue
                    try:
                        ts, number = float(pair[0]), float(pair[1])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(ts) and math.isfinite(number):
                        points[int(ts)] = int(number) if number.is_integer() else round(number, 4)
            hourly[key] = [[ts, points[ts]] for ts in sorted(points)]
        return {"autovacuum_workers_hourly": hourly}
    #: Per-table rows kept: tables of 1 GiB or more (F001 assessed scope) and
    #: tables with dead tuples, the most overdue first. autovacuum_scope has the
    #: full counts.
    F001_TABLES_MAX = 15
    F001_SCOPE_BYTES = 1024 ** 3
    #: System catalogs are F006's; "$other$" is pgwatch table_stats' sum of the
    #: tables after its top 100 per database, not a table.
    _F001_SKIP_SCHEMAS = ("pg_catalog", "pg_toast", "information_schema", "$other$")

    @staticmethod
    def _f001_unquote(name: str) -> str:
        """pgwatch table_stats labels are quote_ident()ed, the queue labels are raw."""
        if len(name) >= 2 and name.startswith('"') and name.endswith('"'):
            return name[1:-1].replace('""', '"')
        return name

    @staticmethod
    def _f001_number(row: Dict[str, Any]) -> Optional[float]:
        """A finite sample value, else None (NaN and +Inf parse as floats)."""
        try:
            value = float((row.get('value') or [None, None])[1])
        except (TypeError, ValueError, IndexError):
            return None
        return value if math.isfinite(value) else None

    def _f001_autovacuum_dynamics(self, cluster: str, node_name: str):
        """Workers over the window and per-table autovacuum facts for F001.

        Returns (workers, tables, scope). ``workers``: mean and peak active
        workers, the sample count and the limit over F001_WINDOW, or {} without
        data. ``tables``: application tables of 1 GiB or more and tables with
        dead tuples, the most overdue first (F001_TABLES_MAX), each with its
        size, live and dead tuples (now and 24 h ago), its own vacuum threshold,
        completed autovacuum runs in the window, seconds since its last vacuum
        (manual or auto; ``vacuum_recorded`` false: none since the statistics
        began, null: not read) and whether autovacuum is off on it. ``scope``:
        the full counts behind the capped list. tables and scope are None when
        the queue metrics cannot be read or give nothing (unknown, never "no
        tables"; the queue metric leaves pg_* schemas out).
        """
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        win = self.F001_WINDOW

        def scalar(query: str):
            result = self.query_instant(query)
            rows = (result.get('data') or {}).get('result') or [] if result.get('status') == 'success' else []
            return self._f001_number(rows[0]) if rows else None

        active = f'pgwatch_pg_autovacuum_workers_active_workers{{{sel}}}'
        workers = {
            "window_seconds": self.F001_WINDOW_SECONDS,
            "mean_active": scalar(f'avg_over_time({active}[{win}])'),
            "peak_active": scalar(f'max_over_time({active}[{win}])'),
            "samples": scalar(f'count_over_time({active}[{win}])'),
            "max_workers": scalar(f'max_over_time(pgwatch_pg_autovacuum_workers_max_workers{{{sel}}}[{win}])'),
        }
        if workers["samples"] is None:
            workers = {}
        else:
            workers["samples"] = int(workers["samples"])

        def per_table(
            query: str,
            schema_label: str,
            table_label: str,
            quoted: bool = False,
            agg: str = "max",
        ):
            if agg not in ("sum", "min", "max"):
                raise ValueError(f"Unsupported aggregation: {agg}")
            result = self.query_instant(query)
            if result.get('status') != 'success':
                return None
            out = {}
            for row in (result.get('data') or {}).get('result') or []:
                metric = row.get('metric') or {}
                schema = metric.get(schema_label) or ''
                table = metric.get(table_label) or ''
                if quoted:
                    schema, table = self._f001_unquote(schema), self._f001_unquote(table)
                datname = metric.get('datname') or ''
                if schema in self._F001_SKIP_SCHEMAS or datname in self.excluded_databases:
                    continue
                value = self._f001_number(row)
                if value is None:
                    continue
                key = (datname, schema, table)
                if key not in out:
                    out[key] = value
                elif agg == "sum":
                    out[key] += value
                elif agg == "min":
                    out[key] = min(out[key], value)
                else:
                    out[key] = max(out[key], value)
            return out

        queue = ('schemaname', 'relname')
        stats = ('schema', 'table_name', True)
        dead = per_table(f'last_over_time(pgwatch_pg_autovacuum_queue_n_dead_tup{{{sel}}}[1h])', *queue, agg="max")
        threshold = per_table(f'last_over_time(pgwatch_pg_autovacuum_queue_autovacuum_threshold{{{sel}}}[1h])', *queue, agg="max")
        # No series at all is a missing metric: unknown, never "no tables".
        if not dead or not threshold:
            return workers, None, None
        live = per_table(f'last_over_time(pgwatch_pg_autovacuum_queue_n_live_tup{{{sel}}}[1h])', *queue, agg="max") or {}
        day_ago = per_table(f'last_over_time(pgwatch_pg_autovacuum_queue_n_dead_tup{{{sel}}}[1h] offset 1d)', *queue, agg="max") or {}
        size = per_table(f'last_over_time(pgwatch_table_stats_total_relation_size_b{{{sel}}}[3h])', *stats, agg="max") or {}
        # agg="sum" sums disjoint cardinality buckets; A->B->A back-crossing is tracked in #479.
        runs = per_table(f'increase(pgwatch_table_stats_autovacuum_count{{{sel}}}[{win}])', *stats, agg="sum") or {}
        since = per_table(f'last_over_time(pgwatch_table_stats_seconds_since_last_vacuum{{{sel}}}[1h])', *stats, agg="min")
        off = per_table(f'last_over_time(pgwatch_table_stats_no_autovacuum{{{sel}}}[1h])', *stats, agg="max") or {}

        rows = []
        for key in set(dead) | {k for k, v in size.items() if v >= self.F001_SCOPE_BYTES}:
            datname, schema, table = key
            n_dead, trigger = dead.get(key), threshold.get(key)
            in_scope = size.get(key, 0) >= self.F001_SCOPE_BYTES
            if not in_scope and not n_dead:
                continue
            rows.append({
                "database": datname,
                "schema_name": schema,
                "table_name": table,
                "total_relation_size_bytes": int(size[key]) if key in size else None,
                "in_scope_by_size": in_scope,
                "n_live_tup": int(live[key]) if key in live else None,
                "n_dead_tup": int(n_dead) if n_dead is not None else None,
                "n_dead_tup_24h_ago": int(day_ago[key]) if key in day_ago else None,
                "vacuum_threshold": int(trigger) if trigger is not None else None,
                "autovacuum_runs_in_window": int(round(runs[key])) if key in runs else None,
                "seconds_since_last_vacuum": int(since[key]) if since and key in since else None,
                # table_stats has no series for a table never vacuumed (NULL greatest()). It also
                # covers only its top 100 tables per database and partition roots, so "never"
                # only where it covers the table (a size row); else unknown.
                "vacuum_recorded": (key in since) if since is not None and key in size else None,
                "autovacuum_disabled": bool(off.get(key)) if key in off else None,
            })
        rows.sort(key=lambda r: (-(r["n_dead_tup"] or 0) / max(r["vacuum_threshold"] or 1, 1),
                                 -(r["total_relation_size_bytes"] or 0)))
        scope = {
            "scope_bytes": self.F001_SCOPE_BYTES,
            "tables_in_scope_by_size": sum(1 for r in rows if r["in_scope_by_size"]),
            "smaller_tables_with_dead_tuples": sum(1 for r in rows if not r["in_scope_by_size"]),
            "smaller_tables_past_threshold": sum(
                1 for r in rows if not r["in_scope_by_size"] and (r["n_dead_tup"] or 0) > (r["vacuum_threshold"] or 0) > 0),
            "rows_shown": min(len(rows), self.F001_TABLES_MAX),
        }
        return workers, rows[:self.F001_TABLES_MAX], scope

    def _f001_window_facts(self, cluster: str, node_name: str) -> Dict[str, Any]:
        """F001-O1 and F001-O3 over F001_WINDOW: the autovacuum settings that had
        more than one value, and the application tables with the most completed
        autovacuum runs. A key is left out when unreadable."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        win = self.F001_WINDOW
        out: Dict[str, Any] = {}
        names = "autovacuum.*|vacuum_.*|maintenance_work_mem|log_autovacuum_min_duration"
        # Distinct values per setting: other labels that vary must not count.
        values = self.query_instant(
            f'count by (setting_name) (count by (setting_name, setting_value) '
            f'(max_over_time(pgwatch_settings_configured{{{sel}, setting_name=~"{names}"}}[{win}])))')
        if values.get('status') == 'success' and (values.get('data') or {}).get('result'):
            out["settings_window_seconds"] = self.F001_WINDOW_SECONDS
            out["settings_changed_in_window"] = sorted(
                (r.get('metric') or {}).get('setting_name', '') for r in values['data']['result']
                if (self._f001_number(r) or 0) > 1)
        excluded = "|".join(sorted(d for d in self.excluded_databases if re.fullmatch(r"[A-Za-z0-9_]+", d)))
        runs = self.query_instant(
            f'topk(10, sum by (datname, schema, table_name) '
            f'(increase(pgwatch_table_stats_autovacuum_count{{{sel}, '
            f'schema!~"pg_catalog|pg_toast|information_schema|[$]other[$]"'
            + (f', datname!~"{excluded}"' if excluded else '') + f'}}[{win}])) > 0)')
        if runs.get('status') == 'success':
            top = []
            for r in (runs.get('data') or {}).get('result') or []:
                metric = r.get('metric') or {}
                count = self._f001_number(r)
                datname = metric.get('datname') or ''
                if count is None or datname in self.excluded_databases:
                    continue
                top.append({"database": datname,
                            "schema_name": self._f001_unquote(metric.get('schema') or ''),
                            "table_name": self._f001_unquote(metric.get('table_name') or ''),
                            "autovacuum_runs": int(round(count))})
            out["autovacuum_runs_top"] = sorted(top, key=lambda t: (-t["autovacuum_runs"], t["table_name"]))
        return out

    @staticmethod
    def _wraparound_risk(age: float, emergency_age: float, failsafe_age: Optional[float]) -> Dict[str, Any]:
        """Evaluate one XID/MultiXact age using the F002 severity policy."""
        age = int(age or 0)
        emergency_age = int(emergency_age or 0)
        failsafe = int(failsafe_age) if failsafe_age else None
        severity = "info"
        if emergency_age <= 0:
            severity = "info"
        elif age >= PostgresReportGenerator.F002_CRITICAL_AGE:
            severity = "critical"
        elif age >= 2 * emergency_age or (
            failsafe and age >= failsafe * (PostgresReportGenerator.F002_FAILSAFE_HIGH_PCT / 100)
        ):
            severity = "high"
        elif age >= emergency_age:
            severity = "warning"

        def pct(limit: Optional[int]) -> Optional[float]:
            if not limit:
                return None
            # Match JavaScript Math.round for positive age percentages.
            scaled = age / limit * 10_000
            return int(scaled + 0.5) / 100

        return {
            "age": age,
            "emergency_age": emergency_age,
            "failsafe_age": failsafe,
            "pct_towards_wraparound": pct(PostgresReportGenerator.F002_WRAPAROUND_LIMIT) or 0,
            "pct_towards_emergency": pct(emergency_age) or 0,
            "pct_towards_failsafe": pct(failsafe),
            "severity": severity,
        }

    def generate_f002_wraparound_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """Generate F002 from bounded wraparound metrics collected by pgwatch."""
        _esc = self._escape_promql_label
        filters = f'{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}'

        def samples(metric: str, lookback: str = "10m") -> List[Dict[str, Any]]:
            result = self.query_instant(f'last_over_time({metric}{filters}[{lookback}])')
            if result.get("status") != "success":
                return []
            return result.get("data", {}).get("result", [])

        setting_names = [
            "autovacuum_freeze_max_age", "vacuum_freeze_min_age", "vacuum_freeze_table_age",
            "autovacuum_multixact_freeze_max_age", "vacuum_multixact_freeze_min_age",
            "vacuum_multixact_freeze_table_age", "vacuum_failsafe_age",
            "vacuum_multixact_failsafe_age",
        ]
        settings: Dict[str, Any] = {}
        for name in setting_names:
            rows = samples(f"pgwatch_pg_settings_wraparound_{name}")
            value = int(float(rows[0]["value"][1])) if rows else 0
            settings[name] = value

        pg_version = self._get_postgres_version_info(cluster, node_name)
        raw_pg_major = str(pg_version.get("server_major_ver", "0") or "0")
        pg_major = int(raw_pg_major) if raw_pg_major.isdigit() else 0
        if pg_major < 14 or not settings["vacuum_failsafe_age"]:
            settings["vacuum_failsafe_age"] = None
        if pg_major < 14 or not settings["vacuum_multixact_failsafe_age"]:
            settings["vacuum_multixact_failsafe_age"] = None
        settings_available = (
            settings["autovacuum_freeze_max_age"] > 0 and
            settings["autovacuum_multixact_freeze_max_age"] > 0
        )

        database_values: Dict[str, Dict[str, int]] = {}
        for field in ("age_datfrozenxid", "age_datminmxid"):
            for item in samples(f"pgwatch_pg_database_wraparound_{field}", "5m"):
                datname = item.get("metric", {}).get("datname", "")
                database_values.setdefault(datname, {})[field] = int(float(item["value"][1]))
        databases = []
        for datname, values in database_values.items():
            databases.append({
                "database_name": datname,
                "xid": self._wraparound_risk(
                    values.get("age_datfrozenxid", 0), settings["autovacuum_freeze_max_age"],
                    settings["vacuum_failsafe_age"],
                ),
                "multixact": self._wraparound_risk(
                    values.get("age_datminmxid", 0), settings["autovacuum_multixact_freeze_max_age"],
                    settings["vacuum_multixact_failsafe_age"],
                ),
            })
        databases.sort(key=lambda db: max(db["xid"]["age"], db["multixact"]["age"]), reverse=True)

        table_fields = ["xid_age", "multixact_age", "effective_freeze_max_age",
                        "effective_multixact_freeze_max_age", "table_size_bytes"]
        table_values: Dict[tuple, Dict[str, Any]] = {}
        for field in table_fields:
            for item in samples(f"pgwatch_pg_table_wraparound_{field}"):
                labels = item.get("metric", {})
                key = (labels.get("datname", ""), labels.get("schema_name", ""),
                       labels.get("table_name", ""))
                values = table_values.setdefault(key, {"ranked_by": set()})
                values["ranked_by"].update(value for value in labels.get("ranked_by", "").split(",") if value)
                candidate = int(float(item["value"][1]))
                if field in ("effective_freeze_max_age", "effective_multixact_freeze_max_age"):
                    current = values.get(field)
                    values[field] = candidate if current is None else min(current, candidate)
                else:
                    values[field] = max(values.get(field, candidate), candidate)
        tables = []
        for (database_name, schema_name, table_name), values in table_values.items():
            table_size = values.get("table_size_bytes", 0)
            tables.append({
                "database_name": database_name,
                "schema_name": schema_name,
                "table_name": table_name,
                "ranked_by": sorted(values["ranked_by"]),
                "table_size_bytes": table_size,
                "table_size_pretty": self.format_bytes(table_size),
                "xid": self._wraparound_risk(
                    values.get("xid_age", 0),
                    values.get("effective_freeze_max_age") or settings["autovacuum_freeze_max_age"],
                    settings["vacuum_failsafe_age"],
                ),
                "multixact": self._wraparound_risk(
                    values.get("multixact_age", 0),
                    values.get("effective_multixact_freeze_max_age") or settings["autovacuum_multixact_freeze_max_age"],
                    settings["vacuum_multixact_failsafe_age"],
                ),
            })
        tables.sort(key=lambda table: (
            -max(table["xid"]["age"], table["multixact"]["age"]),
            table["database_name"], table["schema_name"], table["table_name"],
        ))

        multixact_size_values = {}
        for field in ("members_bytes", "offsets_bytes", "status_code"):
            rows = samples(f"pgwatch_multixact_size_{field}")
            if rows:
                multixact_size_values[field] = int(float(rows[0]["value"][1]))
        members_bytes = multixact_size_values.get("members_bytes")
        offsets_bytes = multixact_size_values.get("offsets_bytes")
        multixact_bytes = (
            members_bytes + offsets_bytes
            if members_bytes is not None and offsets_bytes is not None
            else None
        )
        multixact_size = {
            "bytes": multixact_bytes,
            "size_pretty": self.format_bytes(multixact_bytes) if multixact_bytes is not None else None,
            "status_code": multixact_size_values.get("status_code", 2),
        }

        severity_order = {"info": 0, "warning": 1, "high": 2, "critical": 3}
        offenders = []
        for db in databases:
            offenders.extend([(f'database "{db["database_name"]}"', "transaction ID", db["xid"]),
                              (f'database "{db["database_name"]}"', "MultiXact", db["multixact"])])
        for table in tables:
            rel = f'table "{table["database_name"]}"."{table["schema_name"]}"."{table["table_name"]}"'
            offenders.extend([(rel, "transaction ID", table["xid"]), (rel, "MultiXact", table["multixact"])])
        offenders = [item for item in offenders if item[2]["severity"] != "info"]
        offenders.sort(key=lambda item: (severity_order[item[2]["severity"]], item[2]["age"]), reverse=True)
        severity = offenders[0][2]["severity"] if offenders else "info"
        conclusions = [
            f"{name} has {kind} age {risk['age']:,} ({risk['pct_towards_emergency']}% of its "
            f"emergency vacuum threshold; {risk['severity']})."
            for name, kind, risk in offenders[:10]
        ] or ["Transaction ID and MultiXact ages are below their emergency vacuum thresholds."]
        recommendations = []
        if not settings_available:
            severity = "info"
            conclusions = ["Wraparound settings are unavailable; severity could not be evaluated."]
            recommendations = ["Verify pg_settings_wraparound collection and rerun F002 before assessing wraparound risk."]
        elif offenders:
            recommendations = [
                "Check pg_stat_activity for 'autovacuum: %to prevent wraparound%' workers and inspect pg_stat_progress_vacuum for progress.",
                "Check xmin-horizon holders (long transactions, stale replication slots, and prepared transactions) and the F003 autovacuum queue analysis; high age is usually a symptom of vacuum starvation or a blocked horizon.",
            ]
        if settings_available and severity in ("high", "critical"):
            recommendations.append("Run VACUUM (FREEZE, VERBOSE) on the highest-age offender tables after confirming operational impact. Do not raise freeze_max_age merely to silence the check; that reduces the remaining safety margin.")

        data = {
            "settings": settings, "settings_available": settings_available,
            "databases": databases, "tables": tables,
            "multixact_size": multixact_size, "severity": severity,
            "thresholds": {"wraparound_limit": self.F002_WRAPAROUND_LIMIT,
                           "critical_age": self.F002_CRITICAL_AGE,
                           "failsafe_high_pct": self.F002_FAILSAFE_HIGH_PCT,
                           "table_limit_per_age": self.F002_TABLE_LIMIT_PER_AGE},
            "conclusions": conclusions, "recommendations": recommendations,
            **self._f002_wraparound_window(cluster, node_name),
        }
        return self.format_report_data("F002", data, node_name, postgres_version=pg_version)

    def _f002_wraparound_window(self, cluster: str, node_name: str) -> Dict[str, Any]:
        """The node's oldest-database XID age, transaction ID counter and oldest-database MultiXact
        age, hourly over the last 7 days (CheckupLoop F002-O2: the IDs used a day come from the
        counter, the trend and falls from the age): `wraparound_window`, or `wraparound_window_error`
        when a query failed (never a partial window). A series with no reading is an empty list."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        end = datetime.now(timezone.utc)
        start = end - timedelta(seconds=self.F002_WINDOW_SECONDS)
        window: Dict[str, Any] = {"window_seconds": self.F002_WINDOW_SECONDS,
                                  "step_seconds": self.F002_WINDOW_STEP_SECONDS}
        for key, metric in self.F002_WINDOW_SERIES:
            series = self._query_range_or_none(f"max({metric}{{{sel}}})", start, end,
                                               step=f"{self.F002_WINDOW_STEP_SECONDS}s")
            if series is None:
                return {"wraparound_window_error": "the monitoring query failed"}
            points: Dict[int, int] = {}
            for item in series:
                values = item.get("values") if isinstance(item, dict) else None
                for pair in values if isinstance(values, list) else []:
                    if not (isinstance(pair, list) and len(pair) == 2):
                        continue
                    try:
                        ts, number = float(pair[0]), float(pair[1])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(ts) and math.isfinite(number):  # a standby's counter is NaN
                        points[int(ts)] = int(number)
            window[key] = [[ts, points[ts]] for ts in sorted(points)]
        return {"wraparound_window": window}

    def _query_range_or_none(self, query: str, start_time: datetime, end_time: datetime,
                             step: str) -> Optional[List[Dict[str, Any]]]:
        """A range query's result, or None when it failed (query_range answers [] then too, which
        would read as "no readings")."""
        if self.mon:
            return self.mon.query_range_or_none(query, start_time.timestamp(), end_time.timestamp(), step)
        params = {'query': query, 'start': start_time.timestamp(), 'end': end_time.timestamp(), 'step': step}
        try:
            response = requests.get(f"{self.base_url}/query_range", params=params, auth=self.auth, timeout=30)
            result = response.json() if response.status_code == 200 else {"status": response.status_code}
        except Exception as e:
            logger.error(f"Range query error: {e}")
            return None
        data = result.get('data') if isinstance(result, dict) else None
        rows = data.get('result') if isinstance(data, dict) else None
        if not isinstance(result, dict) or result.get('status') != 'success' or not isinstance(rows, list):
            logger.error(f"Range query failed: {str(result)[:200]}")
            return None
        return rows

    def generate_f005_btree_bloat_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate F005 Autovacuum: Btree Index Bloat (Estimated) report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing btree index bloat information
        """
        _esc = self._escape_promql_label
        logger.info("Generating F005 Autovacuum: Btree Index Bloat (Estimated) report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        # Get database sizes
        db_sizes_query = f'last_over_time(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        db_sizes_result = self.query_instant(db_sizes_query)
        database_sizes = {}

        if db_sizes_result.get('status') == 'success' and db_sizes_result.get('data', {}).get('result'):
            for result in db_sizes_result['data']['result']:
                db_name = result['metric'].get('datname', 'unknown')
                size_bytes = float(result['value'][1])
                database_sizes[db_name] = size_bytes

        bloated_indexes_by_db = {}
        # The bloat window's end, the run's (_run_window_end: the same for every node and database), on a
        # multiple of the step: every entry gets the same stamps (VictoriaMetrics aligns them itself, Prometheus
        # does not), and CheckupLoop ranks them together at each step.
        step = self.F005_WINDOW_STEP_SECONDS
        window_end = self._run_window_end() // step * step
        for db_name in databases:
            # Fetch last vacuum timestamp per table (from pg_stat_all_tables) so we can attach it to indexes.
            last_vacuum_query = (
                f'last_over_time(pgwatch_pg_stat_all_tables_last_vacuum'
                f'{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])'
            )
            last_vacuum_result = self.query_instant(last_vacuum_query)
            last_vacuum_by_table: Dict[str, float] = {}
            if last_vacuum_result.get('status') == 'success' and last_vacuum_result.get('data', {}).get('result'):
                for item in last_vacuum_result['data']['result']:
                    metric = item.get('metric', {})
                    schema_name = (
                        metric.get('schemaname')
                        or metric.get('tag_schemaname')
                        or 'unknown'
                    )
                    # pg_stat_all_tables uses relname, but be defensive in case of label differences.
                    relname = (
                        metric.get('relname')
                        or metric.get('tag_relname')
                        or metric.get('tblname')
                        or metric.get('tag_tblname')
                        or metric.get('table_name')
                        or 'unknown'
                    )
                    key = f"{schema_name}.{relname}"
                    value = float(item['value'][1]) if item.get('value') else 0
                    last_vacuum_by_table[key] = value

            # Fetch table sizes from pg_class as a fallback if pg_btree_bloat_table_size_mib is unavailable.
            table_sizes_query = (
                f'last_over_time(pgwatch_pg_class_relation_size_bytes'
                f'{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}", relkind="r"}}[3h])'
            )
            table_sizes_result = self.query_instant(table_sizes_query)
            table_size_by_table: Dict[str, float] = {}
            if table_sizes_result.get('status') == 'success' and table_sizes_result.get('data', {}).get('result'):
                for item in table_sizes_result['data']['result']:
                    metric = item.get('metric', {}) or {}
                    schema_name = (
                        metric.get('schemaname')
                        or metric.get('tag_schemaname')
                        or 'unknown'
                    )
                    relname = (
                        metric.get('relname')
                        or metric.get('tag_relname')
                        or metric.get('tblname')
                        or metric.get('tag_tblname')
                        or metric.get('table_name')
                        or 'unknown'
                    )
                    key = f"{schema_name}.{relname}"
                    value = float(item['value'][1]) if item.get('value') else 0
                    table_size_by_table[key] = value

            # Query btree bloat using multiple metrics for each database with last_over_time [1d]
            bloat_queries = {
                # Backward/forward compatible:
                # - Older pgwatch configs may expose bytes gauges (real_size, table_size)
                # - Newer configs expose MiB gauges (real_size_mib, table_size_mib)
                'real_size_mib': f'last_over_time(pgwatch_pg_btree_bloat_real_size_mib{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'real_size': f'last_over_time(pgwatch_pg_btree_bloat_real_size{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'table_size_mib': f'last_over_time(pgwatch_pg_btree_bloat_table_size_mib{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'table_size': f'last_over_time(pgwatch_pg_btree_bloat_table_size{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'extra_size': f'last_over_time(pgwatch_pg_btree_bloat_extra_size{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'extra_pct': f'last_over_time(pgwatch_pg_btree_bloat_extra_pct{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'fillfactor': f'last_over_time(pgwatch_pg_btree_bloat_fillfactor{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'bloat_size': f'last_over_time(pgwatch_pg_btree_bloat_bloat_size{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'bloat_pct': f'last_over_time(pgwatch_pg_btree_bloat_bloat_pct{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
            }

            bloated_indexes = {}

            for metric_type, query in bloat_queries.items():
                result = self.query_instant(query)
                if result.get('status') == 'success' and result.get('data', {}).get('result'):
                    for item in result['data']['result']:
                        metric = item.get('metric', {}) or {}
                        schema_name = (
                            metric.get('schemaname')
                            or metric.get('tag_schemaname')
                            or 'unknown'
                        )
                        table_name = (
                            metric.get('tblname')
                            or metric.get('tag_tblname')
                            or metric.get('relname')
                            or metric.get('tag_relname')
                            or metric.get('table_name')
                            or 'unknown'
                        )
                        index_name = (
                            metric.get('idxname')
                            or metric.get('tag_idxname')
                            or metric.get('index_name')
                            or 'unknown'
                        )

                        index_key = f"{schema_name}.{table_name}.{index_name}"

                        if index_key not in bloated_indexes:
                            bloated_indexes[index_key] = {
                                "schema_name": schema_name,
                                "table_name": table_name,
                                "index_name": index_name,
                                "real_size_mib": 0,
                                "table_size_mib": 0,
                                "real_size": 0,   # bytes (from bytes gauge or derived from MiB)
                                "table_size": 0,  # bytes (from bytes gauge or derived from MiB or fallback)
                                "extra_size": 0,
                                "extra_pct": 0,
                                "fillfactor": 0,
                                "bloat_size": 0,
                                "bloat_pct": 0,
                                "last_vacuum": 0,
                            }

                        value = float(item['value'][1]) if item.get('value') else 0
                        bloated_indexes[index_key][metric_type] = value

            # Skip databases with no bloat data
            if not bloated_indexes:
                continue

            # Convert to list and add pretty formatting
            bloated_indexes_list = []
            total_bloat_size = 0

            for index_data in bloated_indexes.values():
                key = f"{index_data.get('schema_name', 'unknown')}.{index_data.get('table_name', 'unknown')}"
                last_vacuum_epoch = float(last_vacuum_by_table.get(key, 0) or 0)
                index_data['last_vacuum_epoch'] = last_vacuum_epoch
                index_data['last_vacuum'] = self.format_epoch_timestamp(last_vacuum_epoch)
                # Sizes are bytes in the report output.
                # Prefer bytes gauges if present, otherwise convert from MiB.
                real_size = float(index_data.get('real_size', 0) or 0)
                if real_size <= 0:
                    real_size_mib = float(index_data.get('real_size_mib', 0) or 0)
                    real_size = real_size_mib * 1024 * 1024 if real_size_mib > 0 else 0
                index_data['real_size'] = int(real_size)
                index_data.pop('real_size_mib', None)

                table_size = float(index_data.get('table_size', 0) or 0)
                if table_size <= 0:
                    table_size_mib = float(index_data.get('table_size_mib', 0) or 0)
                    table_size = table_size_mib * 1024 * 1024 if table_size_mib > 0 else 0
                if table_size <= 0:
                    table_size = float(table_size_by_table.get(key, 0) or 0)
                index_data['table_size'] = int(table_size)
                index_data.pop('table_size_mib', None)

                index_data['real_size_pretty'] = self.format_bytes(index_data['real_size'])
                index_data['table_size_pretty'] = self.format_bytes(index_data['table_size'])
                index_data['extra_size_pretty'] = self.format_bytes(index_data['extra_size'])
                index_data['bloat_size_pretty'] = self.format_bytes(index_data['bloat_size'])

                bloated_indexes_list.append(index_data)
                total_bloat_size += index_data['bloat_size']

            # Sort by bloat percentage descending
            bloated_indexes_list.sort(key=lambda x: x['bloat_pct'], reverse=True)
            self._f005_add_index_facts(bloated_indexes_list, cluster, node_name, db_name)

            db_size_bytes = database_sizes.get(db_name, 0)
            bloated_indexes_by_db[db_name] = {
                "bloated_indexes": bloated_indexes_list,
                "total_count": len(bloated_indexes_list),
                "total_bloat_size_bytes": total_bloat_size,
                "total_bloat_size_pretty": self.format_bytes(total_bloat_size),
                "database_size_bytes": db_size_bytes,
                "database_size_pretty": self.format_bytes(db_size_bytes)
            }
            table_facts = self._f005_table_facts(bloated_indexes_list, cluster, node_name, db_name)
            if table_facts:
                bloated_indexes_by_db[db_name]["table_facts"] = table_facts
            history = self._f004_history(cluster, node_name, db_name, metric="pgwatch_pg_btree_bloat_bloat_size")
            if history:
                bloated_indexes_by_db[db_name]["history"] = history
            bloated_indexes_by_db[db_name].update(self._f005_bloat_window(cluster, node_name, db_name, window_end))
            traffic = self._f005_traffic_by_hour(cluster, node_name, db_name)
            if traffic:
                bloated_indexes_by_db[db_name]["traffic_by_hour_utc"] = traffic

        return self.format_report_data(
            "F005",
            bloated_indexes_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    #: The tables F005 carries facts for: those of the indexes with the most estimated bloat.
    F005_FACT_INDEXES = 10
    F005_TRAFFIC_DAYS = 7
    #: F005-S1: the top indexes by estimated bloat at each step over F004_WINDOW, ranked per database
    #: (CheckupLoop ranks databases and nodes together again for its chart; postgres-ai/postgresai#559).
    F005_WINDOW_TOP = 5
    F005_WINDOW_STEP_SECONDS = 3 * 3600

    def _f005_bloat_window(self, cluster: str, node_name: str, db_name: str, end_s: int) -> Dict[str, Any]:
        """The database's F005_WINDOW_TOP indexes with the most estimated bloat at each step of
        F005_WINDOW_STEP_SECONDS over F004_WINDOW (protocols F005-S1), as ``bloat_window``: per index
        its ``[unix_seconds, bytes]`` points, only at the steps where it was in the top; or
        ``bloat_window_error`` when the query failed (never a partial window). Label variants of one
        index (such as sys_id) are merged first; catalog indexes (F006) and pgwatch's ``$other$`` row
        are left out, as in CheckupLoop's query."""
        _esc = self._escape_promql_label
        sel = (f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}", '
               'schemaname!~"[$]other[$]|pg_catalog|information_schema|pg_toast"')
        query = (f'topk({self.F005_WINDOW_TOP}, max by (schemaname, tblname, idxname) '
                 f'(last_over_time(pgwatch_pg_btree_bloat_bloat_size{{{sel}}}[3h])))')
        end = datetime.fromtimestamp(end_s, timezone.utc)  # on a step (generate_f005_btree_bloat_report)
        rows = self._query_range_or_none(query, end - timedelta(seconds=self.F004_WINDOW_SECONDS), end,
                                         step=f"{self.F005_WINDOW_STEP_SECONDS}s")
        if rows is None:
            return {"bloat_window_error": "the monitoring query failed"}
        indexes: Dict[tuple, Dict[int, int]] = {}
        for row in rows:
            metric = (row.get('metric') if isinstance(row, dict) else None) or {}
            values = row.get('values') if isinstance(row, dict) else None
            points = indexes.setdefault(
                (metric.get('schemaname', ''), metric.get('tblname', ''), metric.get('idxname', '')), {})
            for pair in values if isinstance(values, list) else []:
                if not (isinstance(pair, list) and len(pair) == 2):
                    continue
                try:
                    ts, number = float(pair[0]), float(pair[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(ts) and math.isfinite(number):
                    points[int(ts)] = int(round(number))
        return {"bloat_window": {
            "window_seconds": self.F004_WINDOW_SECONDS, "step_seconds": self.F005_WINDOW_STEP_SECONDS,
            "top": self.F005_WINDOW_TOP,
            "indexes": [{"schema_name": key[0], "table_name": key[1], "index_name": key[2],
                         "points": [[ts, points[ts]] for ts in sorted(points)]}
                        for key, points in sorted(indexes.items()) if points]}}

    def _f005_index_series(self, query: str) -> Optional[Dict[tuple, float]]:
        """One value per (schema, table, index) of a btree bloat query; None when it failed."""
        result = self.query_instant(query)
        if result.get('status') != 'success':
            return None
        out: Dict[tuple, float] = {}
        for row in (result.get('data') or {}).get('result') or []:
            metric = row.get('metric') or {}
            value = self._f001_number(row)
            if value is not None:
                out[(metric.get('schemaname', ''), metric.get('tblname', ''), metric.get('idxname', ''))] = value
        return out

    def _f005_listed(self, query: str, db_name: Optional[str] = None, raw: bool = False) -> Optional[Dict[str, Any]]:
        """The indexes an instant query lists: ``names`` as (schema, index), and ``capped`` when
        pgwatch folded the rest into its ``$other$`` row, so a missing name is not known. None
        when the query failed (not known, never "not listed"). ``db_name``: keep this database's
        rows (the redundant_indexes metric labels the source's name dbname and the database's own
        real_dbname). ``raw``: the labels are raw names (unused_indexes), not quote_ident()ed."""
        result = self.query_instant(query)
        if result.get('status') != 'success':
            return None
        names, capped = set(), False
        for row in (result.get('data') or {}).get('result') or []:
            metric = row.get('metric') or {}
            if db_name is not None and db_name not in (
                    metric.get('real_dbname'), metric.get('datname')):
                continue
            schema, index = metric.get('schema_name', ''), metric.get('index_name', '')
            if "$other$" in (schema, index):
                capped = True
            elif raw:
                names.add((schema, index))
            else:
                names.add(self._h004_name_parts(index, schema))
        return {"names": names, "capped": capped}

    @staticmethod
    def _f005_on_list(listed: Optional[Dict[str, Any]], schema: str, index: str) -> Optional[bool]:
        """True or False when the list says; None when it does not (a failed query, or a capped list without the name)."""
        if listed is None:
            return None
        if (schema, index) in listed["names"]:
            return True
        return None if listed["capped"] else False

    def _f005_add_index_facts(self, indexes: List[Dict[str, Any]], cluster: str, node_name: str,
                              db_name: str) -> None:
        """Per index, what the rebuild-or-drop decision reads (protocols F005-O1, O2, C2): the
        estimate's and the file's lowest and highest value over F004_WINDOW, and whether the
        index is on the unused (H002) or the redundant (H004) list. A key is null when not known."""
        if not indexes:
            return
        _esc = self._escape_promql_label
        node = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        sel = f'{node}, datname="{_esc(db_name)}"'
        win = self.F004_WINDOW
        by = "by (schemaname, tblname, idxname)"  # labels such as sys_id can change within the window
        facts = {
            "bloat_size_min_in_window_bytes": f'min {by} (min_over_time(pgwatch_pg_btree_bloat_bloat_size{{{sel}}}[{win}]))',
            "bloat_size_max_in_window_bytes": f'max {by} (max_over_time(pgwatch_pg_btree_bloat_bloat_size{{{sel}}}[{win}]))',
        }
        values = {name: self._f005_index_series(query) or {} for name, query in facts.items()}
        # The index size: the MiB gauge newer pgwatch configs publish, else the older bytes gauge.
        for name, agg in (("real_size_min_in_window_bytes", "min"), ("real_size_max_in_window_bytes", "max")):
            mib = self._f005_index_series(
                f'{agg} {by} ({agg}_over_time(pgwatch_pg_btree_bloat_real_size_mib{{{sel}}}[{win}]))') or {}
            values[name] = ({key: value * 1024 * 1024 for key, value in mib.items()} or self._f005_index_series(
                f'{agg} {by} ({agg}_over_time(pgwatch_pg_btree_bloat_real_size{{{sel}}}[{win}]))') or {})
        unused = self._f005_listed(f'last_over_time(pgwatch_unused_indexes_index_size_bytes{{{sel}}}[3h])', raw=True)
        redundant = self._f005_listed(
            f'last_over_time(pgwatch_redundant_indexes_index_size_bytes{{{node}}}[3h])', db_name)
        for index in indexes:
            key = (index.get('schema_name', ''), index.get('table_name', ''), index.get('index_name', ''))
            other = "$other$" in key  # pgwatch's row for the indexes past its top N
            for name, series in values.items():
                value = None if other else series.get(key)
                index[name] = int(round(value)) if value is not None else None
            index["on_unused_list"] = None if other else self._f005_on_list(unused, key[0], key[2])
            index["on_redundant_list"] = None if other else self._f005_on_list(redundant, key[0], key[2])

    def _f005_table_facts(self, indexes: List[Dict[str, Any]], cluster: str, node_name: str,
                          db_name: str) -> List[Dict[str, Any]]:
        """The F004 per-table vacuum facts (protocols F005-O2: writes, HOT share, dead tuples) of
        the tables behind the indexes with the most estimated bloat, heaviest first."""
        top = sorted((i for i in indexes if "$other$" not in (i.get('schema_name'), i.get('index_name'))),
                     key=lambda i: -(i.get('bloat_size') or 0))[:self.F005_FACT_INDEXES]
        tables: Dict[tuple, Dict[str, Any]] = {}
        for index in top:
            key = (index.get('schema_name', ''), index.get('table_name', ''))
            tables.setdefault(key, {"schema_name": key[0], "table_name": key[1]})
        rows = list(tables.values())
        self._f004_add_table_facts(rows, cluster, node_name, db_name, window_start=False)
        for row in rows:  # those two are the table's heap estimate: F004's, not this report's
            row.pop("bloat_size_min_in_window_bytes", None)
            row.pop("bloat_size_max_in_window_bytes", None)
        return rows

    def _f005_traffic_by_hour(self, cluster: str, node_name: str, db_name: str) -> List[Dict[str, Any]]:
        """Mean commits per second by UTC hour over F005_TRAFFIC_DAYS (protocols F005-R2: an observed
        low-traffic window for a rebuild); [] unless every hour of the day has a reading. A sample's
        rate covers the hour before it, so it counts for the hour of the window's midpoint."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'
        end = datetime.now(timezone.utc)
        rows = self.query_range(f'sum(rate(pgwatch_db_stats_xact_commit{{{sel}}}[1h]))',
                                end - timedelta(days=self.F005_TRAFFIC_DAYS), end, step="1h")
        hours: Dict[int, List[float]] = {}
        for stamp, raw in (rows[0].get('values') or []) if rows else []:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                hours.setdefault(datetime.fromtimestamp(float(stamp) - 1800, timezone.utc).hour, []).append(value)
        if len(hours) < 24:
            return []
        return [{"hour": h, "xact_commit_per_s": round(sum(v) / len(v), 3), "readings": len(v)}
                for h, v in sorted(hours.items())]

    def generate_g001_memory_settings_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[
        str, Any]:
        """
        Generate G001 Memory-related Settings report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing memory-related settings information
        """
        _esc = self._escape_promql_label
        logger.info("Generating G001 Memory-related Settings report...")

        # Query all PostgreSQL settings for memory-related settings using last_over_time
        settings_query = f'last_over_time(pgwatch_settings_configured{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        result = self.query_instant(settings_query)

        node_settings = {}
        if result.get('status') == 'success' and result.get('data', {}).get('result'):
            for item in result['data']['result']:
                setting_name = item['metric'].get('setting_name', '')

                # Skip if no setting name
                if not setting_name:
                    continue

                setting_value = item['metric'].get('setting_value', '')
                category = item['metric'].get('category', 'Memory')
                unit = item['metric'].get('unit', '')
                context = item['metric'].get('context', '')
                vartype = item['metric'].get('vartype', '')

                node_settings[setting_name] = {
                    "setting": setting_value,
                    "unit": unit,
                    "category": category,
                    "context": context,
                    "vartype": vartype,
                    "pretty_value": self.format_setting_value(setting_name, setting_value, unit)
                }
        else:
            logger.warning(f"G001 - No settings data returned for cluster={cluster}, node_name={node_name}")
        memory_data = self._g001_settings(node_settings)

        # Calculate some memory usage estimates and recommendations
        memory_analysis = self._analyze_memory_settings(memory_data)
        data = {"settings": memory_data, "analysis": memory_analysis}
        if self._g001_scope_holds(node_settings):
            data["settings_scope"] = self._g001_settings_scope()
        activity = self._g001_activity(cluster, node_name)
        if activity:
            data["activity"] = activity

        return self.format_report_data(
            "G001",
            data,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    def _g001_settings(self, node_settings: Dict[str, Any]) -> Dict[str, Any]:
        """One node's settings that G001 carries: G001_SETTINGS, G001_NAMES and every setting of
        G001_CATEGORIES, as the node has them."""
        names = set(self.G001_SETTINGS) | set(self.G001_NAMES)
        categories = re.compile(self.G001_CATEGORIES)
        return {name: info for name, info in sorted(node_settings.items())
                if name in names or (isinstance(info, dict)
                                     and categories.fullmatch(str(info.get('category') or '')))}

    #: The category a settings row gets when its metric has none (A003: 'Other'; the direct path:
    #: 'Memory'): never a pg_settings category.
    G001_NO_CATEGORY = frozenset({"", "Other", "Memory"})

    def _g001_scope_holds(self, node_settings: Dict[str, Any]) -> bool:
        """``settings_scope`` may be written: the node's settings were read, each with its
        pg_settings category. Else a category's settings could be missing unseen, and a file
        without the scope makes CheckupLoop ask the box, as for an older file."""
        return bool(node_settings) and all(
            isinstance(info, dict) and str(info.get('category') or '') not in self.G001_NO_CATEGORY
            for info in node_settings.values())

    def _g001_settings_scope(self) -> Dict[str, Any]:
        """What ``settings`` covers. A file without it is older (G001_SETTINGS only), or its
        settings could not be read whole (``_g001_scope_holds``)."""
        return {"categories": self.G001_CATEGORIES,
                "names": sorted(set(self.G001_SETTINGS) | set(self.G001_NAMES))}

    def _analyze_memory_settings(self, memory_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze memory settings and provide estimates and recommendations.

        Args:
            memory_data: Dictionary of memory settings

        Returns:
            Dictionary containing memory analysis
        """
        analysis = {
            "estimated_total_memory_usage": {}
        }

        try:
            # Extract key memory values for analysis. pg_settings gives a bare
            # number in the setting's unit (shared_buffers: 8kB pages), so the
            # unit is applied here; a missing setting takes the default.
            shared_buffers = self._setting_bytes(memory_data, 'shared_buffers', '128MB')
            work_mem = self._setting_bytes(memory_data, 'work_mem', '4MB')
            maintenance_work_mem = self._setting_bytes(memory_data, 'maintenance_work_mem', '64MB')
            effective_cache_size = self._setting_bytes(memory_data, 'effective_cache_size', '4GB')
            max_connections = int(memory_data.get('max_connections', {}).get('setting', '100'))
            wal_buffers = self._setting_bytes(memory_data, 'wal_buffers', '16MB')

            # Calculate estimated memory usage
            shared_memory = shared_buffers + wal_buffers
            potential_work_mem_usage = work_mem * max_connections  # Worst case scenario

            analysis["estimated_total_memory_usage"] = {
                "shared_buffers_bytes": shared_buffers,
                "shared_buffers_pretty": self.format_bytes(shared_buffers),
                "wal_buffers_bytes": wal_buffers,
                "wal_buffers_pretty": self.format_bytes(wal_buffers),
                "shared_memory_total_bytes": shared_memory,
                "shared_memory_total_pretty": self.format_bytes(shared_memory),
                "work_mem_per_connection_bytes": work_mem,
                "work_mem_per_connection_pretty": self.format_bytes(work_mem),
                "max_work_mem_usage_bytes": potential_work_mem_usage,
                "max_work_mem_usage_pretty": self.format_bytes(potential_work_mem_usage),
                "maintenance_work_mem_bytes": maintenance_work_mem,
                "maintenance_work_mem_pretty": self.format_bytes(maintenance_work_mem),
                "effective_cache_size_bytes": effective_cache_size,
                "effective_cache_size_pretty": self.format_bytes(effective_cache_size)
            }

            # Generate recommendations
        except (ValueError, TypeError):
            # If parsing fails, return empty analysis
            analysis["estimated_total_memory_usage"] = {}

        return analysis

    #: pg_settings units of the memory settings, in bytes.
    _SETTING_UNIT_BYTES = {"B": 1, "kB": 1024, "8kB": 8192, "16kB": 16384, "32kB": 32768,
                           "64kB": 65536, "MB": 1024 ** 2, "16MB": 16 * 1024 ** 2, "GB": 1024 ** 3,
                           "TB": 1024 ** 4}

    def _setting_bytes(self, memory_data: Dict[str, Any], name: str, default: str) -> int:
        """A memory setting in bytes: its bare number times its pg_settings unit
        (shared_buffers 28672 in 8kB pages is 224 MiB, not 28 MiB). A setting
        with no known unit, or none at all, is parsed as a value with a suffix."""
        entry = memory_data.get(name) or {}
        value, unit = entry.get('setting'), entry.get('unit') or ''
        if value is None:
            return self._parse_memory_value(default)
        if unit in self._SETTING_UNIT_BYTES:
            number = int(float(value))
            return 0 if number < 0 else number * self._SETTING_UNIT_BYTES[unit]
        return self._parse_memory_value(value)

    def _parse_memory_value(self, value: str) -> int:
        """
        Parse a PostgreSQL memory value string to bytes.

        Args:
            value: Memory value string (e.g., "128MB", "4GB", "8192")

        Returns:
            Memory value in bytes
        """
        if not value or value == '-1':
            return 0

        value = str(value).strip().upper()

        # Handle unit suffixes
        if value.endswith('TB'):
            return int(float(value[:-2]) * 1024 * 1024 * 1024 * 1024)
        elif value.endswith('GB'):
            return int(float(value[:-2]) * 1024 * 1024 * 1024)
        elif value.endswith('MB'):
            return int(float(value[:-2]) * 1024 * 1024)
        elif value.endswith('KB'):
            return int(float(value[:-2]) * 1024)
        elif value.endswith('B'):
            return int(float(value[:-1]))
        else:
            # Assume it's in the PostgreSQL default unit (typically 8KB blocks for some settings)
            try:
                numeric_value = int(value)
                # For most memory settings, bare numbers are in KB or 8KB blocks
                # This is a simplified assumption - in reality it depends on the specific setting
                return numeric_value * 1024  # Assume KB if no unit specified
            except ValueError:
                return 0

    def _g001_activity(self, cluster: str, node_name: str) -> Dict[str, Any]:
        """What G001 sets the memory settings against, over G001_WINDOW (or since
        the data began): the monitored databases, connections and active statements (peak, when it was
        last reached, mean, samples), the applications with the most connections
        at their own peak, server starts, statistics resets and fatal session ends, each database's
        temporary files (G001-R3, ``_g001_temp_files``), and the host's memory
        when host metrics are collected (protocols G001-O2, O4). A key whose
        series is empty is left out; {} when nothing could be read.

        Connections are pg_stat_activity rows, every state, all databases. A
        crash restart (a backend killed, e.g. by the out-of-memory killer)
        keeps the postmaster, so its start time does not move; it resets the
        cumulative statistics, so ``stats_resets`` counts the resets of the
        sessions counter (also a manual pg_stat_reset)."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        win = self.G001_WINDOW
        now = int(time.time())

        def first(query: str) -> Optional[float]:
            result = self.query_instant(query)
            rows = ((result.get('data') or {}).get('result') or []) if result.get('status') == 'success' else []
            return self._f001_number(rows[0]) if rows else None

        def utc(epoch: Optional[float]) -> Optional[str]:
            if epoch is None:
                return None
            return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

        def peak(expr: str) -> Dict[str, Any]:
            top = first(f'max_over_time(({expr})[{win}:1m])')
            if top is None:
                return {}
            out: Dict[str, Any] = {"peak": int(round(top))}
            # The last time the peak was reached (a subquery: one value per minute).
            # The exact float: a rounded threshold can miss the extreme or match another sample.
            at = first(f'max_over_time(timestamp(({expr}) >= {top!r})[{win}:1m])')
            if at is not None:
                out["peak_at"] = utc(at)
            mean = first(f'avg_over_time(({expr})[{win}:1m])')
            if mean is not None:
                out["mean"] = round(mean, 2)
            return out

        out: Dict[str, Any] = {}
        # One series per database: the earliest of them all.
        start = first(f'min(min_over_time(timestamp(pgwatch_db_stats_numbackends{{{sel}}})[{win}:1h]))')
        samples = first(f'max(count_over_time(pgwatch_db_stats_numbackends{{{sel}}}[{win}]))')
        if start is not None:
            span = max(0, now - int(start))
            out["window"] = {"start": utc(max(start, now - self.G001_WINDOW_SECONDS)), "end": utc(now),
                             "seconds": min(span, self.G001_WINDOW_SECONDS)}
            if samples:
                out["window"]["samples"] = int(samples)
                out["window"]["sample_seconds"] = int(round(out["window"]["seconds"] / samples)) if samples > 1 else None

        names = self.query_instant(f'count by (datname) (last_over_time(pgwatch_db_stats_numbackends{{{sel}}}[3h]))')
        if names.get('status') == 'success':
            found = sorted({(r.get('metric') or {}).get('datname') or '' for r in (names.get('data') or {}).get('result') or []}
                           - {''} - set(self.excluded_databases))
            if found:
                out["databases"] = found

        activity = f'pgwatch_pg_stat_activity_count{{{sel}}}'
        connections = peak(f'sum({activity})')
        if connections:
            out["connections"] = connections
        active = peak(f'sum({activity[:-1]}, state="active"}})')
        if active:
            out["active_statements"] = active
        apps = self.query_instant(
            f'topk({self.G001_APPLICATIONS_MAX}, max_over_time((sum by (application_name) ({activity}))[{win}:1m]))')
        if apps.get('status') == 'success':
            rows = []
            for r in (apps.get('data') or {}).get('result') or []:
                value = self._f001_number(r)
                if value is None or value <= 0:
                    continue
                rows.append({"application": (r.get('metric') or {}).get('application_name') or "",
                             "peak": int(round(value))})
            if rows:
                out["applications"] = sorted(rows, key=lambda a: (-a["peak"], a["application"]))

        server: Dict[str, Any] = {}
        uptime = first(f'max(last_over_time(pgwatch_db_stats_postmaster_uptime_s{{{sel}}}[3h]))')
        if uptime is not None:
            server["last_start"] = utc(now - uptime)
        starts = first(f'max(resets(pgwatch_db_stats_postmaster_uptime_s{{{sel}}}[{win}]))')
        if starts is not None:
            server["starts_in_window"] = int(starts)
        resets = first(f'max(resets(pgwatch_db_stats_sessions{{{sel}}}[{win}]))')
        if resets is not None:
            server["stats_resets"] = int(resets)
        # Fatal session ends only: sessions an operator ended or a client dropped are no
        # memory signal, and a report read "killed" as out-of-memory kills.
        for key in ("sessions_fatal",):
            value = first(f'sum({self._g001_rise(f"pgwatch_db_stats_{key}", sel, win)})')
            if value is not None:
                server[key] = int(round(value))
        if server:
            out["server"] = server

        temp_files = self._g001_temp_files(sel, win, out.get("databases") or [])
        if temp_files:
            out["temp_files"] = temp_files

        total = first(f'max(last_over_time(host_os_memory_total_bytes{{{sel}}}[3h]))')
        available = f'100 * host_memory_available_bytes{{{sel}}} / host_os_memory_total_bytes{{{sel}}}'
        low = first(f'min_over_time(({available})[{win}:1m])')
        if total is not None and low is not None:
            memory: Dict[str, Any] = {"total_bytes": int(total), "available_min_pct": round(low, 2)}
            at = first(f'max_over_time(timestamp(({available}) <= {low!r})[{win}:1m])')
            if at is not None:
                memory["available_min_at"] = utc(at)
            p5 = first(f'quantile_over_time(0.05, ({available})[{win}:1m])')
            if p5 is not None:
                memory["available_p5_pct"] = round(p5, 2)
            out["host_memory"] = memory
        return out

    @staticmethod
    def _g001_rise(metric: str, sel: str, win: str) -> str:
        """A per-database counter's rise over the window: the sum of its per-step rises, a drop
        counted as 0, as F004 counts. increase() does not hold on VictoriaMetrics: a series that
        starts inside the window (a new box, a new database) is counted from 0, so what it had
        before the window would count as in it. A floor: a series' first 5 minutes and the step of a
        counter reset are not counted; a gap in monitoring is bridged, so one that straddles the
        window start counts whole."""
        now = f'max by (datname) ({metric}{{{sel}}})'
        prev = f'max by (datname) (last_over_time({metric}{{{sel}}}[{win}] offset 5m) and {metric}{{{sel}}})'
        return f'sum_over_time(clamp_min({now} - {prev}, 0)[{win}:5m])'

    G001_TEMP_NOT_KNOWN = "monitoring has fewer than two readings of the counter at least 5 minutes apart in the window"
    G001_TEMP_NOT_ANSWERED = "monitoring did not answer the query"

    def _g001_temp_files(self, sel: str, win: str, databases: Sequence[str]) -> List[Dict[str, Any]]:
        """Each database's temporary-file bytes and count over the window (pg_stat_database; protocols
        G001-R3: a work_mem raise needs temp-file evidence). A counter with fewer than two readings
        in the window, or a failed query, is not known (``<key>_error``), never 0. The databases:
        ``databases`` (monitored now) and any other with a reading in the window (dropped since),
        except the excluded databases."""
        def by_db(query: str) -> Optional[Dict[str, float]]:
            result = self.query_instant(query)
            if result.get('status') != 'success':
                return None
            out: Dict[str, float] = {}
            for row in (result.get('data') or {}).get('result') or []:
                value = self._f001_number(row)
                if value is not None:
                    out[(row.get('metric') or {}).get('datname') or ''] = value
            return out

        metrics = (("bytes", "pgwatch_db_stats_temp_bytes"), ("files", "pgwatch_db_stats_temp_files"))
        answers = {key: (by_db(f'max by (datname) (count_over_time({metric}{{{sel}}}[{win}]))'),
                         by_db(self._g001_rise(metric, sel, win)))
                   for key, metric in metrics}
        seen = {db for readings, _ in answers.values() for db in (readings or {})}
        names = (set(databases) | seen) - {''} - set(self.excluded_databases)
        rows: Dict[str, Dict[str, Any]] = {db: {"database": db} for db in sorted(names)}
        for key, (readings, grown) in answers.items():
            for db, row in rows.items():
                if readings is None or grown is None:
                    row[f"{key}_error"] = self.G001_TEMP_NOT_ANSWERED
                elif readings.get(db, 0) >= 2 and db in grown:
                    row[key] = int(round(grown[db]))
                else:
                    row[f"{key}_error"] = self.G001_TEMP_NOT_KNOWN
        return list(rows.values())

    def generate_f004_heap_bloat_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate F004 Autovacuum: Heap Bloat (Estimated) report.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing heap bloat information
        """
        _esc = self._escape_promql_label
        logger.info("Generating F004 Autovacuum: Heap Bloat (Estimated) report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("F004 - No databases found")

        # Get database sizes
        db_sizes_query = f'last_over_time(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        db_sizes_result = self.query_instant(db_sizes_query)
        database_sizes = {}

        if db_sizes_result.get('status') == 'success' and db_sizes_result.get('data', {}).get('result'):
            for result in db_sizes_result['data']['result']:
                db_name = result['metric'].get('datname', 'unknown')
                size_bytes = float(result['value'][1])
                database_sizes[db_name] = size_bytes

        bloated_tables_by_db = {}
        av_settings = None  # server-wide: read once, copied into each database's entry
        for db_name in databases:
            # Fetch last vacuum timestamp per table (from pg_stat_all_tables).
            # Note: prefer `relname`, but be defensive since other parts of the codebase / configs
            # sometimes use `tblname`.
            last_vacuum_query = (
                f'last_over_time(pgwatch_pg_stat_all_tables_last_vacuum'
                f'{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])'
            )
            last_vacuum_result = self.query_instant(last_vacuum_query)
            last_vacuum_by_table: Dict[str, float] = {}
            if last_vacuum_result.get('status') == 'success' and last_vacuum_result.get('data', {}).get('result'):
                for item in last_vacuum_result['data']['result']:
                    metric = item.get('metric', {})
                    schema_name = (
                        metric.get('schemaname')
                        or metric.get('tag_schemaname')
                        or 'unknown'
                    )
                    relname = (
                        metric.get('relname')
                        or metric.get('tag_relname')
                        or metric.get('tblname')
                        or metric.get('tag_tblname')
                        or metric.get('table_name')
                        or 'unknown'
                    )
                    key = f"{schema_name}.{relname}"
                    value = float(item['value'][1]) if item.get('value') else 0
                    last_vacuum_by_table[key] = value

            # Query table bloat using multiple metrics for each database
            # Try with 10h window first, then fall back to instant query
            bloat_queries = {
                # pgwatch publishes "real size" in MiB (real_size_mib). We keep 'real_size' in the
                # output as a backwards-compatible alias but it is based on MiB.
                'real_size_mib': f'last_over_time(pgwatch_pg_table_bloat_real_size_mib{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'extra_size': f'last_over_time(pgwatch_pg_table_bloat_extra_size{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'extra_pct': f'last_over_time(pgwatch_pg_table_bloat_extra_pct{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'fillfactor': f'last_over_time(pgwatch_pg_table_bloat_fillfactor{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'bloat_size': f'last_over_time(pgwatch_pg_table_bloat_bloat_size{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
                'bloat_pct': f'last_over_time(pgwatch_pg_table_bloat_bloat_pct{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"}}[3h])',
            }

            bloated_tables = {}
            for metric_type, query in bloat_queries.items():
                result = self.query_instant(query)
                if result.get('status') == 'success' and result.get('data', {}).get('result'):
                    for item in result['data']['result']:
                        schema_name = item['metric'].get('schemaname', 'unknown')
                        table_name = item['metric'].get('tblname', 'unknown')

                        table_key = f"{schema_name}.{table_name}"

                        if table_key not in bloated_tables:
                            bloated_tables[table_key] = {
                                "schema_name": schema_name,
                                "table_name": table_name,
                                # Stored temporarily as MiB because pgwatch publishes real_size_mib.
                                # We'll convert it to bytes for report output.
                                "real_size": 0,
                                "extra_size": 0,
                                "extra_pct": 0,
                                "fillfactor": 0,
                                "bloat_size": 0,
                                "bloat_pct": 0,
                                "last_vacuum": 0,
                            }

                        value = float(item['value'][1]) if item.get('value') else 0
                        bloated_tables[table_key][metric_type] = value
                else:
                    if metric_type == 'real_size_mib':  # Only log once per database
                        logger.warning(f"F004 - No bloat data for database {db_name}, metric {metric_type}")

            # Skip databases with no bloat data
            if not bloated_tables:
                continue

            # Convert to list and add pretty formatting
            bloated_tables_list = []
            total_bloat_size = 0

            for table_data in bloated_tables.values():
                # Normalize real size: Prometheus provides it in MiB (real_size_mib), but the report
                # should expose real_size in bytes.
                real_size_mib = float(table_data.get('real_size_mib', 0) or 0)
                table_data['real_size'] = int(real_size_mib * 1024 * 1024)
                # Remove intermediate field so it's not part of the report payload.
                table_data.pop('real_size_mib', None)
                # Attach last vacuum timestamp (epoch seconds) from pg_stat_all_tables.
                key = f"{table_data.get('schema_name', 'unknown')}.{table_data.get('table_name', 'unknown')}"
                last_vacuum_epoch = float(last_vacuum_by_table.get(key, 0) or 0)
                table_data['last_vacuum_epoch'] = last_vacuum_epoch
                table_data['last_vacuum'] = self.format_epoch_timestamp(last_vacuum_epoch)
                table_data['real_size_pretty'] = self.format_bytes(table_data['real_size'])
                table_data['extra_size_pretty'] = self.format_bytes(table_data['extra_size'])
                table_data['bloat_size_pretty'] = self.format_bytes(table_data['bloat_size'])

                bloated_tables_list.append(table_data)
                total_bloat_size += table_data['bloat_size']

            # Sort by bloat percentage descending
            bloated_tables_list.sort(key=lambda x: x['bloat_pct'], reverse=True)
            self._f004_add_table_facts(bloated_tables_list, cluster, node_name, db_name)

            db_size_bytes = database_sizes.get(db_name, 0)
            bloated_tables_by_db[db_name] = {
                "bloated_tables": bloated_tables_list,
                "total_count": len(bloated_tables_list),
                "total_bloat_size_bytes": total_bloat_size,
                "total_bloat_size_pretty": self.format_bytes(total_bloat_size),
                "database_size_bytes": db_size_bytes,
                "database_size_pretty": self.format_bytes(db_size_bytes)
            }
            history = self._f004_history(cluster, node_name, db_name)
            if history:
                bloated_tables_by_db[db_name]["history"] = history
            if av_settings is None:
                av_settings = self._f004_autovacuum_settings(cluster, node_name)
            if av_settings:
                bloated_tables_by_db[db_name]["autovacuum_settings"] = av_settings

        return self.format_report_data(
            "F004",
            bloated_tables_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    #: F004 window for the estimate's history and the tables' writes and runs (protocols F004-O1, O2).
    F004_WINDOW = "7d"
    F004_WINDOW_SECONDS = 7 * 86400
    F004_HISTORY_DAYS = 7

    def _f004_series(self, query: str, schema_label: str, table_label: str,
                     quoted: bool = False) -> Optional[Dict[tuple, float]]:
        """One finite value per (schema, table) of an instant query; None when the
        query failed (unknown), {} when it gave no series."""
        result = self.query_instant(query)
        if result.get('status') != 'success':
            return None
        out: Dict[tuple, float] = {}
        for row in (result.get('data') or {}).get('result') or []:
            metric = row.get('metric') or {}
            schema, table = metric.get(schema_label, ''), metric.get(table_label, '')
            if quoted:
                schema, table = self._f001_unquote(schema), self._f001_unquote(table)
            value = self._f001_number(row)
            if value is not None:
                out[(schema, table)] = value
        return out

    def _f004_add_table_facts(self, tables: List[Dict[str, Any]], cluster: str, node_name: str,
                              db_name: str, window_start: bool = True) -> None:
        """Per bloated table, what tells dead tuples from free space and why
        autovacuum did not clean them (protocols F004-O2, C2): live and dead
        tuples, the table's own autovacuum trigger, vacuum runs and writes over
        F004_WINDOW, seconds since its last vacuum (manual or auto), whether
        autovacuum is off on it, its heap and TOAST size, and the estimate's
        lowest and highest value over the window, and (``window_start``) the estimate at the
        window's start. A key is null when its series is missing (pgwatch table_stats
        covers the top 100 tables per database)."""
        if not tables:
            return
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'
        win = self.F004_WINDOW
        stats = ('schema', 'table_name', True)
        queue = ('schemaname', 'relname')
        bloat = ('schemaname', 'tblname')

        def get(query: str, labels: tuple) -> Dict[tuple, float]:
            return self._f004_series(query, *labels) or {}

        # table_stats carries table_size_cardinality_mb: a table that crosses a power of ten has
        # two series in the window, so every query collapses to one value per table.
        # One series per table at each step (merged), then: the last step for current values (not a
        # stale pre-crossing series); for window counts the sum of its per-step rises, a drop counted
        # as 0. That holds where increase() does not on VictoriaMetrics (a series starting inside the
        # window is counted from 0: every new box, every crossing) and where max - min does not (a
        # counter reset: pg_stat_reset, crash restart, failover).
        by = "by (schema, table_name)"
        merged = lambda name, agg="max": f'({agg} {by} (pgwatch_table_stats_{name}{{{sel}}}))'  # noqa: E731
        last = lambda name, agg="max": f'last_over_time({merged(name, agg)}[1h:1m])'  # noqa: E731
        # The previous value is the last raw sample before each step (any gap in the window
        # bridged: a box or sink down for an hour keeps the rise across it), of the series present
        # at the step only (a stale pre-crossing series would hold the counts at 0 after a reset).
        prev = lambda name: (f'(max {by} (last_over_time(pgwatch_table_stats_{name}{{{sel}}}[{win}] offset 5m) '  # noqa: E731
                             f'and pgwatch_table_stats_{name}{{{sel}}}))')
        inc = lambda name: f'sum_over_time(clamp_min({merged(name)} - {prev(name)}, 0)[{win}:5m])'  # noqa: E731
        facts = {
            "n_live_tup": get(last("n_live_tup"), stats),
            "n_dead_tup": get(last("n_dead_tup"), stats),
            "vacuum_threshold": get(
                f'last_over_time(pgwatch_pg_autovacuum_queue_autovacuum_threshold{{{sel}}}[1h])', queue),
            "autovacuum_runs_in_window": get(inc("autovacuum_count"), stats),
            "vacuum_runs_in_window": get(inc("vacuum_count"), stats),
            "n_tup_ins_in_window": get(inc("n_tup_ins"), stats),
            "n_tup_upd_in_window": get(inc("n_tup_upd"), stats),
            "n_tup_del_in_window": get(inc("n_tup_del"), stats),
            "n_tup_hot_upd_in_window": get(inc("n_tup_hot_upd"), stats),
            "table_size_bytes": get(last("table_size_b"), stats),
            "toast_size_bytes": get(last("toast_size_b"), stats),
            "table_size_min_in_window_bytes": get(
                f'min {by} (min_over_time(pgwatch_table_stats_table_size_b{{{sel}}}[{win}]))', stats),
            "table_size_max_in_window_bytes": get(
                f'max {by} (max_over_time(pgwatch_table_stats_table_size_b{{{sel}}}[{win}]))', stats),
            "bloat_size_min_in_window_bytes": get(
                f'min_over_time(pgwatch_pg_table_bloat_bloat_size{{{sel}}}[{win}])', bloat),
            "bloat_size_max_in_window_bytes": get(
                f'max_over_time(pgwatch_pg_table_bloat_bloat_size{{{sel}}}[{win}])', bloat),
        }
        since = self._f004_series(last("seconds_since_last_vacuum", "min"), *stats)  # the latest vacuum
        start = self._f004_window_start(cluster, node_name, db_name) if window_start else {}
        off = get(last("no_autovacuum"), stats)
        sizes = facts["table_size_bytes"]
        for table in tables:
            key = (table.get('schema_name', ''), table.get('table_name', ''))
            # pgwatch's '$other$' row sums the tables after its top 100, and table_stats and the
            # bloat metric rank different tops: their two '$other$' rows are not one table.
            if "$other$" in key:
                key = ("", "")
            for name, values in facts.items():
                value = values.get(key)
                table[name] = int(round(value)) if value is not None else None  # counts and bytes
            table["seconds_since_last_vacuum"] = int(since[key]) if since and key in since else None
            # No run is in the window when the last vacuum is older than the window.
            if (table["seconds_since_last_vacuum"] or 0) > self.F004_WINDOW_SECONDS:
                for name in ("autovacuum_runs_in_window", "vacuum_runs_in_window"):
                    if table[name] is not None:
                        table[name] = 0
            # table_stats has no series for a table never vacuumed (NULL greatest()); "never"
            # only where table_stats covers the table (a size row), else unknown.
            table["vacuum_recorded"] = (key in since) if since is not None and key in sizes else None
            table["autovacuum_disabled"] = bool(off[key]) if key in off else None
            if window_start:
                value, at = start.get(key, (None, None)) if key != ("", "") else (None, None)
                table["bloat_size_at_window_start_bytes"], table["bloat_size_at_window_start_at"] = value, at

    def _f004_window_start(self, cluster: str, node_name: str, db_name: str) -> Dict[tuple, tuple]:
        """Per (schema, table): (estimate, its UTC time) at the oldest daily reading over
        F004_HISTORY_DAYS (protocols F004-O1: the week-earlier estimate). A box or table younger
        than the window gives its own oldest day; a failed day is skipped. Merged per table
        (labels such as sys_id can change), with the history's constructs, which v3 and v4 run."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'
        now = time.time()  # instant queries evaluate at now
        start: Dict[tuple, tuple] = {}
        for days in range(self.F004_HISTORY_DAYS, -1, -1):  # oldest first: the first value per table wins
            offset = f" offset {days}d" if days else ""
            values = self._f004_series(
                f'max by (schemaname, tblname) (last_over_time(pgwatch_pg_table_bloat_bloat_size{{{sel}}}[3h]{offset}))',
                'schemaname', 'tblname') or {}
            for key, value in values.items():
                start.setdefault(key, (int(round(value)), self.format_epoch_timestamp(now - days * 86400)))
        return start

    def _f004_autovacuum_settings(self, cluster: str, node_name: str) -> Dict[str, float]:
        """The server settings behind each table's autovacuum trigger (threshold + scale
        factor x rows, before a table's own settings override them); {} without data."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        names = "autovacuum_vacuum_threshold|autovacuum_vacuum_scale_factor"
        # Both label schemas (setting_name and the older tag_setting_name), as _get_postgres_version_info.
        result = self.query_instant(
            f'last_over_time(pgwatch_settings_configured{{{sel}, setting_name=~"{names}"}}[3h]) or '
            f'last_over_time(pgwatch_settings_configured{{{sel}, tag_setting_name=~"{names}"}}[3h])')
        out: Dict[str, float] = {}
        if result.get('status') == 'success':
            for row in (result.get('data') or {}).get('result') or []:
                metric = row.get('metric') or {}
                name = metric.get('setting_name') or metric.get('tag_setting_name')
                try:
                    value = float(metric.get('setting_value') or metric.get('tag_setting_value'))
                except (TypeError, ValueError):
                    continue
                if name in ("autovacuum_vacuum_threshold", "autovacuum_vacuum_scale_factor") and math.isfinite(value):
                    out[name] = value
        return out if len(out) == 2 else {}

    def _f004_history(self, cluster: str, node_name: str, db_name: str,
                      metric: str = "pgwatch_pg_table_bloat_bloat_size") -> Dict[str, Any]:
        """The database's estimated bloat (``metric``: heap, or btree for F005-O1) once a day over
        F004_HISTORY_DAYS (protocols F004-O1: the previous value, the min-max across the window)
        and the time of the first reading within 35 days; {} without data."""
        _esc = self._escape_promql_label
        sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'
        now = time.time()  # instant queries evaluate at now
        daily = []
        for days in range(self.F004_HISTORY_DAYS + 1):
            offset = f" offset {days}d" if days else ""
            result = self.query_instant(
                f'sum(last_over_time({metric}{{{sel}}}[3h]{offset}))')
            rows = (result.get('data') or {}).get('result') or [] if result.get('status') == 'success' else []
            value = self._f001_number(rows[0]) if rows else None
            if value is not None:
                daily.append({"days_ago": days, "at": self.format_epoch_timestamp(now - days * 86400),
                              "total_bloat_size_bytes": int(round(value))})
        if not daily:
            return {}
        first = self.query_instant(
            f'min(min_over_time(timestamp({metric}{{{sel}}})[35d:10m]))')
        rows = (first.get('data') or {}).get('result') or [] if first.get('status') == 'success' else []
        first_at = self._f001_number(rows[0]) if rows else None
        # The tables' *_in_window facts cover window_seconds, or less when the first reading is later.
        return {"daily": daily, "first_reading_at": self.format_epoch_timestamp(first_at) if first_at else None,
                "window_seconds": self.F004_WINDOW_SECONDS}

    def generate_k001_query_calls_report(self, cluster: str = "local", node_name: str = "node-01",
                                         time_range_minutes: int = 60, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate K001 Globally Aggregated Query Metrics report (sorted by calls).

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing query metrics sorted by calls
        """
        logger.info("Generating K001 Globally Aggregated Query Metrics report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("K001 - No databases found")

        queries_by_db = {}

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60
            metric_name = "pgwatch_pg_stat_statements_calls"

            for db_name in databases:
                logger.info(f"K001: Processing database {db_name} (hourly mode)...")

                per_query, other, timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, metric_name, hours=hours
                )

                if not per_query and sum(other) == 0:
                    logger.warning(f"K001 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Calculate total calls per query across all hours
                query_totals = []
                for queryid, hourly_values in per_query.items():
                    total_calls = sum(hourly_values)
                    query_totals.append({
                        "queryid": queryid,
                        "total_calls": total_calls,
                        "hourly_calls": hourly_values
                    })

                # Sort by total calls (descending)
                sorted_metrics = sorted(query_totals, key=lambda x: x.get('total_calls', 0), reverse=True)

                # Calculate totals
                total_calls = sum(q.get('total_calls', 0) for q in sorted_metrics) + sum(other)

                queries_by_db[db_name] = {
                    "query_metrics": sorted_metrics,
                    "other_calls_hourly": other,
                    "summary": {
                        "total_queries_tracked": len(sorted_metrics),
                        "total_calls": total_calls,
                        "total_calls_tracked_queries": sum(q.get('total_calls', 0) for q in sorted_metrics),
                        "total_calls_other": sum(other),
                        "time_range_hours": hours,
                        "hourly_timestamps": timeline
                    }
                }
        else:
            # Fallback to original logic for sub-hourly or when explicitly disabled
            end_time = datetime.now()
            start_time = end_time - timedelta(minutes=time_range_minutes)

            for db_name in databases:
                logger.info(f"K001: Processing database {db_name}...")
                # Get pg_stat_statements metrics for this database
                query_metrics = self._get_pgss_metrics_data_by_db(cluster, node_name, db_name, start_time, end_time)

                if not query_metrics:
                    logger.warning(f"K001 - No query metrics returned for database {db_name}")

                # Sort by calls (descending)
                sorted_metrics = sorted(query_metrics, key=lambda x: x.get('calls', 0), reverse=True)

                # Calculate totals for this database
                total_calls = sum(q.get('calls', 0) for q in sorted_metrics)
                total_time = sum(q.get('total_time', 0) for q in sorted_metrics)
                total_rows = sum(q.get('rows', 0) for q in sorted_metrics)

                queries_by_db[db_name] = {
                    "query_metrics": sorted_metrics,
                    "summary": {
                        "total_queries": len(sorted_metrics),
                        "total_calls": total_calls,
                        "total_time_ms": total_time,
                        "total_rows": total_rows,
                        "time_range_minutes": time_range_minutes,
                        "start_time": start_time.isoformat(),
                        "end_time": end_time.isoformat()
                    }
                }

        return self.format_report_data(
            "K001",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    def generate_k003_top_queries_report(self, cluster: str = "local", node_name: str = "node-01",
                                         time_range_minutes: int = 60, limit: int = 100, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate K003 Top Queries by total_time (exec + plan) report.

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by total execution time (exec + plan)
        """
        logger.info("Generating K003 Top Queries by total_time (exec + plan) report...")
        self._k003_text_cache = None  # this report's sink read (_k003_texts)

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("K003 - No databases found")

        queries_by_db = {}

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60

            for db_name in databases:
                logger.info(f"K003: Processing database {db_name} (hourly mode)...")

                # Get exec time
                exec_per_query, exec_other, timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, "pgwatch_pg_stat_statements_exec_time_total", hours=hours
                )

                # Get plan time (might not be available in older PG versions)
                plan_per_query, plan_other, _ = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, "pgwatch_pg_stat_statements_plan_time_total", hours=hours
                )

                # Check if plan time is actually non-zero (not just if data exists)
                total_plan_time = sum(sum(values) for values in plan_per_query.values()) + sum(plan_other)
                plan_time_available = total_plan_time > 0

                if not exec_per_query and sum(exec_other) == 0:
                    logger.warning(f"K003 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Combine exec and plan time per query across all hours
                all_queryids = set(exec_per_query.keys()) | set(plan_per_query.keys())
                query_totals = []

                for queryid in all_queryids:
                    exec_values = exec_per_query.get(queryid, [0] * hours)
                    plan_values = plan_per_query.get(queryid, [0] * hours)

                    # Combine exec + plan for each hour
                    hourly_total_time = [e + p for e, p in zip(exec_values, plan_values)]
                    total_time = sum(hourly_total_time)
                    total_exec_time = sum(exec_values)
                    total_plan_time = sum(plan_values)

                    query_totals.append({
                        "queryid": queryid,
                        "total_time_ms": total_time,
                        "total_exec_time_ms": total_exec_time,
                        "total_plan_time_ms": total_plan_time,
                        "hourly_time_ms": hourly_total_time,
                        "hourly_exec_time_ms": exec_values,
                        "hourly_plan_time_ms": plan_values if plan_time_available else None
                    })

                # Sort by total_time (descending) and limit to top N. A statement in an hour's top 3
                # with no time in the window (an idle hour ranks zeros) is not a top statement.
                sorted_metrics = [q for q in sorted(query_totals, key=lambda x: x.get('total_time_ms', 0),
                                                    reverse=True) if q.get('total_time_ms', 0) > 0][:limit]

                # Per statement, over the same hourly window: calls, rows, buffers, WAL, temp,
                # and its text, so a reader gets per-call and per-second figures (K003 table).
                window = self._k003_window_facts(cluster, node_name, db_name,
                                                 [q['queryid'] for q in sorted_metrics], timeline)
                for q in sorted_metrics:
                    q.update(window["per_query"].get(q['queryid'], {}))

                # Calculate other time (exec + plan)
                other_time_hourly = [e + p for e, p in zip(exec_other, plan_other)]

                # Calculate totals
                total_time = sum(q.get('total_time_ms', 0) for q in sorted_metrics) + sum(other_time_hourly)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_time_hourly": other_time_hourly,
                    "other_exec_time_hourly": exec_other,
                    "other_plan_time_hourly": plan_other if plan_time_available else None,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_time_ms": total_time,
                        "total_time_tracked_queries_ms": sum(q.get('total_time_ms', 0) for q in sorted_metrics),
                        "total_time_other_ms": sum(other_time_hourly),
                        "time_range_hours": hours,
                        "hourly_timestamps": timeline,
                        "limit": limit,
                        "plan_time_available": plan_time_available,
                        "note": "Includes both exec and plan time" if plan_time_available else "Plan time unavailable, showing exec time only",
                        **window["summary"],
                    }
                }
        else:
            # Fallback to original logic for sub-hourly or when explicitly disabled
            end_time = datetime.now()
            start_time = end_time - timedelta(minutes=time_range_minutes)

            for db_name in databases:
                logger.info(f"K003: Processing database {db_name}...")
                # Get pg_stat_statements metrics for this database
                query_metrics = self._get_pgss_metrics_data_by_db(cluster, node_name, db_name, start_time, end_time)

                if not query_metrics:
                    logger.warning(f"K003 - No query metrics returned for database {db_name}")

                # Sort by total_time (descending) and limit to top N per database
                sorted_metrics = sorted(query_metrics, key=lambda x: x.get('total_time', 0), reverse=True)[:limit]

                # Calculate totals for the top queries in this database
                total_calls = sum(q.get('calls', 0) for q in sorted_metrics)
                total_time = sum(q.get('total_time', 0) for q in sorted_metrics)
                total_rows = sum(q.get('rows', 0) for q in sorted_metrics)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_calls": total_calls,
                        "total_time_ms": total_time,
                        "total_rows": total_rows,
                        "time_range_minutes": time_range_minutes,
                        "start_time": start_time.isoformat(),
                        "end_time": end_time.isoformat(),
                        "limit": limit
                    }
                }

        return self.format_report_data(
            "K003",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    def generate_m001_mean_time_report(self, cluster: str = "local", node_name: str = "node-01",
                                       time_range_minutes: int = 60, limit: int = 100, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate M001 Top Queries by mean execution time report.

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by mean execution time
        """
        logger.info("Generating M001 Top Queries by mean execution time report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("M001 - No databases found")

        queries_by_db = {}

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60

            for db_name in databases:
                logger.info(f"M001: Processing database {db_name} (hourly mode)...")

                # Get both time and calls metrics
                time_per_query, time_other, timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, "pgwatch_pg_stat_statements_exec_time_total", hours=hours
                )
                calls_per_query, calls_other, _ = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, "pgwatch_pg_stat_statements_calls", hours=hours
                )

                if not time_per_query and sum(time_other) == 0:
                    logger.warning(f"M001 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Calculate mean time per query across all hours
                query_means = []
                for queryid in time_per_query.keys():
                    total_time = sum(time_per_query[queryid])
                    total_calls = sum(calls_per_query.get(queryid, [0] * hours))

                    if total_calls > 0:
                        mean_time = total_time / total_calls
                        query_means.append({
                            "queryid": queryid,
                            "mean_time_ms": mean_time,
                            "total_time_ms": total_time,
                            "total_calls": total_calls,
                            "hourly_time_ms": time_per_query[queryid],
                            "hourly_calls": calls_per_query.get(queryid, [0] * hours)
                        })

                # Sort by mean_time (descending) and limit to top N
                sorted_metrics = sorted(query_means, key=lambda x: x.get('mean_time_ms', 0), reverse=True)[:limit]

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_time_hourly": time_other,
                    "other_calls_hourly": calls_other,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_time_tracked_queries_ms": sum(q.get('total_time_ms', 0) for q in sorted_metrics),
                        "total_calls_tracked_queries": sum(q.get('total_calls', 0) for q in sorted_metrics),
                        "time_range_hours": hours,
                        "hourly_timestamps": timeline,
                        "limit": limit
                    }
                }
        else:
            # Fallback to original logic for sub-hourly or when explicitly disabled
            end_time = datetime.now()
            start_time = end_time - timedelta(minutes=time_range_minutes)

            for db_name in databases:
                logger.info(f"M001: Processing database {db_name}...")
                # Get pg_stat_statements metrics for this database
                query_metrics = self._get_pgss_metrics_data_by_db(cluster, node_name, db_name, start_time, end_time)

                if not query_metrics:
                    logger.warning(f"M001 - No query metrics returned for database {db_name}")

                # Calculate mean execution time for each query
                queries_with_mean = []
                for q in query_metrics:
                    calls = q.get('calls', 0)
                    total_time = q.get('total_time', 0)
                    if calls > 0:
                        mean_time = total_time / calls
                        q['mean_time'] = mean_time
                        queries_with_mean.append(q)

                # Sort by mean_time (descending) and limit to top N per database
                sorted_metrics = sorted(queries_with_mean, key=lambda x: x.get('mean_time', 0), reverse=True)[:limit]

                # Calculate totals for the top queries in this database
                total_calls = sum(q.get('calls', 0) for q in sorted_metrics)
                total_time = sum(q.get('total_time', 0) for q in sorted_metrics)
                total_rows = sum(q.get('rows', 0) for q in sorted_metrics)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_calls": total_calls,
                        "total_time_ms": total_time,
                        "total_rows": total_rows,
                        "time_range_minutes": time_range_minutes,
                        "start_time": start_time.isoformat(),
                        "end_time": end_time.isoformat(),
                        "limit": limit
                    }
                }

        return self.format_report_data(
            "M001",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    def generate_m002_rows_report(self, cluster: str = "local", node_name: str = "node-01",
                                  time_range_minutes: int = 60, limit: int = 100, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate M002 Top Queries by rows (I/O intensity) report.

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by rows processed
        """
        logger.info("Generating M002 Top Queries by rows report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("M002 - No databases found")

        queries_by_db = {}

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60
            metric_name = "pgwatch_pg_stat_statements_rows"

            for db_name in databases:
                logger.info(f"M002: Processing database {db_name} (hourly mode)...")

                per_query, other, timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, metric_name, hours=hours
                )

                if not per_query and sum(other) == 0:
                    logger.warning(f"M002 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Calculate total rows per query across all hours
                query_totals = []
                for queryid, hourly_values in per_query.items():
                    total_rows = sum(hourly_values)
                    query_totals.append({
                        "queryid": queryid,
                        "total_rows": total_rows,
                        "hourly_rows": hourly_values
                    })

                # Sort by total_rows (descending) and limit to top N
                sorted_metrics = sorted(query_totals, key=lambda x: x.get('total_rows', 0), reverse=True)[:limit]

                # Calculate totals
                total_rows = sum(q.get('total_rows', 0) for q in sorted_metrics) + sum(other)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_rows_hourly": other,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_rows": total_rows,
                        "total_rows_tracked_queries": sum(q.get('total_rows', 0) for q in sorted_metrics),
                        "total_rows_other": sum(other),
                        "time_range_hours": hours,
                        "hourly_timestamps": timeline,
                        "limit": limit
                    }
                }
        else:
            # Fallback to original logic for sub-hourly or when explicitly disabled
            end_time = datetime.now()
            start_time = end_time - timedelta(minutes=time_range_minutes)

            for db_name in databases:
                logger.info(f"M002: Processing database {db_name}...")
                # Get pg_stat_statements metrics for this database
                query_metrics = self._get_pgss_metrics_data_by_db(cluster, node_name, db_name, start_time, end_time)

                if not query_metrics:
                    logger.warning(f"M002 - No query metrics returned for database {db_name}")

                # Sort by rows (descending) and limit to top N per database
                sorted_metrics = sorted(query_metrics, key=lambda x: x.get('rows', 0), reverse=True)[:limit]

                # Calculate totals for the top queries in this database
                total_calls = sum(q.get('calls', 0) for q in sorted_metrics)
                total_time = sum(q.get('total_time', 0) for q in sorted_metrics)
                total_rows = sum(q.get('rows', 0) for q in sorted_metrics)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_calls": total_calls,
                        "total_time_ms": total_time,
                        "total_rows": total_rows,
                        "time_range_minutes": time_range_minutes,
                        "start_time": start_time.isoformat(),
                        "end_time": end_time.isoformat(),
                        "limit": limit
                    }
                }

        return self.format_report_data(
            "M002",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    def generate_m003_io_time_report(self, cluster: str = "local", node_name: str = "node-01",
                                     time_range_minutes: int = 60, limit: int = 100, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate M003 Top Queries by I/O time report.

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by total I/O time
        """
        logger.info("Generating M003 Top Queries by I/O time report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("M003 - No databases found")

        queries_by_db = {}

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60

            for db_name in databases:
                logger.info(f"M003: Processing database {db_name} (hourly mode)...")

                # Get both read and write I/O time metrics
                read_per_query, read_other, timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, "pgwatch_pg_stat_statements_block_read_total", hours=hours
                )
                write_per_query, write_other, _ = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, "pgwatch_pg_stat_statements_block_write_total", hours=hours
                )

                if not read_per_query and not write_per_query and sum(read_other) == 0 and sum(write_other) == 0:
                    logger.warning(f"M003 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Combine read and write times, calculate total I/O time per query
                all_queryids = set(read_per_query.keys()) | set(write_per_query.keys())
                query_io_totals = []

                for queryid in all_queryids:
                    read_values = read_per_query.get(queryid, [0] * hours)
                    write_values = write_per_query.get(queryid, [0] * hours)

                    # Combine read and write for each hour
                    hourly_io_time = [r + w for r, w in zip(read_values, write_values)]
                    total_io_time = sum(hourly_io_time)

                    query_io_totals.append({
                        "queryid": queryid,
                        "total_io_time_ms": total_io_time,
                        "total_read_time_ms": sum(read_values),
                        "total_write_time_ms": sum(write_values),
                        "hourly_io_time_ms": hourly_io_time,
                        "hourly_read_time_ms": read_values,
                        "hourly_write_time_ms": write_values
                    })

                # Sort by total_io_time (descending) and limit to top N
                sorted_metrics = sorted(query_io_totals, key=lambda x: x.get('total_io_time_ms', 0), reverse=True)[:limit]

                # Calculate other I/O time
                other_io_time_hourly = [r + w for r, w in zip(read_other, write_other)]

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_io_time_hourly": other_io_time_hourly,
                    "other_read_time_hourly": read_other,
                    "other_write_time_hourly": write_other,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_io_time_tracked_queries_ms": sum(q.get('total_io_time_ms', 0) for q in sorted_metrics),
                        "total_io_time_other_ms": sum(other_io_time_hourly),
                        "time_range_hours": hours,
                        "hourly_timestamps": timeline,
                        "limit": limit
                    }
                }
        else:
            # Fallback to original logic for sub-hourly or when explicitly disabled
            end_time = datetime.now()
            start_time = end_time - timedelta(minutes=time_range_minutes)

            for db_name in databases:
                logger.info(f"M003: Processing database {db_name}...")
                # Get pg_stat_statements metrics for this database
                query_metrics = self._get_pgss_metrics_data_by_db(cluster, node_name, db_name, start_time, end_time)

                if not query_metrics:
                    logger.warning(f"M003 - No query metrics returned for database {db_name}")

                # Calculate total I/O time for each query
                queries_with_io_time = []
                for q in query_metrics:
                    blk_read_time = q.get('blk_read_time', 0)
                    blk_write_time = q.get('blk_write_time', 0)
                    total_io_time = blk_read_time + blk_write_time
                    q['total_io_time'] = total_io_time
                    queries_with_io_time.append(q)

                # Sort by total_io_time (descending) and limit to top N per database
                sorted_metrics = sorted(queries_with_io_time, key=lambda x: x.get('total_io_time', 0), reverse=True)[:limit]

                # Calculate totals for the top queries in this database
                total_calls = sum(q.get('calls', 0) for q in sorted_metrics)
                total_time = sum(q.get('total_time', 0) for q in sorted_metrics)
                total_rows = sum(q.get('rows', 0) for q in sorted_metrics)
                total_io_time = sum(q.get('total_io_time', 0) for q in sorted_metrics)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_calls": total_calls,
                        "total_time_ms": total_time,
                        "total_rows": total_rows,
                        "total_io_time_ms": total_io_time,
                        "time_range_minutes": time_range_minutes,
                        "start_time": start_time.isoformat(),
                        "end_time": end_time.isoformat(),
                        "limit": limit
                    }
                }

        return self.format_report_data(
            "M003",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    def generate_k004_temp_bytes_report(self, cluster: str = "local", node_name: str = "node-01",
                                        time_range_minutes: int = 60, limit: int = 100, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate K004 Top Queries by temp bytes written report.

        Per database: the statements that wrote temporary files (hourly top 3 union), each with
        K003's window facts plus its time and temp reads; the database-wide temporary-file
        counters over the same window (reporter/k004.py). Per node: the settings that bound or
        log a spill, with the values stored per role and per database.

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by temp bytes written
        """
        logger.info("Generating K004 Top Queries by temp bytes written report...")
        self._k003_text_cache = None  # this report's sink read (_k003_texts)

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("K004 - No databases found")

        queries_by_db = {}

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60
            metric_name = "pgwatch_pg_stat_statements_temp_bytes_written"

            for db_name in databases:
                logger.info(f"K004: Processing database {db_name} (hourly mode)...")

                per_query, other, timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, metric_name, hours=hours
                )
                spill = self._k004_database_spill(cluster, node_name, db_name, timeline)

                if not per_query and sum(other) == 0 and not (spill.get("bytes") or spill.get("files")):
                    logger.warning(f"K004 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Calculate total temp bytes per query across all hours. A statement in an hour's top 3
                # with no temp bytes in the window (a quiet hour ranks zeros) did not spill.
                query_totals = []
                for queryid, hourly_values in per_query.items():
                    total_bytes = sum(hourly_values)
                    if total_bytes <= 0:
                        continue
                    query_totals.append({
                        "queryid": queryid,
                        "total_temp_bytes": total_bytes,
                        "hourly_temp_bytes": hourly_values
                    })

                # Sort by total_temp_bytes (descending) and limit to top N
                sorted_metrics = sorted(query_totals, key=lambda x: x.get('total_temp_bytes', 0), reverse=True)[:limit]

                # Per statement, over the same hourly window: calls, time, rows, buffers, WAL, temp
                # reads, and its text, so a reader gets per-call figures and tells our monitoring apart.
                window = self._k003_window_facts(cluster, node_name, db_name,
                                                 [q['queryid'] for q in sorted_metrics], timeline,
                                                 metrics=K004_WINDOW_METRICS)
                for q in sorted_metrics:
                    q.update(window["per_query"].get(q['queryid'], {}))

                # Calculate totals
                total_bytes = sum(q.get('total_temp_bytes', 0) for q in sorted_metrics) + sum(other)

                summary = {
                    "queries_returned": len(sorted_metrics),
                    "total_temp_bytes": total_bytes,
                    "total_temp_bytes_tracked_queries": sum(q.get('total_temp_bytes', 0) for q in sorted_metrics),
                    "total_temp_bytes_other": sum(other),
                    "time_range_hours": hours,
                    "hourly_timestamps": timeline,
                    "limit": limit,
                    **window["summary"],
                }
                if spill:  # readings, or why there are none
                    summary["database_temp"] = spill
                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_temp_bytes_hourly": other,
                    "summary": summary,
                }
        else:
            # Fallback for sub-hourly (not typically needed)
            pass

        report = self.format_report_data(
            "K004",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )
        node = (report.get("results") or {}).get(node_name)
        if isinstance(node, dict):
            node.update(self._k004_settings(cluster, node_name))
        return report

    def _k004_database_spill(self, cluster: str, node_name: str, db_name: str,
                             timeline: List[int]) -> Dict[str, Any]:
        """pg_stat_database's temporary files and bytes of one database over the hourly window
        (reporter/k004.counter_hours): total, per hour, busiest five minutes; the bytes also per second every
        10 minutes (``rate_10m``). Empty when monitoring
        has fewer than two readings (not known, never zero)."""
        if not timeline:
            return {}
        _esc = self._escape_promql_label
        where = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'
        start, end = datetime.fromtimestamp(timeline[0] - 3600), datetime.fromtimestamp(timeline[-1])
        out: Dict[str, Any] = {}
        for key, metric in (("bytes", "pgwatch_db_stats_temp_bytes"), ("files", "pgwatch_db_stats_temp_files")):
            try:
                series = self.query_range(f"{metric}{{{where}}}", start, end, step=f"{k004_facts.STEP_S}s")
            except Exception as e:  # one failed metric must not lose the report
                logger.warning(f"K004 database {key} failed ({db_name}): {e}")
                continue
            # The bytes also every 10 minutes: CheckupLoop draws its K004-S2 chart from them (platform-all#1361).
            window = k004_facts.counter_hours(series, timeline, per_10m=key == "bytes")
            if window:
                out[key] = window
            else:  # query_range answers [] on an error too: not known, never zero
                out[f"{key}_error"] = "monitoring has fewer than two readings of the counter in the window"
        return out

    def _k004_settings(self, cluster: str, node_name: str) -> Dict[str, Any]:
        """The node's spill settings with their context and stored role/database values, read from the
        node (reporter/k004.node_facts); without the node, the values monitoring has (no context)."""
        conn_str, password_url = self._node_source(cluster, node_name)
        out = k004_facts.node_facts(
            conn_str, **({"opener": a005_facts.make_opener(password_url)} if password_url else {}))
        if out.get("settings"):
            return out
        _esc = self._escape_promql_label
        names = "|".join(n.replace(".", "[.]") for n in k004_facts.SETTINGS)  # no backslash in a PromQL string
        where = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        try:  # both label forms, as the version reader (older pgwatch configs keep the tag_ prefix)
            settings, disagree = k004_facts.settings_from_monitoring(self.query_instant(
                f'last_over_time(pgwatch_settings_configured{{{where}, setting_name=~"{names}"}}[3h]) or '
                f'last_over_time(pgwatch_settings_configured{{{where}, tag_setting_name=~"{names}"}}[3h])'))
        except Exception as e:
            settings, disagree = {}, []
            logger.warning(f"K004 settings failed: {e}")
        if settings:
            out["settings"] = settings
        if disagree:
            out["settings_error"] = "; ".join(x for x in (out.get("settings_error"), (
                "monitoring has more than one value of " + ", ".join(disagree)
                + " (a database's own value, or a change in the last 3 hours)")) if x)
        elif not settings:
            out.setdefault("settings_error", "monitoring has no reading of these settings")
        return out

    def generate_k005_wal_bytes_report(self, cluster: str = "local", node_name: str = "node-01",
                                       time_range_minutes: int = 60, limit: int = 100, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate K005 Top queries by WAL generation report.

        Per database: the statements that wrote WAL (hourly top 3 union, zero rows dropped), each with
        K003's window facts plus its full-page images and WAL records. Per node, over the same window
        (reporter/k005.py): the server's WAL, each database's size at the start and the end,
        checkpoints, the archiver, the pg_wal directory, the most-updated tables and their HOT share,
        WAL-write wait samples; from the node, the WAL settings with their context, the replication
        slots and the indexes of the most-updated tables.

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by WAL bytes generated
        """
        logger.info("Generating K005 Top Queries by WAL generation report...")
        self._k003_text_cache = None  # this report's sink read (_k003_texts)

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("K005 - No databases found")

        queries_by_db = {}
        timeline: List[int] = []

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60
            metric_name = "pgwatch_pg_stat_statements_wal_bytes"

            for db_name in databases:
                logger.info(f"K005: Processing database {db_name} (hourly mode)...")

                per_query, other, db_timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, metric_name, hours=hours
                )
                timeline = timeline or db_timeline

                if not per_query and sum(other) == 0:
                    logger.warning(f"K005 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Calculate total WAL bytes per query across all hours. A statement in an hour's top 3 with
                # no WAL in the window (a quiet hour ranks zeros) wrote none.
                query_totals = []
                for queryid, hourly_values in per_query.items():
                    total_bytes = sum(hourly_values)
                    if total_bytes <= 0:
                        continue
                    query_totals.append({
                        "queryid": queryid,
                        "total_wal_bytes": total_bytes,
                        "hourly_wal_bytes": hourly_values
                    })

                # Sort by total_wal_bytes (descending) and limit to top N
                sorted_metrics = sorted(query_totals, key=lambda x: x.get('total_wal_bytes', 0), reverse=True)[:limit]

                # Per statement, over the same hourly window: calls, time, rows, buffers, full-page images and
                # WAL records, and its text, so a reader gets per-call figures and tells our monitoring apart.
                window = self._k003_window_facts(cluster, node_name, db_name,
                                                 [q['queryid'] for q in sorted_metrics], db_timeline,
                                                 metrics=K005_WINDOW_METRICS)
                for q in sorted_metrics:
                    q.update(window["per_query"].get(q['queryid'], {}))

                # Calculate totals
                total_bytes = sum(q.get('total_wal_bytes', 0) for q in sorted_metrics) + sum(other)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_wal_bytes_hourly": other,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_wal_bytes": total_bytes,
                        "total_wal_bytes_tracked_queries": sum(q.get('total_wal_bytes', 0) for q in sorted_metrics),
                        "total_wal_bytes_other": sum(other),
                        "time_range_hours": hours,
                        "hourly_timestamps": db_timeline,
                        "limit": limit,
                        **window["summary"],
                        **self._k005_statement_totals(cluster, node_name, db_name, db_timeline),
                    }
                }
            if not timeline:  # no database answered: the server facts still get the same window
                timeline = self._run_timeline(hours)
        else:
            # Fallback for sub-hourly (not typically needed)
            pass

        report = self.format_report_data(
            "K005",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )
        node = (report.get("results") or {}).get(node_name)
        if isinstance(node, dict) and timeline:
            node.update(self._k005_server(cluster, node_name, databases, timeline))
        return report

    def _k005_statement_totals(self, cluster: str, node_name: str, db_name: str,
                               timeline: List[int]) -> Dict[str, Any]:
        """All exported statements' WAL, full-page images and records of one database over the window (not only
        the top rows): the statements' share of the server's WAL (K005-O3) and of its records (K005-O5)."""
        if not timeline:
            return {}
        _esc = self._escape_promql_label
        f_all = f'{{cluster="{_esc(cluster)}",node_name="{_esc(node_name)}",datname="{_esc(db_name)}"}}'
        start, end = datetime.fromtimestamp(timeline[0]), datetime.fromtimestamp(timeline[-1])
        out: Dict[str, Any] = {}
        for key, metric in (("statements_wal_fpi", "pgwatch_pg_stat_statements_wal_fpi"),
                            ("statements_wal_records", "pgwatch_pg_stat_statements_wal_records")):
            try:
                result = self.query_range(f"sum(increase({metric}{f_all}[1h]))", start, end, step="3600s")
            except Exception as e:  # one failed metric must not lose the report
                logger.warning(f"K005 {key} failed ({db_name}): {e}")
                continue
            values = list(self._to_series_map(result).get("__single__", {}).values())
            if values:
                out[key] = sum(values)
        return out

    def _k005_server(self, cluster: str, node_name: str, databases: List[str],
                     timeline: List[int]) -> Dict[str, Any]:
        """The node's WAL facts over the hourly window `timeline` (reporter/k005.py). Each fact is read on its own:
        one that fails is "<key>_error", the others go on."""
        _esc = self._escape_promql_label
        node = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        start, end = datetime.fromtimestamp(timeline[0] - 3600), datetime.fromtimestamp(timeline[-1])
        step = f"{k005_facts.STEP_S}s"
        out: Dict[str, Any] = {"window_start": datetime.fromtimestamp(timeline[0] - 3600, tz=timezone.utc).isoformat(),
                               "window_end": datetime.fromtimestamp(timeline[-1], tz=timezone.utc).isoformat()}
        none = "monitoring has fewer than two readings in the window"

        def _range(expr: str, key: str, step_s: str = step,
                   first: Optional[datetime] = None) -> Optional[List[Dict[str, Any]]]:
            try:
                return self.query_range(expr, first or start, end, step=step_s)
            except Exception as e:
                logger.warning(f"K005 {key} failed: {e}")
                out[f"{key}_error"] = str(e)[:200]
                return None

        # The server's WAL: the rise of the WAL position (K005-O1), also per second every 10 minutes: CheckupLoop
        # draws its K005-S2 chart from it (the live query max by node of rate()[10m], platform-all#1364).
        series = _range(f"pgwatch_wal_xlog_location_b{{{node}}}", "wal")
        if series is not None:
            wal = k005_facts.window_counter(series, timeline, per_10m=True)
            if wal:
                peak = k005_facts.peak_span(series)
                if peak:
                    wal["peak_15m"] = peak
                out["wal"] = wal
            else:
                out["wal_error"] = none

        # Each database's size at the start and the end (K005-O2): net growth, not bytes changed.
        series = _range(f"max by (datname) (pgwatch_db_size_size_b{{{node}}})", "database_sizes")
        if series is not None:
            sizes = {}
            for item in series:
                db = (item.get("metric") or {}).get("datname")
                ends = k005_facts.gauge_ends([item]) if db else None
                if ends:
                    sizes[db] = ends
            if sizes:
                out["database_sizes"] = sizes
            else:
                out["database_sizes_error"] = "monitoring has no database size reading in the window"

        # Checkpoints timed and requested (K005-O5): pg_stat_checkpointer (17+), else pg_stat_bgwriter.
        checkpoints = {}
        for key, names in (("timed", ("pgwatch_checkpointer_num_timed", "pgwatch_bgwriter_checkpoints_timed")),
                           ("requested", ("pgwatch_checkpointer_num_requested", "pgwatch_bgwriter_checkpoints_req"))):
            for metric in names:
                series = _range(f"{metric}{{{node}}}", f"checkpoints_{key}")
                window = k005_facts.window_counter(series or [], timeline)
                if window:
                    checkpoints[key] = window
                    out.pop(f"checkpoints_{key}_error", None)
                    break
            else:
                out.setdefault(f"checkpoints_{key}_error", none)
        if checkpoints:
            out["checkpoints"] = checkpoints

        # The archiver (K005-O7): segments archived, failures, the longest time since an archived segment.
        archiver: Dict[str, Any] = {}
        series = _range(f"pgwatch_archive_lag_archived_count{{{node}}}", "archiver")
        if series:
            archiver["segment_bytes"] = k005_facts.segment_bytes(series)
            archived = k005_facts.window_counter(series, timeline)
            if archived:
                archiver["archived"] = archived
            else:
                out.setdefault("archiver_error", none)
        series = _range(f"pgwatch_archive_lag_failed_count{{{node}}}", "archiver_failed")
        failed = k005_facts.window_counter(series or [], timeline)
        if failed:
            archiver["failed"] = failed
        else:
            out.setdefault("archiver_failed_error", none)
        series = _range(f"pgwatch_archive_lag_seconds_since_archive{{{node}}}", "archiver_gap")
        gap = k005_facts.gauge_max(series or [])
        if gap:
            archiver["longest_gap_s"] = gap["max"]
            archiver["longest_gap_at"] = gap["max_at"]
        else:
            out.setdefault("archiver_gap_error", "monitoring has no archiver reading in the window")
        archiver = {k: v for k, v in archiver.items() if v is not None}
        if archiver:
            out["archiver"] = archiver
        else:
            out.setdefault("archiver_error", "monitoring has no archiver reading in the window")

        # The pg_wal directory (K005-O6, howto 0031).
        series = _range(f"max(pgwatch_pg_wal_size_bytes{{{node}}})", "pg_wal")
        pg_wal = k005_facts.gauge_ends(series or [])
        if pg_wal:
            out["pg_wal"] = {"max": pg_wal["max"], "max_at": pg_wal["max_at"], "last": pg_wal["last"]}
        else:  # query_range answers [] on an error too: say why, never leave it out silently
            out.setdefault("pg_wal_error", "monitoring has no pg_wal size reading in the window")

        # WAL-write waits against all session samples (K005-O7).
        series = _range(f'sum by (wait_event) (sum_over_time(pgwatch_wait_events_total{{{node}, '
                        f'wait_event_type!~"{k005_facts.IDLE_WAIT_TYPES}"}}[1h]))', "wal_waits", "3600s",
                        # each point sums the hour before it: from the first hour's end, N points for N hours
                        first=datetime.fromtimestamp(timeline[0]))
        waits = k005_facts.wait_share(series or [])
        if waits:
            out["wal_waits"] = waits
        else:
            out.setdefault("wal_waits_error", "monitoring has no session sample in the window")

        # The most-updated tables over the window and their HOT share (K005-O4).
        tables = self._k005_tables(cluster, node_name, timeline, start, end, out)
        if tables:
            out["tables"] = tables

        # From the node: settings with context, slots, the top tables' indexes.
        conn_str, password_url = self._node_source(cluster, node_name)
        from_node = k005_facts.node_facts(
            conn_str, tables, **({"opener": a005_facts.make_opener(password_url)} if password_url else {}))
        indexes = from_node.pop("indexes", None) or {}
        for table in tables:
            found = indexes.get(f'{table["schema"]}.{table["table"]}')
            if found is not None:
                table["indexes"] = found
        out.update(from_node)
        if not out.get("settings"):
            names = "|".join(k005_facts.SETTINGS)
            try:
                settings = k005_facts.settings_from_monitoring(self.query_instant(
                    f'last_over_time(pgwatch_settings_configured{{{node}, setting_name=~"{names}"}}[3h]) or '
                    f'last_over_time(pgwatch_settings_configured{{{node}, tag_setting_name=~"{names}"}}[3h])'))
            except Exception as e:
                settings = {}
                logger.warning(f"K005 settings failed: {e}")
            if settings:
                out["settings"] = settings
                out.pop("settings_error", None)
            else:
                out.setdefault("settings_error", "monitoring has no reading of these settings")
        return out

    def _k005_tables(self, cluster: str, node_name: str, timeline: List[int], start: datetime, end: datetime,
                     out: Dict[str, Any]) -> List[Dict[str, Any]]:
        """The TOP_TABLES tables with the most updates in the window: updates, HOT updates, inserts, deletes
        (each the counter's rise, merged over the series a size-label change starts), and the table's size."""
        _esc = self._escape_promql_label
        node = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        seconds = int(timeline[-1] - timeline[0] + 3600)
        try:
            # pgwatch sums the tables past its top 100 into schema "$other$": not a table. Ranked at the
            # window's end, as the counters are read.
            def ranking(at: str) -> str:
                return (f"topk({k005_facts.TABLE_CANDIDATES}, sum by (datname, schema, table_name) "
                        f"(increase(pgwatch_table_stats_n_tup_upd{{{node}, schema!=\"$other$\"}}[{seconds}s]{at})) > 0)")
            ranked = self._instant_at(ranking(""), timeline[-1], vm_query=ranking(f" @ {int(timeline[-1])}"))
        except Exception as e:
            out["tables_error"] = str(e)[:200]
            return []
        candidates = []
        for item in ((ranked or {}).get("data") or {}).get("result") or []:
            m = item.get("metric") or {}
            if m.get("datname") and m.get("schema") and m.get("table_name"):
                candidates.append((m["datname"], m["schema"], m["table_name"]))
        if not candidates:  # [] on an error too: say why, never leave it out silently
            out.setdefault("tables_error", "no table was updated in the window, or monitoring has no table reading")
        tables = []
        for db, schema, table in candidates:
            where = (f'{node}, datname="{_esc(db)}", schema="{_esc(schema)}", table_name="{_esc(table)}"')
            entry: Dict[str, Any] = {"database": db, "schema": schema, "table": table}
            for key, column in (("updates", "n_tup_upd"), ("hot_updates", "n_tup_hot_upd"),
                                ("inserts", "n_tup_ins"), ("deletes", "n_tup_del")):
                try:
                    series = self.query_range(f"pgwatch_table_stats_{column}{{{where}}}", start, end,
                                              step=f"{k005_facts.STEP_S}s")
                except Exception as e:
                    logger.warning(f"K005 table {key} failed ({schema}.{table}): {e}")
                    continue
                window = k005_facts.window_counter(series, timeline)
                if window:
                    entry[key] = window["total"]
            try:
                size = self.query_range(f"max(pgwatch_table_stats_total_relation_size_b{{{where}}})", start, end,
                                        step="3600s")
                ends = k005_facts.gauge_ends(size)
                if ends:
                    entry["total_bytes"] = ends["last"]
            except Exception as e:
                logger.warning(f"K005 table size failed ({schema}.{table}): {e}")
            if entry.get("updates"):
                tables.append(entry)
        if candidates and not tables:  # every per-table read came back empty ([] on an error too)
            out.setdefault("tables_error", "monitoring has no update reading for the ranked tables in the window")
        tables.sort(key=lambda t: t["updates"], reverse=True)
        return tables[:k005_facts.TOP_TABLES]

    # ── K006–K008 facts and the chart data (postgresai#534, reporter/kblocks.py) ──────────────────

    def _run_timeline(self, hours: int = 24) -> List[int]:
        """This run's hourly timeline (each stamp the end of its hour), ending at `_run_window_end`."""
        return self._build_timeline(self._run_window_end(), hours, 3600)[1]

    def _instant_at(self, query: str, at: int, vm_query: Optional[str] = None) -> Dict[str, Any]:
        """An instant query evaluated at `at`, not at the time of the call. pgai-mon evaluates `query`
        at that time (its PromQL subset has no `@` modifier); VictoriaMetrics gets `vm_query`, by
        default `query` with the `@` modifier."""
        if self.mon:
            return self.mon.query_instant(query, at=int(at))
        return self.query_instant(vm_query if vm_query is not None else f"{query} @ {int(at)}")

    def _kblocks_settings(self, cluster: str, node_name: str, timeline: List[int]) -> Dict[str, Any]:
        """block_size and track_io_timing from monitoring at the window's end, and whether
        track_io_timing changed within it (kblocks.settings_facts)."""
        _esc = self._escape_promql_label
        where = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        end = timeline[-1]

        def latest(lookback: str) -> Dict[str, Any]:
            # Each value is its own series (setting_value is a label): the time of each series' last reading
            # tells the value now from one it replaced within the lookback. Older pgwatch configs keep the
            # tag_ prefix on the label (as K004 and K005 read it).
            parts = [f'tlast_over_time(pgwatch_settings_configured{{{where}, {label}=~"{kblocks_facts.SETTING_PATTERN}"}}'
                     f'[{lookback}])' for label in ("setting_name", "tag_setting_name")]
            return self._instant_at(" or ".join(parts), end,
                                    vm_query=" or ".join(f"{part} @ {int(end)}" for part in parts))

        return kblocks_facts.settings_facts(latest("3h"), latest(f"{len(timeline)}h"))

    def _kblocks_hourly_calls(self, cluster: str, node_name: str, db_name: str, queryids: List[str],
                              timeline: List[int]) -> Dict[str, List[Optional[float]]]:
        """Each statement's calls per hour of the window (None for an hour it was not exported)."""
        if not queryids or not timeline:
            return {}
        _esc = self._escape_promql_label
        f_q = (f'{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}", '
               f'queryid=~"{self._build_qid_regex(queryids)}"}}')
        try:
            result = self.query_range(f"sum by (queryid) (increase(pgwatch_pg_stat_statements_calls{f_q}[1h]))",
                                      datetime.fromtimestamp(timeline[0]), datetime.fromtimestamp(timeline[-1]),
                                      step="3600s")
        except Exception as e:  # one failed metric must not lose the report
            logger.warning(f"K006-K008 hourly calls failed ({db_name}): {e}")
            return {}
        series = self._to_series_map(result)
        return {qid: kblocks_facts.hourly_values(series[qid], timeline) for qid in queryids if qid in series}

    def _kblocks_database(self, cluster: str, node_name: str, db_name: str,
                          timeline: List[int]) -> Dict[str, Any]:
        """The database over the window: block reads and hits (pg_stat_database, per hour), its size at
        the window's end, and when its statistics were last reset (None: never). A fact that cannot be
        read is "<key>_error" with its reason."""
        _esc = self._escape_promql_label
        where = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}", datname="{_esc(db_name)}"'
        out: Dict[str, Any] = {}
        start, end = datetime.fromtimestamp(timeline[0] - 3600), datetime.fromtimestamp(timeline[-1])
        blocks: Dict[str, Any] = {}
        for key, metric in (("read", "pgwatch_db_stats_blks_read"), ("hit", "pgwatch_db_stats_blks_hit")):
            try:
                series = self.query_range(f"{metric}{{{where}}}", start, end, step=f"{k004_facts.STEP_S}s")
            except Exception as e:
                logger.warning(f"K006-K008 {metric} failed ({db_name}): {e}")
                series = []
            window = k004_facts.counter_hours(series, timeline)
            if window is None:  # query_range answers [] on an error too: not known, never zero
                blocks[f"{key}_error"] = kblocks_facts.NO_COUNTER
            else:
                blocks[key] = window
        out["database_blocks"] = blocks
        size = self._instant_at(f"max(last_over_time(pgwatch_db_size_size_b{{{where}}}[3h]))", timeline[-1])
        rows = (size.get("data") or {}).get("result") or [] if size.get("status") == "success" else None
        if rows:
            out["database_size_bytes"] = float(rows[0]["value"][1])
        else:
            out["database_size_error"] = ("the monitoring query failed" if rows is None
                                          else "monitoring has no size for this database")
        failed = True
        node_sel = f'cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"'
        for db_label in ("database_name", "datname"):  # pgwatch labels it database_name; older sinks datname
            reset = self._instant_at(
                f'last_over_time(pgwatch_stats_reset_stats_reset_epoch{{{node_sel}, {db_label}="{_esc(db_name)}"}}'
                f'[{len(timeline)}h])', timeline[-1])  # the window: the same span as the readings that prove collection
            if reset.get("status") != "success":
                continue
            failed = False
            found = (reset.get("data") or {}).get("result") or []
            if found:
                epoch = float(found[0]["value"][1])
                out["stats_reset"] = datetime.fromtimestamp(epoch, timezone.utc).isoformat() if epoch > 0 else None
                break
        if not failed and "stats_reset" not in out:
            # The metric has a row only after a reset, and like db_stats and db_size only for the database a
            # source connects to: no row is "never reset" only where this database's own pg_stat_database
            # readings are collected; otherwise it cannot be told apart from "not collected".
            if "read" in blocks or "hit" in blocks or "database_size_bytes" in out:
                out["stats_reset"] = None
            else:
                out["stats_reset_error"] = ("monitoring has no statistics of this database (pgwatch reads "
                                            "pg_stat_database of the database it connects to)")
        elif failed:
            out["stats_reset_error"] = "the monitoring query failed"
        return out

    def _kblocks_rows(self, cluster: str, node_name: str, db_name: str, rows: List[Dict[str, Any]],
                      timeline: List[int], metrics: Dict[str, str], timing: Optional[bool]) -> Dict[str, Any]:
        """Adds K003's window facts (with `metrics`) and the calls per hour to each row; returns the
        summary facts of the database (K003's window summary and `_kblocks_database`)."""
        qids = [q["queryid"] for q in rows]
        if timing is not True:  # off, or not known: no read time a reader could take for zero
            metrics = {key: metric for key, metric in metrics.items() if key != "blk_read_time_ms"}
        window = self._k003_window_facts(cluster, node_name, db_name, qids, timeline, metrics=metrics)
        hourly = self._kblocks_hourly_calls(cluster, node_name, db_name, qids, timeline)
        for q in rows:
            q.update(window["per_query"].get(q["queryid"], {}))
            if q["queryid"] in hourly:
                q["hourly_calls"] = hourly[q["queryid"]]
        summary = {**window["summary"], **self._kblocks_database(cluster, node_name, db_name, timeline)}
        if qids and not hourly:  # a ranked statement always has calls: no series at all is a failed query
            summary["hourly_calls_error"] = "the monitoring query failed or answered no series"
        return summary

    def _a005_database_sizes(self, cluster: str, node_name: str, timeline: List[int]) -> Dict[str, Any]:
        """Each monitored database's size in bytes at the run window's end (pgwatch_db_size_size_b), for
        CheckupLoop's size chart from the file (platform-all#1306): {"database_sizes": {db: bytes}}, or
        {"database_sizes_error": reason}. Several series of one database (a source rename): the largest."""
        _esc = self._escape_promql_label
        reply = self._instant_at(
            f'last_over_time(pgwatch_db_size_size_b{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])',
            timeline[-1])
        if reply.get("status") != "success":
            return {"database_sizes_error": "the monitoring query failed"}
        sizes: Dict[str, float] = {}
        for item in (reply.get("data") or {}).get("result") or []:
            db = str((item.get("metric") or {}).get("datname") or "")
            try:
                value = float((item.get("value") or [None, None])[1])
            except (TypeError, ValueError):
                continue
            if db:
                sizes[db] = max(sizes.get(db, value), value)
        if not sizes:
            return {"database_sizes_error": "monitoring has no database size for this node"}
        return {"database_sizes": dict(sorted(sizes.items()))}

    def _kblocks_node(self, cluster: str, node_name: str, timeline: List[int]) -> Dict[str, Any]:
        """The node's deadlocks per database over this run's window, with the hours its ``hourly``
        lists count (``hourly_timestamps``, the end of each; platform-all#1306: a K node without
        statement data has no summary stamps). Cached per node: the same in A005 and K006–K008."""
        key = ("deadlocks", str(cluster), str(node_name), timeline[0], timeline[-1])
        cache = self.__dict__.setdefault("_chart_cache", {})
        if key not in cache:
            _esc = self._escape_promql_label
            try:
                series = self.query_range(
                    f'pgwatch_db_stats_deadlocks{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}',
                    datetime.fromtimestamp(timeline[0] - 3600), datetime.fromtimestamp(timeline[-1]),
                    step=f"{k004_facts.STEP_S}s")
            except Exception as e:
                logger.warning(f"Deadlocks for the chart data failed ({node_name}): {e}")
                series = []
            found = kblocks_facts.deadlocks_by_database(series, timeline)
            cache[key] = ({"deadlocks": found, "hourly_timestamps": list(timeline)} if found else
                          {"deadlocks_error": kblocks_facts.NO_COUNTER})
        return dict(cache[key])

    def _attach_scrape_targets(self, report: Dict[str, Any], cluster: Optional[str] = None) -> Dict[str, Any]:
        """The report with the monitoring stack's scrape targets at the window's end (once per run and
        cluster; a target labelled with another cluster is left out)."""
        cache = self.__dict__.setdefault("_chart_cache", {})
        key = ("scrape_targets", str(cluster))
        if key not in cache:
            # pgai-mon's `up` is one series per source with no cluster label: the sources file says
            # which of them belong to another cluster.
            other = ({src["name"] for src in read_sources(self.sources_path)
                      if src.get("name") and src.get("cluster") not in (None, "", cluster)}
                     if self.mon and cluster is not None else set())
            cache[key] = kblocks_facts.scrape_targets(self._instant_at("up", self._run_window_end()), cluster,
                                                      other)
        targets, reason = cache[key]
        report.pop("scrape_targets", None)
        report.pop("scrape_targets_error", None)
        if targets is not None:
            report["scrape_targets"] = targets
        else:
            report["scrape_targets_error"] = reason
        return report

    def generate_k006_shared_read_report(self, cluster: str = "local", node_name: str = "node-01",
                                         time_range_minutes: int = 60, limit: int = 100, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate K006 Top Queries by shared blocks read report.

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by shared blocks read
        """
        logger.info("Generating K006 Top Queries by shared blocks read report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("K006 - No databases found")

        queries_by_db = {}
        # Node facts first: whether the read time can be trusted decides K006's row keys (postgresai#534).
        run_timeline = self._run_timeline(max(1, time_range_minutes // 60))
        node_settings = self._kblocks_settings(cluster, node_name, run_timeline)
        timing = kblocks_facts.timing_on(node_settings.get("settings") or {})
        self._k003_text_cache = None  # this report's sink read (_k003_texts)

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60
            metric_name = "pgwatch_pg_stat_statements_shared_bytes_read_total"

            for db_name in databases:
                logger.info(f"K006: Processing database {db_name} (hourly mode)...")

                per_query, other, timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, metric_name, hours=hours
                )

                if not per_query and sum(other) == 0:
                    logger.warning(f"K006 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Calculate total shared read bytes per query across all hours
                query_totals = []
                for queryid, hourly_values in per_query.items():
                    total_bytes = sum(hourly_values)
                    query_totals.append({
                        "queryid": queryid,
                        "total_shared_read_bytes": total_bytes,
                        "hourly_shared_read_bytes": hourly_values
                    })

                # Sort by total_shared_read_bytes (descending) and limit to top N
                sorted_metrics = sorted(query_totals, key=lambda x: x.get('total_shared_read_bytes', 0), reverse=True)[:limit]

                # Calculate totals
                total_bytes = sum(q.get('total_shared_read_bytes', 0) for q in sorted_metrics) + sum(other)

                # Per statement, over the same hourly window: K003's facts, its time and read time,
                # its calls per hour; per database: blocks read and hit, size, last statistics reset.
                database_facts = self._kblocks_rows(cluster, node_name, db_name, sorted_metrics, timeline,
                                                    K006_WINDOW_METRICS, timing)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_shared_read_bytes_hourly": other,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_shared_read_bytes": total_bytes,
                        "total_shared_read_bytes_tracked_queries": sum(q.get('total_shared_read_bytes', 0) for q in sorted_metrics),
                        "total_shared_read_bytes_other": sum(other),
                        "time_range_hours": hours,
                        "hourly_timestamps": timeline,
                        "limit": limit,
                        **database_facts,
                    }
                }
        else:
            # Fallback for sub-hourly (not typically needed)
            pass

        report = self.format_report_data(
            "K006",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )
        node = (report.get("results") or {}).get(node_name)
        if isinstance(node, dict):
            node.update(node_settings)
            node.update(self._kblocks_node(cluster, node_name, run_timeline))
        return self._attach_scrape_targets(report, cluster)

    def generate_k007_shared_hit_report(self, cluster: str = "local", node_name: str = "node-01",
                                        time_range_minutes: int = 60, limit: int = 100, use_hourly: bool = True) -> Dict[str, Any]:
        """
        Generate K007 Top Queries by shared blocks hit report.

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by shared blocks hit
        """
        logger.info("Generating K007 Top Queries by shared blocks hit report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("K007 - No databases found")

        queries_by_db = {}
        # Node facts: `settings` for the file (postgresai#534); `timing` matters only for K006's read time.
        run_timeline = self._run_timeline(max(1, time_range_minutes // 60))
        node_settings = self._kblocks_settings(cluster, node_name, run_timeline)
        timing = kblocks_facts.timing_on(node_settings.get("settings") or {})
        self._k003_text_cache = None  # this report's sink read (_k003_texts)

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60
            metric_name = "pgwatch_pg_stat_statements_shared_bytes_hit_total"

            for db_name in databases:
                logger.info(f"K007: Processing database {db_name} (hourly mode)...")

                per_query, other, timeline = self._get_hourly_topk_pgss_data(
                    cluster, node_name, db_name, metric_name, hours=hours
                )

                if not per_query and sum(other) == 0:
                    logger.warning(f"K007 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                # Calculate total shared hit bytes per query across all hours
                query_totals = []
                for queryid, hourly_values in per_query.items():
                    total_bytes = sum(hourly_values)
                    query_totals.append({
                        "queryid": queryid,
                        "total_shared_hit_bytes": total_bytes,
                        "hourly_shared_hit_bytes": hourly_values
                    })

                # Sort by total_shared_hit_bytes (descending) and limit to top N
                sorted_metrics = sorted(query_totals, key=lambda x: x.get('total_shared_hit_bytes', 0), reverse=True)[:limit]

                # Calculate totals
                total_bytes = sum(q.get('total_shared_hit_bytes', 0) for q in sorted_metrics) + sum(other)

                # Per statement, over the same hourly window: K003's facts, its time,
                # its calls per hour; per database: blocks read and hit, size, last statistics reset.
                database_facts = self._kblocks_rows(cluster, node_name, db_name, sorted_metrics, timeline,
                                                    K007_WINDOW_METRICS, timing)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_shared_hit_bytes_hourly": other,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_shared_hit_bytes": total_bytes,
                        "total_shared_hit_bytes_tracked_queries": sum(q.get('total_shared_hit_bytes', 0) for q in sorted_metrics),
                        "total_shared_hit_bytes_other": sum(other),
                        "time_range_hours": hours,
                        "hourly_timestamps": timeline,
                        "limit": limit,
                        **database_facts,
                    }
                }
        else:
            # Fallback for sub-hourly (not typically needed)
            pass

        report = self.format_report_data(
            "K007",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )
        node = (report.get("results") or {}).get(node_name)
        if isinstance(node, dict):
            node.update(node_settings)
            node.update(self._kblocks_node(cluster, node_name, run_timeline))
        return self._attach_scrape_targets(report, cluster)

    def generate_k008_shared_hit_read_report(
        self,
        cluster: str = "local",
        node_name: str = "node-01",
        time_range_minutes: int = 60,
        limit: int = 100,
        use_hourly: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate K008 Top Queries by shared blocks (hit + read) report.

        Notes:
        - Our hourly topk utility (`_get_hourly_topk_pgss_data`) can only rank by a single metric.
          Here we fetch hit and read separately and then combine them in Python (similar to K003).

        Args:
            cluster: Cluster name
            node_name: Node name
            time_range_minutes: Time range in minutes for metrics collection (used when use_hourly=False)
            limit: Number of top queries to return (default: 100)
            use_hourly: Use hourly topk aggregation logic (default: True)

        Returns:
            Dictionary containing top queries sorted by (shared hit + shared read) bytes
        """
        logger.info("Generating K008 Top Queries by shared blocks (hit + read) report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("K008 - No databases found")

        queries_by_db: Dict[str, Any] = {}
        # Node facts: `settings` for the file (postgresai#534); `timing` matters only for K006's read time.
        run_timeline = self._run_timeline(max(1, time_range_minutes // 60))
        node_settings = self._kblocks_settings(cluster, node_name, run_timeline)
        timing = kblocks_facts.timing_on(node_settings.get("settings") or {})
        self._k003_text_cache = None  # this report's sink read (_k003_texts)

        if use_hourly and time_range_minutes >= 60:
            # Use hourly topk aggregation
            hours = time_range_minutes // 60

            hit_metric = "pgwatch_pg_stat_statements_shared_bytes_hit_total"
            read_metric = "pgwatch_pg_stat_statements_shared_bytes_read_total"

            for db_name in databases:
                logger.info(f"K008: Processing database {db_name} (hourly mode)...")

                per_query, other, timeline = self._get_hourly_topk_pgss_data_sum2(
                    cluster,
                    node_name,
                    db_name,
                    hit_metric,
                    read_metric,
                    hours=hours,
                )

                if not per_query and sum(other) == 0:
                    logger.warning(f"K008 - No query metrics returned for database {db_name}")
                    continue  # Skip databases with no data

                query_totals = []
                for queryid, hourly_total_bytes in per_query.items():
                    total_bytes = sum(hourly_total_bytes)
                    query_totals.append(
                        {
                            "queryid": queryid,
                            "total_shared_hit_read_bytes": total_bytes,
                            "hourly_shared_hit_read_bytes": hourly_total_bytes,
                        }
                    )

                # Sort by total_shared_hit_read_bytes (descending) and limit to top N
                sorted_metrics = sorted(
                    query_totals, key=lambda x: x.get("total_shared_hit_read_bytes", 0), reverse=True
                )[:limit]

                tracked_total = sum(q.get("total_shared_hit_read_bytes", 0) for q in sorted_metrics)
                other_total = sum(other)
                total_bytes = tracked_total + other_total

                # Per statement, over the same hourly window: K003's facts, its time,
                # its calls per hour; per database: blocks read and hit, size, last statistics reset.
                database_facts = self._kblocks_rows(cluster, node_name, db_name, sorted_metrics, timeline,
                                                    K008_WINDOW_METRICS, timing)

                queries_by_db[db_name] = {
                    "top_queries": sorted_metrics,
                    "other_shared_hit_read_bytes_hourly": other,
                    "summary": {
                        "queries_returned": len(sorted_metrics),
                        "total_shared_hit_read_bytes": total_bytes,
                        "total_shared_hit_read_bytes_tracked_queries": tracked_total,
                        "total_shared_hit_read_bytes_other": other_total,
                        "time_range_hours": hours,
                        "hourly_timestamps": timeline,
                        "limit": limit,
                        **database_facts,
                    },
                }
        else:
            # Fallback for sub-hourly (not typically needed)
            pass

        report = self.format_report_data(
            "K008",
            queries_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )
        node = (report.get("results") or {}).get(node_name)
        if isinstance(node, dict):
            node.update(node_settings)
            node.update(self._kblocks_node(cluster, node_name, run_timeline))
        return self._attach_scrape_targets(report, cluster)

    @staticmethod
    def _n001_hour_count(point: Any, ts_to_hour: Dict[int, int]) -> bool:
        """Whether an N001 (timestamp, value) point is a non-zero count in one of the report's hours."""
        try:
            return float(point[1]) != 0 and int(point[0]) in ts_to_hour
        except (ValueError, TypeError, IndexError):
            return False

    def generate_n001_wait_events_report(self, cluster: str = "local", node_name: str = "node-01",
                                         hours: int = 24) -> Dict[str, Any]:
        """
        Generate N001 Wait Events report with hourly breakdown grouped by wait_event_type and query_id.

        Occurrences are sampled active-session ticks: a backend observed in the same
        wait event on two collection ticks contributes two occurrences. They are not
        distinct wait-event starts.

        Args:
            cluster: Cluster name
            node_name: Node name
            hours: Number of hours to analyze (default: 24)

        Returns:
            Dictionary containing wait events grouped by type and query_id with hourly occurrences
        """
        _esc = self._escape_promql_label
        logger.info("Generating N001 Wait Events report...")

        # Get all databases
        databases = self.get_all_databases(cluster, node_name)

        if not databases:
            logger.warning("N001 - No databases found")

        # Build timeline (the run's window: the same hours as the K reports)
        end_s = self._run_window_end()
        first_bucket_end_s, timeline = self._build_timeline(end_s, hours, step_s=3600)
        range_start_s = first_bucket_end_s - 3600

        wait_events_by_db = {}

        for db_name in databases:
            logger.info(f"N001: Processing database {db_name}...")

            # Query wait events from Prometheus
            # pgwatch_wait_events_total has labels: wait_event_type, wait_event, query_id, datname
            filters = [
                f'cluster="{_esc(cluster)}"',
                f'node_name="{_esc(node_name)}"',
                f'datname="{_esc(db_name)}"'
            ]
            filter_str = '{' + ','.join(filters) + '}'

            # Integrate the raw sparse gauge samples inside each hour before the
            # range query downsamples them. Querying the bare metric at a 1h step
            # asks the TSDB for a last-value rollup and combines sessions observed
            # at different times. The grouped sum below instead returns sampled
            # active-session ticks per query and wait event for each hour.
            metric_name = (
                'sum by (wait_event_type, wait_event, query_id) ('
                f'sum_over_time(pgwatch_wait_events_total{filter_str}[1h])'
                ')'
            )

            try:
                result = self.query_range(metric_name, datetime.fromtimestamp(first_bucket_end_s),
                                        datetime.fromtimestamp(end_s), step="3600s")

                if not result:
                    logger.warning(f"N001 - No wait events data for database {db_name}")
                    continue

                # Build timestamp to hour index map
                ts_to_hour = {ts: idx for idx, ts in enumerate(timeline)}

                # Process results to group by wait_event_type -> query_id with hourly breakdown
                wait_events_grouped = {}

                for series in result:
                    metric = series.get('metric', {})
                    wait_event_type = metric.get('wait_event_type', 'Unknown')
                    wait_event = metric.get('wait_event', 'Unknown')
                    query_id = metric.get('query_id', '0')

                    # Get the values (timestamp, value pairs)
                    values = series.get('values', [])

                    # A series at 0 in every hour of the window (the sampler's own row, counted as 0 at
                    # every scrape, #565) is no wait event and no query: it gets no type or query entry.
                    if not any(self._n001_hour_count(point, ts_to_hour) for point in values):
                        continue

                    # Group by wait_event_type
                    if wait_event_type not in wait_events_grouped:
                        wait_events_grouped[wait_event_type] = {
                            'queries': {},
                            'total_occurrences': 0,
                            'unique_queries': 0
                        }

                    # Add query_id under this wait_event_type
                    if query_id not in wait_events_grouped[wait_event_type]['queries']:
                        wait_events_grouped[wait_event_type]['queries'][query_id] = {
                            'occurrences': 0,
                            'hourly_occurrences': [0] * hours,
                            'wait_events': {}
                        }

                    # Process hourly values
                    for timestamp, value in values:
                        try:
                            count = float(value)
                            if count == 0:
                                continue

                            ts = int(timestamp)
                            if ts not in ts_to_hour:
                                continue

                            hour_idx = ts_to_hour[ts]

                            # Update hourly arrays for query only
                            wait_events_grouped[wait_event_type]['queries'][query_id]['hourly_occurrences'][hour_idx] += int(count)

                            # Track individual wait events
                            if wait_event not in wait_events_grouped[wait_event_type]['queries'][query_id]['wait_events']:
                                wait_events_grouped[wait_event_type]['queries'][query_id]['wait_events'][wait_event] = {
                                    'occurrences': 0
                                }
                            wait_events_grouped[wait_event_type]['queries'][query_id]['wait_events'][wait_event]['occurrences'] += int(count)

                        except (ValueError, TypeError):
                            continue

                # Calculate totals
                for wait_type in wait_events_grouped:
                    for query_id in wait_events_grouped[wait_type]['queries']:
                        query_data = wait_events_grouped[wait_type]['queries'][query_id]
                        query_data['occurrences'] = sum(query_data['hourly_occurrences'])

                    # Calculate total_occurrences from all queries
                    wait_events_grouped[wait_type]['total_occurrences'] = sum(
                        q['occurrences'] for q in wait_events_grouped[wait_type]['queries'].values()
                    )

                # Skip databases with no wait events data
                if not wait_events_grouped:
                    logger.warning(f"N001 - No wait events data for database {db_name}")
                    continue

                # Count unique queries and convert to list
                for wait_type in wait_events_grouped:
                    wait_events_grouped[wait_type]['unique_queries'] = len(wait_events_grouped[wait_type]['queries'])

                    queries_list = []
                    for query_id, data in wait_events_grouped[wait_type]['queries'].items():
                        queries_list.append({
                            'query_id': query_id,
                            'occurrences': data['occurrences'],
                            'hourly_occurrences': data['hourly_occurrences'],
                            'wait_events': data['wait_events']
                        })
                    # Sort by occurrences descending
                    queries_list.sort(key=lambda x: x['occurrences'], reverse=True)
                    wait_events_grouped[wait_type]['queries_list'] = queries_list
                    # Remove the dict version
                    del wait_events_grouped[wait_type]['queries']

                wait_events_by_db[db_name] = {
                    'wait_event_types': wait_events_grouped,
                    'summary': {
                        'time_range_hours': hours,
                        'start_time': datetime.fromtimestamp(range_start_s).isoformat(),
                        'end_time': datetime.fromtimestamp(end_s).isoformat(),
                        'wait_event_types_count': len(wait_events_grouped),
                        'total_occurrences': sum(wt['total_occurrences'] for wt in wait_events_grouped.values()),
                        'hourly_timestamps': timeline,
                        'sampling_semantics': 'sampled_active_session_ticks',
                        'sampling_note': self.WAIT_EVENT_SAMPLING_NOTE
                    }
                }

            except Exception as e:
                logger.error(f"Error querying wait events for database {db_name}: {e}")
                continue

        return self.format_report_data(
            "N001",
            wait_events_by_db,
            node_name,
            postgres_version=self._get_postgres_version_info(cluster, node_name),
        )

    def generate_i001_io_statistics_report(self, cluster: str = "local", node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate I001 I/O Statistics report using pg_stat_io metrics.

        This report collects I/O statistics from the pg_stat_io view (PostgreSQL 16+),
        providing insights into read/write operations by backend type.
        Prometheus samples use last_over_time(...[3h]) to tolerate missed scrapes.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            Dictionary containing I/O statistics information
        """
        logger.info("Generating I001 I/O Statistics report...")

        # Check PostgreSQL version first
        version_info = self._get_postgres_version_info(cluster, node_name)
        major_ver = version_info.get("server_major_ver")
        try:
            pg_major = int(major_ver) if major_ver is not None else 0
        except ValueError:
            pg_major = 0

        # pg_stat_io requires PostgreSQL 16+
        if pg_major < 16:
            found_version = major_ver if major_ver else "unknown"
            logger.warning(f"I001 - pg_stat_io requires PostgreSQL 16+, found version {found_version}")
            return self.format_report_data(
                "I001",
                {
                    "available": False,
                    "min_version_required": "16",
                    "by_backend_type": [],
                    "analysis": {
                        "total_read_mb": 0,
                        "total_write_mb": 0,
                        "total_io_time_ms": 0,
                        "read_hit_ratio_pct": 0,
                        "avg_read_time_ms": None,
                        "avg_write_time_ms": None,
                    },
                    "stats_reset_s": None,
                },
                node_name,
                postgres_version=version_info,
            )

        # Keep this list in sync with metrics.yml::pg_stat_io, checkup.ts::BackendIOStats, and I001 tests.
        # Query pg_stat_io metrics using last_over_time. The 3h lookback tolerates missed scrapes.
        # The metric is collected as pgwatch_pg_stat_io_* with tag_backend_type labels
        io_metrics = [
            "reads", "read_bytes_mb", "read_time_ms",
            "writes", "write_bytes_mb", "write_time_ms",
            "writebacks", "writeback_bytes_mb", "writeback_time_ms",
            "fsyncs", "fsync_time_ms",
            "extends", "extend_bytes_mb", "hits", "evictions", "reuses",
            "stats_reset_s"
        ]

        by_backend_type = {}
        stats_reset_s = None

        for metric_name in io_metrics:
            query = f'last_over_time(pgwatch_pg_stat_io_{metric_name}{{cluster="{cluster}", node_name="{node_name}"}}[3h])'
            try:
                result = self.query_instant(query)
            except Exception as exc:
                logger.warning(f"I001 - Failed to query {metric_name}: {exc}")
                continue

            if result.get('status') == 'success' and result.get('data', {}).get('result'):
                for item in result['data']['result']:
                    backend_type = item['metric'].get('backend_type', item['metric'].get('tag_backend_type', 'unknown'))
                    value = float(item['value'][1]) if item.get('value') else 0

                    if metric_name == "stats_reset_s":
                        # Use the max stats_reset_s value across all backend types without creating a zeroed backend row.
                        if stats_reset_s is None or value > stats_reset_s:
                            stats_reset_s = int(value)
                        continue

                    if backend_type not in by_backend_type:
                        by_backend_type[backend_type] = {
                            "backend_type": backend_type,
                            "reads": 0,
                            "read_bytes_mb": 0,
                            "read_time_ms": 0,
                            "writes": 0,
                            "write_bytes_mb": 0,
                            "write_time_ms": 0,
                            "writebacks": 0,
                            "writeback_bytes_mb": 0,
                            "writeback_time_ms": 0,
                            "fsyncs": 0,
                            "fsync_time_ms": 0,
                            "extends": 0,
                            "extend_bytes_mb": 0,
                            "hits": 0,
                            "evictions": 0,
                            "reuses": 0,
                        }

                    by_backend_type[backend_type][metric_name] = value

        # Convert to list and sort by backend_type, putting 'total' first if present
        backend_list = list(by_backend_type.values())
        backend_list.sort(key=lambda x: (0 if x['backend_type'] == 'total' else 1, x['backend_type']))

        # Calculate analysis from the 'total' row if available, otherwise sum all
        total_stats = by_backend_type.get('total', {})
        if not total_stats and backend_list:
            # Sum all backend types if no 'total' row
            total_stats = {
                "reads": sum(b.get("reads", 0) for b in backend_list),
                "read_bytes_mb": sum(b.get("read_bytes_mb", 0) for b in backend_list),
                "read_time_ms": sum(b.get("read_time_ms", 0) for b in backend_list),
                "writes": sum(b.get("writes", 0) for b in backend_list),
                "write_bytes_mb": sum(b.get("write_bytes_mb", 0) for b in backend_list),
                "write_time_ms": sum(b.get("write_time_ms", 0) for b in backend_list),
                "writebacks": sum(b.get("writebacks", 0) for b in backend_list),
                "writeback_bytes_mb": sum(b.get("writeback_bytes_mb", 0) for b in backend_list),
                "writeback_time_ms": sum(b.get("writeback_time_ms", 0) for b in backend_list),
                "fsyncs": sum(b.get("fsyncs", 0) for b in backend_list),
                "fsync_time_ms": sum(b.get("fsync_time_ms", 0) for b in backend_list),
                "extends": sum(b.get("extends", 0) for b in backend_list),
                "extend_bytes_mb": sum(b.get("extend_bytes_mb", 0) for b in backend_list),
                "hits": sum(b.get("hits", 0) for b in backend_list),
                "evictions": sum(b.get("evictions", 0) for b in backend_list),
                "reuses": sum(b.get("reuses", 0) for b in backend_list),
            }

        total_read_mb = total_stats.get("read_bytes_mb", 0)
        total_write_mb = total_stats.get("write_bytes_mb", 0)
        total_read_time = total_stats.get("read_time_ms", 0)
        total_write_time = total_stats.get("write_time_ms", 0)
        total_io_time_ms = total_read_time + total_write_time
        total_reads = total_stats.get("reads", 0)
        total_writes = total_stats.get("writes", 0)
        total_hits = total_stats.get("hits", 0)

        # Calculate hit ratio: hits / (hits + reads) * 100
        total_requests = total_hits + total_reads
        read_hit_ratio_pct = round((total_hits / total_requests * 100), 2) if total_requests > 0 else 0.0

        # Calculate average times
        avg_read_time_ms = round(total_read_time / total_reads, 3) if total_reads > 0 else None
        avg_write_time_ms = round(total_write_time / total_writes, 3) if total_writes > 0 else None

        analysis = {
            "total_read_mb": total_read_mb,
            "total_write_mb": total_write_mb,
            "total_io_time_ms": total_io_time_ms,
            "read_hit_ratio_pct": read_hit_ratio_pct,
            "avg_read_time_ms": avg_read_time_ms,
            "avg_write_time_ms": avg_write_time_ms,
        }

        return self.format_report_data(
            "I001",
            {
                "available": len(backend_list) > 0,
                "by_backend_type": backend_list,
                "analysis": analysis,
                "stats_reset_s": stats_reset_s,
            },
            node_name,
            postgres_version=version_info,
        )

    def _get_pgss_metrics_data(self, cluster: str, node_name: str, start_time: datetime, end_time: datetime) -> List[
        Dict[str, Any]]:
        """
        Get pg_stat_statements metrics data between two time points.
        Adapted from the logic in old/monitoring_flask_backend/app.py get_pgss_metrics_csv().

        Args:
            cluster: Cluster name
            node_name: Node name
            start_time: Start datetime
            end_time: End datetime

        Returns:
            List of query metrics with calculated differences
        """
        _esc = self._escape_promql_label
        # Metric name mapping for cleaner output
        METRIC_NAME_MAPPING = {
            'calls': 'calls',
            'exec_time_total': 'total_time',
            'rows': 'rows',
            'shared_bytes_hit_total': 'shared_blks_hit',
            'shared_bytes_read_total': 'shared_blks_read',
            'shared_bytes_dirtied_total': 'shared_blks_dirtied',
            'shared_bytes_written_total': 'shared_blks_written',
            'block_read_total': 'blk_read_time',
            'block_write_total': 'blk_write_time'
        }

        # Build filters
        filters = [f'cluster="{_esc(cluster)}"', f'node_name="{_esc(node_name)}"']
        filter_str = '{' + ','.join(filters) + '}'

        # Get all pg_stat_statements metrics
        all_metrics = [
            'pgwatch_pg_stat_statements_calls',
            'pgwatch_pg_stat_statements_exec_time_total',
            'pgwatch_pg_stat_statements_rows',
            'pgwatch_pg_stat_statements_shared_bytes_hit_total',
            'pgwatch_pg_stat_statements_shared_bytes_read_total',
            'pgwatch_pg_stat_statements_shared_bytes_dirtied_total',
            'pgwatch_pg_stat_statements_shared_bytes_written_total',
            'pgwatch_pg_stat_statements_block_read_total',
            'pgwatch_pg_stat_statements_block_write_total'
        ]

        # Get metrics at start and end times
        start_data = []
        end_data = []

        for metric in all_metrics:
            metric_with_filters = f'{metric}{filter_str}'

            try:
                # Query metrics around start time - use instant queries at specific timestamps
                start_result = self.query_range(metric_with_filters, start_time - timedelta(minutes=1),
                                                start_time + timedelta(minutes=1))
                if start_result:
                    start_data.extend(start_result)

                # Query metrics around end time
                end_result = self.query_range(metric_with_filters, end_time - timedelta(minutes=1),
                                              end_time + timedelta(minutes=1))
                if end_result:
                    end_data.extend(end_result)

            except Exception as e:
                logger.warning(f"Failed to query metric {metric}: {e}")
                continue

        # Process the data to calculate differences
        return self._process_pgss_data(start_data, end_data, start_time, end_time, METRIC_NAME_MAPPING)

    def query_range(self, query: str, start_time: datetime, end_time: datetime, step: str = "30s") -> List[
        Dict[str, Any]]:
        """
        Execute a range PromQL query.

        Args:
            query: PromQL query string
            start_time: Start time
            end_time: End time
            step: Query step interval

        Returns:
            List of query results
        """
        if self.mon:
            return self.mon.query_range(query, start_time.timestamp(), end_time.timestamp(), step)
        params = {
            'query': query,
            'start': start_time.timestamp(),
            'end': end_time.timestamp(),
            'step': step
        }

        try:
            response = requests.get(f"{self.base_url}/query_range", params=params, auth=self.auth, timeout=30)
            if response.status_code == 200:
                result = response.json()
                if result.get('status') == 'success':
                    return result.get('data', {}).get('result', [])
            else:
                logger.error(f"Range query failed with status {response.status_code}: {response.text}")
        except Exception as e:
            logger.error(f"Range query error: {e}")

        return []

    def _process_pgss_data(self, start_data: List[Dict], end_data: List[Dict],
                           start_time: datetime, end_time: datetime,
                           metric_mapping: Dict[str, str]) -> List[Dict[str, Any]]:
        """
        Process pg_stat_statements data and calculate differences between start and end times.
        Adapted from the logic in old/monitoring_flask_backend/app.py process_pgss_data().
        """
        # Convert Prometheus data to dictionaries
        start_metrics = self._prometheus_to_dict(start_data, start_time)
        end_metrics = self._prometheus_to_dict(end_data, end_time)

        if not start_metrics and not end_metrics:
            return []

        # Create a combined dictionary with all unique query identifiers
        all_keys = set()
        all_keys.update(start_metrics.keys())
        all_keys.update(end_metrics.keys())

        result_rows = []

        # Calculate differences for each query
        for key in all_keys:
            start_metric = start_metrics.get(key, {})
            end_metric = end_metrics.get(key, {})

            # Extract identifier components from key
            db_name, query_id, user, instance = key

            # Calculate actual duration from metric timestamps
            start_timestamp = start_metric.get('timestamp')
            end_timestamp = end_metric.get('timestamp')

            if start_timestamp and end_timestamp:
                start_dt = datetime.fromisoformat(start_timestamp)
                end_dt = datetime.fromisoformat(end_timestamp)
                actual_duration = (end_dt - start_dt).total_seconds()
            else:
                # Fallback to query parameter duration if timestamps are missing
                actual_duration = (end_time - start_time).total_seconds()

            # Create result row
            row = {
                'queryid': query_id,
                'database': db_name,
                'user': user,
                'duration_seconds': actual_duration
            }

            # Numeric columns to calculate differences for (using original metric names)
            numeric_cols = list(metric_mapping.keys())

            # Calculate differences and rates
            for col in numeric_cols:
                start_val = start_metric.get(col, 0)
                end_val = end_metric.get(col, 0)
                diff = end_val - start_val

                # Use simplified display name
                display_name = metric_mapping[col]

                # Convert bytes to blocks for block-related metrics (PostgreSQL uses 8KB blocks)
                if 'blks' in display_name and 'bytes' in col:
                    diff = diff / 8192  # Convert bytes to 8KB blocks

                row[display_name] = diff

                # Calculate rates per second
                if row['duration_seconds'] > 0:
                    row[f'{display_name}_per_sec'] = diff / row['duration_seconds']
                else:
                    row[f'{display_name}_per_sec'] = 0

                # Calculate per-call averages
                calls_diff = row.get('calls', 0)
                if calls_diff > 0:
                    row[f'{display_name}_per_call'] = diff / calls_diff
                else:
                    row[f'{display_name}_per_call'] = 0

            result_rows.append(row)

        return result_rows

    def _prometheus_to_dict(self, prom_data: List[Dict], timestamp: datetime) -> Dict:
        """
        Convert Prometheus API response to dictionary keyed by query identifiers.
        Adapted from the logic in old/monitoring_flask_backend/app.py prometheus_to_dict().
        """
        if not prom_data:
            return {}

        metrics_dict = {}

        for metric_data in prom_data:
            metric = metric_data.get('metric', {})
            values = metric_data.get('values', [])

            if not values:
                continue

            # Get the closest value to our timestamp
            closest_value = min(values, key=lambda x: abs(float(x[0]) - timestamp.timestamp()))

            # Create unique key for this query
            # Note: 'user' label may not exist in all metric configurations
            key = (
                metric.get('datname', ''),
                metric.get('queryid', ''),
                metric.get('user', metric.get('tag_user', '')),  # Fallback to tag_user or empty
                metric.get('instance', '')
            )

            # Initialize metric dict if not exists
            if key not in metrics_dict:
                metrics_dict[key] = {
                    'timestamp': datetime.fromtimestamp(float(closest_value[0])).isoformat(),
                }

            # Add metric value
            metric_name = metric.get('__name__', 'pgwatch_pg_stat_statements_calls')
            clean_name = metric_name.replace('pgwatch_pg_stat_statements_', '')

            try:
                metrics_dict[key][clean_name] = float(closest_value[1])
            except (ValueError, IndexError):
                metrics_dict[key][clean_name] = 0

        return metrics_dict

    def _floor_hour(self, ts: int) -> int:
        """
        Floor timestamp to the nearest hour, unless use_current_time is enabled.

        Args:
            ts: Unix timestamp in seconds

        Returns:
            Floored timestamp (or original timestamp if use_current_time is True)
        """
        if self.use_current_time:
            return ts
        return (ts // 3600) * 3600

    def _run_window_end(self) -> int:
        """The end of this run's hourly window (`_floor_hour` of the time of its first use), the same for
        every report of the run: A005 and K006–K008 carry the same chart window (postgresai#534)."""
        if getattr(self, "_window_end_s", None) is None:
            self._window_end_s = self._floor_hour(int(time.time()))
        return self._window_end_s

    def _build_timeline(self, end_s: int, hours: int = 24, step_s: int = 3600) -> Tuple[int, List[int]]:
        """
        Build a timeline of hourly timestamps.

        Args:
            end_s: End timestamp (floored to hour)
            hours: Number of hours to cover (default: 24)
            step_s: Step size in seconds (default: 3600 = 1 hour)

        Returns:
            Tuple of (start_timestamp, list of timestamps)
        """
        start_s = end_s - (hours - 1) * step_s
        return start_s, [start_s + i * step_s for i in range(hours)]

    def _build_qid_regex(self, qids: List[str]) -> str:
        """
        Build a PromQL regex pattern for queryid matching.

        Args:
            qids: List of query IDs

        Returns:
            PromQL regex pattern
        """
        # queryid is integer-like (can be negative). DO NOT escape '-' for PromQL strings.
        for q in qids:
            if not re.fullmatch(r"-?\d+", q):
                raise ValueError(f"Unexpected queryid: {q}")
        return "^(?:" + "|".join(qids) + ")$"

    def _to_series_map(self, result: List[Dict]) -> Dict[str, Dict[int, float]]:
        """
        Convert Prometheus query_range result to a map of series.

        Args:
            result: Prometheus query_range result

        Returns:
            Dict mapping queryid to dict of timestamp -> value
        """
        out = {}
        for s in result:
            qid = (s.get("metric") or {}).get("queryid", "__single__")
            pts = {int(ts): float(v) for ts, v in s.get("values", [])}
            out[qid] = pts
        return out

    def _densify(self, series_pts: Dict[str, Dict[int, float]], qids: List[str],
                 timeline: List[int], fill: float = 0.0) -> Dict[str, List[float]]:
        """
        Densify sparse series data to have values for all timeline points.

        Args:
            series_pts: Map of queryid to timestamp -> value
            qids: List of query IDs to densify
            timeline: List of timestamps
            fill: Fill value for missing data points (default: 0.0)

        Returns:
            Dict mapping queryid to list of values aligned to timeline
        """
        _esc = self._escape_promql_label
        return {
            qid: [series_pts.get(qid, {}).get(ts, fill) for ts in timeline]
            for qid in qids
        }

    def _k003_window_facts(self, cluster: str, node_name: str, db_name: str, queryids: List[str],
                           timeline: List[int],
                           metrics: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """K003's per-statement facts over the hourly window: the sum of each hour's increase (the
        same sums as total_time_ms), so per-call and per-second figures share one window.

        Returns {"per_query": {queryid: {...}}, "summary": {...}}. A metric that fails or has no
        series stays out (absent = not known; 0 = measured zero)."""
        per_query: Dict[str, Dict[str, Any]] = {qid: {} for qid in queryids}
        summary: Dict[str, Any] = {}
        if not timeline:
            return {"per_query": per_query, "summary": summary}
        _esc = self._escape_promql_label
        base = [f'cluster="{_esc(cluster)}"', f'node_name="{_esc(node_name)}"', f'datname="{_esc(db_name)}"']
        start, end = datetime.fromtimestamp(timeline[0]), datetime.fromtimestamp(timeline[-1])
        hours = len(timeline)
        summary["window_start"] = datetime.fromtimestamp(timeline[0] - 3600, tz=timezone.utc).isoformat()
        summary["window_end"] = datetime.fromtimestamp(timeline[-1], tz=timezone.utc).isoformat()
        summary["window_seconds"] = hours * 3600
        summary["export_rule"] = dict(K003_EXPORT_RULE)

        def _summed(expr: str) -> Dict[str, float]:
            try:
                result = self.query_range(expr, start, end, step="3600s")
            except Exception as e:  # one failed metric must not lose the report
                logger.warning(f"K003 window query failed ({db_name}): {e}")
                return {}
            return {qid: sum(pts.values()) for qid, pts in self._to_series_map(result).items()}

        f_all = '{' + ','.join(base) + '}'
        calls = _summed(f"sum(increase(pgwatch_pg_stat_statements_calls{f_all}[1h]))").get("__single__")
        if calls is not None:
            summary["total_calls"] = calls
        # Statements exported at once, the most in any hour (the collector's top-N per database).
        try:
            counted = self.query_range(f"count(count by (queryid) (pgwatch_pg_stat_statements_calls{f_all}))",
                                       start, end, step="3600s")
            counts = [v for pts in self._to_series_map(counted).values() for v in pts.values()]
            if counts:
                summary["statements_exported_max"] = int(max(counts))
        except Exception as e:
            logger.warning(f"K003 statement count failed ({db_name}): {e}")
        # Counter resets (K003-O1): per hour, the statements whose calls counter went back; a
        # pg_stat_statements_reset() resets nearly all at once. `or vector(0)` answers every hour, so an
        # empty result is a failed query (query_range returns [] on an error): the key stays absent. A drop
        # across an hour boundary falls in neither [1h] window: the count is a lower bound.
        if "total_calls" in summary:
            try:
                reset = self.query_range(
                    f"count(resets(pgwatch_pg_stat_statements_calls{f_all}[1h]) > 0) or vector(0)", start, end,
                    step="3600s")
                points = {ts: v for pts in self._to_series_map(reset).values() for ts, v in pts.items()}
                if points:
                    summary["statements_reset_max"] = int(max(points.values()))
                if points and max(points.values()) > 0:
                    at = max(points, key=lambda ts: (points[ts], ts))
                    summary["statements_reset_at"] = datetime.fromtimestamp(at, tz=timezone.utc).isoformat()
            except Exception as e:
                logger.warning(f"K003 counter resets failed ({db_name}): {e}")

        if queryids:
            f_q = '{' + ','.join(base + [f'queryid=~"{self._build_qid_regex(queryids)}"']) + '}'
            for key, metric in (metrics or K003_WINDOW_METRICS).items():
                for qid, value in _summed(f"sum by (queryid) (increase({metric}{f_q}[1h]))").items():
                    if qid in per_query:
                        per_query[qid][key] = value
            texts = self._k003_texts(db_name, queryids, cluster, node_name)
            for qid, text in texts.items():
                per_query[qid]["query_text"] = _one_line(text, K003_TEXT_CHARS)
                per_query[qid]["is_monitoring"] = MONITORING_MARKER in text
                relations = k003_relations(text, truncated=len(text) > K003_TEXT_FETCH_CHARS)
                if relations:
                    per_query[qid]["relations"] = relations
        return {"per_query": per_query, "summary": summary}

    def _k003_texts(self, db_name: str, queryids: List[str], cluster: Optional[str] = None,
                    node_name: Optional[str] = None) -> Dict[str, str]:
        """The statements' texts from the sink: this database first, then any (the sink's dbname can
        differ from Prometheus's datname). Empty when the sink is not reachable."""
        # One sink read per report and node, not one per database. The texts are this report's node's
        # (#406): K004-K008 run after K003 has read every node of the unit, so the node is passed in,
        # never taken from the last read.
        cached = getattr(self, "_k003_text_cache", None)
        if cached is not None and cached[0] == (cluster, node_name):
            by_db = cached[1]
        else:
            try:
                by_db = self.get_queryid_queries_from_sink(K003_TEXT_FETCH_CHARS, cluster=cluster,
                                                           node_name=node_name) or {}
            except Exception as e:
                logger.warning(f"K003 statement texts unavailable: {e}")
                by_db = {}
            self._k003_text_cache = ((cluster, node_name), by_db)
        out: Dict[str, str] = {}
        for qid in queryids:
            text = (by_db.get(db_name) or {}).get(qid)
            if not text:
                text = next((q[qid] for q in by_db.values() if q and q.get(qid)), None)
            if text:
                out[qid] = text
        return out

    def _get_hourly_topk_pgss_data_multi(
        self,
        cluster: str,
        node_name: str,
        db_name: str,
        metric_names: Sequence[str],
        hours: int = 24,
        step_s: int = 3600,
        k: int = 3,
    ) -> Tuple[Dict[str, List[float]], List[float], List[int]]:
        """
        Generalization of `_get_hourly_topk_pgss_data` that ranks and returns per-hour series by the
        sum of one or more pg_stat_statements Prometheus metrics.
        """
        _esc = self._escape_promql_label
        metric_names = [m for m in metric_names if m]
        if not metric_names:
            raise ValueError("metric_names must contain at least one metric name")

        end_s = self._run_window_end()
        start_s, timeline = self._build_timeline(end_s, hours, step_s)

        filters = [f'cluster="{_esc(cluster)}"', f'node_name="{_esc(node_name)}"', f'datname="{_esc(db_name)}"']
        filter_str = '{' + ','.join(filters) + '}'
        step_str = f"{step_s}s"

        def _sum_by_qid_increase(metric: str, fstr: str) -> str:
            return f"sum by (queryid) (increase({metric}{fstr}[1h]))"

        def _sum_increase(metric: str, fstr: str) -> str:
            return f"sum(increase({metric}{fstr}[1h]))"

        # Find union of queryids that ever appear in hourly top-k by the sum of metrics.
        topk_expr = " + ".join(_sum_by_qid_increase(m, filter_str) for m in metric_names)
        q_topk = f"topk({k}, ({topk_expr}))"
        topk_result = self.query_range(
            q_topk, datetime.fromtimestamp(start_s), datetime.fromtimestamp(end_s), step=step_str
        )
        union = sorted(
            {
                (s.get("metric") or {}).get("queryid")
                for s in topk_result
                if (s.get("metric") or {}).get("queryid") is not None
            }
        )

        # Total per hour (for "other" calculation)
        total_expr = " + ".join(_sum_increase(m, filter_str) for m in metric_names)
        q_total = f"({total_expr})"
        total_result = self.query_range(
            q_total, datetime.fromtimestamp(start_s), datetime.fromtimestamp(end_s), step=step_str
        )
        total_map = self._to_series_map(total_result).get("__single__", {})
        total = [total_map.get(ts, 0.0) for ts in timeline]

        if not union:
            return {}, total[:], timeline

        # Hourly series for all union queryids (densified to N points each)
        qid_re = self._build_qid_regex(union)
        union_filters = filters + [f'queryid=~"{qid_re}"']
        union_filter_str = '{' + ','.join(union_filters) + '}'
        union_expr = " + ".join(_sum_by_qid_increase(m, union_filter_str) for m in metric_names)
        q_union = f"({union_expr})"
        union_result = self.query_range(
            q_union, datetime.fromtimestamp(start_s), datetime.fromtimestamp(end_s), step=step_str
        )
        union_pts = self._to_series_map(union_result)
        per_query = self._densify(union_pts, union, timeline, fill=0.0)

        # Calculate other = total - sum(union)
        other: List[float] = []
        neg_examples: List[Tuple[int, float, float, float]] = []
        for i in range(hours):
            union_sum = sum(per_query[qid][i] for qid in union)
            o_raw = total[i] - union_sum
            if o_raw < 0:
                # Keep small float noise quiet, but surface meaningful negatives.
                if o_raw < -1e-6 and len(neg_examples) < 5:
                    neg_examples.append((timeline[i], o_raw, total[i], union_sum))
                o_raw = 0.0
            other.append(o_raw)

        if neg_examples:
            min_neg = min(v[1] for v in neg_examples)
            logger.warning(
                "Hourly topk: negative 'other' clamped to 0 "
                f"(cluster={cluster}, node={node_name}, db={db_name}, metrics={list(metric_names)}, "
                f"hours={hours}, step_s={step_s}, k={k}, min_other={min_neg:.6g}, "
                f"examples={neg_examples})"
            )

        return per_query, other, timeline

    def _get_hourly_topk_pgss_data(self, cluster: str, node_name: str, db_name: str,
                                   metric_name: str = "pgwatch_pg_stat_statements_calls",
                                   hours: int = 24, step_s: int = 3600,
                                   k: int = 3) -> Tuple[Dict[str, List[float]], List[float], List[int]]:
        """
        Get hourly topk pg_stat_statements data for a specific database and metric.

        This method finds queries that appear in top-k for any hour within the time range,
        then returns per-hour data for those queries plus an "other" category.

        Args:
            cluster: Cluster name
            node_name: Node name
            db_name: Database name
            metric_name: Prometheus metric name (default: pgwatch_pg_stat_statements_calls)
            hours: Number of hours to look back (default: 24)
            step_s: Step size in seconds (default: 3600 = 1 hour)
            k: Number of top queries per hour (default: 3)

        Returns:
            Tuple of (per_query_dict, other_list, timeline)
            - per_query_dict: Dict mapping queryid to list of hourly values
            - other_list: List of hourly values for queries not in top-k
            - timeline: List of timestamps for the hourly data points
        """
        return self._get_hourly_topk_pgss_data_multi(
            cluster=cluster,
            node_name=node_name,
            db_name=db_name,
            metric_names=[metric_name],
            hours=hours,
            step_s=step_s,
            k=k,
        )

    def _get_hourly_topk_pgss_data_sum2(
        self,
        cluster: str,
        node_name: str,
        db_name: str,
        metric_name_a: str,
        metric_name_b: str,
        hours: int = 24,
        step_s: int = 3600,
        k: int = 3,
    ) -> Tuple[Dict[str, List[float]], List[float], List[int]]:
        """
        Like `_get_hourly_topk_pgss_data`, but ranks by the sum of two metrics per queryid, per hour:

          sum by(queryid)(increase(A[1h])) + sum by(queryid)(increase(B[1h]))

        This avoids a correctness pitfall where "union(topk by A, topk by B)" can miss a query that is
        not top-k in either A or B individually, but is top-k by (A+B).
        """
        return self._get_hourly_topk_pgss_data_multi(
            cluster=cluster,
            node_name=node_name,
            db_name=db_name,
            metric_names=[metric_name_a, metric_name_b],
            hours=hours,
            step_s=step_s,
            k=k,
        )

    def format_bytes(self, bytes_value: float) -> str:
        """Format bytes value for human readable display."""
        if bytes_value == 0:
            return "0 B"

        # Use IEC binary prefixes because we divide by 1024.
        units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
        unit_index = 0
        value = float(bytes_value)

        while value >= 1024 and unit_index < len(units) - 1:
            value /= 1024
            unit_index += 1

        if value >= 100:
            return f"{value:.0f} {units[unit_index]}"
        elif value >= 10:
            return f"{value:.1f} {units[unit_index]}"
        else:
            return f"{value:.2f} {units[unit_index]}"

    def format_epoch_timestamp(self, epoch_value: float) -> str | None:
        """Format epoch seconds as a UTC timestamptz string (ISO-8601, like `timestamptz` in reports)."""
        try:
            v = float(epoch_value or 0)
        except (TypeError, ValueError):
            return None

        if v <= 0:
            return None

        try:
            return datetime.fromtimestamp(v, tz=timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None

    def format_report_data(self, check_id: str, data: Dict[str, Any], host: str = "target-database",
                          all_hosts: Dict[str, List[str]] = None,
                          postgres_version: Dict[str, str] = None,
                          collected: bool = False) -> Dict[str, Any]:
        """
        Format data to match template structure.

        Args:
            check_id: The check identifier
            data: The data to format (can be a dict with node keys if combining multiple nodes)
            host: Primary host identifier (used if all_hosts not provided)
            all_hosts: Optional dict with 'primary' and 'standbys' keys for multi-node reports
            postgres_version: Optional Postgres version info to include at report level
            collected: The check's source metric returned rows for every covered database. Only then does an
                empty report say "nothing found" (`available: true`).

        Returns:
            Dictionary formatted for templates
        """
        now = datetime.now(timezone.utc)

        # If all_hosts is provided, use it; otherwise use the single host as primary
        if all_hosts:
            hosts = all_hosts
        else:
            hosts = {
                "primary": host,
                "standbys": [],
            }

        # Handle both single-node and multi-node data structures
        if isinstance(data, dict) and any(isinstance(v, dict) and 'data' in v for v in data.values()):
            # Multi-node structure: data is already in {node_name: {"data": ...}} format
            # postgres_version should already be embedded per-node; warn if passed here
            if postgres_version:
                logger.warning(f"postgres_version parameter ignored for multi-node data in {check_id}")
            results = data
        else:
            # Single-node structure: wrap data in host key
            node_result = {"data": data}
            if postgres_version:
                node_result["postgres_version"] = postgres_version
            results = {host: node_result}

        for node_result in results.values():
            # A node result taken from a per-node report keeps the annotation it got there.
            if isinstance(node_result, dict) and not node_result.get("data") and "available" not in node_result:
                if collected and check_id in FOUND_NOTHING_REASONS:
                    node_result["available"], node_result["reason"] = True, FOUND_NOTHING_REASONS[check_id]
                else:
                    node_result["available"] = False
                    node_result["reason"] = EMPTY_REPORT_REASONS.get(check_id, _DEFAULT_EMPTY_REASON)

        template_data = {
            "contract_version": CONTRACT_VERSION,
            "version": self._build_metadata.get("version"),
            "build_ts": self._build_metadata.get("build_ts"),
            "generation_mode": "full",
            "checkId": check_id,
            "checkTitle": self.get_check_title(check_id),
            "timestamptz": now.isoformat(),
            "nodes": hosts,
            "results": results
        }

        return template_data

    def filter_a003_settings(self, a003_report: Dict[str, Any], setting_names: List[str]) -> Dict[str, Any]:
        """
        Filter A003 settings data to include only specified settings.

        Args:
            a003_report: Full A003 report containing all settings
            setting_names: List of setting names to include

        Returns:
            Filtered settings dictionary
        """
        filtered = {}
        # Handle both single-node and multi-node A003 report structures
        results = a003_report.get('results', {})
        for node_name, node_data in results.items():
            data = node_data.get('data', {})
            for setting_name, setting_info in data.items():
                if setting_name in setting_names:
                    filtered[setting_name] = setting_info
        return filtered

    def extract_postgres_version_from_a003(self, a003_report: Dict[str, Any], node_name: str = None) -> Dict[str, str]:
        """
        Extract PostgreSQL version info from A003 report settings data.

        Derives version from server_version and server_version_num settings
        which are part of the A003 settings data.

        Args:
            a003_report: Full A003 report
            node_name: Optional specific node name. If None, uses first available node.

        Returns:
            Dictionary with postgres version info (version, server_version_num, server_major_ver, server_minor_ver)
        """
        results = a003_report.get('results', {})
        if not results:
            return {}

        # Get the node data
        if node_name and node_name in results:
            node_data = results[node_name]
        else:
            node_data = next(iter(results.values()), {})

        # First check if postgres_version is already in the node result
        if node_data.get('postgres_version'):
            return node_data['postgres_version']

        # Otherwise, extract from settings data (server_version, server_version_num)
        data = node_data.get('data', {})
        version_str = None
        version_num = None

        # Look for server_version and server_version_num in settings
        if 'server_version' in data:
            version_str = data['server_version'].get('setting', '')
        if 'server_version_num' in data:
            version_num = data['server_version_num'].get('setting', '')

        if not version_str and not version_num:
            return {}

        # Parse version numbers
        major_ver = ""
        minor_ver = ""
        if version_num and len(version_num) >= 6:
            try:
                num = int(version_num)
                major_ver = str(num // 10000)
                minor_ver = str(num % 10000)
            except ValueError:
                pass

        return {
            "version": version_str or "",
            "server_version_num": version_num or "",
            "server_major_ver": major_ver,
            "server_minor_ver": minor_ver
        }

    def generate_d004_from_a003(self, a003_report: Dict[str, Any], cluster: str = "local",
                                 node_name: str = "node-01") -> Dict[str, Any]:
        """
        Generate D004 report by filtering A003 data for pg_stat_statements settings.

        Args:
            a003_report: Full A003 report containing all settings
            cluster: Cluster name (for status checks)
            node_name: Node name

        Returns:
            D004 report dictionary
        """
        print("Generating D004 from A003 data...")

        # Filter A003 settings for D004-relevant settings
        pgstat_data = self.filter_a003_settings(a003_report, self.D004_SETTINGS)

        # Check extension status (still needs direct queries)
        kcache_status = self._check_pg_stat_kcache_status(cluster, node_name)
        pgss_status = self._check_pg_stat_statements_status(cluster, node_name)

        # Extract postgres version from A003
        postgres_version = self.extract_postgres_version_from_a003(a003_report, node_name)

        return self._d004_report(cluster, node_name, pgstat_data, pgss_status, kcache_status, postgres_version)

    def generate_f001_from_a003(self, a003_report: Dict[str, Any], node_name: str = "node-01",
                                cluster: str = "local") -> Dict[str, Any]:
        """
        Generate F001 report by filtering A003 data for autovacuum settings.

        Args:
            a003_report: Full A003 report containing all settings
            node_name: Node name

        Returns:
            F001 report dictionary
        """
        print("Generating F001 from A003 data...")

        # Filter A003 settings for F001-relevant settings
        autovacuum_data = self.filter_a003_settings(a003_report, self.F001_SETTINGS)

        # Extract postgres version from A003
        postgres_version = self.extract_postgres_version_from_a003(a003_report, node_name)

        report = self.format_report_data("F001", autovacuum_data, node_name, postgres_version=postgres_version)
        return self._f001_add_dynamics(report, cluster, node_name)

    def generate_g001_from_a003(self, a003_report: Dict[str, Any], node_name: str = "node-01",
                                cluster: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate G001 report by filtering A003 data for memory settings.

        Args:
            a003_report: Full A003 report containing all settings
            node_name: Node name

        Returns:
            G001 report dictionary with memory analysis
        """
        print("Generating G001 from A003 data...")

        # This node's settings when A003 has the node (filter_a003_settings merges every node, so
        # each node would carry the last node's values); else every node's, as before.
        results = a003_report.get('results', {}) or {}
        own_node = node_name in results
        if own_node:
            node_settings = (results[node_name] or {}).get('data', {}) or {}
        else:  # never this node's own values: no settings_scope below
            node_settings = {}
            for node_data in results.values():
                node_settings.update((node_data or {}).get('data', {}) or {})
        memory_data = self._g001_settings(node_settings)

        # Calculate memory analysis
        memory_analysis = self._analyze_memory_settings(memory_data)

        # Extract postgres version from A003
        postgres_version = self.extract_postgres_version_from_a003(a003_report, node_name)
        data = {"settings": memory_data, "analysis": memory_analysis}
        if own_node and self._g001_scope_holds(node_settings):
            data["settings_scope"] = self._g001_settings_scope()
        activity = self._g001_activity(cluster, node_name) if cluster is not None else {}
        if activity:
            data["activity"] = activity

        return self.format_report_data(
            "G001",
            data,
            node_name,
            postgres_version=postgres_version,
        )

    def get_check_title(self, check_id: str) -> str:
        """
        Get the human-readable title for a check ID.

        Args:
            check_id: The check identifier (e.g., "H004")

        Returns:
            Human-readable title for the check
        """
        # Mapping based on postgres-checkup README
        # https://gitlab.com/postgres-ai/postgres-checkup
        check_titles = {
            "A001": "System information",
            "A002": "Postgres major version",
            "A003": "Postgres settings",
            "A004": "Cluster information",
            "A005": "Extensions",
            "A006": "Postgres setting deviations",
            "A007": "Altered settings",
            "A008": "Disk usage and file system type",
            "A010": "Data checksums, wal_log_hints",
            "A011": "Connection pooling. pgbouncer",
            "A012": "Anti-crash checks",
            "A013": "Postgres minor version",
            "A014": "Resource sizing",
            "B001": "SLO/SLA, RPO, RTO",
            "B002": "File system, mount flags",
            "B003": "Full backups / incremental",
            "B004": "WAL archiving",
            "B005": "Restore checks, monitoring, alerting",
            "C001": "SLO/SLA",
            "C002": "Sync/async, Streaming / wal transfer; logical decoding",
            "C003": "SPOFs; standby with traffic",
            "C004": "Failover",
            "C005": "Switchover",
            "C006": "Delayed replica",
            "C007": "Replication slots. Lags. Standby feedbacks",
            "D001": "Logging settings",
            "D002": "Useful Linux tools",
            "D003": "List of monitoring metrics",
            "D004": "pg_stat_statements and pg_stat_kcache settings",
            "D005": "track_io_timing, auto_explain",
            "D006": "Recommended DBA toolsets",
            "D007": "Postgres-specific tools for troubleshooting",
            "E001": "WAL/checkpoint settings, IO",
            "E002": "Checkpoints, bgwriter, IO",
            "F001": "Autovacuum: current settings",
            "F002": "Autovacuum: transaction ID and MultiXact wraparound",
            "F003": "Autovacuum: dead tuples",
            "F004": "Autovacuum: heap bloat (estimated)",
            "F005": "Autovacuum: index bloat (estimated)",
            "F006": "Precise heap bloat analysis",
            "F007": "Precise index bloat analysis",
            "F008": "Autovacuum: resource usage",
            "G001": "Memory-related settings",
            "G002": "Connections and current activity",
            "G003": "Timeouts, locks, deadlocks",
            "G004": "Query planner",
            "G005": "I/O settings",
            "G006": "Default_statistics_target",
            "H001": "Invalid indexes",
            "H002": "Unused indexes",
            "H003": "Non-indexed foreign keys",
            "H004": "Redundant indexes",
            "J001": "Capacity planning",
            "K001": "Globally aggregated query metrics",
            "K002": "Workload type",
            "K003": "Top queries by total time (total_exec_time + total_plan_time)",
            "K004": "Top queries by temp bytes written",
            "K005": "Top queries by WAL generation",
            "K006": "Top queries by shared blocks read",
            "K007": "Top queries by shared blocks hit",
            "K008": "Top queries by shared blocks hit+read",
            "L001": "Table sizes",
            "M001": "Top queries by mean execution time",
            "M002": "Top queries by rows (I/O intensity)",
            "M003": "Top queries by I/O time",
            "N001": "Wait events grouped by type and query",
            "I001": "I/O statistics (pg_stat_io)",
            "L002": "Data types being used",
            "L003": "Integer out-of-range risks in PKs",
            "L004": "Tables without PK/UK",
        }
        return check_titles.get(check_id, f"Check {check_id}")

    def get_setting_unit(self, setting_name: str) -> str:
        """Get the unit for a PostgreSQL setting."""
        units = {
            'max_connections': 'connections',
            'shared_buffers': '8kB',
            'effective_cache_size': '8kB',
            'work_mem': 'kB',
            'maintenance_work_mem': 'kB',
            'checkpoint_completion_target': '',
            'wal_buffers': '8kB',
            'default_statistics_target': '',
            'random_page_cost': '',
            'effective_io_concurrency': '',
            'autovacuum_max_workers': 'workers',
            'autovacuum_naptime': 's',
            'log_min_duration_statement': 'ms',
            'idle_in_transaction_session_timeout': 'ms',
            'lock_timeout': 'ms',
            'statement_timeout': 'ms',
        }
        return units.get(setting_name, '')

    def get_setting_category(self, setting_name: str) -> str:
        """Get the category for a PostgreSQL setting."""
        categories = {
            'max_connections': 'Connections and Authentication',
            'shared_buffers': 'Memory',
            'effective_cache_size': 'Memory',
            'work_mem': 'Memory',
            'maintenance_work_mem': 'Memory',
            'checkpoint_completion_target': 'Write-Ahead Logging',
            'wal_buffers': 'Write-Ahead Logging',
            'default_statistics_target': 'Query Planning',
            'random_page_cost': 'Query Planning',
            'effective_io_concurrency': 'Asynchronous Behavior',
            'autovacuum_max_workers': 'Autovacuum',
            'autovacuum_naptime': 'Autovacuum',
            'log_min_duration_statement': 'Logging',
            'idle_in_transaction_session_timeout': 'Client Connection Defaults',
            'lock_timeout': 'Client Connection Defaults',
            'statement_timeout': 'Client Connection Defaults',
        }
        return categories.get(setting_name, 'Other')

    def format_setting_value(self, setting_name: str, value: str, unit: str = "") -> str:
        """Format a setting value for display."""
        try:
            # If we have a unit from the metric, use it
            if unit:
                if unit == "8kB":
                    val = int(value) * 8
                    if val >= 1024 and val % 1024 == 0:
                        return f"{val // 1024} MiB"
                    else:
                        return f"{val} KiB"
                elif unit == "ms":
                    val = int(value)
                    if val >= 1000 and val % 1000 == 0:
                        return f"{val // 1000} s"
                    else:
                        return f"{val} ms"
                elif unit == "s":
                    return f"{value} s"
                elif unit == "min":
                    return f"{value} min"
                elif unit == "connections":
                    return f"{value} connections"
                elif unit == "workers":
                    return f"{value} workers"
                else:
                    return f"{value} {unit}"

            # Fallback to setting name based formatting
            if setting_name in ['shared_buffers', 'effective_cache_size', 'work_mem', 'maintenance_work_mem',
                                'autovacuum_work_mem', 'logical_decoding_work_mem', 'temp_buffers', 'wal_buffers']:
                val = int(value)
                if val >= 1024:
                    return f"{val // 1024} MiB"
                else:
                    return f"{val} KiB"
            elif setting_name in ['log_min_duration_statement', 'idle_in_transaction_session_timeout', 'lock_timeout',
                                  'statement_timeout', 'autovacuum_vacuum_cost_delay', 'vacuum_cost_delay']:
                val = int(value)
                if val >= 1000:
                    return f"{val // 1000} s"
                else:
                    return f"{val} ms"
            elif setting_name in ['autovacuum_naptime']:
                val = int(value)
                if val >= 60:
                    return f"{val // 60} min"
                else:
                    return f"{val} s"
            elif setting_name in ['autovacuum_max_workers']:
                return f"{value} workers"
            elif setting_name in ['pg_stat_statements.max']:
                return f"{value} statements"
            elif setting_name in ['max_wal_size', 'min_wal_size']:
                val = int(value)
                if val >= 1024:
                    return f"{val // 1024} GiB"
                else:
                    return f"{val} MiB"
            elif setting_name in ['checkpoint_completion_target']:
                return f"{float(value):.2f}"
            elif setting_name in ['hash_mem_multiplier']:
                return f"{float(value):.1f}"
            elif setting_name in ['max_connections', 'max_prepared_transactions', 'max_locks_per_transaction',
                                  'max_pred_locks_per_transaction', 'max_pred_locks_per_relation',
                                  'max_pred_locks_per_page', 'max_files_per_process']:
                return f"{value} connections" if "connections" in setting_name else f"{value}"
            elif setting_name in ['max_stack_depth']:
                val = int(value)
                if val >= 1024:
                    return f"{val // 1024} MiB"
                else:
                    return f"{val} KiB"
            elif setting_name in ['autovacuum_analyze_scale_factor', 'autovacuum_vacuum_scale_factor',
                                  'autovacuum_vacuum_insert_scale_factor']:
                return f"{float(value) * 100:.1f}%"
            elif setting_name in ['autovacuum', 'track_activities', 'track_counts', 'track_functions',
                                  'track_io_timing', 'track_wal_io_timing', 'pg_stat_statements.track_utility',
                                  'pg_stat_statements.save', 'pg_stat_statements.track_planning']:
                return "on" if value.lower() in ['on', 'true', '1'] else "off"
            elif setting_name in ['huge_pages']:
                return value  # on/off/try
            else:
                return str(value)
        except (ValueError, TypeError):
            return str(value)

    def get_cluster_metric_unit(self, metric_name: str) -> str:
        """Get the unit for a cluster metric."""
        units = {
            'active_connections': 'connections',
            'idle_connections': 'connections',
            'total_connections': 'connections',
            'database_size': 'bytes',
            'cache_hit_ratio': '%',
            'transactions_per_sec': 'tps',
            'checkpoints_per_sec': 'checkpoints/s',
            'deadlocks': 'count',
            'temp_files': 'files',
            'temp_bytes': 'bytes',
        }
        return units.get(metric_name, '')

    def get_cluster_metric_description(self, metric_name: str) -> str:
        """Get the description for a cluster metric."""
        descriptions = {
            'active_connections': 'Number of active connections',
            'idle_connections': 'Number of idle connections',
            'total_connections': 'Total number of connections',
            'database_size': 'Total database size in bytes',
            'cache_hit_ratio': 'Cache hit ratio percentage',
            'transactions_per_sec': 'Transactions per second',
            'checkpoints_per_sec': 'Checkpoints per second',
            'deadlocks': 'Number of deadlocks',
            'temp_files': 'Number of temporary files',
            'temp_bytes': 'Size of temporary files in bytes',
        }
        return descriptions.get(metric_name, '')

    def generate_all_reports(self, cluster: str = "local", node_name: str = None, combine_nodes: bool = True,
                             reporting_nodes: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate all reports.

        Args:
            cluster: Cluster name
            node_name: Node name (if None and combine_nodes=True, will query all nodes)
            combine_nodes: If True, combine primary and replica reports into single report
            reporting_nodes: Nodes of one reporting unit, discovered before generation

        Returns:
            Dictionary containing all reports
        """
        reports = {}
        # One window per cluster: fixed at its first use, here (postgresai#534).
        self._window_end_s = None
        self._chart_cache = {}

        # Determine which nodes to process
        if combine_nodes and node_name is None:
            # Get all nodes and combine them
            all_nodes = reporting_nodes if reporting_nodes is not None else self.get_all_nodes(cluster)
            nodes_to_process = []
            if all_nodes["primary"]:
                nodes_to_process.append(all_nodes["primary"])
            nodes_to_process.extend(all_nodes["standbys"])

            # If no nodes found, fall back to default
            if not nodes_to_process:
                logger.warning(f"No nodes found in cluster '{cluster}', using default 'node-01'")
                nodes_to_process = ["node-01"]
                all_nodes = {"primary": "node-01", "standbys": []}
            else:
                logger.info(f"Combining reports from nodes: {nodes_to_process}")
        else:
            # Use single node (backward compatibility)
            if node_name is None:
                node_name = "node-01"
            nodes_to_process = [node_name]
            all_nodes = {"primary": node_name, "standbys": []}

        # Reports that don't depend on A003 (generate first)
        independent_report_types = [
            ('A002', self.generate_a002_version_report),
            ('A003', self.generate_a003_settings_report),
            ('A004', self.generate_a004_cluster_report),
            ('A007', self.generate_a007_altered_settings_report),
            ('A014', self.generate_a014_resource_sizing_report),
            ('F002', self.generate_f002_wraparound_report),
            ('F004', self.generate_f004_heap_bloat_report),
            ('F005', self.generate_f005_btree_bloat_report),
            ('H001', self.generate_h001_invalid_indexes_report),
            ('H002', self.generate_h002_unused_indexes_report),
            ('H004', self.generate_h004_redundant_indexes_report),
            ('K001', self.generate_k001_query_calls_report),
            ('K003', self.generate_k003_top_queries_report),
            ('K004', self.generate_k004_temp_bytes_report),
            ('K005', self.generate_k005_wal_bytes_report),
            ('K006', self.generate_k006_shared_read_report),
            ('K007', self.generate_k007_shared_hit_report),
            ('K008', self.generate_k008_shared_hit_read_report),
            ('M001', self.generate_m001_mean_time_report),
            ('M002', self.generate_m002_rows_report),
            ('M003', self.generate_m003_io_time_report),
            ('N001', self.generate_n001_wait_events_report),
            ('I001', self.generate_i001_io_statistics_report),
        ]

        for check_id, report_func in independent_report_types:
            # Determine if this report needs hourly parameters
            pgss_hourly_reports = ['K001', 'K003', 'K004', 'K005', 'K006', 'K007', 'K008', 'M001', 'M002', 'M003']
            wait_events_reports = ['N001']
            report_kwargs = {}
            if check_id in pgss_hourly_reports:
                report_kwargs['time_range_minutes'] = 1440  # 24 hours
            elif check_id in wait_events_reports:
                report_kwargs['hours'] = 24  # 24 hours

            if len(nodes_to_process) == 1:
                # Single node - generate report normally
                reports[check_id] = report_func(cluster, nodes_to_process[0], **report_kwargs)
            else:
                # Multiple nodes - combine reports
                combined_results = {}
                for node in nodes_to_process:
                    logger.info(f"Generating {check_id} report for node {node}...")
                    node_report = report_func(cluster, node, **report_kwargs)
                    # Extract the data from the node report
                    if 'results' in node_report and node in node_report['results']:
                        combined_results[node] = node_report['results'][node]

                    # Free node report memory immediately
                    del node_report

                # Create combined report with all nodes
                reports[check_id] = self.format_report_data(
                    check_id,
                    combined_results,
                    all_nodes["primary"] if all_nodes["primary"] else nodes_to_process[0],
                    all_nodes
                )

                # Free combined results after creating report
                del combined_results

            # Periodic garbage collection during report generation
            if len(reports) % 5 == 0:
                gc.collect()

        # A005 reads the nodes themselves (not Prometheus); its failure never
        # costs the other reports or the upload (postgresai#474).
        try:
            a005_results = {}
            for node in nodes_to_process:
                node_report = self.generate_a005_extensions_report(cluster, node)
                a005_results[node] = node_report['results'][node]
            reports['A005'] = self.format_report_data(
                'A005', a005_results, all_nodes["primary"] if all_nodes["primary"] else nodes_to_process[0], all_nodes)
        except Exception as err:
            logger.warning(f"A005 not generated: {a005_facts.error_text(err)}")
        # A combined report is built again from its nodes: it gets the scrape targets once more.
        for check_id in CHART_DATA_CHECKS:
            if check_id in reports:
                self._attach_scrape_targets(reports[check_id], cluster)

        # D001 reads the nodes and monitoring beside A003; its failure never costs
        # the other reports or the upload.
        if reports.get('A003'):
            try:
                d001_results = {}
                for node in nodes_to_process:
                    node_report = self.generate_d001_logging_report(reports['A003'], cluster, node)
                    d001_results[node] = node_report['results'][node]
                reports['D001'] = self.format_report_data(
                    'D001', d001_results, all_nodes["primary"] if all_nodes["primary"] else nodes_to_process[0], all_nodes)
            except Exception as err:
                logger.warning(f"D001 not generated: {a005_facts.error_text(err)}")

        # G003 reads the nodes and monitoring beside A003; its failure never costs
        # the other reports or the upload.
        if reports.get('A003'):
            try:
                g003_results = {}
                for node in nodes_to_process:
                    node_report = self.generate_g003_timeouts_report(reports['A003'], cluster, node)
                    g003_results[node] = node_report['results'][node]
                reports['G003'] = self.format_report_data(
                    'G003', g003_results, all_nodes["primary"] if all_nodes["primary"] else nodes_to_process[0], all_nodes)
            except Exception as err:
                logger.warning(f"G003 not generated: {a005_facts.error_text(err)}")

        # Generate D004, F001, G001 from A003 data (if A003 was generated successfully)
        a003_report = reports.get('A003')
        if a003_report:
            # Reports derived from A003
            a003_derived_reports = [
                ('D004', lambda c, n: self.generate_d004_from_a003(a003_report, c, n)),
                ('F001', lambda c, n: self.generate_f001_from_a003(a003_report, n, c)),
                ('G001', lambda c, n: self.generate_g001_from_a003(a003_report, n, c)),
            ]

            for check_id, report_func in a003_derived_reports:
                if len(nodes_to_process) == 1:
                    reports[check_id] = report_func(cluster, nodes_to_process[0])
                else:
                    # For multi-node, use the first node as reference
                    # (A003 data already contains all nodes)
                    combined_results = {}
                    for node in nodes_to_process:
                        print(f"Generating {check_id} report for node {node} from A003...")
                        node_report = report_func(cluster, node)
                        if 'results' in node_report and node in node_report['results']:
                            combined_results[node] = node_report['results'][node]

                    reports[check_id] = self.format_report_data(
                        check_id,
                        combined_results,
                        all_nodes["primary"] if all_nodes["primary"] else nodes_to_process[0],
                        all_nodes
                    )
        else:
            # Fallback to direct generation if A003 failed
            print("Warning: A003 report not available, generating D004/F001/G001 directly")
            fallback_report_types = [
                ('D004', self.generate_d004_pgstat_settings_report),
                ('F001', self.generate_f001_autovacuum_settings_report),
                ('G001', self.generate_g001_memory_settings_report),
            ]
            for check_id, report_func in fallback_report_types:
                if len(nodes_to_process) == 1:
                    reports[check_id] = report_func(cluster, nodes_to_process[0])
                else:
                    combined_results = {}
                    for node in nodes_to_process:
                        print(f"Generating {check_id} report for node {node}...")
                        node_report = report_func(cluster, node)
                        if 'results' in node_report and node in node_report['results']:
                            combined_results[node] = node_report['results'][node]

                    reports[check_id] = self.format_report_data(
                        check_id,
                        combined_results,
                        all_nodes["primary"] if all_nodes["primary"] else nodes_to_process[0],
                        all_nodes
                    )

        return reports

    def generate_queries_json(self, query_text_limit: int = 1000) -> Dict[str, List[str]]:
        """
        DEPRECATED: This method is no longer used.
        Query information is now only included in individual query_{queryid}.json files.

        Generate JSON with queryid lists per database.

        Args:
            query_text_limit: Not used anymore, kept for backward compatibility

        Returns:
            Dictionary with database names as keys, containing lists of queryids
        """
        logger.warning("DEPRECATED: generate_queries_json is no longer used")
        queries_with_text = self.get_queryid_queries_from_sink(query_text_limit)

        # Convert from {db: {queryid: text}} to {db: [queryid, ...]}
        queries_only = {}
        for db_name, queries in queries_with_text.items():
            queries_only[db_name] = list(queries.keys())

        return queries_only

    def extract_queryids_from_reports(self, reports: Dict[str, Any]) -> Dict[str, set]:
        """
        Extract all unique queryids from the hourly reports (K001-K007, M001-M003, N001).

        Args:
            reports: Dictionary of generated reports keyed by check_id

        Returns:
            Dictionary mapping database names to sets of queryids
        """
        queryids_by_db: Dict[str, set] = {}

        def extract_from_query_metrics(
            container: Dict,
            target_key: str = 'query_metrics',
            id_field: str = 'queryid'
        ):
            """
            Helper to extract queryids from a container that may have nested structure.

            Notes:
            - Different reports use different list keys for per-query items:
              - K001 uses 'query_metrics'
              - K003-K007 and M001-M003 use 'top_queries'
            - We only keep queryids when we can associate them with a db_name, because
              per-query file generation later needs (cluster, node, db, queryid) to query Prometheus.
            """
            if not isinstance(container, dict):
                return

            # Direct: container has query_metrics
            if target_key in container:
                for query in container.get(target_key, []):
                    qid = query.get(id_field)
                    if qid and str(qid) != '0':
                        # Try to find db_name from context or use a placeholder
                        yield str(qid), None

            # Check for 'data' wrapper: container -> data -> db_name -> query_metrics
            if 'data' in container and isinstance(container['data'], dict):
                for db_name, db_data in container['data'].items():
                    if isinstance(db_data, dict) and target_key in db_data:
                        for query in db_data.get(target_key, []):
                            qid = query.get(id_field)
                            if qid and str(qid) != '0':
                                yield str(qid), db_name

            # Direct db_name -> query_metrics (no data wrapper)
            for key, value in container.items():
                if key == 'data':
                    continue
                if isinstance(value, dict) and target_key in value:
                    for query in value.get(target_key, []):
                        qid = query.get(id_field)
                        if qid and str(qid) != '0':
                            yield str(qid), key

        # Reports with queryid field in query_metrics list
        pgss_reports = ['K001', 'K003', 'K004', 'K005', 'K006', 'K007', 'K008', 'M001', 'M002', 'M003']

        for report_id in pgss_reports:
            if report_id not in reports:
                continue

            report = reports[report_id]
            results = report.get('results', {})

            # Handle multi-node structure: results -> node_name -> data -> db_name -> query_metrics
            for node_key, node_data in results.items():
                if isinstance(node_data, dict):
                    # K001 uses 'query_metrics', while most other hourly/topk reports use 'top_queries'.
                    for list_key in ('query_metrics', 'top_queries'):
                        for queryid, db_name in extract_from_query_metrics(node_data, target_key=list_key):
                            if db_name:
                                if db_name not in queryids_by_db:
                                    queryids_by_db[db_name] = set()
                                queryids_by_db[db_name].add(queryid)

        # N001 Wait Events report - has query_id in queries_list under wait_event_types
        if 'N001' in reports:
            report = reports['N001']
            results = report.get('results', {})

            for node_key, node_data in results.items():
                if not isinstance(node_data, dict):
                    continue

                # Check for 'data' wrapper
                data_container = node_data.get('data', node_data)

                for db_name, db_data in data_container.items():
                    if not isinstance(db_data, dict):
                        continue

                    wait_types = db_data.get('wait_event_types', {})
                    if not wait_types:
                        continue

                    if db_name not in queryids_by_db:
                        queryids_by_db[db_name] = set()

                    for wait_type, wait_data in wait_types.items():
                        for query in wait_data.get('queries_list', []):
                            query_id = query.get('query_id')
                            if query_id and str(query_id) != '0':
                                queryids_by_db[db_name].add(str(query_id))

        # Log summary
        total_queryids = sum(len(qids) for qids in queryids_by_db.values())
        logger.info(f"Extracted {total_queryids} unique queryids from hourly reports across {len(queryids_by_db)} database(s)")

        return queryids_by_db

    # pg_stat_statements metrics of the per-query files (matching Dashboard 3): file key -> metric
    PGSS_QUERY_METRICS = {
        'calls': 'pgwatch_pg_stat_statements_calls',
        'exec_time_ms': 'pgwatch_pg_stat_statements_exec_time_total',
        'plan_time_ms': 'pgwatch_pg_stat_statements_plan_time_total',
        'rows': 'pgwatch_pg_stat_statements_rows',
        'shared_blks_hit_bytes': 'pgwatch_pg_stat_statements_shared_bytes_hit_total',
        'shared_blks_read_bytes': 'pgwatch_pg_stat_statements_shared_bytes_read_total',
        'shared_blks_dirtied_bytes': 'pgwatch_pg_stat_statements_shared_bytes_dirtied_total',
        'shared_blks_written_bytes': 'pgwatch_pg_stat_statements_shared_bytes_written_total',
        'wal_bytes': 'pgwatch_pg_stat_statements_wal_bytes',
        'wal_fpi': 'pgwatch_pg_stat_statements_wal_fpi',
        'wal_records': 'pgwatch_pg_stat_statements_wal_records',
        'temp_bytes_read': 'pgwatch_pg_stat_statements_temp_bytes_read',
        'temp_bytes_written': 'pgwatch_pg_stat_statements_temp_bytes_written',
        'blk_read_time_ms': 'pgwatch_pg_stat_statements_block_read_total',
        'blk_write_time_ms': 'pgwatch_pg_stat_statements_block_write_total',
        'jit_generation_time_ms': 'pgwatch_pg_stat_statements_jit_generation_time',
        'jit_inlining_time_ms': 'pgwatch_pg_stat_statements_jit_inlining_time',
        'jit_optimization_time_ms': 'pgwatch_pg_stat_statements_jit_optimization_time',
        'jit_emission_time_ms': 'pgwatch_pg_stat_statements_jit_emission_time',
    }

    # Statement ids per batched query: bounds the series each query reads on pgai-mon (#524)
    QUERYID_CHUNK = 100

    def get_query_metrics_from_prometheus(self, cluster: str, node_name: str, db_name: str,
                                          queryid: str, hours: int = 24) -> Dict[str, Any]:
        """
        Get all pg_stat_statements metrics for a specific query directly from Prometheus.
        Fetches daily totals for all metrics shown on Dashboard 3 (Single queryid analysis).
        The per-query files use get_queries_metrics_from_prometheus (#524); this one stays as
        the per-statement reference the tests compare it with.

        Args:
            cluster: Cluster name
            node_name: Node name
            db_name: Database name
            queryid: Query ID
            hours: Number of hours to aggregate (default: 24 for daily totals)

        Returns:
            Dictionary of metrics with daily totals
        """
        _esc = self._escape_promql_label
        metrics = {}

        # Build filters for this specific query
        filters = [
            f'cluster="{_esc(cluster)}"',
            f'node_name="{_esc(node_name)}"',
            f'datname="{_esc(db_name)}"',
            f'queryid="{_esc(queryid)}"'
        ]
        filter_str = '{' + ','.join(filters) + '}'

        # Time range - calculate exact 24h window (the run's window: the same hours as the K reports)
        end_s = self._run_window_end()
        start_s = end_s - (hours * 3600)  # Exact hours back from end

        # Fetch each metric
        for metric_key, metric_name in self.PGSS_QUERY_METRICS.items():
            try:
                # Query for total increase over the time range
                query = f'sum(increase({metric_name}{filter_str}[{hours}h]))'
                result = self.query_instant(query)

                if result.get('status') == 'success' and result.get('data', {}).get('result'):
                    for item in result['data']['result']:
                        value = float(item['value'][1]) if item.get('value') else 0
                        # Only include metrics that have non-zero values
                        if value > 0:
                            metrics[metric_key] = value
                        break
            except Exception:
                # Silently skip metrics that fail (some may not exist for older PG versions)
                pass

        # Add time range info
        metrics['time_range'] = {
            'hours': hours,
            'start_time': datetime.fromtimestamp(start_s).isoformat(),
            'end_time': datetime.fromtimestamp(end_s).isoformat()
        }

        return metrics

    def get_queries_metrics_from_prometheus(self, cluster: str, node_name: str, queryids: Sequence[str],
                                            hours: int = 24) -> Dict[Tuple[str, str], Dict[str, float]]:
        """The per-query file metrics of many statements on one node: {(datname, queryid): metrics},
        the same values get_query_metrics_from_prometheus returns for each one (non-zero only).
        One instant query per metric and chunk of QUERYID_CHUNK statements, instead of one per
        metric, statement and database (#524). A failed query leaves that metric out for its chunk."""
        _esc = self._escape_promql_label
        ids = sorted(set(str(q) for q in queryids if q))
        out: Dict[Tuple[str, str], Dict[str, float]] = {}
        for i in range(0, len(ids), self.QUERYID_CHUNK):
            chunk = ids[i:i + self.QUERYID_CHUNK]
            # PromQL anchors =~; queryids are integers, the escape covers anything else
            alt = '|'.join(re.sub(r'([\\.+*?()|\[\]{}^$])', r'\\\1', q) for q in chunk)
            filter_str = (f'{{cluster="{_esc(cluster)}",node_name="{_esc(node_name)}",'
                          f'queryid=~"{_esc(alt)}"}}')
            for metric_key, metric_name in self.PGSS_QUERY_METRICS.items():
                try:
                    result = self.query_instant(
                        f'sum by (datname, queryid) (increase({metric_name}{filter_str}[{hours}h]))')
                except Exception as e:
                    logger.error(f"Query error: {e}")
                    result = {}
                if not isinstance(result, dict) or result.get('status') != 'success':
                    logger.warning(f"Per-query files: {metric_key} on node {node_name} failed for "
                                   f"{len(chunk)} statements; left out of their files")
                    continue
                for item in (result.get('data') or {}).get('result') or []:
                    labels = item.get('metric') or {}
                    try:
                        value = float(item['value'][1]) if item.get('value') else 0
                    except (TypeError, ValueError, IndexError):
                        continue
                    if value > 0:
                        key = (labels.get('datname', ''), labels.get('queryid', ''))
                        out.setdefault(key, {})[metric_key] = value
        return out

    def generate_per_query_jsons(self, reports: Dict[str, Any], cluster: str,
                                 node_name: str = None,
                                 # 640 KB should be enough for anybody
                                 query_text_limit: int = 655360,
                                 hours: int = 24,
                                 write_immediately: bool = False,
                                 include_cluster_prefix: bool = True,
                                 api_url: str = None,
                                 token: str = None,
                                 report_id: str = None,
                                 reporting_nodes: Optional[Dict[str, Any]] = None,
                                 report_cluster: Optional[str] = None,
                                 file_prefix: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Generate individual JSON files for each query mentioned in hourly reports.
        Fetches all metrics directly from Prometheus (matching Dashboard 3).

        Args:
            reports: Dictionary of generated reports keyed by check_id
            cluster: Cluster name
            node_name: Node name (optional, will use primary if not specified)
            query_text_limit: Maximum number of characters for each query text
            hours: Number of hours for metric aggregation (default: 24)
            write_immediately: If True, write files immediately to reduce memory usage
            include_cluster_prefix: If True, prefix per-query filenames with "<cluster>_".
            reporting_nodes: Nodes of one reporting unit; no second topology discovery
            report_cluster: Output identity of that unit; cluster remains the metric label
            file_prefix: Filename prefix allocated across all reporting units of this run
            api_url: API URL for uploads (only used if write_immediately is True)
            token: API token for uploads (only used if write_immediately is True)
            report_id: Report ID for uploads (only used if write_immediately is True)

        Returns:
            List of dictionaries with 'filename' (and optionally 'data' if not written immediately)
        """
        logger.info("Generating per-query JSON files...")

        # Extract all queryids from reports
        queryids_by_db = self.extract_queryids_from_reports(reports)

        if not queryids_by_db:
            logger.warning("No queryids found in hourly reports")
            return []

        # Determine which nodes to include (match generate_all_reports logic)
        if node_name is None:
            nodes = reporting_nodes if reporting_nodes is not None else self.get_all_nodes(cluster)
            nodes_to_process: List[str] = []
            if nodes.get("primary"):
                nodes_to_process.append(nodes["primary"])
            nodes_to_process.extend(nodes.get("standbys", []))

            # If no nodes found, fall back to default
            if not nodes_to_process:
                logger.warning(f"No nodes found in cluster '{cluster}', using default 'node-01'")
                nodes_to_process = ["node-01"]
                nodes = {"primary": "node-01", "standbys": []}
        else:
            # Single node (backward compatibility)
            nodes_to_process = [node_name]
            nodes = {"primary": node_name, "standbys": []}

        # Get query texts from sink - fetch all since db names may differ between
        # prometheus (datname like 'target_database') and sink (dbname like 'target-database')
        db_names_list = list(queryids_by_db.keys())
        logger.info(f"Fetching query texts for {len(db_names_list)} database(s): {db_names_list}")
        query_texts = {}
        if report_cluster is None or report_cluster == cluster:
            query_texts = self.get_queryid_queries_from_sink(query_text_limit, db_names=None,
                                                         cluster=cluster, node_name=node_name)
        else:
            for n in nodes_to_process:
                texts = self.get_queryid_queries_from_sink(query_text_limit, db_names=None,
                                                         cluster=cluster, node_name=n)
                for db, queries in texts.items():
                    target = query_texts.setdefault(db, {})
                    for qid, text in queries.items():
                        target.setdefault(qid, text)

        query_files = []
        # Invert {db: set(queryid)} -> {queryid: set(db)}
        dbs_by_queryid: Dict[str, set] = {}
        for db_name, queryids in queryids_by_db.items():
            for qid in queryids:
                if not qid:
                    continue
                dbs_by_queryid.setdefault(qid, set()).add(db_name)

        total_queries = len(dbs_by_queryid)
        processed = 0

        # Every statement's metrics, per node, in a few queries (#524)
        metrics_by_node = {n: self.get_queries_metrics_from_prometheus(cluster, n, list(dbs_by_queryid), hours=hours)
                           for n in nodes_to_process}
        end_s = self._floor_hour(int(time.time()))
        start_s = end_s - (hours * 3600)
        time_range = {
            'hours': hours,
            'start_time': datetime.fromtimestamp(start_s).isoformat(),
            'end_time': datetime.fromtimestamp(end_s).isoformat()
        }

        # Process deterministically (helps debugging)
        for queryid in sorted(dbs_by_queryid.keys()):
            processed += 1
            dbs_for_query = sorted(list(dbs_by_queryid[queryid]))
            logger.info(f"Processing query {processed}/{total_queries}: {queryid[:20]}... (dbs={len(dbs_for_query)}, nodes={len(nodes_to_process)})")

            # Query text is expected to be identical across DBs; pick first non-empty.
            # Note: db names may differ between prometheus (datname) and sink (dbname),
            # so we search all databases in query_texts for the queryid.
            query_text = None
            for db_name in dbs_for_query:
                qt = (query_texts.get(db_name, {}) or {}).get(queryid)
                if qt:
                    query_text = qt
                    break
            # If not found by exact db match, search all dbs in sink
            if not query_text:
                for sink_db, sink_queries in query_texts.items():
                    qt = sink_queries.get(queryid)
                    if qt:
                        query_text = qt
                        break

            # Build results: results[node_name][db_name] = {"metrics": {...}}
            results_by_node: Dict[str, Dict[str, Any]] = {}
            for n in nodes_to_process:
                results_by_node[n] = {db_name: {"metrics": dict(metrics_by_node[n].get((db_name, queryid), {}))}
                                      for db_name in dbs_for_query}

            # Create filename (match per-check report prefix logic)
            # - Single-cluster: query_<queryid>.json
            # - Multi-cluster:  <cluster>_query_<queryid>.json
            output_cluster = report_cluster if report_cluster is not None else cluster
            prefix = file_prefix
            if prefix is None:
                prefix = quote(output_cluster, safe="") if output_cluster != cluster else cluster
            filename = f"{prefix}_query_{queryid}.json" if include_cluster_prefix else f"query_{queryid}.json"

            # Build the final JSON object (keep timestamptz as the last field)
            now = datetime.now(timezone.utc).isoformat()
            query_data = {
                "cluster_id": output_cluster,
                "query_id": queryid,
                "query_text": query_text,
                "nodes": nodes,
                "results": results_by_node,
            }
            if time_range:
                query_data["time_range"] = time_range
            query_data["timestamptz"] = now

            if write_immediately:
                # Write to disk immediately to reduce memory usage
                with open(filename, "w") as f:
                    json.dump(query_data, f, indent=2)
                logger.info(f"Generated query file: {filename}")

                # Upload if API credentials provided
                if api_url and token and report_id:
                    self.upload_report_file(api_url, token, report_id, filename)

                # Only store filename, not data
                query_files.append({"filename": filename})

                # Free memory immediately after writing
                del query_data
            else:
                # Store in memory (legacy behavior)
                query_files.append({
                    "filename": filename,
                    "data": query_data
                })

            # Free memory periodically to reduce peak usage
            if processed % 10 == 0:
                gc.collect()

        # Final cleanup
        del query_texts
        gc.collect()

        logger.info(f"Generated {len(query_files)} per-query JSON files")
        return query_files

    def get_all_clusters(self) -> List[str]:
        """
        Get all unique cluster names (projects) from the metrics.

        Returns:
            List of cluster names
        """
        # Query for all clusters using last_over_time to get recent values
        clusters_query = 'last_over_time(pgwatch_settings_configured[3h])'
        result = self.query_instant(clusters_query)

        cluster_set = set()

        if result.get('status') == 'success' and result.get('data', {}).get('result'):
            for item in result['data']['result']:
                cluster_name = item['metric'].get('cluster', '')
                if cluster_name:
                    cluster_set.add(cluster_name)
        else:
            # Debug output
            logger.info(f"Debug - get_all_clusters query status: {result.get('status')}")
            logger.info(f"Debug - get_all_clusters result count: {len(result.get('data', {}).get('result', []))}")

        if cluster_set:
            logger.info(f"Found {len(cluster_set)} cluster(s): {sorted(list(cluster_set))}")

        return sorted(list(cluster_set))

    def get_reporting_units(self, cluster: str = "local") -> List[Dict[str, Any]]:
        """
        Group each confirmed primary with its physical standbys.
        Uses pgwatch_db_stats_in_recovery_int to determine primary vs standby.

        Args:
            cluster: Cluster name

        Returns:
            Reporting names and node blocks; metric queries still use the original cluster
        """
        _esc = self._escape_promql_label
        # Query for all nodes in the cluster using last_over_time
        nodes_query = f'last_over_time(pgwatch_settings_configured{{cluster="{_esc(cluster)}"}}[3h])'
        result = self.query_instant(nodes_query)

        nodes = {"primary": None, "standbys": []}
        node_set = set()

        if result.get('status') == 'success' and result.get('data', {}).get('result'):
            for item in result['data']['result']:
                node_name = item['metric'].get('node_name', '')
                if node_name and node_name not in node_set:
                    node_set.add(node_name)

        # Convert to sorted list
        node_list = sorted(list(node_set))

        if node_list:
            logger.info(f"Found {len(node_list)} node(s) in cluster '{cluster}': {node_list}")
        else:
            logger.warning(f"No nodes found in cluster '{cluster}'")

        # Use pgwatch_db_stats_in_recovery_int to determine primary vs standby
        # in_recovery = 0 means primary, in_recovery = 1 means standby
        unknown_nodes = []
        primaries = []
        system_ids = {}
        for node_name in node_list:
            recovery_query = f'last_over_time(pgwatch_db_stats_in_recovery_int{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
            recovery_result = self.query_instant(recovery_query)

            if recovery_result.get('status') != 'success' or not recovery_result.get('data', {}).get('result'):
                unknown_nodes.append(node_name)
                continue

            rows = recovery_result['data']['result']
            # pgai-mon labels these rows with pg_control_system()'s system identifier.
            # Keep it as text: converting a 64-bit identifier to float loses bits.
            ids = {row.get('metric', {}).get('sys_id') for row in rows}
            if len(ids) == 1 and next(iter(ids)):
                system_ids[node_name] = next(iter(ids))
            in_recovery_value = float(recovery_result['data']['result'][0]['value'][1])
            is_standby = (in_recovery_value > 0)
            logger.info(f"Node '{node_name}': in_recovery={int(in_recovery_value)} ({'standby' if is_standby else 'primary'})")

            if is_standby:
                nodes["standbys"].append(node_name)
            else:
                primaries.append(node_name)
                if nodes["primary"] is None:
                    nodes["primary"] = node_name

        if unknown_nodes:
            logger.warning(f"Nodes with unknown roles in cluster '{cluster}' (no recovery data): {unknown_nodes}")
            # Preserve the old fallback without displacing a confirmed primary.
            for node_name in unknown_nodes:
                if nodes["primary"] is None:
                    nodes["primary"] = node_name
                else:
                    nodes["standbys"].append(node_name)
            nodes["standbys"].sort()

        if len(primaries) <= 1:
            logger.info(f"Result: primary={nodes['primary']}, replicas={nodes['standbys']}")
            return [{"cluster": cluster, "nodes": nodes}]

        units = [{"cluster": f"{cluster}/{primary}",
                  "nodes": {"primary": primary, "standbys": []}} for primary in primaries]
        unassigned = []
        for standby in nodes["standbys"]:
            matches = [unit for unit in units
                       if standby not in unknown_nodes and system_ids.get(standby)
                       and system_ids.get(unit["nodes"]["primary"]) == system_ids[standby]]
            if len(matches) == 1:
                matches[0]["nodes"]["standbys"].append(standby)
            else:
                units[0]["nodes"]["standbys"].append(standby)
                unassigned.append(standby)
        kept = (f"Nodes without a unique primary assignment: {unassigned}; "
                f"keeping them with first primary '{primaries[0]}'. ") if unassigned else ""
        logger.warning(
            f"Multiple primary nodes detected in cluster '{cluster}': {primaries}; "
            f"generating one report per primary. {kept}"
            "Assign unrelated nodes separate clusters with mon targets add --cluster <name> "
            "(custom_tags.cluster in instances.yml for existing targets).")
        return units

    def get_all_nodes(self, cluster: str = "local") -> Dict[str, Any]:
        """Nodes of the first reporting unit, for callers generating a single report."""
        return self.get_reporting_units(cluster)[0]["nodes"]

    def get_all_databases(self, cluster: str = "local", node_name: str = "node-01") -> List[str]:
        """
        Get all databases from the metrics.

        Args:
            cluster: Cluster name
            node_name: Node name

        Returns:
            List of database names
        """
        _esc = self._escape_promql_label
        # Build a source-agnostic database list by unifying labels from:
        # 1) Generic per-database metric (wraparound) → datname
        # 2) Custom index reports → datname or real_dbname
        # 3) Btree bloat (for completeness) → datname
        databases: List[str] = []
        database_set = set()

        # Helper to add a name safely
        def add_db(name: str) -> None:
            if name and name not in self.excluded_databases and name not in database_set:
                database_set.add(name)
                databases.append(name)

        # 1) Generic per-database metric
        wrap_q = f'last_over_time(pgwatch_pg_database_wraparound_age_datfrozenxid{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        wrap_res = self.query_instant(wrap_q)
        if wrap_res.get('status') == 'success' and wrap_res.get('data', {}).get('result'):
            for item in wrap_res['data']['result']:
                add_db(item["metric"].get("datname", ""))

        # 2) Custom reports: dbname is the monitoring source, never a database.
        unused_q = f'last_over_time(pgwatch_unused_indexes_index_size_bytes{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        unused_res = self.query_instant(unused_q)
        if unused_res.get('status') == 'success' and unused_res.get('data', {}).get('result'):
            for item in unused_res['data']['result']:
                add_db(item["metric"].get("datname", ""))

        redun_q = f'last_over_time(pgwatch_redundant_indexes_index_size_bytes{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        redun_res = self.query_instant(redun_q)
        if redun_res.get('status') == 'success' and redun_res.get('data', {}).get('result'):
            for item in redun_res['data']['result']:
                add_db(item["metric"].get("datname") or item["metric"].get("real_dbname", ""))

        # 3) Btree bloat family
        bloat_q = f'last_over_time(pgwatch_pg_btree_bloat_bloat_pct{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        bloat_res = self.query_instant(bloat_q)
        if bloat_res.get('status') == 'success' and bloat_res.get('data', {}).get('result'):
            for item in bloat_res['data']['result']:
                add_db(item["metric"].get("datname", ""))

        # 4) pg_stat_statements metrics (calls)
        pgss_q = f'last_over_time(pgwatch_pg_stat_statements_calls{{cluster="{_esc(cluster)}", node_name="{_esc(node_name)}"}}[3h])'
        pgss_res = self.query_instant(pgss_q)
        if pgss_res.get('status') == 'success' and pgss_res.get('data', {}).get('result'):
            for item in pgss_res['data']['result']:
                add_db(item["metric"].get("datname", ""))

        # 5) Wait events
        wait_q = (
            'group by (datname) ('
            f'last_over_time(pgwatch_wait_events_total{{cluster="{_esc(cluster)}", '
            f'node_name="{_esc(node_name)}", datname=~".+", '
            'datname!="server_process"}[3h])'
            ')'
        )
        wait_res = self.query_instant(wait_q)
        if wait_res.get('status') == 'success' and wait_res.get('data', {}).get('result'):
            for item in wait_res['data']['result']:
                datname = item["metric"].get("datname", "")
                if datname != "server_process":
                    add_db(datname)

        return databases

    def _get_pgss_metrics_data_by_db(self, cluster: str, node_name: str, db_name: str, start_time: datetime,
                                     end_time: datetime) -> List[Dict[str, Any]]:
        """
        Get pg_stat_statements metrics data for a specific database between two time points.

        Args:
            cluster: Cluster name
            node_name: Node name
            db_name: Database name
            start_time: Start datetime
            end_time: End datetime

        Returns:
            List of query metrics with calculated differences for the specific database
        """
        _esc = self._escape_promql_label
        # Metric name mapping for cleaner output
        METRIC_NAME_MAPPING = {
            'calls': 'calls',
            'exec_time_total': 'total_time',
            'rows': 'rows',
            'shared_bytes_hit_total': 'shared_blks_hit',
            'shared_bytes_read_total': 'shared_blks_read',
            'shared_bytes_dirtied_total': 'shared_blks_dirtied',
            'shared_bytes_written_total': 'shared_blks_written',
            'block_read_total': 'blk_read_time',
            'block_write_total': 'blk_write_time'
        }

        # Build filters including database
        filters = [f'cluster="{_esc(cluster)}"', f'node_name="{_esc(node_name)}"', f'datname="{_esc(db_name)}"']
        filter_str = '{' + ','.join(filters) + '}'

        # Get all pg_stat_statements metrics
        all_metrics = [
            'pgwatch_pg_stat_statements_calls',
            'pgwatch_pg_stat_statements_exec_time_total',
            'pgwatch_pg_stat_statements_rows',
            'pgwatch_pg_stat_statements_shared_bytes_hit_total',
            'pgwatch_pg_stat_statements_shared_bytes_read_total',
            'pgwatch_pg_stat_statements_shared_bytes_dirtied_total',
            'pgwatch_pg_stat_statements_shared_bytes_written_total',
            'pgwatch_pg_stat_statements_block_read_total',
            'pgwatch_pg_stat_statements_block_write_total'
        ]

        # Get metrics at start and end times
        start_data = []
        end_data = []

        metrics_found = 0

        for metric in all_metrics:
            metric_with_filters = f'{metric}{filter_str}'

            try:
                # Query metrics around start time - use instant queries at specific timestamps
                start_result = self.query_range(metric_with_filters, start_time - timedelta(minutes=1),
                                                start_time + timedelta(minutes=1))
                if start_result:
                    start_data.extend(start_result)
                    metrics_found += 1

                # Query metrics around end time
                end_result = self.query_range(metric_with_filters, end_time - timedelta(minutes=1),
                                              end_time + timedelta(minutes=1))
                if end_result:
                    end_data.extend(end_result)

            except Exception as e:
                logger.warning(f"Failed to query metric {metric} for database {db_name}: {e}")
                continue

        if metrics_found == 0:
            logger.warning(f"No pg_stat_statements metrics found for database {db_name}")
            logger.info(f"Checked time range: {start_time.isoformat()} to {end_time.isoformat()}")

        # Process the data to calculate differences
        result = self._process_pgss_data(start_data, end_data, start_time, end_time, METRIC_NAME_MAPPING)

        if not result:
            logger.warning(f"_process_pgss_data returned empty result for database {db_name}")

        return result

    def create_report(self, api_url, token, project_name, epoch):
        """
        Create a new report in the API.

        Args:
            api_url: API URL
            token: API token
            project_name: Project name (cluster identifier)
            epoch: Epoch identifier

        Returns:
            Report ID or None if creation fails
        """
        request_data = {
            "access_token": token,
            "project": project_name,
            "epoch": epoch,
        }

        try:
            response = make_request(api_url, "/rpc/checkup_report_create", request_data)
            report_id = response.get("report_id")
            if not report_id:
                message = response.get("message", "Cannot create report.")
                logger.warning(f"{message}")
                return None

            logger.info(f"Created report ID: {report_id}")
            return int(report_id)
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if hasattr(e, 'response') else 'unknown'
            if status == 404:
                logger.warning("API endpoint not available (404). Reports will be saved locally only.")
            elif status == 400:
                logger.info(f"Request data: {len(json.dumps(request_data))} chars")
                logger.warning("API rejected request (400 Bad Request). Reports will be saved locally only.")
                logger.warning("This may indicate authentication issues or API format changes.")
            else:
                logger.error(f"Failed to create report (HTTP {status}): {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to create report: {e}")
            return None

    def upload_report_file(self, api_url, token, report_id, path):
        """
        Upload a report file to the API.

        Note: The API endpoint may not be available in all deployments.
        Use --no-upload flag to skip API uploads.
        """
        file_type = os.path.splitext(path)[1].lower().lstrip(".")
        file_name = os.path.basename(path)

        data = Path(path).read_text(encoding="utf-8")

        # Prefer extracting check_id from JSON payload (filenames vary: A002.json, cluster_A002.json, etc.)
        # Per-query JSON files intentionally do not have checkId (see reporter/schemas/query.schema.json).
        check_id = ""
        generate_issue = False
        if file_type == "json":
            try:
                payload = json.loads(data)
                if isinstance(payload, dict):
                    maybe = payload.get("checkId")
                    if isinstance(maybe, str) and maybe:
                        check_id = maybe
                        generate_issue = True
            except Exception:
                logger.warning(f"Upload: failed to parse JSON file '{file_name}', uploading without check_id")
                # Keep check_id empty / generate_issue False to avoid mislabeling.
                pass

        request_data = {
            "access_token": token,
            "checkup_report_id": report_id,
            "check_id": check_id,
            "filename": file_name,
            "data": data,
            "type": file_type,
            "generate_issue": generate_issue
        }

        try:
            # Try the primary endpoint
            response = make_request(api_url, "/rpc/checkup_report_file_post", request_data)
            if not isinstance(response, dict):
                raise ValueError("Upload acknowledgement has no valid chunk id")
            if "message" in response:
                raise Exception(response["message"])
            chunk_id = response.get("report_chunck_id")
            if chunk_id is None:
                chunk_id = response.get("report_chunk_id")
            if isinstance(chunk_id, str) and chunk_id.isdecimal():
                chunk_id = int(chunk_id)
            if type(chunk_id) is not int or chunk_id <= 0:
                raise ValueError("Upload acknowledgement has no valid chunk id")
            logger.info(f"Uploaded: {file_name}")
            return
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if hasattr(e, 'response') else 'unknown'
            if status == 404:
                logger.warning(f"Upload endpoint not available (404). File saved locally: {path}")
            elif status == 400:
                logger.warning(f"Upload rejected by API (400 Bad Request). File saved locally: {path}")
                logger.warning("This may indicate the API endpoint format has changed or authentication issue.")
            else:
                logger.error(f"Upload failed for {file_name} (HTTP {status}). File saved locally: {path}")
            logger.info("Use --no-upload flag to skip API uploads and suppress these warnings.")
        except Exception as e:
            logger.error(f"Upload failed for {file_name}: {e}")
            logger.info(f"File saved locally: {path}")
        self.failed_uploads.setdefault(report_id, []).append(file_name)

    def finish_report(self, api_url, token, report_id, error=None):
        """
        Close a report created by create_report: `completed` when every
        upload succeeded, `failed` when one did not or `error` is set.

        checkup_report_create leaves a report `pending`; nothing else ever
        changes that. A failed report carries its reason (platform-all !960);
        an API older than that answers 404 to it, and gets the status alone.
        A failure here is logged, never raised: the files are already up.
        """
        failed = self.failed_uploads.pop(report_id, [])
        if error is not None:
            status, reason = "failed", f"the reporter raised: {error}"
        elif failed:
            status, reason = "failed", f"{len(failed)} file(s) failed to upload: {', '.join(failed)}"
        else:
            status, reason = "completed", None

        request_data = {"access_token": token, "report_id": report_id, "status": status}
        try:
            if reason:
                try:
                    make_request(api_url, "/rpc/checkup_report_status_update", {**request_data, "reason": reason})
                except requests.exceptions.HTTPError as e:
                    if getattr(e.response, "status_code", None) != 404:
                        raise
                    make_request(api_url, "/rpc/checkup_report_status_update", request_data)
            else:
                make_request(api_url, "/rpc/checkup_report_status_update", request_data)
        except Exception as e:
            logger.error(f"Could not mark report {report_id} {status}: {e}")
            return
        if reason:
            logger.warning(f"Report {report_id} marked failed: {reason}")
        else:
            logger.info(f"Report {report_id} marked completed")


def make_request(api_url, endpoint, request_data):
    url = api_url + endpoint
    response = requests.post(url, json=request_data, headers=cf_access_headers(url), timeout=30,
                             allow_redirects=False)
    if 300 <= response.status_code < 400:
        raise requests.HTTPError("Platform API redirected the request", response=response)
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description='Generate PostgreSQL reports using PromQL')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--prometheus-url', default='http://sink-prometheus:9090',
                        help='Prometheus URL (default: http://sink-prometheus:9090)')
    parser.add_argument('--mon-url', default=os.environ.get('PGAI_MON_URL') or None,
                        help='pgai-mon URL (default: $PGAI_MON_URL); replaces --prometheus-url and --postgres-sink-url')
    parser.add_argument('--postgres-sink-url', default='postgresql://pgwatch@sink-postgres:5432/measurements',
                        help='Postgres sink connection string (default: postgresql://pgwatch@sink-postgres:5432/measurements)')
    parser.add_argument('--cluster', default=None,
                        help='Cluster name (default: auto-detect all clusters)')
    parser.add_argument('--node-name', default=None,
                        help='Node name (default: auto-detect all nodes when combine-nodes is true)')
    parser.add_argument('--no-combine-nodes', action='store_true', default=False,
                        help='Disable combining primary and replica reports into single report')
    parser.add_argument('--check-id',
                        choices=['A002', 'A003', 'A004', 'A005', 'A007', 'D001', 'D004', 'F001', 'F002', 'F004', 'F005', 'G001', 'G003', 'H001', 'H002',
                                 'H004', 'K001', 'K003', 'K004', 'K005', 'K006', 'K007', 'K008', 'M001', 'M002', 'M003', 'N001', 'ALL'],
                        help='Specific check ID to generate (default: ALL)')
    parser.add_argument('--sources-path', default=None,
                        help='pgwatch sources file with each node\'s connection (A005); default: '
                             '$REPORTER_SOURCES_PATH or /postgres_ai_configs/pgwatch-prometheus/sources.yml')
    parser.add_argument('--output', default='-',
                        help='Output file (default: stdout)')
    parser.add_argument('--api-url', default='https://postgres.ai/api/general')
    # The API token from the environment when not given: a token in argv is visible to every
    # process on the host (ps), as on the shared monitoring machine (platform-all#1378).
    parser.add_argument('--token', default=os.environ.get('PGAI_API_TOKEN') or '')
    parser.add_argument('--project-name', default=None,
                        help='Project name for API upload (required when uploading)')
    parser.add_argument('--epoch', default='1')
    parser.add_argument('--no-upload', action='store_true', default=False,
                        help='Do not upload reports to the API')
    parser.add_argument('--exclude-databases', type=str, default=None,
                        help='Comma-separated list of additional databases to exclude from reports '
                             f'(default exclusions: {", ".join(sorted(PostgresReportGenerator.DEFAULT_EXCLUDED_DATABASES))})')
    parser.add_argument('--use-current-time', action='store_true', default=False,
                        help='Use current time instead of flooring to hour boundary. '
                             'Useful for testing with recently collected data.')

    args = parser.parse_args()

    # Parse excluded databases
    excluded_databases = None
    if args.exclude_databases:
        excluded_databases = [db.strip() for db in args.exclude_databases.split(',')]

    generator = PostgresReportGenerator(
        args.prometheus_url, args.postgres_sink_url, excluded_databases,
        use_current_time=args.use_current_time, sources_path=args.sources_path,
        mon_url=args.mon_url
    )

    # Test connection
    if not generator.test_connection():
        logger.error("Cannot connect to pgai-mon. Make sure it's running and accessible." if getattr(generator, 'mon', None) else
                     "Cannot connect to Prometheus. Make sure it's running and accessible.")
        sys.exit(1)

    try:
        # Discover all clusters if not specified
        clusters_to_process = []
        if args.cluster:
            clusters_to_process = [args.cluster]
        else:
            clusters_to_process = generator.get_all_clusters()
            if not clusters_to_process:
                logger.warning("No clusters found, using default 'local'")
                clusters_to_process = ['local']
                if not args.no_upload:
                    # No target has data yet (e.g. a first run before pgwatch's
                    # first fetch). A report of the fallback cluster is empty and
                    # would read as "no issues": keep it local, do not upload.
                    logger.warning("No target has data in Prometheus; skipping the upload "
                                   "of the 'local' fallback report. The next run retries.")
                    args.no_upload = True
            else:
                logger.info(f"Discovered clusters: {clusters_to_process}")

        reporting_units = []
        for cluster in clusters_to_process:
            if args.check_id in (None, 'ALL') and not args.no_combine_nodes and args.node_name is None:
                units = generator.get_reporting_units(cluster)
                reporting_units.extend((cluster, unit["cluster"], unit["nodes"]) for unit in units)
            else:
                reporting_units.append((cluster, cluster, None))

        # Reserve ordinary names first, including names that look like a split unit's suffix.
        used_prefixes = {cluster for cluster, report_cluster, _ in reporting_units if cluster == report_cluster}
        file_prefixes = {}
        for cluster, report_cluster, _ in sorted(reporting_units, key=lambda unit: (unit[0], unit[1])):
            prefix = cluster
            if report_cluster != cluster:
                base = quote(report_cluster, safe="")
                prefix = base
                suffix = 2
                while prefix in used_prefixes:
                    prefix = f"{base}_{suffix}"
                    suffix += 1
                used_prefixes.add(prefix)
            file_prefixes[(cluster, report_cluster)] = prefix

        # Keep the metric label separate from the reporting unit's output name.
        for cluster, report_cluster, reporting_nodes in reporting_units:
            logger.info("=" * 60)
            logger.info(f"Processing reporting unit: {report_cluster}")
            file_prefix = file_prefixes[(cluster, report_cluster)]
            logger.info("=" * 60)

            # Set default node_name if not provided and not combining nodes
            combine_nodes = not args.no_combine_nodes
            if args.node_name is None and not combine_nodes:
                args.node_name = "node-01"

            if args.check_id == 'ALL' or args.check_id is None:
                # Generate all reports for this cluster
                report_id = None
                if not args.no_upload:
                    project_name = args.project_name
                    if not project_name:
                        # No default (cluster-name fallback removed): a project
                        # name is required to upload. Skip the upload for this
                        # cluster; report_id stays None so all downstream
                        # uploads are disabled too.
                        logger.error("project name is required for upload (--project-name); skipping upload")
                    else:
                        report_id = generator.create_report(args.api_url, args.token, project_name, args.epoch)
                        # If report creation failed, disable uploads for this cluster
                        if report_id is None:
                            logger.info(f"Skipping API uploads for cluster {cluster}")

                try:
                    reports = generator.generate_all_reports(cluster, args.node_name, combine_nodes,
                                                             reporting_nodes=reporting_nodes)

                    # Generate per-query JSON files BEFORE deleting reports (needs queryids from reports)
                    # Use write_immediately=True to avoid accumulating all data in memory
                    logger.info("Generating per-query JSON files (streaming mode to reduce memory usage)...")
                    query_files = generator.generate_per_query_jsons(
                        reports, cluster, node_name=args.node_name,
                        # 640 KB should be enough for anybody
                        query_text_limit=66560, hours=24,
                        write_immediately=True,
                        include_cluster_prefix=(len(reporting_units) > 1),
                        reporting_nodes=reporting_nodes, report_cluster=report_cluster,
                        file_prefix=file_prefix,
                        api_url=args.api_url if (not args.no_upload and report_id) else None,
                        token=args.token if (not args.no_upload and report_id) else None,
                        report_id=report_id if (not args.no_upload and report_id) else None
                    )

                    # Clean up query files list
                    del query_files
                    gc.collect()

                    # Save reports with cluster name prefix
                    for report_key in list(reports.keys()):  # Use list() to avoid dict modification during iteration
                        output_filename = f"{file_prefix}_{report_key}.json" if len(reporting_units) > 1 else f"{report_key}.json"
                        with open(output_filename, "w") as f:
                            json.dump(reports[report_key], f, indent=2)
                        logger.info(f"Generated report: {output_filename}")
                        if not args.no_upload and report_id:
                            generator.upload_report_file(args.api_url, args.token, report_id, output_filename)

                        # Free memory immediately after writing each report
                        del reports[report_key]
                        if len(reports) > 0 and len(reports) % 5 == 0:
                            gc.collect()

                    # Free memory after writing all reports to disk
                    del reports
                    gc.collect()
                except Exception as e:
                    if report_id:
                        generator.finish_report(args.api_url, args.token, report_id, error=e)
                    raise
                if report_id:
                    generator.finish_report(args.api_url, args.token, report_id)
            else:
                # Generate specific report - use node_name or default
                if args.node_name is None:
                    args.node_name = "node-01"

                # For D004, F001, G001 - generate A003 first and derive from it
                a003_report = None
                if args.check_id in ('D001', 'D004', 'F001', 'G001', 'G003'):
                    print(f"Generating A003 first for {args.check_id}...")
                    a003_report = generator.generate_a003_settings_report(cluster, args.node_name)

                if args.check_id == 'A002':
                    report = generator.generate_a002_version_report(cluster, args.node_name)
                elif args.check_id == 'A005':
                    report = generator.generate_a005_extensions_report(cluster, args.node_name)
                elif args.check_id == 'G003':
                    report = generator.generate_g003_timeouts_report(a003_report, cluster, args.node_name)
                elif args.check_id == 'D001':
                    report = generator.generate_d001_logging_report(a003_report, cluster, args.node_name)
                elif args.check_id == 'A003':
                    report = generator.generate_a003_settings_report(cluster, args.node_name)
                elif args.check_id == 'A004':
                    report = generator.generate_a004_cluster_report(cluster, args.node_name)
                elif args.check_id == 'A007':
                    report = generator.generate_a007_altered_settings_report(cluster, args.node_name)
                elif args.check_id == 'D004':
                    if a003_report:
                        report = generator.generate_d004_from_a003(a003_report, cluster, args.node_name)
                    else:
                        report = generator.generate_d004_pgstat_settings_report(cluster, args.node_name)
                elif args.check_id == 'F001':
                    if a003_report:
                        report = generator.generate_f001_from_a003(a003_report, args.node_name, cluster)
                    else:
                        report = generator.generate_f001_autovacuum_settings_report(cluster, args.node_name)
                elif args.check_id == 'F002':
                    report = generator.generate_f002_wraparound_report(cluster, args.node_name)
                elif args.check_id == 'F004':
                    report = generator.generate_f004_heap_bloat_report(cluster, args.node_name)
                elif args.check_id == 'F005':
                    report = generator.generate_f005_btree_bloat_report(cluster, args.node_name)
                elif args.check_id == 'G001':
                    if a003_report:
                        report = generator.generate_g001_from_a003(a003_report, args.node_name, cluster)
                    else:
                        report = generator.generate_g001_memory_settings_report(cluster, args.node_name)
                elif args.check_id == 'H001':
                    report = generator.generate_h001_invalid_indexes_report(cluster, args.node_name)
                elif args.check_id == 'H002':
                    report = generator.generate_h002_unused_indexes_report(cluster, args.node_name)
                elif args.check_id == 'H004':
                    report = generator.generate_h004_redundant_indexes_report(cluster, args.node_name)
                elif args.check_id == 'K001':
                    report = generator.generate_k001_query_calls_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'K003':
                    report = generator.generate_k003_top_queries_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'K004':
                    report = generator.generate_k004_temp_bytes_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'K005':
                    report = generator.generate_k005_wal_bytes_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'K006':
                    report = generator.generate_k006_shared_read_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'K007':
                    report = generator.generate_k007_shared_hit_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'K008':
                    report = generator.generate_k008_shared_hit_read_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'M001':
                    report = generator.generate_m001_mean_time_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'M002':
                    report = generator.generate_m002_rows_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'M003':
                    report = generator.generate_m003_io_time_report(cluster, args.node_name, time_range_minutes=1440)
                elif args.check_id == 'N001':
                    report = generator.generate_n001_wait_events_report(cluster, args.node_name, hours=24)

                # Determine output filename
                base_name = f"{cluster}_{args.check_id}" if len(clusters_to_process) > 1 else args.check_id
                output_filename = f"{base_name}.json" if args.output == '-' else args.output

                # Output JSON report
                if args.output == '-' and len(clusters_to_process) == 1:
                    # Report payload to stdout must remain raw JSON (not prefixed with log metadata).
                    sys.stdout.write(json.dumps(report, indent=2) + "\n")
                else:
                    with open(output_filename, 'w') as f:
                        json.dump(report, f, indent=2)
                    logger.info(f"Report written to {output_filename}")
                    if not args.no_upload:
                        project_name = args.project_name
                        if not project_name:
                            # No default (cluster-name fallback removed): a
                            # project name is required to upload. Skip the
                            # upload for this report.
                            logger.error("project name is required for upload (--project-name); skipping upload")
                        else:
                            report_id = generator.create_report(args.api_url, args.token, project_name, args.epoch)
                            if report_id:
                                try:
                                    generator.upload_report_file(args.api_url, args.token, report_id, output_filename)
                                except Exception as e:
                                    generator.finish_report(args.api_url, args.token, report_id, error=e)
                                    raise
                                generator.finish_report(args.api_url, args.token, report_id)

            # Free memory after processing each cluster
            logger.info(f"Freeing memory after processing cluster {cluster}...")

            # Close and reconnect postgres to free any accumulated memory
            if generator.pg_conn:
                logger.info("Reconnecting to Postgres sink to free memory...")
                generator.close_postgres_sink()
                # Connection will be recreated on next use

            gc.collect()

    except Exception as e:
        logger.error(f"Error generating reports: {e}")
        raise e
        sys.exit(1)
    finally:
        # Clean up postgres connection
        generator.close_postgres_sink()


if __name__ == "__main__":
    main()
