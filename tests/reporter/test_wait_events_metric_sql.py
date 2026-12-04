"""Live-PostgreSQL coverage: the wait_events sampler counts its own session as 0 (#565).

The `wait_events` metric in config/pgwatch-prometheus/metrics.yml counts the
active sessions of pg_stat_activity per database and wait event. pgwatch runs
it on its own connection, which is active while the query runs. Counted, that
session added one `CPU*` active session to the monitored database at every
sample, a constant 1.0 on an idle server.

The sampler keeps its own row (CPU*:CPU*, no query_id) but counts it as 0, so
an idle database still has a sample at every scrape: 0 active sessions, which
readers can tell apart from "monitoring is down" (no sample at all).

Each SQL variant runs in a throwaway database:
- with one session sleeping in pg_sleep(): that session (Timeout:PgSleep) at 1
  and the sampler's row at 0;
- with no other session: only the sampler's row, at 0, at every run;
- with one session on CPU with no query_id: that session at 1 in the
  sampler's row, never 2 and never 0.

Marked `integration` + `requires_postgres`; the CI reporter:tests job runs it
under `--run-integration`.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import threading
import time
from typing import Iterator, Optional, Tuple
import uuid

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_YML = PROJECT_ROOT / "config/pgwatch-prometheus/metrics.yml"

#: How long the test session may take to show as active, and to end at teardown.
SESSION_READY_TIMEOUT_S = 10
SESSION_JOIN_TIMEOUT_S = 10
#: The sleeping session outlives the test; it is cancelled at teardown.
SLEEP_S = 60
#: Runs of each SQL variant in the idle database: a sample at every one.
IDLE_RUNS = 3

#: The sampler's own row, counted as 0: (wait_event_type, wait_event, query_id, total).
SAMPLER_ROW = ("CPU*", "CPU*", None, 0)


def _load_sqls(metric_name: str) -> dict:
    metrics = yaml.safe_load(METRICS_YML.read_text())
    sqls = metrics["metrics"][metric_name]["sqls"]
    return {int(v): s.rstrip().rstrip(";") for v, s in sqls.items()}


def _connection_kwargs() -> dict:
    kwargs = {}
    for env, key in (("PGHOST", "host"), ("PGPORT", "port"), ("PGUSER", "user"), ("PGPASSWORD", "password")):
        if os.environ.get(env):
            kwargs[key] = os.environ[env]
    return kwargs


@contextmanager
def _throwaway_db(session_sql: Optional[str] = None,
                  ready: Optional[Tuple[str, Optional[str]]] = None,
                  no_query_id: bool = False) -> Iterator[str]:
    """A throwaway database; yields its name. With session_sql, one session runs it there until
    teardown, and the database is yielded once that session's (state, wait_event) is `ready`.
    With no_query_id, that session runs with compute_query_id off (PG 14+)."""
    import psycopg2
    from psycopg2 import sql

    kwargs = _connection_kwargs()
    bootstrap_db = os.environ.get("PGDATABASE", "postgres")
    is_ci = os.environ.get("CI", "").lower() in ("true", "1", "yes")
    test_db = f"test_wait_events_{uuid.uuid4().hex[:12]}"
    test_db_ident = sql.Identifier(test_db)

    try:
        admin = psycopg2.connect(dbname=bootstrap_db, **kwargs)
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute(sql.SQL("create database {}").format(test_db_ident))
    except psycopg2.OperationalError as exc:
        if is_ci:
            raise RuntimeError(f"PostgreSQL connection failed in CI: {exc}") from exc
        pytest.skip(f"PostgreSQL not available: {exc}")

    session = thread = session_pid = None
    try:
        if session_sql:
            session = psycopg2.connect(dbname=test_db, **kwargs)
            session.autocommit = True
            session_pid = session.get_backend_pid()
            if no_query_id:
                with session.cursor() as cur:
                    cur.execute("set compute_query_id = off")

            def _run():
                try:
                    with session.cursor() as cur:
                        cur.execute(session_sql)
                except psycopg2.Error:
                    pass  # cancelled at teardown

            thread = threading.Thread(target=_run, daemon=True)
            thread.start()
            deadline = time.monotonic() + SESSION_READY_TIMEOUT_S
            with admin.cursor() as cur:
                while True:
                    cur.execute("select state, wait_event from pg_stat_activity where pid = %s", (session_pid,))
                    if cur.fetchone() == ready:
                        break
                    assert time.monotonic() < deadline, f"the test session never showed as {ready}"
                    time.sleep(0.1)
        yield test_db
    finally:
        with admin.cursor() as cur:
            if session_pid is not None:
                cur.execute("select pg_cancel_backend(%s)", (session_pid,))
        if thread is not None:
            thread.join(timeout=SESSION_JOIN_TIMEOUT_S)
        if session is not None:
            session.close()
        with admin.cursor() as cur:
            cur.execute("select pg_terminate_backend(pid) from pg_stat_activity where datname = %s", (test_db,))
            cur.execute(sql.SQL("drop database if exists {}").format(test_db_ident))
        admin.close()


def _sample(dbname: str, runs: int = 1) -> dict:
    """Runs each SQL variant on a connection to `dbname`, as pgwatch does, `runs` times.
    Returns {variant: [rows of run 1, rows of run 2, ...]}; a row is (type, event, query_id,
    total) for `dbname`, and a list of the server_process totals."""
    import psycopg2

    sqls = _load_sqls("wait_events")
    assert sqls, "wait_events has no SQL"
    sampler = psycopg2.connect(dbname=dbname, **_connection_kwargs())
    sampler.autocommit = True
    got, server = {}, []
    try:
        if sampler.server_version >= 140000:
            # The sampler's own query gets an ID, as with pg_stat_statements loaded, so the PG 14+
            # variant's nulling of its own query_id is tested; CI's stock server computes none.
            with sampler.cursor() as cur:
                cur.execute("set compute_query_id = on")
        for version, sql_text in sqls.items():
            for _ in range(runs):
                with sampler.cursor() as cur:
                    cur.execute(
                        "select tag_datname, tag_wait_event_type, tag_wait_event, "
                        "to_jsonb(m)->>'tag_query_id', total "
                        f"from ({sql_text}) m where tag_datname in (%s, 'server_process') "
                        "order by 2, 3, 4",
                        (dbname,),
                    )
                    rows = cur.fetchall()
                got.setdefault(version, []).append([r[1:] for r in rows if r[0] == dbname])
                server += [r[4] for r in rows if r[0] == "server_process"]
    finally:
        sampler.close()
    return {"db": got, "server_process_totals": server}


@pytest.mark.integration
@pytest.mark.requires_postgres
def test_wait_events_does_not_count_its_own_session():
    with _throwaway_db(f"select pg_sleep({SLEEP_S})", ready=("active", "PgSleep")) as db:
        got = _sample(db)["db"]
    sleeper = {version: [r for r in runs[0] if r[:2] == ("Timeout", "PgSleep")] for version, runs in got.items()}
    others = {version: [r for r in runs[0] if r[:2] != ("Timeout", "PgSleep")] for version, runs in got.items()}
    assert all(len(rows) == 1 and rows[0][3] == 1 for rows in sleeper.values()), (
        f"the sleeping session per SQL variant (PG major): {sleeper}")
    assert others == {version: [SAMPLER_ROW] for version in got}, (
        f"rows besides the sleeper per SQL variant: {others} (the sampler's own row must be there at 0)")


@pytest.mark.integration
@pytest.mark.requires_postgres
def test_wait_events_reports_an_idle_database_as_zero():
    """An idle database has a sample at every run: the sampler's row at 0. With no row at all,
    readers cannot tell "no session was active" from "monitoring is down"."""
    with _throwaway_db() as db:
        sampled = _sample(db, runs=IDLE_RUNS)
    assert sampled["db"] == {version: [[SAMPLER_ROW]] * IDLE_RUNS for version in sampled["db"]}, sampled["db"]
    # The server_process branch (datname is null) counts real background sessions only: no zero row.
    assert 0 not in sampled["server_process_totals"], sampled["server_process_totals"]


@pytest.mark.integration
@pytest.mark.requires_postgres
def test_wait_events_counts_a_cpu_session_without_query_id_once():
    """A session on CPU with no query_id has the sampler row's labels: it is counted once there,
    neither added to by the sampler (2) nor hidden by it (0)."""
    with _throwaway_db("do $$ begin loop perform 1; end loop; end $$", ready=("active", None),
                       no_query_id=True) as db:
        got = _sample(db)["db"]
    assert got == {version: [[("CPU*", "CPU*", None, 1)]] for version in got}, got
