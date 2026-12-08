"""Tests for reporter Supabase Database Token Access (password_url) support (S9)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock, patch

import pytest

from reporter import a005
from reporter.wait_ready import read_sources


def test_read_sources_preserves_password_url(tmp_path):
    p = tmp_path / "instances.yml"
    p.write_text(
        "- name: sb-prod\n"
        "  conn_str: postgresql://postgresai_user_12345678.abcdefghijklmnopqrst@aws-1-us-west-1.pooler.supabase.com:5432/postgres?sslmode=verify-full&options=-c%20jit%3Dtrue\n"
        "  password_url: http://instance-jobs:9188/supabase/db-token\n"
        "  is_enabled: true\n"
        "  custom_tags:\n"
        "    cluster: main\n"
        "    node_name: sb-prod\n",
        encoding="utf-8",
    )
    sources = read_sources(str(p))
    assert len(sources) == 1
    assert sources[0]["name"] == "sb-prod"
    assert sources[0]["password_url"] == "http://instance-jobs:9188/supabase/db-token"


def test_validate_password_url_ssrf_guards():
    assert a005.validate_password_url("http://instance-jobs:9188/supabase/db-token")
    assert a005.validate_password_url("http://127.0.0.1:9188/supabase/db-token")
    assert a005.validate_password_url("https://internal.example.com/token")
    with pytest.raises(ValueError):
        a005.validate_password_url("http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError):
        a005.validate_password_url("http://example.com/token")
    with pytest.raises(ValueError):
        a005.validate_password_url("http://user:pass@127.0.0.1:9188/token")


def test_open_database_fetches_password_retries_auth_and_redacts(monkeypatch):
    seen_paths = []
    seen_auth = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen_paths.append(self.path)
            seen_auth.append(self.headers.get("Authorization"))
            tok = "tok_fresh_secret_2" if "refresh=1" in self.path else "tok_stale_secret_1"
            body = json.dumps({"token": tok}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("PGAI_SUPABASE_DB_TOKEN_SECRET", "my-relay-secret")
        url = f"http://127.0.0.1:{port}/supabase/db-token"
        dsn = "postgresql://postgresai_user_12345678.abcdefghijklmnopqrst@aws-1-us-west-1.pooler.supabase.com:5432/postgres"

        fake_conn = MagicMock()
        attempts = []

        def fake_connect(c, **kw):
            attempts.append(kw.get("password"))
            if len(attempts) == 1:
                err = RuntimeError("FATAL: password authentication failed for user")
                err.pgcode = "28P01"
                raise err
            return fake_conn

        with patch("reporter.a005.psycopg2.connect", side_effect=fake_connect):
            conn = a005.open_database(dsn, password_url=url)

        assert conn is fake_conn
        assert attempts == ["tok_stale_secret_1", "tok_fresh_secret_2"]
        assert seen_paths == ["/supabase/db-token", "/supabase/db-token?refresh=1"]
        assert seen_auth == ["Bearer my-relay-secret", "Bearer my-relay-secret"]

        # Verify token is redacted if second connect also fails
        def always_fail(c, **kw):
            raise RuntimeError(f"cannot connect with secret {kw.get('password')}")

        with patch("reporter.a005.psycopg2.connect", side_effect=always_fail):
            with pytest.raises(RuntimeError) as exc:
                a005.open_database(dsn, password_url=url)
        assert "tok_stale_secret_1" not in str(exc.value)
        assert "[REDACTED]" in str(exc.value)
    finally:
        srv.shutdown()


@pytest.mark.parametrize(("url", "trusted"), [
    ("https://attacker.tld/token", False),
    ("https://instance-jobs.attacker.tld/token", False),
    ("http://instance-jobs:9188/supabase/db-token", True),
    ("http://127.0.0.1:9188/token", True),
    ("https://LOCALHOST./token", True),
    ("http://[::1]/token", True),
])
def test_fetch_password_authorizes_only_internal_relay(monkeypatch, url, trusted):
    monkeypatch.setenv("PGAI_SUPABASE_DB_TOKEN_SECRET", "relay-secret")
    with patch("reporter.a005.urllib.request.build_opener") as build_opener:
        send = build_opener.return_value.open
        send.return_value.__enter__.return_value.read.return_value = b'{"token":"password"}'
        assert a005.fetch_password(url, refresh=True) == "password"
        req = send.call_args.args[0]
        assert req.get_header("Authorization") == ("Bearer relay-secret" if trusted else None)


@pytest.mark.parametrize(("code", "message", "expected"), [
    ("28P01", "login failed", True),
    ("28000", "login failed", True),
    *(("XX000", msg, True) for msg in (
        "authentication failed", "invalid", "token rejected", "UNAUTHORIZED", "JWT", "expired", "access denied",
    )),
    ("28P01", "circuit breaker: authentication failed", False),
    ("XX000", "max client connections: token expired", False),
    ("XX000", "tenant unavailable", False),
    ("42601", "invalid syntax", False),
    (None, "FATAL: JWT expired", True),
])
def test_supavisor_auth_errors(code, message, expected):
    err = RuntimeError(message)
    err.pgcode = code
    assert a005._is_auth_error(err) is expected
    assert (a005.classify_auth_error(err) == (a005.AUTH_REFRESH, a005._TOKEN_REJECTED)) is expected


# The messages of https://supabase.com/docs/guides/platform/database-token-access.
THROTTLED = [
    ("Too many authentication failures from 203.0.113.7, new connections are temporarily blocked", "temporarily blocks"),
    ("too many authentication failures", "temporarily blocks"),
    ('failed to reach JIT provider for user "postgresai_user_1.ref"', "rate limit"),
    ("authentication failed (EJITREQUESTFAILED)", "rate limit"),
]
SETUP = [
    ('JIT authentication is not enabled for user "postgresai_user_1.ref"', "Database Token Access is not enabled"),
    ("(EAUTHQUERY) unsupported or invalid secret format", "jit=true"),
    ('SSL connection is required for user "postgresai_user_1.ref"', "sslmode=require"),
]
REFRESH = [
    'password authentication failed for user "postgresai_user_1.ref"',
    'PAM authentication failed for user "postgresai_user_1.ref"',
    "Authentication credentials are invalid. Please reconnect with fresh credentials",
]


def _pg_error(message, code=None):
    # libpq reports a failed login without a SQLSTATE, under its own prefix
    err = RuntimeError(f'connection to server at "pooler" failed: FATAL:  {message}')
    err.pgcode = code
    return err


@pytest.mark.parametrize("code", [None, "28P01", "28000", "XX000", "08P01"])
def test_supavisor_token_errors_by_class(code):
    for message, cause in THROTTLED:
        kind, why = a005.classify_auth_error(_pg_error(message, code))
        assert kind == a005.AUTH_THROTTLED and cause in why, message
    for message, cause in SETUP:
        kind, why = a005.classify_auth_error(_pg_error(message, code))
        assert kind == a005.AUTH_SETUP and cause in why, message
    for message in REFRESH:
        assert a005.classify_auth_error(_pg_error(message, code))[0] == a005.AUTH_REFRESH, message
    assert a005.classify_auth_error(RuntimeError("could not translate host name")) is None


@pytest.fixture
def token_login(monkeypatch):
    """open_database with a password_url against a fake relay and a fake pooler."""
    monkeypatch.setattr(a005, "_token_blocks", {})
    monkeypatch.setattr(a005, "_token_refreshes", {})
    fetched, logins = [], []
    fails = {"message": None, "code": None, "until": 0}

    def fake_fetch(url, *, refresh=False):
        fetched.append(refresh)
        return f"tok{len(fetched)}"

    def fake_connect(dsn, **kw):
        logins.append(kw.get("password"))
        if fails["message"] and len(logins) <= fails["until"]:
            raise _pg_error(fails["message"], fails["code"])
        conn = MagicMock()
        return conn

    monkeypatch.setattr(a005, "fetch_password", fake_fetch)
    monkeypatch.setattr(a005.psycopg2, "connect", fake_connect)

    def open_db(db=None):
        return a005.open_database("host=pooler user=u.ref dbname=postgres", db, password_url="http://instance-jobs/t")

    def fail(message, code=None, until=10 ** 6):
        fails.update(message=message, code=code, until=until)

    return open_db, fail, fetched, logins


@pytest.mark.parametrize(("message", "cause"), THROTTLED + SETUP)
def test_blocked_or_setup_token_login_is_not_refreshed_or_retried(token_login, message, cause):
    open_db, fail, fetched, logins = token_login
    fail(message, "XX000")
    with pytest.raises(a005.TokenLoginBlocked) as exc:
        open_db()
    assert cause in str(exc.value)
    assert "tok1" not in str(exc.value)
    assert fetched == [False] and logins == ["tok1"]
    # the rest of the run: no token fetch, no login
    for db in (None, "other"):
        with pytest.raises(a005.TokenLoginBlocked, match="not connecting to this node") as exc:
            open_db(db)
        assert cause in str(exc.value)
    assert fetched == [False] and logins == ["tok1"]
    until, _ = a005._token_blocks["http://instance-jobs/t"]
    backoff = a005.TOKEN_SETUP_BACKOFF_S if (message, cause) in SETUP else a005.TOKEN_AUTH_BACKOFF_S
    assert backoff >= 150
    assert backoff - 5 < until - a005.time.monotonic() <= backoff


@pytest.mark.parametrize("message", REFRESH)
def test_rejected_token_is_refreshed_once(token_login, message):
    open_db, fail, fetched, logins = token_login
    fail(message, "28P01", until=1)
    assert open_db() is not None
    assert fetched == [False, True] and logins == ["tok1", "tok2"]


def test_token_rejected_after_refresh_blocks_the_node(token_login):
    open_db, fail, fetched, logins = token_login
    fail(REFRESH[0], "28P01")
    with pytest.raises(a005.TokenLoginBlocked, match="the database token was rejected"):
        open_db()
    assert fetched == [False, True] and len(logins) == 2
    with pytest.raises(a005.TokenLoginBlocked, match="not connecting to this node"):
        open_db("other")
    assert fetched == [False, True] and len(logins) == 2


def test_at_most_one_refresh_per_backoff(token_login):
    open_db, fail, fetched, logins = token_login
    # the refreshed token works; a later login is rejected again within the window
    fail(REFRESH[0], "28P01", until=1)
    open_db()
    fail(REFRESH[0], "28P01", until=3)
    with pytest.raises(a005.TokenLoginBlocked):
        open_db("other")
    assert fetched == [False, True, False]
    assert logins == ["tok1", "tok2", "tok3"]


def test_unknown_auth_error_refreshes_at_most_once(token_login):
    open_db, fail, fetched, logins = token_login
    fail("JWT expired", None)
    with pytest.raises(a005.TokenLoginBlocked):
        open_db()
    with pytest.raises(a005.TokenLoginBlocked):
        open_db()
    assert fetched.count(True) == 1 and len(logins) == 2


def test_non_login_error_does_not_block(token_login):
    open_db, fail, fetched, logins = token_login
    fail("could not translate host name", None, until=1)
    with pytest.raises(RuntimeError) as exc:
        open_db()
    assert not isinstance(exc.value, a005.TokenLoginBlocked)
    assert open_db() is not None
    assert fetched == [False, False]
