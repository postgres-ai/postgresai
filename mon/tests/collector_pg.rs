//! Collector against a real, throwaway Postgres. Runs only when PGAI_TEST_PG_URL is set to a
//! superuser connection string of a server the tests may reconfigure (ALTER SYSTEM, files in
//! its data directory) and whose sessions they may terminate; skips with a message otherwise.
//!
//! CI: a `postgres:17` service container, e.g.
//!   services: [{name: postgres:17, alias: pg, command: [postgres, -c, shared_preload_libraries=pg_stat_statements]}]
//!   variables: {POSTGRES_PASSWORD: postgres, PGAI_TEST_PG_URL: "postgresql://postgres:postgres@pg:5432/postgres"}
//! Locally: docker run -d --rm -e POSTGRES_PASSWORD=postgres -p 127.0.0.1:55432:5432 postgres:17
//!   PGAI_TEST_PG_URL=postgresql://postgres:postgres@127.0.0.1:55432/postgres cargo test --test collector_pg
use pgai_mon::pgconn::ConnParams;
use std::sync::OnceLock;
use tokio_postgres::{Client, NoTls};

fn url() -> Option<String> {
    let u = std::env::var("PGAI_TEST_PG_URL").ok().filter(|s| !s.is_empty());
    if u.is_none() {
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| eprintln!("PGAI_TEST_PG_URL not set: skipping collector tests against Postgres"));
    }
    u
}

macro_rules! need_pg {
    () => {
        match url() {
            Some(u) => u,
            None => {
                eprintln!("skipped: PGAI_TEST_PG_URL not set");
                return;
            }
        }
    };
}

async fn admin(url: &str) -> Client {
    let (c, conn) = tokio_postgres::connect(url, NoTls).await.expect("admin connection");
    tokio::spawn(conn);
    c
}

/// One statement per round trip (ALTER SYSTEM refuses the implicit transaction of a batch).
async fn exec_each(c: &Client, sqls: &[&str]) {
    for s in sqls {
        c.batch_execute(s).await.unwrap_or_else(|e| panic!("{s}: {e}"));
    }
}

/// Tests that reconfigure the server run one at a time.
fn server_lock() -> &'static tokio::sync::Mutex<()> {
    static L: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    L.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Write a PEM file into the server's data directory, mode 0600 as Postgres requires of a key
/// file (COPY TO PROGRAM runs as the server's OS user).
async fn put_server_file(c: &Client, name: &str, pem: &str) {
    let arr = pem
        .lines()
        .map(|l| format!("'{}'", l.replace('\'', "''")))
        .collect::<Vec<_>>()
        .join(",");
    let dir: String = c.query_one("show data_directory", &[]).await.unwrap().get(0);
    c.batch_execute(&format!(
        "copy (select l from unnest(array[{arr}]::text[]) with ordinality t(l, n) order by n) \
         to program 'rm -f \"{dir}/{name}\" && umask 077 && cat > \"{dir}/{name}\"'"
    ))
    .await
    .unwrap();
}

struct Pki {
    ca_pem: String,
    ca: rcgen::Certificate,
    ca_key: rcgen::KeyPair,
}

fn pki() -> Pki {
    let ca_key = rcgen::KeyPair::generate().unwrap();
    let mut p = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    p.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    p.distinguished_name.push(rcgen::DnType::CommonName, "pgai-mon test CA");
    let ca = p.self_signed(&ca_key).unwrap();
    Pki {
        ca_pem: ca.pem(),
        ca,
        ca_key,
    }
}

fn server_cert(pki: &Pki, names: &[&str]) -> (String, String) {
    let key = rcgen::KeyPair::generate().unwrap();
    let p = rcgen::CertificateParams::new(names.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
    let c = p.signed_by(&key, &pki.ca, &pki.ca_key).unwrap();
    (c.pem(), key.serialize_pem())
}

async fn install_cert(c: &Client, cert: &str, key: &str) {
    put_server_file(c, "pgai_test_server.crt", cert).await;
    put_server_file(c, "pgai_test_server.key", key).await;
    exec_each(
        c,
        &[
            "alter system set ssl = on",
            "alter system set ssl_cert_file = 'pgai_test_server.crt'",
            "alter system set ssl_key_file = 'pgai_test_server.key'",
        ],
    )
    .await;
    reload(c).await;
}

/// pg_reload_conf() and wait until new sessions run with the reloaded configuration.
async fn reload(c: &Client) {
    let load_time = "select pg_conf_load_time()::text";
    let before: String = c.query_one(load_time, &[]).await.unwrap().get(0);
    c.batch_execute("select pg_reload_conf()").await.unwrap();
    for _ in 0..100 {
        let c2 = admin(&url().unwrap()).await;
        let t: String = c2.query_one(load_time, &[]).await.unwrap().get(0);
        if t != before {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("configuration not reloaded");
}

async fn uses_ssl(conn_str: &str) -> anyhow::Result<bool> {
    let c = pgai_mon::pgconn::connect(conn_str, "pgai-mon-test").await?;
    Ok(
        c.query_one("select ssl from pg_stat_ssl where pid = pg_backend_pid()", &[])
            .await?
            .get(0),
    )
}

#[tokio::test]
async fn tls_sslmodes_against_a_self_signed_ca() {
    let url = need_pg!();
    let _g = server_lock().lock().await;
    let a = admin(&url).await;
    let base = ConnParams::parse(&url).unwrap();
    let host = base.get("host").unwrap_or("localhost").to_string();
    let dir = tempfile::tempdir().unwrap();
    let pki = pki();
    let ca_file = dir.path().join("ca.pem");
    std::fs::write(&ca_file, &pki.ca_pem).unwrap();
    let other = self::pki();
    let other_ca = dir.path().join("other.pem");
    std::fs::write(&other_ca, &other.ca_pem).unwrap();
    let with = |mode: &str, root: Option<&std::path::Path>| {
        let mut p = base.clone();
        p.set("sslmode", mode);
        if let Some(r) = root {
            p.set("sslrootcert", r.to_string_lossy());
        }
        p.to_kv_string()
    };

    // a certificate for the host the tests connect to
    let (cert, key) = server_cert(&pki, &[&host]);
    install_cert(&a, &cert, &key).await;
    assert!(!uses_ssl(&with("disable", None)).await.unwrap());
    assert!(uses_ssl(&with("prefer", None)).await.unwrap());
    assert!(uses_ssl(&with("require", None)).await.unwrap());
    assert!(uses_ssl(&with("verify-ca", Some(&ca_file))).await.unwrap());
    assert!(uses_ssl(&with("verify-full", Some(&ca_file))).await.unwrap());
    let e = uses_ssl(&with("verify-ca", Some(&other_ca))).await.unwrap_err();
    assert!(format!("{e:#}").to_lowercase().contains("certificate"), "{e:#}");
    // require with a root certificate verifies the chain (libpq compatibility)
    assert!(uses_ssl(&with("require", Some(&other_ca))).await.is_err());

    // a certificate for another name: the chain is fine, the name is not
    let (cert, key) = server_cert(&pki, &["not-this-host.invalid"]);
    install_cert(&a, &cert, &key).await;
    assert!(uses_ssl(&with("verify-ca", Some(&ca_file))).await.unwrap());
    let e = uses_ssl(&with("verify-full", Some(&ca_file))).await.unwrap_err();
    assert!(format!("{e:#}").to_lowercase().contains("not valid for name"), "{e:#}");

    exec_each(
        &a,
        &[
            "alter system reset ssl",
            "alter system reset ssl_cert_file",
            "alter system reset ssl_key_file",
        ],
    )
    .await;
    reload(&a).await;
}

// ---------------------------------------------------------------------------------------
// The collector itself.

use pgai_mon::collector::{self, CollectorCtx, Emitter, MetricState};
use pgai_mon::config::{CollectorCfg, Source};
use pgai_mon::metricdefs::Scheduled;
use pgai_mon::model::Record;
use pgai_mon::Msg;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What the collector sent to the store: series names by id and the last value of each.
#[derive(Clone, Default)]
struct Sink {
    names: Arc<Mutex<HashMap<u64, (String, Vec<(String, String)>)>>>,
    last: Arc<Mutex<HashMap<u64, f64>>>,
    /// Query ids whose text was sent.
    texts: Arc<Mutex<HashSet<i64>>>,
}

impl Sink {
    fn value(&self, metric: &str, label: (&str, &str)) -> Option<f64> {
        let names = self.names.lock().unwrap();
        let last = self.last.lock().unwrap();
        names
            .iter()
            .find(|(_, (m, l))| m == metric && l.iter().any(|(k, v)| k == label.0 && v == label.1))
            .and_then(|(id, _)| last.get(id).copied())
    }

    /// Label sets and last values of a metric's series.
    fn series(&self, metric: &str) -> Vec<(Vec<(String, String)>, Option<f64>)> {
        let names = self.names.lock().unwrap();
        let last = self.last.lock().unwrap();
        names
            .iter()
            .filter(|(_, (m, _))| m == metric)
            .map(|(id, (_, l))| (l.clone(), last.get(id).copied()))
            .collect()
    }

    /// Label sets of a metric's series.
    fn label_sets(&self, metric: &str) -> Vec<Vec<(String, String)>> {
        let names = self.names.lock().unwrap();
        names
            .values()
            .filter(|(m, _)| m == metric)
            .map(|(_, l)| l.clone())
            .collect()
    }
}

struct Harness {
    ctx: CollectorCtx,
    sink: Sink,
    _core: pgai_mon::store::StoreCore,
    _dir: tempfile::TempDir,
}

fn harness(cfg: CollectorCfg) -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let core = pgai_mon::store::StoreCore::open(dir.path(), &Default::default()).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Msg>(4096);
    let sink = Sink::default();
    let s = sink.clone();
    tokio::spawn(async move {
        while let Some(m) = rx.recv().await {
            match m {
                Msg::Rec(Record::Series(defs)) => {
                    let mut n = s.names.lock().unwrap();
                    for d in defs {
                        n.insert(d.series_id, (d.metric, d.labels));
                    }
                }
                Msg::Rec(Record::Samples(v)) => {
                    let mut l = s.last.lock().unwrap();
                    for x in v {
                        l.insert(x.series_id, x.value);
                    }
                }
                Msg::Rec(Record::QueryTexts(v)) => s.texts.lock().unwrap().extend(v.iter().map(|t| t.queryid)),
                _ => {}
            }
        }
    });
    Harness {
        ctx: CollectorCtx {
            em: Emitter::new(core.shared.clone(), tx, cfg),
            objects: Default::default(),
        },
        sink,
        _core: core,
        _dir: dir,
    }
}

/// A new, empty database on the test server; its connection string.
async fn fresh_db(a: &Client, url: &str, name: &str) -> String {
    a.batch_execute(&format!("drop database if exists {name} with (force)"))
        .await
        .unwrap();
    a.batch_execute(&format!("create database {name}")).await.unwrap();
    ConnParams::parse(url).unwrap().with_dbname(name).to_kv_string()
}

fn metric(name: &str, interval_s: u64, def: &str) -> Scheduled {
    Scheduled {
        name: name.into(),
        interval_s,
        def: serde_yaml::from_str(def).unwrap(),
    }
}

fn source(name: &str, conn_str: &str) -> Source {
    Source {
        name: name.into(),
        conn_str: conn_str.into(),
        is_enabled: true,
        ..Default::default()
    }
}

fn job(src: &str, db: &str, job: &str) -> collector::JobStatus {
    collector::source_status(src)
        .and_then(|s| s.databases.get(db).cloned())
        .and_then(|d| d.jobs.get(job).cloned())
        .unwrap_or_default()
}

async fn wait_for(what: &str, secs: u64, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(secs), "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

fn code(e: &anyhow::Error) -> String {
    e.downcast_ref::<tokio_postgres::Error>()
        .and_then(|e| e.code())
        .map(|c| c.code().to_string())
        .unwrap_or_else(|| format!("{e:#}"))
}

#[tokio::test]
async fn sessions_are_read_only_with_lock_timeout_and_pinned_search_path() {
    let url = need_pg!();
    let cfg = CollectorCfg::default();
    let c = collector::connect(&url, &cfg).await.unwrap();
    let show = |k: &'static str| {
        let c = &c;
        async move {
            c.query_one(&format!("show {k}"), &[])
                .await
                .unwrap()
                .get::<_, String>(0)
        }
    };
    assert_eq!(show("default_transaction_read_only").await, "on");
    assert_eq!(show("jit").await, "off");
    assert_eq!(show("lock_timeout").await, "100ms");
    assert_eq!(show("statement_timeout").await, "15s");
    assert_eq!(show("application_name").await, "pgai-mon");
    let sp = show("search_path").await;
    assert!(
        sp.starts_with("pg_catalog") && sp.ends_with("public") && !sp.contains("$user"),
        "{sp}"
    );
    let e = c
        .batch_execute("create table pgai_mon_must_not_exist(x int)")
        .await
        .unwrap_err();
    assert_eq!(e.code().unwrap().code(), "25006", "read-only transaction");
    // an explicit search_path wins
    let c2 = collector::connect(
        &url,
        &CollectorCfg {
            search_path: Some("pg_catalog".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let sp: String = c2.query_one("show search_path", &[]).await.unwrap().get(0);
    assert_eq!(sp, "pg_catalog");
}

#[tokio::test]
async fn lock_timeout_statement_timeout_and_row_cap() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_timeouts").await;
    let a2 = admin(&db).await;
    a2.batch_execute("create table t(x int); insert into t select generate_series(1, 1000)")
        .await
        .unwrap();
    let mut c = collector::connect(&db, &CollectorCfg::default()).await.unwrap();

    // a table locked by DDL: the collector gives up after lock_timeout instead of queueing
    let locker = admin(&db).await;
    locker
        .batch_execute("begin; lock table t in access exclusive mode")
        .await
        .unwrap();
    let t0 = Instant::now();
    let e = collector::query_capped(&mut c, "select count(*) from t", &[], 10)
        .await
        .unwrap_err();
    assert_eq!(code(&e), "55P03");
    assert!(t0.elapsed() < Duration::from_secs(3), "{:?}", t0.elapsed());
    locker.batch_execute("rollback").await.unwrap();

    // statement_timeout per job
    let mut cur = 15;
    collector::set_timeout(&c, &mut cur, 1).await.unwrap();
    let e = collector::query_capped(&mut c, "select pg_sleep(3)", &[], 10)
        .await
        .unwrap_err();
    assert_eq!(code(&e), "57014");
    collector::set_timeout(&c, &mut cur, 15).await.unwrap();

    // the row cap stops the fetch, and the session stays usable
    let (rows, cut) = collector::query_capped(&mut c, "select x from t order by x", &[], 10)
        .await
        .unwrap();
    assert_eq!((rows.len(), cut), (10, true));
    let (rows, cut) = collector::query_capped(&mut c, "select x from t", &[], 1000)
        .await
        .unwrap();
    assert_eq!((rows.len(), cut), (1000, false));

    // through collect_metric: the cut is counted and exported
    let h = harness(CollectorCfg {
        max_rows_per_query: 5,
        ..Default::default()
    });
    let m = metric("many", 60, "sqls: {11: 'select x as tag_x, x as v from t'}");
    let mut st = MetricState::default();
    let base = vec![("dbname".to_string(), "rows".to_string())];
    let n = collector::collect_metric(&mut c, &m, m.def.sql_for(17).unwrap(), &base, &h.ctx.em, &mut st)
        .await
        .unwrap();
    assert_eq!((n, st.rows_cut), (5, 1));
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(h.sink.value("pgai_mon_rows_cut_total", ("metric", "many")), Some(1.0));
}

#[tokio::test]
async fn slow_metrics_do_not_delay_fast_ones() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_cadence").await;
    let h = harness(CollectorCfg {
        self_metrics_interval_s: 1,
        ..Default::default()
    });
    let primary = vec![
        metric("fast", 1, "sqls: {11: 'select 1 as v'}"),
        metric("slow", 1, "sqls: {11: 'select 1 as v from pg_sleep(4)'}"),
        metric(
            "timed_out",
            1,
            "{sqls: {11: 'select 1 as v from pg_sleep(3)'}, statement_timeout_seconds: 1}",
        ),
    ];
    let (stop, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(collector::run_source(
        source("cadence", &db),
        primary,
        vec![],
        h.ctx.clone(),
        rx,
    ));
    tokio::time::sleep(Duration::from_secs(7)).await;
    let fast = job("cadence", "cadence", "fast");
    let slow = job("cadence", "cadence", "slow");
    let to = job("cadence", "cadence", "timed_out");
    assert!(
        fast.runs >= 5,
        "fast ran {} times in 7 s while slow was running",
        fast.runs
    );
    assert!(slow.runs <= 2 && slow.skipped >= 3, "slow: {slow:?}");
    assert!(to.timeouts >= 1 && to.errors >= to.timeouts, "timed_out: {to:?}");
    assert_eq!(fast.errors, 0);
    // own series: up, errors and timeouts, skipped slots
    assert_eq!(h.sink.value("pgai_mon_source_up", ("dbname", "cadence")), Some(1.0));
    assert!(
        h.sink
            .value("pgai_mon_timeouts_total", ("metric", "timed_out"))
            .unwrap_or(0.0)
            >= 1.0
    );
    assert!(
        h.sink
            .value("pgai_mon_skipped_slots_total", ("metric", "slow"))
            .unwrap_or(0.0)
            >= 1.0
    );
    assert!(h.sink.value("pgwatch_fast_v", ("dbname", "cadence")).is_some());
    let _ = stop.send(true);
}

/// A lock timeout on an hourly metric is retried without waiting for the next slot.
#[tokio::test]
async fn lock_timeout_retries_before_the_next_regular_slot() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_retry507").await;
    let locker = admin(&db).await;
    locker.batch_execute("create table t (x int)").await.unwrap();
    locker
        .batch_execute("begin; lock table t in access exclusive mode")
        .await
        .unwrap();
    let h = harness(CollectorCfg {
        timeout_retry_min_s: 2,
        timeout_retry_max_s: 2,
        self_metrics_interval_s: 6,
        ..Default::default()
    });
    let (stop, rx) = tokio::sync::watch::channel(false);
    let worker = tokio::spawn(collector::run_source(
        source("retry507", &db),
        vec![metric("hourly", 3600, "sqls: {11: 'select count(*) as v from t'}")],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    let result = tokio::time::timeout(Duration::from_secs(12), async {
        wait_for("first lock timeout", 5, || {
            job("retry507", "retry507", "hourly").timeouts == 1
        })
        .await;
        let failed = job("retry507", "retry507", "hourly");
        assert!(failed.last_error.as_deref().unwrap().starts_with("55P03:"));
        assert_eq!((failed.runs, failed.retries), (1, 0));
        assert_eq!(h.sink.value("pgwatch_hourly_v", ("dbname", "retry507")), None);
        locker.batch_execute("commit").await.unwrap();
        wait_for("sample after retry", 4, || {
            h.sink.value("pgwatch_hourly_v", ("dbname", "retry507")) == Some(0.0)
        })
        .await;
        // Success clears the retry, even after another backoff duration passes.
        tokio::time::sleep(Duration::from_secs(2)).await;
        wait_for("retry counter", 10, || {
            h.sink.value("pgai_mon_retries_total", ("metric", "hourly")) == Some(1.0)
        })
        .await;
        let j = job("retry507", "retry507", "hourly");
        assert_eq!((j.runs, j.errors, j.timeouts, j.retries, j.skipped), (2, 1, 1, 1, 0));
    })
    .await;
    let _ = stop.send(true);
    worker.await.unwrap();
    drop(locker);
    a.batch_execute("drop database pgai_t_retry507 with (force)")
        .await
        .unwrap();
    result.expect("retry and sample must arrive long before the hourly slot");
}

#[tokio::test]
async fn reconnects_after_its_sessions_are_killed() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_reconnect").await;
    let h = harness(CollectorCfg {
        reconnect_min_s: 1,
        reconnect_max_s: 2,
        role_check_interval_s: 1,
        ..Default::default()
    });
    let (stop, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(collector::run_source(
        source("reconnect", &db),
        vec![metric("fast", 1, "sqls: {11: 'select 1 as v'}")],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    wait_for("first runs", 10, || job("reconnect", "reconnect", "fast").runs >= 2).await;
    let killed: i64 = a
        .query_one(
            "select count(pg_terminate_backend(pid)) from pg_stat_activity \
             where datname = 'pgai_t_reconnect' and application_name = 'pgai-mon'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert!(killed >= 1);
    let after = Instant::now();
    let ok_before = job("reconnect", "reconnect", "fast").last_success_ms.unwrap();
    wait_for("collection after the kill", 15, || {
        job("reconnect", "reconnect", "fast").last_success_ms.unwrap_or(0) > ok_before + 1500
    })
    .await;
    assert!(after.elapsed() < Duration::from_secs(10));
    let st = collector::source_status("reconnect").unwrap();
    assert!(st.databases["reconnect"].up);
    let _ = stop.send(true);
}

/// A run that loses its session to an outage runs again once the database is back, not an
/// interval (here an hour) later; its slot is not counted as skipped.
#[tokio::test]
async fn a_run_lost_to_an_outage_runs_again_when_the_database_is_back() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_catchup").await;
    let h = harness(CollectorCfg {
        reconnect_min_s: 1,
        reconnect_max_s: 2,
        role_check_interval_s: 1,
        ..Default::default()
    });
    let (stop, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(collector::run_source(
        source("catchup", &db),
        vec![
            metric("fast", 1, "sqls: {11: 'select 1 as v'}"),
            metric("hourly", 3600, "sqls: {11: 'select 1 as v from pg_sleep(2)'}"),
        ],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    let running = "select count(*) from pg_stat_activity where datname = 'pgai_t_catchup' \
                   and state = 'active' and query like '%pg_sleep(2)%'";
    let t = Instant::now();
    while a.query_one(running, &[]).await.unwrap().get::<_, i64>(0) == 0 {
        assert!(t.elapsed() < Duration::from_secs(10), "hourly never started");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // the outage: no new sessions, the open ones (hourly's mid-run) killed
    exec_each(
        &a,
        &[
            "alter database pgai_t_catchup allow_connections false",
            "select pg_terminate_backend(pid) from pg_stat_activity \
             where datname = 'pgai_t_catchup' and application_name = 'pgai-mon'",
        ],
    )
    .await;
    wait_for("hourly's run to fail", 10, || {
        job("catchup", "catchup", "hourly").errors == 1
    })
    .await;
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(h.sink.value("pgwatch_hourly_v", ("dbname", "catchup")), None);
    exec_each(&a, &["alter database pgai_t_catchup allow_connections true"]).await;
    wait_for("hourly after the outage", 15, || {
        job("catchup", "catchup", "hourly").last_success_ms.is_some()
    })
    .await;
    assert_eq!(h.sink.value("pgwatch_hourly_v", ("dbname", "catchup")), Some(1.0));
    // once: more wake-ups (every reconnecting job sends one) do not run it again
    tokio::time::sleep(Duration::from_secs(4)).await;
    let j = job("catchup", "catchup", "hourly");
    assert_eq!((j.runs, j.errors, j.skipped), (2, 1, 0), "{j:?}");
    let _ = stop.send(true);
}

#[tokio::test]
async fn an_unreachable_source_backs_off_and_reports_down() {
    let _ = need_pg!();
    let h = harness(CollectorCfg {
        reconnect_min_s: 1,
        reconnect_max_s: 2,
        self_metrics_interval_s: 1,
        ..Default::default()
    });
    let (stop, rx) = tokio::sync::watch::channel(false);
    // nothing listens on port 1
    tokio::spawn(collector::run_source(
        source(
            "nowhere",
            "host=127.0.0.1 port=1 user=x dbname=x sslmode=disable connect_timeout=2",
        ),
        vec![metric("fast", 1, "sqls: {11: 'select 1 as v'}")],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    tokio::time::sleep(Duration::from_secs(6)).await;
    let st = collector::source_status("nowhere").unwrap();
    assert_eq!(st.state, "starting");
    let d = &st.databases["nowhere"];
    assert!(!d.up);
    assert!(
        d.last_error.as_deref().unwrap_or("").contains("refused"),
        "{:?}",
        d.last_error
    );
    assert_eq!(h.sink.value("pgai_mon_source_up", ("dbname", "nowhere")), Some(0.0));
    let _ = stop.send(true);
}

/// `up` is 1 while its driver metric (wait_events here) collects, 0 once it stops (its table
/// locked: every run hits lock_timeout), and 1 again after.
#[tokio::test]
async fn up_follows_its_driver_metric() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_up").await;
    let (locker, conn) = tokio_postgres::connect(&db, NoTls).await.unwrap();
    tokio::spawn(conn);
    locker.batch_execute("create table t (x int)").await.unwrap();
    let h = harness(CollectorCfg {
        self_metrics_interval_s: 1,
        ..Default::default()
    });
    let mut src = source("upd", &db);
    src.scrape_labels = [("job", "pgwatch-prometheus"), ("instance", "upd")]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let (stop, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(collector::run_source(
        src,
        vec![metric("wait_events", 1, "sqls: {11: 'select count(*) as v from t'}")],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    let up = || h.sink.value("up", ("instance", "upd"));
    wait_for("up = 1", 10, || up() == Some(1.0)).await;
    locker
        .batch_execute("begin; lock table t in access exclusive mode")
        .await
        .unwrap();
    wait_for("up = 0 while wait_events fails", 10, || up() == Some(0.0)).await;
    locker.batch_execute("commit").await.unwrap();
    wait_for("up = 1 again", 10, || up() == Some(1.0)).await;
    let _ = stop.send(true);
}

/// The collector's own series carry the source identity (cluster, node_name) besides dbname.
/// Needs no Postgres: nothing listens on port 1.
#[tokio::test]
async fn own_series_carry_the_source_identity() {
    let h = harness(CollectorCfg {
        reconnect_min_s: 1,
        reconnect_max_s: 2,
        self_metrics_interval_s: 1,
        ..Default::default()
    });
    let (stop, rx) = tokio::sync::watch::channel(false);
    let mut src = source(
        "ident",
        "host=127.0.0.1 port=1 user=x dbname=x sslmode=disable connect_timeout=2",
    );
    src.custom_tags = [("cluster", "c1"), ("node_name", "n1"), ("env", "e")]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    tokio::spawn(collector::run_source(
        src,
        vec![metric("fast", 1, "sqls: {11: 'select 1 as v'}")],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    let t0 = Instant::now();
    while h.sink.label_sets("pgai_mon_connect_failures_total").is_empty() && t0.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let want = vec![
        ("cluster".to_string(), "c1".to_string()),
        ("dbname".to_string(), "ident".to_string()),
        ("node_name".to_string(), "n1".to_string()),
    ];
    for m in ["pgai_mon_source_up", "pgai_mon_connect_failures_total"] {
        assert_eq!(h.sink.label_sets(m), vec![want.clone()], "{m}");
    }
    let _ = stop.send(true);
}

#[tokio::test]
async fn discovery_over_many_databases_stays_within_the_session_cap() {
    let url = need_pg!();
    let a = admin(&url).await;
    let main = fresh_db(&a, &url, "pgai_t_disc_0").await;
    for i in 1..=6 {
        fresh_db(&a, &url, &format!("pgai_t_disc_{i}")).await;
    }
    let h = harness(CollectorCfg {
        max_sessions_per_node: 4,
        discovery_interval_s: 1,
        role_check_interval_s: 1,
        ..Default::default()
    });
    let mut src = source("disc", &main);
    src.discover_databases = true;
    src.include_pattern = Some("^pgai_t_disc_".into());
    let (stop, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(collector::run_source(
        src,
        vec![metric("per_db", 1, "sqls: {11: 'select 1 as v'}")],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    let t = Instant::now();
    let mut max_sessions = 0i64;
    while t.elapsed() < Duration::from_secs(6) {
        let n: i64 = a
            .query_one(
                "select count(*) from pg_stat_activity where application_name = 'pgai-mon' and datname like 'pgai\\_t\\_disc\\_%'",
                &[],
            )
            .await
            .unwrap()
            .get(0);
        max_sessions = max_sessions.max(n);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(max_sessions <= 4, "{max_sessions} sessions");
    let st = collector::source_status("disc").unwrap();
    assert_eq!(st.databases.len(), 7, "{:?}", st.databases.keys());
    for (label, d) in &st.databases {
        assert!(
            d.jobs.get("per_db").is_some_and(|j| j.runs >= 1),
            "{label}: {:?}",
            d.jobs.get("per_db")
        );
    }
    // a dropped database leaves at the next discovery
    a.batch_execute("drop database pgai_t_disc_6 with (force)")
        .await
        .unwrap();
    wait_for("pgai_t_disc_6 to leave", 10, || {
        !collector::source_status("disc")
            .unwrap()
            .databases
            .contains_key("disc_pgai_t_disc_6")
    })
    .await;
    let _ = stop.send(true);
}

#[tokio::test]
async fn sources_file_changes_are_picked_up() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_reload").await;
    let dir = tempfile::tempdir().unwrap();
    let mf = dir.path().join("metrics.yml");
    std::fs::write(
        &mf,
        "metrics:\n  fast:\n    sqls: {11: 'select 1 as v'}\n  other:\n    sqls: {11: 'select 2 as v'}\n\
         presets:\n  full:\n    metrics: {fast: 1}\n  second:\n    metrics: {other: 1}\n",
    )
    .unwrap();
    let inst = dir.path().join("instances.yml");
    let entry = |name: &str, enabled: bool, preset: &str| {
        format!(
            "- name: {name}\n  conn_str: \"{}\"\n  preset_metrics: {preset}\n  custom_metrics:\n  is_enabled: {enabled}\n  group: default\n  custom_tags:\n    sink_type: ~sink_type~\n",
            db.replace('"', "\\\"")
        )
    };
    std::fs::write(&inst, entry("reload_a", true, "full")).unwrap();
    let cfg_path = dir.path().join("pgai-mon.yml");
    std::fs::write(
        &cfg_path,
        format!(
            "store_dir: {}\nmetrics_yml: {}\nsources_file: {}\ncollector: {{reload_interval_s: 1}}\n",
            dir.path().join("store").display(),
            mf.display(),
            inst.display()
        ),
    )
    .unwrap();
    let cfg = pgai_mon::config::Config::load(&cfg_path).unwrap();
    let h = harness(cfg.collector.clone());
    let mgr = tokio::spawn(collector::run_manager(cfg, h.ctx.clone()));
    wait_for("reload_a", 10, || job("reload_a", "reload_a", "fast").runs >= 1).await;
    assert_eq!(h.sink.value("pgwatch_fast_v", ("sink_type", "prometheus")), Some(1.0));
    // disable a, add b with another preset
    std::fs::write(
        &inst,
        entry("reload_a", false, "full") + &entry("reload_b", true, "second"),
    )
    .unwrap();
    wait_for("reload_b", 10, || job("reload_b", "reload_b", "other").runs >= 1).await;
    wait_for("reload_a to stop", 5, || collector::source_status("reload_a").is_none()).await;
    mgr.abort();
}

#[tokio::test]
async fn column_types_map_like_pgwatch() {
    let url = need_pg!();
    let c = collector::connect(&url, &CollectorCfg::default()).await.unwrap();
    let r = c
        .query_one(
            "select 1::int2 as small, 2::int4 as i4, 3::int8 as i8, 1.5::float4 as f4, true as b, \
             2.5::numeric as num, 16384::oid as o, '0/16B3748'::pg_lsn as lsn, 'x'::name as n, \
             repeat('d', 400) as long_def, now() as ts, \
             7::int2 as tag_small, 16384::oid as tag_o, '2024-01-02 03:04:05.1234+00'::timestamptz as tag_t, \
             1234567.0::float8 as tag_f",
            &[],
        )
        .await
        .unwrap();
    let cols: Vec<(&str, collector::PgVal)> = r
        .columns()
        .iter()
        .enumerate()
        .map(|(i, col)| (col.name(), r.get(i)))
        .collect();
    let mut ts = 0;
    let (labels, fields) = collector::row_fields("m", &cols, &Default::default(), true, &mut ts);
    let names: Vec<&str> = fields.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec!["i4", "i8", "f4", "b"],
        "int2, numeric, oid, timestamptz are not samples"
    );
    assert_eq!(labels["lsn"], "0/16B3748");
    assert_eq!(labels["n"], "x");
    assert_eq!(labels["long_def"].len(), 400, "long text stays a label");
    assert_eq!(labels["small"], "7");
    assert_eq!(labels["o"], "16384");
    assert_eq!(labels["t"], "2024-01-02 03:04:05.1234 +0000 UTC");
    assert_eq!(labels["f"], "1.234567e+06");
    assert!(!labels.contains_key("ts") && !labels.contains_key("num"));
}

// ---------------------------------------------------------------------------------------
// mon/metrics.yml as the collector stores it.

fn metrics_yml() -> pgai_mon::metricdefs::MetricsFile {
    pgai_mon::metricdefs::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("metrics.yml")).unwrap()
}

/// The settings metric stores setting_normalized (#340): bytes for a size setting and seconds
/// for a time setting, as Postgres itself reads the setting's text. It was a NUMERIC column,
/// which the collector drops (as pgwatch's sink did), so dashboard 05's "WAL-related settings"
/// showed no normalized values.
#[tokio::test]
async fn settings_metric_stores_setting_normalized() {
    let url = need_pg!();
    let a = admin(&url).await;
    let h = harness(CollectorCfg::default());
    let def = metrics_yml().metrics["settings"].clone();
    let (stop, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(collector::run_source(
        source("settings", &url),
        vec![Scheduled {
            name: "settings".into(),
            interval_s: 60,
            def,
        }],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    wait_for("settings collected", 15, || {
        h.sink
            .value("pgwatch_settings_configured", ("setting_name", "max_wal_size"))
            .is_some()
    })
    .await;
    // units MB, 8kB, kB, B (sizes) and s, ms, min (times)
    let want = a
        .query(
            "select name, case when unit in ('ms', 's', 'min') \
               then extract(epoch from current_setting(name)::interval)::float8 \
               else pg_size_bytes(current_setting(name))::float8 end \
             from pg_settings where name in ('max_wal_size', 'min_wal_size', 'wal_keep_size', \
               'shared_buffers', 'work_mem', 'track_activity_query_size', 'checkpoint_timeout', \
               'wal_writer_delay', 'log_rotation_age')",
            &[],
        )
        .await
        .unwrap();
    assert_eq!(want.len(), 9);
    for r in want {
        let (name, v): (String, f64) = (r.get(0), r.get(1));
        let got = h
            .sink
            .value("pgwatch_settings_setting_normalized", ("setting_name", name.as_str()));
        assert!(
            got.is_some_and(|g| (g - v).abs() <= v.abs() * 1e-12),
            "{name}: setting_normalized {got:?}, want {v}"
        );
    }
    // -1 (no limit, the default) is scaled like a value: -1 MB. The CLI's pretty_value reads the
    // same column.
    let unlimited: String = a
        .query_one(
            "select setting from pg_settings where name = 'max_slot_wal_keep_size'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(
        unlimited, "-1",
        "the test server keeps max_slot_wal_keep_size at its default"
    );
    assert_eq!(
        h.sink.value(
            "pgwatch_settings_setting_normalized",
            ("setting_name", "max_slot_wal_keep_size")
        ),
        Some(-1048576.0)
    );
    let _ = stop.send(true);
}

/// The wait_events series of one database: (wait_event_type, wait_event, query_id, last value),
/// sorted. A label the row did not carry reads as "".
fn wait_rows(sink: &Sink, datname: &str) -> Vec<(String, String, String, Option<f64>)> {
    let mut rows: Vec<_> = sink
        .series("pgwatch_wait_events_total")
        .into_iter()
        .filter(|(l, _)| l.iter().any(|(k, v)| k == "datname" && v == datname))
        .map(|(l, v)| {
            let get = |name: &str| {
                l.iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default()
            };
            (get("wait_event_type"), get("wait_event"), get("query_id"), v)
        })
        .collect();
    rows.sort_by(|x, y| (&x.0, &x.1, &x.2).cmp(&(&y.0, &y.1, &y.2)));
    rows
}

/// Runs mon/metrics.yml's wait_events against `db` every second; send true to stop.
fn sample_wait_events(h: &Harness, src: &str, db: &str) -> tokio::sync::watch::Sender<bool> {
    let def = metrics_yml().metrics["wait_events"].clone();
    let (stop, rx) = tokio::sync::watch::channel(false);
    tokio::spawn(collector::run_source(
        source(src, db),
        vec![Scheduled {
            name: "wait_events".into(),
            interval_s: 1,
            def,
        }],
        vec![],
        h.ctx.clone(),
        rx,
    ));
    stop
}

/// The sampler's own row, counted as 0: CPU*:CPU* with no query_id (#565).
fn sampler_zero_row() -> (String, String, String, Option<f64>) {
    ("CPU*".into(), "CPU*".into(), String::new(), Some(0.0))
}

/// wait_events counts the sessions it samples, not itself (#565). Its own backend is active
/// while it runs the query; counted, it added one CPU* session to the monitored database on
/// every scrape, an active-session floor of 1.0 on an idle server. Its row stays, at 0, so
/// that every scrape has a sample (see wait_events_reports_an_idle_database_as_zero).
#[tokio::test]
async fn wait_events_does_not_count_its_own_session() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_wait_self").await;
    // The one session the sampler must see in this database: active, waiting on Timeout:PgSleep.
    let (sleeper, conn) = tokio_postgres::connect(&db, NoTls).await.unwrap();
    tokio::spawn(conn);
    let sleep = tokio::spawn(async move {
        let _ = sleeper.batch_execute("select pg_sleep(60)").await;
    });
    let h = harness(CollectorCfg::default());
    let stop = sample_wait_events(&h, "wait_self", &db);
    let in_db = || -> Vec<(String, String, Option<f64>)> {
        wait_rows(&h.sink, "pgai_t_wait_self")
            .into_iter()
            .map(|(t, e, _, v)| (t, e, v))
            .collect()
    };
    wait_for("the sleeping session sampled", 15, || {
        in_db()
            .iter()
            .any(|(t, e, v)| t == "Timeout" && e == "PgSleep" && *v == Some(1.0))
    })
    .await;
    // A few more scrapes: the sampler's own session would show up in each of them, so its series
    // would hold 1. Another collector session that was mid-query in this database at a sample
    // (the first tick runs several jobs at once; mon/ARCHITECTURE.md) is a real session and
    // counted while it runs: its series goes stale (NaN) once it ends, so the check reads the
    // current series only, and waits for a slow one to end.
    let runs = job("wait_self", "wait_self", "wait_events").runs;
    wait_for("three more scrapes", 15, || {
        job("wait_self", "wait_self", "wait_events").runs >= runs + 3
    })
    .await;
    let zero = sampler_zero_row();
    let want = vec![
        (zero.0, zero.1, zero.3),
        ("Timeout".to_string(), "PgSleep".to_string(), Some(1.0)),
    ];
    let current = || {
        let mut got: Vec<_> = in_db()
            .into_iter()
            .filter(|(_, _, v)| v.is_some_and(|x| !x.is_nan()))
            .collect();
        got.sort_by(|x, y| (&x.0, &x.1).cmp(&(&y.0, &y.1)));
        got
    };
    let t = Instant::now();
    while current() != want && t.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert_eq!(
        current(),
        want,
        "wait_events in a database with one sleeping session: want the sleeper at 1 and the sampler at 0; all series: {:?}",
        in_db()
    );
    let _ = stop.send(true);
    sleep.abort();
    a.batch_execute("select pg_terminate_backend(pid) from pg_stat_activity where datname = 'pgai_t_wait_self'")
        .await
        .unwrap();
}

/// The sampler's database, idle, gets a wait_events sample at every scrape: the sampler's own
/// row, counted as 0 (#565). With no row at all, a reader cannot tell "no session was active"
/// from "monitoring is down": the AAS density gate skipped the window as an outage, and K005 said
/// "monitoring has no session sample in the window". The server_process branch adds no zero row
/// of its own (a guard: its count(*) cannot be 0 with the current SQL).
#[tokio::test]
async fn wait_events_reports_an_idle_database_as_zero() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_wait_idle").await;
    let h = harness(CollectorCfg::default());
    let stop = sample_wait_events(&h, "wait_idle", &db);
    let zero = || {
        wait_rows(&h.sink, "pgai_t_wait_idle")
            .into_iter()
            .find(|r| (&r.0, &r.1, &r.2) == (&"CPU*".to_string(), &"CPU*".to_string(), &String::new()))
            .and_then(|r| r.3)
    };
    wait_for("the idle database's zero row", 15, || zero() == Some(0.0)).await;
    // Three more scrapes later the row still reads 0. (A single scrape that missed it would leave
    // a staleness marker that the next scrape, 1 s later, overwrites, so this is not exact per
    // scrape; the SQL emits the row unconditionally.)
    let runs = job("wait_idle", "wait_idle", "wait_events").runs;
    for n in 1..=3 {
        wait_for("the next scrape", 15, || {
            job("wait_idle", "wait_idle", "wait_events").runs >= runs + n
        })
        .await;
        wait_for("the zero row at this scrape", 2, || zero() == Some(0.0)).await;
    }
    // Nothing else in the idle database. A collector session mid-query at a sample is real and
    // goes stale (NaN) when it ends, so only current series are compared, after it ends.
    let current = || -> Vec<_> {
        wait_rows(&h.sink, "pgai_t_wait_idle")
            .into_iter()
            .filter(|r| r.3.is_some_and(|x| !x.is_nan()))
            .collect()
    };
    let t = Instant::now();
    while current() != vec![sampler_zero_row()] && t.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert_eq!(
        current(),
        vec![sampler_zero_row()],
        "wait_events in an idle database: want only the sampler's row at 0; all series: {:?}",
        wait_rows(&h.sink, "pgai_t_wait_idle")
    );
    // The server_process branch (datname is null) counts real background sessions only.
    let zero_server_rows: Vec<_> = wait_rows(&h.sink, "server_process")
        .into_iter()
        .filter(|r| r.3 == Some(0.0))
        .collect();
    assert!(
        zero_server_rows.is_empty(),
        "server_process rows at 0: {zero_server_rows:?}"
    );
    let _ = stop.send(true);
}

/// The sampler's zero row shares its labels with real sessions that are on CPU and have no
/// query_id (compute_query_id off, or a statement that gets none). Such a session is counted
/// once in that same row: the sampler neither adds to it nor hides it (#565).
#[tokio::test]
async fn wait_events_counts_a_cpu_session_without_query_id_once() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_wait_noqid").await;
    // On CPU (no wait event) with no query_id, until it is terminated below.
    let (busy, conn) = tokio_postgres::connect(&db, NoTls).await.unwrap();
    tokio::spawn(conn);
    // The timeout ends the loop if an assert below fails before the terminate at the end.
    busy.batch_execute("set compute_query_id = off; set statement_timeout = '60s'")
        .await
        .unwrap();
    let spin = tokio::spawn(async move {
        let _ = busy.batch_execute("do $$ begin loop perform 1; end loop; end $$").await;
    });
    let h = harness(CollectorCfg::default());
    let stop = sample_wait_events(&h, "wait_noqid", &db);
    let want = vec![("CPU*".to_string(), "CPU*".to_string(), String::new(), Some(1.0))];
    let current = || -> Vec<_> {
        wait_rows(&h.sink, "pgai_t_wait_noqid")
            .into_iter()
            .filter(|r| r.3.is_some_and(|x| !x.is_nan()))
            .collect()
    };
    let t = Instant::now();
    while current() != want && t.elapsed() < Duration::from_secs(15) {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert_eq!(
        current(),
        want,
        "all series: {:?}",
        wait_rows(&h.sink, "pgai_t_wait_noqid")
    );
    // And at each of three more scrapes: never 2 (the sampler added) or 0 (the session hidden).
    let runs = job("wait_noqid", "wait_noqid", "wait_events").runs;
    for n in 1..=3 {
        wait_for("the next scrape", 15, || {
            job("wait_noqid", "wait_noqid", "wait_events").runs >= runs + n
        })
        .await;
        let row = wait_rows(&h.sink, "pgai_t_wait_noqid")
            .into_iter()
            .find(|r| (&r.0, &r.1, &r.2) == (&"CPU*".to_string(), &"CPU*".to_string(), &String::new()));
        assert_eq!(row.and_then(|r| r.3), Some(1.0), "scrape {n}");
    }
    let _ = stop.send(true);
    a.batch_execute("select pg_terminate_backend(pid) from pg_stat_activity where datname = 'pgai_t_wait_noqid'")
        .await
        .unwrap();
    let _ = spin.await;
}

/// A metrics.yml column of a type the collector drops (NUMERIC, int2, oid, timestamps, json, ...;
/// see collector::PgVal) is not stored, so a panel reading it is silently empty (#340). Only the
/// ones nothing reads keep such a type. Checks the SQL for this server's major version (CI:
/// Postgres 17); the other versions' SQL was checked by hand on 14 to 18 for #340.
#[tokio::test]
async fn metric_columns_are_stored() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_stored").await;
    // What `postgresai prepare-db` gives a monitored database: pg_stat_statements and the
    // postgres_ai.pg_statistic view (cli/sql/03.permissions.sql) the bloat metrics read.
    let (setup, conn) = tokio_postgres::connect(&db, NoTls).await.unwrap();
    tokio::spawn(conn);
    setup
        .batch_execute(
            "create extension if not exists pg_stat_statements; \
             create schema postgres_ai; \
             create view postgres_ai.pg_statistic as \
             select n.nspname as schemaname, c.relname as tablename, a.attname, \
               s.stanullfrac as null_frac, s.stawidth as avg_width, false as inherited \
             from pg_catalog.pg_statistic s \
             join pg_catalog.pg_class c on c.oid = s.starelid \
             join pg_catalog.pg_namespace n on n.oid = c.relnamespace \
             join pg_catalog.pg_attribute a on a.attrelid = s.starelid and a.attnum = s.staattnum \
             where a.attnum > 0 and not a.attisdropped",
        )
        .await
        .unwrap();
    let c = collector::connect(&db, &CollectorCfg::default()).await.unwrap();
    let major: i32 = c
        .query_one("select current_setting('server_version_num')::int / 10000", &[])
        .await
        .unwrap()
        .get(0);
    // Not stored (NUMERIC, oid, jsonb); no dashboard, report or CLI path reads them from pgai-mon.
    // Cast one to float8 (or int8, text) before anything reads it.
    const UNREAD: &[&str] = &[
        "pg_stat_replication.current_wal_lsn",
        "pg_stat_replication.flush_lsn",
        "pg_stat_replication.replay_lsn",
        "pg_stat_replication.reply_time_lag",
        "pg_stat_replication.sent_lsn",
        "pg_stat_replication.write_lsn",
        "pg_stat_wal_receiver.flushed_lsn",
        "pg_stat_wal_receiver.last_msg_receipt_time",
        "pg_stat_wal_receiver.last_msg_send_time",
        "pg_stat_wal_receiver.latest_end_lsn",
        "pg_stat_wal_receiver.latest_end_time",
        "pg_stat_wal_receiver.receive_start_lsn",
        "pg_vacuum_progress.query_start",
        "pg_xlog_position.bytes",
        "rarely_used_indexes.index_id",
        "rarely_used_indexes.index_scan_pct",
        "rarely_used_indexes.scans_per_write",
        "redundant_indexes.index_id",
        "unused_indexes.index_id",
        "unused_indexes.index_scan_pct",
        "unused_indexes.scans_per_write",
        "xmin_horizon_snapshot.components",
    ];
    // The pg_index_pilot extension's metrics need its index_pilot schema, so their columns are
    // not checked here (dashboard 11 reads best_ratio, a real, and config_value_normalized, a float8).
    const NOT_DESCRIBED: &[&str] = &["pg_index_pilot", "pg_index_pilot_config"];
    // What the collector keeps of a column without the tag_ prefix: a sample or a label
    // (collector::PgVal's from_sql and row_fields; change this list with them).
    let stored = |t: &tokio_postgres::types::Type| {
        use tokio_postgres::types::Type;
        [
            Type::INT4,
            Type::INT8,
            Type::FLOAT4,
            Type::FLOAT8,
            Type::BOOL,
            Type::TEXT,
            Type::VARCHAR,
            Type::NAME,
            Type::BPCHAR,
            Type::UNKNOWN,
            Type::PG_LSN,
        ]
        .contains(t)
    };
    let (mut skipped, mut dropped, mut unread_seen) = (vec![], vec![], vec![]);
    for (name, def) in &metrics_yml().metrics {
        let Some(sql) = def.sql_for(major as u32) else {
            continue;
        };
        let st = match c.prepare(sql).await {
            Ok(st) => st,
            Err(e) => {
                skipped.push(format!("{name}: {}", code(&anyhow::Error::from(e))));
                continue;
            }
        };
        for col in st.columns() {
            let id = format!("{name}.{}", col.name());
            if stored(col.type_()) || col.name().starts_with("tag_") {
                continue;
            }
            if UNREAD.contains(&id.as_str()) {
                unread_seen.push(id);
            } else {
                dropped.push(format!("{id} ({})", col.type_()));
            }
        }
    }
    unread_seen.sort();
    let want_skipped: Vec<String> = NOT_DESCRIBED.iter().map(|m| format!("{m}: 42P01")).collect();
    assert_eq!(skipped, want_skipped, "metrics whose SQL does not prepare");
    assert_eq!(
        unread_seen, UNREAD,
        "UNREAD lists exactly the dropped columns nothing reads"
    );
    assert!(
        dropped.is_empty(),
        "columns of these types are not stored; cast them to float8, int8 or text: {dropped:?}"
    );
}

#[tokio::test]
async fn texts_are_stored_only_for_statements_with_series() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_texts").await;
    let (c, conn) = tokio_postgres::connect(&db, NoTls).await.unwrap();
    tokio::spawn(conn);
    c.batch_execute("create extension if not exists pg_stat_statements")
        .await
        .unwrap();
    for t in ["charted", "blocker", "other"] {
        c.batch_execute(&format!("create table {t}_t(i int); select count(*) from {t}_t"))
            .await
            .unwrap();
    }
    let mut ids = HashMap::new();
    for t in ["charted", "blocker", "other"] {
        let r = c
            .query_one(
                "select queryid from pg_stat_statements where query like 'select count(*) from ' || $1 || '_t%' \
                 and dbid = (select oid from pg_database where datname = current_database()) limit 1",
                &[&t],
            )
            .await
            .unwrap();
        ids.insert(t, r.get::<_, i64>(0));
    }
    let labels = |k: &str, id: i64| vec![(k.to_string(), id.to_string())];
    for (all_query_texts, want) in [
        (false, vec!["blocker", "charted"]),
        (true, vec!["blocker", "charted", "other"]),
    ] {
        let h = harness(CollectorCfg {
            all_query_texts,
            ..Default::default()
        });
        let defs = vec![
            (1, "m".to_string(), labels("queryid", ids["charted"])),
            (2, "m".to_string(), labels("blocker_query_id", ids["blocker"])),
        ];
        h.ctx
            .em
            .emit(defs, pgai_mon::model::now_ms(), vec![(1, 1.0), (2, 1.0)])
            .await;
        let (stop, rx) = tokio::sync::watch::channel(false);
        let name = format!("texts_{all_query_texts}");
        tokio::spawn(collector::run_source(
            source(&name, &db),
            vec![],
            vec![],
            h.ctx.clone(),
            rx,
        ));
        wait_for("the texts", 10, || !h.sink.texts.lock().unwrap().is_empty()).await;
        let _ = stop.send(true);
        let texts = h.sink.texts.lock().unwrap().clone();
        let mut got: Vec<&str> = ids
            .iter()
            .filter(|(_, id)| texts.contains(id))
            .map(|(t, _)| *t)
            .collect();
        got.sort();
        assert_eq!(got, want);
        assert!(all_query_texts || texts.len() == 2, "{texts:?}");
    }
}

/// The table_size_detailed series with a label (e.g. one table, or one schema) that hold a value
/// (a staleness marker is NaN): (metric, labels, value), sorted.
fn table_size_series(sink: &Sink, label: (&str, &str)) -> Vec<(String, Vec<(String, String)>, f64)> {
    let names = sink.names.lock().unwrap();
    let last = sink.last.lock().unwrap();
    let mut out: Vec<_> = names
        .iter()
        .filter(|(_, (m, l))| {
            m.starts_with("pgwatch_table_size_detailed_") && l.iter().any(|(k, v)| k == label.0 && v == label.1)
        })
        .filter_map(|(id, (m, l))| {
            let v = *last.get(id)?;
            (!v.is_nan()).then(|| (m.clone(), l.clone(), v))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    out
}

/// #562: DDL that holds an AccessExclusiveLock (granted or queued) on a table (ALTER TABLE in an
/// open transaction), on one of its indexes or on its TOAST table's index (REINDEX), keeps
/// table_size_detailed from reading the table's size for that run. The table's series must keep
/// their last value instead of disappearing (a staleness marker) or failing the whole run, and
/// no other table may move in or out of the top 100, so the per-database totals of dashboard
/// 1's "DB logical size distribution" do not dip for the run. 110 smaller tables put the
/// database past the top 100, so the run has a `$other$` row and the locked table's rank
/// matters; a locked table past the top 100 (t99, last by name), and a locked partitioned table
/// (relpages -1 after ANALYZE), count in `$other$` with their estimate.
#[tokio::test]
async fn table_size_detailed_keeps_a_table_locked_by_ddl() {
    let url = need_pg!();
    let a = admin(&url).await;
    let db = fresh_db(&a, &url, "pgai_t_size_locked").await;
    let setup = admin(&db).await;
    setup
        .batch_execute(
            "create table big (id int8 primary key, pad text) with (autovacuum_enabled = off); \
             insert into big select g, repeat('x', 200) from generate_series(1, 20000) g; \
             create index big_pad on big (pad); \
             do $$ begin for i in 1..110 loop \
               execute format('create table t%s (id int) with (autovacuum_enabled = off); \
                 insert into t%s select generate_series(1, 2000)', i, i); \
             end loop; end $$; \
             create table parts (id int) partition by range (id); \
             create table parts1 partition of parts for values from (0) to (10) \
               with (autovacuum_enabled = off); \
             insert into parts values (1)",
        )
        .await
        .unwrap();
    // relpages for the locked table's estimate (-1 for parts), and every fork in place before
    // the first run
    setup.batch_execute("vacuum analyze").await.unwrap();
    let toast_index: String = setup
        .query_one(
            "select indexrelid::regclass::text from pg_index \
             where indrelid = (select reltoastrelid from pg_class where oid = 'big'::regclass)",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    let mut c = collector::connect(&db, &CollectorCfg::default()).await.unwrap();
    let major: i32 = c
        .query_one("select current_setting('server_version_num')::int / 10000", &[])
        .await
        .unwrap()
        .get(0);
    let m = Scheduled {
        name: "table_size_detailed".into(),
        interval_s: 30,
        def: metrics_yml().metrics["table_size_detailed"].clone(),
    };
    let sql = m.def.sql_for(major as u32).unwrap().to_string();
    let h = harness(CollectorCfg::default());
    let base = vec![("dbname".to_string(), "size".to_string())];
    let mut st = MetricState::default();
    let n = collector::collect_metric(&mut c, &m, &sql, &base, &h.ctx.em, &mut st)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let before = table_size_series(&h.sink, ("table_name", "big"));
    for g in ["table_main_size_b", "table_indexes_size_b", "total_relation_size_b"] {
        let name = format!("pgwatch_table_size_detailed_{g}");
        assert!(
            before.iter().any(|(m, _, v)| *m == name && *v > 0.0),
            "big has {g} before the lock: {before:?}"
        );
    }
    // The test's own tables in the top 100 (catalog sizes can change between runs).
    let public_before = table_size_series(&h.sink, ("schema", "public"));
    let other_main = |sink: &Sink| {
        table_size_series(sink, ("schema", "$other$"))
            .into_iter()
            .find(|(m, _, _)| m == "pgwatch_table_size_detailed_table_main_size_b")
            .map(|(_, _, v)| v)
    };
    let other_before = other_main(&h.sink).expect("more than 100 tables: the run has a $other$ row");
    assert!(
        !public_before
            .iter()
            .any(|(_, l, _)| l.contains(&("table_name".into(), "t99".into()))),
        "t99 is past the top 100"
    );

    let check = |what: &str, got: usize| {
        assert_eq!(got, n, "{what}: series written in the run under the lock");
        assert_eq!(
            table_size_series(&h.sink, ("table_name", "big")),
            before,
            "{what}: big keeps its last sizes"
        );
        assert_eq!(
            table_size_series(&h.sink, ("schema", "public")),
            public_before,
            "{what}: the other tables keep their rows"
        );
        // A locked table past the top 100 counts with its estimate, which after the vacuum is
        // its main fork's size. Shared catalogs (in $other$) can only grow meanwhile, by a page.
        let other = other_main(&h.sink).unwrap_or_else(|| panic!("{what}: $other$ is written"));
        assert!(
            other >= other_before && other <= other_before + 8192.0,
            "{what}: $other$ main size {other}, was {other_before}"
        );
    };

    let locker = admin(&db).await;
    let reindex_toast = format!("begin; reindex index {toast_index}");
    for (what, ddl) in [
        ("alter table", "begin; alter table big add column ddl_tmp int"),
        ("reindex index", "begin; reindex index big_pad"),
        ("reindex toast index", reindex_toast.as_str()),
        (
            "alter table past the top 100",
            "begin; alter table t99 add column ddl_tmp int",
        ),
        (
            "alter partitioned table",
            "begin; alter table parts add column ddl_tmp int",
        ),
    ] {
        locker.batch_execute(ddl).await.unwrap();
        let r = collector::collect_metric(&mut c, &m, &sql, &base, &h.ctx.em, &mut st).await;
        locker.batch_execute("rollback").await.unwrap();
        let got = r.unwrap_or_else(|e| panic!("{what}: the run failed: {}", code(&e)));
        tokio::time::sleep(Duration::from_millis(300)).await;
        check(what, got);
    }

    // A queued ALTER TABLE: it waits behind a reader, and a size function would queue behind it.
    let reader = admin(&db).await;
    reader.batch_execute("begin; select from big limit 1").await.unwrap();
    let waiter = admin(&db).await;
    let alter = tokio::spawn(async move {
        waiter
            .batch_execute("begin; alter table big add column queued_tmp int")
            .await
            .unwrap();
        waiter
    });
    let mut queued = false;
    for _ in 0..100 {
        let q: i64 = setup
            .query_one(
                "select count(*) from pg_locks where relation = 'big'::regclass \
                 and mode = 'AccessExclusiveLock' and not granted",
                &[],
            )
            .await
            .unwrap()
            .get(0);
        if q > 0 {
            queued = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(queued, "the ALTER TABLE queued behind the reader");
    let r = collector::collect_metric(&mut c, &m, &sql, &base, &h.ctx.em, &mut st).await;
    reader.batch_execute("rollback").await.unwrap();
    let waiter = alter.await.unwrap();
    waiter.batch_execute("rollback").await.unwrap();
    let got = r.unwrap_or_else(|e| panic!("queued alter table: the run failed: {}", code(&e)));
    tokio::time::sleep(Duration::from_millis(300)).await;
    check("queued alter table", got);

    // The lock gone, the size is read again: big grew, and the run reads its new size.
    setup
        .batch_execute("insert into big select g, repeat('y', 200) from generate_series(20001, 30000) g")
        .await
        .unwrap();
    collector::collect_metric(&mut c, &m, &sql, &base, &h.ctx.em, &mut st)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let want: i64 = setup
        .query_one("select pg_total_relation_size('big')", &[])
        .await
        .unwrap()
        .get(0);
    let total = table_size_series(&h.sink, ("table_name", "big"))
        .into_iter()
        .find(|(m, _, _)| m == "pgwatch_table_size_detailed_total_relation_size_b")
        .map(|(_, _, v)| v);
    assert_eq!(total, Some(want as f64), "big's size is read again after the lock");
    assert!(want as f64 > before.iter().map(|(_, _, v)| *v).fold(0.0, f64::max));
}
