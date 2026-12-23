//! The real `run` loop on an object store: the built binary with a `file://` bucket
//! (objstore::LocalCas, LocalFileSystem with a conditional PUT), log lines as the data source,
//! short intervals. Covers what tests/bucket.rs cannot: PGAI_MON_STORE, the uploader thread,
//! the final upload on SIGTERM, the lease at start, and the fenced writer's exit code.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_pgai-mon");

/// `n` jsonlog lines starting at line `from`, appended to `<dir>/pg.json`.
fn write_log(dir: &Path, from: usize, n: usize) {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("pg.json"))
        .unwrap();
    for k in from..from + n {
        writeln!(
            f,
            r#"{{"timestamp":"2026-11-09 00:{:02}:{:02}.000 UTC","pid":{k},"error_severity":"LOG","message":"line {k}","backend_type":"client backend"}}"#,
            (k / 60) % 60,
            k % 60
        )
        .unwrap();
    }
}

/// A config whose store_dir the environment overrides (PGAI_MON_STORE).
fn config(dir: &Path, name: &str, local: &Path, logs: Option<&Path>, upload_s: u64) -> PathBuf {
    let logs = logs.map_or(String::new(), |d| format!("logs:\n  - dir: {}\n", d.display()));
    let y = format!(
        "store_dir: /nonexistent/overridden\nmetrics_yml: /nonexistent/metrics.yml\n{logs}\
         store:\n  flush_interval_s: 1\n  s3:\n    local_dir: {}\n    upload_interval_s: {upload_s}\n    \
         delete_grace_s: 1\nhttp:\n  listen: 127.0.0.1:0\n",
        local.display()
    );
    let p = dir.join(format!("{name}.yml"));
    std::fs::write(&p, y).unwrap();
    p
}

fn spawn(cfg: &Path, url: &str) -> Child {
    Command::new(BIN)
        .args(["run", "--config", cfg.to_str().unwrap()])
        .env("PGAI_MON_STORE", url)
        .env("PGAI_NO_COMPACT", "1")
        .env("PGAI_MON_TOKEN", "test-token-0123456789")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

fn catalog(p: &Path) -> Option<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(p).ok()?).ok()
}

fn log_rows(cat: &serde_json::Value) -> u64 {
    cat["files"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["kind"] == "logs")
        .map(|f| f["rows"].as_u64().unwrap())
        .sum()
}

fn wait_for(what: &str, secs: u64, mut ok: impl FnMut() -> bool) {
    let t = Instant::now();
    while !ok() {
        assert!(t.elapsed() < Duration::from_secs(secs), "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn stderr(c: Child) -> (std::process::ExitStatus, String) {
    let out = c.wait_with_output().unwrap();
    (out.status, String::from_utf8_lossy(&out.stderr).into_owned())
}

fn signal(c: &Child, sig: i32) {
    assert_eq!(unsafe { libc::kill(c.id() as i32, sig) }, 0);
}

/// Every file the bucket catalog lists is an object of exactly its size.
fn intact(bucket: &Path, cat: &serde_json::Value) {
    for f in cat["files"].as_array().unwrap() {
        let p = bucket.join(f["path"].as_str().unwrap());
        let n = std::fs::metadata(&p)
            .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
            .len();
        assert_eq!(n, f["bytes"].as_u64().unwrap(), "{}", p.display());
    }
}

/// PGAI_MON_STORE selects the bucket; with an upload interval of an hour only the start's
/// commit happens during the run, so everything ingested reaches the bucket by the final
/// upload of a graceful stop (SIGTERM).
#[test]
fn sigterm_uploads_everything_flushed() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let (logs, local, bucket) = (root.join("logs"), root.join("local"), root.join("bucket"));
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::create_dir_all(&bucket).unwrap();
    let url = format!("file://{}/st", bucket.display());
    write_log(&logs, 0, 300);
    let cfg = config(&root, "a", &local, Some(&logs), 3600);
    let c = spawn(&cfg, &url);
    let bcat = bucket.join("st/catalog.json");
    wait_for("the start's commit", 30, || catalog(&bcat).is_some());
    write_log(&logs, 300, 200);
    wait_for("500 log rows flushed locally", 30, || {
        catalog(&local.join("catalog.json")).is_some_and(|c| log_rows(&c) == 500)
    });
    assert_eq!(
        log_rows(&catalog(&bcat).unwrap()),
        0,
        "nothing uploaded before the stop"
    );
    signal(&c, libc::SIGTERM);
    let (st, err) = stderr(c);
    assert!(st.success(), "{st:?}\n{err}");
    let cat = catalog(&bcat).unwrap();
    assert_eq!(log_rows(&cat), 500, "{err}");
    intact(&bucket.join("st"), &cat);
}

/// Two writers on one prefix through the real loop: a second start is refused while the first
/// commits; once the first stops committing (SIGSTOP) for lease_intervals (3) x the upload
/// interval, a start takes the store over with no flag; the first wakes up (SIGCONT), its
/// next commit is refused, it exits with code 4, and the bucket stays the new writer's.
#[test]
fn stale_lease_is_taken_over_and_the_zombie_exits_4() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let (logs, bucket) = (root.join("logs"), root.join("bucket"));
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::create_dir_all(&bucket).unwrap();
    let url = format!("file://{}/st", bucket.display());
    let bcat = bucket.join("st/catalog.json");
    write_log(&logs, 0, 100);
    let a = spawn(&config(&root, "a", &root.join("la"), Some(&logs), 1), &url);
    wait_for("A's logs in the bucket", 30, || {
        catalog(&bcat).is_some_and(|c| log_rows(&c) == 100)
    });
    let id_a = std::fs::read_to_string(root.join("la/writer.id")).unwrap();

    // fresh lease: refused
    let cfg_b = config(&root, "b", &root.join("lb"), None, 1);
    let (st, err) = stderr(spawn(&cfg_b, &url));
    assert!(
        !st.success() && err.contains("refusing to start a second writer"),
        "{st:?}\n{err}"
    );

    // A stops committing; after the lease (3 s) B takes over without takeover: true
    signal(&a, libc::SIGSTOP);
    std::thread::sleep(Duration::from_millis(3_500));
    let b = spawn(&cfg_b, &url);
    wait_for("B's commit", 30, || {
        let id_b = std::fs::read_to_string(root.join("lb/writer.id")).unwrap_or_default();
        !id_b.is_empty()
            && catalog(&bcat).is_some_and(|c| c["writer"]["id"] == id_b.as_str() && c["writer"]["epoch"] == 2)
    });
    let id_b = std::fs::read_to_string(root.join("lb/writer.id")).unwrap();
    assert_ne!(id_a, id_b);

    // the zombie wakes up with new data and is fenced at its next commit
    write_log(&logs, 100, 50);
    signal(&a, libc::SIGCONT);
    let t = Instant::now();
    let (st, err) = stderr(a);
    assert_eq!(st.code(), Some(4), "{err}");
    assert!(err.contains("is fenced"), "{err}");
    assert!(t.elapsed() < Duration::from_secs(20));
    let cat = catalog(&bcat).unwrap();
    assert_eq!(cat["writer"]["id"], id_b.as_str());
    assert_eq!(log_rows(&cat), 100, "the zombie's rows never got in");
    intact(&bucket.join("st"), &cat);
    // B goes on committing
    let hb = cat["writer"]["heartbeat_ms"].as_i64().unwrap();
    wait_for("B's next commit", 10, || {
        catalog(&bcat).is_some_and(|c| c["writer"]["heartbeat_ms"].as_i64().unwrap() > hb)
    });
    signal(&b, libc::SIGTERM);
    let (st, err) = stderr(b);
    assert!(st.success(), "{err}");
    intact(&bucket.join("st"), &catalog(&bcat).unwrap());
}

/// `--work-dir` overrides both `store.s3.local_dir` and the default `/var/lib/pgai-mon`,
/// keeping independent runs isolated on separate WAL/staging directories.
#[test]
fn work_dir_cli_flag_isolates_local_staging_dir() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let (logs, unused_local, work_dir, bucket) = (
        root.join("logs"),
        root.join("unused_local"),
        root.join("isolated_work"),
        root.join("bucket"),
    );
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::create_dir_all(&bucket).unwrap();
    let url = format!("file://{}/st", bucket.display());
    write_log(&logs, 0, 50);
    let cfg = config(&root, "wd", &unused_local, Some(&logs), 3600);
    let c = Command::new(BIN)
        .args([
            "run",
            "--config",
            cfg.to_str().unwrap(),
            "--work-dir",
            work_dir.to_str().unwrap(),
        ])
        .env("PGAI_MON_STORE", &url)
        .env("PGAI_NO_COMPACT", "1")
        .env("PGAI_MON_TOKEN", "test-token-0123456789")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let bcat = bucket.join("st/catalog.json");
    wait_for("isolated work_dir flush", 30, || {
        catalog(&work_dir.join("catalog.json")).is_some_and(|c| log_rows(&c) == 50)
    });
    assert!(
        !unused_local.exists(),
        "config local_dir must not be touched when --work-dir is passed"
    );
    signal(&c, libc::SIGTERM);
    let (st, err) = stderr(c);
    assert!(st.success(), "{st:?}\n{err}");
    assert_eq!(log_rows(&catalog(&bcat).unwrap()), 50, "{err}");
}

/// If the final upload on SIGTERM fails (for example, the bucket prefix was replaced by an
/// unwritable file or another writer fenced this one), `pgai-mon run` exits non-zero instead
/// of silently returning 0.
#[test]
fn sigterm_final_upload_failure_exits_nonzero() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let (logs, work_dir, bucket) = (root.join("logs"), root.join("work"), root.join("bucket"));
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::create_dir_all(&bucket).unwrap();
    let url = format!("file://{}/st", bucket.display());
    write_log(&logs, 0, 50);
    let cfg = config(&root, "fail", &work_dir, Some(&logs), 3600);
    let c = spawn(&cfg, &url);
    let bcat = bucket.join("st/catalog.json");
    wait_for("start commit and local flush", 30, || {
        catalog(&bcat).is_some() && catalog(&work_dir.join("catalog.json")).is_some_and(|c| log_rows(&c) == 50)
    });
    // Corrupt/tamper catalog.json with another writer's epoch so the final release() fails with Fenced.
    let mut foreign = catalog(&bcat).unwrap();
    foreign["writer"]["id"] = serde_json::json!("other-writer-id");
    foreign["writer"]["epoch"] = serde_json::json!(99);
    std::fs::write(&bcat, serde_json::to_vec(&foreign).unwrap()).unwrap();

    signal(&c, libc::SIGTERM);
    let (st, err) = stderr(c);
    assert!(
        !st.success(),
        "expected non-zero exit when final upload fails, got {st:?}\n{err}"
    );
    assert!(
        err.contains("final upload failed"),
        "expected final upload failure message in stderr:\n{err}"
    );
}

/// If `core.flush()` fails during graceful SIGTERM shutdown (e.g. catalog.json.tmp cannot be
/// written), `pgai-mon run` must propagate the flush error and exit non-zero instead of
/// acknowledging the flush and returning 0. What earlier flushes wrote still reaches the
/// bucket, and the lease is released.
#[test]
fn sigterm_final_flush_failure_exits_nonzero_and_still_uploads() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let (logs, work_dir, bucket) = (root.join("logs"), root.join("work"), root.join("bucket"));
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::create_dir_all(&bucket).unwrap();
    let url = format!("file://{}/st", bucket.display());
    write_log(&logs, 0, 50);
    let c = spawn(&config(&root, "flush_fail", &work_dir, Some(&logs), 3600), &url);
    let bcat = bucket.join("st/catalog.json");
    wait_for("start commit and local flush", 30, || {
        catalog(&bcat).is_some() && catalog(&work_dir.join("catalog.json")).is_some_and(|c| log_rows(&c) == 50)
    });

    // Block Catalog::write() by placing a directory at catalog.json.tmp while leaving WAL writable.
    std::fs::create_dir_all(work_dir.join("catalog.json.tmp/keep")).unwrap();
    write_log(&logs, 50, 20);
    wait_for("the last line in the WAL", 15, || wal_has(&work_dir, "line 69"));

    signal(&c, libc::SIGTERM);
    let (st, err) = stderr(c);
    assert_eq!(st.code(), Some(1), "{err}");
    assert!(err.contains("shutdown flush failed"), "{err}");
    assert!(err.contains("final WAL flush failed"), "{err}");
    assert!(!err.contains("final upload failed"), "{err}");
    let cat = catalog(&bcat).unwrap();
    assert_eq!(log_rows(&cat), 50, "{err}");
    assert_eq!(cat["writer"]["released"], true, "{err}");
    intact(&bucket.join("st"), &cat);
}

/// Killed when the test ends, also by a failed assertion.
struct Killed(Child);
impl Drop for Killed {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// POST /sql: the body's rows and the x-pgai-cache header (None: not serving yet).
fn sql(port: u16, q: &str) -> Option<(serde_json::Value, String)> {
    use std::io::Read;
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    write!(
        s,
        "POST /sql HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{q}",
        q.len()
    )
    .ok()?;
    let mut r = String::new();
    s.read_to_string(&mut r).ok()?;
    let (head, body) = r.split_once("\r\n\r\n")?;
    assert!(head.starts_with("HTTP/1.1 200"), "{r}");
    let cache = head.lines().find_map(|l| l.strip_prefix("x-pgai-cache: "))?;
    let body: serde_json::Value = serde_json::from_str(body).unwrap();
    Some((body["rows"].clone(), cache.to_string()))
}

/// A read-only `run` started while the store is still written: its first, empty answer is cached
/// and must go when the bucket's catalog changes; with an unchanged store the cache keeps serving.
#[test]
fn a_read_only_run_follows_the_bucket_and_keeps_its_cache() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let (logs, bucket) = (root.join("logs"), root.join("bucket"));
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::create_dir_all(&bucket).unwrap();
    let url = format!("file://{}/st", bucket.display());
    let bcat = bucket.join("st/catalog.json");
    let _w = Killed(spawn(&config(&root, "w", &root.join("lw"), Some(&logs), 1), &url));
    wait_for("the start's commit", 30, || catalog(&bcat).is_some());

    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let cfg = root.join("reader.yml");
    let y = format!(
        "store_dir: {url}\nread_only: true\nmetrics_yml: /nonexistent/metrics.yml\n\
         http:\n  listen: 127.0.0.1:{port}\n  auth:\n    disabled: true\n  s3:\n    catalog_ttl_ms: 500\n"
    );
    std::fs::write(&cfg, y).unwrap();
    let reader = Command::new(BIN)
        .args(["run", "--config", cfg.to_str().unwrap()])
        .env_remove("PGAI_MON_STORE")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _r = Killed(reader);
    let q = "select count(*) as n from logs";
    let is = |n: u64, cache: &str| sql(port, q).is_some_and(|(r, c)| r == serde_json::json!([[n]]) && c == cache);
    wait_for("the empty answer from the cache", 30, || is(0, "hit"));

    write_log(&logs, 0, 40);
    wait_for("the rows in the bucket", 30, || {
        catalog(&bcat).is_some_and(|c| log_rows(&c) == 40)
    });
    wait_for("the new answer from the cache", 15, || is(40, "hit"));
}

/// Whether a WAL segment of the store in `dir` holds `text` (log records are JSON).
fn wal_has(dir: &Path, text: &str) -> bool {
    std::fs::read_dir(dir.join("wal"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| std::fs::read(e.path()).ok())
        .any(|b| b.windows(text.len()).any(|w| w == text.as_bytes()))
}

/// With a bucket, `run` flushes twice on a stop: when only the first flush fails, nothing is
/// lost, so the exit status is 0.
#[test]
fn sigterm_transient_first_flush_failure_exits_zero() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let (logs, work_dir, bucket) = (root.join("logs"), root.join("work"), root.join("bucket"));
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::create_dir_all(&bucket).unwrap();
    let url = format!("file://{}/st", bucket.display());

    // Long flush_interval_s so records stay in WAL until SIGTERM triggers the shutdown flush.
    let y = format!(
        "store_dir: /nonexistent/overridden\nmetrics_yml: /nonexistent/metrics.yml\n\
         logs:\n  - dir: {}\n\
         store:\n  flush_interval_s: 3600\n  s3:\n    local_dir: {}\n    upload_interval_s: 3600\n    \
         delete_grace_s: 1\nhttp:\n  listen: 127.0.0.1:0\n",
        logs.display(),
        work_dir.display()
    );
    let cfg = root.join("flush_retry.yml");
    std::fs::write(&cfg, y).unwrap();

    let c = spawn(&cfg, &url);
    let bcat = bucket.join("st/catalog.json");
    wait_for("start commit", 30, || catalog(&bcat).is_some());
    write_log(&logs, 0, 20);
    wait_for("the last line in the WAL", 15, || wal_has(&work_dir, "line 19"));

    // A FIFO at catalog.json.tmp fails exactly one save: the writer's open waits for the reader
    // below, its fsync fails (EINVAL), and the FIFO is gone before the next save.
    let fifo = work_dir.join("catalog.json.tmp");
    let p = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(p.as_ptr(), 0o600) }, 0);
    std::thread::spawn(move || {
        let mut f = std::fs::File::open(&fifo).unwrap();
        std::fs::remove_file(&fifo).unwrap();
        let _ = std::io::copy(&mut f, &mut std::io::sink());
    });

    signal(&c, libc::SIGTERM);
    let (st, err) = stderr(c);
    assert!(err.contains("shutdown flush failed"), "{err}");
    assert!(st.success(), "{st:?}\n{err}");
    assert_eq!(log_rows(&catalog(&bcat).unwrap()), 20, "{err}");
}

/// `import-store` with the config of `run`, on a local store and in a bucket: refused while the
/// collector runs, done after it stopped, and a start then keeps the history.
#[test]
fn import_store_waits_for_the_collector_to_stop() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let (logs, hist, export) = (root.join("logs"), root.join("hist"), root.join("export.jsonl"));
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::create_dir_all(root.join("bucket")).unwrap();
    write_log(&logs, 0, 5);
    let ts: Vec<i64> = (0..600).map(|i| 1_796_515_200_000 + i * 60_000).collect(); // 2026-12-06
    let metric = serde_json::json!({"__name__": "m", "node_name": "old"});
    let line = serde_json::json!({"metric": metric, "values": ts, "timestamps": ts});
    std::fs::write(&export, format!("{line}\n")).unwrap();
    let run = |args: &[&str], store: &str| {
        let mut c = Command::new(BIN);
        c.args(args).current_dir(&root);
        if !store.is_empty() {
            c.env("PGAI_MON_STORE", store);
        }
        let o = c.output().unwrap();
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        (o.status.success(), text(&o.stdout), text(&o.stderr))
    };
    let (h, x) = (hist.to_str().unwrap(), export.to_str().unwrap());
    let label = "node_name=primary";
    let (ok, _, err) = run(&["load", "--store", h, "--input", x, "--set-label", label], "");
    assert!(ok, "{err}");
    let bucket = format!("file://{}/st", root.join("bucket").display());
    for (name, store) in [("local", root.join("st").display().to_string()), ("bucket", bucket)] {
        let work = root.join(format!("work-{name}"));
        let cfg = config(&root, name, &work, Some(&logs), 3600);
        let dir = if name == "local" { root.join("st") } else { work };
        let import = ["import-store", "--config", cfg.to_str().unwrap(), "--from", h];
        let c = spawn(&cfg, &store);
        wait_for("the first flush", 30, || {
            catalog(&dir.join("catalog.json")).is_some_and(|c| log_rows(&c) == 5)
        });
        let compact = ["compact", "--store", dir.to_str().unwrap()];
        for args in [&import[..], &compact[..]] {
            let (ok, _, err) = run(args, &store);
            assert!(!ok && err.contains("another pgai-mon is using"), "{name}: {err}");
        }
        signal(&c, libc::SIGTERM);
        let (st, err) = stderr(c);
        assert!(st.success(), "{name}: {err}");
        let (ok, out, err) = run(&import, &store);
        assert!(ok, "{name}: {err}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["import"]["samples"], 600, "{name}: {out}");
        // the collector's next run
        write_log(&logs, 5, 5);
        let c = spawn(&cfg, &store);
        wait_for("the next flush", 30, || {
            catalog(&dir.join("catalog.json")).is_some_and(|c| log_rows(&c) == 10)
        });
        signal(&c, libc::SIGTERM);
        let (st, err) = stderr(c);
        assert!(st.success(), "{name}: {err}");
        let q = "select s.labels['node_name'], count(*) from pgai_samples('m', [], 0, 1800000000000) p \
                 join series s using (series_id) group by 1";
        let (_, out, err) = run(&["query", "--store", store.trim_start_matches("file://"), q], "");
        assert!(out.contains("[[\"primary\",600]]"), "{name}: {out} {err}");
        std::fs::remove_file(logs.join("pg.json")).unwrap();
        write_log(&logs, 0, 5);
    }
    let (ok, _, err) = run(&["load", "--store", "s3://b/p", "--input", x], "");
    assert!(!ok && err.contains("then use `import-store`"), "{err}");
    assert!(!root.join("s3:").exists());
}
