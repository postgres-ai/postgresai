//! A database with very many different statements (#616): dashboards, the text snapshot and the
//! compaction must work within the default limits, those of a 512 MB container.
use pgai_mon::config::StoreCfg;
use pgai_mon::model::{day_of, now_ms, QueryText, Record, Sample, SourceId, DAY_MS};
use pgai_mon::store::StoreCore;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

const TEXTS: i64 = 50_000;

fn id(i: i64) -> i64 {
    xxhash_rust::xxh3::xxh3_64(&i.to_le_bytes()) as i64
}

fn body(i: i64) -> String {
    format!(
        "select {i} {}",
        format!("c{} = $1 and ", i % 50).repeat(40 + (i % 280) as usize)
    )
}

/// The texts of `day`, 125 MB in 10 flushes. Each flush also refreshes 2,000 earlier ones, and
/// statement 1 has a second, newer text.
fn store(dir: &std::path::Path, day: i64) -> StoreCore {
    let mut core = StoreCore::open(dir, &StoreCfg::default()).unwrap();
    let day = day * DAY_MS;
    let row = |i: i64, hash: u64, query: Option<String>, at: i64| QueryText {
        queryid: id(i),
        dbname: "db".into(),
        query_hash: hash,
        query,
        first_seen: at,
        last_seen: at,
        src: SourceId::default(),
    };
    for f in 0..10 {
        let at = day + f * 3_600_000;
        let n = TEXTS / 10;
        let mut v: Vec<QueryText> = (f * n..(f + 1) * n)
            .map(|i| row(i, i as u64, Some(body(i)), at))
            .collect();
        if f > 0 {
            v.extend((0..2_000).map(|i| row(i, i as u64, None, at)));
        }
        if f == 9 {
            v.push(row(1, 999_999, Some("select newest".into()), at));
        }
        for c in v.chunks(1_000) {
            core.append(Record::QueryTexts(c.to_vec())).unwrap();
        }
        core.flush().unwrap();
    }
    core
}

struct Serve(std::process::Child);

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn http(port: u16, method: &str, path: &str, body: &str) -> Option<String> {
    let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    let n = body.len();
    write!(c, "{method} {path} HTTP/1.0\r\nContent-Length: {n}\r\n\r\n{body}").ok()?;
    let mut raw = String::new();
    c.read_to_string(&mut raw).ok()?;
    Some(raw.split_once("\r\n\r\n")?.1.to_string())
}

/// The rows of `sql` from a new `serve` with the default limits, and the peak memory (MB) of its
/// SQL reader process: DuckDB's own limit does not count all of it.
fn rows(core: &StoreCore, sql: &str) -> (Vec<Vec<serde_json::Value>>, u64) {
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let s = Serve(
        Command::new(env!("CARGO_BIN_EXE_pgai-mon"))
            .args(["serve", "--no-compact", "--no-auth", "--store"])
            .arg(&core.shared.root)
            .args(["--listen", &format!("127.0.0.1:{port}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    for _ in 0..200 {
        if http(port, "GET", "/health", "").is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let b = http(port, "POST", "/sql", sql).expect("no reply");
    let v: serde_json::Value = serde_json::from_str(&b).unwrap_or_else(|_| panic!("{sql}: {b}"));
    assert!(v.get("error").is_none(), "{sql}: {b}");
    // the reader is a child of one of the server's threads
    let peak = std::fs::read_dir(format!("/proc/{}/task", s.0.id()))
        .unwrap()
        .filter_map(|t| std::fs::read_to_string(t.ok()?.path().join("children")).ok())
        .flat_map(|c| c.split_whitespace().map(String::from).collect::<Vec<_>>())
        .filter_map(|pid| std::fs::read_to_string(format!("/proc/{pid}/status")).ok())
        .filter_map(|st| {
            let l = st.lines().find(|l| l.starts_with("VmHWM:"))?;
            l.split_whitespace().nth(1)?.parse::<u64>().ok()
        })
        .max()
        .expect("no reader process");
    // a reader that needed too much memory is replaced, even when it has answered
    let h: serde_json::Value = serde_json::from_str(&http(port, "GET", "/health", "").unwrap()).unwrap();
    for k in ["memory_kills", "idle_recycles"] {
        assert_eq!(h["reader"][k], 0, "{sql}: {k}");
    }
    (serde_json::from_value(v["rows"].clone()).unwrap(), peak / 1024)
}

const SUMMARY: &str = "SELECT count(*), count(DISTINCT queryid), sum(epoch_ms(first_seen))::VARCHAR, \
     sum(epoch_ms(last_seen))::VARCHAR FROM query_texts";

/// The reader is killed at 192 MB; an idle one has about 55.
const PEAK_MB: u64 = 120;

#[test]
fn naming_a_few_statements_and_merging_a_day_fit_the_default_limits() {
    let dir = tempfile::tempdir().unwrap();
    let core = store(dir.path(), day_of(now_ms()) - 2);
    let ids: Vec<String> = (1..=10).map(|i| id(i).to_string()).collect();
    let keys = format!("SELECT unnest([{}])::VARCHAR AS queryid", ids.join(","));
    let names = "pgai_query_text_names((SELECT list(DISTINCT TRY_CAST(queryid AS BIGINT)) FROM keys))";
    let check = |what: &str| {
        // names of a result's statements, as in d1_query_analysis_topn.sql and pgss_window.sql
        let sql = format!(
            "WITH keys AS ({keys}) SELECT keys.queryid, qt.query FROM keys LEFT JOIN {names} qt \
             ON qt.queryid = TRY_CAST(keys.queryid AS BIGINT) AND qt.dbname = 'db'"
        );
        let (got, peak) = rows(&core, &sql);
        assert!(peak < PEAK_MB, "{what}: {peak} MB");
        assert_eq!(got.len(), 10, "{what}");
        for r in got {
            let key: i64 = r[0].as_str().unwrap().parse().unwrap();
            let i = (1..=10).find(|i| id(*i) == key).unwrap();
            let want = if i == 1 { "select newest".into() } else { body(i) };
            assert_eq!(r[1], want, "{what}: statement {i}");
        }
        // one statement's text by a constant id (query_text.sql, instance-jobs)
        let one = format!(
            "SELECT query FROM query_texts WHERE CAST(queryid AS VARCHAR) IN ('{}') ORDER BY last_seen DESC LIMIT 1",
            id(7)
        );
        let (got, peak) = rows(&core, &one);
        assert!(peak < PEAK_MB, "{what}: one text: {peak} MB");
        assert_eq!(got, vec![vec![serde_json::json!(body(7))]], "{what}");
    };
    check("before the merge");
    let before = rows(&core, SUMMARY).0;
    core.compactor().unwrap().run_once(now_ms(), true).unwrap();
    let files: Vec<_> = {
        let c = core.shared.catalog.lock().unwrap();
        c.files_of("query_texts").map(|f| (f.level, f.rows)).collect()
    };
    assert_eq!(files, vec![(2, TEXTS as u64 + 1)]);
    assert_eq!(rows(&core, SUMMARY).0, before);
    check("after the merge");
}

/// The merge before an upload has 32 MB, too little for this many new texts: they are uploaded
/// as they are, and the samples are still merged.
#[test]
fn many_new_texts_do_not_stop_the_merge_of_samples_before_an_upload() {
    // it takes the files of the current hour only
    let left = 3_600_000 - now_ms().rem_euclid(3_600_000);
    if left < 60_000 {
        std::thread::sleep(Duration::from_millis(left as u64 + 100));
    }
    let dir = tempfile::tempdir().unwrap();
    let mut core = store(dir.path(), day_of(now_ms()));
    for i in 0..3 {
        core.append(Record::Samples(vec![Sample {
            series_id: 1,
            ts: now_ms() + i,
            value: 1.0,
        }]))
        .unwrap();
        core.flush().unwrap();
    }
    let before = rows(&core, SUMMARY).0;
    let files = |kind: &str| core.shared.catalog.lock().unwrap().files_of(kind).count();
    let texts = files("query_texts");
    let merged = core.upload_compactor().unwrap().merge_unuploaded(&Default::default());
    let e = format!("{:#}", merged.unwrap_err());
    assert!(e.starts_with("query_texts of ") && e.contains("Out of Memory"), "{e}");
    assert_eq!((files("query_texts"), files("samples")), (texts, 1));
    assert_eq!(rows(&core, SUMMARY).0, before);
}
