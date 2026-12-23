//! `import-store`: history built offline goes into a live store, local or in a bucket, once.
use object_store::{memory::InMemory, ObjectStore};
use pgai_mon::bucket::{Bucket, BucketCfg, Failpoint};
use pgai_mon::catalog::Catalog;
use pgai_mon::config::{HttpCfg, StoreCfg};
use pgai_mon::import::{import_into, ImportStats, Source};
use pgai_mon::model::{day_of, now_ms, QueryText, Record, DAY_MS};
use pgai_mon::query::{Reader, EMBEDDED_VIEWS_SQL};
use pgai_mon::store::{Shared, StoreCore};
use pgai_mon::tools::{load_vm_export, load_vm_export_as, parse_label};
use std::path::Path;
use std::sync::Arc;

const STEP: i64 = 60_000;

/// A counter and a gauge of 3 series each in [t0, t1), as a VictoriaMetrics export. `node` and
/// `extra` are the labels that differ between the old and the new collector.
fn export(t0: i64, t1: i64, node: &str, extra: &str) -> String {
    let ts: Vec<i64> = (t0..t1).step_by(STEP as usize).collect();
    let mut out = String::new();
    for m in ["m_total", "m_gauge"] {
        for i in 0..3i64 {
            let v: Vec<i64> = ts
                .iter()
                .map(|t| {
                    let n = t / STEP;
                    if m == "m_total" {
                        n * (i + 1)
                    } else {
                        (n * 7 + i) % 100
                    }
                })
                .collect();
            out += &format!(
                "{{\"metric\":{{\"__name__\":\"{m}\",\"i\":\"{i}\",\"node_name\":\"{node}\"{extra}}},\"values\":{v:?},\"timestamps\":{ts:?}}}\n"
            );
        }
    }
    out
}

fn load(dir: &Path, data: String, labels: &[(&str, &str)]) {
    let mut core = StoreCore::open(dir, &StoreCfg::default()).unwrap();
    let l: Vec<_> = labels.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    load_vm_export_as(&mut core, &mut std::io::Cursor::new(data), 1_000, false, &l).unwrap();
}

/// The old collector's history in [t0, t1), relabelled and compacted.
fn history(dir: &Path, t0: i64, t1: i64) {
    load(
        dir,
        export(t0, t1, "old-host", ",\"sink_type\":\"prometheus\""),
        &[("node_name", "primary"), ("sink_type", "")],
    );
    let core = StoreCore::open(dir, &StoreCfg::default()).unwrap();
    core.compactor().unwrap().run_once(now_ms(), true).unwrap();
}

fn text(queryid: i64, ts: i64) -> Record {
    Record::QueryTexts(vec![QueryText {
        queryid,
        dbname: "db1".into(),
        query_hash: queryid as u64,
        query: Some(format!("select {queryid}")),
        first_seen: ts,
        last_seen: ts,
        src: Default::default(),
    }])
}

fn reader(root: &Path) -> Reader {
    let views = format!("{EMBEDDED_VIEWS_SQL}\n;\n{}", include_str!("../sql/macros.sql"));
    let sh = Shared::open_read_only(root).unwrap();
    Reader::new(sh, HttpCfg::default(), views, vec![]).unwrap()
}

fn rows(root: &Path, sql: &str) -> Vec<String> {
    let res = reader(root).run(sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    res.rows.iter().map(|x| x.get().to_string()).collect()
}

fn answers(root: &Path, t0: i64, t1: i64) -> Vec<String> {
    let r = reader(root);
    let hour = 3_600_000;
    let (h0, h1) = (t0 - t0 % hour + 2 * hour, t1 - t1 % hour);
    let day1 = h1 - h1 % DAY_MS;
    let mut out = Vec::new();
    for sql in [
        "SELECT series_id, metric, labels FROM series ORDER BY 1".to_string(),
        format!("SELECT series_id, count(*), count(DISTINCT ts), min(ts), max(ts), sum(value) FROM pgai_samples('m_gauge', [], {t0}, {t1}) GROUP BY 1 ORDER BY 1"),
        format!("SELECT series_id, t, value FROM prom_increase('m_total', [], {h0}, {h1}, {hour}, {hour}) ORDER BY 1, 2"),
        format!("SELECT series_id, t, value FROM prom_rate('m_total', [['i', '=', '1']], {h0}, {h1}, {hour}, {}) ORDER BY 1, 2", 2 * hour),
        format!("SELECT series_id, t, value FROM prom_max_over_time('m_gauge', [], {}, {day1}, {DAY_MS}, {DAY_MS}) ORDER BY 1, 2", day1 - 3 * DAY_MS),
        format!("SELECT series_id, t, value FROM prom_last('m_gauge', [], {h0}, {h1}, {hour}) ORDER BY 1, 2"),
    ] {
        let res = r.run(&sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
        assert!(!res.rows.is_empty(), "no rows: {sql}");
        out.extend(res.rows.iter().map(|x| x.get().to_string()));
    }
    out
}

struct Remote {
    url: String,
    store: Arc<InMemory>,
}

impl Remote {
    fn new(name: &str) -> Self {
        Self {
            url: format!("s3://import-{name}/t1"),
            store: Arc::new(InMemory::new()),
        }
    }
    fn open(&self, dir: &Path) -> Arc<Bucket> {
        let s: Arc<dyn ObjectStore> = self.store.clone();
        Bucket::with_store(&self.url, s, dir, BucketCfg::default()).unwrap()
    }
    fn first_sample(&self) -> i64 {
        let c = self.catalog(tmp().path());
        let first = c.files_of("samples").map(|f| f.min_ts).min();
        first.unwrap()
    }
    /// Another directory takes the store, commits, and stops cleanly.
    fn take_over(&self, dir: &Path) {
        let s: Arc<dyn ObjectStore> = self.store.clone();
        let force = BucketCfg {
            takeover: true,
            ..BucketCfg::default()
        };
        let o = Bucket::with_store(&self.url, s, dir, force).unwrap();
        o.attach(pgai_mon::store::DEFAULT_LAYOUT).unwrap();
        let core = StoreCore::open(&o.local, &StoreCfg::default()).unwrap();
        o.release(&core.shared).unwrap();
        o.close();
    }
    /// A collector that ran on `dir`: `data`, committed. `released`: it was stopped cleanly.
    fn live(&self, dir: &Path, data: String, released: bool) {
        let b = self.open(dir);
        b.attach(pgai_mon::store::DEFAULT_LAYOUT).unwrap();
        let mut core = StoreCore::open(&b.local, &StoreCfg::default()).unwrap();
        load_vm_export(&mut core, &mut std::io::Cursor::new(data), 1_000, false).unwrap();
        b.sync(&core.shared, None).unwrap();
        core.compactor().unwrap().run_once(now_ms(), false).unwrap();
        b.sync(&core.shared, None).unwrap();
        if released {
            b.release(&core.shared).unwrap();
        }
        b.close();
    }
    fn import(&self, dir: &Path, from: &Path, dry_run: bool) -> anyhow::Result<ImportStats> {
        let b = self.open(dir);
        let r = import_into(&b.local, &StoreCfg::default(), &Source::open(from)?, Some(&b), dry_run);
        b.close();
        r
    }
    fn catalog(&self, dir: &Path) -> Catalog {
        let b = self.open(dir);
        let c = b.remote_catalog().unwrap().unwrap();
        b.close();
        c
    }
    /// What another machine reads from the bucket alone.
    fn answers(&self, t0: i64, t1: i64) -> Vec<String> {
        pgai_mon::objstore::set_overlay(&self.url, None).unwrap();
        answers(Path::new(&self.url), t0, t1)
    }
}

/// The same data collected by one store from the start.
fn reference(t0: i64, t1: i64) -> Vec<String> {
    let d = tempfile::tempdir().unwrap();
    load(d.path(), export(t0, t1, "primary", ""), &[]);
    let core = StoreCore::open(d.path(), &StoreCfg::default()).unwrap();
    core.compactor().unwrap().run_once(now_ms(), false).unwrap();
    answers(d.path(), t0, t1)
}

fn tmp() -> tempfile::TempDir {
    tempfile::tempdir().unwrap()
}

fn midnight() -> i64 {
    day_of(now_ms()) * DAY_MS
}

/// `t0`, the join, and `t1`: 5 days of history, then live data. The shared day is closed and
/// already compacted by the collector.
fn closed_join() -> (i64, i64, i64) {
    let m = midnight();
    (m - 8 * DAY_MS, m - 3 * DAY_MS + DAY_MS / 2 + 5 * STEP, m - DAY_MS)
}

#[test]
fn history_joins_the_live_data_in_a_bucket() {
    let (t0, cut, t1) = closed_join();
    let (r, dir, src) = (Remote::new("closed"), tmp(), tmp());
    r.live(dir.path(), export(cut, t1, "primary", ""), true);
    history(src.path(), t0, cut);
    {
        // query texts of an older day and of the shared day
        let mut core = StoreCore::open(src.path(), &StoreCfg::default()).unwrap();
        core.append(text(1, t0)).unwrap();
        core.append(text(2, cut - 1)).unwrap();
        core.flush().unwrap();
    }
    let before = r.catalog(dir.path());
    let st = r.import(dir.path(), src.path(), false).unwrap();
    assert_eq!(st.samples as i64, 6 * (cut - t0) / STEP);
    assert!(
        r.answers(t0, t1) == reference(t0, t1),
        "answers differ from one store's"
    );
    let q = "SELECT queryid, query, epoch_ms(first_seen) FROM query_texts ORDER BY 1";
    let want = [
        format!("[1,\"select 1\",{t0}]"),
        format!("[2,\"select 2\",{}]", cut - 1),
    ];
    assert_eq!(rows(Path::new(&r.url), q), want);
    let c = r.catalog(dir.path());
    assert!(c.writer.as_ref().unwrap().released);
    assert!(c.data_epoch > before.data_epoch);
    // compacted: one samples file and one rollup a day, also on the shared day
    for d in day_of(t0)..=day_of(t1 - 1) {
        for kind in ["samples", "rollup_1h", "series"] {
            let f: Vec<_> = c.files_of(kind).filter(|f| f.day == d).collect();
            assert!(f.len() == 1 && f[0].level == 2, "{kind} of day {d}: {f:?}");
            assert!(kind != "series" || f[0].registered);
        }
    }
    // the collector goes on from here, on the same directory and on a new machine
    r.live(dir.path(), export(t1, t1 + DAY_MS / 4, "primary", ""), true);
    assert!(r.answers(t0, t1 + DAY_MS / 4) == reference(t0, t1 + DAY_MS / 4));
    let fresh = tmp();
    r.live(
        fresh.path(),
        export(t1 + DAY_MS / 4, t1 + DAY_MS / 2, "primary", ""),
        true,
    );
    assert!(r.answers(t0, t1 + DAY_MS / 2) == reference(t0, t1 + DAY_MS / 2));
}

#[test]
fn history_joins_a_day_that_is_still_open() {
    let now = now_ms() - now_ms() % STEP;
    let cut = midnight() + (now - midnight()) / STEP / 2 * STEP;
    let t0 = midnight() - 4 * DAY_MS;
    let (r, dir, src) = (Remote::new("open"), tmp(), tmp());
    r.live(dir.path(), export(cut, now + STEP, "primary", ""), true);
    history(src.path(), t0, cut);
    r.import(dir.path(), src.path(), false).unwrap();
    assert!(r.answers(t0, now + STEP) == reference(t0, now + STEP));
}

#[test]
fn history_goes_into_a_local_store_and_an_empty_one() {
    let (t0, cut, t1) = closed_join();
    let (dir, src, empty) = (tmp(), tmp(), tmp());
    load(dir.path(), export(cut, t1, "primary", ""), &[]);
    history(src.path(), t0, cut);
    let s = Source::open(src.path()).unwrap();
    import_into(dir.path(), &StoreCfg::default(), &s, None, false).unwrap();
    assert!(answers(dir.path(), t0, t1) == reference(t0, t1));
    import_into(empty.path(), &StoreCfg::default(), &s, None, false).unwrap();
    assert!(answers(empty.path(), t0, cut) == answers(src.path(), t0, cut));
}

#[test]
fn a_refused_import_changes_nothing() {
    let (t0, cut, t1) = closed_join();
    let (r, dir, src, late) = (Remote::new("refused"), tmp(), tmp(), tmp());
    r.live(dir.path(), export(cut, t1, "primary", ""), false);
    history(src.path(), t0, cut);
    history(late.path(), t0, cut + STEP);
    let state = |r: &Remote| serde_json::to_string(&r.catalog(dir.path())).unwrap();
    let before = state(&r);
    // the collector runs (its lease is fresh)
    let e = r.import(dir.path(), src.path(), false).unwrap_err().to_string();
    assert!(e.contains("stop it first"), "{e}");
    assert_eq!(state(&r), before);
    r.live(dir.path(), String::new(), true);
    let before = state(&r);
    // one sample too many: the message says where to cut
    let e = r.import(dir.path(), late.path(), false).unwrap_err().to_string();
    assert!(e.contains(&format!("only samples before {cut}")), "{e}");
    // a dry run says what the import would add
    let dry = r.import(dir.path(), src.path(), true).unwrap();
    assert_eq!(state(&r), before);
    let done = r.import(dir.path(), src.path(), false).unwrap();
    assert_eq!(
        (dry.samples, dry.files, dry.bytes),
        (done.samples, done.files, done.bytes)
    );
    // a second time
    let before = state(&r);
    let e = r.import(dir.path(), src.path(), false).unwrap_err().to_string();
    assert!(e.contains("already has data"), "{e}");
    assert_eq!(state(&r), before);
    assert!(r.answers(t0, t1) == reference(t0, t1));
}

#[test]
fn after_a_stop_during_the_upload_the_import_can_run_again() {
    let (t0, cut, t1) = closed_join();
    let (r, dir, src) = (Remote::new("crash"), tmp(), tmp());
    r.live(dir.path(), export(cut, t1, "primary", ""), true);
    history(src.path(), t0, cut);
    let b = r.open(dir.path());
    b.attach(pgai_mon::store::DEFAULT_LAYOUT).unwrap();
    let mut core = StoreCore::open(&b.local, &StoreCfg::default()).unwrap();
    *b.failpoint.lock().unwrap() = Some(Failpoint::AfterUpload);
    let s = Source::open(src.path()).unwrap();
    assert!(pgai_mon::import::import(&mut core, &s, Some(&b)).is_err());
    drop(core);
    b.close();
    // the collector starts on its directory: nothing was imported, and it can run again
    r.live(dir.path(), String::new(), true);
    assert!(r.answers(cut, t1) == reference(cut, t1));
    r.import(dir.path(), src.path(), false).unwrap();
    assert!(r.answers(t0, t1) == reference(t0, t1));
}

#[test]
fn a_stop_before_the_commit_ends_whole_or_not_at_all() {
    let (t0, cut, t1) = closed_join();
    for takeover in [false, true] {
        let (r, dir, src, other) = (Remote::new(&format!("cut-{takeover}")), tmp(), tmp(), tmp());
        r.live(dir.path(), export(cut, t1, "primary", ""), true);
        history(src.path(), t0, cut);
        let b = r.open(dir.path());
        b.attach(pgai_mon::store::DEFAULT_LAYOUT).unwrap();
        let mut core = StoreCore::open(&b.local, &StoreCfg::default()).unwrap();
        // in the local catalog, not in the bucket's
        pgai_mon::import::add(&mut core, &Source::open(src.path()).unwrap(), None).unwrap();
        drop(core);
        b.close();
        if takeover {
            r.take_over(other.path());
        }
        r.live(dir.path(), String::new(), true);
        if takeover {
            assert!(r.answers(cut, t1) == reference(cut, t1), "changed");
            assert_eq!(r.first_sample(), cut, "a part of the import went in");
            r.import(dir.path(), src.path(), false).unwrap();
        }
        assert!(r.answers(t0, t1) == reference(t0, t1), "takeover: {takeover}");
        assert!(r.import(dir.path(), src.path(), false).is_err());
    }
}

#[test]
fn an_import_into_an_empty_bucket_goes_in_once() {
    let (t0, cut, t1) = closed_join();
    let src = tmp();
    history(src.path(), t0, cut);
    for same in [true, false] {
        let (r, dir, other) = (Remote::new(&format!("empty-{same}")), tmp(), tmp());
        let b = r.open(dir.path());
        b.attach(pgai_mon::store::DEFAULT_LAYOUT).unwrap();
        let mut core = StoreCore::open(&b.local, &StoreCfg::default()).unwrap();
        b.sync(&core.shared, None).unwrap();
        pgai_mon::import::add(&mut core, &Source::open(src.path()).unwrap(), None).unwrap();
        drop(core);
        b.close();
        // meanwhile another directory gets the same import, or a collector's newer data
        r.take_over(other.path());
        if same {
            r.import(other.path(), src.path(), false).unwrap();
        } else {
            r.live(other.path(), export(cut, t1, "primary", ""), true);
        }
        r.live(dir.path(), String::new(), true);
        let end = if same { cut } else { t1 };
        assert!(r.answers(t0, end) == reference(t0, end), "same: {same}");
        let n: u64 = r.catalog(tmp().path()).files_of("samples").map(|f| f.rows).sum();
        assert_eq!(n as i64, 6 * (end - t0) / STEP, "same: {same}");
    }
}

#[test]
fn an_upload_merge_leaves_an_import_apart() {
    let (dir, src) = (tmp(), tmp());
    // today: the store's day is open
    let cut = now_ms() / STEP * STEP - 10 * STEP;
    load(src.path(), export(cut - 20 * STEP, cut, "primary", ""), &[]);
    let mut core = StoreCore::open(dir.path(), &StoreCfg::default()).unwrap();
    for i in 0..3 {
        let mut d = std::io::Cursor::new(export(cut + i * STEP, cut + (i + 1) * STEP, "primary", ""));
        load_vm_export(&mut core, &mut d, 1_000, false).unwrap();
    }
    pgai_mon::import::add(&mut core, &Source::open(src.path()).unwrap(), None).unwrap();
    let imported = |c: &StoreCore| {
        let cat = c.shared.catalog.lock().unwrap();
        cat.files.iter().filter(|f| pgai_mon::import::is_imported(f)).count()
    };
    let n = imported(&core);
    assert!(n > 0);
    core.compactor().unwrap().merge_unuploaded(&Default::default()).unwrap();
    assert_eq!(imported(&core), n);
}

#[test]
fn a_takeover_during_the_upload_leaves_no_part_of_the_import() {
    let (t0, cut, t1) = closed_join();
    let (r, dir, src, other) = (Remote::new("fenced"), tmp(), tmp(), tmp());
    r.live(dir.path(), export(cut, t1, "primary", ""), true);
    history(src.path(), t0, cut);
    let b = r.open(dir.path());
    b.attach(pgai_mon::store::DEFAULT_LAYOUT).unwrap();
    let mut core = StoreCore::open(&b.local, &StoreCfg::default()).unwrap();
    r.take_over(other.path());
    // an upload that was under way finds out before the catalog lists its files
    let e = b.upload_ahead(&[]).unwrap_err().to_string();
    assert!(e.contains("another writer took the store over"), "{e}");
    let src = Source::open(src.path()).unwrap();
    assert!(pgai_mon::import::import(&mut core, &src, Some(&b)).is_err());
    let days = |c: &Catalog| c.files_of("samples").map(|f| f.min_ts).min().unwrap();
    assert_eq!(days(&core.shared.catalog.lock().unwrap()), cut);
    b.close();
    assert_eq!(days(&r.catalog(dir.path())), cut);
}

#[test]
fn a_new_series_of_a_month_is_found_before_the_compaction() {
    // the store has the month's series file; the history has a series that file lacks
    let (t0, cut, t1) = closed_join();
    let (dir, src) = (tmp(), tmp());
    load(dir.path(), export(cut, t1, "primary", ""), &[]);
    let mut core = StoreCore::open(dir.path(), &StoreCfg::default()).unwrap();
    core.compactor().unwrap().run_once(now_ms(), true).unwrap();
    let months = |c: &StoreCore| c.shared.catalog.lock().unwrap().files_of("series_month").count();
    assert!(months(&core) > 0);
    // only of the shared day: its month always has a file
    let gone = export(cut - DAY_MS / 4, cut, "primary", ",\"gone\":\"yes\"");
    load(src.path(), gone, &[]);
    pgai_mon::import::add(&mut core, &Source::open(src.path()).unwrap(), None).unwrap();
    // readers use a month's file only for a window that covers the whole month
    let (w0, w1) = (t0 - 32 * DAY_MS, t1 + 32 * DAY_MS);
    let q =
        format!("SELECT count(DISTINCT series_id) FROM pgai_samples('m_gauge', [['gone', '=', 'yes']], {w0}, {w1})");
    let find = || rows(dir.path(), &q);
    assert_eq!(find(), ["[3]"]);
    core.compactor().unwrap().run_once(now_ms(), true).unwrap();
    assert!(months(&core) > 0);
    assert_eq!(find(), ["[3]"]);
}

#[test]
fn two_processes_never_share_a_directory() {
    let (t0, cut, t1) = closed_join();
    let (dir, src) = (tmp(), tmp());
    load(dir.path(), export(cut, t1, "primary", ""), &[]);
    history(src.path(), t0, cut);
    let s = Source::open(src.path()).unwrap();
    let held = pgai_mon::store::lock_dir(dir.path()).unwrap();
    let e = import_into(dir.path(), &StoreCfg::default(), &s, None, false)
        .unwrap_err()
        .to_string();
    assert!(e.contains("another pgai-mon is using"), "{e}");
    drop(held);
    assert!(answers(dir.path(), cut, t1) == reference(cut, t1));
}

#[test]
fn an_import_past_the_retention_is_refused() {
    let (t0, cut, t1) = closed_join();
    let (dir, src) = (tmp(), tmp());
    load(dir.path(), export(cut, t1, "primary", ""), &[]);
    history(src.path(), t0, cut);
    let s = Source::open(src.path()).unwrap();
    let short = StoreCfg {
        retention_days: 5,
        ..Default::default()
    };
    for dry in [true, false] {
        let e = import_into(dir.path(), &short, &s, None, dry).unwrap_err().to_string();
        assert!(e.contains("the store keeps 5 days"), "{e}");
    }
    assert!(answers(dir.path(), cut, t1) == reference(cut, t1));
}

#[test]
fn labels_that_merge_two_series_are_refused() {
    let d = tmp();
    let mut core = StoreCore::open(d.path(), &StoreCfg::default()).unwrap();
    let data = export(midnight() - DAY_MS, midnight() - DAY_MS + 2 * STEP, "h", "");
    let l = [("i".to_string(), String::new())];
    let e = load_vm_export_as(&mut core, &mut std::io::Cursor::new(data), 1_000, false, &l);
    assert!(e.err().unwrap().to_string().contains("two different series"));
}

#[test]
fn a_source_with_unflushed_or_missing_data_is_refused() {
    let (t0, cut, _) = closed_join();
    let src = tmp();
    history(src.path(), t0, cut);
    let refused = |dir: &Path| Source::open(dir).err().unwrap().to_string();
    let mut core = StoreCore::open(src.path(), &StoreCfg::default()).unwrap();
    core.append(text(1, cut - 1)).unwrap();
    drop(core);
    let e = refused(src.path());
    assert!(e.contains("not in its files yet"), "{e}");
    // what the message says to do
    let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_pgai-mon"));
    assert!(c
        .args(["compact", "--store"])
        .arg(src.path())
        .status()
        .unwrap()
        .success());
    Source::open(src.path()).unwrap();
    // a link instead of the file, then a damaged file, then no store
    let c = Catalog::load_or_new(src.path(), "").unwrap();
    let path = src.path().join(&c.files_of("samples").next().unwrap().path);
    let moved = src.path().join("moved");
    std::fs::rename(&path, &moved).unwrap();
    std::os::unix::fs::symlink(&moved, &path).unwrap();
    assert!(refused(src.path()).contains("the catalog says"));
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, b"x").unwrap();
    assert!(refused(src.path()).contains("a file of 1 bytes"));
    assert!(refused(tmp().path()).contains("not a store"));
}

#[test]
fn set_label_arguments() {
    assert_eq!(parse_label("a=b=c"), Ok(("a".into(), "b=c".into())));
    assert_eq!(parse_label("a="), Ok(("a".into(), String::new())));
    assert!(parse_label("a").is_err() && parse_label("=b").is_err() && parse_label("__name__=x").is_err());
}
