//! `import-store`: add the history in one store (built offline with `load` and `compact --all`)
//! to another, local or in a bucket. The caller owns the target as its one writer.
//!
//! Only data older than the target's oldest sample goes in, so nothing is imported twice. Files
//! of the day the two stores share go in as level 0: the normal compaction merges that day.
//! With a bucket the files are uploaded before any catalog lists them: an import that stops
//! before its commit leaves the store as it was, and can run again.
use crate::bucket::{self, Bucket};
use crate::catalog::{self, Catalog, FileEntry};
use crate::config::StoreCfg;
use crate::eval::rollup;
use crate::model::{day_of, day_str, now_ms};
use crate::store::{lock_dir, month_of, StoreCore, SERIES_MONTH};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// A file an import added: `I<level>-<id>.parquet`, until a compaction rewrites it.
pub fn is_imported(f: &FileEntry) -> bool {
    f.path.rsplit('/').next().is_some_and(|n| n.starts_with('I'))
}

/// The registry and the month files are built again by the target's compactor.
const IMPORTED: &[&str] = &["samples", "series", "query_texts", rollup::KIND];

#[derive(Debug, Default, serde::Serialize)]
pub struct ImportStats {
    pub samples: u64,
    pub files: usize,
    pub bytes: u64,
    pub first_day: String,
    pub last_day: String,
}

/// A store to import from: no writer may have it open.
pub struct Source {
    root: PathBuf,
    cat: Catalog,
}

impl Source {
    pub fn open(root: &Path) -> anyhow::Result<Self> {
        anyhow::ensure!(catalog::path(root).exists(), "{}: not a store", root.display());
        let cat = Catalog::load_or_new(root, "")?;
        let wal = root.join("wal");
        for s in crate::wal::list_segments(&wal)? {
            let unflushed = s as i64 > cat.flushed_through_seg
                && !crate::wal::read_segment(&crate::wal::seg_path(&wal, s))?.0.is_empty();
            anyhow::ensure!(
                !unflushed,
                "{}: has data that is not in its files yet: run `pgai-mon compact` on it first",
                root.display()
            );
        }
        for f in cat.files.iter().filter(|f| IMPORTED.contains(&f.kind.as_str())) {
            // (no symlinks: a hard link of one would point outside the target)
            let n = std::fs::symlink_metadata(root.join(&f.path))
                .ok()
                .filter(|m| m.is_file())
                .map_or(0, |m| m.len());
            anyhow::ensure!(
                catalog::plain_rel(&f.path) && n == f.bytes,
                "{}: {} is a file of {n} bytes, the catalog says {}",
                root.display(),
                f.path,
                f.bytes
            );
        }
        Ok(Self {
            root: root.to_path_buf(),
            cat,
        })
    }

    /// The files to add to `target`, each with the level it gets there.
    fn files_for(&self, target: &Catalog) -> anyhow::Result<Vec<(&FileEntry, u8)>> {
        anyhow::ensure!(
            target.samples_layout.is_empty() || self.cat.samples_layout == target.samples_layout,
            "samples layout {} cannot go into a store with layout {}",
            self.cat.samples_layout,
            target.samples_layout
        );
        let newest = self.cat.files_of("samples").map(|f| f.max_ts).max();
        let newest = newest.ok_or_else(|| anyhow::anyhow!("{}: no samples to import", self.root.display()))?;
        let oldest = target.files_of("samples").map(|f| f.min_ts).min();
        if let Some(o) = oldest {
            anyhow::ensure!(
                newest < o,
                "the store already has data from {o} ms ({}), and the import goes up to {newest} ms: \
                 import only samples before {o}",
                day_str(day_of(o))
            );
        }
        let shared_day = oldest.map_or(i64::MAX, day_of);
        Ok(self
            .cat
            .files
            .iter()
            .filter(|f| IMPORTED.contains(&f.kind.as_str()))
            // a rollup of part of a day, or of an older format: compaction builds it
            .filter(|f| f.kind != rollup::KIND || (f.day < shared_day && f.ver == rollup::VER))
            .map(|f| (f, if f.day < shared_day { f.level } else { 0 }))
            .collect())
    }

    /// Check that this store can go into `target`, and say what would be added.
    pub fn check(&self, target: &Catalog) -> anyhow::Result<ImportStats> {
        let files = self.files_for(target)?;
        let samples = || files.iter().filter(|(f, _)| f.kind == "samples").map(|(f, _)| f);
        Ok(ImportStats {
            samples: samples().map(|f| f.rows).sum(),
            files: files.len(),
            bytes: files.iter().map(|(f, _)| f.bytes).sum(),
            first_day: samples().map(|f| f.day).min().map_or(String::new(), day_str),
            last_day: samples().map(|f| f.day).max().map_or(String::new(), day_str),
        })
    }
}

/// Hard link, or copy when the two stores are on different filesystems (or owners).
fn place(src: &Path, dst: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(dst.parent().unwrap())?;
    if std::fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    let tmp = dst.with_extension("parquet.tmp");
    std::fs::copy(src, &tmp)?;
    std::fs::File::open(&tmp)?.sync_all()?;
    std::fs::rename(&tmp, dst)?;
    Ok(())
}

/// `add`, then one compaction pass: the registry, the month files, and the shared day once it is
/// closed.
pub fn import(core: &mut StoreCore, src: &Source, bucket: Option<&Arc<Bucket>>) -> anyhow::Result<ImportStats> {
    // the jobs below read the added files: no eviction in between
    let _jobs = bucket.map(|b| b.jobs.read().unwrap());
    let stats = add(core, src, bucket)?;
    // the import is in: what is left here, the collector's compactor does too
    if let Err(e) = core.compactor().and_then(|c| c.run_once(now_ms(), false)) {
        eprintln!("import-store: compaction after the import: {e:#}");
    }
    Ok(stats)
}

/// Add `src` to the store of `core` in one catalog save. With a bucket, upload and commit it.
pub fn add(core: &mut StoreCore, src: &Source, bucket: Option<&Arc<Bucket>>) -> anyhow::Result<ImportStats> {
    core.flush()?;
    let shared = core.shared.clone();
    if let Some(b) = bucket {
        // a fresh lease for the upload
        b.sync(&shared, None)?;
    }
    let stats = {
        let mut cat = shared.catalog.lock().unwrap();
        let stats = src.check(&cat)?;
        let mut added: Vec<FileEntry> = Vec::new();
        for (f, level) in src.files_for(&cat)?.into_iter().map(|(f, l)| (f.clone(), l)) {
            let id = cat.alloc_id();
            let path = format!("{}/date={}/I{level}-{id:08}.parquet", f.kind, day_str(f.day));
            place(&src.root.join(&f.path), &shared.root.join(&path))?;
            added.push(FileEntry {
                path,
                level,
                created_ms: now_ms(),
                registered: false,
                replaces: vec![],
                ..f
            });
        }
        if let Some(b) = bucket {
            b.upload_ahead(&added)?;
        }
        // a month's series file from before the import lacks its series, and readers prefer it to
        // the day files: retire it, compaction builds it again
        let months: Vec<i64> = added
            .iter()
            .filter(|f| f.kind == "series")
            .map(|f| month_of(f.day).0)
            .collect();
        let after = now_ms() + core.cfg.delete_grace_s as i64 * 1000;
        let (stale, files): (Vec<_>, Vec<_>) = std::mem::take(&mut cat.files)
            .into_iter()
            .partition(|f| f.kind == SERIES_MONTH && months.contains(&month_of(f.day).0));
        cat.pending_delete.extend(stale.into_iter().map(|f| (f.path, after)));
        cat.files = added;
        cat.files.extend(files);
        cat.data_epoch += 1;
        cat.save(&shared.root)?;
        shared.generation.store(cat.generation, Ordering::Release);
        stats
    };
    if let Some(b) = bucket {
        b.sync(&shared, None)?;
    }
    Ok(stats)
}

/// The catalogs `import` will be judged against, read without taking the store over: the
/// bucket's, and the local directory's (after a stop mid-import it may have more).
pub fn current_catalogs(root: &Path, bucket: Option<&Arc<Bucket>>) -> anyhow::Result<Vec<Catalog>> {
    let mut v = Vec::new();
    if let Some(b) = bucket {
        b.ensure_not_in_use()?;
        v.extend(b.remote_catalog()?);
    }
    if catalog::path(root).exists() {
        v.push(Catalog::load_or_new(root, "")?);
    }
    Ok(v)
}

/// `import-store`: the whole command. `Ok` with a dry run changes nothing in either store.
pub fn run(cfg: &crate::config::Config, from: &Path, dry_run: bool) -> anyhow::Result<ImportStats> {
    let src = Source::open(from)?;
    let bucket = if crate::objstore::is_remote(&cfg.store_dir) {
        let local = bucket::resolve_local_dir(cfg.work_dir.as_deref(), cfg.store.s3.local_dir.as_deref());
        let mut c = cfg.store.s3.clone();
        c.takeover = false;
        let b = Bucket::open(&cfg.store_dir.to_string_lossy(), &local, c, &cfg.http.s3)?;
        b.probe(std::time::Duration::from_secs(30))?;
        Some(b)
    } else {
        None
    };
    let root = bucket.as_ref().map_or(cfg.store_dir.clone(), |b| b.local.clone());
    import_into(&root, &cfg.store, &src, bucket.as_ref(), dry_run)
}

/// `run` with the bucket already open (tests pass an in-memory one).
pub fn import_into(
    root: &Path,
    cfg: &StoreCfg,
    src: &Source,
    bucket: Option<&Arc<Bucket>>,
    dry_run: bool,
) -> anyhow::Result<ImportStats> {
    let same = |a: &Path, b: &Path| a.canonicalize().ok().is_some_and(|a| b.canonicalize().ok() == Some(a));
    anyhow::ensure!(!same(&src.root, root), "a store cannot be imported into itself");
    std::fs::create_dir_all(root)?;
    let _lock = lock_dir(root)?;
    // before the takeover: a refused import leaves the store as it was
    let mut stats = src.check(&Catalog::default())?;
    for c in current_catalogs(root, bucket)? {
        stats = src.check(&c)?;
    }
    let kept_from = day_of(now_ms()) - cfg.retention_days as i64;
    let first = src.cat.files_of("samples").map(|f| f.day).min().unwrap_or(kept_from);
    anyhow::ensure!(
        cfg.retention_days == 0 || first >= kept_from,
        "the import starts on {}, and the store keeps {} days: import only samples from {} on",
        day_str(first),
        cfg.retention_days,
        day_str(kept_from)
    );
    if dry_run {
        return Ok(stats);
    }
    if let Some(b) = bucket {
        b.attach(crate::store::DEFAULT_LAYOUT)?;
    }
    // expiring data is the collector's job, under the retention it runs with
    let cfg = StoreCfg {
        retention_days: 0,
        texts_retention_days: 0,
        ..cfg.clone()
    };
    let mut core = StoreCore::open(root, &cfg)?;
    let res = import(&mut core, src, bucket);
    // also after an error: what is committed locally is uploaded, and the collector can start
    let released = bucket.map_or(Ok(()), |b| b.release(&core.shared));
    if let (Err(_), Err(e)) = (&res, &released) {
        eprintln!("import-store: the lease is not released: {e:#}");
    }
    res.and_then(|st| released.map(|()| st))
}
