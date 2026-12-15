//! Custom experiment artifacts: upload a local directory of files (flamegraphs, ASH dumps,
//! logs, JSON, TSV) to a store (`s3://`, `file://`, or a local directory) with a manifest, and
//! read them back safely for the HTTP API (`GET /artifacts`, `GET /artifacts/{*path}`).
use crate::catalog;
use crate::objstore::{self, S3Cfg};
use object_store::{ObjectStoreExt, PutPayload};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

pub const MANIFEST_SCHEMA: &str = "postgres-ai/mon-artifacts/v1";
pub const DEFAULT_SUBDIR: &str = "artifacts";
/// Default per-artifact read cap (10 MiB).
pub const DEFAULT_MAX_BYTES: u64 = 10 << 20;
/// Cap on manifest.json size (4 MiB).
pub const MAX_MANIFEST_BYTES: u64 = 4 << 20;
/// Multipart upload threshold for large artifacts (8 MiB).
const PART_BYTES: usize = 8 << 20;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub content_type: String,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Manifest {
    pub schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uploaded_at: Option<String>,
    pub files: Vec<ArtifactFile>,
}

impl Manifest {
    pub fn empty() -> Self {
        Self {
            schema: MANIFEST_SCHEMA.to_string(),
            uploaded_at: None,
            files: Vec::new(),
        }
    }
}

#[derive(Debug)]
pub enum ArtifactError {
    InvalidPath(String),
    NotFound(String),
    TooLarge { path: String, max_bytes: u64 },
    Other(anyhow::Error),
}

impl fmt::Display for ArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(m) => write!(f, "invalid artifact path: {m}"),
            Self::NotFound(p) => write!(f, "artifact not found: {p}"),
            Self::TooLarge { path, max_bytes } => {
                write!(f, "artifact {path:?} exceeds the {max_bytes}-byte limit")
            }
            Self::Other(e) => write!(f, "{e:#}"),
        }
    }
}

impl std::error::Error for ArtifactError {}

/// Infer MIME content type from a relative artifact path.
pub fn infer_content_type(rel_path: &str) -> &'static str {
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("svg") => "image/svg+xml",
        Some("json" | "jsonl" | "ndjson") => "application/json",
        Some("tsv") => "text/tab-separated-values",
        Some("log" | "txt" | "out" | "err" | "md" | "csv" | "sql" | "yaml" | "yml" | "conf" | "cfg" | "folded") => {
            "text/plain"
        }
        _ => "application/octet-stream",
    }
}

/// Infer semantic artifact kind from a relative artifact path.
pub fn infer_kind(rel_path: &str) -> &'static str {
    let lower = rel_path.to_ascii_lowercase();
    let ext = Path::new(&lower).extension().and_then(|e| e.to_str()).unwrap_or("");
    let file_name = Path::new(&lower).file_name().and_then(|n| n.to_str()).unwrap_or("");

    if file_name.contains("flamegraph") {
        return "flamegraph";
    }
    let has_ash_token = lower
        .split('/')
        .any(|seg| seg == "ash" || seg.split(['_', '-', '.']).any(|tok| tok == "ash"));
    if has_ash_token {
        return "ash";
    }
    match ext {
        "svg" => "flamegraph",
        "log" | "txt" | "out" | "err" => "log",
        "json" | "jsonl" | "ndjson" => "json",
        "tsv" => "tsv",
        _ => "other",
    }
}

/// Stream-hash and upload one local file from a single open file descriptor so the SHA-256
/// digest and uploaded bytes always come from the exact same byte stream (no TOCTOU).
fn upload_one_file(
    remote: Option<&std::sync::Arc<objstore::Remote>>,
    store_path: &Path,
    dest_rel: &str,
    local: &Path,
) -> anyhow::Result<(u64, String)> {
    let mut f = std::fs::File::open(local)?;
    let meta = f.metadata()?;
    anyhow::ensure!(meta.is_file(), "{} is not a regular file", local.display());

    // Read up to PART_BYTES + 1 bytes first: files within one part stay in a single buffer,
    // larger files stream through multipart upload / atomic temp file in PART_BYTES chunks.
    let mut first = Vec::with_capacity(meta.len().min(PART_BYTES as u64) as usize);
    let mut chunk_buf = vec![0u8; 64 << 10];
    while first.len() <= PART_BYTES {
        let want = (PART_BYTES + 1 - first.len()).min(chunk_buf.len());
        let n = f.read(&mut chunk_buf[..want])?;
        if n == 0 {
            break;
        }
        first.extend_from_slice(&chunk_buf[..n]);
    }

    if (first.len() as u64) <= PART_BYTES as u64 {
        let size = first.len() as u64;
        let sha256 = hex_lower(ring::digest::digest(&ring::digest::SHA256, &first).as_ref());
        if let Some(r) = remote {
            let store = r.object_store();
            let key = r.key_of(dest_rel);
            r.run(move |_| async move {
                store.put(&key, PutPayload::from(first)).await?;
                Ok(())
            })?;
            r.stats.puts.fetch_add(1, Ordering::Relaxed);
            r.stats.put_bytes.fetch_add(size, Ordering::Relaxed);
        } else {
            write_local_atomic(&store_path.join(dest_rel), &first)?;
        }
        return Ok((size, sha256));
    }

    // Large file (> PART_BYTES): stream-hash while writing each chunk once.
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    if let Some(r) = remote {
        let store = r.object_store();
        let key = r.key_of(dest_rel);
        let k = key.clone();
        let st2 = store.clone();
        let up = r.run(move |_| async move { Ok(st2.put_multipart(&k).await?) })?;
        let mut w = Some(object_store::WriteMultipart::new_with_chunk_size(up, PART_BYTES));
        let mut sent = 0u64;
        let res = (|| -> anyhow::Result<u64> {
            let mut send_chunk = |data: &[u8]| -> anyhow::Result<()> {
                ctx.update(data);
                let mut wm = w.take().unwrap();
                let chunk = bytes::Bytes::copy_from_slice(data);
                wm = r.run(move |_| async move {
                    wm.wait_for_capacity(1).await?;
                    wm.put(chunk);
                    Ok(wm)
                })?;
                w = Some(wm);
                sent += data.len() as u64;
                r.stats.puts.fetch_add(1, Ordering::Relaxed);
                Ok(())
            };
            send_chunk(&first)?;
            let mut buf = vec![0u8; PART_BYTES];
            loop {
                let mut got = 0;
                while got < PART_BYTES {
                    let n = f.read(&mut buf[got..])?;
                    if n == 0 {
                        break;
                    }
                    got += n;
                }
                if got == 0 {
                    break;
                }
                send_chunk(&buf[..got])?;
                if got < PART_BYTES {
                    break;
                }
            }
            let wm = w.take().unwrap();
            r.run(move |_| async move {
                wm.finish().await?;
                Ok(())
            })?;
            Ok(sent)
        })();
        match res {
            Ok(size) => {
                r.stats.puts.fetch_add(2, Ordering::Relaxed);
                r.stats.put_bytes.fetch_add(size, Ordering::Relaxed);
                Ok((size, hex_lower(ctx.finish().as_ref())))
            }
            Err(e) => {
                if let Some(wm) = w.take() {
                    let _ = r.run(move |_| async move {
                        let _ = wm.abort().await;
                        Ok(())
                    });
                }
                r.stats.errors.fetch_add(1, Ordering::Relaxed);
                Err(e)
            }
        }
    } else {
        use std::io::Write;
        let dst = store_path.join(dest_rel);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = dst.with_extension(format!("tmp.{}", std::process::id()));
        let res = (|| -> anyhow::Result<u64> {
            let mut out = std::fs::File::create(&tmp)?;
            ctx.update(&first);
            out.write_all(&first)?;
            let mut sent = first.len() as u64;
            let mut buf = vec![0u8; 64 << 10];
            loop {
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                ctx.update(&buf[..n]);
                out.write_all(&buf[..n])?;
                sent += n as u64;
            }
            out.sync_all()?;
            Ok(sent)
        })();
        match res {
            Ok(size) => {
                std::fs::rename(&tmp, &dst)?;
                Ok((size, hex_lower(ctx.finish().as_ref())))
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                Err(e)
            }
        }
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn now_rfc3339() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let day = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = crate::store::chrono_free::civil_from_days(day);
    let h = rem / 3600;
    let min = (rem % 3600) / 60;
    let s = rem % 60;
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{min:02}:{s:02}Z")
}

/// Recursively collect the regular files under `cur` as `(rel_path, abs_path)`. Everything else
/// (symlinks, names starting with `.`, names the read side would refuse, a top-level
/// `manifest.json`) is skipped with one line on stderr.
fn collect_files(cur: &Path, prefix: &str, out: &mut Vec<(String, PathBuf)>) -> anyhow::Result<()> {
    for entry in std::fs::read_dir(cur)? {
        let entry = entry?;
        let path = entry.path();
        let ft = std::fs::symlink_metadata(&path)?.file_type();
        let name = entry.file_name();
        let rel = format!("{prefix}{}", name.to_string_lossy());
        let skip = if ft.is_symlink() {
            Some("a symlink")
        } else if name.as_encoded_bytes().starts_with(b".") {
            Some("its name starts with \".\"")
        } else if name.to_str().is_none() || !catalog::plain_rel(&rel) || rel.chars().any(char::is_control) {
            Some("its name has \\, :, ', a control character or invalid UTF-8")
        } else if rel == "manifest.json" {
            Some("the upload writes its own")
        } else if !ft.is_dir() && !ft.is_file() {
            Some("not a regular file")
        } else {
            None
        };
        if let Some(why) = skip {
            eprintln!("upload-artifacts: skipped {rel:?}: {why}");
        } else if ft.is_dir() {
            collect_files(&path, &format!("{rel}/"), out)?;
        } else {
            out.push((rel, path));
        }
    }
    Ok(())
}

fn write_local_atomic(dst: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dst.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::File::open(&tmp)?.sync_all()?;
    std::fs::rename(&tmp, dst)?;
    if let Some(parent) = dst.parent() {
        if let Ok(d) = std::fs::File::open(parent) {
            let _ = d.sync_all();
        }
    }
    Ok(())
}

/// Upload regular non-symlink files from `dir` to `<store_url>/<subdir>/...`, then atomically
/// write `<store_url>/<subdir>/manifest.json`.
///
/// Supports `s3://bucket/prefix`, `file:///abs/dir`, and plain local store directories.
pub fn upload_dir(store_url: &str, dir: &Path, subdir: &str) -> anyhow::Result<Manifest> {
    let subdir = subdir.trim_matches('/');
    anyhow::ensure!(
        catalog::plain_rel(subdir),
        "subdir {subdir:?} is not a plain relative path"
    );
    let dir_meta =
        std::fs::metadata(dir).map_err(|e| anyhow::anyhow!("cannot read artifacts dir {}: {e}", dir.display()))?;
    anyhow::ensure!(dir_meta.is_dir(), "{} is not a directory", dir.display());

    let mut found = Vec::new();
    collect_files(dir, "", &mut found)?;
    found.sort_by(|a, b| a.0.cmp(&b.0));

    let store_path = Path::new(store_url);
    let remote = if objstore::is_remote(store_path) {
        Some(objstore::open(store_url, &S3Cfg::default())?)
    } else {
        None
    };

    let mut files = Vec::with_capacity(found.len());
    for (rel, abs) in &found {
        let content_type = infer_content_type(rel).to_string();
        let kind = infer_kind(rel).to_string();
        let dest_rel = format!("{subdir}/{rel}");
        let (bytes, sha256) = upload_one_file(remote.as_ref(), store_path, &dest_rel, abs)?;
        files.push(ArtifactFile {
            path: rel.clone(),
            bytes,
            sha256,
            content_type,
            kind,
        });
    }

    let manifest = Manifest {
        schema: MANIFEST_SCHEMA.to_string(),
        uploaded_at: Some(now_rfc3339()),
        files,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    anyhow::ensure!(
        (manifest_bytes.len() as u64) <= MAX_MANIFEST_BYTES,
        "manifest.json is {} bytes, over the {MAX_MANIFEST_BYTES}-byte limit",
        manifest_bytes.len()
    );
    let manifest_rel = format!("{subdir}/manifest.json");
    if let Some(r) = &remote {
        let store = r.object_store();
        let key = r.key_of(&manifest_rel);
        let n = manifest_bytes.len() as u64;
        r.run(move |_| async move {
            store.put(&key, PutPayload::from(manifest_bytes)).await?;
            Ok(())
        })?;
        r.stats.puts.fetch_add(1, Ordering::Relaxed);
        r.stats.put_bytes.fetch_add(n, Ordering::Relaxed);
    } else {
        write_local_atomic(&store_path.join(&manifest_rel), &manifest_bytes)?;
    }

    Ok(manifest)
}

fn is_not_found(err: &anyhow::Error) -> bool {
    if let Some(io) = err.downcast_ref::<std::io::Error>() {
        if io.kind() == std::io::ErrorKind::NotFound {
            return true;
        }
    }
    if let Some(os) = err.downcast_ref::<object_store::Error>() {
        if matches!(os, object_store::Error::NotFound { .. }) {
            return true;
        }
    }
    false
}

fn is_too_large(err: &anyhow::Error) -> bool {
    let msg = err.to_string();
    msg.contains("over the ") && msg.contains("-byte limit")
}

/// Read `<store_root>/artifacts/manifest.json` via `objstore`. Returns an empty manifest
/// (`{"schema":"postgres-ai/mon-artifacts/v1","files":[]}`) if the file is absent.
pub fn read_manifest(store_root: &Path) -> Result<Manifest, ArtifactError> {
    read_manifest_in(store_root, DEFAULT_SUBDIR)
}

/// Read `<store_root>/<subdir>/manifest.json` via `objstore`.
pub fn read_manifest_in(store_root: &Path, subdir: &str) -> Result<Manifest, ArtifactError> {
    let subdir = subdir.trim_matches('/');
    if !catalog::plain_rel(subdir) {
        return Err(ArtifactError::InvalidPath(format!(
            "subdir {subdir:?} is not a plain relative path"
        )));
    }
    let bytes = match read_store_file(&store_root.join(subdir), "manifest.json", MAX_MANIFEST_BYTES) {
        Ok(b) => b,
        Err(ArtifactError::NotFound(_)) => return Ok(Manifest::empty()),
        Err(e) => return Err(e),
    };
    let m: Manifest = serde_json::from_slice(&bytes).map_err(|e| ArtifactError::Other(e.into()))?;
    if let Some(bad) = m.files.iter().find(|f| !catalog::plain_rel(&f.path)) {
        return Err(ArtifactError::InvalidPath(format!(
            "manifest contains unsafe path {:?}",
            bad.path
        )));
    }
    Ok(m)
}

/// Read `<store_root>/artifacts/<rel_path>` via `objstore` with strict `catalog::plain_rel()`
/// validation and a `max_bytes` cap. Returns `(bytes, content_type)`.
pub fn read_artifact(
    store_root: &Path,
    rel_path: &str,
    max_bytes: u64,
) -> Result<(Vec<u8>, &'static str), ArtifactError> {
    read_artifact_in(store_root, DEFAULT_SUBDIR, rel_path, max_bytes)
}

/// Read `<store_root>/<subdir>/<rel_path>` via `objstore`.
pub fn read_artifact_in(
    store_root: &Path,
    subdir: &str,
    rel_path: &str,
    max_bytes: u64,
) -> Result<(Vec<u8>, &'static str), ArtifactError> {
    let subdir = subdir.trim_matches('/');
    if !catalog::plain_rel(subdir) {
        return Err(ArtifactError::InvalidPath(format!(
            "subdir {subdir:?} is not a plain relative path"
        )));
    }
    if !catalog::plain_rel(rel_path) {
        return Err(ArtifactError::InvalidPath(format!(
            "{rel_path:?} is not a plain relative path"
        )));
    }
    let bytes = read_store_file(&store_root.join(subdir), rel_path, max_bytes)?;
    Ok((bytes, infer_content_type(rel_path)))
}

/// The file on this host behind a local or `file://` store path (None: an `s3://` path).
fn on_disk(p: &Path) -> Option<PathBuf> {
    if !objstore::is_remote(p) {
        return Some(p.to_path_buf());
    }
    if !p.to_str()?.starts_with("file://") {
        return None;
    }
    let (_, key) = objstore::lookup(p)?;
    Some(Path::new("/").join(key.as_ref()))
}

/// Read `<root_dir>/<rel_path>`, at most `max_bytes`. On a local or `file://` store a symlink,
/// or a path that leaves `root_dir` through one, is refused. On a bucket the read skips the
/// writer's local overlay: artifacts are uploaded to the bucket directly, so an `artifacts/`
/// directory left from the box's local store would hide them.
fn read_store_file(root_dir: &Path, rel_path: &str, max_bytes: u64) -> Result<Vec<u8>, ArtifactError> {
    let io_err = |e: std::io::Error| match e.kind() {
        std::io::ErrorKind::NotFound => ArtifactError::NotFound(rel_path.to_string()),
        _ => ArtifactError::Other(e.into()),
    };
    let path = root_dir.join(rel_path);
    if let (Some(root), Some(file)) = (on_disk(root_dir), on_disk(&path)) {
        let meta = std::fs::symlink_metadata(&file).map_err(io_err)?;
        if meta.file_type().is_symlink() {
            return Err(ArtifactError::InvalidPath(format!("{rel_path:?} is a symlink")));
        }
        if !meta.file_type().is_file() {
            return Err(ArtifactError::NotFound(rel_path.to_string()));
        }
        let canon_root = std::fs::canonicalize(&root).map_err(io_err)?;
        let canon_file = std::fs::canonicalize(&file).map_err(io_err)?;
        if !canon_file.starts_with(&canon_root) {
            return Err(ArtifactError::InvalidPath(format!(
                "{rel_path:?} resolves outside the artifacts directory"
            )));
        }
    }
    let read = if objstore::is_remote(&path) {
        objstore::read_object_capped(&path, max_bytes)
    } else {
        objstore::read_capped(&path, max_bytes)
    };
    read.map_err(|e| {
        if is_not_found(&e) {
            ArtifactError::NotFound(rel_path.to_string())
        } else if is_too_large(&e) {
            ArtifactError::TooLarge {
                path: rel_path.to_string(),
                max_bytes,
            }
        } else {
            ArtifactError::Other(e)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_type_and_kind_inference() {
        assert_eq!(infer_content_type("cpu.svg"), "image/svg+xml");
        assert_eq!(infer_kind("cpu.svg"), "flamegraph");

        assert_eq!(infer_content_type("sub/flamegraph.txt"), "text/plain");
        assert_eq!(infer_kind("sub/flamegraph.txt"), "flamegraph");

        assert_eq!(infer_content_type("ash.tsv"), "text/tab-separated-values");
        assert_eq!(infer_kind("ash.tsv"), "ash");

        assert_eq!(infer_content_type("ash/samples.json"), "application/json");
        assert_eq!(infer_kind("ash/samples.json"), "ash");

        assert_eq!(infer_content_type("pg_ash_top.tsv"), "text/tab-separated-values");
        assert_eq!(infer_kind("pg_ash_top.tsv"), "ash");

        // an ASH chart is not a flamegraph, unless its name says so
        assert_eq!(infer_kind("ash.svg"), "ash");
        assert_eq!(infer_kind("ash_flamegraph.svg"), "flamegraph");

        // "crash" and "hash" must not be misclassified as "ash"
        assert_eq!(infer_content_type("crash.log"), "text/plain");
        assert_eq!(infer_kind("crash.log"), "log");

        assert_eq!(infer_content_type("hash.json"), "application/json");
        assert_eq!(infer_kind("hash.json"), "json");

        assert_eq!(infer_content_type("metrics.tsv"), "text/tab-separated-values");
        assert_eq!(infer_kind("metrics.tsv"), "tsv");

        assert_eq!(infer_content_type("raw.bin"), "application/octet-stream");
        assert_eq!(infer_kind("raw.bin"), "other");
    }

    #[test]
    fn empty_manifest_serializes_without_uploaded_at() {
        let s = serde_json::to_string(&Manifest::empty()).unwrap();
        assert_eq!(s, r#"{"schema":"postgres-ai/mon-artifacts/v1","files":[]}"#);
    }

    #[test]
    fn file_url_round_trip_and_symlink_skip() {
        let src = tempfile::tempdir().unwrap();
        let store_dir = tempfile::tempdir().unwrap();

        std::fs::write(src.path().join("cpu.svg"), b"<svg>ok</svg>").unwrap();
        std::fs::create_dir_all(src.path().join("nested")).unwrap();
        std::fs::write(src.path().join("nested/ash.tsv"), b"ts\tevent\n1\tCPU\n").unwrap();
        std::fs::write(src.path().join("summary.json"), b"{\"tps\":1234}").unwrap();
        std::fs::write(src.path().join("run.log"), b"done\n").unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(src.path().join("cpu.svg"), src.path().join("link.svg")).unwrap();
        }

        let store_url = format!("file://{}", store_dir.path().display());
        let manifest = upload_dir(&store_url, src.path(), DEFAULT_SUBDIR).unwrap();
        assert_eq!(manifest.schema, MANIFEST_SCHEMA);
        assert!(manifest.uploaded_at.is_some());
        let paths: Vec<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, vec!["cpu.svg", "nested/ash.tsv", "run.log", "summary.json"]);

        // Verify SHA-256 of cpu.svg matches ring::digest
        let expected_sha = hex_lower(ring::digest::digest(&ring::digest::SHA256, b"<svg>ok</svg>").as_ref());
        assert_eq!(manifest.files[0].sha256, expected_sha);
        assert_eq!(manifest.files[0].bytes, 13);
        assert_eq!(manifest.files[0].content_type, "image/svg+xml");
        assert_eq!(manifest.files[0].kind, "flamegraph");

        // Read back through objstore using file:// URL
        let store_root = Path::new(&store_url);
        let read_back = read_manifest(store_root).unwrap();
        assert_eq!(read_back, manifest);

        let (bytes, ct) = read_artifact(store_root, "cpu.svg", DEFAULT_MAX_BYTES).unwrap();
        assert_eq!(bytes, b"<svg>ok</svg>");
        assert_eq!(ct, "image/svg+xml");

        let (bytes, ct) = read_artifact(store_root, "nested/ash.tsv", DEFAULT_MAX_BYTES).unwrap();
        assert_eq!(bytes, b"ts\tevent\n1\tCPU\n");
        assert_eq!(ct, "text/tab-separated-values");

        // Size cap enforcement
        let err = read_artifact(store_root, "cpu.svg", 5).unwrap_err();
        assert!(matches!(err, ArtifactError::TooLarge { .. }), "{err}");

        // Missing file -> NotFound
        let err = read_artifact(store_root, "missing.svg", DEFAULT_MAX_BYTES).unwrap_err();
        assert!(matches!(err, ArtifactError::NotFound(_)), "{err}");

        // Path traversal -> InvalidPath
        for bad in ["../catalog.json", "/etc/passwd", "a/../b", "", "a\\b", "a:b"] {
            let err = read_artifact(store_root, bad, DEFAULT_MAX_BYTES).unwrap_err();
            assert!(matches!(err, ArtifactError::InvalidPath(_)), "{bad:?}: {err}");
        }
    }

    #[test]
    fn absent_manifest_returns_empty() {
        let store_dir = tempfile::tempdir().unwrap();
        let store_url = format!("file://{}", store_dir.path().display());
        objstore::open(&store_url, &S3Cfg::default()).unwrap();

        let m = read_manifest(Path::new(&store_url)).unwrap();
        assert_eq!(m, Manifest::empty());

        let m_local = read_manifest(store_dir.path()).unwrap();
        assert_eq!(m_local, Manifest::empty());
    }

    /// Plain directory and `file://` forms of a fresh store directory.
    fn both_roots(dir: &Path) -> [String; 2] {
        let url = format!("file://{}", dir.display());
        objstore::open(&url, &S3Cfg::default()).unwrap();
        [dir.display().to_string(), url]
    }

    #[test]
    fn symlinks_in_a_store_are_refused() {
        let store_dir = tempfile::tempdir().unwrap();
        let outside_dir = tempfile::tempdir().unwrap();
        let secret = outside_dir.path().join("secret.txt");
        std::fs::write(&secret, b"nope").unwrap();
        std::fs::write(outside_dir.path().join("m.json"), r#"{"schema":"x","files":[]}"#).unwrap();

        let art_dir = store_dir.path().join(DEFAULT_SUBDIR);
        std::fs::create_dir_all(&art_dir).unwrap();
        std::os::unix::fs::symlink(outside_dir.path(), art_dir.join("escape")).unwrap();
        std::os::unix::fs::symlink(&secret, art_dir.join("link.txt")).unwrap();
        std::os::unix::fs::symlink(outside_dir.path().join("m.json"), art_dir.join("manifest.json")).unwrap();

        for root in both_roots(store_dir.path()) {
            for rel in ["escape/secret.txt", "link.txt"] {
                let err = read_artifact(Path::new(&root), rel, DEFAULT_MAX_BYTES).unwrap_err();
                assert!(matches!(err, ArtifactError::InvalidPath(_)), "{root} {rel}: {err}");
            }
            let err = read_manifest(Path::new(&root)).unwrap_err();
            assert!(matches!(err, ArtifactError::InvalidPath(_)), "{root}: {err}");
        }
    }

    #[test]
    fn a_file_over_two_parts_uploads_byte_for_byte() {
        let src = tempfile::tempdir().unwrap();
        // no period that divides the part size: a repeated, lost or swapped part shows
        let data: Vec<u8> = (0..2 * PART_BYTES as u32 + 3)
            .map(|i| (i % 251) as u8 ^ (i >> 16) as u8)
            .collect();
        std::fs::write(src.path().join("big.bin"), &data).unwrap();
        let sha = hex_lower(ring::digest::digest(&ring::digest::SHA256, &data).as_ref());
        for remote in [false, true] {
            let store_dir = tempfile::tempdir().unwrap();
            let root = both_roots(store_dir.path())[remote as usize].clone();
            let m = upload_dir(&root, src.path(), DEFAULT_SUBDIR).unwrap();
            assert_eq!(m.files[0].bytes, data.len() as u64, "{root}");
            assert_eq!(m.files[0].sha256, sha, "{root}");
            let (got, _) = read_artifact(Path::new(&root), "big.bin", data.len() as u64).unwrap();
            assert!(got == data, "{root}: the stored bytes differ");
        }
    }

    #[test]
    fn unsafe_and_hidden_names_are_skipped_not_fatal() {
        use std::os::unix::ffi::OsStrExt;
        let src = tempfile::tempdir().unwrap();
        let p = src.path();
        std::fs::create_dir_all(p.join(".git")).unwrap();
        std::fs::create_dir_all(p.join("sub")).unwrap();
        for name in [
            ".env",
            ".git/config",
            "sub/.pgpass",
            "pgbench-12:00.log",
            "it's.log",
            "a\\b.log",
            "tab\there.log",
            "manifest.json",
            "ok?.log",
            "ok#1.log",
            "sub/manifest.json",
        ] {
            std::fs::write(p.join(name), b"x").unwrap();
        }
        std::fs::write(p.join(std::ffi::OsStr::from_bytes(b"bad\xff.log")), b"x").unwrap();
        let store_dir = tempfile::tempdir().unwrap();
        for root in both_roots(store_dir.path()) {
            let m = upload_dir(&root, p, DEFAULT_SUBDIR).unwrap();
            let paths: Vec<&str> = m.files.iter().map(|f| f.path.as_str()).collect();
            assert_eq!(paths, ["ok#1.log", "ok?.log", "sub/manifest.json"]);
            for rel in paths {
                read_artifact(Path::new(&root), rel, DEFAULT_MAX_BYTES).unwrap();
            }
        }
    }

    /// A box that moved from a local store to a bucket keeps the old store's `artifacts/` in the
    /// writer's local directory, which is the overlay of the bucket.
    #[test]
    fn a_bucket_read_ignores_the_local_overlay() {
        let (src, bucket, local) = (
            tempfile::tempdir().unwrap(),
            tempfile::tempdir().unwrap(),
            tempfile::tempdir().unwrap(),
        );
        std::fs::write(src.path().join("run.log"), b"old").unwrap();
        upload_dir(local.path().to_str().unwrap(), src.path(), DEFAULT_SUBDIR).unwrap();
        std::fs::write(src.path().join("run.log"), b"new").unwrap();
        let url = format!("file://{}", bucket.path().display());
        let m = upload_dir(&url, src.path(), DEFAULT_SUBDIR).unwrap();
        objstore::set_overlay(&url, Some(local.path().to_path_buf())).unwrap();

        let root = Path::new(&url);
        assert_eq!(read_manifest(root).unwrap(), m);
        assert_eq!(read_artifact(root, "run.log", DEFAULT_MAX_BYTES).unwrap().0, b"new");
    }
}
