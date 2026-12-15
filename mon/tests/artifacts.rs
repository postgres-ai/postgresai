//! End-to-end tests for custom experiment artifacts: CLI upload-artifacts and authenticated
//! HTTP routes (`GET /artifacts`, `GET /artifacts/{*path}`) over both local and `file://` stores.
mod ingest_common;

use pgai_mon::artifacts::{Manifest, DEFAULT_SUBDIR, MANIFEST_SCHEMA};
use pgai_mon::auth::{Auth, AuthCfg};
use pgai_mon::config::HttpCfg;
use pgai_mon::objstore::{self, S3Cfg};
use pgai_mon::query::{self, AppState, Backend, Reader, EMBEDDED_VIEWS_SQL};
use pgai_mon::store::{Shared, StoreCore};
use std::path::Path;
use std::sync::Arc;

const TOKEN: &str = "artifacts-full-token-0123456789";
const READ_TOKEN: &str = "artifacts-read-token-0123456789";

fn test_auth() -> Auth {
    let env = [("PGAI_MON_TOKEN", TOKEN), ("PGAI_MON_READ_TOKEN", READ_TOKEN)];
    Auth::resolve(&AuthCfg::default(), &move |k| {
        env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    })
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_artifacts_auth_manifest_and_safety_on_local_store() {
    let store_dir = tempfile::tempdir().unwrap();
    let s = ingest_common::serve(store_dir.path(), test_auth(), |_, _| axum::Router::new()).await;
    let c = reqwest::Client::new();

    // Unauthenticated requests are rejected.
    assert_eq!(
        c.get(format!("{}/artifacts", s.base)).send().await.unwrap().status(),
        401
    );
    assert_eq!(
        c.get(format!("{}/artifacts/cpu.svg", s.base))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );

    // Absent manifest returns empty v1 manifest with read-only token.
    let r = c
        .get(format!("{}/artifacts", s.base))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let body = r.text().await.unwrap();
    assert_eq!(body, r#"{"schema":"postgres-ai/mon-artifacts/v1","files":[]}"#);

    // Upload artifacts via the CLI binary into the store.
    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("cpu.svg"), b"<svg><script>alert(1)</script></svg>").unwrap();
    std::fs::create_dir_all(src.path().join("sub")).unwrap();
    std::fs::write(src.path().join("sub/ash.tsv"), b"ts\twait\n1\tLWLock\n").unwrap();
    std::fs::write(src.path().join("meta.json"), b"{\"run\":1}").unwrap();

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_pgai-mon"))
        .args([
            "upload-artifacts",
            "--store",
            store_dir.path().to_str().unwrap(),
            "--dir",
            src.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "upload-artifacts failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cli_manifest: Manifest = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(cli_manifest.schema, MANIFEST_SCHEMA);
    assert_eq!(cli_manifest.files.len(), 3);

    // GET /artifacts returns the uploaded manifest.
    let r = c
        .get(format!("{}/artifacts", s.base))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let http_manifest: Manifest = serde_json::from_str(&r.text().await.unwrap()).unwrap();
    assert_eq!(http_manifest, cli_manifest);

    // GET /artifacts/cpu.svg sets Content-Type and Content-Security-Policy: sandbox.
    let r = c
        .get(format!("{}/artifacts/cpu.svg", s.base))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["content-type"], "image/svg+xml");
    assert_eq!(r.headers()["content-security-policy"], "sandbox");
    assert_eq!(r.headers()["x-content-type-options"], "nosniff");
    assert_eq!(
        r.bytes().await.unwrap().as_ref(),
        b"<svg><script>alert(1)</script></svg>"
    );

    // Nested file.
    let r = c
        .get(format!("{}/artifacts/sub/ash.tsv", s.base))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["content-type"], "text/tab-separated-values");
    assert_eq!(r.headers()["content-security-policy"], "sandbox");
    assert_eq!(r.bytes().await.unwrap().as_ref(), b"ts\twait\n1\tLWLock\n");

    // Missing artifact -> 404.
    let r = c
        .get(format!("{}/artifacts/nope.svg", s.base))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 404);

    // Path traversal -> 400.
    for bad in ["..%2Fcatalog.json", "sub%2F..%2Fcatalog.json", "a%5Cb"] {
        let r = c
            .get(format!("{}/artifacts/{bad}", s.base))
            .bearer_auth(READ_TOKEN)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 400, "expected 400 for {bad}");
    }

    // Over the 10 MiB read cap -> 413.
    let art_dir = store_dir.path().join(DEFAULT_SUBDIR);
    std::fs::write(art_dir.join("huge.log"), vec![b'a'; 11 << 20]).unwrap();
    let r = c
        .get(format!("{}/artifacts/huge.log", s.base))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 413);
    let body: serde_json::Value = serde_json::from_str(&r.text().await.unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "result_too_large");

    // A hand-written manifest that lists a path outside the directory is refused whole.
    let m = r#"{"schema":"postgres-ai/mon-artifacts/v1","files":[
        {"path":"../x","bytes":1,"sha256":"","content_type":"text/plain","kind":"log"}]}"#;
    std::fs::write(art_dir.join("manifest.json"), m).unwrap();
    let r = c
        .get(format!("{}/artifacts", s.base))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 400);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_upload_and_http_serve_round_trip_over_file_url() {
    let store_dir = tempfile::tempdir().unwrap();
    // Initialize a minimal valid store (catalog.json) so Shared::open_read_only succeeds.
    {
        let core = StoreCore::open(store_dir.path(), &Default::default()).unwrap();
        core.shared.catalog.lock().unwrap().save(store_dir.path()).unwrap();
    }

    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("offcpu.svg"), b"<svg>flame</svg>").unwrap();
    std::fs::write(src.path().join("pgbench.log"), b"tps = 5000\n").unwrap();

    let store_url = format!("file://{}", store_dir.path().display());

    // Upload via CLI with file:// URL.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_pgai-mon"))
        .args([
            "upload-artifacts",
            "--store",
            &store_url,
            "--dir",
            src.path().to_str().unwrap(),
            "--subdir",
            DEFAULT_SUBDIR,
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "upload-artifacts failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Serve read-only over file:// URL (the same path `pgai-mon serve --store s3://...` uses).
    objstore::open(&store_url, &S3Cfg::default()).unwrap();
    let shared = Shared::open_read_only(Path::new(&store_url)).unwrap();
    let http = HttpCfg::default().resolve();
    let reader = Arc::new(Reader::new(shared.clone(), http.clone(), EMBEDDED_VIEWS_SQL.into(), vec![]).unwrap());
    let state = AppState::new(Backend::InProc(reader), http, shared);
    let slots = state.artifact_slots.clone();
    let app = query::app(state, axum::Router::new(), Arc::new(test_auth()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let c = reqwest::Client::new();
    let r = c
        .get(format!("{base}/artifacts"))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let m: Manifest = serde_json::from_str(&r.text().await.unwrap()).unwrap();
    assert_eq!(m.schema, MANIFEST_SCHEMA);
    assert_eq!(m.files.len(), 2);
    assert_eq!(m.files[0].path, "offcpu.svg");
    assert_eq!(m.files[0].kind, "flamegraph");
    assert_eq!(m.files[1].path, "pgbench.log");
    assert_eq!(m.files[1].kind, "log");

    let r = c
        .get(format!("{base}/artifacts/offcpu.svg"))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["content-type"], "image/svg+xml");
    assert_eq!(r.headers()["content-security-policy"], "sandbox");
    assert_eq!(r.bytes().await.unwrap().as_ref(), b"<svg>flame</svg>");

    // Every slot taken -> 429 `busy` on both routes; freed -> served again.
    let taken = slots.clone().acquire_many_owned(2).await.unwrap();
    for route in ["artifacts", "artifacts/offcpu.svg"] {
        let r = c
            .get(format!("{base}/{route}"))
            .bearer_auth(READ_TOKEN)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 429, "{route}");
        let body: serde_json::Value = serde_json::from_str(&r.text().await.unwrap()).unwrap();
        assert_eq!(body["error"]["type"], "busy");
    }
    drop(taken);
    let r = c
        .get(format!("{base}/artifacts/offcpu.svg"))
        .bearer_auth(READ_TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
}
