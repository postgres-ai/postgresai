//! The image build copies only what mon/Dockerfile names: every file the crate includes at
//! compile time from outside src/ must be copied there and let through by the ignore file.
use std::path::Path;

fn includes(dir: &Path, out: &mut Vec<String>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            includes(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            for part in std::fs::read_to_string(&p).unwrap().split("include_str!(\"").skip(1) {
                let rel = part.split('"').next().unwrap();
                if let Some(outside) = rel.strip_prefix("../") {
                    out.push(outside.to_string());
                }
            }
        }
    }
}

#[test]
fn the_image_build_copies_every_included_file() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = vec![];
    includes(&root.join("src"), &mut files);
    assert!(!files.is_empty());
    let docker = std::fs::read_to_string(root.join("Dockerfile")).unwrap();
    let ignore = std::fs::read_to_string(root.join("Dockerfile.dockerignore")).unwrap();
    for f in files {
        let dir = f.split('/').next().unwrap();
        let covered = |text: &str, prefix: &str| {
            text.lines().any(|l| {
                l.starts_with(prefix)
                    && (l.contains(&format!("mon/{f}"))
                        || l.trim_end().ends_with(&format!("mon/{dir}"))
                        || l.contains(&format!("mon/{dir} ")))
            })
        };
        assert!(covered(&docker, "COPY "), "mon/Dockerfile does not copy mon/{f}");
        assert!(covered(&ignore, "!"), "mon/Dockerfile.dockerignore excludes mon/{f}");
    }
}

/// The image config scrapes the host-metrics files where compose mounts them, which is also
/// where the CLI's scrape files look for their password files.
#[test]
fn the_image_config_scrapes_the_mounted_host_metrics() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let yml = std::fs::read_to_string(root.join("docker/pgai-mon.yml")).unwrap();
    let cfg: pgai_mon::config::Config = serde_yaml::from_str(&yml).unwrap();
    assert_eq!(cfg.scrape.files, ["/etc/pgai/host-metrics/*.yml"]);
    let compose = std::fs::read_to_string(root.join("../docker-compose.yml")).unwrap();
    assert!(compose.contains("- ./host-metrics:/etc/pgai/host-metrics:ro"));
    let cli = std::fs::read_to_string(root.join("../cli/lib/clickhouse.ts")).unwrap();
    assert!(cli.contains("passwordFile: `/etc/pgai/host-metrics/"));
}

/// The S3 chunk cache survives container recreation (#1397): the image config puts it where
/// compose mounts the pgai_mon_cache volume, the image creates that directory for its user (a
/// fresh named volume takes its owner), and config-init hands the volume to pgai-mon's user.
#[test]
fn the_s3_cache_is_on_its_own_volume() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let yml = std::fs::read_to_string(root.join("docker/pgai-mon.yml")).unwrap();
    let cfg: pgai_mon::config::Config = serde_yaml::from_str(&yml).unwrap();
    assert_eq!(cfg.http.s3.cache_dir.as_deref(), Some(Path::new("/var/cache/pgai-mon")));
    let compose = std::fs::read_to_string(root.join("../docker-compose.yml")).unwrap();
    assert!(compose.contains("source: pgai_mon_cache\n        target: /var/cache/pgai-mon"));
    assert!(compose.contains("- pgai_mon_cache:/pgai_mon_cache"));
    assert!(compose.contains("- PGAI_MON_CACHE_DIR=/pgai_mon_cache"));
    let docker = std::fs::read_to_string(root.join("Dockerfile")).unwrap();
    assert!(docker.contains("install -d -o pgai -g pgai -m 0750 /var/lib/pgai-mon /var/cache/pgai-mon"));
}

/// The config baked into the image keeps the old stack's retention: 14 days of metrics, 30 days
/// of query texts.
#[test]
fn the_image_config_sets_the_retention() {
    let yml = Path::new(env!("CARGO_MANIFEST_DIR")).join("docker/pgai-mon.yml");
    let cfg: pgai_mon::config::Config = serde_yaml::from_str(&std::fs::read_to_string(yml).unwrap()).unwrap();
    assert_eq!((cfg.store.retention_days, cfg.store.texts_retention_days), (14, 30));
}

/// CI passes the tag as the `VERSION` build argument: the build stage must hand it to the
/// compiler, or every released binary reports the crate version.
#[test]
fn the_image_build_stamps_the_version() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let docker = std::fs::read_to_string(root.join("Dockerfile")).unwrap();
    let build_stage = docker.split("\nFROM ").nth(1).unwrap();
    assert!(build_stage.contains("ARG VERSION"), "the build stage declares VERSION");
    assert!(build_stage.contains("PGAI_MON_VERSION=\"$VERSION\" cargo build"));
    assert!(!pgai_mon::VERSION.is_empty());
}
