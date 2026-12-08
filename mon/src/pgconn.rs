//! libpq-style connection handling for the collector: URL and key=value connection
//! strings, PG* environment defaults, the password file (.pgpass), and TLS through rustls
//! with libpq's sslmode semantics (disable, allow, prefer, require, verify-ca, verify-full),
//! sslrootcert (a PEM file, or `system` for the OS store), sslcert/sslkey client certificates.
//!
//! Differences from libpq, by design or not yet done: the default host is `localhost` (not a
//! Unix socket directory); `allow` behaves as `prefer`; service files, sslcrl,
//! sslpassword and GSS are not supported (their keys are ignored with a warning, once per host
//! and database); SCRAM runs without channel binding, so `channel_binding=require` is refused; a
//! root.crt in ~/.postgresql is used only for verify-ca/verify-full (libpq also makes
//! `require` verify against it when present; here `require` verifies only with an explicit
//! sslrootcert). verify-ca and verify-full without a root certificate use the CA bundle the
//! image ships for RDS and Supabase direct hosts (verify-full: plus the system store). A
//! connection that is not encrypted or does not verify the server certificate is logged once per
//! target.
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::WebPkiServerVerifier;
use rustls::crypto::CryptoProvider;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::{CertificateError, DigitallySignedStruct, RootCertStore, SignatureScheme};
use std::collections::BTreeMap;
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio_postgres::config::SslMode;
use tokio_postgres::tls::{ChannelBinding, MakeTlsConnect, TlsConnect, TlsStream};

/// Keys this module understands (libpq names). Others are ignored with a warning.
const KNOWN: &[&str] = &[
    "host",
    "hostaddr",
    "port",
    "dbname",
    "user",
    "password",
    "passfile",
    "connect_timeout",
    "options",
    "application_name",
    "fallback_application_name",
    "sslmode",
    "sslrootcert",
    "sslcert",
    "sslkey",
    "keepalives",
    "keepalives_idle",
    "target_session_attrs",
    "load_balance_hosts",
    "channel_binding",
];

/// Unsupported keys of `p` not reported before for its host and database: the warning comes
/// once, not at every connect.
/// Environment variable with the weakest sslmode a connection may use. A shared machine's
/// tenant template sets it to `require`: a missing sslmode then means `require`, anything
/// weaker is refused, and hosts of known providers are verified against their CA. Unset (a
/// dedicated box), nothing changes.
pub const MIN_SSLMODE_ENV: &str = "PGAI_MON_MIN_SSLMODE";

/// CA bundles the image ships for providers whose certificates are not in the system store:
/// verify-ca and verify-full use them when no sslrootcert or ~/.postgresql/root.crt is given.
const RDS_CA: &str = "/etc/ssl/certs/rds-global-bundle.pem";
const SUPABASE_CA: &str = "/etc/ssl/certs/supabase-prod-ca-2021.pem";

fn provider_ca(host: &str) -> Option<&'static str> {
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    if h.ends_with(".rds.amazonaws.com") {
        Some(RDS_CA)
    } else if h.ends_with(".supabase.co") && h.starts_with("db.") {
        // direct hosts (db.<ref>.supabase.co); poolers present a different certificate
        Some(SUPABASE_CA)
    } else {
        None
    }
}

/// Applies `MIN_SSLMODE_ENV`. Only `require` is understood as a minimum; any other value is a
/// configuration error, so a typo never silently weakens the check.
fn apply_min_sslmode(p: &mut ConnParams, min: Option<&str>) -> anyhow::Result<()> {
    match min.map(str::trim) {
        None | Some("") => return Ok(()),
        Some("require") => {}
        Some(m) => anyhow::bail!("{MIN_SSLMODE_ENV}={m}: only `require` is supported"),
    }
    match p.get("sslmode") {
        None => p.set("sslmode", "require"),
        Some("require" | "verify-ca" | "verify-full") => {}
        Some(m) => anyhow::bail!("sslmode={m} is not allowed here: use sslmode=require or stronger"),
    }
    if p.get("sslmode") == Some("require") && p.get("sslrootcert").is_none() {
        let hosts: Vec<&str> = p.get("host").unwrap_or("").split(',').collect();
        let cas: Vec<Option<&str>> = hosts.iter().map(|h| provider_ca(h)).collect();
        if let Some(Some(ca)) = cas.first() {
            if cas.iter().all(|c| *c == Some(*ca)) {
                p.set("sslmode", "verify-full");
                p.set("sslrootcert", *ca);
            }
        }
    }
    Ok(())
}

fn first_unknown(p: &ConnParams) -> Vec<String> {
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut seen = SEEN.lock().unwrap();
    p.0.keys()
        .filter(|k| !KNOWN.contains(&k.as_str()) && seen.insert(format!("{} {k}", p.redacted())))
        .cloned()
        .collect()
}

/// libpq environment variables and the key each one defaults.
const ENV_DEFAULTS: &[(&str, &str)] = &[
    ("PGHOST", "host"),
    ("PGHOSTADDR", "hostaddr"),
    ("PGPORT", "port"),
    ("PGDATABASE", "dbname"),
    ("PGUSER", "user"),
    ("PGPASSWORD", "password"),
    ("PGPASSFILE", "passfile"),
    ("PGOPTIONS", "options"),
    ("PGCONNECT_TIMEOUT", "connect_timeout"),
    ("PGSSLMODE", "sslmode"),
    ("PGSSLROOTCERT", "sslrootcert"),
    ("PGSSLCERT", "sslcert"),
    ("PGSSLKEY", "sslkey"),
    ("PGTARGETSESSIONATTRS", "target_session_attrs"),
];

/// A parsed connection string: libpq keys and values, as written (no defaults applied).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConnParams(pub BTreeMap<String, String>);

impl ConnParams {
    /// Parse a `postgresql://` / `postgres://` URL or a `key=value ...` string.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        let t = s.trim();
        if t.starts_with("postgresql://") || t.starts_with("postgres://") {
            parse_url(t)
        } else {
            parse_kv(t)
        }
    }

    pub fn get(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(|s| s.as_str())
    }

    pub fn set(&mut self, k: &str, v: impl Into<String>) {
        self.0.insert(k.to_string(), v.into());
    }

    /// The same node, another database.
    pub fn with_dbname(&self, db: &str) -> Self {
        let mut p = self.clone();
        p.set("dbname", db);
        p
    }

    /// key=value form, every value quoted (round-trips through `parse`).
    pub fn to_kv_string(&self) -> String {
        self.0
            .iter()
            .map(|(k, v)| format!("{k}='{}'", v.replace('\\', "\\\\").replace('\'', "\\'")))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// For logs: host, port and database only. A host field with a part that is not a host
    /// name, an IP address or a socket directory (for example a URL put into PGHOST) is not
    /// shown: with a comma in a password, other parts of the URL can look like host names.
    pub fn redacted(&self) -> String {
        let host = self.get("host").or(self.get("hostaddr")).unwrap_or("");
        let valid = host.split(',').all(|h| {
            let dir = h.starts_with('/') && h.chars().all(|c| c.is_ascii_alphanumeric() || "/._-".contains(c));
            dir || ServerName::try_from(h).is_ok()
        });
        let host = if valid { host } else { "<invalid host>" };
        let port = match self.get("port") {
            None | Some("") => "5432",
            Some(p) if p.chars().all(|c| c.is_ascii_digit() || c == ',') => p,
            Some(_) => "<invalid port>",
        };
        format!("{host}:{port}/{}", self.get("dbname").unwrap_or(""))
    }

    /// libpq's resolution: keys not in the string come from the PG* environment, then
    /// defaults; a missing password comes from the password file.
    pub fn resolve(&self, env: &dyn Fn(&str) -> Option<String>) -> anyhow::Result<Self> {
        let mut p = self.clone();
        for (var, key) in ENV_DEFAULTS {
            if !p.0.contains_key(*key) {
                if let Some(v) = env(var).filter(|v| !v.is_empty()) {
                    p.set(key, v);
                }
            }
        }
        if !p.0.contains_key("host") && !p.0.contains_key("hostaddr") {
            p.set("host", "localhost");
        }
        if !p.0.contains_key("user") {
            p.set("user", env("USER").unwrap_or_else(|| "postgres".into()));
        }
        if !p.0.contains_key("dbname") {
            let u = p.get("user").unwrap().to_string();
            p.set("dbname", u);
        }
        if p.get("password").is_none_or(|s| s.is_empty()) {
            let file = p
                .get("passfile")
                .map(PathBuf::from)
                .or_else(|| env("HOME").map(|h| Path::new(&h).join(".pgpass")));
            if let Some(f) = file {
                if let Some(pw) = pgpass_lookup(&f, &p)? {
                    p.set("password", pw);
                }
            }
        }
        if p.get("sslrootcert") == Some("system") {
            match p.get("sslmode") {
                None => p.set("sslmode", "verify-full"),
                Some("verify-full") => {}
                Some(m) => anyhow::bail!("sslrootcert=system requires sslmode=verify-full, not {m}"),
            }
        }
        apply_min_sslmode(&mut p, std::env::var(MIN_SSLMODE_ENV).ok().as_deref())?;
        match p.get("channel_binding") {
            None | Some("prefer") | Some("disable") => {}
            Some("require") => anyhow::bail!("channel_binding=require is not supported (no SCRAM channel binding)"),
            Some(v) => anyhow::bail!("invalid channel_binding value {v:?}"),
        }
        for k in first_unknown(&p) {
            eprintln!(
                "collector: {}: connection option {k} is not supported, ignored",
                p.redacted()
            );
        }
        Ok(p)
    }

    /// tokio-postgres config and the TLS connector for resolved parameters.
    pub fn build(
        &self,
        application_name: &str,
        home: Option<&Path>,
    ) -> anyhow::Result<(tokio_postgres::Config, MakeRustls)> {
        self.build_with(
            application_name,
            home,
            &|h| provider_ca(h).map(PathBuf::from),
            &system_roots,
        )
    }

    /// `build` with the CA bundle file of each provider host given by `provider_ca`, and the
    /// system store given by `system`.
    fn build_with(
        &self,
        application_name: &str,
        home: Option<&Path>,
        provider_ca: &dyn Fn(&str) -> Option<PathBuf>,
        system: &dyn Fn() -> Vec<CertificateDer<'static>>,
    ) -> anyhow::Result<(tokio_postgres::Config, MakeRustls)> {
        let mut cfg = tokio_postgres::Config::new();
        let hosts: Vec<&str> = self.get("host").map(|h| h.split(',').collect()).unwrap_or_default();
        for h in &hosts {
            cfg.host(*h);
        }
        if let Some(a) = self.get("hostaddr") {
            for a in a.split(',') {
                cfg.hostaddr(a.trim().parse().map_err(|_| anyhow::anyhow!("invalid hostaddr {a}"))?);
            }
        }
        if let Some(ports) = self.get("port") {
            for p in ports.split(',') {
                let p = p.trim();
                cfg.port(if p.is_empty() {
                    5432
                } else {
                    p.parse().map_err(|_| anyhow::anyhow!("invalid port {p}"))?
                });
            }
        }
        if let Some(u) = self.get("user") {
            cfg.user(u);
        }
        if let Some(pw) = self.get("password") {
            cfg.password(pw);
        }
        if let Some(d) = self.get("dbname") {
            cfg.dbname(d);
        }
        if let Some(o) = self.get("options") {
            cfg.options(o);
        }
        cfg.application_name(application_name);
        let ct = match self.get("connect_timeout") {
            // libpq: values below 2 s are treated as 2 s; 0 means wait forever.
            Some(s) => match s.trim().parse::<u64>() {
                Ok(0) => None,
                Ok(n) => Some(n.max(2)),
                Err(_) => anyhow::bail!("invalid connect_timeout {s}"),
            },
            None => Some(10),
        };
        if let Some(s) = ct {
            cfg.connect_timeout(Duration::from_secs(s));
        }
        if let Some(k) = self.get("keepalives") {
            cfg.keepalives(k != "0");
        }
        if let Some(k) = self.get("keepalives_idle") {
            cfg.keepalives_idle(Duration::from_secs(
                k.parse().map_err(|_| anyhow::anyhow!("invalid keepalives_idle {k}"))?,
            ));
        }
        if let Some(t) = self.get("target_session_attrs") {
            cfg.target_session_attrs(match t {
                "any" => tokio_postgres::config::TargetSessionAttrs::Any,
                "read-write" => tokio_postgres::config::TargetSessionAttrs::ReadWrite,
                "read-only" => tokio_postgres::config::TargetSessionAttrs::ReadOnly,
                _ => anyhow::bail!("target_session_attrs {t} is not supported (any, read-write, read-only)"),
            });
        }
        if let Some(l) = self.get("load_balance_hosts") {
            cfg.load_balance_hosts(match l {
                "disable" => tokio_postgres::config::LoadBalanceHosts::Disable,
                "random" => tokio_postgres::config::LoadBalanceHosts::Random,
                _ => anyhow::bail!("invalid load_balance_hosts {l}"),
            });
        }
        let mode = self.get("sslmode").unwrap_or("prefer");
        cfg.ssl_mode(match mode {
            "disable" => SslMode::Disable,
            "allow" | "prefer" => SslMode::Prefer,
            "require" | "verify-ca" | "verify-full" => SslMode::Require,
            m => anyhow::bail!("invalid sslmode {m}"),
        });
        let tls = MakeRustls::new(self, home, provider_ca, system)?;
        Ok((cfg, tls))
    }
}

fn pct_decode(s: &str) -> anyhow::Result<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let h = s
                .get(i + 1..i + 3)
                .ok_or_else(|| anyhow::anyhow!("bad percent-encoding in connection URL"))?;
            out.push(u8::from_str_radix(h, 16).map_err(|_| anyhow::anyhow!("bad percent-encoding in connection URL"))?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    Ok(String::from_utf8(out)?)
}

fn parse_url(s: &str) -> anyhow::Result<ConnParams> {
    let rest = s.split_once("://").unwrap().1;
    let (main, query) = match rest.split_once('?') {
        Some((m, q)) => (m, Some(q)),
        None => (rest, None),
    };
    let (authority, path) = match main.find('/') {
        Some(i) => (&main[..i], Some(&main[i + 1..])),
        None => (main, None),
    };
    let mut p = ConnParams::default();
    let hostspec = match authority.rfind('@') {
        Some(i) => {
            let userinfo = &authority[..i];
            match userinfo.split_once(':') {
                Some((u, pw)) => {
                    if !u.is_empty() {
                        p.set("user", pct_decode(u)?);
                    }
                    p.set("password", pct_decode(pw)?);
                }
                None if !userinfo.is_empty() => p.set("user", pct_decode(userinfo)?),
                None => {}
            }
            &authority[i + 1..]
        }
        None => authority,
    };
    if !hostspec.is_empty() {
        let mut hosts = Vec::new();
        let mut ports = Vec::new();
        for h in hostspec.split(',') {
            let (host, port) = if let Some(r) = h.strip_prefix('[') {
                let (v6, after) = r
                    .split_once(']')
                    .ok_or_else(|| anyhow::anyhow!("unterminated [ in connection URL"))?;
                (v6.to_string(), after.strip_prefix(':').unwrap_or("").to_string())
            } else {
                match h.rsplit_once(':') {
                    Some((a, b)) => (pct_decode(a)?, b.to_string()),
                    None => (pct_decode(h)?, String::new()),
                }
            };
            hosts.push(host);
            ports.push(port);
        }
        if hosts.iter().any(|h| !h.is_empty()) {
            p.set("host", hosts.join(","));
        }
        if ports.iter().any(|x| !x.is_empty()) {
            p.set("port", ports.join(","));
        }
    }
    if let Some(d) = path.filter(|d| !d.is_empty()) {
        p.set("dbname", pct_decode(d)?);
    }
    if let Some(q) = query {
        for kv in q.split('&').filter(|x| !x.is_empty()) {
            let (k, v) = kv
                .split_once('=')
                // the text is not echoed: with an unescaped '?' in a password it is part of the secret
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "connection URL: a parameter after '?' has no '=' (a '?' in the password must be written %3F)"
                    )
                })?;
            p.set(&pct_decode(k)?, pct_decode(v)?);
        }
    }
    Ok(p)
}

fn parse_kv(s: &str) -> anyhow::Result<ConnParams> {
    let mut p = ConnParams::default();
    let mut it = s.chars().peekable();
    loop {
        while it.peek().is_some_and(|c| c.is_whitespace()) {
            it.next();
        }
        if it.peek().is_none() {
            break;
        }
        let mut key = String::new();
        while let Some(&c) = it.peek() {
            if c == '=' || c.is_whitespace() {
                break;
            }
            key.push(c);
            it.next();
        }
        while it.peek().is_some_and(|c| c.is_whitespace()) {
            it.next();
        }
        anyhow::ensure!(
            it.next() == Some('='),
            "missing \"=\" after \"{key}\" in connection string"
        );
        while it.peek().is_some_and(|c| c.is_whitespace()) {
            it.next();
        }
        let mut val = String::new();
        if it.peek() == Some(&'\'') {
            it.next();
            loop {
                match it.next() {
                    Some('\\') => val.push(it.next().ok_or_else(|| anyhow::anyhow!("unterminated quoted string"))?),
                    Some('\'') => break,
                    Some(c) => val.push(c),
                    None => anyhow::bail!("unterminated quoted string in connection string"),
                }
            }
        } else {
            while let Some(&c) = it.peek() {
                if c.is_whitespace() {
                    break;
                }
                it.next();
                if c == '\\' {
                    if let Some(n) = it.next() {
                        val.push(n);
                    }
                } else {
                    val.push(c);
                }
            }
        }
        p.set(&key, val);
    }
    Ok(p)
}

/// libpq's password file: `hostname:port:database:username:password`, `*` matches anything,
/// `\:` and `\\` escape. A Unix-socket host matches `localhost`. Ignored (with a warning)
/// when group or others can read it, as libpq does.
pub fn pgpass_lookup(file: &Path, p: &ConnParams) -> anyhow::Result<Option<String>> {
    let Ok(meta) = std::fs::metadata(file) else {
        return Ok(None);
    };
    if !meta.is_file() {
        return Ok(None);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            eprintln!(
                "collector: password file {} has group or world access; permissions should be u=rw (0600) or less; ignored",
                file.display()
            );
            return Ok(None);
        }
    }
    let text = std::fs::read_to_string(file)?;
    let host = p.get("host").and_then(|h| h.split(',').next()).unwrap_or("localhost");
    let host = if host.is_empty() || host.starts_with('/') {
        "localhost"
    } else {
        host
    };
    let port = p
        .get("port")
        .and_then(|h| h.split(',').next())
        .filter(|x| !x.is_empty())
        .unwrap_or("5432");
    let want = [host, port, p.get("dbname").unwrap_or(""), p.get("user").unwrap_or("")];
    for line in text.lines() {
        if line.trim_start().starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut fields: Vec<String> = vec![String::new()];
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            match c {
                '\\' => {
                    if let Some(n) = chars.next() {
                        fields.last_mut().unwrap().push(n);
                    }
                }
                ':' if fields.len() < 5 => fields.push(String::new()),
                c => fields.last_mut().unwrap().push(c),
            }
        }
        if fields.len() != 5 {
            continue;
        }
        if fields[..4].iter().zip(want).all(|(f, w)| f == "*" || f == w) {
            return Ok(Some(fields[4].clone()));
        }
    }
    Ok(None)
}

/// What the TLS handshake checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verify {
    /// prefer/require without sslrootcert: encryption only.
    None,
    /// verify-ca (and require with sslrootcert): the chain, not the host name.
    Ca,
    /// verify-full: the chain and the host name.
    Full,
}

/// tokio-postgres TLS connector over rustls (no OpenSSL). tokio-postgres decides by sslmode
/// whether it is used at all.
#[derive(Clone)]
pub struct MakeRustls {
    /// TLS configuration by host name; "" for any host. Empty: no TLS (sslmode=disable).
    configs: BTreeMap<String, Arc<rustls::ClientConfig>>,
    pub verify: Verify,
}

fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn system_roots() -> Vec<CertificateDer<'static>> {
    rustls_native_certs::load_native_certs().certs
}

/// Roots from `spec`: a PEM file, or `system`. `what` names the source in errors.
fn load_roots(spec: &str, what: &str) -> anyhow::Result<RootCertStore> {
    let mut roots = RootCertStore::empty();
    if spec == "system" {
        let r = rustls_native_certs::load_native_certs();
        for c in r.certs {
            let _ = roots.add(c);
        }
        anyhow::ensure!(
            !roots.is_empty(),
            "sslrootcert=system: no certificates in the system store"
        );
    } else {
        for c in CertificateDer::pem_file_iter(spec).map_err(|e| anyhow::anyhow!("{what} {spec}: {e}"))? {
            roots.add(c.map_err(|e| anyhow::anyhow!("{what} {spec}: {e}"))?)?;
        }
        anyhow::ensure!(!roots.is_empty(), "{what} {spec}: no certificates");
    }
    Ok(roots)
}

/// Provider bundle files that verify-full skipped, each logged once.
static SKIPPED_BUNDLES: std::sync::Mutex<std::collections::BTreeSet<PathBuf>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Roots for verify-ca and verify-full without sslrootcert or root.crt: the provider bundle
/// `bundle` of the host, and for verify-full the system store too. Some provider endpoints
/// (RDS Proxy) have a public-CA certificate, and pgwatch (pgx) verified a bare verify-full
/// against the system store. verify-ca never uses the system store: without the host name
/// check, any public CA's certificate for any name would pass.
fn implicit_roots(
    mode: &str,
    verify: Verify,
    bundle: Option<&Path>,
    system: &dyn Fn() -> Vec<CertificateDer<'static>>,
) -> anyhow::Result<RootCertStore> {
    let mut roots = RootCertStore::empty();
    if let Some(f) = bundle {
        match load_roots(&f.to_string_lossy(), "CA bundle") {
            Ok(r) => roots = r,
            // verify-full worked with the system store alone before the bundle was used
            Err(e) if verify == Verify::Full => {
                if SKIPPED_BUNDLES.lock().unwrap().insert(f.to_path_buf()) {
                    eprintln!("collector: {e}; skipped, the system store is used");
                }
            }
            Err(e) => anyhow::bail!("sslmode={mode}: {e} (set sslrootcert=<file>)"),
        }
    }
    if verify == Verify::Full {
        for c in system() {
            let _ = roots.add(c);
        }
    }
    anyhow::ensure!(
        !roots.is_empty(),
        "sslmode={mode}: no root certificate (set sslrootcert=<file>, or put one in ~/.postgresql/root.crt)"
    );
    Ok(roots)
}

impl MakeRustls {
    /// `provider_ca`: the CA bundle file of a provider host; `system`: the system store.
    fn new(
        p: &ConnParams,
        home: Option<&Path>,
        provider_ca: &dyn Fn(&str) -> Option<PathBuf>,
        system: &dyn Fn() -> Vec<CertificateDer<'static>>,
    ) -> anyhow::Result<Self> {
        let mode = p.get("sslmode").unwrap_or("prefer");
        let mut configs = BTreeMap::new();
        if mode == "disable" {
            return Ok(Self {
                configs,
                verify: Verify::None,
            });
        }
        let verify = match mode {
            "verify-full" => Verify::Full,
            "verify-ca" => Verify::Ca,
            "require" if p.get("sslrootcert").is_some() => Verify::Ca,
            _ => Verify::None,
        };
        let prov = provider();
        let client_auth = match (p.get("sslcert"), p.get("sslkey")) {
            (Some(c), Some(k)) => {
                let certs = CertificateDer::pem_file_iter(c)
                    .map_err(|e| anyhow::anyhow!("sslcert {c}: {e}"))?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| anyhow::anyhow!("sslcert {c}: {e}"))?;
                let key = PrivateKeyDer::from_pem_file(k).map_err(|e| anyhow::anyhow!("sslkey {k}: {e}"))?;
                Some((certs, key))
            }
            (None, None) => None,
            _ => anyhow::bail!("sslcert and sslkey must be given together"),
        };
        let config = |roots: Option<RootCertStore>| -> anyhow::Result<Arc<rustls::ClientConfig>> {
            let verifier: Arc<dyn ServerCertVerifier> = match roots {
                None => Arc::new(NoVerify(prov.clone())),
                Some(r) => {
                    let inner = WebPkiServerVerifier::builder_with_provider(Arc::new(r), prov.clone()).build()?;
                    if verify == Verify::Full {
                        inner
                    } else {
                        Arc::new(CaOnly(inner))
                    }
                }
            };
            let b = rustls::ClientConfig::builder_with_provider(prov.clone())
                .with_safe_default_protocol_versions()?
                .dangerous()
                .with_custom_certificate_verifier(verifier);
            Ok(Arc::new(match &client_auth {
                Some((certs, key)) => b.with_client_auth_cert(certs.clone(), key.clone_key())?,
                None => b.with_no_client_auth(),
            }))
        };
        let given = match p.get("sslrootcert") {
            Some(s) => Some(s.to_string()),
            None => home
                .map(|h| h.join(".postgresql/root.crt"))
                .filter(|f| f.exists())
                .map(|f| f.to_string_lossy().into_owned()),
        };
        match (verify, given) {
            (Verify::None, _) => {
                configs.insert(String::new(), config(None)?);
            }
            (_, Some(spec)) => {
                configs.insert(String::new(), config(Some(load_roots(&spec, "sslrootcert")?))?);
            }
            // Each host its own provider bundle: one host list can name more than one provider.
            (_, None) => {
                let mut by_bundle = BTreeMap::new();
                for h in p.get("host").unwrap_or("").split(',') {
                    let bundle = provider_ca(h);
                    let c = match by_bundle.get(&bundle) {
                        Some(c) => Arc::clone(c),
                        None => {
                            let c = config(Some(implicit_roots(mode, verify, bundle.as_deref(), system)?))?;
                            by_bundle.insert(bundle, Arc::clone(&c));
                            c
                        }
                    };
                    // tokio-postgres gives an empty name for a Unix socket or hostaddr only
                    configs.insert(
                        if h.starts_with('/') {
                            String::new()
                        } else {
                            h.to_string()
                        },
                        c,
                    );
                }
            }
        }
        Ok(Self { configs, verify })
    }
}

/// prefer/require: any certificate, but the handshake signatures are still checked.
#[derive(Debug)]
struct NoVerify(Arc<CryptoProvider>);

impl ServerCertVerifier for NoVerify {
    fn verify_server_cert(
        &self,
        _: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        m: &[u8],
        c: &CertificateDer<'_>,
        d: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(m, c, d, &self.0.signature_verification_algorithms)
    }
    fn verify_tls13_signature(
        &self,
        m: &[u8],
        c: &CertificateDer<'_>,
        d: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(m, c, d, &self.0.signature_verification_algorithms)
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

/// verify-ca: the WebPKI chain check with name mismatches accepted.
#[derive(Debug)]
struct CaOnly(Arc<WebPkiServerVerifier>);

impl ServerCertVerifier for CaOnly {
    fn verify_server_cert(
        &self,
        e: &CertificateDer<'_>,
        i: &[CertificateDer<'_>],
        n: &ServerName<'_>,
        o: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        match self.0.verify_server_cert(e, i, n, o, now) {
            Err(rustls::Error::InvalidCertificate(CertificateError::NotValidForName))
            | Err(rustls::Error::InvalidCertificate(CertificateError::NotValidForNameContext { .. })) => {
                Ok(ServerCertVerified::assertion())
            }
            r => r,
        }
    }
    fn verify_tls12_signature(
        &self,
        m: &[u8],
        c: &CertificateDer<'_>,
        d: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_tls12_signature(m, c, d)
    }
    fn verify_tls13_signature(
        &self,
        m: &[u8],
        c: &CertificateDer<'_>,
        d: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_tls13_signature(m, c, d)
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.supported_verify_schemes()
    }
}

pub struct RustlsConnect {
    config: Option<Arc<rustls::ClientConfig>>,
    name: ServerName<'static>,
}

impl<S> MakeTlsConnect<S> for MakeRustls
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    type Stream = RustlsStream<S>;
    type TlsConnect = RustlsConnect;
    type Error = io::Error;

    fn make_tls_connect(&mut self, domain: &str) -> io::Result<RustlsConnect> {
        let name = match ServerName::try_from(domain.to_string()) {
            Ok(n) => n,
            // Only a full verification needs the name to be valid.
            Err(e) if self.verify == Verify::Full => return Err(io::Error::new(io::ErrorKind::InvalidInput, e)),
            Err(_) => ServerName::try_from("localhost").unwrap(),
        };
        let config = if self.configs.is_empty() {
            None
        } else {
            let c = self.configs.get(domain).or_else(|| self.configs.get(""));
            Some(Arc::clone(c.ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "no TLS configuration for this host")
            })?))
        };
        Ok(RustlsConnect { config, name })
    }
}

impl<S> TlsConnect<S> for RustlsConnect
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    type Stream = RustlsStream<S>;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = io::Result<RustlsStream<S>>> + Send>>;

    fn connect(self, stream: S) -> Self::Future {
        Box::pin(async move {
            let cfg = self
                .config
                .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "TLS disabled (sslmode=disable)"))?;
            let s = tokio_rustls::TlsConnector::from(cfg).connect(self.name, stream).await?;
            Ok(RustlsStream(s))
        })
    }
}

pub struct RustlsStream<S>(tokio_rustls::client::TlsStream<S>);

impl<S: AsyncRead + AsyncWrite + Unpin> TlsStream for RustlsStream<S> {
    fn channel_binding(&self) -> ChannelBinding {
        ChannelBinding::none()
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncRead for RustlsStream<S> {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncWrite for RustlsStream<S> {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

/// The log line for a connection that is not encrypted or does not verify the server
/// certificate: once per target (host, port, user and sslmode), never with the password or
/// the connection string.
fn unverified_tls_warning(p: &ConnParams, verify: Verify) -> Option<String> {
    let problem = match p.get("sslmode") {
        None => "sslmode=prefer (the default) does not verify the server certificate and can fall back to an unencrypted connection",
        Some("allow") => "sslmode=allow does not verify the server certificate and can fall back to an unencrypted connection",
        Some("prefer") => "sslmode=prefer does not verify the server certificate and can fall back to an unencrypted connection",
        Some("require") => "sslmode=require does not verify the server certificate",
        Some("disable") => "sslmode=disable: the connection is not encrypted",
        _ => return None,
    };
    let unix_socket = p.get("hostaddr").is_none() && p.get("host").unwrap_or("").split(',').all(|h| h.starts_with('/'));
    if verify != Verify::None || unix_socket {
        return None;
    }
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let target = format!(
        "{:?}",
        ["host", "hostaddr", "port", "user", "sslmode"].map(|k| p.get(k))
    );
    if !SEEN.lock().unwrap().insert(target) {
        return None;
    }
    let server = p.with_dbname("").redacted().trim_end_matches('/').to_string();
    Some(format!(
        "collector: {server}: {problem}; set sslmode=verify-full (with sslrootcert=<file> for a private CA)"
    ))
}

fn process_env(k: &str) -> Option<String> {
    std::env::var(k).ok()
}

fn is_trusted_internal_token_relay_host(host: &str) -> bool {
    matches!(
        host.trim_end_matches('.').to_ascii_lowercase().as_str(),
        "127.0.0.1" | "::1" | "[::1]" | "localhost" | "instance-jobs"
    )
}

/// Restrict `password_url` to safe endpoints: HTTPS, or plain HTTP only to loopback or
/// the compose-internal `instance-jobs` relay (prevents SSRF via misconfigured YAML).
pub fn validate_password_url(raw: &str) -> anyhow::Result<reqwest::Url> {
    let u = reqwest::Url::parse(raw.trim()).map_err(|e| anyhow::anyhow!("invalid password_url: {e}"))?;
    anyhow::ensure!(
        u.username().is_empty() && u.password().is_none(),
        "password_url must not contain credentials"
    );
    let host = u
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| anyhow::anyhow!("password_url has no host"))?;
    match u.scheme() {
        "https" => Ok(u),
        "http" if is_trusted_internal_token_relay_host(host) => Ok(u),
        "http" => anyhow::bail!("password_url over http is allowed only for loopback or instance-jobs, not {host}"),
        s => anyhow::bail!("unsupported password_url scheme {s:?}"),
    }
}

fn password_http_client(internal: bool) -> anyhow::Result<&'static reqwest::Client> {
    type CachedClient = std::sync::OnceLock<Result<reqwest::Client, String>>;
    static INTERNAL: CachedClient = CachedClient::new();
    static EXTERNAL: CachedClient = CachedClient::new();
    let cache = if internal { &INTERNAL } else { &EXTERNAL };
    let res = cache.get_or_init(|| {
        let mut builder = reqwest::Client::builder()
            .timeout(Duration::from_secs(12))
            .redirect(reqwest::redirect::Policy::none());
        if internal {
            // A configured HTTP proxy must never see the relay's Authorization header.
            builder = builder.no_proxy();
        }
        builder.build().map_err(|e| e.to_string())
    });
    res.as_ref()
        .map_err(|e| anyhow::anyhow!("password_url HTTP client init failed: {e}"))
}

fn password_request(url: &str, refresh: bool, bearer: Option<&str>) -> anyhow::Result<reqwest::RequestBuilder> {
    let mut u = validate_password_url(url)?;
    if refresh {
        u.query_pairs_mut().append_pair("refresh", "1");
    }
    let trusted = u.host_str().is_some_and(is_trusted_internal_token_relay_host);
    let req = password_http_client(trusted)?.get(u);
    Ok(match bearer.filter(|s| trusted && !s.is_empty()) {
        Some(secret) => req.bearer_auth(secret),
        None => req,
    })
}

/// Fetch an ephemeral password, authenticating only to the internal token relay.
pub async fn fetch_password(url: &str, refresh: bool, bearer: Option<&str>) -> anyhow::Result<String> {
    let resp = password_request(url, refresh, bearer)?
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("password_url request failed: {e}"))?;
    let status = resp.status();
    let raw_body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        #[derive(serde::Deserialize)]
        struct ErrBody {
            status: Option<String>,
        }
        let reason = serde_json::from_str::<ErrBody>(&raw_body)
            .ok()
            .and_then(|b| b.status)
            .unwrap_or_default();
        if reason.is_empty() {
            anyhow::bail!("password_url returned HTTP {}", status.as_u16());
        }
        anyhow::bail!("password_url returned HTTP {} ({reason})", status.as_u16());
    }
    #[derive(serde::Deserialize)]
    struct TokenResp {
        token: String,
    }
    let body: TokenResp =
        serde_json::from_str(&raw_body).map_err(|_| anyhow::anyhow!("password_url returned invalid JSON"))?;
    anyhow::ensure!(!body.token.trim().is_empty(), "password_url returned an empty token");
    Ok(body.token)
}

/// What a failed login means for the next one. Supabase's shared pooler (Supavisor) blocks
/// the client IP for 2 minutes after 10 failed logins within 150 s (rejected tokens count),
/// and every `?refresh=1` rotates the customer's refresh token: only a rejected token is
/// worth a fresh one (https://supabase.com/docs/guides/platform/database-token-access).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthFailure {
    /// The token or password was rejected: one `?refresh=1` may fix it.
    Refresh,
    /// The pooler blocks this client, or the token login rate limit was hit: wait, do not
    /// refresh. The text names the cause.
    Throttled(&'static str),
    /// Token access is off on the project, or the connection string is wrong: a fresh token
    /// does not help. The text names the cause.
    Setup(&'static str),
}

const POOLER_BLOCKED: &str = "the Supabase pooler temporarily blocks this client after too many failed logins";
const JIT_RATE_LIMIT: &str =
    "the Supabase token login rate limit was reached (120 token connections per minute per project)";

/// Checked first, in this order: none of these is fixed by a fresh token.
const AUTH_NO_REFRESH: &[(&str, AuthFailure)] = &[
    ("temporarily blocked", AuthFailure::Throttled(POOLER_BLOCKED)),
    (
        "too many authentication failures",
        AuthFailure::Throttled(POOLER_BLOCKED),
    ),
    ("failed to reach jit provider", AuthFailure::Throttled(JIT_RATE_LIMIT)),
    ("ejitrequestfailed", AuthFailure::Throttled(JIT_RATE_LIMIT)),
    (
        "jit authentication is not enabled",
        AuthFailure::Setup("Database Token Access is not enabled on the Supabase project"),
    ),
    (
        "eauthquery",
        AuthFailure::Setup("the connection string lacks the jit=true option (options=-c jit=true)"),
    ),
    (
        "ssl connection is required",
        AuthFailure::Setup("the Supabase pooler requires SSL: set sslmode=require or stricter"),
    ),
];

/// A rejected token or password.
const AUTH_REJECTED: &[&str] = &[
    "password authentication failed",
    "pam authentication failed",
    "authentication credentials are invalid",
];

/// The class of the first login error in the chain (None: not an auth failure).
pub fn classify_auth_error(e: &anyhow::Error) -> Option<AuthFailure> {
    e.chain()
        .filter_map(|cause| cause.downcast_ref::<tokio_postgres::Error>())
        .filter_map(|pe| pe.as_db_error())
        .find_map(|db| classify_auth_failure(db.code().code(), db.message()))
}

fn classify_auth_failure(code: &str, message: &str) -> Option<AuthFailure> {
    let msg = message.to_ascii_lowercase();
    if let Some((_, class)) = AUTH_NO_REFRESH.iter().find(|(s, _)| msg.contains(s)) {
        return Some(*class);
    }
    if msg.contains("circuit breaker") || msg.contains("max client connections") {
        return None;
    }
    if AUTH_REJECTED.iter().any(|s| msg.contains(s)) {
        return Some(AuthFailure::Refresh);
    }
    // Any other auth error: a refresh, at most one per node per backoff (NodePool).
    is_other_auth_failure(code, &msg).then_some(AuthFailure::Refresh)
}

fn is_other_auth_failure(code: &str, msg: &str) -> bool {
    if matches!(code, "28P01" | "28000") {
        return true;
    }
    matches!(code, "XX000" | "08P01")
        && !["tenant", "paused", "restoring", "unavailable"]
            .iter()
            .any(|s| msg.contains(s))
        && [
            "authentication",
            "password",
            "token",
            "sasl",
            "unauthorized",
            "jwt",
            "expired",
            "invalid",
            "access denied",
        ]
        .iter()
        .any(|s| msg.contains(s))
}

/// Parse, resolve against the process environment, and connect. The connection task is
/// spawned; its end is logged with `label`.
pub async fn connect(conn_str: &str, application_name: &str) -> anyhow::Result<tokio_postgres::Client> {
    connect_with_password(conn_str, application_name, None).await
}

/// Like `connect`, but injects `password_override` (e.g. an ephemeral OAuth token)
/// without mutating `conn_str` or persisting it anywhere.
pub async fn connect_with_password(
    conn_str: &str,
    application_name: &str,
    password_override: Option<&str>,
) -> anyhow::Result<tokio_postgres::Client> {
    let mut p = ConnParams::parse(conn_str)?.resolve(&process_env)?;
    if let Some(pw) = password_override {
        p.set("password", pw);
    }
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let (cfg, tls) = p.build(application_name, home.as_deref())?;
    if let Some(w) = unverified_tls_warning(&p, tls.verify) {
        eprintln!("{w}");
    }
    let (client, conn) = cfg.connect(tls).await.map_err(|e| {
        if let Some(pw) = password_override.filter(|s| !s.is_empty()) {
            let msg = e.to_string();
            if msg.contains(pw) {
                return anyhow::anyhow!("{}", msg.replace(pw, "[REDACTED]"));
            }
        }
        anyhow::Error::new(e)
    })?;
    let label = p.redacted();
    tokio::spawn(async move {
        if let Err(e) = conn.await {
            eprintln!("collector: connection to {label} closed: {e}");
        }
    });
    Ok(client)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(p: &ConnParams) -> Vec<(&str, &str)> {
        p.0.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect()
    }

    #[test]
    fn url_form() {
        let p = ConnParams::parse(
            "postgresql://mon%40x:p%3Ass@db1:5433,[::1]:5434/my%20db?sslmode=verify-full&sslrootcert=/ca.pem",
        )
        .unwrap();
        assert_eq!(
            kv(&p),
            vec![
                ("dbname", "my db"),
                ("host", "db1,::1"),
                ("password", "p:ss"),
                ("port", "5433,5434"),
                ("sslmode", "verify-full"),
                ("sslrootcert", "/ca.pem"),
                ("user", "mon@x"),
            ]
        );
        let p = ConnParams::parse("postgres://host").unwrap();
        assert_eq!(kv(&p), vec![("host", "host")]);
        let p = ConnParams::parse("postgresql:///db?host=%2Fvar%2Frun%2Fpostgresql").unwrap();
        assert_eq!(kv(&p), vec![("dbname", "db"), ("host", "/var/run/postgresql")]);
    }

    #[test]
    fn kv_form_and_round_trip() {
        let p = ConnParams::parse(r"host=h port = 5432 user=u password='x y' dbname=d\ b").unwrap();
        assert_eq!(p.get("password"), Some("x y"));
        assert_eq!(p.get("host"), Some("h"));
        assert_eq!(p.get("port"), Some("5432"));
        assert_eq!(p.get("dbname"), Some("d b"));
        let p = ConnParams::parse(r"password='a b\'c\\d'").unwrap();
        assert_eq!(p.get("password"), Some(r"a b'c\d"));
        assert_eq!(ConnParams::parse(&p.to_kv_string()).unwrap(), p);
        assert!(ConnParams::parse("host").is_err());
        assert!(ConnParams::parse("password='open").is_err());
    }

    #[test]
    fn other_database_keeps_everything_else() {
        let p = ConnParams::parse("postgresql://u:pw@h:6432/main?sslmode=require&options=-c%20x%3D1").unwrap();
        let q = ConnParams::parse(&p.with_dbname("other db").to_kv_string()).unwrap();
        assert_eq!(q.get("dbname"), Some("other db"));
        assert_eq!(q.get("sslmode"), Some("require"));
        assert_eq!(q.get("options"), Some("-c x=1"));
        assert_eq!(q.get("password"), Some("pw"));
        assert_eq!(q.get("port"), Some("6432"));
    }

    #[test]
    fn env_defaults_and_pgpass() {
        let dir = tempfile::tempdir().unwrap();
        let pass = dir.path().join("pgpass");
        std::fs::write(
            &pass,
            "# comment\nother:*:*:*:nope\nh1:5433:*:mon:se\\:cret\n*:*:*:*:fallback\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&pass, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let passfile = pass.to_string_lossy().into_owned();
        let env = move |k: &str| match k {
            "PGHOST" => Some("h1".to_string()),
            "PGPORT" => Some("5433".to_string()),
            "PGUSER" => Some("mon".to_string()),
            "PGPASSFILE" => Some(passfile.clone()),
            "PGSSLMODE" => Some("require".to_string()),
            _ => None,
        };
        let p = ConnParams::parse("dbname=app").unwrap().resolve(&env).unwrap();
        assert_eq!(p.get("host"), Some("h1"));
        assert_eq!(p.get("password"), Some("se:cret"));
        assert_eq!(p.get("sslmode"), Some("require"));
        // the string wins over the environment; another user falls through to `*`
        let p = ConnParams::parse("user=x dbname=app sslmode=disable")
            .unwrap()
            .resolve(&env)
            .unwrap();
        assert_eq!(p.get("password"), Some("fallback"));
        assert_eq!(p.get("sslmode"), Some("disable"));
        // PGPASSWORD before the file
        let env2 = |k: &str| (k == "PGPASSWORD").then(|| "envpw".to_string());
        let p = ConnParams::parse("host=h1").unwrap().resolve(&env2).unwrap();
        assert_eq!(p.get("password"), Some("envpw"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&pass, std::fs::Permissions::from_mode(0o644)).unwrap();
            let p = ConnParams::parse("dbname=app").unwrap().resolve(&env).unwrap();
            assert_eq!(p.get("password"), None, "a world-readable password file is ignored");
        }
    }

    #[test]
    fn min_sslmode_require_refuses_weak_modes_and_verifies_known_providers() {
        let ap = |s: &str, m: Option<&str>| {
            let mut p = ConnParams::parse(s).unwrap();
            // parse() read the real environment; reset to what the string said, then apply
            p.0.remove("sslmode");
            p.0.remove("sslrootcert");
            for kv in s.split_whitespace() {
                if let Some(v) = kv.strip_prefix("sslmode=") {
                    p.set("sslmode", v);
                }
                if let Some(v) = kv.strip_prefix("sslrootcert=") {
                    p.set("sslrootcert", v);
                }
            }
            apply_min_sslmode(&mut p, m).map(|_| {
                (
                    p.get("sslmode").map(String::from),
                    p.get("sslrootcert").map(String::from),
                )
            })
        };
        // unset: unchanged
        assert_eq!(ap("host=h", None).unwrap(), (None, None));
        assert_eq!(
            ap("host=h sslmode=disable", None).unwrap(),
            (Some("disable".into()), None)
        );
        // require: a missing sslmode becomes require; weaker ones are refused
        assert_eq!(ap("host=h", Some("require")).unwrap(), (Some("require".into()), None));
        for m in ["disable", "allow", "prefer"] {
            let e = ap(&format!("host=h sslmode={m}"), Some("require"))
                .unwrap_err()
                .to_string();
            assert!(e.contains("not allowed"), "{m}: {e}");
        }
        assert_eq!(
            ap("host=h sslmode=verify-ca", Some("require")).unwrap().0.as_deref(),
            Some("verify-ca")
        );
        // known providers are verified against their CA
        assert_eq!(
            ap("host=db.abc.supabase.co", Some("require")).unwrap(),
            (Some("verify-full".into()), Some(SUPABASE_CA.into()))
        );
        assert_eq!(
            ap("host=x.c1.us-east-1.rds.amazonaws.com sslmode=require", Some("require")).unwrap(),
            (Some("verify-full".into()), Some(RDS_CA.into()))
        );
        // hosts of two providers: not promoted
        assert_eq!(
            ap(
                "host=x.c1.us-east-1.rds.amazonaws.com,db.abc.supabase.co",
                Some("require")
            )
            .unwrap(),
            (Some("require".into()), None)
        );
        // poolers and an explicit sslrootcert are left alone
        assert_eq!(
            ap("host=aws-0-eu.pooler.supabase.com", Some("require")).unwrap().1,
            None
        );
        assert_eq!(
            ap("host=db.abc.supabase.co sslrootcert=/mine.pem", Some("require")).unwrap(),
            (Some("require".into()), Some("/mine.pem".into()))
        );
        // a typo in the setting is an error, never a weaker check
        assert!(ap("host=h", Some("prefer")).is_err());
    }

    #[test]
    fn sslmodes() {
        let b = |s: &str| ConnParams::parse(s).unwrap().build("t", None);
        assert!(b("host=h sslmode=bogus").is_err());
        assert_eq!(b("host=h sslmode=disable").unwrap().1.verify, Verify::None);
        assert_eq!(b("host=h").unwrap().1.verify, Verify::None);
        assert_eq!(b("host=h sslmode=require").unwrap().1.verify, Verify::None);
        // verify-ca needs a root certificate; a bare verify-full checks against the system store
        let e = b("host=h sslmode=verify-ca").err().unwrap().to_string();
        assert!(e.contains("root certificate"), "{e}");
        assert_eq!(b("host=h sslmode=verify-full").unwrap().1.verify, Verify::Full);
        assert!(b("host=h sslmode=verify-ca sslrootcert=/nonexistent").is_err());
        assert!(b("host=h sslcert=/a").is_err(), "sslcert without sslkey");
        let r = ConnParams::parse("host=h sslrootcert=system sslmode=require")
            .unwrap()
            .resolve(&|_| None);
        assert!(r.is_err());
        let r = ConnParams::parse("host=h sslrootcert=system")
            .unwrap()
            .resolve(&|_| None)
            .unwrap();
        assert_eq!(r.get("sslmode"), Some("verify-full"));
    }

    #[test]
    fn unknown_key_is_reported_once_per_database() {
        let p = ConnParams::parse("host=once-h dbname=a pool_max_conns=4 sslcrl=x").unwrap();
        assert_eq!(first_unknown(&p), vec!["pool_max_conns", "sslcrl"]);
        assert!(first_unknown(&p).is_empty(), "the next connect stays quiet");
        assert_eq!(first_unknown(&p.with_dbname("b")), vec!["pool_max_conns", "sslcrl"]);
    }

    #[test]
    fn channel_binding_require_is_refused() {
        let r = |s: &str| ConnParams::parse(s).unwrap().resolve(&|_| None);
        let e = r("host=h channel_binding=require").err().unwrap().to_string();
        assert!(e.contains("channel_binding=require is not supported"), "{e}");
        assert!(r("host=h channel_binding=prefer").is_ok());
        assert!(r("host=h channel_binding=disable").is_ok());
        assert!(
            first_unknown(&ConnParams::parse("host=cb-h channel_binding=prefer").unwrap()).is_empty(),
            "no warning"
        );
    }

    // ---------------------------------------------------------------------------------
    // sslmode against a local server that speaks the Postgres SSL negotiation, with real
    // TLS handshakes. The server reports what the client did; it never authenticates.

    /// What happened.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Seen {
        /// The server got the startup message, without TLS.
        Plain,
        /// The server got the startup message, after a completed TLS handshake.
        Tls,
        /// The server got no startup message: the client refused the server.
        Refused,
        /// The client refused the configuration before it connected.
        Invalid,
    }
    use Seen::*;

    const MODES: [Option<&str>; 7] = [
        None,
        Some("disable"),
        Some("allow"),
        Some("prefer"),
        Some("require"),
        Some("verify-ca"),
        Some("verify-full"),
    ];

    struct Ca {
        pem: String,
        cert: rcgen::Certificate,
        key: rcgen::KeyPair,
    }

    fn ca(name: &str) -> Ca {
        let key = rcgen::KeyPair::generate().unwrap();
        let mut p = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        p.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        p.distinguished_name.push(rcgen::DnType::CommonName, name);
        let cert = p.self_signed(&key).unwrap();
        Ca {
            pem: cert.pem(),
            cert,
            key,
        }
    }

    /// A server TLS configuration with a certificate for `names`, signed by `ca`.
    fn server_tls(ca: &Ca, names: &[&str]) -> Arc<rustls::ServerConfig> {
        let key = rcgen::KeyPair::generate().unwrap();
        let p = rcgen::CertificateParams::new(names.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        let cert = p.signed_by(&key, &ca.cert, &ca.key).unwrap();
        let key = PrivateKeyDer::Pkcs8(key.serialize_der().into());
        let cfg = rustls::ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.der().clone()], key)
            .unwrap();
        Arc::new(cfg)
    }

    async fn serve_one(listener: tokio::net::TcpListener, tls: Option<Arc<rustls::ServerConfig>>) -> Seen {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        async fn startup<S: AsyncRead + Unpin>(s: &mut S) -> Seen {
            let mut len = [0u8; 4];
            match s.read_exact(&mut len).await {
                Ok(_) => Tls,
                Err(_) => Refused,
            }
        }
        let (mut s, _) = listener.accept().await.unwrap();
        let mut first = [0u8; 8];
        if s.read_exact(&mut first).await.is_err() {
            return Refused;
        }
        if first != [0, 0, 0, 8, 0x04, 0xd2, 0x16, 0x2f] {
            return Plain; // no SSLRequest: this is the startup message
        }
        match tls {
            None => {
                s.write_all(b"N").await.unwrap();
                match startup(&mut s).await {
                    Tls => Plain,
                    r => r,
                }
            }
            Some(cfg) => {
                s.write_all(b"S").await.unwrap();
                match tokio_rustls::TlsAcceptor::from(cfg).accept(s).await {
                    Ok(mut t) => startup(&mut t).await,
                    Err(_) => Refused,
                }
            }
        }
    }

    /// The trust the client gets without sslrootcert: a test file for each shipped provider
    /// bundle, and a test system store.
    struct Trust {
        rds: PathBuf,
        supabase: PathBuf,
        system: Vec<CertificateDer<'static>>,
    }

    /// A local port with no listener.
    fn closed_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    /// Connect with `conn` plus `sslmode` to a server with `tls` (None: no TLS). `PORT` in
    /// `conn` is the server's port; without a port in `conn`, the server's port is used.
    async fn seen(conn: &str, mode: Option<&str>, tls: Option<Arc<rustls::ServerConfig>>, trust: &Trust) -> Seen {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port().to_string();
        let mut p = ConnParams::parse(&conn.replace("PORT", &port)).unwrap();
        if p.get("port").is_none() {
            p.set("port", port);
        }
        p.set("user", "u");
        p.set("dbname", "d");
        p.set("connect_timeout", "5");
        if let Some(m) = mode {
            p.set("sslmode", m);
        }
        // the production host-to-bundle selection, with test files in place of the shipped ones
        let lookup = |h: &str| {
            provider_ca(h).map(|f| match f {
                RDS_CA => trust.rds.clone(),
                SUPABASE_CA => trust.supabase.clone(),
                _ => unreachable!("{f}"),
            })
        };
        let system = || trust.system.clone();
        let Ok((cfg, tls_connect)) = p.build_with("t", None, &lookup, &system) else {
            return Invalid;
        };
        let server = tokio::spawn(serve_one(listener, tls));
        let client = tokio::time::timeout(Duration::from_secs(10), cfg.connect(tls_connect)).await;
        assert!(client.is_ok(), "{conn} {mode:?}: the client did not finish");
        drop(client);
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .unwrap_or_else(|_| panic!("{conn} {mode:?}: the server did not finish"))
            .unwrap()
    }

    async fn row(conn: &str, tls: Option<Arc<rustls::ServerConfig>>, trust: &Trust) -> Vec<Seen> {
        let mut out = Vec::new();
        for m in MODES {
            out.push(seen(conn, m, tls.clone(), trust).await);
        }
        out
    }

    #[tokio::test]
    async fn sslmode_table() {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str, pem: &str| {
            let f = dir.path().join(name);
            std::fs::write(&f, pem).unwrap();
            f
        };
        let trusted = ca("trusted CA");
        let other = ca("other CA");
        let rds = ca("RDS CA");
        let supabase = ca("Supabase CA");
        let system = ca("system store CA");
        let trusted_pem = file("trusted.pem", &trusted.pem).to_string_lossy().into_owned();
        let other_pem = file("other.pem", &other.pem).to_string_lossy().into_owned();
        let trust = Trust {
            rds: file("rds.pem", &rds.pem),
            supabase: file("supabase.pem", &supabase.pem),
            system: vec![system.cert.der().clone()],
        };
        // provider bundle files that exist but give no certificate
        let broken = Trust {
            rds: file("empty.pem", ""),
            supabase: file(
                "bad.pem",
                "-----BEGIN CERTIFICATE-----\nnot base64\n-----END CERTIFICATE-----\n",
            ),
            system: trust.system.clone(),
        };
        let local = "host=localhost hostaddr=127.0.0.1";
        let with_root = |root: &str| format!("{local} sslrootcert={root}");
        let rds_host = "x.c1.us-east-1.rds.amazonaws.com";
        let sb_host = "db.abc.supabase.co";
        let at = |host: &str| format!("host={host} hostaddr=127.0.0.1");
        // a Supabase direct host with no server, then an RDS host with the server
        let sb_then_rds = format!(
            "host={sb_host},{rds_host} hostaddr=127.0.0.1,127.0.0.1 port={},PORT",
            closed_port()
        );
        // an RDS host with the server, then a Supabase direct host with no server
        let rds_then_sb = format!(
            "host={rds_host},{sb_host} hostaddr=127.0.0.1,127.0.0.1 port=PORT,{}",
            closed_port()
        );
        //                     unset    disable allow    prefer   require  verify-ca verify-full
        let cases: Vec<(&str, Vec<Seen>, Vec<Seen>)> = vec![
            (
                "server without TLS",
                row(&with_root(&trusted_pem), None, &trust).await,
                vec![Plain, Plain, Plain, Plain, Refused, Refused, Refused],
            ),
            (
                "certificate from an unknown CA, no sslrootcert",
                row(local, Some(server_tls(&other, &["localhost"])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Invalid, Refused],
            ),
            (
                "certificate from an unknown CA, sslrootcert names another CA",
                row(
                    &with_root(&trusted_pem),
                    Some(server_tls(&other, &["localhost"])),
                    &trust,
                )
                .await,
                vec![Tls, Plain, Tls, Tls, Refused, Refused, Refused],
            ),
            (
                "trusted CA, right name",
                row(
                    &with_root(&trusted_pem),
                    Some(server_tls(&trusted, &["localhost"])),
                    &trust,
                )
                .await,
                vec![Tls, Plain, Tls, Tls, Tls, Tls, Tls],
            ),
            (
                "trusted CA, wrong name",
                row(
                    &with_root(&trusted_pem),
                    Some(server_tls(&trusted, &["other.invalid"])),
                    &trust,
                )
                .await,
                vec![Tls, Plain, Tls, Tls, Tls, Tls, Refused],
            ),
            (
                "IP host, certificate with that IP address",
                row(
                    &format!("host=127.0.0.1 sslrootcert={trusted_pem}"),
                    Some(server_tls(&trusted, &["127.0.0.1"])),
                    &trust,
                )
                .await,
                vec![Tls, Plain, Tls, Tls, Tls, Tls, Tls],
            ),
            (
                "IP host, certificate without that IP address",
                row(
                    &format!("host=127.0.0.1 sslrootcert={trusted_pem}"),
                    Some(server_tls(&trusted, &["localhost"])),
                    &trust,
                )
                .await,
                vec![Tls, Plain, Tls, Tls, Tls, Tls, Refused],
            ),
            (
                "certificate from a system store CA, no sslrootcert",
                row(local, Some(server_tls(&system, &["localhost"])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Invalid, Tls],
            ),
            (
                "RDS host, certificate from the RDS CA",
                row(&at(rds_host), Some(server_tls(&rds, &[rds_host])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Tls, Tls],
            ),
            (
                "RDS host, certificate from the Supabase CA",
                row(&at(rds_host), Some(server_tls(&supabase, &[rds_host])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Refused, Refused],
            ),
            (
                "Supabase direct host, certificate from the Supabase CA",
                row(&at(sb_host), Some(server_tls(&supabase, &[sb_host])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Tls, Tls],
            ),
            (
                "Supabase direct host, certificate from the RDS CA",
                row(&at(sb_host), Some(server_tls(&rds, &[sb_host])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Refused, Refused],
            ),
            (
                "provider host, certificate from a system store CA: verify-full only",
                row(&at(rds_host), Some(server_tls(&system, &[rds_host])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Refused, Tls],
            ),
            (
                "provider host, sslrootcert names another CA: sslrootcert wins",
                row(
                    &format!("{} sslrootcert={other_pem}", at(sb_host)),
                    Some(server_tls(&supabase, &[sb_host])),
                    &trust,
                )
                .await,
                vec![Tls, Plain, Tls, Tls, Refused, Refused, Refused],
            ),
            (
                "RDS host, empty provider bundle, certificate from a system store CA",
                row(&at(rds_host), Some(server_tls(&system, &[rds_host])), &broken).await,
                vec![Tls, Plain, Tls, Tls, Tls, Invalid, Tls],
            ),
            (
                "Supabase direct host, bad provider bundle, certificate from a system store CA",
                row(&at(sb_host), Some(server_tls(&system, &[sb_host])), &broken).await,
                vec![Tls, Plain, Tls, Tls, Tls, Invalid, Tls],
            ),
            (
                "Supabase direct host down, then RDS host, certificate from the RDS CA",
                row(&sb_then_rds, Some(server_tls(&rds, &[rds_host])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Tls, Tls],
            ),
            (
                "Supabase direct host down, then RDS host, certificate from the Supabase CA",
                row(&sb_then_rds, Some(server_tls(&supabase, &[rds_host])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Refused, Refused],
            ),
            (
                "RDS host, then Supabase direct host down, certificate from the RDS CA",
                row(&rds_then_sb, Some(server_tls(&rds, &[rds_host])), &trust).await,
                vec![Tls, Plain, Tls, Tls, Tls, Tls, Tls],
            ),
            (
                "RDS host and another host, no sslrootcert",
                row(
                    &format!("host={rds_host},localhost hostaddr=127.0.0.1,127.0.0.1"),
                    Some(server_tls(&rds, &[rds_host])),
                    &trust,
                )
                .await,
                vec![Tls, Plain, Tls, Tls, Tls, Invalid, Tls],
            ),
        ];
        let wrong: Vec<String> = cases
            .iter()
            .filter(|(_, got, want)| got != want)
            .map(|(name, got, want)| format!("{name}:\n  got  {got:?}\n  want {want:?}"))
            .collect();
        assert!(wrong.is_empty(), "modes {MODES:?}\n{}", wrong.join("\n"));
    }

    #[tokio::test]
    async fn min_sslmode_promotion_verifies_against_the_provider_bundle_only() {
        let dir = tempfile::tempdir().unwrap();
        let rds = ca("RDS CA");
        let other = ca("other CA");
        let bundle = dir.path().join("rds.pem");
        std::fs::write(&bundle, &rds.pem).unwrap();
        // the home directory has a root.crt of another CA
        std::fs::create_dir(dir.path().join(".postgresql")).unwrap();
        std::fs::write(dir.path().join(".postgresql/root.crt"), &other.pem).unwrap();
        let rds_host = "x.c1.us-east-1.rds.amazonaws.com";
        let mut got = Vec::new();
        for signer in [&rds, &other] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let mut p = ConnParams::parse(&format!(
                "host={rds_host} hostaddr=127.0.0.1 port={port} user=u dbname=d connect_timeout=5"
            ))
            .unwrap();
            apply_min_sslmode(&mut p, Some("require")).unwrap();
            assert_eq!(
                (p.get("sslmode"), p.get("sslrootcert")),
                (Some("verify-full"), Some(RDS_CA))
            );
            // the shipped bundle path, with the test file in its place
            p.set("sslrootcert", bundle.to_string_lossy());
            let (cfg, tls) = p.build_with("t", Some(dir.path()), &|_| None, &Vec::new).unwrap();
            let server = tokio::spawn(serve_one(listener, Some(server_tls(signer, &[rds_host]))));
            let client = tokio::time::timeout(Duration::from_secs(10), cfg.connect(tls)).await;
            assert!(client.is_ok(), "the client did not finish");
            drop(client);
            got.push(
                tokio::time::timeout(Duration::from_secs(10), server)
                    .await
                    .expect("the server did not finish")
                    .unwrap(),
            );
        }
        assert_eq!(got, vec![Tls, Refused], "RDS CA, then the root.crt CA");
    }

    #[test]
    fn missing_provider_bundle() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("rds.pem");
        let lookup = |_: &str| Some(missing.clone());
        let system = ca("system store CA").cert.der().clone();
        let p = |m: &str| ConnParams::parse(&format!("host=x.c1.us-east-1.rds.amazonaws.com sslmode={m}")).unwrap();
        // verify-ca: an error that names the file and the fix
        let e = p("verify-ca")
            .build_with("t", None, &lookup, &|| vec![system.clone()])
            .err()
            .expect("an error")
            .to_string();
        assert!(e.contains(&missing.to_string_lossy().into_owned()), "{e}");
        assert!(e.contains("sslrootcert=<file>"), "{e}");
        // verify-full: the system store, and the skipped file is logged
        let (_, tls) = p("verify-full")
            .build_with("t", None, &lookup, &|| vec![system.clone()])
            .unwrap();
        assert_eq!(tls.verify, Verify::Full);
        assert!(SKIPPED_BUNDLES.lock().unwrap().contains(&missing), "not logged");
    }

    #[tokio::test]
    async fn unverified_tls_is_reported_once_per_target() {
        // connect() reports the target (before it connects): it is then quiet, another is not
        let target = format!("host=127.0.0.1 port={} user=u dbname=d sslmode=require", closed_port());
        let r = tokio::time::timeout(Duration::from_secs(10), connect(&target, "t")).await;
        assert!(r.expect("connect() did not finish").is_err(), "no server on that port");
        let p = ConnParams::parse(&target).unwrap().resolve(&process_env).unwrap();
        assert_eq!(
            unverified_tls_warning(&p, Verify::None),
            None,
            "connect() did not report it"
        );
        let mut other = p.clone();
        other.set("user", "other-u");
        assert!(unverified_tls_warning(&other, Verify::None).is_some());
        let warn = |s: &str| {
            let p = ConnParams::parse(s).unwrap();
            let verify = p.build("t", None).unwrap().1.verify;
            unverified_tls_warning(&p, verify)
        };
        let secret = "password=s3cret user=mon";
        for (mode, says) in [
            (
                "",
                "does not verify the server certificate and can fall back to an unencrypted",
            ),
            (
                "sslmode=allow",
                "does not verify the server certificate and can fall back to an unencrypted",
            ),
            (
                "sslmode=prefer",
                "does not verify the server certificate and can fall back to an unencrypted",
            ),
            ("sslmode=require", "does not verify the server certificate;"),
            ("sslmode=disable", "the connection is not encrypted;"),
        ] {
            let host = format!("warn{}.example", mode.replace('=', "-"));
            let w = warn(&format!("host={host} port=5433 dbname=a {secret} {mode}"))
                .unwrap_or_else(|| panic!("{mode:?}: no warning"));
            assert!(w.contains(&format!("{host}:5433")), "{w}");
            assert!(w.contains(says), "{w}");
            assert!(w.contains("set sslmode=verify-full"), "{w}");
            assert!(!w.contains("s3cret") && !w.contains("mon"), "{w}");
            assert_eq!(
                warn(&format!("host={host} port=5433 dbname=a {secret} {mode}")),
                None,
                "the next connect stays quiet"
            );
            assert_eq!(
                warn(&format!("host={host} port=5433 dbname=b {secret} {mode}")),
                None,
                "another database of that server"
            );
        }
        // another sslmode or user on the same server is another target
        assert!(warn("host=two.example sslmode=require").is_some());
        assert!(warn("host=two.example sslmode=prefer").is_some());
        assert!(warn("host=two.example sslmode=prefer user=other").is_some());
        // no port: the default port
        let w = warn("host=noport.example sslmode=require").unwrap();
        assert!(w.contains("noport.example:5432:"), "{w}");
        // verified, or a Unix socket: no warning
        for mode in ["sslmode=verify-full", "sslmode=verify-full sslrootcert=system"] {
            let host = format!("quiet-{}.example", mode.len());
            assert_eq!(warn(&format!("host={host} {mode}")), None, "{mode}");
        }
        assert_eq!(warn("host=/var/run/postgresql"), None, "a Unix socket");
        assert_eq!(warn("host=/var/run/postgresql sslmode=disable"), None, "a Unix socket");
    }

    #[test]
    fn a_host_that_is_not_a_host_name_is_not_logged() {
        // a connection URL put into PGHOST by mistake; with a comma in the password, the
        // middle part is a valid host name
        for (i, url) in [
            "postgresql://mon:s3cret@db.example.com/app",
            "postgresql://mon:prefix,s3cret-token,suffix@db.example/app",
        ]
        .into_iter()
        .enumerate()
        {
            let env = |k: &str| (k == "PGHOST").then(|| url.to_string());
            for s in [
                "dbname=app sslmode=require",
                "dbname=app sslmode=prefer pool_max_conns=4",
            ] {
                let p = ConnParams::parse(s).unwrap().resolve(&env).unwrap();
                let verify = p.build("t", None).unwrap().1.verify;
                let lines = [unverified_tls_warning(&p, verify).expect("a warning"), p.redacted()];
                for l in lines {
                    // the line is not printed: it can hold the secret
                    assert!(
                        !l.contains("s3cret") && !l.contains("mon:"),
                        "url {i}: a secret in the line"
                    );
                    assert_eq!(l.matches("<invalid host>").count(), 1, "url {i}: one placeholder");
                    assert!(!l.contains(','), "url {i}: no part of the host field");
                }
            }
        }
        // host names, IP addresses and socket directories are shown
        for h in ["db.example.com", "target-db", "10.0.0.1", "::1", "/var/run/postgresql"] {
            let p = ConnParams::parse(&format!("host={h} port=6432 dbname=d")).unwrap();
            assert_eq!(p.redacted(), format!("{h}:6432/d"));
        }
    }

    #[test]
    fn password_url_validation_guards_against_ssrf() {
        assert!(validate_password_url("http://instance-jobs:9188/supabase/db-token").is_ok());
        assert!(validate_password_url("http://127.0.0.1:9188/supabase/db-token").is_ok());
        assert!(validate_password_url("http://localhost:9188/supabase/db-token").is_ok());
        assert!(validate_password_url("https://internal.example.com/token").is_ok());
        assert!(validate_password_url("http://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_password_url("http://example.com/token").is_err());
        assert!(validate_password_url("http://user:pass@127.0.0.1:9188/token").is_err());
        assert!(validate_password_url("file:///etc/passwd").is_err());
    }

    #[test]
    fn password_request_scopes_authorization_to_internal_hosts() {
        for (url, trusted) in [
            ("https://attacker.tld/token", false),
            ("https://instance-jobs.attacker.tld/token", false),
            ("http://instance-jobs:9188/supabase/db-token", true),
            ("http://127.0.0.1:9188/token", true),
            ("https://LOCALHOST./token", true),
            ("http://[::1]/token", true),
        ] {
            let req = password_request(url, true, Some("secret")).unwrap().build().unwrap();
            let header = req.headers().get("authorization").map(|v| v.to_str().unwrap());
            assert_eq!(header, trusted.then_some("Bearer secret"), "{url}");
        }
    }

    #[test]
    fn supavisor_auth_errors() {
        let refresh = Some(AuthFailure::Refresh);
        for code in ["28P01", "28000"] {
            assert_eq!(classify_auth_failure(code, "login failed"), refresh);
            assert_eq!(
                classify_auth_failure(code, "circuit breaker: authentication failed"),
                None
            );
        }
        for msg in [
            "authentication failed",
            "invalid",
            "token rejected",
            "UNAUTHORIZED",
            "JWT",
            "expired",
            "access denied",
        ] {
            assert_eq!(classify_auth_failure("XX000", msg), refresh, "{msg}");
        }
        for msg in [
            "circuit breaker: token expired",
            "max client connections: authentication failed",
            "tenant unavailable",
        ] {
            assert_eq!(classify_auth_failure("XX000", msg), None, "{msg}");
        }
        assert_eq!(classify_auth_failure("42601", "invalid syntax"), None);
    }

    /// The messages of https://supabase.com/docs/guides/platform/database-token-access,
    /// under the SQLSTATEs that would otherwise mean "refresh".
    #[test]
    fn supavisor_token_errors_by_class() {
        let throttled = [
            "Too many authentication failures from 203.0.113.7, new connections are temporarily blocked",
            "too many authentication failures",
            "failed to reach JIT provider for user \"postgresai_user_1.ref\"",
            "authentication failed (EJITREQUESTFAILED)",
        ];
        let setup = [
            (
                "JIT authentication is not enabled for user \"postgresai_user_1.ref\"",
                "Database Token Access is not enabled",
            ),
            ("(EAUTHQUERY) unsupported or invalid secret format", "jit=true"),
            (
                "SSL connection is required for user \"postgresai_user_1.ref\"",
                "sslmode=require",
            ),
        ];
        let refresh = [
            "password authentication failed for user \"postgresai_user_1.ref\"",
            "PAM authentication failed for user \"postgresai_user_1.ref\"",
            "Authentication credentials are invalid. Please reconnect with fresh credentials",
        ];
        for code in ["28P01", "28000", "XX000", "08P01"] {
            for msg in throttled {
                assert!(
                    matches!(classify_auth_failure(code, msg), Some(AuthFailure::Throttled(_))),
                    "{code} {msg}"
                );
            }
            for (msg, cause) in setup {
                match classify_auth_failure(code, msg) {
                    Some(AuthFailure::Setup(why)) => assert!(why.contains(cause), "{code} {msg}: {why}"),
                    other => panic!("{code} {msg}: {other:?}"),
                }
            }
            for msg in refresh {
                assert_eq!(
                    classify_auth_failure(code, msg),
                    Some(AuthFailure::Refresh),
                    "{code} {msg}"
                );
            }
        }
        // the cause is named for the rate limit apart from the IP block
        assert_eq!(
            classify_auth_failure("XX000", "failed to reach JIT provider for user"),
            Some(AuthFailure::Throttled(JIT_RATE_LIMIT))
        );
        assert_eq!(
            classify_auth_failure("XX000", "new connections are temporarily blocked"),
            Some(AuthFailure::Throttled(POOLER_BLOCKED))
        );
        // a block reported by the circuit breaker is still a block
        assert!(matches!(
            classify_auth_failure("XX000", "circuit breaker: new connections are temporarily blocked"),
            Some(AuthFailure::Throttled(_))
        ));
    }

    #[tokio::test]
    async fn fetch_password_sends_bearer_and_refresh_param() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for expected_path in ["/supabase/db-token", "/supabase/db-token?refresh=1"] {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.starts_with(&format!("GET {expected_path} HTTP/")), "req={req}");
                assert!(
                    req.to_ascii_lowercase()
                        .contains("authorization: bearer test-secret-123"),
                    "missing bearer: {req}"
                );
                let body = if expected_path.contains("refresh=1") {
                    r#"{"token":"tok_rotated"}"#
                } else {
                    r#"{"token":"tok_initial"}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });
        let url = format!("http://{addr}/supabase/db-token");
        let t1 = fetch_password(&url, false, Some("test-secret-123")).await.unwrap();
        assert_eq!(t1, "tok_initial");
        let t2 = fetch_password(&url, true, Some("test-secret-123")).await.unwrap();
        assert_eq!(t2, "tok_rotated");
        server.await.unwrap();
    }
}
