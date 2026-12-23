//! Metric collector: runs metrics.yml SQL with pgwatch semantics and emits samples with the
//! names and labels pgwatch's Prometheus sink produces.
use crate::config::{CollectorCfg, Config, Source};
use crate::metricdefs::{prom_name, Scheduled};
use crate::model::*;
use crate::pgconn::AuthFailure;
use crate::store::Shared;
use crate::Msg;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::sync::{mpsc, watch, OwnedSemaphorePermit, Semaphore};
use tokio_postgres::types::{FromSql, Type};
use tokio_postgres::Client;

/// A Postgres value decoded the way pgwatch v3.7 sees it: pgx v5 decodes each column to a Go
/// value and the Prometheus sink keeps int/int32/int64/float32/float64 and bool as samples,
/// strings as labels (whatever their length), and skips every other Go type. `tag_` columns
/// of any type become labels, formatted with Go's `%v`.
///
/// Per Postgres type (pgx v5 default type map):
/// - int4, int8, float4, float8, bool: samples; numeric (pgtype.Numeric): skipped unless
///   collector.drop_numeric is off.
/// - int2 (Go int16), oid, xid (uint32), xid8 (uint64): not samples; numbers as tags.
/// - text, varchar, name, bpchar, unknown: labels.
/// - pg_lsn: not in pgx's type map, so pgx reads it as text (`0/16B3748`): a label, as in
///   pgwatch.
/// - timestamptz, timestamp, date (Go time.Time): not samples; as tags Go's time format in
///   UTC (`2024-01-02 03:04:05.123456 +0000 UTC`), as pgwatch in a UTC container prints it.
/// - Everything else (reg* types, json, arrays, intervals, ...): not samples; as tags the raw
///   value. Outside tags, metrics.yml returns one only in columns nothing reads (the UNREAD list
///   of tests/collector_pg.rs metric_columns_are_stored, e.g. a jsonb column).
#[derive(Debug, Clone)]
pub enum PgVal {
    Null,
    Int(i64),
    Float(f64),
    Bool(bool),
    Numeric(f64),
    Text(String),
    /// Types pgwatch's sink never turns into a series; the string is used only when the
    /// column is a `tag_`.
    Other(String),
}

/// Go's `time.Time` `%v` format for a UTC time given in microseconds since 1970-01-01.
pub fn go_time_utc(micros: i64) -> String {
    let secs = micros.div_euclid(1_000_000);
    let frac = micros.rem_euclid(1_000_000);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    // civil_from_days (H. Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let mut out = format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}",
        sod / 3600,
        sod / 60 % 60,
        sod % 60
    );
    if frac != 0 {
        out.push_str(format!(".{frac:06}").trim_end_matches('0'));
    }
    out.push_str(" +0000 UTC");
    out
}

/// Go's `%v` for a float64 (`strconv` 'g' with the shortest representation: exponent form
/// below 1e-4 and from 1e6, e.g. `1.5e+06`).
pub fn go_float(v: f64) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "+Inf".into() } else { "-Inf".into() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let e = format!("{v:e}"); // shortest round-trip digits, e.g. 1.5e-7
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if !(-4..6).contains(&exp) {
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        format!("{v}")
    }
}

fn decode_numeric(raw: &[u8]) -> f64 {
    if raw.len() < 8 {
        return f64::NAN;
    }
    let nd = i16::from_be_bytes([raw[0], raw[1]]) as usize;
    let weight = i16::from_be_bytes([raw[2], raw[3]]) as i32;
    let sign = u16::from_be_bytes([raw[4], raw[5]]);
    if sign == 0xC000 {
        return f64::NAN;
    }
    if sign == 0xD000 {
        return f64::INFINITY;
    }
    if sign == 0xF000 {
        return f64::NEG_INFINITY;
    }
    let mut v = 0f64;
    for i in 0..nd {
        let o = 8 + i * 2;
        if o + 2 > raw.len() {
            break;
        }
        let d = i16::from_be_bytes([raw[o], raw[o + 1]]) as f64;
        v += d * 10000f64.powi(weight - i as i32);
    }
    if sign == 0x4000 {
        -v
    } else {
        v
    }
}

impl<'a> FromSql<'a> for PgVal {
    fn from_sql(ty: &Type, raw: &'a [u8]) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        Ok(match *ty {
            Type::INT2 => PgVal::Other(i16::from_sql(ty, raw)?.to_string()),
            Type::INT4 => PgVal::Int(i32::from_sql(ty, raw)? as i64),
            Type::INT8 => PgVal::Int(i64::from_sql(ty, raw)?),
            Type::FLOAT4 => PgVal::Float(f32::from_sql(ty, raw)? as f64),
            Type::FLOAT8 => PgVal::Float(f64::from_sql(ty, raw)?),
            Type::BOOL => PgVal::Bool(bool::from_sql(ty, raw)?),
            Type::NUMERIC => PgVal::Numeric(decode_numeric(raw)),
            Type::TEXT | Type::VARCHAR | Type::NAME | Type::BPCHAR | Type::UNKNOWN => {
                PgVal::Text(String::from_utf8_lossy(raw).into_owned())
            }
            Type::OID | Type::XID | Type::REGCLASS | Type::REGPROC | Type::REGTYPE => PgVal::Other(
                u32::from_sql(&Type::OID, raw)
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
            ),
            Type::XID8 => PgVal::Other(if raw.len() == 8 {
                u64::from_be_bytes(raw.try_into().unwrap()).to_string()
            } else {
                String::new()
            }),
            Type::PG_LSN if raw.len() == 8 => {
                let v = u64::from_be_bytes(raw.try_into().unwrap());
                PgVal::Text(format!("{:X}/{:X}", v >> 32, v & 0xffff_ffff))
            }
            Type::TIMESTAMPTZ | Type::TIMESTAMP if raw.len() == 8 => {
                let us = i64::from_be_bytes(raw.try_into().unwrap());
                PgVal::Other(match us {
                    i64::MAX => "infinity".into(),
                    i64::MIN => "-infinity".into(),
                    // Postgres counts from 2000-01-01
                    us => go_time_utc(us + 946_684_800_000_000),
                })
            }
            Type::DATE if raw.len() == 4 => {
                let d = i32::from_be_bytes(raw.try_into().unwrap()) as i64;
                PgVal::Other(go_time_utc((d + 10_957) * 86_400_000_000))
            }
            _ => PgVal::Other(String::from_utf8_lossy(raw).into_owned()),
        })
    }
    fn from_sql_null(_: &Type) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        Ok(PgVal::Null)
    }
    fn accepts(_: &Type) -> bool {
        true
    }
}

impl PgVal {
    fn as_label(&self) -> Option<String> {
        match self {
            PgVal::Null => None,
            PgVal::Int(v) => Some(v.to_string()),
            PgVal::Float(v) | PgVal::Numeric(v) => Some(go_float(*v)),
            PgVal::Bool(b) => Some(b.to_string()),
            PgVal::Text(s) | PgVal::Other(s) => (!s.is_empty()).then(|| s.clone()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NodeInfo {
    pub major: u32,
    pub in_recovery: bool,
    pub sys_id: String,
}

pub const APPLICATION_NAME: &str = "pgai-mon";

/// Connect (libpq-style string, TLS per sslmode: pgconn.rs) and apply the session settings.
pub async fn connect(conn_str: &str, cc: &CollectorCfg) -> anyhow::Result<Client> {
    connect_with_password(conn_str, cc, None).await
}

async fn connect_with_password(
    conn_str: &str,
    cc: &CollectorCfg,
    password_override: Option<&str>,
) -> anyhow::Result<Client> {
    let client = crate::pgconn::connect_with_password(conn_str, APPLICATION_NAME, password_override).await?;
    setup_session(&client, cc).await?;
    Ok(client)
}

const PG_STATISTIC_FALLBACK: &str =
    "(select schemaname, tablename, attname, null_frac, avg_width, inherited from pg_catalog.pg_stats where not inherited)";

/// Rewrite `join postgres_ai.pg_statistic` to a `pg_catalog.pg_stats WHERE NOT inherited`
/// subquery when `postgres_ai.pg_statistic` is absent or unreadable (e.g. Supabase Database
/// Token Access without `prepare-db`, or a pre-existing schema lacking EXECUTE).
pub(crate) fn rewrite_pg_statistic_fallback(sql: &str) -> String {
    sql.replace(
        "join postgres_ai.pg_statistic",
        &format!("join {PG_STATISTIC_FALLBACK}"),
    )
}

/// Session settings for monitoring a production database, in one round trip:
/// read-only transactions, a lock_timeout, a pinned search_path and the default
/// statement_timeout (every job sets its own before it runs, see `set_timeout`).
pub async fn setup_session(c: &Client, cc: &CollectorCfg) -> anyhow::Result<()> {
    let sql = "select pg_catalog.set_config('default_transaction_read_only', 'on', false), \
         pg_catalog.set_config('lock_timeout', $1, false), \
         pg_catalog.set_config('statement_timeout', $2, false), \
         pg_catalog.set_config('application_name', $3, false), \
         pg_catalog.set_config('search_path', coalesce($4, 'pg_catalog' || coalesce(( \
             select ', ' || pg_catalog.string_agg(pg_catalog.quote_ident(nspname), ', ' order by nspname) \
             from (select distinct n.nspname::text as nspname from pg_catalog.pg_extension e \
                   join pg_catalog.pg_namespace n on n.oid = e.extnamespace \
                   where n.nspname not in ('pg_catalog', 'public')) s), '') || ', public'), false)";
    let lock = format!("{}ms", cc.lock_timeout_ms);
    let st = format!("{}s", cc.default_statement_timeout_s);
    c.query_one(sql, &[&lock, &st, &APPLICATION_NAME, &cc.search_path])
        .await?;
    // Apply separately so a proxy rejecting this optional GUC cannot break session setup.
    let _ = c.batch_execute("SET jit = off").await;
    Ok(())
}

/// The statement_timeout a connection was last set to (a SET only when it changes).
pub async fn set_timeout(c: &Client, cur: &mut u64, secs: u64) -> anyhow::Result<()> {
    if *cur != secs {
        c.batch_execute(&format!("set statement_timeout = '{secs}s'")).await?;
        *cur = secs;
    }
    Ok(())
}

/// Run one query in a read-only transaction and fetch at most `cap` rows. The rows come
/// through a portal with a row limit, so the server stops at the cap instead of the client
/// buffering the whole result. Returns the rows and whether more were left unread.
pub async fn query_capped(
    c: &mut Client,
    sql: &str,
    params: &[&(dyn tokio_postgres::types::ToSql + Sync)],
    cap: usize,
) -> anyhow::Result<(Vec<tokio_postgres::Row>, bool)> {
    let tx = c.build_transaction().read_only(true).start().await?;
    let portal = tx.bind(sql, params).await?;
    let limit = cap.saturating_add(1).min(i32::MAX as usize) as i32;
    let mut rows = tx.query_portal(&portal, limit).await?;
    let cut = rows.len() > cap;
    rows.truncate(cap);
    drop(portal);
    tx.commit().await?;
    Ok((rows, cut))
}

/// Connection string for another database on the same node (key=value form; every other
/// option, TLS included, kept).
pub fn conn_str_for_db(base: &str, db: &str) -> anyhow::Result<String> {
    Ok(crate::pgconn::ConnParams::parse(base)?.with_dbname(db).to_kv_string())
}

pub async fn node_info(c: &Client) -> anyhow::Result<NodeInfo> {
    let r = c
        .query_one(
            // pg_control_system() needs EXECUTE (superuser or an explicit grant): without it
            // sys_id is empty instead of the source failing.
            "select pg_catalog.current_setting('server_version_num')::int, pg_catalog.pg_is_in_recovery(), \
             case when pg_catalog.has_function_privilege('pg_catalog.pg_control_system()', 'execute') \
             then (select system_identifier::text from pg_catalog.pg_control_system()) end",
            &[],
        )
        .await?;
    let num: i32 = r.get(0);
    Ok(NodeInfo {
        major: (num / 10000) as u32,
        in_recovery: r.get(1),
        sys_id: r.get::<_, Option<String>>(2).unwrap_or_default(),
    })
}

/// The `up{job, instance}` series a Prometheus scrape of pgwatch writes, for a source with
/// `scrape_labels`: (series id, metric, labels). Only the scrape labels, as Prometheus's
/// target labels. None without a `job` label (nothing to stand in for).
pub fn up_series(scrape_labels: &BTreeMap<String, String>) -> Option<(u64, String, Vec<(String, String)>)> {
    if !scrape_labels.contains_key("job") {
        return None;
    }
    let labels: Vec<(String, String)> = scrape_labels.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    Some((series_id("up", &labels), "up".to_string(), labels))
}

/// The interval of the shortest-interval metric this worker runs (wait_events, 15 s, in the
/// full preset): the `up` interval when the list has no wait_events (up_driver). Panels that
/// divide by `sum_over_time(up[i])` (Active session history: wait-event samples per scrape)
/// get one `up` per collection of their numerator, as one VictoriaMetrics scrape per pgwatch
/// collection gives.
pub fn up_interval_s(metrics: &[Scheduled]) -> Option<u64> {
    metrics.iter().map(|m| m.interval_s).filter(|&i| i > 0).min()
}

/// The metric whose collection `up` reports on: wait_events when the list has it (the
/// Active session history numerator), else the first by name with the `up` interval.
/// (name, its interval in s).
pub fn up_driver(metrics: &[Scheduled]) -> Option<(String, u64)> {
    if let Some(m) = metrics.iter().find(|m| m.name == "wait_events" && m.interval_s > 0) {
        return Some((m.name.clone(), m.interval_s));
    }
    let i = up_interval_s(metrics)?;
    let m = metrics
        .iter()
        .filter(|m| m.interval_s == i)
        .min_by(|a, b| a.name.cmp(&b.name))?;
    Some((m.name.clone(), i))
}

/// The `up` sample for a driver's job status: none while it has never finished a run, 1
/// when its last success is at most 1.5 intervals old, else 0 (it fails, hangs or is
/// skipped), as a failed Prometheus scrape writes 0.
pub fn up_value(last_success_ms: Option<i64>, runs: u64, now_ms: i64, interval_s: u64) -> Option<f64> {
    if runs == 0 {
        return None;
    }
    let limit_ms = interval_s.max(1) as i64 * 1500;
    Some(match last_success_ms {
        Some(t) if now_ms - t <= limit_ms => 1.0,
        _ => 0.0,
    })
}

/// Sends what the collector produces to the store thread.
#[derive(Clone)]
pub struct Emitter {
    pub shared: Shared,
    pub tx: mpsc::Sender<Msg>,
    pub cfg: CollectorCfg,
}

impl Emitter {
    pub fn new(shared: Shared, tx: mpsc::Sender<Msg>, cfg: CollectorCfg) -> Self {
        Self { shared, tx, cfg }
    }

    /// Register new series, then send the samples. Series first, so the WAL never holds a
    /// sample whose series is unknown.
    pub async fn emit(&self, defs: Vec<(u64, String, Vec<(String, String)>)>, ts: i64, vals: Vec<(u64, f64)>) {
        let ids = defs.iter().flat_map(|(_, _, labels)| labels);
        let ids: Vec<i64> = ids
            .filter(|(n, _)| n.ends_with("queryid") || n.ends_with("query_id"))
            .filter_map(|(_, v)| v.parse().ok())
            .collect();
        if !ids.is_empty() {
            self.shared.charted_queries.lock().unwrap().extend(ids);
        }
        let mut new = Vec::new();
        {
            let mut k = self.shared.known_series.lock().unwrap();
            let day = day_of(ts);
            if k.len() > 100_000 && k.iter().any(|(d, _)| *d < day - 1) {
                k.retain(|(d, _)| *d >= day - 1); // older days are never written again
            }
            for (id, metric, labels) in defs {
                if k.insert((day, id)) {
                    new.push(SeriesDef {
                        series_id: id,
                        metric,
                        labels,
                        first_seen: ts,
                    });
                }
            }
        }
        if !new.is_empty() && self.tx.send(Msg::Rec(Record::Series(new))).await.is_err() {
            return; // store thread gone: the process is shutting down
        }
        if !vals.is_empty() {
            let s = vals
                .into_iter()
                .map(|(series_id, value)| Sample { series_id, ts, value })
                .collect();
            let _ = self.tx.send(Msg::Rec(Record::Samples(s))).await;
        }
    }
}

/// What one metric keeps between its runs.
#[derive(Debug, Default)]
pub struct MetricState {
    /// Series of the previous successful run (for staleness markers).
    pub prev: HashSet<u64>,
    /// Series cut over max_series_per_query so far (pgai_mon_series_cut_total).
    pub cut: u64,
    /// Runs whose result hit max_rows_per_query (pgai_mon_rows_cut_total).
    pub rows_cut: u64,
    /// Series of the previous successful run with their values, kept only for a metric with
    /// `null_rows_keep_last` (see carried_series).
    pub last: HashMap<u64, LastSeries>,
}

/// A series of a metric's previous run: what carried_series repeats.
#[derive(Debug, Clone, PartialEq)]
pub struct LastSeries {
    pub metric: String,
    pub labels: Vec<(String, String)>,
    pub value: f64,
}

/// A NULL row: it has at least one column that is neither the
/// timestamp nor a tag, and every such column is NULL (what `null_rows_keep_last` repeats).
pub fn is_null_row(cols: &[(&str, PgVal)]) -> bool {
    let mut values = cols
        .iter()
        .filter(|(n, _)| *n != "epoch_ns" && !n.starts_with("tag_"))
        .peekable();
    values.peek().is_some() && values.all(|(_, v)| matches!(v, PgVal::Null))
}

/// `null_rows_keep_last`: the series of the previous run to write again in this run, for the
/// run's NULL rows (an object that exists but could not be read, e.g. a table under an
/// AccessExclusiveLock). A previous series is repeated when this run did not write it and its
/// labels include every label of one NULL row (the row's other tags, e.g. a size class computed
/// from the value it could not read, are NULL and so not among them). A NULL row with no
/// such series repeats nothing. Sorted by series id.
pub fn carried_series<'a>(
    null_rows: &[Vec<(String, String)>],
    last: &'a HashMap<u64, LastSeries>,
    cur: &HashMap<u64, f64>,
) -> Vec<(u64, &'a LastSeries)> {
    if null_rows.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(u64, &LastSeries)> = last
        .iter()
        .filter(|(id, _)| !cur.contains_key(id))
        .filter(|(_, s)| null_rows.iter().any(|row| row.iter().all(|kv| s.labels.contains(kv))))
        .map(|(id, s)| (*id, s))
        .collect();
    out.sort_by_key(|(id, _)| *id);
    out
}

/// One row turned into labels and numeric fields, the way pgwatch's Prometheus sink does it.
pub fn row_fields(
    metric: &str,
    cols: &[(&str, PgVal)],
    text_columns: &BTreeMap<String, BTreeMap<String, String>>,
    drop_numeric: bool,
    ts: &mut i64,
) -> (BTreeMap<String, String>, Vec<(String, f64)>) {
    let mut labels: BTreeMap<String, String> = BTreeMap::new();
    let mut fields: Vec<(String, f64)> = Vec::new();
    for (name, v) in cols {
        let name = *name;
        if name == "epoch_ns" {
            if let PgVal::Int(ns) = v {
                *ts = ns / 1_000_000;
            }
            continue;
        }
        if let Some(tag) = name.strip_prefix("tag_") {
            if let Some(s) = v.as_label() {
                labels.insert(tag.to_string(), s);
            }
            continue;
        }
        match v {
            PgVal::Int(x) => fields.push((name.to_string(), *x as f64)),
            PgVal::Float(x) => fields.push((name.to_string(), *x)),
            PgVal::Bool(b) => fields.push((name.to_string(), if *b { 1.0 } else { 0.0 })),
            PgVal::Numeric(x) if !drop_numeric => fields.push((name.to_string(), *x)),
            PgVal::Text(t) => {
                let class = text_columns.get(metric).and_then(|c| c.get(name)).map(|s| s.as_str());
                if class != Some("drop") && !t.is_empty() {
                    labels.insert(name.to_string(), t.clone());
                }
            }
            _ => {}
        }
    }
    (labels, fields)
}

/// The label set of a row's series: dbname first, the row's tags, then the base labels
/// (custom tags, real_dbname, sys_id, scrape labels) override, as pgwatch orders them.
pub fn series_labels(base_labels: &[(String, String)], row: BTreeMap<String, String>) -> Vec<(String, String)> {
    let mut all: BTreeMap<String, String> = BTreeMap::new();
    all.insert(
        "dbname".into(),
        base_labels
            .iter()
            .find(|(k, _)| k == "dbname")
            .map(|(_, v)| v.clone())
            .unwrap_or_default(),
    );
    all.extend(row);
    for (k, v) in base_labels {
        if k != "dbname" {
            all.insert(k.clone(), v.clone());
        }
    }
    all.into_iter().collect()
}

/// Run one metric query and turn its rows into series/samples the pgwatch way.
pub async fn collect_metric(
    client: &mut Client,
    m: &Scheduled,
    sql: &str,
    base_labels: &[(String, String)],
    em: &Emitter,
    st: &mut MetricState,
) -> anyhow::Result<usize> {
    let t0 = std::time::Instant::now();
    let start_ms = now_ms();
    let (rows, rows_cut) = query_capped(client, sql, &[], em.cfg.max_rows_per_query).await?;
    let mut ts = start_ms;
    let storage = m.def.storage_name(&m.name).to_string();
    let mut defs = Vec::new();
    let mut vals: HashMap<u64, f64> = HashMap::new();
    let mut cut = 0u64;
    let keep_last = m.def.null_rows_keep_last;
    let mut null_rows: Vec<Vec<(String, String)>> = Vec::new();
    for row in &rows {
        let cols: Vec<(&str, PgVal)> = row
            .columns()
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name(), row.try_get(i).unwrap_or(PgVal::Null)))
            .collect();
        let (labels, fields) = row_fields(&m.name, &cols, &em.cfg.text_columns, em.cfg.drop_numeric, &mut ts);
        let labels = series_labels(base_labels, labels);
        if keep_last && is_null_row(&cols) {
            null_rows.push(labels);
            continue;
        }
        for (f, x) in fields {
            let metric = prom_name(&storage, &f);
            let id = series_id(&metric, &labels);
            if !vals.contains_key(&id) && vals.len() >= em.cfg.max_series_per_query {
                cut += 1;
                continue;
            }
            if vals.insert(id, x).is_none() {
                defs.push((id, metric, labels.clone()));
            }
        }
    }
    if keep_last {
        for (id, s) in carried_series(&null_rows, &st.last, &vals) {
            if vals.len() >= em.cfg.max_series_per_query {
                cut += 1;
                continue;
            }
            vals.insert(id, s.value);
            defs.push((id, s.metric.clone(), s.labels.clone()));
        }
        st.last = defs
            .iter()
            .map(|(id, metric, labels)| {
                let s = LastSeries {
                    metric: metric.clone(),
                    labels: labels.clone(),
                    value: vals[id],
                };
                (*id, s)
            })
            .collect();
    }
    let n = vals.len();
    // Staleness markers, as Prometheus/VictoriaMetrics scraping writes them: a series present
    // in the previous run of this metric and absent now gets one NaN sample at this run's ts.
    let cur: HashSet<u64> = vals.keys().copied().collect();
    let mut out: Vec<(u64, f64)> = vals.into_iter().collect();
    out.extend(st.prev.difference(&cur).map(|id| (*id, stale_nan())));
    st.prev = cur;
    em.emit(defs, ts, out).await;
    // Self-metrics, same label base.
    let mut selfm = Vec::new();
    let mut selfv = Vec::new();
    let mut lab: Vec<(String, String)> = base_labels.to_vec();
    lab.push(("metric".into(), m.name.clone()));
    lab.sort();
    let dur_id = series_id("pgai_mon_metric_duration_ms", &lab);
    selfm.push((dur_id, "pgai_mon_metric_duration_ms".to_string(), lab.clone()));
    selfv.push((dur_id, t0.elapsed().as_secs_f64() * 1000.0));
    if cut > 0 || st.cut > 0 {
        st.cut += cut;
        let id = series_id("pgai_mon_series_cut_total", &lab);
        selfm.push((id, "pgai_mon_series_cut_total".to_string(), lab.clone()));
        selfv.push((id, st.cut as f64));
        if cut > 0 {
            eprintln!(
                "collector: {}: cut {cut} series over the {} cap",
                m.name, em.cfg.max_series_per_query
            );
        }
    }
    if rows_cut || st.rows_cut > 0 {
        st.rows_cut += rows_cut as u64;
        let id = series_id("pgai_mon_rows_cut_total", &lab);
        selfm.push((id, "pgai_mon_rows_cut_total".to_string(), lab.clone()));
        selfv.push((id, st.rows_cut as f64));
        if rows_cut {
            eprintln!(
                "collector: {}: result cut at {} rows (collector.max_rows_per_query)",
                m.name, em.cfg.max_rows_per_query
            );
        }
    }
    em.emit(selfm, start_ms, selfv).await;
    Ok(n)
}

/// stats_reset of every cumulative-stats view the node has, plus postmaster start, as
/// `pgai_mon_stats_reset_epoch_s{view, key}`: counters' reset points without changing
/// pgwatch's label sets (a stats_reset label would split every series at each reset).
fn stats_reset_sql(major: u32, pgss: bool) -> String {
    let mut parts = vec![
        "select 'postmaster'::text as view, ''::text as key, extract(epoch from pg_postmaster_start_time())::float8 as v".to_string(),
        "select 'pg_stat_database', coalesce(datname, ''), extract(epoch from stats_reset)::float8 from pg_stat_database where stats_reset is not null".into(),
        "select 'pg_stat_bgwriter', '', extract(epoch from stats_reset)::float8 from pg_stat_bgwriter".into(),
        "select 'pg_stat_archiver', '', extract(epoch from stats_reset)::float8 from pg_stat_archiver".into(),
        "select 'pg_stat_slru', name, extract(epoch from stats_reset)::float8 from pg_stat_slru".into(),
    ];
    if major >= 14 {
        parts.push("select 'pg_stat_wal', '', extract(epoch from stats_reset)::float8 from pg_stat_wal".into());
        parts.push("select 'pg_stat_replication_slots', slot_name::text, extract(epoch from stats_reset)::float8 from pg_stat_replication_slots where stats_reset is not null".into());
        if pgss {
            parts.push("select 'pg_stat_statements_info', '', extract(epoch from stats_reset)::float8 from pg_stat_statements_info".into());
        }
    }
    if major >= 16 {
        parts.push("select 'pg_stat_io', concat_ws('/', backend_type, object, context), extract(epoch from stats_reset)::float8 from pg_stat_io where stats_reset is not null".into());
    }
    if major >= 17 {
        parts.push(
            "select 'pg_stat_checkpointer', '', extract(epoch from stats_reset)::float8 from pg_stat_checkpointer"
                .into(),
        );
    }
    parts.join("\nunion all ")
}

async fn collect_stats_resets(
    c: &mut Client,
    major: u32,
    base: &[(String, String)],
    em: &Emitter,
) -> anyhow::Result<()> {
    let pgss = c
        .query_opt("select 1 from pg_extension where extname = 'pg_stat_statements'", &[])
        .await?
        .is_some();
    let (rows, _) = query_capped(c, &stats_reset_sql(major, pgss), &[], 100_000).await?;
    let ts = now_ms();
    let mut defs = Vec::new();
    let mut vals = Vec::new();
    for r in rows {
        let (view, key, v): (String, String, Option<f64>) = (r.get(0), r.get(1), r.get(2));
        let Some(v) = v else { continue };
        let mut lab: Vec<(String, String)> = base.to_vec();
        lab.push(("view".into(), view));
        if !key.is_empty() {
            lab.push(("key".into(), key));
        }
        lab.sort();
        let id = series_id("pgai_mon_stats_reset_epoch_s", &lab);
        defs.push((id, "pgai_mon_stats_reset_epoch_s".to_string(), lab));
        vals.push((id, v));
    }
    em.emit(defs, ts, vals).await;
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Status: what /health and the collector's own series report.

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct JobStatus {
    pub runs: u64,
    pub errors: u64,
    /// statement_timeout (57014) and lock_timeout (55P03) errors, also counted in errors.
    pub timeouts: u64,
    /// Runs started by a timeout retry (also counted in runs).
    pub retries: u64,
    /// Slots not run: the previous run was still going, or its time passed while waiting.
    pub skipped: u64,
    pub last_success_ms: Option<i64>,
    pub last_duration_ms: Option<u64>,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct DbStatus {
    pub datname: Option<String>,
    /// A job reached the database at its last attempt.
    pub up: bool,
    pub last_success_ms: Option<i64>,
    pub connect_failures: u64,
    pub last_error: Option<String>,
    pub last_error_ms: Option<i64>,
    pub jobs: BTreeMap<String, JobStatus>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SourceStatus {
    /// starting (no successful connection yet), running, stopped
    pub state: String,
    pub major: Option<u32>,
    pub in_recovery: Option<bool>,
    pub sys_id: Option<String>,
    pub metrics: usize,
    pub standby_metrics: usize,
    /// by `dbname` label
    pub databases: BTreeMap<String, DbStatus>,
}

static STATUS: OnceLock<Mutex<BTreeMap<String, SourceStatus>>> = OnceLock::new();

fn status() -> &'static Mutex<BTreeMap<String, SourceStatus>> {
    STATUS.get_or_init(Default::default)
}

/// Only `run_source` creates a source's entry: a late job of a removed source finds none and
/// changes nothing (it must not bring the source back into /health).
fn with_source<R: Default>(src: &str, f: impl FnOnce(&mut SourceStatus) -> R) -> R {
    status().lock().unwrap().get_mut(src).map(f).unwrap_or_default()
}

fn with_db<R: Default>(src: &str, label: &str, f: impl FnOnce(&mut DbStatus) -> R) -> R {
    with_source(src, |s| f(s.databases.entry(label.to_string()).or_default()))
}

/// A copy of one source's status (tests, /health).
pub fn source_status(name: &str) -> Option<SourceStatus> {
    status().lock().unwrap().get(name).cloned()
}

/// The collector's part of /health: every source, its databases and jobs.
pub fn health_json() -> serde_json::Value {
    let st = status().lock().unwrap();
    let up = st.values().flat_map(|s| s.databases.values()).filter(|d| d.up).count();
    let dbs = st.values().map(|s| s.databases.len()).sum::<usize>();
    serde_json::json!({
        "sources": st.len(),
        "databases": dbs,
        "databases_up": up,
        "by_source": &*st,
    })
}

/// SQLSTATEs counted as timeouts: statement_timeout / cancel, lock_timeout.
fn is_timeout(e: &anyhow::Error) -> bool {
    pg_code(e).is_some_and(|c| c == "57014" || c == "55P03")
}

fn pg_code(e: &anyhow::Error) -> Option<String> {
    for cause in e.chain() {
        if let Some(code) = cause
            .downcast_ref::<tokio_postgres::Error>()
            .and_then(|pe| pe.as_db_error())
            .map(|d| d.code().code().to_string())
        {
            return Some(code);
        }
    }
    None
}

fn err_text(e: &anyhow::Error) -> String {
    for cause in e.chain() {
        if let Some(d) = cause
            .downcast_ref::<tokio_postgres::Error>()
            .and_then(|pe| pe.as_db_error())
        {
            return format!("{}: {}", d.code().code(), d.message());
        }
    }
    format!("{e:#}")
}

// ---------------------------------------------------------------------------------------
// Connections: one pool per node, shared by its databases.

/// A collector session: its client and the statement_timeout it was last set to.
pub struct PgConn {
    pub client: Client,
    timeout_s: u64,
}

impl PgConn {
    pub async fn open(conn_str: &str, cc: &CollectorCfg) -> anyhow::Result<Self> {
        Self::open_with_password_url(conn_str, cc, None, &|| false).await
    }

    /// With a password_url, the password is fetched from it. A rejected token is fetched
    /// again with `?refresh=1` only when `may_refresh` agrees (it records the refresh).
    pub async fn open_with_password_url(
        conn_str: &str,
        cc: &CollectorCfg,
        password_url: Option<&str>,
        may_refresh: &(dyn Fn() -> bool + Sync),
    ) -> anyhow::Result<Self> {
        let client = match password_url {
            None => tokio::time::timeout(Duration::from_secs(30), connect(conn_str, cc))
                .await
                .map_err(|_| anyhow::anyhow!("connect: timed out"))??,
            Some(url) => {
                let bearer = std::env::var("PGAI_SUPABASE_DB_TOKEN_SECRET")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                let pw = crate::pgconn::fetch_password(url, false, bearer.as_deref()).await?;
                match tokio::time::timeout(Duration::from_secs(30), connect_with_password(conn_str, cc, Some(&pw)))
                    .await
                    .map_err(|_| anyhow::anyhow!("connect: timed out"))?
                {
                    Ok(c) => c,
                    Err(e) if crate::pgconn::classify_auth_error(&e) == Some(AuthFailure::Refresh) && may_refresh() => {
                        let pw2 = crate::pgconn::fetch_password(url, true, bearer.as_deref()).await?;
                        if pw2 == pw {
                            return Err(e);
                        }
                        tokio::time::timeout(Duration::from_secs(30), connect_with_password(conn_str, cc, Some(&pw2)))
                            .await
                            .map_err(|_| anyhow::anyhow!("connect: timed out"))??
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        Ok(Self {
            client,
            timeout_s: cc.default_statement_timeout_s,
        })
    }

    pub async fn set_timeout(&mut self, secs: u64) -> anyhow::Result<()> {
        set_timeout(&self.client, &mut self.timeout_s, secs).await
    }
}

struct Idle {
    conn_str: String,
    conn: PgConn,
    permit: OwnedSemaphorePermit,
    since: tokio::time::Instant,
}

/// Sessions to one node: at most `max_sessions_per_node` across its databases. An idle
/// session is reused by its database; when the cap is reached, the session idle longest (of
/// another database) is closed for the one that needs it. Sessions idle for 10 minutes are
/// closed. A database whose connect failed is not retried before its backoff passes
/// (exponential, with jitter). A login the pooler blocks, one that needs setup, and a
/// rejected token (password_url) back off the whole node, and its connects go one at a time
/// (see `acquire`).
pub struct NodePool {
    cfg: CollectorCfg,
    password_url: Option<String>,
    sem: Arc<Semaphore>,
    /// Jobs with a long statement_timeout (or the object snapshot) take one of these first:
    /// at most cap - 1 at a time, so a short job always finds a session.
    heavy: Arc<Semaphore>,
    idle: Mutex<Vec<Idle>>,
    notify: tokio::sync::Notify,
    backoff: Mutex<HashMap<String, (u32, tokio::time::Instant)>>,
    /// No connect to any database of the node before this; the text names the cause.
    node_backoff: Mutex<Option<(tokio::time::Instant, &'static str)>>,
    /// Held across a connect while connects go one at a time.
    connect_gate: tokio::sync::Mutex<()>,
    /// The last `?refresh=1` of the password_url.
    last_refresh: Mutex<Option<tokio::time::Instant>>,
}

const IDLE_CLOSE: Duration = Duration::from_secs(600);

/// Supavisor blocks a client IP for 2 minutes after 10 failed logins within 150 s: after a
/// login it blocked or rejected, the node waits that long; at most one `?refresh=1` (it
/// rotates the customer's refresh token) per that long.
const AUTH_BACKOFF: Duration = Duration::from_secs(150);
/// After a login that needs setup (token access off, connection string options).
const AUTH_SETUP_BACKOFF: Duration = Duration::from_secs(300);
const TOKEN_REJECTED: &str = "the database token was rejected";

/// How long the whole node waits after a connect failed with this login error (None: only
/// the database backs off, as for any other connect error).
fn node_backoff_for(class: Option<AuthFailure>, password_url: bool) -> Option<(Duration, &'static str)> {
    // Plain-password sources keep the per-database backoff they always had: the node-wide
    // wait is for token logins, whose failures count toward the pooler's lockout together.
    if !password_url {
        return None;
    }
    match class? {
        AuthFailure::Throttled(why) => Some((AUTH_BACKOFF, why)),
        AuthFailure::Setup(why) => Some((AUTH_SETUP_BACKOFF, why)),
        AuthFailure::Refresh => Some((AUTH_BACKOFF, TOKEN_REJECTED)),
    }
}

/// A session lent to a job. Back to the pool when dropped, unless the connection broke.
pub struct Lease {
    pool: Arc<NodePool>,
    conn_str: String,
    conn: Option<PgConn>,
    permit: Option<OwnedSemaphorePermit>,
}

impl std::ops::Deref for Lease {
    type Target = PgConn;
    fn deref(&self) -> &PgConn {
        self.conn.as_ref().unwrap()
    }
}
impl std::ops::DerefMut for Lease {
    fn deref_mut(&mut self) -> &mut PgConn {
        self.conn.as_mut().unwrap()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let (Some(conn), Some(permit)) = (self.conn.take(), self.permit.take()) {
            if !conn.client.is_closed() {
                self.pool.idle.lock().unwrap().push(Idle {
                    conn_str: std::mem::take(&mut self.conn_str),
                    conn,
                    permit,
                    since: tokio::time::Instant::now(),
                });
            }
        }
        self.pool.notify.notify_waiters();
    }
}

/// Backoff before connect attempt n (1-based): min * 2^(n-1), at most max, times a random
/// factor in [0.5, 1).
pub fn backoff_delay(min_s: u64, max_s: u64, attempt: u32) -> Duration {
    let base = (min_s.max(1) as f64) * 2f64.powi(attempt.saturating_sub(1).min(30) as i32);
    let capped = base.min(max_s.max(min_s).max(1) as f64);
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u32(attempt);
    let r = (h.finish() % 1_000_000) as f64 / 1_000_000.0;
    Duration::from_secs_f64(capped * (0.5 + 0.5 * r))
}

/// The attempt a failed connect counts as, given the last counted one and its backoff end;
/// None when that backoff has not passed: connects that failed side by side count once. A
/// streak ends when the last backoff passed more than `max_s` ago: jobs kept running on the
/// sessions that stayed open, so no connect succeeded to clear it, and the next outage must
/// not start at the longest wait.
fn next_attempt(last: Option<(u32, tokio::time::Instant)>, now: tokio::time::Instant, max_s: u64) -> Option<u32> {
    match last {
        Some((_, until)) if until > now => None,
        Some((n, until)) if now - until <= Duration::from_secs(max_s) => Some(n + 1),
        _ => Some(1),
    }
}

enum Take {
    Idle(Idle),
    Permit(OwnedSemaphorePermit),
}

impl NodePool {
    pub fn new(cfg: CollectorCfg) -> Arc<Self> {
        Self::with_password_url(cfg, None)
    }

    pub fn with_password_url(cfg: CollectorCfg, password_url: Option<String>) -> Arc<Self> {
        let cap = cfg.max_sessions_per_node.max(1);
        Arc::new(Self {
            sem: Arc::new(Semaphore::new(cap)),
            heavy: Arc::new(Semaphore::new(cap.saturating_sub(1).max(1))),
            cfg,
            password_url,
            idle: Mutex::new(Vec::new()),
            notify: tokio::sync::Notify::new(),
            backoff: Mutex::new(HashMap::new()),
            node_backoff: Mutex::new(None),
            connect_gate: tokio::sync::Mutex::new(()),
            last_refresh: Mutex::new(None),
        })
    }

    /// True (and recorded) when no `?refresh=1` was made within AUTH_BACKOFF.
    fn take_refresh(&self) -> bool {
        let mut last = self.last_refresh.lock().unwrap();
        let now = tokio::time::Instant::now();
        if last.is_some_and(|t| now - t < AUTH_BACKOFF) {
            return false;
        }
        *last = Some(now);
        true
    }

    /// When the database may be tried again, and the node-wide cause if that is what waits.
    fn backoff_until(&self, conn_str: &str) -> Option<(tokio::time::Instant, Option<&'static str>)> {
        let now = tokio::time::Instant::now();
        let db = self.backoff.lock().unwrap().get(conn_str).map(|(_, t)| (*t, None));
        let node = self.node_backoff.lock().unwrap().map(|(t, why)| (t, Some(why)));
        [db, node]
            .into_iter()
            .flatten()
            .filter(|(t, _)| *t > now)
            .max_by_key(|(t, _)| *t)
    }

    fn try_take(&self, conn_str: &str) -> Option<Take> {
        let mut idle = self.idle.lock().unwrap();
        idle.retain(|i| !i.conn.client.is_closed() && i.since.elapsed() < IDLE_CLOSE);
        if let Some(pos) = idle.iter().rposition(|i| i.conn_str == conn_str) {
            return Some(Take::Idle(idle.swap_remove(pos)));
        }
        if let Ok(p) = self.sem.clone().try_acquire_owned() {
            return Some(Take::Permit(p));
        }
        // close the session idle longest and use its slot
        let oldest = idle.iter().enumerate().min_by_key(|(_, i)| i.since).map(|(n, _)| n)?;
        let i = idle.swap_remove(oldest);
        Some(Take::Permit(i.permit))
    }

    /// When the database may be tried again (None: now).
    pub fn backing_off(&self, conn_str: &str) -> Option<tokio::time::Instant> {
        self.backoff_until(conn_str).map(|(t, _)| t)
    }

    pub async fn acquire(self: &Arc<Self>, conn_str: &str) -> anyhow::Result<Lease> {
        let take = loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(t) = self.try_take(conn_str) {
                break t;
            }
            notified.await;
        };
        let permit = match take {
            Take::Idle(i) => {
                return Ok(Lease {
                    pool: self.clone(),
                    conn_str: i.conn_str,
                    conn: Some(i.conn),
                    permit: Some(i.permit),
                })
            }
            Take::Permit(p) => p,
        };
        // One connect at a time for token logins (every connect is one; failures count toward
        // the pooler's lockout together). The backoff is checked under the gate, so connects
        // waiting on a failed one get its backoff, not a login. Plain-password sources are not
        // gated. Trade-off: a slow token connect (bounded by the fetch and connect timeouts)
        // delays the node's other new connects.
        let gated = self.password_url.is_some();
        let _gate = match gated {
            true => Some(self.connect_gate.lock().await),
            false => None,
        };
        if let Some((t, why)) = self.backoff_until(conn_str) {
            drop(permit);
            self.notify.notify_waiters();
            let left = t.saturating_duration_since(tokio::time::Instant::now()).as_secs_f64();
            match why {
                Some(why) => anyhow::bail!("not reconnecting to this node for another {left:.0} s (backoff): {why}"),
                None => anyhow::bail!("not reconnecting for another {left:.0} s (backoff)"),
            }
        }
        match PgConn::open_with_password_url(conn_str, &self.cfg, self.password_url.as_deref(), &|| {
            self.take_refresh()
        })
        .await
        {
            Ok(conn) => {
                self.backoff.lock().unwrap().remove(conn_str);
                *self.node_backoff.lock().unwrap() = None;
                Ok(Lease {
                    pool: self.clone(),
                    conn_str: conn_str.to_string(),
                    conn: Some(conn),
                    permit: Some(permit),
                })
            }
            Err(e) => {
                let now = tokio::time::Instant::now();
                {
                    let mut b = self.backoff.lock().unwrap();
                    if let Some(n) = next_attempt(b.get(conn_str).copied(), now, self.cfg.reconnect_max_s) {
                        let d = backoff_delay(self.cfg.reconnect_min_s, self.cfg.reconnect_max_s, n);
                        b.insert(conn_str.to_string(), (n, now + d));
                    }
                }
                let class = crate::pgconn::classify_auth_error(&e);
                let e = match node_backoff_for(class, self.password_url.is_some()) {
                    Some((d, why)) => {
                        *self.node_backoff.lock().unwrap() = Some((now + d, why));
                        let node = crate::pgconn::ConnParams::parse(conn_str)
                            .map(|p| p.redacted())
                            .unwrap_or_default();
                        eprintln!(
                            "collector {node}: login failed: {why}; no connects to this node for {} s",
                            d.as_secs()
                        );
                        e.context(why)
                    }
                    None => e,
                };
                drop(permit);
                self.notify.notify_waiters();
                Err(e)
            }
        }
    }

    /// Sessions open now (idle + lent): for tests.
    pub fn open_sessions(&self) -> usize {
        self.cfg.max_sessions_per_node.max(1) - self.sem.available_permits()
    }
}

// ---------------------------------------------------------------------------------------
// Sources and their databases.

/// Node facts every database worker of a source reads; workers wake when they change.
pub struct NodeState {
    tx: watch::Sender<Option<NodeInfo>>,
}

impl Default for NodeState {
    fn default() -> Self {
        Self {
            tx: watch::channel(None).0,
        }
    }
}

impl NodeState {
    pub fn get(&self) -> Option<NodeInfo> {
        self.tx.borrow().clone()
    }
    fn set(&self, i: NodeInfo) {
        self.tx.send_if_modified(|cur| {
            let changed = cur
                .as_ref()
                .is_none_or(|c| c.in_recovery != i.in_recovery || c.major != i.major || c.sys_id != i.sys_id);
            *cur = Some(i);
            changed
        });
    }
}

/// A source's identity as its series label it: `dbname` (the source name), and the
/// `cluster` / `node_name` custom tags.
pub fn source_id(src: &Source) -> SourceId {
    SourceId {
        source: Some(src.name.clone()),
        cluster: src.custom_tags.get("cluster").cloned(),
        node_name: src.custom_tags.get("node_name").cloned(),
    }
}

/// What the collector shares across sources.
#[derive(Clone)]
pub struct CollectorCtx {
    pub em: Emitter,
    /// structure::objects_key(source, datname) -> object definition hashes (snapshots diff
    /// against them).
    pub objects: Arc<Mutex<HashMap<String, HashMap<crate::structure::ObjKey, u64>>>>,
}

/// One database of a source.
pub struct DbCtx {
    pub src: Source,
    /// pgwatch `dbname` label: the source name, or `<source>_<datname>` for a discovered one.
    pub label: String,
    pub conn_str: String,
    pub is_main: bool,
    pub datname: std::sync::RwLock<Option<String>>,
    pub node: Arc<NodeState>,
    pub pool: Arc<NodePool>,
    pub ctx: CollectorCtx,
    pub primary: Arc<Vec<Scheduled>>,
    pub standby: Arc<Vec<Scheduled>>,
    /// Per-database probe cache: whether `postgres_ai.pg_statistic` is readable here.
    pub pg_statistic_usable: std::sync::RwLock<Option<bool>>,
    /// A job got a session while the database was down: wakes `run_db` to run the jobs whose
    /// last run found no session.
    pub back: tokio::sync::Notify,
}

impl DbCtx {
    /// Labels of every series of this database; None until the node has answered once.
    fn base_labels(&self) -> Option<Vec<(String, String)>> {
        let info = self.node.get()?;
        let datname = self.datname.read().unwrap().clone()?;
        let mut base: BTreeMap<String, String> = BTreeMap::new();
        base.insert("dbname".into(), self.label.clone());
        base.extend(self.src.custom_tags.clone());
        base.insert("real_dbname".into(), datname);
        base.insert("sys_id".into(), info.sys_id);
        base.extend(self.src.scrape_labels.clone());
        Some(base.into_iter().collect())
    }

    /// The node identity structure rows (query_texts, objects) carry.
    fn source_id(&self) -> SourceId {
        source_id(&self.src)
    }

    fn status<R: Default>(&self, f: impl FnOnce(&mut DbStatus) -> R) -> R {
        with_db(&self.src.name, &self.label, f)
    }
}

#[derive(Clone)]
enum JobKind {
    Metric(Scheduled),
    QueryTexts,
    Objects,
    StatsResets,
    /// `up` (up_series): whether the driver metric (up_driver) collects (up_value).
    Up {
        labels: Vec<(String, String)>,
        driver: String,
        driver_interval_s: u64,
    },
    /// The collector's own series for this database.
    SelfMetrics,
}

impl JobKind {
    fn name(&self) -> String {
        match self {
            JobKind::Metric(m) => m.name.clone(),
            JobKind::QueryTexts => "query_texts".into(),
            JobKind::Objects => "objects".into(),
            JobKind::StatsResets => "stats_resets".into(),
            JobKind::Up { .. } => "up".into(),
            JobKind::SelfMetrics => "self_metrics".into(),
        }
    }
}

struct JobState {
    /// The last run got no session or lost it: it runs again as soon as the database is
    /// back, not at its next slot, which may be hours away.
    lost: bool,
    retry: TimeoutRetry,
    data: JobData,
}

#[derive(Default)]
struct TimeoutRetry {
    due: Option<tokio::time::Instant>,
    slot_end: Option<tokio::time::Instant>,
    lock_attempts: u32,
    statement_attempts: u32,
}

impl TimeoutRetry {
    fn schedule(
        &mut self,
        code: Option<&str>,
        cfg: &CollectorCfg,
        interval_s: u64,
        now: tokio::time::Instant,
        next_slot: tokio::time::Instant,
    ) {
        self.due = None;
        self.slot_end = Some(next_slot);
        // Fast jobs already get another chance at their normal cadence.
        if interval_s <= 60 {
            return;
        }
        let delay = match code {
            Some("55P03") => {
                self.lock_attempts = self.lock_attempts.saturating_add(1);
                backoff_delay(cfg.timeout_retry_min_s, cfg.timeout_retry_max_s, self.lock_attempts)
            }
            Some("57014") => {
                let seconds = match self.statement_attempts {
                    0 => 300,
                    1 => 900,
                    _ => return,
                };
                self.statement_attempts += 1;
                Duration::from_secs(seconds)
            }
            _ => return,
        };
        self.due = now.checked_add(delay).filter(|due| *due < next_slot);
    }
}

enum JobData {
    None,
    Metric(MetricState),
    Texts(crate::structure::TextState),
}

struct Slot {
    kind: JobKind,
    interval_s: u64,
    /// Offset of the runs after the first from the slot's start (job_phase_ms).
    phase: Duration,
    /// The first run is still due (it runs at the start, without the phase).
    first: bool,
    next: tokio::time::Instant,
    state: Arc<tokio::sync::Mutex<JobState>>,
}

/// A job's fixed offset in [0, min(interval, 60 s)) ms: FNV-1a of its name, so it is the
/// same after a restart. Spreads the jobs of one tick over time: a sampler of instantaneous
/// state (wait_events, pg_stat_activity, locks) then rarely sees a sibling job's query, and
/// the database gets no burst of all jobs at once. With a schedule seed (a shared machine's
/// tenant id), the seed is hashed in too, so two tenants rarely share a phase.
fn job_phase_ms(seed: &str, name: &str, interval_s: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    if !seed.is_empty() {
        mix(seed.as_bytes());
        mix(b"/");
    }
    mix(name.as_bytes());
    h % (interval_s.clamp(1, 60) * 1000)
}

/// Jobs at least this long are anchored to the wall clock when a schedule seed is set.
const WALL_CLOCK_MIN_INTERVAL_S: u64 = 3600;

/// For a seeded job of an hour or longer: the wait until its next slot, where slots are the
/// wall-clock instants with (epoch_ms mod interval) == hash(seed, name) mod interval. The
/// first run waits for that slot instead of running at start, so a mass restart (a machine
/// reboot, a rolling upgrade) does not run every tenant's bloat and index checks at once, and
/// a restart never pushes a run past its slot.
fn wall_clock_delay_ms(seed: &str, name: &str, interval_s: u64, now_epoch_ms: u64) -> u64 {
    let period = interval_s.max(1) * 1000;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in seed.bytes().chain(std::iter::once(b'/')).chain(name.bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let target = h % period;
    let pos = now_epoch_ms % period;
    (target + period - pos) % period
}

impl Slot {
    fn wake_at(&self) -> tokio::time::Instant {
        self.state
            .try_lock()
            .ok()
            .and_then(|state| {
                (state.retry.slot_end == Some(self.next))
                    .then_some(state.retry.due)
                    .flatten()
            })
            .map_or(self.next, |due| due.min(self.next))
    }

    fn take_regular(&self) -> Result<tokio::sync::OwnedMutexGuard<JobState>, tokio::sync::TryLockError> {
        let mut guard = self.state.clone().try_lock_owned()?;
        guard.retry = TimeoutRetry::default();
        Ok(guard)
    }

    fn take_pending(
        &self,
        now: tokio::time::Instant,
        back: bool,
    ) -> Option<(tokio::sync::OwnedMutexGuard<JobState>, bool)> {
        let mut guard = self.state.clone().try_lock_owned().ok()?;
        // A role change can replace the schedule while the old run is still finishing.
        if guard.retry.slot_end != Some(self.next) {
            guard.retry = TimeoutRetry::default();
        }
        let retry = guard.retry.due.is_some_and(|due| due <= now);
        if !(retry || back && guard.lost) {
            return None;
        }
        guard.retry.due = None;
        Some((guard, retry))
    }

    /// Move `next` past `now`; returns the runs that were due (1: on time, more: missed).
    /// The first run is at the start; the next at start + phase + interval, then every
    /// interval. The phase shift itself is not a missed run.
    fn advance(&mut self, now: tokio::time::Instant) -> u64 {
        let step = Duration::from_secs(self.interval_s.max(1));
        let mut due = 0u64;
        if self.first {
            self.first = false;
            self.next += self.phase + step;
            due = 1;
        }
        while self.next <= now {
            self.next += step;
            due += 1;
        }
        due
    }
}

/// The statement_timeout a job runs under, and whether it is heavy (takes a heavy permit).
fn job_timeout(kind: &JobKind, cfg: &CollectorCfg) -> (u64, bool) {
    match kind {
        JobKind::Metric(m) => {
            let t = m
                .def
                .statement_timeout_seconds
                .unwrap_or(cfg.default_statement_timeout_s);
            (t, t > cfg.default_statement_timeout_s)
        }
        JobKind::Objects => (cfg.objects_statement_timeout_s, true),
        _ => (cfg.default_statement_timeout_s, false),
    }
}

/// The metric list for a role: a standby runs the standby list when it has one.
fn metrics_for_role(db: &DbCtx, in_recovery: bool) -> &[Scheduled] {
    if in_recovery && !db.standby.is_empty() {
        &db.standby
    } else {
        &db.primary
    }
}

fn build_slots(
    db: &DbCtx,
    in_recovery: bool,
    states: &mut HashMap<String, Arc<tokio::sync::Mutex<JobState>>>,
) -> Vec<Slot> {
    let cfg = &db.ctx.em.cfg;
    let start = tokio::time::Instant::now();
    let metrics = metrics_for_role(db, in_recovery);
    let mut kinds: Vec<(JobKind, u64)> = metrics
        .iter()
        .filter(|m| db.is_main || !m.def.is_instance_level)
        .map(|m| (JobKind::Metric(m.clone()), m.interval_s))
        .collect();
    if db.is_main && cfg.query_texts_interval_s > 0 {
        kinds.push((JobKind::QueryTexts, cfg.query_texts_interval_s));
    }
    if cfg.objects_interval_s > 0 {
        kinds.push((JobKind::Objects, cfg.objects_interval_s));
    }
    if db.is_main && cfg.stats_reset_interval_s > 0 {
        kinds.push((JobKind::StatsResets, cfg.stats_reset_interval_s));
    }
    if db.is_main {
        // one `up` per collection of the driver, so `up` runs at the driver's interval
        if let (Some((_, _, labels)), Some((driver, driver_interval_s))) =
            (up_series(&db.src.scrape_labels), up_driver(metrics))
        {
            kinds.push((
                JobKind::Up {
                    labels,
                    driver,
                    driver_interval_s,
                },
                driver_interval_s,
            ));
        }
    }
    if cfg.self_metrics_interval_s > 0 {
        kinds.push((JobKind::SelfMetrics, cfg.self_metrics_interval_s));
    }
    kinds
        .into_iter()
        .map(|(kind, interval_s)| {
            let state = states
                .entry(kind.name())
                .or_insert_with(|| {
                    Arc::new(tokio::sync::Mutex::new(JobState {
                        lost: false,
                        retry: TimeoutRetry::default(),
                        data: match &kind {
                            JobKind::Metric(_) => JobData::Metric(MetricState::default()),
                            JobKind::QueryTexts => JobData::Texts(HashMap::new()),
                            _ => JobData::None,
                        },
                    }))
                })
                .clone();
            let seed = cfg.schedule_seed.as_str();
            if !seed.is_empty() && interval_s >= WALL_CLOCK_MIN_INTERVAL_S {
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);
                let delay = wall_clock_delay_ms(seed, &kind.name(), interval_s, now_ms);
                return Slot {
                    phase: Duration::ZERO,
                    first: false,
                    kind,
                    interval_s,
                    next: start + Duration::from_millis(delay),
                    state,
                };
            }
            Slot {
                phase: Duration::from_millis(job_phase_ms(seed, &kind.name(), interval_s)),
                first: true,
                kind,
                interval_s,
                next: start,
                state,
            }
        })
        .collect()
}

/// One database's scheduler. Every job runs as its own task, so a slow metric never delays
/// a fast one; a job whose previous run is still going skips its slot (counted). A job
/// whose last run found no session runs once more when the database is back (`back`),
/// outside its schedule.
async fn run_db(db: Arc<DbCtx>, mut stop: watch::Receiver<bool>) {
    let mut states: HashMap<String, Arc<tokio::sync::Mutex<JobState>>> = HashMap::new();
    let mut node_rx = db.node.tx.subscribe();
    let mut known = db.node.get().is_some();
    let mut role = db.node.get().map(|i| i.in_recovery).unwrap_or(false);
    let mut slots = build_slots(&db, role, &mut states);
    let retry_ready = Arc::new(tokio::sync::Notify::new());
    loop {
        let next = slots
            .iter()
            .map(Slot::wake_at)
            .min()
            .unwrap_or_else(|| tokio::time::Instant::now() + Duration::from_secs(60));
        let back = tokio::select! {
            _ = stop.changed() => false,
            _ = node_rx.changed() => false,
            _ = db.back.notified() => true,
            _ = retry_ready.notified() => false,
            _ = tokio::time::sleep_until(next) => false,
        };
        // a dropped sender stops the worker too
        if *stop.borrow() || stop.has_changed().is_err() {
            return;
        }
        if let Some(i) = db.node.get() {
            if !known {
                // the node answered for the first time: run everything now
                known = true;
                role = i.in_recovery;
                slots = build_slots(&db, role, &mut states);
            } else if i.in_recovery != role {
                role = i.in_recovery;
                if !db.standby.is_empty() {
                    eprintln!(
                        "collector {}: now a {}: running the {} metric list",
                        db.label,
                        if role { "standby" } else { "primary" },
                        if role { "standby" } else { "primary" }
                    );
                    slots = build_slots(&db, role, &mut states);
                }
            }
        }
        let now = tokio::time::Instant::now();
        for s in slots.iter_mut().filter(|s| s.next <= now) {
            let missed = s.advance(now);
            let name = s.kind.name();
            let mut skipped = missed - 1;
            match s.take_regular() {
                Ok(guard) => {
                    tokio::spawn(run_job(
                        db.clone(),
                        s.kind.clone(),
                        guard,
                        s.interval_s,
                        s.next,
                        retry_ready.clone(),
                        false,
                    ));
                }
                Err(_) => skipped += 1, // the previous run is still going
            }
            if skipped > 0 && matches!(s.kind, JobKind::Metric(_)) {
                db.status(|d| d.jobs.entry(name).or_default().skipped += skipped);
            }
        }
        // Regular slots win; a busy job is left alone, including during outage recovery.
        for s in &slots {
            if let Some((guard, retry)) = s.take_pending(now, back) {
                tokio::spawn(run_job(
                    db.clone(),
                    s.kind.clone(),
                    guard,
                    s.interval_s,
                    s.next,
                    retry_ready.clone(),
                    retry,
                ));
            }
        }
    }
}

async fn run_job(
    db: Arc<DbCtx>,
    kind: JobKind,
    mut state: tokio::sync::OwnedMutexGuard<JobState>,
    interval_s: u64,
    next_slot: tokio::time::Instant,
    retry_ready: Arc<tokio::sync::Notify>,
    retry: bool,
) {
    let em = &db.ctx.em;
    match &kind {
        JobKind::Up {
            labels,
            driver,
            driver_interval_s,
        } => {
            let now = now_ms();
            let (last, runs) = db.status(|d| {
                d.jobs
                    .get(driver)
                    .map(|j| (j.last_success_ms, j.runs))
                    .unwrap_or_default()
            });
            if let Some(v) = up_value(last, runs, now, *driver_interval_s) {
                let id = series_id("up", labels);
                em.emit(vec![(id, "up".into(), labels.clone())], now, vec![(id, v)])
                    .await;
            }
            return;
        }
        JobKind::SelfMetrics => {
            emit_self_metrics(&db).await;
            return;
        }
        _ => {}
    }
    let Some(info) = db.node.get() else { return };
    let Some(base) = db.base_labels() else { return };
    if db.src.only_if_master && info.in_recovery {
        return;
    }
    let sql = match &kind {
        JobKind::Metric(m) => {
            match m.def.node_status.as_deref() {
                Some("primary") if info.in_recovery => return,
                Some("standby") if !info.in_recovery => return,
                _ => {}
            }
            match m.def.sql_for(info.major) {
                Some(s) => Some(s.to_string()),
                None => return,
            }
        }
        _ => None,
    };
    let name = kind.name();
    let (timeout_s, heavy) = job_timeout(&kind, &em.cfg);
    let _heavy = if heavy {
        Some(db.pool.heavy.clone().acquire_owned().await.unwrap())
    } else {
        None
    };
    // A retry that waited here past its slot still runs: the slot's own run was skipped,
    // because this run held the job.
    let t0 = std::time::Instant::now();
    let mut lease = match db.pool.acquire(&db.conn_str).await {
        Ok(l) => {
            if !db.status(|d| d.up) {
                db.back.notify_one();
            }
            l
        }
        Err(e) => {
            state.lost = true;
            let msg = format!("{e:#}");
            let first = db.status(|d| {
                let backing_off = msg.contains("(backoff)");
                if !backing_off {
                    d.connect_failures += 1;
                    d.last_error = Some(format!("connect: {msg}"));
                    d.last_error_ms = Some(now_ms());
                }
                let was_up = d.up;
                d.up = false;
                !backing_off && (was_up || d.connect_failures <= 3 || d.connect_failures % 100 == 0)
            });
            if first {
                eprintln!("collector {}: connect: {msg}", db.label);
            }
            return;
        }
    };
    let res: anyhow::Result<()> = async {
        lease.set_timeout(timeout_s).await?;
        let c = &mut lease.client;
        match (&kind, &mut state.data) {
            (JobKind::Metric(m), JobData::Metric(st)) => {
                let mut effective_sql = sql.as_deref().unwrap().to_string();
                if effective_sql.contains("join postgres_ai.pg_statistic") {
                    let cached = *db.pg_statistic_usable.read().unwrap();
                    let usable = match cached {
                        Some(v) => v,
                        None => match c.simple_query("select 1 from postgres_ai.pg_statistic limit 0").await {
                            Ok(_) => {
                                *db.pg_statistic_usable.write().unwrap() = Some(true);
                                true
                            }
                            Err(e) => {
                                let code = e.as_db_error().map(|d| d.code().code());
                                if matches!(code, Some("42P01" | "42501")) {
                                    *db.pg_statistic_usable.write().unwrap() = Some(false);
                                    false
                                } else {
                                    return Err(e.into());
                                }
                            }
                        },
                    };
                    if !usable {
                        effective_sql = rewrite_pg_statistic_fallback(&effective_sql);
                    }
                }
                collect_metric(c, m, &effective_sql, &base, em, st).await?;
            }
            (JobKind::QueryTexts, JobData::Texts(texts)) => {
                let only = (!em.cfg.all_query_texts).then(|| em.shared.charted_queries.lock().unwrap().clone());
                let fp = &em.shared.fp_to_queryid;
                let v = crate::structure::snapshot_query_texts(c, &db.source_id(), texts, fp, only.as_ref()).await?;
                if !v.is_empty() {
                    let _ = em.tx.send(Msg::Rec(Record::QueryTexts(v))).await;
                }
            }
            (JobKind::Objects, _) => {
                let datname = db.datname.read().unwrap().clone().unwrap_or_default();
                let sid = db.source_id();
                let key = crate::structure::objects_key(sid.source.as_deref(), &datname);
                let mut objs = db.ctx.objects.lock().unwrap().remove(&key).unwrap_or_default();
                let r = crate::structure::snapshot_objects(c, &sid, &datname, &mut objs, em.cfg.objects_max_rows).await;
                db.ctx.objects.lock().unwrap().insert(key, objs);
                let v = r?;
                if !v.is_empty() {
                    let _ = em.tx.send(Msg::Rec(Record::Objects(v))).await;
                }
            }
            (JobKind::StatsResets, _) => collect_stats_resets(c, info.major, &base, em).await?,
            _ => {}
        }
        Ok(())
    }
    .await;
    // the client may see the close only a moment after the server's error that ended it
    let lost = res.as_ref().is_err_and(|e| {
        lease.client.is_closed() || pg_code(e).is_some_and(|c| c.starts_with("08") || c.starts_with("57P0"))
    });
    state.lost = lost;
    if res.is_ok() {
        state.retry = TimeoutRetry::default();
    } else if !lost {
        state.retry.schedule(
            res.as_ref().err().and_then(pg_code).as_deref(),
            &em.cfg,
            interval_s,
            tokio::time::Instant::now(),
            next_slot,
        );
    }
    drop(lease);
    let now = now_ms();
    let log = db.status(|d| {
        let j = d.jobs.entry(name.clone()).or_default();
        j.runs += 1;
        j.retries += u64::from(retry);
        j.last_duration_ms = Some(t0.elapsed().as_millis() as u64);
        match &res {
            Ok(()) => {
                j.last_success_ms = Some(now);
                j.last_error = None;
                d.up = true;
                d.last_success_ms = Some(now);
                None
            }
            Err(e) => {
                j.errors += 1;
                if is_timeout(e) {
                    j.timeouts += 1;
                }
                let t = err_text(e);
                j.last_error = Some(t.clone());
                d.last_error = Some(format!("{name}: {t}"));
                d.last_error_ms = Some(now);
                if lost {
                    d.up = false;
                }
                let n = j.errors;
                (n <= 3 || n % 100 == 0).then(|| format!("{t} (x{n})"))
            }
        }
    });
    if let Some(l) = log {
        eprintln!("collector {} {name}: {l}", db.label);
    }
    let pending = state.retry.due.is_some();
    drop(state);
    if pending {
        retry_ready.notify_one();
    }
}

/// The collector's own series for one database, from its status:
/// pgai_mon_source_up, pgai_mon_source_last_success_epoch_s, pgai_mon_connect_failures_total
/// {cluster, dbname, node_name}; pgai_mon_errors_total, pgai_mon_timeouts_total,
/// pgai_mon_retries_total, pgai_mon_skipped_slots_total {cluster, dbname, metric, node_name}. Written also while the
/// database is down (up = 0).
async fn emit_self_metrics(db: &DbCtx) {
    let Some(d) = source_status(&db.src.name).and_then(|s| s.databases.get(&db.label).cloned()) else {
        return;
    };
    let dl = self_labels(db);
    let mut defs = Vec::new();
    let mut vals = Vec::new();
    let mut put = |metric: &str, labels: Vec<(String, String)>, v: f64| {
        let id = series_id(metric, &labels);
        defs.push((id, metric.to_string(), labels));
        vals.push((id, v));
    };
    put("pgai_mon_source_up", dl.clone(), if d.up { 1.0 } else { 0.0 });
    if let Some(t) = d.last_success_ms {
        put("pgai_mon_source_last_success_epoch_s", dl.clone(), t as f64 / 1000.0);
    }
    put("pgai_mon_connect_failures_total", dl.clone(), d.connect_failures as f64);
    for (job, j) in &d.jobs {
        let mut l = dl.clone();
        l.push(("metric".into(), job.clone()));
        l.sort();
        if j.errors > 0 {
            put("pgai_mon_errors_total", l.clone(), j.errors as f64);
        }
        if j.timeouts > 0 {
            put("pgai_mon_timeouts_total", l.clone(), j.timeouts as f64);
        }
        if j.retries > 0 {
            put("pgai_mon_retries_total", l.clone(), j.retries as f64);
        }
        if j.skipped > 0 {
            put("pgai_mon_skipped_slots_total", l, j.skipped as f64);
        }
    }
    db.ctx.em.emit(defs, now_ms(), vals).await;
}

/// Labels of a database's collector series: `dbname` and the source's identity (`cluster`,
/// `node_name` custom tags, when set), sorted; known before the node ever answered.
fn self_labels(db: &DbCtx) -> Vec<(String, String)> {
    let id = db.source_id();
    let mut l = vec![("dbname".to_string(), db.label.clone())];
    l.extend(id.cluster.map(|c| ("cluster".to_string(), c)));
    l.extend(id.node_name.map(|n| ("node_name".to_string(), n)));
    l.retain(|(_, v)| !v.is_empty());
    l.sort();
    l
}

/// The source's main database: version, role, system id and database name.
async fn probe(pool: &Arc<NodePool>, conn_str: &str, cc: &CollectorCfg) -> anyhow::Result<(NodeInfo, String)> {
    let mut l = pool.acquire(conn_str).await?;
    l.set_timeout(cc.default_statement_timeout_s).await?;
    let info = node_info(&l.client).await?;
    let db: String = l
        .client
        .query_one("select pg_catalog.current_database()::text", &[])
        .await?
        .get(0);
    Ok((info, db))
}

async fn discover(pool: &Arc<NodePool>, src: &Source, cc: &CollectorCfg) -> anyhow::Result<Vec<String>> {
    let mut l = pool.acquire(&src.conn_str).await?;
    l.set_timeout(cc.default_statement_timeout_s).await?;
    let rows = l
        .client
        .query(
            // only databases this role may connect to: one it may not would be retried (and
            // refused in the server's log) at every discovery
            "select datname::text from pg_catalog.pg_database where datallowconn and not datistemplate \
             and datname <> pg_catalog.current_database() \
             and pg_catalog.has_database_privilege(datname, 'CONNECT') order by datname",
            &[],
        )
        .await?;
    Ok(rows
        .iter()
        .map(|r| r.get::<_, String>(0))
        .filter(|d| src.wants_db(d))
        .collect())
}

/// Run one source until `stop`: its main database right away (its jobs start once the node
/// has answered), the node probe (version, role) every role_check_interval_s, and database
/// discovery. Errors never end a source: every failed connect is retried after a backoff.
pub async fn run_source(
    src: Source,
    primary: Vec<Scheduled>,
    standby: Vec<Scheduled>,
    ctx: CollectorCtx,
    mut stop: watch::Receiver<bool>,
) {
    let cc = ctx.em.cfg.clone();
    let pool = NodePool::with_password_url(cc.clone(), src.password_url.clone());
    let node = Arc::new(NodeState::default());
    let primary = Arc::new(primary);
    let standby = Arc::new(standby);
    status().lock().unwrap().insert(
        src.name.clone(),
        SourceStatus {
            state: "starting".into(),
            metrics: primary.len(),
            standby_metrics: standby.len(),
            ..Default::default()
        },
    );
    let mk = |label: String, conn_str: String, is_main: bool, datname: Option<String>| {
        Arc::new(DbCtx {
            src: src.clone(),
            label,
            conn_str,
            is_main,
            datname: std::sync::RwLock::new(datname),
            node: node.clone(),
            pool: pool.clone(),
            ctx: ctx.clone(),
            primary: primary.clone(),
            standby: standby.clone(),
            pg_statistic_usable: std::sync::RwLock::new(None),
            back: Default::default(),
        })
    };
    let main = mk(src.name.clone(), src.conn_str.clone(), true, None);
    let mut workers: BTreeMap<String, watch::Sender<bool>> = BTreeMap::new();
    let (main_stop, rx) = watch::channel(false);
    tokio::spawn(run_db(main.clone(), rx));
    let mut last_discovery: Option<tokio::time::Instant> = None;
    let mut logged_down = false;
    loop {
        let wait = match probe(&pool, &src.conn_str, &cc).await {
            Ok((info, datname)) => {
                let first = node.get().is_none();
                let changed = node
                    .get()
                    .is_some_and(|o| o.in_recovery != info.in_recovery || o.major != info.major);
                if first || changed {
                    eprintln!(
                        "collector {}: PG{} {} sys_id={} database={datname}",
                        src.name,
                        info.major,
                        if info.in_recovery { "standby" } else { "primary" },
                        info.sys_id
                    );
                }
                logged_down = false;
                with_source(&src.name, |s| {
                    s.state = "running".into();
                    s.major = Some(info.major);
                    s.in_recovery = Some(info.in_recovery);
                    s.sys_id = Some(info.sys_id.clone());
                });
                *main.datname.write().unwrap() = Some(datname);
                node.set(info);
                if src.discovers()
                    && last_discovery.is_none_or(|t| t.elapsed() >= Duration::from_secs(cc.discovery_interval_s.max(1)))
                {
                    match discover(&pool, &src, &cc).await {
                        Ok(dbs) => {
                            last_discovery = Some(tokio::time::Instant::now());
                            workers.retain(|d, tx| {
                                let keep = dbs.contains(d);
                                if !keep {
                                    eprintln!("collector {}: database {d} gone, stopped", src.name);
                                    let _ = tx.send(true);
                                    with_source(&src.name, |s| {
                                        s.databases.remove(&format!("{}_{d}", src.name));
                                    });
                                }
                                keep
                            });
                            for d in dbs {
                                if workers.contains_key(&d) {
                                    continue;
                                }
                                let cs = match conn_str_for_db(&src.conn_str, &d) {
                                    Ok(c) => c,
                                    Err(e) => {
                                        eprintln!("collector {}: {d}: {e}", src.name);
                                        continue;
                                    }
                                };
                                let (tx, rx) = watch::channel(false);
                                tokio::spawn(run_db(mk(format!("{}_{d}", src.name), cs, false, Some(d.clone())), rx));
                                workers.insert(d, tx);
                            }
                        }
                        Err(e) => eprintln!("collector {}: discovery: {}", src.name, err_text(&e)),
                    }
                }
                Duration::from_secs(cc.role_check_interval_s.max(1))
            }
            Err(e) => {
                if !logged_down {
                    eprintln!("collector {}: {}; retrying", src.name, err_text(&e));
                    logged_down = true;
                }
                with_db(&src.name, &src.name, |d| {
                    d.up = false;
                    if !format!("{e:#}").contains("(backoff)") {
                        d.last_error = Some(format!("probe: {}", err_text(&e)));
                        d.last_error_ms = Some(now_ms());
                    }
                });
                // the pool's backoff decides when a connect is tried again
                match pool.backing_off(&src.conn_str) {
                    Some(t) => t.saturating_duration_since(tokio::time::Instant::now()) + Duration::from_millis(10),
                    None => Duration::from_secs(cc.reconnect_min_s.max(1)),
                }
            }
        };
        tokio::select! {
            _ = stop.changed() => {}
            _ = tokio::time::sleep(wait) => {}
        }
        if *stop.borrow() || stop.has_changed().is_err() {
            break;
        }
    }
    let _ = main_stop.send(true);
    for tx in workers.values() {
        let _ = tx.send(true);
    }
}

// ---------------------------------------------------------------------------------------
// The set of sources: started, restarted on change, stopped when removed.

struct Running {
    fingerprint: u64,
    stop: watch::Sender<bool>,
}

/// What a source runs with; a change restarts it.
fn fingerprint(src: &Source, primary: &[Scheduled], standby: &[Scheduled], cc: &CollectorCfg) -> u64 {
    xxhash_rust::xxh3::xxh3_64(format!("{src:?}|{primary:?}|{standby:?}|{cc:?}").as_bytes())
}

/// Set when a replaced file made pgai-mon shut down to be restarted (main exits with this code).
pub static RESTART_REQUESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub const RESTART_EXIT_CODE: i32 = 75;

/// The link count of the file at `p` (by path, following symlinks); None when it cannot be stat'ed.
fn link_count(p: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(p).ok().map(|m| m.nlink())
}

/// A single-file bind mount keeps the inode it was mounted with: a host tool that replaces the
/// file (sed -i, Ansible, mv) leaves the container on the old one, whose link count by path is
/// then 0 (#523). Outside such a mount a path never shows link count 0.
#[derive(Default)]
pub struct ReplacedFiles {
    /// true: seen with link count >= 1, so a later 0 means replaced; false: no longer checked.
    armed: BTreeMap<PathBuf, bool>,
}

impl ReplacedFiles {
    /// The files whose link count went from >= 1 to 0 since they were first seen. Each is
    /// reported once. A file at 0 when first seen is never reported (file sharing that always
    /// says 0 would otherwise restart pgai-mon forever); one that cannot be stat'ed is looked
    /// at again next time.
    pub fn check(&mut self, files: &[PathBuf], nlink: impl Fn(&Path) -> Option<u64>) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for p in files {
            let Some(n) = nlink(p) else { continue };
            match self.armed.get(p) {
                None if n == 0 => {
                    eprintln!(
                        "collector: {} has link count 0 at start; replaced-file detection is off for it",
                        p.display()
                    );
                    self.armed.insert(p.clone(), false);
                }
                None => {
                    self.armed.insert(p.clone(), true);
                }
                Some(true) if n == 0 => {
                    self.armed.insert(p.clone(), false);
                    out.push(p.clone());
                }
                _ => {}
            }
        }
        out
    }
}

/// What a replaced file `p` leads to: true = restart (restart_on_replaced_files), false = a
/// warning and keep running. Logs either way.
fn restart_for_replaced(p: &Path, restart: bool) -> bool {
    if restart {
        eprintln!(
            "pgai-mon: {} was replaced or removed on the host; the container still sees the old file. \
             Exiting so Docker restarts pgai-mon with the new one. If the file was removed: remove the \
             directory Docker creates at that path (sudo rmdir), restore the file, then docker compose up -d.",
            p.display()
        );
    } else {
        eprintln!(
            "collector: {} was replaced or removed (link count 0): a single-file bind mount keeps the old \
             file; restart pgai-mon to read the new one",
            p.display()
        );
    }
    restart
}

/// Start, restart and stop sources to match the config: at start, on SIGHUP and every
/// collector.reload_interval_s (the config file, its sources_file and metrics.yml are read
/// again; a file that fails to load keeps the running set as it is).
pub async fn run_manager(initial: Config, ctx: CollectorCtx) {
    let mut running: BTreeMap<String, Running> = BTreeMap::new();
    let mut hup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).ok();
    let mut cfg = initial;
    let mut first = true;
    let mut replaced = ReplacedFiles::default();
    loop {
        let files: Vec<PathBuf> = [
            cfg.config_path.clone(),
            cfg.sources_file.clone(),
            Some(cfg.metrics_yml.clone()),
        ]
        .into_iter()
        .flatten()
        .collect();
        for p in replaced.check(&files, link_count) {
            if restart_for_replaced(&p, cfg.restart_on_replaced_files) {
                RESTART_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
                // the SIGTERM path: stop serving, flush, then main exits with RESTART_EXIT_CODE
                unsafe { libc::raise(libc::SIGTERM) };
                return;
            }
        }
        if !first {
            if let Some(p) = &cfg.config_path {
                match Config::load(p) {
                    Ok(c) => cfg = c,
                    Err(e) => eprintln!("collector: reload {}: {e}; keeping the running sources", p.display()),
                }
            }
        }
        first = false;
        apply_sources(&cfg, &ctx, &mut running);
        let every = cfg.collector.reload_interval_s;
        tokio::select! {
            _ = async {
                match hup.as_mut() {
                    Some(h) => { h.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => eprintln!("collector: SIGHUP: reloading sources"),
            _ = async {
                if every == 0 { std::future::pending::<()>().await } else { tokio::time::sleep(Duration::from_secs(every)).await }
            } => {}
        }
    }
}

fn apply_sources(cfg: &Config, ctx: &CollectorCtx, running: &mut BTreeMap<String, Running>) {
    let mf = match crate::metricdefs::load(&cfg.metrics_yml) {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "collector: metrics.yml {}: {e}; keeping the running sources",
                cfg.metrics_yml.display()
            );
            return;
        }
    };
    let sources = match crate::config::collect_sources(cfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("collector: {e}; keeping the running sources");
            return;
        }
    };
    let dict = crate::query::build_dict(Some(&mf), &mf.dict_intervals(&[&cfg.preset], &sources));
    if let Err(e) = crate::dictionary::Dictionary::new(dict).publish(&ctx.em.shared.scratch) {
        eprintln!("collector: dictionary not published: {e}; keeping the running sources");
        return;
    }
    let mut ctx = ctx.clone();
    ctx.em.cfg = cfg.collector.clone();
    let mut want: BTreeMap<String, (Source, Vec<Scheduled>, Vec<Scheduled>, u64)> = BTreeMap::new();
    for s in sources {
        match mf.for_source(&s, &cfg.preset) {
            Ok((p, sb)) => {
                let fp = fingerprint(&s, &p, &sb, &cfg.collector);
                want.insert(s.name.clone(), (s, p, sb, fp));
            }
            Err(e) => eprintln!("collector: source {}: {e}; skipped", s.name),
        }
    }
    running.retain(|name, r| {
        let keep = want.get(name).is_some_and(|w| w.3 == r.fingerprint);
        if !keep {
            let _ = r.stop.send(true);
            if want.contains_key(name) {
                eprintln!("collector: source {name} changed, restarting");
            } else {
                eprintln!("collector: source {name} removed, stopped");
                status().lock().unwrap().remove(name);
            }
        }
        keep
    });
    for (name, (s, p, sb, fp)) in want {
        if running.contains_key(&name) {
            continue;
        }
        let (tx, rx) = watch::channel(false);
        tokio::spawn(run_source(s, p, sb, ctx.clone(), rx));
        running.insert(
            name,
            Running {
                fingerprint: fp,
                stop: tx,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #523: link counts as a single-file bind mount shows them, per path and call.
    fn counts<'a>(seq: &'a [(&'a str, Option<u64>)]) -> impl Fn(&Path) -> Option<u64> + 'a {
        move |p: &Path| seq.iter().find(|(k, _)| Path::new(k) == p).and_then(|(_, n)| *n)
    }

    #[test]
    fn replaced_file_is_reported_once_after_it_was_seen_linked() {
        let files = [PathBuf::from("/c/pgai-mon.yml"), PathBuf::from("/c/instances.yml")];
        let mut r = ReplacedFiles::default();
        assert!(r
            .check(
                &files,
                counts(&[("/c/pgai-mon.yml", Some(1)), ("/c/instances.yml", Some(1))])
            )
            .is_empty());
        assert!(r
            .check(
                &files,
                counts(&[("/c/pgai-mon.yml", Some(1)), ("/c/instances.yml", Some(1))])
            )
            .is_empty());
        // sed -i on the host: the mount now shows link count 0
        let got = r.check(
            &files,
            counts(&[("/c/pgai-mon.yml", Some(1)), ("/c/instances.yml", Some(0))]),
        );
        assert_eq!(got, vec![PathBuf::from("/c/instances.yml")]);
        // reported once (the flag-off warning is not repeated every tick)
        assert!(r
            .check(
                &files,
                counts(&[("/c/pgai-mon.yml", Some(1)), ("/c/instances.yml", Some(0))])
            )
            .is_empty());
    }

    #[test]
    fn file_at_link_count_zero_from_the_start_is_never_reported() {
        // file sharing that always says 0 must not restart pgai-mon every tick
        let files = [PathBuf::from("/c/instances.yml")];
        let mut r = ReplacedFiles::default();
        for _ in 0..3 {
            assert!(r.check(&files, counts(&[("/c/instances.yml", Some(0))])).is_empty());
        }
        // and stays off even if it later shows 1 then 0
        assert!(r.check(&files, counts(&[("/c/instances.yml", Some(1))])).is_empty());
        assert!(r.check(&files, counts(&[("/c/instances.yml", Some(0))])).is_empty());
    }

    #[test]
    fn file_not_statable_yet_is_armed_when_it_appears() {
        let files = [PathBuf::from("/c/instances.yml")];
        let mut r = ReplacedFiles::default();
        assert!(r.check(&files, counts(&[("/c/instances.yml", None)])).is_empty());
        assert!(r.check(&files, counts(&[("/c/instances.yml", Some(1))])).is_empty());
        assert_eq!(
            r.check(&files, counts(&[("/c/instances.yml", Some(0))])),
            files.to_vec()
        );
    }

    #[test]
    fn a_real_file_replaced_by_rename_keeps_link_count_one_by_path() {
        // outside a single-file mount the path follows the new file: nothing to report
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("instances.yml");
        std::fs::write(&f, "[]").unwrap();
        let files = [f.clone()];
        let mut r = ReplacedFiles::default();
        assert!(r.check(&files, link_count).is_empty());
        let tmp = dir.path().join("instances.yml.tmp");
        std::fs::write(&tmp, "[]\n").unwrap();
        std::fs::rename(&tmp, &f).unwrap();
        assert!(r.check(&files, link_count).is_empty());
        assert_eq!(link_count(&f), Some(1));
    }

    #[test]
    fn replaced_file_restarts_only_with_the_setting() {
        let p = Path::new("/etc/pgai-mon/instances.yml");
        assert!(restart_for_replaced(p, true));
        assert!(!restart_for_replaced(p, false), "standalone: a warning, no exit");
    }

    #[test]
    fn image_config_restarts_on_replaced_files() {
        let c: Config = serde_yaml::from_str(include_str!("../docker/pgai-mon.yml")).unwrap();
        assert!(c.restart_on_replaced_files);
        let standalone: Config = serde_yaml::from_str("store_dir: /s\nmetrics_yml: /m.yml\n").unwrap();
        assert!(!standalone.restart_on_replaced_files);
    }

    #[tokio::test]
    async fn reload_publishes_dictionary_only_after_valid_inputs() {
        use crate::dictionary::Dictionary;
        let dir = tempfile::tempdir().unwrap();
        let mf = dir.path().join("metrics.yml");
        let sources = dir.path().join("instances.yml");
        let config = dir.path().join("mon.yml");
        let metric = |interval| {
            format!("metrics: {{slow: {{sqls: {{11: 'select 42 as v'}}}}}}\npresets: {{full: {{metrics: {{slow: {interval}}}}}}}\n")
        };
        let source = |interval| {
            format!("- name: r5cache_reload\n  conn_str: postgresql://localhost:1/postgres\n  custom_metrics: {{slow: {interval}}}\n")
        };
        std::fs::write(&mf, metric(30)).unwrap();
        std::fs::write(&sources, source(30)).unwrap();
        std::fs::write(
            &config,
            format!(
                "store_dir: {}\nmetrics_yml: {}\nsources_file: {}\n",
                dir.path().join("store").display(),
                mf.display(),
                sources.display()
            ),
        )
        .unwrap();
        let cfg = Config::load(&config).unwrap();
        let core = crate::store::StoreCore::open(&cfg.store_dir, &cfg.store).unwrap();
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let ctx = CollectorCtx {
            em: Emitter::new(core.shared.clone(), tx, cfg.collector.clone()),
            objects: Default::default(),
        };
        let mut running = BTreeMap::new();
        let current = || Dictionary::load(&core.shared.scratch).unwrap().unwrap();
        apply_sources(&cfg, &ctx, &mut running);
        let first = current();
        assert_eq!(first.entries[0].interval_s, Some(30));
        std::fs::write(&sources, source(3600)).unwrap();
        apply_sources(&cfg, &ctx, &mut running);
        let second = current();
        assert_ne!(first.version, second.version);
        assert_eq!(second.entries[0].interval_s, Some(3600));
        std::fs::write(&mf, metric(7200)).unwrap();
        apply_sources(&cfg, &ctx, &mut running);
        let third = current();
        assert_ne!(second.version, third.version);
        assert_eq!(third.entries[0].interval_s, Some(7200));
        for path in [&mf, &sources] {
            std::fs::write(path, "[malformed:").unwrap();
            apply_sources(&cfg, &ctx, &mut running);
            assert_eq!(current().version, third.version);
            std::fs::write(&mf, metric(7200)).unwrap();
        }
        // No await: the spawned sources never connect; runtime teardown cancels them.
    }

    fn sched(name: &str, interval_s: u64) -> Scheduled {
        Scheduled {
            name: name.into(),
            interval_s,
            def: serde_yaml::from_str("sqls: {11: 'select 1'}").unwrap(),
        }
    }

    #[test]
    fn job_phase_is_stable_bounded_and_spread() {
        assert_eq!(job_phase_ms("", "wait_events", 15), job_phase_ms("", "wait_events", 15));
        assert_ne!(
            job_phase_ms("", "wait_events", 30),
            job_phase_ms("", "pg_stat_activity", 30)
        );
        for name in ["wait_events", "pg_stat_activity", "locks", "up", ""] {
            assert!(job_phase_ms("", name, 15) < 15_000);
            assert!(job_phase_ms("", name, 3600) < 60_000, "capped at 60 s");
            assert!(job_phase_ms("", name, 1) < 1_000);
            assert!(job_phase_ms("", name, 0) < 1_000, "interval 0 runs every second");
        }
    }

    #[test]
    fn a_schedule_seed_spreads_tenants_and_keeps_the_old_phase_without_it() {
        // without a seed the phase is exactly the pre-seed value (dedicated boxes unchanged)
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in "wait_events".bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert_eq!(job_phase_ms("", "wait_events", 15), h % 15_000);
        // with seeds, 100 tenants do not all land on one phase for the same job
        let phases: std::collections::HashSet<u64> = (0..100)
            .map(|t| job_phase_ms(&format!("tenant-{t}"), "wait_events", 15))
            .collect();
        assert!(phases.len() > 90, "seeded phases collide too often: {}", phases.len());
        for t in 0..100 {
            assert!(job_phase_ms(&format!("tenant-{t}"), "wait_events", 15) < 15_000);
        }
    }

    #[test]
    fn a_long_seeded_job_waits_for_its_wall_clock_slot() {
        let iv = 7200;
        let now = 1_700_000_000_123u64;
        let d = wall_clock_delay_ms("tenant-1", "pg_table_bloat", iv, now);
        assert!(d < iv * 1000);
        // the slot is the same wall-clock instant whatever the start time
        let slot = now + d;
        let later = now + 1_234_567;
        let d2 = wall_clock_delay_ms("tenant-1", "pg_table_bloat", iv, later);
        assert_eq!((later + d2) % (iv * 1000), slot % (iv * 1000));
        // tenants get different slots for the same job
        let slots: std::collections::HashSet<u64> = (0..100)
            .map(|t| (now + wall_clock_delay_ms(&format!("tenant-{t}"), "pg_table_bloat", iv, now)) % (iv * 1000))
            .collect();
        assert!(slots.len() > 95);
    }

    #[test]
    fn a_slot_runs_first_at_once_then_at_its_phase() {
        let start = tokio::time::Instant::now();
        let phase = Duration::from_millis(job_phase_ms("", "locks", 30));
        let mut s = Slot {
            kind: JobKind::QueryTexts,
            interval_s: 30,
            phase,
            first: true,
            next: start,
            state: Arc::new(tokio::sync::Mutex::new(JobState {
                lost: false,
                retry: TimeoutRetry::default(),
                data: JobData::None,
            })),
        };
        let iv = Duration::from_secs(30);
        // the first run is at the start; the phase shift is no missed run
        assert_eq!(s.advance(start), 1);
        assert_eq!(s.next, start + iv + phase);
        assert_eq!(s.advance(start + iv + phase), 1);
        assert_eq!(s.next, start + 2 * iv + phase);
        // woken 2.5 intervals late: two runs missed, the phase kept
        assert_eq!(s.advance(start + 4 * iv + phase + iv / 2), 3);
        assert_eq!(s.next, start + 5 * iv + phase);
    }

    #[test]
    fn up_is_written_only_for_sources_with_a_scrape_job() {
        let mut l = BTreeMap::new();
        assert!(up_series(&l).is_none());
        l.insert("instance".to_string(), "pgwatch:9091".to_string());
        assert!(up_series(&l).is_none(), "an instance alone names no scrape job");
        l.insert("job".to_string(), "pgwatch-prometheus".to_string());
        let (id, metric, labels) = up_series(&l).unwrap();
        assert_eq!(metric, "up");
        // Prometheus's target labels only: no dbname, sys_id or custom tags
        assert_eq!(
            labels,
            vec![
                ("instance".to_string(), "pgwatch:9091".to_string()),
                ("job".to_string(), "pgwatch-prometheus".to_string())
            ]
        );
        assert_eq!(id, series_id("up", &labels));
    }

    #[test]
    fn up_follows_the_shortest_metric_interval() {
        assert_eq!(up_interval_s(&[]), None);
        assert_eq!(
            up_interval_s(&[sched("db_stats", 30), sched("wait_events", 15), sched("x", 0)]),
            Some(15)
        );
        let full = [sched("db_stats", 15), sched("wait_events", 30), sched("archiver", 15)];
        assert_eq!(up_driver(&full), Some(("wait_events".to_string(), 30)));
        assert_eq!(up_driver(&full[..1]), Some(("db_stats".to_string(), 15)));
        assert_eq!(
            up_driver(&[full[0].clone(), full[2].clone()]),
            Some(("archiver".to_string(), 15))
        );
        assert_eq!(up_driver(&[]), None);
    }

    #[test]
    fn up_says_whether_the_driver_collects() {
        let now = 1_000_000;
        assert_eq!(up_value(None, 0, now, 15), None, "never ran: nothing");
        assert_eq!(up_value(Some(now - 1_000), 3, now, 15), Some(1.0), "fresh");
        assert_eq!(
            up_value(Some(now - 22_500), 3, now, 15),
            Some(1.0),
            "1.5 intervals: still up"
        );
        assert_eq!(
            up_value(Some(now - 22_501), 3, now, 15),
            Some(0.0),
            "stale: hangs or fails"
        );
        assert_eq!(up_value(None, 2, now, 15), Some(0.0), "ran, never succeeded");
    }

    #[test]
    fn row_fields_follow_the_pgwatch_sink() {
        let mut ts = 7;
        let cols = vec![
            ("epoch_ns", PgVal::Int(5_000_000_000)),
            ("tag_datname", PgVal::Text("app".into())),
            ("tag_queryid", PgVal::Int(-42)),
            ("tag_empty", PgVal::Text(String::new())),
            ("tag_null", PgVal::Null),
            ("calls", PgVal::Int(3)),
            ("ratio", PgVal::Float(0.5)),
            ("on", PgVal::Bool(true)),
            ("bytes", PgVal::Numeric(1e20)),
            ("unit", PgVal::Text("kB".into())),
            ("query", PgVal::Text("select 1".into())),
            ("blank", PgVal::Text(String::new())),
            ("relid", PgVal::Other("16384".into())),
            ("nothing", PgVal::Null),
        ];
        let mut classes = BTreeMap::new();
        classes.insert(
            "m".to_string(),
            BTreeMap::from([("query".to_string(), "drop".to_string())]),
        );
        let (labels, fields) = row_fields("m", &cols, &classes, true, &mut ts);
        assert_eq!(ts, 5000, "epoch_ns is the sample time, in ms");
        assert_eq!(
            labels,
            BTreeMap::from([
                ("datname".to_string(), "app".to_string()),
                ("queryid".to_string(), "-42".to_string()),
                ("unit".to_string(), "kB".to_string()),
            ])
        );
        assert_eq!(
            fields,
            vec![
                ("calls".to_string(), 3.0),
                ("ratio".to_string(), 0.5),
                ("on".to_string(), 1.0)
            ]
        );
        let (_, fields) = row_fields("m", &cols, &classes, false, &mut ts);
        assert!(
            fields.contains(&("bytes".to_string(), 1e20)),
            "NUMERIC kept when drop_numeric is off"
        );
    }

    #[test]
    fn base_labels_override_row_tags_except_dbname() {
        let base = vec![
            ("dbname".to_string(), "src".to_string()),
            ("env".to_string(), "prod".to_string()),
            ("sys_id".to_string(), "1".to_string()),
        ];
        let row = BTreeMap::from([
            ("dbname".to_string(), "from_row".to_string()),
            ("env".to_string(), "row".to_string()),
            ("relname".to_string(), "t".to_string()),
        ]);
        assert_eq!(
            series_labels(&base, row),
            vec![
                ("dbname".to_string(), "from_row".to_string()),
                ("env".to_string(), "prod".to_string()),
                ("relname".to_string(), "t".to_string()),
                ("sys_id".to_string(), "1".to_string()),
            ]
        );
    }

    #[test]
    fn timeout_retry_policy_and_slot_boundary() {
        let cfg = CollectorCfg::default();
        let now = tokio::time::Instant::now();
        let next = now + Duration::from_secs(7200);
        let mut retry = TimeoutRetry::default();
        for attempt in 1..=40 {
            retry.schedule(Some("55P03"), &cfg, 7200, now, next);
            let delay = retry.due.unwrap() - now;
            let cap = (30.0 * 2f64.powi(attempt - 1)).min(600.0);
            assert!(delay.as_secs_f64() >= cap / 2.0 && delay.as_secs_f64() < cap);
        }
        for code in [None, Some("08006"), Some("57P01"), Some("42601")] {
            retry.schedule(code, &cfg, 7200, now, next);
            assert!(retry.due.is_none());
        }
        for interval in [1, 30, 60] {
            retry.schedule(Some("55P03"), &cfg, interval, now, next);
            assert!(retry.due.is_none(), "short jobs keep their cadence");
        }
        retry = TimeoutRetry::default();
        retry.schedule(Some("57014"), &cfg, 7200, now, next);
        assert_eq!(retry.due, Some(now + Duration::from_secs(300)));
        retry.schedule(Some("55P03"), &cfg, 7200, now, next);
        retry.schedule(Some("57014"), &cfg, 7200, now, next);
        assert_eq!(retry.due, Some(now + Duration::from_secs(900)));
        retry.schedule(Some("57014"), &cfg, 7200, now, next);
        assert!(retry.due.is_none(), "only two statement retries per slot");
        for remaining in [0, 1, 300, 301] {
            let mut retry = TimeoutRetry::default();
            retry.schedule(Some("57014"), &cfg, 7200, now, now + Duration::from_secs(remaining));
            assert_eq!(retry.due.is_some(), remaining > 300);
        }
        retry.schedule(Some("55P03"), &cfg, 7200, now, now - Duration::from_secs(1));
        assert!(retry.due.is_none(), "a run finishing after its slot cannot retry");
        let cfg = CollectorCfg {
            timeout_retry_min_s: 2,
            timeout_retry_max_s: 4,
            ..cfg
        };
        retry = TimeoutRetry::default();
        retry.schedule(Some("55P03"), &cfg, 7200, now, next);
        assert!((1.0..2.0).contains(&(retry.due.unwrap() - now).as_secs_f64()));
    }

    #[tokio::test(start_paused = true)]
    async fn retry_deadline_wakes_scheduler_and_dispatches_once() {
        let now = tokio::time::Instant::now();
        let due = now + Duration::from_secs(300);
        let mut slot = Slot {
            kind: JobKind::QueryTexts,
            interval_s: 7200,
            phase: Duration::ZERO,
            first: false,
            next: now + Duration::from_secs(7200),
            state: Arc::new(tokio::sync::Mutex::new(JobState {
                lost: false,
                retry: TimeoutRetry {
                    due: Some(due),
                    slot_end: Some(now + Duration::from_secs(7200)),
                    ..Default::default()
                },
                data: JobData::None,
            })),
        };
        assert!(slot.take_pending(now, false).is_none());
        tokio::time::sleep_until(slot.wake_at()).await;
        assert_eq!(tokio::time::Instant::now(), due);
        let (guard, retry) = slot.take_pending(due, false).unwrap();
        assert!(retry);
        assert!(slot.take_pending(due, true).is_none(), "a busy job is left alone");
        assert_eq!(slot.wake_at(), slot.next, "no spinning on a consumed deadline");
        drop(guard);
        assert!(
            slot.take_pending(due, true).is_none(),
            "outage wake cannot duplicate retry"
        );
        {
            let mut state = slot.state.lock().await;
            state.lost = true;
            state.retry.due = Some(due);
        }
        let (mut guard, retry) = slot.take_pending(due, true).unwrap();
        assert!(retry, "simultaneous outage and retry get one guard");
        assert!(slot.take_pending(due, true).is_none());
        // Rebuild while the old run holds the guard, then let that run time out.
        let old_next = slot.next;
        slot.next += Duration::from_secs(1);
        assert!(slot.take_regular().is_err());
        guard.lost = false;
        guard
            .retry
            .schedule(Some("55P03"), &CollectorCfg::default(), 7200, due, old_next);
        drop(guard);
        assert_eq!(slot.wake_at(), slot.next);
        assert!(slot.take_pending(old_next, false).is_none());
        {
            let mut state = slot.state.lock().await;
            state.retry.due = Some(due);
            state.retry.slot_end = Some(slot.next);
        }
        // The regular path advances and clears any pending retry before spawning.
        let next = slot.next;
        slot.advance(next);
        let mut guard = slot.take_regular().unwrap();
        guard.lost = false;
        drop(guard);
        assert!(slot.take_pending(next, true).is_none());
        assert_eq!(slot.wake_at(), slot.next);
    }

    #[test]
    fn backoff_grows_with_jitter_and_a_cap() {
        for n in 1..40 {
            let d = backoff_delay(2, 120, n).as_secs_f64();
            let full = (2f64 * 2f64.powi(n as i32 - 1)).min(120.0);
            assert!(d >= full * 0.5 && d < full, "attempt {n}: {d}");
        }
        let ds: HashSet<u64> = (0..20).map(|_| backoff_delay(2, 120, 5).as_micros() as u64).collect();
        assert!(ds.len() > 1, "jitter");
    }

    #[test]
    fn backoff_counts_a_round_once_and_forgets_an_old_streak() {
        let t0 = tokio::time::Instant::now();
        let s = Duration::from_secs;
        assert_eq!(next_attempt(None, t0, 120), Some(1));
        // a connect that failed beside the one already counted
        assert_eq!(next_attempt(Some((1, t0 + s(2))), t0, 120), None);
        // the next try after the backoff: the streak grows
        assert_eq!(next_attempt(Some((6, t0)), t0 + s(5), 120), Some(7));
        // the last failure is from an outage that ended long ago
        assert_eq!(next_attempt(Some((6, t0)), t0 + s(300), 120), Some(1));
    }

    #[test]
    fn job_timeouts_and_heavy_jobs() {
        let cfg = CollectorCfg::default();
        let mut m = sched("db_size", 300);
        assert_eq!(job_timeout(&JobKind::Metric(m.clone()), &cfg), (15, false));
        m.def.statement_timeout_seconds = Some(300);
        assert_eq!(job_timeout(&JobKind::Metric(m), &cfg), (300, true));
        assert_eq!(job_timeout(&JobKind::Objects, &cfg), (60, true));
        assert_eq!(job_timeout(&JobKind::QueryTexts, &cfg), (15, false));
    }

    #[test]
    fn go_formats_for_tag_values() {
        assert_eq!(go_float(0.5), "0.5");
        assert_eq!(go_float(3.0), "3");
        assert_eq!(go_float(123456.0), "123456");
        assert_eq!(go_float(1234567.0), "1.234567e+06");
        assert_eq!(go_float(1e20), "1e+20");
        assert_eq!(go_float(0.0001), "0.0001");
        assert_eq!(go_float(0.00001), "1e-05");
        assert_eq!(go_float(-2.5e-7), "-2.5e-07");
        assert_eq!(go_float(f64::NAN), "NaN");
        assert_eq!(go_float(f64::NEG_INFINITY), "-Inf");
        assert_eq!(go_time_utc(0), "1970-01-01 00:00:00 +0000 UTC");
        assert_eq!(go_time_utc(1_704_164_645_123_400), "2024-01-02 03:04:05.1234 +0000 UTC");
        assert_eq!(go_time_utc(-1), "1969-12-31 23:59:59.999999 +0000 UTC");
        assert_eq!(go_time_utc(951_782_400_000_000), "2000-02-29 00:00:00 +0000 UTC");
    }

    #[test]
    fn structure_rows_carry_the_series_identity() {
        let src: Source =
            serde_yaml::from_str("{name: prod1, conn_str: x, custom_tags: {cluster: main, node_name: n1, env: p}}")
                .unwrap();
        assert_eq!(
            source_id(&src),
            SourceId {
                source: Some("prod1".into()),
                cluster: Some("main".into()),
                node_name: Some("n1".into()),
            }
        );
        let bare: Source = serde_yaml::from_str("{name: x, conn_str: y}").unwrap();
        assert_eq!(source_id(&bare).cluster, None);
    }

    #[test]
    fn a_late_job_does_not_bring_back_a_removed_source() {
        status().lock().unwrap().insert("ghost".into(), SourceStatus::default());
        with_db("ghost", "ghost", |d| d.up = true);
        assert!(source_status("ghost").unwrap().databases["ghost"].up);
        status().lock().unwrap().remove("ghost");
        with_db("ghost", "ghost", |d| d.up = true);
        assert!(source_status("ghost").is_none());
    }

    #[test]
    fn pg_statistic_fallback_rewrites_bloat_queries_with_not_inherited() {
        let mf = crate::metricdefs::load(std::path::Path::new("metrics.yml")).unwrap();
        for name in ["pg_btree_bloat", "pg_table_bloat"] {
            let def = mf.metrics.get(name).unwrap_or_else(|| panic!("missing {name}"));
            let sql = def.sql_for(17).unwrap();
            assert!(
                sql.contains("join postgres_ai.pg_statistic"),
                "{name} should join postgres_ai.pg_statistic"
            );
            let rewritten = rewrite_pg_statistic_fallback(sql);
            assert!(
                !rewritten.contains("join postgres_ai.pg_statistic"),
                "{name} fallback still joins postgres_ai.pg_statistic"
            );
            assert!(
                rewritten.contains("from pg_catalog.pg_stats where not inherited"),
                "{name} fallback must filter where not inherited"
            );
        }
    }

    #[test]
    fn password_url_deserializes_on_source_and_changes_fingerprint() {
        let s1: Source = serde_yaml::from_str("{name: sb, conn_str: 'postgresql://u.ref@h:5432/postgres'}").unwrap();
        let s2: Source = serde_yaml::from_str(
            "{name: sb, conn_str: 'postgresql://u.ref@h:5432/postgres', password_url: 'http://instance-jobs:9188/supabase/db-token'}",
        )
        .unwrap();
        assert_eq!(s1.password_url, None);
        assert_eq!(
            s2.password_url.as_deref(),
            Some("http://instance-jobs:9188/supabase/db-token")
        );
        let cc = CollectorCfg::default();
        assert_ne!(fingerprint(&s1, &[], &[], &cc), fingerprint(&s2, &[], &[], &cc));
    }

    /// A pooler that refuses every login with `code`/`message`; counts the logins.
    async fn refusing_pooler(code: &'static str, message: &'static str) -> (u16, Arc<std::sync::atomic::AtomicUsize>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let logins = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let n = logins.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::spawn(async move {
                    loop {
                        let len = sock.read_i32().await.unwrap() as usize;
                        let mut body = vec![0u8; len - 4];
                        sock.read_exact(&mut body).await.unwrap();
                        // SSLRequest / GSSENCRequest: not supported
                        if body.len() == 4 && body[..2] == [0x04, 0xd2] {
                            sock.write_all(b"N").await.unwrap();
                            continue;
                        }
                        break;
                    }
                    // slow enough that the other connects arrive meanwhile
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    let mut fields = Vec::new();
                    for (k, v) in [(b'S', "FATAL"), (b'V', "FATAL"), (b'C', code), (b'M', message)] {
                        fields.push(k);
                        fields.extend_from_slice(v.as_bytes());
                        fields.push(0);
                    }
                    fields.push(0);
                    let mut msg = vec![b'E'];
                    msg.extend_from_slice(&(fields.len() as i32 + 4).to_be_bytes());
                    msg.extend_from_slice(&fields);
                    let _ = sock.write_all(&msg).await;
                });
            }
        });
        (port, logins)
    }

    /// A token relay: "t1", or "t2" for `?refresh=1`. Counts (requests, refreshes).
    async fn token_relay() -> (String, Arc<Mutex<(usize, usize)>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/supabase/db-token", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new((0, 0)));
        let s = seen.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap();
                let refresh = String::from_utf8_lossy(&buf[..n]).contains("refresh=1");
                {
                    let mut s = s.lock().unwrap();
                    s.0 += 1;
                    s.1 += refresh as usize;
                }
                let body = if refresh {
                    r#"{"token":"t2"}"#
                } else {
                    r#"{"token":"t1"}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        (url, seen)
    }

    /// Four sessions of two databases of one node connect at once to a pooler that refuses
    /// the login: one login is tried (two with the refresh of a rejected token), the others
    /// get the node's backoff, and the cause decides refresh and backoff.
    #[tokio::test]
    async fn token_login_failures_connect_single_flight_and_back_off_the_node() {
        let cases: [(&str, &str, usize, usize, u64, &str); 3] = [
            (
                "XX000",
                "Too many authentication failures from 127.0.0.1, new connections are temporarily blocked",
                1,
                0,
                150,
                "temporarily blocks this client",
            ),
            (
                "28P01",
                "password authentication failed for user \"postgresai_user_1.ref\"",
                2,
                1,
                150,
                TOKEN_REJECTED,
            ),
            (
                "28000",
                "JIT authentication is not enabled for user \"postgresai_user_1.ref\"",
                1,
                0,
                300,
                "Database Token Access is not enabled",
            ),
        ];
        for (code, message, want_logins, want_refreshes, backoff_s, cause) in cases {
            let (port, logins) = refusing_pooler(code, message).await;
            let (url, relay) = token_relay().await;
            let cfg = CollectorCfg {
                max_sessions_per_node: 4,
                ..CollectorCfg::default()
            };
            let pool = NodePool::with_password_url(cfg, Some(url));
            let dsn = |db: &str| format!("host=127.0.0.1 port={port} user=u dbname={db} sslmode=disable");
            let (a, b) = (dsn("a"), dsn("b"));
            let tasks: Vec<_> = [&a, &b, &a, &b]
                .map(|c| {
                    let (pool, c) = (pool.clone(), c.clone());
                    tokio::spawn(async move { pool.acquire(&c).await.map(|_| ()) })
                })
                .into_iter()
                .collect();
            let mut errs: Vec<String> = Vec::new();
            for t in tasks {
                errs.push(format!("{:#}", t.await.unwrap().unwrap_err()));
            }
            assert_eq!(
                logins.load(std::sync::atomic::Ordering::SeqCst),
                want_logins,
                "{message}: {errs:?}"
            );
            assert_eq!(
                *relay.lock().unwrap(),
                (1 + want_refreshes, want_refreshes),
                "{message}"
            );
            let (backing_off, failed): (Vec<_>, Vec<_>) = errs.iter().partition(|e| e.contains("(backoff)"));
            assert_eq!(failed.len(), 1, "{message}: {errs:?}");
            assert!(failed[0].contains(cause), "{message}: {}", failed[0]);
            for e in backing_off {
                assert!(e.contains("to this node") && e.contains(cause), "{message}: {e}");
            }
            // both databases wait the node's backoff
            for c in [&a, &b] {
                let left = pool.backing_off(c).unwrap() - tokio::time::Instant::now();
                assert!(left > Duration::from_secs(backoff_s - 5), "{message}: {left:?}");
                assert!(left <= Duration::from_secs(backoff_s), "{message}: {left:?}");
            }
            assert_eq!(pool.open_sessions(), 0);
        }
    }

    #[test]
    fn token_refresh_at_most_once_per_auth_backoff() {
        let pool = NodePool::with_password_url(CollectorCfg::default(), Some("http://127.0.0.1:1/t".into()));
        assert!(pool.take_refresh());
        assert!(!pool.take_refresh());
        *pool.last_refresh.lock().unwrap() = tokio::time::Instant::now().checked_sub(AUTH_BACKOFF);
        assert!(pool.take_refresh());
        assert!(!pool.take_refresh());
    }

    #[test]
    fn node_backoff_by_login_error() {
        let blocked = AuthFailure::Throttled("blocked");
        let setup = AuthFailure::Setup("setup");
        assert_eq!(node_backoff_for(Some(blocked), true), Some((AUTH_BACKOFF, "blocked")));
        // plain-password sources back off the database only, for every login error
        assert_eq!(node_backoff_for(Some(blocked), false), None);
        assert_eq!(node_backoff_for(Some(setup), false), None);
        assert_eq!(node_backoff_for(Some(setup), true), Some((AUTH_SETUP_BACKOFF, "setup")));
        assert_eq!(
            node_backoff_for(Some(AuthFailure::Refresh), true),
            Some((AUTH_BACKOFF, TOKEN_REJECTED))
        );
        // without a token, a wrong password backs off its database only, as before
        assert_eq!(node_backoff_for(Some(AuthFailure::Refresh), false), None);
        assert_eq!(node_backoff_for(None, true), None);
        assert!(AUTH_BACKOFF >= Duration::from_secs(150) && AUTH_SETUP_BACKOFF >= AUTH_BACKOFF);
    }

    #[test]
    fn a_null_row_has_only_null_values() {
        let ts = ("epoch_ns", PgVal::Int(1));
        let tag = ("tag_table_name", PgVal::Text("t".into()));
        let all_null = [ts.clone(), tag.clone(), ("a", PgVal::Null), ("b", PgVal::Null)];
        assert!(is_null_row(&all_null));
        assert!(!is_null_row(&[tag.clone(), ("a", PgVal::Null), ("b", PgVal::Int(0))]));
        assert!(!is_null_row(&[ts, tag.clone()]), "no value column");
        assert!(!is_null_row(&[("tag_x", PgVal::Null), ("a", PgVal::Int(1))]));
    }

    fn labels(kv: &[(&str, &str)]) -> Vec<(String, String)> {
        kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn a_null_row_repeats_the_previous_series_of_its_object() {
        // a series of table `t` in schema `sch`, size class `c`
        let s = |metric: &str, sch: &str, c: &str, t: &str, value: f64| LastSeries {
            metric: metric.into(),
            labels: labels(&[("schema", sch), ("size_class", c), ("table_name", t)]),
            value,
        };
        let last: HashMap<u64, LastSeries> = [
            (1, s("m_size", "a", "3", "big", 9e8)),
            (2, s("m_idx", "a", "3", "big", 5e8)),
            (3, s("m_size", "a", "0", "small", 8e3)),
            (4, s("m_size", "b", "3", "big", 7e8)),
        ]
        .into_iter()
        .collect();
        // big in schema a could not be read: no size class, no values
        let null_rows = vec![labels(&[("schema", "a"), ("table_name", "big")])];
        let cur: HashMap<u64, f64> = [(3, 8e3), (4, 7e8)].into_iter().collect();
        let got: Vec<(u64, f64)> = carried_series(&null_rows, &last, &cur)
            .into_iter()
            .map(|(id, s)| (id, s.value))
            .collect();
        assert_eq!(got, vec![(1, 9e8), (2, 5e8)]);
        // a series this run wrote itself is not repeated
        let cur: HashMap<u64, f64> = [(1, 1.0)].into_iter().collect();
        let carried = carried_series(&null_rows, &last, &cur);
        assert_eq!(carried.iter().map(|(id, _)| *id).collect::<Vec<_>>(), vec![2]);
        // a NULL row of an object the previous run did not have repeats nothing
        let new = vec![labels(&[("schema", "a"), ("table_name", "new")])];
        assert!(carried_series(&new, &last, &HashMap::new()).is_empty());
        assert!(carried_series(&[], &last, &HashMap::new()).is_empty());
    }
}
