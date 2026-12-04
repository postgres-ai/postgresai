#!/usr/bin/env python3
"""Live PG19 contract gate. Disposable CI service only; never target a user's DB.

Runs prepare-db's actual role/helpers, every version-selected metric (including
installed index_pilot), pgss 1.12 -> 1.13, and the real pgai-mon binary. Empty
progress views are executed/type-checked, not claimed as active workload coverage.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import time
import urllib.request

import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFS = yaml.safe_load((ROOT / 'mon/metrics.yml').read_text())
URL = os.environ.get('PGAI_TEST_PG_URL', '')
OUT = ROOT / 'pg19-evidence'


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def sql_for(definition, major=19):
    versions = [v for v in definition['sqls'] if float(v) <= major]
    if not versions:
        return None
    sql = definition['sqls'][max(versions, key=float)].strip()
    return None if sql.startswith(';') else sql


def connect(url):
    return psycopg.connect(url, autocommit=True, row_factory=dict_row)


def setup():
    with connect(URL) as c:
        assert c.execute("select current_setting('server_version_num')::int / 10000 as v").fetchone()['v'] == 19
        c.execute("create extension pg_stat_statements version '1.10'")
    run('bun', 'cli/bin/postgres-ai.ts', 'prepare-db', URL, '--password', 'pg19-monitor-ci')
    parts = conninfo_to_dict(URL)
    parts.update(user='postgres_ai_mon', password='pg19-monitor-ci')
    mon = make_conninfo(**parts)
    with connect(URL) as c:
        # Actual component DDL, not a hand-made substitute for extension metrics.
        c.execute((ROOT / 'components/index_pilot/index_pilot_tables.sql').read_text())
        c.execute('grant usage on schema index_pilot to postgres_ai_mon')
        c.execute('grant select on all tables in schema index_pilot to postgres_ai_mon')
        c.execute('create table pg19_metric_fixture(id int primary key, payload text)')
        c.execute("insert into pg19_metric_fixture select i, repeat('x',100) from generate_series(1,5000) i")
        c.execute('create index pg19_unused_idx on pg19_metric_fixture ((id + 1))')
        c.execute('create index pg19_reset_idx on pg19_metric_fixture ((id + 2))')
        c.execute('analyze pg19_metric_fixture')
        # More than the top-N bound; score view must still return exactly 100.
        for i in range(105):
            c.execute(f'create table pg19_score_{i:03d}(id int)')
        c.execute("select pg_stat_reset_single_table_counters('pg19_metric_fixture'::regclass)")
        c.execute("select pg_stat_reset_single_table_counters('pg19_metric_fixture_pkey'::regclass)")
        c.execute('set enable_seqscan=off')
        for _ in range(120):
            c.execute('select * from pg19_metric_fixture where id=42').fetchall()
        # Exercise the Phase3b case: used index, reset, then first unused reading.
        c.execute('select * from pg19_metric_fixture where id + 2 = 44').fetchall()
        c.execute('select pg_stat_force_next_flush()')
        c.execute('select pg_stat_clear_snapshot()')
        assert c.execute("select idx_scan from pg_stat_all_indexes where indexrelid='pg19_reset_idx'::regclass").fetchone()['idx_scan'] >= 1
        c.execute("select pg_stat_reset_single_table_counters('pg19_reset_idx'::regclass)")
        c.execute("select pg_create_logical_replication_slot('pg19_logical', 'test_decoding', false, false, true)")
        c.execute("select pg_create_physical_replication_slot('pg19_physical')")
        c.execute("create subscription pg19_disabled connection 'host=127.0.0.1 dbname=postgres' publication pg19_unused with (connect=false)")
        # Force the pgss metric's >=3 calls / >=1000ms admission threshold.
        for _ in range(3):
            c.execute('select pg_sleep(0.4)')
        c.execute('select pg_stat_force_next_flush()')
    with connect(URL) as c:
        c.execute('create database pg19_subscription_other')
    other_parts = conninfo_to_dict(URL)
    other_parts['dbname'] = 'pg19_subscription_other'
    with connect(make_conninfo(**other_parts)) as c:
        c.execute("create subscription pg19_foreign connection 'host=127.0.0.1 dbname=postgres' publication unused with (connect=false)")
    with connect(mon) as c:
        assert c.execute('select rolsuper from pg_roles where rolname=current_user').fetchone()['rolsuper'] is False
    return mon


# New numeric columns must be numeric samples, not silently dropped NUMERIC/timestamp/oid.
FIELDS = {
    'pg_stat_statements': ['wal_buffers_full', 'parallel_workers_to_launch', 'parallel_workers_launched', 'generic_plan_calls', 'custom_plan_calls'],
    'wal': ['wal_fpi_bytes'],
    'replication_slots': ['mem_exceeded_count', 'slotsync_skip_count', 'slotsync_last_skip'],
    'replication_slots_standby': ['mem_exceeded_count', 'slotsync_skip_count', 'slotsync_last_skip'],
    'pg_stat_all_indexes': ['stats_reset'],
    'unused_indexes': ['stats_reset'],
    'pg_stat_all_tables': ['stats_reset'],
    'pg_stat_database_conflicts': ['confl_active_logicalslot', 'stats_reset'],
    'pg_vacuum_progress': ['delay_time'],
    'pg_stat_progress_analyze': ['delay_time'],
    'pg_stat_lock': ['waits', 'wait_time', 'fastpath_exceeded', 'stats_reset'],
    'pg_stat_autovacuum_scores': ['score','xid_score','mxid_score','vacuum_score','vacuum_insert_score','analyze_score','do_vacuum','do_analyze','for_wraparound'],
    'pg_stat_progress_repack': ['heap_blks_total','heap_blks_scanned','heap_tuples_inserted','heap_tuples_updated','heap_tuples_deleted','index_rebuild_count'],
    'pg_stat_recovery': ['promote_triggered','last_replayed_read_lsn','last_replayed_end_lsn','last_replayed_tli','replay_end_lsn','replay_end_tli','recovery_last_xact_time','current_chunk_start_time'],
    'pg_stat_subscription_stats': ['sync_seq_error_count','sync_table_error_count','confl_update_deleted'],
}


def execute_all(url, label, old_extension=False):
    results = {}
    expected_samples = set()
    with connect(url) as c:
        c.execute("set default_transaction_read_only=on; set lock_timeout='100ms'; set search_path=pg_catalog,public")
        for name, definition in DEFS['metrics'].items():
            sql = sql_for(definition)
            if sql is None:
                results[name] = {'disabled_by_version': True}
                continue
            c.execute("select set_config('statement_timeout', %s, false)", (str(definition.get('statement_timeout_seconds', 15))+'s',))
            cur = c.execute(sql)
            rows = cur.fetchall()
            types = {d.name: d.type_code for d in cur.description}
            for field in FIELDS.get(name, []):
                assert types.get(field) in (16, 20, 23, 700, 701), (name, field, types)
                if any(row[field] is not None for row in rows):
                    expected_samples.add(f"pgwatch_{definition.get('storage_name', name)}_{field}")
            if name in FIELDS and name not in ('pg_stat_statements', 'replication_slots', 'pg_stat_all_tables', 'pg_stat_all_indexes', 'unused_indexes'):
                assert len(rows) <= 100, (name, len(rows))
            if name == 'pg_stat_statements':
                assert rows, 'fixture must reach pgss admission threshold'
                for r in rows:
                    for f in ['wal_buffers_full','parallel_workers_to_launch','parallel_workers_launched']:
                        assert r[f] is not None, (label, f)
                    for f in ['generic_plan_calls','custom_plan_calls']:
                        assert (r[f] is None) == old_extension, (label, f, r[f])
            if name == 'replication_slots':
                assert {'pg19_physical','pg19_logical'} <= {r['tag_slot_name'] for r in rows}
                logical = next(r for r in rows if r['tag_slot_name']=='pg19_logical')
                assert logical['mem_exceeded_count'] is not None
            if name == 'pg_stat_autovacuum_scores':
                assert len(rows) == 100, len(rows)
                assert rows[0]['score'] >= rows[-1]['score']
            if name in ('pg_stat_all_tables','pg_stat_all_indexes'):
                fixture = [r for r in rows if r['tag_relname']=='pg19_metric_fixture']
                assert fixture and fixture[0]['stats_reset'] is not None, (name, fixture)
                assert all(r['stats_reset'] is None for r in rows if r['tag_relname']=='$other$')
            if name == 'unused_indexes':
                reset = next(r for r in rows if r['tag_index_name'] == 'pg19_reset_idx')
                assert reset['stats_reset'] is not None and reset['idx_scan'] == 0, reset
                assert any(r['tag_index_name'] == 'pg19_unused_idx' for r in rows)
                assert all(r['stats_reset'] is None for r in rows if r['tag_index_name'] == '$other$')
            if name == 'pg_stat_subscription_stats':
                assert {r['tag_subname'] for r in rows} == {'pg19_disabled'}, rows
            if name == 'multixact_size':
                assert rows[0]['status_code'] == 0, rows
                assert rows[0]['members_bytes'] is not None
            if name == 'pg_stat_io':
                assert rows and 'read_bytes_mb' in rows[0] and 'write_bytes_mb' in rows[0]
            results[name] = {'rows': len(rows), 'columns': list(types)}
            print(f'{label}: {name}: PASS ({len(rows)} rows)', flush=True)
    (OUT / f'{label}.json').write_text(json.dumps(results, indent=2))
    return {n for n, r in results.items() if 'disabled_by_version' not in r}, expected_samples


def http_sql(port, sql):
    request = urllib.request.Request(f'http://127.0.0.1:{port}/sql?format=objects', data=sql.encode(), headers={'Content-Type':'text/plain'})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)['rows']


def collector(url, label, expected, expected_samples, standby=False):
    with tempfile.TemporaryDirectory(prefix='pg19-mon-') as d:
        tmp = Path(d)
        defs = copy.deepcopy(DEFS)
        # Execute even role-specific SQL on this primary to catch parse/runtime
        # errors. This is an execution gate, not proof of standby workload data.
        if not standby:
            for definition in defs['metrics'].values():
                definition.pop('node_status', None)
        defs['presets']['pg19_gate'] = {'metrics': {n: 3600 for n in expected}}
        (tmp/'metrics.yml').write_text(yaml.safe_dump(defs))
        config = {'store_dir':str(tmp/'store'), 'metrics_yml':str(tmp/'metrics.yml'),
                  'macros_sql':str(ROOT/'mon/sql/macros.sql'),
                  'preset':'pg19_gate', 'sources':[{'name':label, 'conn_str':url, 'custom_tags':{'cluster':'pg19-ci','node_name':label}}],
                  'store':{'flush_interval_s':1}, 'http':{'listen':'127.0.0.1:18769','auth':{'disabled':True}},
                  'collector':{'self_metrics_interval_s':1}}
        (tmp/'config.yml').write_text(yaml.safe_dump(config))
        with (OUT/f'{label}-collector.log').open('w') as log:
            proc = subprocess.Popen([str(ROOT/'bin/pgai-mon'),'run','--config',str(tmp/'config.yml')], stdout=log, stderr=log)
            try:
                deadline = time.monotonic()+180
                seen = set()
                while time.monotonic()<deadline:
                    assert proc.poll() is None, f'pgai-mon exited; see {label}-collector.log'
                    try:
                        rows = http_sql(18769,"select distinct labels['metric'] as name from series where metric='pgai_mon_metric_duration_ms'")
                        seen = {r['name'] for r in rows}
                        if expected <= seen:
                            break
                    except (OSError, ValueError):
                        pass
                    time.sleep(1)
                assert expected <= seen, f'metrics not collected: {sorted(expected-seen)}'
                rows = http_sql(18769,"select metric, max(value) as value from metrics where metric like 'pgai_mon%error%' group by metric")
                assert all(r['value']==0 for r in rows), rows
                stored = http_sql(18769,"select distinct metric from series where metric like 'pgwatch_%'")
                names = {r['metric'] for r in stored}
                assert expected_samples <= names, f'new fields silently dropped: {sorted(expected_samples-names)}'
                required = [] if standby else ['pgwatch_wal_wal_fpi_bytes','pgwatch_pg_stat_lock_fastpath_exceeded','pgwatch_pg_stat_statements_generic_plan_calls','pgwatch_replication_slots_mem_exceeded_count','pgwatch_pg_stat_subscription_stats_sync_seq_error_count','pgwatch_multixact_size_members_bytes','pgwatch_pg_stat_io_read_bytes_mb']
                for name in required:
                    assert name in names, f'{name} not stored'
                (OUT/f'{label}-stored.json').write_text(json.dumps(stored, indent=2))
                if not standby:
                    # Reporter uses actual stored PG19 metrics through its normal SQL client.
                    sys.path.insert(0, str(ROOT))
                    from reporter.postgres_reports import PostgresReportGenerator
                    reporter = PostgresReportGenerator(mon_url='http://127.0.0.1:18769', use_current_time=True)
                    reports = {
                        'A002': reporter.generate_a002_version_report('pg19-ci', label),
                        'A003': reporter.generate_a003_settings_report('pg19-ci', label),
                        'F002': reporter.generate_f002_wraparound_report('pg19-ci', label),
                        'H002': reporter.generate_h002_unused_indexes_report('pg19-ci', label),
                    }
                    assert reports['A002']['results'][label]['data']['version']['server_major_ver'] == '19', reports['A002']
                    assert reports['A003']['results'][label]['data']['server_version']['setting'].startswith('19'), reports['A003']
                    assert reports['F002']['results'][label]['data']['multixact_size']['status_code'] == 0
                    assert reports['F002']['results'][label]['data']['settings_available']
                    assert any(d['database_name']=='postgres' for d in reports['F002']['results'][label]['data']['databases'])
                    assert reports['F002']['results'][label]['data']['tables']
                    assert reports['H002']['results'][label].get('available', True) is True
                    assert 'pg19_unused_idx' in json.dumps(reports['H002']['results'][label]['data'])
                    assert 'pg19_reset_idx' not in json.dumps(reports['H002']['results'][label]['data'])
                    (OUT/f'{label}-reporter.json').write_text(json.dumps(reports, indent=2))
                print(f'{label}: real pgai-mon executed {len(expected)} metrics and stored PG19 samples: PASS', flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait()


def standby_check(mon):
    """A real streaming standby inside the disposable CI service, never locally.

    COPY PROGRAM runs as the service's postgres OS user. All shell text is fixed,
    contains only the disposable CI password, and never contains a user URL.
    The runner destroys the service and both server processes after the job.
    """
    from psycopg import sql
    program = (
        "PGPASSWORD=postgres pg_basebackup -h 127.0.0.1 -U postgres "
        "-D /tmp/pg19-standby -R -X stream -S pg19_physical -c fast && "
        "pg_ctl -D /tmp/pg19-standby -l /tmp/pg19-standby.log "
        "-o \"-p 5433 -c hot_standby_feedback=on -c sync_replication_slots=on "
        "-c wal_level=logical -c shared_preload_libraries=pg_stat_statements "
        "-c primary_conninfo='host=127.0.0.1 port=5432 user=postgres password=postgres dbname=postgres'\" start"
    )
    with connect(URL) as c:
        c.execute(sql.SQL("copy (select '') to program {}").format(sql.Literal(program)))
    try:
        parts = conninfo_to_dict(URL)
        parts['port'] = '5433'
        standby_admin = make_conninfo(**parts)
        parts = conninfo_to_dict(mon)
        parts['port'] = '5433'
        standby_mon = make_conninfo(**parts)
        # Slot synchronization needs hot_standby_feedback and a physical slot.
        # Wait for the real failover slot, not a mocked catalog row.
        deadline = time.monotonic()+90
        with connect(standby_admin) as c:
            assert c.execute('select pg_is_in_recovery() as recovery').fetchone()['recovery']
            while time.monotonic()<deadline:
                rows = c.execute("select slot_name from pg_replication_slots where slot_name='pg19_logical' and synced").fetchall()
                if rows:
                    break
                time.sleep(1)
            assert rows, 'failover slot was not synchronized to the standby'
        selected = {'pg_stat_recovery', 'replication_slots_standby'}
        for label, url in [('standby-superuser',standby_admin), ('standby-postgres_ai_mon',standby_mon)]:
            expected_samples = set()
            for name in selected:
                definition = DEFS['metrics'][name]
                assert definition['node_status']=='standby'
                with connect(url) as c:
                    c.execute("set default_transaction_read_only=on; set lock_timeout='100ms'; set statement_timeout='15s'")
                    rows = c.execute(sql_for(definition)).fetchall()
                assert rows, (label, name)
                if name=='replication_slots_standby':
                    row = next(r for r in rows if r['tag_slot_name']=='pg19_logical')
                    assert row['slotsync_skip_count'] is not None
                else:
                    assert rows[0]['last_replayed_end_lsn'] is not None
                for field in FIELDS.get(name, ['mem_exceeded_count','slotsync_skip_count','slotsync_last_skip']):
                    if any(r[field] is not None for r in rows):
                        expected_samples.add(f"pgwatch_{definition.get('storage_name',name)}_{field}")
                (OUT/f'{label}-{name}.json').write_text(json.dumps(rows, indent=2))
            collector(url, label, selected, expected_samples, standby=True)
        print('PASS: real streaming standby recovery + synchronized slot collection, both roles', flush=True)
    finally:
        with connect(URL) as c:
            c.execute("copy (select '') to program 'pg_ctl -D /tmp/pg19-standby -m fast stop'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-destructive', action='store_true', help='allow creating test databases, roles, slots and a standby outside CI')
    args = parser.parse_args()
    if os.environ.get('CI') != 'true' and not args.allow_destructive:
        parser.error('destructive integration test: requires CI=true or --allow-destructive; use only a disposable PostgreSQL service')
    if not URL:
        parser.error('PGAI_TEST_PG_URL is required')
    OUT.mkdir(exist_ok=True)
    mon = setup()
    # A server upgrade need not have upgraded even the PG17 extension layout.
    # Exercise both new SQL branches on the pre-1.11 timing-column names.
    for label, url in [('superuser',URL), ('postgres_ai_mon',mon)]:
        with connect(url) as c:
            for version in [18,19]:
                rows = c.execute(sql_for(DEFS['metrics']['pg_stat_statements'], version)).fetchall()
                assert rows, 'old extension fixture must reach admission threshold'
                assert all(r['block_read_total'] is not None and r['block_write_total'] is not None for r in rows)
                if version==19:
                    assert all(r['generic_plan_calls'] is None and r['custom_plan_calls'] is None for r in rows)
                print(f'{label}: PG{version} SQL on pgss1.10: PASS', flush=True)
    with connect(URL) as c:
        c.execute("alter extension pg_stat_statements update to '1.12'")
    # prepare-db may update extensions in future; insist this is the old-extension case.
    with connect(URL) as c:
        assert c.execute("select extversion from pg_extension where extname='pg_stat_statements'").fetchone()['extversion']=='1.12'
    for label, url in [('superuser',URL), ('postgres_ai_mon',mon)]:
        execute_all(url, label+'-pgss112', old_extension=True)
        # Also execute the PG18 SQL branch against the same real 1.12 extension.
        with connect(url) as c:
            rows = c.execute(sql_for(DEFS['metrics']['pg_stat_statements'], 18)).fetchall()
            assert rows and all(r['wal_buffers_full'] is not None for r in rows)
            assert all('generic_plan_calls' not in r for r in rows)
            print(f'{label}: PG18 pgss SQL with extension1.12: PASS', flush=True)
    with connect(URL) as c:
        c.execute("alter extension pg_stat_statements update to '1.13'")
    for label, url in [('superuser',URL), ('postgres_ai_mon',mon)]:
        expected, expected_samples = execute_all(url, label+'-pgss113')
        collector(url, label, expected, expected_samples)
    # Reuse the full cap + tail-sum assertions on PG19 (ordinary reporter CI
    # still exercises the legacy variants on its older PostgreSQL service).
    sys.path.insert(0, str(ROOT))
    from tests.compliance_vectors import test_mr262_pgwatch_topn_integration as topn
    with psycopg.connect(URL, autocommit=True) as c:
        with c.cursor() as cur:
            topn._seed_relations(cur, count=110)
    for url in [URL, mon]:
        with psycopg.connect(url, autocommit=True) as c:
            with c.cursor() as cur:
                for name in ['pg_stat_all_indexes', 'pg_stat_all_tables']:
                    for version in [11, 19]:
                        with c.transaction():
                            cur.execute("set local stats_fetch_consistency = 'snapshot'")
                            topn.test_pgwatch_topn_sql_executes_and_caps_rows(cur, name, version)
                            topn.test_pgwatch_topn_other_bucket_aggregates_tail(cur, name, version)
    print('PASS: PG11/PG19 table/index variants retain exact aggregate tails, both roles', flush=True)
    result = subprocess.run(['bun','cli/bin/postgres-ai.ts','checkup',mon,'--no-upload','--json'], cwd=ROOT, capture_output=True, text=True, check=True)
    reports = json.loads(result.stdout)
    assert reports['A002']['results']['node-01']['data']['version']['server_major_ver'] == '19'
    (OUT/'express-reports.json').write_text(json.dumps(reports, indent=2))
    print(f'PASS: CLI express checkup returned {len(reports)} reports on PostgreSQL19', flush=True)
    standby_check(mon)


if __name__ == '__main__':
    main()
