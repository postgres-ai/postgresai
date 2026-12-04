"""Contract tests for config/init-configs.sh idempotency.

The config-init service runs `init-configs.sh` on every `docker compose up`
because it is a `service_completed_successfully` dependency of multiple
long-running services. The script must therefore be idempotent: it MUST NOT
clobber user-edited config files (e.g. pgwatch metrics.yml) on subsequent
invocations at the same image version. See issue #175.
"""

import os
import shutil
import subprocess
import tempfile

import pytest


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCRIPT_PATH = os.path.join(PROJECT_ROOT, 'config', 'init-configs.sh')
VERSION_MARKER = '.pgai-configs-version'


def _make_source_tree(source_dir):
    """Populate a fake $SOURCE_DIR with a couple of nested config files."""
    os.makedirs(os.path.join(source_dir, 'pgwatch-prometheus'))
    os.makedirs(os.path.join(source_dir, 'prometheus'))
    with open(os.path.join(source_dir, 'pgwatch-prometheus', 'metrics.yml'), 'w') as f:
        f.write('# image default metrics.yml\n')
    with open(os.path.join(source_dir, 'prometheus', 'prometheus.yml'), 'w') as f:
        f.write('# image default prometheus.yml\n')


def _run_script(source_dir, target_dir, version_file, version='1.2.3'):
    """Run init-configs.sh with overridden SOURCE_DIR/TARGET_DIR/VERSION_FILE."""
    with open(version_file, 'w') as f:
        f.write(version)
    # BUILD_TS is also read by the script; provide a sibling file.
    build_ts_file = os.path.join(os.path.dirname(version_file), 'BUILD_TS')
    with open(build_ts_file, 'w') as f:
        f.write('2026-04-29T00:00:00Z')
    env = {
        **os.environ,
        'SOURCE_DIR': source_dir,
        'TARGET_DIR': target_dir,
        'VERSION_FILE': version_file,
        'BUILD_TS_FILE': build_ts_file,
    }
    return subprocess.run(
        ['sh', SCRIPT_PATH],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def test_empty_target_copies_files_and_writes_version_marker():
    """First install: empty $TARGET_DIR -> all files copied, marker written."""
    with tempfile.TemporaryDirectory() as tmp:
        source_dir = os.path.join(tmp, 'src')
        target_dir = os.path.join(tmp, 'tgt')
        version_file = os.path.join(tmp, 'VERSION')
        os.makedirs(source_dir)
        os.makedirs(target_dir)
        _make_source_tree(source_dir)

        _run_script(source_dir, target_dir, version_file, version='9.9.9')

        # All source files are copied verbatim.
        copied = os.path.join(target_dir, 'pgwatch-prometheus', 'metrics.yml')
        assert os.path.isfile(copied)
        with open(copied) as f:
            assert f.read() == '# image default metrics.yml\n'
        assert os.path.isfile(os.path.join(target_dir, 'prometheus', 'prometheus.yml'))

        # Version marker reflects the source /VERSION value.
        marker = os.path.join(target_dir, VERSION_MARKER)
        assert os.path.isfile(marker)
        with open(marker) as f:
            assert f.read().strip() == '9.9.9'


def test_matching_version_marker_preserves_user_edits():
    """Re-run at same version: user-edited file MUST survive untouched."""
    with tempfile.TemporaryDirectory() as tmp:
        source_dir = os.path.join(tmp, 'src')
        target_dir = os.path.join(tmp, 'tgt')
        version_file = os.path.join(tmp, 'VERSION')
        os.makedirs(source_dir)
        os.makedirs(target_dir)
        _make_source_tree(source_dir)

        # Simulate state after a successful first run.
        os.makedirs(os.path.join(target_dir, 'pgwatch-prometheus'))
        user_edited = os.path.join(target_dir, 'pgwatch-prometheus', 'metrics.yml')
        user_content = '# user-tuned: calls >= 3 AND exec_time_total >= 1000\n'
        with open(user_edited, 'w') as f:
            f.write(user_content)
        with open(os.path.join(target_dir, VERSION_MARKER), 'w') as f:
            f.write('9.9.9')

        result = _run_script(source_dir, target_dir, version_file, version='9.9.9')

        # User edit preserved verbatim.
        with open(user_edited) as f:
            assert f.read() == user_content
        # Source defaults NOT copied over the user file.
        assert 'image default' not in user_content
        # Script announces the skip.
        assert 'skip' in result.stdout.lower()


def test_mismatched_version_marker_overwrites_target():
    """Image upgrade (different /VERSION) must reseed and update marker."""
    with tempfile.TemporaryDirectory() as tmp:
        source_dir = os.path.join(tmp, 'src')
        target_dir = os.path.join(tmp, 'tgt')
        version_file = os.path.join(tmp, 'VERSION')
        os.makedirs(source_dir)
        os.makedirs(target_dir)
        _make_source_tree(source_dir)

        # Pre-existing volume state at OLD version with a stale user edit.
        os.makedirs(os.path.join(target_dir, 'pgwatch-prometheus'))
        stale_path = os.path.join(target_dir, 'pgwatch-prometheus', 'metrics.yml')
        with open(stale_path, 'w') as f:
            f.write('# stale user edit at v1.0.0\n')
        with open(os.path.join(target_dir, VERSION_MARKER), 'w') as f:
            f.write('1.0.0')

        _run_script(source_dir, target_dir, version_file, version='2.0.0')

        # File overwritten with new image defaults.
        with open(stale_path) as f:
            assert f.read() == '# image default metrics.yml\n'
        # Marker bumped to new version.
        with open(os.path.join(target_dir, VERSION_MARKER)) as f:
            assert f.read().strip() == '2.0.0'


def test_missing_version_marker_on_nonempty_target_overwrites():
    """Pre-existing volume from old image (no marker) must be reseeded once."""
    with tempfile.TemporaryDirectory() as tmp:
        source_dir = os.path.join(tmp, 'src')
        target_dir = os.path.join(tmp, 'tgt')
        version_file = os.path.join(tmp, 'VERSION')
        os.makedirs(source_dir)
        os.makedirs(target_dir)
        _make_source_tree(source_dir)

        # Pre-existing files but no marker (e.g. upgraded from pre-fix image).
        os.makedirs(os.path.join(target_dir, 'pgwatch-prometheus'))
        legacy_path = os.path.join(target_dir, 'pgwatch-prometheus', 'metrics.yml')
        with open(legacy_path, 'w') as f:
            f.write('# legacy pre-fix content\n')

        _run_script(source_dir, target_dir, version_file, version='2.0.0')

        with open(legacy_path) as f:
            assert f.read() == '# image default metrics.yml\n'
        marker = os.path.join(target_dir, VERSION_MARKER)
        assert os.path.isfile(marker)
        with open(marker) as f:
            assert f.read().strip() == '2.0.0'


def test_stale_grafana_dashboards_removed_on_upgrade():
    """Renamed dashboards from a prior version must NOT linger in the volume.

    Grafana provisioning treats files in `grafana/dashboards/` as authoritative
    sources. A stale file from a prior version that shares a top-level `uid`
    with a renamed file in the new version triggers the
    "the same UID is used more than once" warning and blocks the provider from
    writing ANY dashboard. The init-configs script must therefore mirror the
    dashboards directory to the image contents, not merely overlay it.
    """
    with tempfile.TemporaryDirectory() as tmp:
        source_dir = os.path.join(tmp, 'src')
        target_dir = os.path.join(tmp, 'tgt')
        version_file = os.path.join(tmp, 'VERSION')
        os.makedirs(source_dir)
        os.makedirs(target_dir)
        _make_source_tree(source_dir)

        # New image ships a renamed dashboard.
        os.makedirs(os.path.join(source_dir, 'grafana', 'dashboards'))
        new_dashboard = os.path.join(
            source_dir, 'grafana', 'dashboards', 'Dashboard_7_Autovacuum_and_xmin_horizon.json'
        )
        with open(new_dashboard, 'w') as f:
            f.write('{"uid": "caffad19", "title": "new D7"}\n')

        # Pre-existing volume from a prior version still has the OLD filename
        # with the SAME top-level uid - the case that triggered the
        # "the same UID is used more than once" warning in 0.14 -> 0.15.
        os.makedirs(os.path.join(target_dir, 'grafana', 'dashboards'))
        stale_dashboard = os.path.join(
            target_dir, 'grafana', 'dashboards', 'Dashboard_7_Autovacuum_and_bloat.json'
        )
        with open(stale_dashboard, 'w') as f:
            f.write('{"uid": "caffad19", "title": "old D7"}\n')
        # Mismatched version marker so re-init runs.
        with open(os.path.join(target_dir, VERSION_MARKER), 'w') as f:
            f.write('1.0.0')

        _run_script(source_dir, target_dir, version_file, version='2.0.0')

        # Stale dashboard removed; new dashboard present.
        assert not os.path.exists(stale_dashboard), (
            'stale dashboard from prior version must be removed to avoid '
            'duplicate-uid provisioning collisions'
        )
        assert os.path.isfile(
            os.path.join(target_dir, 'grafana', 'dashboards', 'Dashboard_7_Autovacuum_and_xmin_horizon.json')
        )


def _run_with_owner(tmp, owner, check=True):
    """Run init-configs.sh with PGAI_MON_DATA_DIR / PGAI_MON_OWNER set."""
    source_dir = os.path.join(tmp, 'src')
    target_dir = os.path.join(tmp, 'tgt')
    data_dir = os.path.join(tmp, 'pgai_mon_data')
    os.makedirs(source_dir, exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, 'store'), exist_ok=True)
    if not os.listdir(source_dir):
        _make_source_tree(source_dir)
    version_file = os.path.join(tmp, 'VERSION')
    with open(version_file, 'w') as f:
        f.write('1.2.3')
    env = {
        **os.environ,
        'SOURCE_DIR': source_dir,
        'TARGET_DIR': target_dir,
        'VERSION_FILE': version_file,
        'BUILD_TS_FILE': version_file,
        'PGAI_MON_DATA_DIR': data_dir,
        'PGAI_MON_OWNER': owner,
    }
    return data_dir, subprocess.run(['sh', SCRIPT_PATH], env=env, check=check, capture_output=True, text=True)


def test_pgai_mon_cache_dir_gets_owner_and_mode():
    """The S3 chunk cache volume (pgai_mon_cache) is handed over like the data volume (#1397):
    pgai-mon runs as the install user and must write it."""
    owner = f'{os.getuid()}:{os.getgid()}'
    with tempfile.TemporaryDirectory() as tmp:
        cache_dir = os.path.join(tmp, 'pgai_mon_cache')
        os.makedirs(os.path.join(cache_dir, 'mirror'))
        os.chmod(cache_dir, 0o700)
        source_dir = os.path.join(tmp, 'src')
        target_dir = os.path.join(tmp, 'tgt')
        os.makedirs(source_dir)
        os.makedirs(target_dir)
        _make_source_tree(source_dir)
        version_file = os.path.join(tmp, 'VERSION')
        with open(version_file, 'w') as f:
            f.write('1.2.3')
        env = {
            **os.environ,
            'SOURCE_DIR': source_dir,
            'TARGET_DIR': target_dir,
            'VERSION_FILE': version_file,
            'BUILD_TS_FILE': version_file,
            'PGAI_MON_CACHE_DIR': cache_dir,
            'PGAI_MON_OWNER': owner,
        }
        env.pop('PGAI_MON_DATA_DIR', None)
        r = subprocess.run(['sh', SCRIPT_PATH], env=env, check=True, capture_output=True, text=True)
        assert f'pgai-mon cache: owner {owner}' in r.stdout
        assert 'pgai-mon data:' not in r.stdout
        assert os.stat(cache_dir).st_mode & 0o777 == 0o750


def test_pgai_mon_data_dir_gets_owner_and_mode():
    """The data volume is handed to the uid:gid pgai-mon runs as, mode 0750, on every run."""
    owner = f'{os.getuid()}:{os.getgid()}'
    with tempfile.TemporaryDirectory() as tmp:
        data_dir, r = _run_with_owner(tmp, owner)
        assert f'pgai-mon data: owner {owner}' in r.stdout
        assert os.stat(data_dir).st_mode & 0o777 == 0o750
        st = os.stat(os.path.join(data_dir, 'store'))
        assert (st.st_uid, st.st_gid) == (os.getuid(), os.getgid())
        # Same image version again: the configs short-circuit, the owner step still runs.
        os.chmod(data_dir, 0o700)
        _, r = _run_with_owner(tmp, owner)
        assert 'already initialized' in r.stdout
        assert os.stat(data_dir).st_mode & 0o777 == 0o750


def test_pgai_mon_owner_uid_only_means_same_gid():
    """PGAI_MON_OWNER=<uid> is accepted (gid = uid), as docker's `user:` accepts it."""
    if os.getuid() != os.getgid():
        pytest.skip('needs uid == gid to chown to uid:uid without privileges')
    with tempfile.TemporaryDirectory() as tmp:
        _, r = _run_with_owner(tmp, str(os.getuid()))
        assert f'owner {os.getuid()}:{os.getuid()}' in r.stdout


@pytest.mark.parametrize('owner', ['pgai', '1000:', ':1000', '1000:1000:1', '10 00', '$(id)'])
def test_pgai_mon_owner_must_be_numeric(owner):
    """A name or malformed value fails the init (no chown to an unintended user)."""
    with tempfile.TemporaryDirectory() as tmp:
        _, r = _run_with_owner(tmp, owner, check=False)
        assert r.returncode != 0
        assert 'PGAI_MON_OWNER must be uid:gid' in r.stdout


def test_stale_datasource_provisioning_removed_on_upgrade():
    """The old stack's datasources.yml must not survive an upgrade next to pgai-mon.yml.

    Grafana loads every file in provisioning/datasources/, so the old file would keep
    provisioning PGWatch-* datasources (one of them default) pointing at removed services.
    Other provisioning files (grafana.ini) keep the operator's edits.
    """
    with tempfile.TemporaryDirectory() as tmp:
        source_dir = os.path.join(tmp, 'src')
        target_dir = os.path.join(tmp, 'tgt')
        version_file = os.path.join(tmp, 'VERSION')
        os.makedirs(source_dir)
        os.makedirs(target_dir)
        _make_source_tree(source_dir)
        src_ds = os.path.join(source_dir, 'grafana', 'provisioning', 'datasources')
        os.makedirs(src_ds)
        with open(os.path.join(src_ds, 'pgai-mon.yml'), 'w') as f:
            f.write('# image pgai-mon.yml\n')
        with open(os.path.join(source_dir, 'grafana', 'provisioning', 'grafana.ini'), 'w') as f:
            f.write('# image grafana.ini\n')

        # Configs volume as the old stack left it.
        tgt_ds = os.path.join(target_dir, 'grafana', 'provisioning', 'datasources')
        os.makedirs(tgt_ds)
        stale = os.path.join(tgt_ds, 'datasources.yml')
        with open(stale, 'w') as f:
            f.write('datasources:\n  - name: PGWatch-Prometheus\n    isDefault: true\n')
        with open(os.path.join(target_dir, VERSION_MARKER), 'w') as f:
            f.write('0.14.0')

        _run_script(source_dir, target_dir, version_file, version='2.0.0')

        assert not os.path.exists(stale), 'old datasources.yml must be removed on upgrade'
        assert sorted(os.listdir(tgt_ds)) == ['pgai-mon.yml']
        with open(os.path.join(tgt_ds, 'pgai-mon.yml')) as f:
            assert f.read() == '# image pgai-mon.yml\n'


def test_same_version_keeps_datasource_provisioning():
    """The cleanup runs only when re-initializing, not on every start."""
    with tempfile.TemporaryDirectory() as tmp:
        source_dir = os.path.join(tmp, 'src')
        target_dir = os.path.join(tmp, 'tgt')
        version_file = os.path.join(tmp, 'VERSION')
        os.makedirs(source_dir)
        _make_source_tree(source_dir)
        tgt_ds = os.path.join(target_dir, 'grafana', 'provisioning', 'datasources')
        os.makedirs(tgt_ds)
        extra = os.path.join(tgt_ds, 'operator.yml')
        with open(extra, 'w') as f:
            f.write('# added by the operator\n')
        with open(os.path.join(target_dir, VERSION_MARKER), 'w') as f:
            f.write('2.0.0')

        _run_script(source_dir, target_dir, version_file, version='2.0.0')

        assert os.path.isfile(extra)
