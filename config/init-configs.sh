#!/bin/sh
set -e

# PostgresAI Monitoring Config Initializer
# Copies configuration files to mounted volumes

# Allow overriding the version source for testability; defaults to image /VERSION.
VERSION_FILE="${VERSION_FILE:-/VERSION}"
BUILD_TS_FILE="${BUILD_TS_FILE:-/BUILD_TS}"

SOURCE_VERSION="$(cat "$VERSION_FILE" 2>/dev/null || echo unknown)"
SOURCE_BUILD_TS="$(cat "$BUILD_TS_FILE" 2>/dev/null || echo unknown)"

echo "PostgresAI configs v${SOURCE_VERSION}"
echo "Build: ${SOURCE_BUILD_TS}"
echo ""

# Default target is /target, can be overridden
TARGET_DIR="${TARGET_DIR:-/target}"
SOURCE_DIR="${SOURCE_DIR:-/postgres_ai_configs}"

if [ ! -d "$TARGET_DIR" ]; then
  echo "Error: Target directory $TARGET_DIR does not exist"
  exit 1
fi

if [ ! -d "$SOURCE_DIR" ]; then
  echo "Error: Source directory $SOURCE_DIR does not exist"
  exit 1
fi

# pgai-mon's data and cache volumes belong to the user pgai-mon runs as: the
# owner of instances.yml (PGAI_MON_OWNER, uid:gid), which is not the image's
# uid when the install user is someone else. Runs on every start, before the
# version guard, so a changed owner is applied; only entries with another owner
# are changed, so it is cheap on a large store.
if [ -n "${PGAI_MON_OWNER:-}" ]; then
  case "$PGAI_MON_OWNER" in
    *[!0-9:]*|:*|*:|*:*:*)
      echo "Error: PGAI_MON_OWNER must be uid:gid (numbers), got '$PGAI_MON_OWNER'"
      exit 1
      ;;
  esac
  uid="${PGAI_MON_OWNER%%:*}"
  gid="${PGAI_MON_OWNER#*:}"
  [ "$gid" != "$PGAI_MON_OWNER" ] || gid="$uid"
  for pair in "data:${PGAI_MON_DATA_DIR:-}" "cache:${PGAI_MON_CACHE_DIR:-}"; do
    name="${pair%%:*}"
    dir="${pair#*:}"
    [ -n "$dir" ] && [ -d "$dir" ] || continue
    find "$dir" \( ! -user "$uid" -o ! -group "$gid" \) -exec chown -h "$uid:$gid" {} +
    chmod 0750 "$dir"
    echo "pgai-mon $name: owner $uid:$gid"
  done
fi

# Idempotency guard: short-circuit when the target was already populated by
# init-configs at the same image version. This preserves user edits to
# volume-backed config files (e.g. grafana.ini) across routine
# `docker compose up` invocations. To force re-initialization (e.g. to pull
# new image defaults without recreating the volume), remove the marker file:
#   docker exec config-init rm /target/.pgai-configs-version
TARGET_VERSION_FILE="${TARGET_DIR}/.pgai-configs-version"

# Dev builds (0.0.0-dev*) all share one version, so they always re-provision.
case "$SOURCE_VERSION" in
  0.0.0-dev*) rm -f "$TARGET_VERSION_FILE" ;;
esac

if [ -f "$TARGET_VERSION_FILE" ] && \
   [ "$(cat "$TARGET_VERSION_FILE" 2>/dev/null)" = "$SOURCE_VERSION" ]; then
  echo "Configs already initialized at version $SOURCE_VERSION; skipping."
  exit 0
fi

echo "Initializing configs (target version: $SOURCE_VERSION)..."

# Grafana dashboards are managed by file-based provisioning and must mirror the
# image exactly: stale files cause "the same UID is used more than once" warnings
# that block the provisioner from writing ANY dashboard. cp -r only adds/overwrites,
# so an in-place upgrade where a dashboard was renamed (e.g. 0.14 ->
# 0.15: Dashboard_7_Autovacuum_and_bloat.json -> Dashboard_7_Autovacuum_and_xmin_horizon.json,
# both with the same top-level uid) would leave both files in the volume and
# trigger a collision. Clean the dashboards directory before re-copy. We only
# clean dashboards/ and provisioning/datasources/ (below) - other config files
# (grafana.ini, etc.) may have been edited by the operator and must be preserved.
DASHBOARDS_DIR="${TARGET_DIR}/grafana/dashboards"
if [ -d "$DASHBOARDS_DIR" ]; then
  echo "Cleaning stale dashboards from $DASHBOARDS_DIR..."
  find "$DASHBOARDS_DIR" -mindepth 1 -delete
fi

# Datasource provisioning mirrors the image too: Grafana loads every file in
# this directory, so a file a previous version shipped (the old stack's
# datasources.yml, whose PGWatch-* datasources point at removed services) would
# keep provisioning dead datasources. The datasources it created in Grafana's
# database are removed by deleteDatasources in the image's files.
DATASOURCES_DIR="${TARGET_DIR}/grafana/provisioning/datasources"
if [ -d "$DATASOURCES_DIR" ]; then
  echo "Cleaning stale datasource provisioning from $DATASOURCES_DIR..."
  find "$DATASOURCES_DIR" -mindepth 1 -delete
fi

# Copy all configs preserving structure
cp -r "$SOURCE_DIR"/* "$TARGET_DIR/"

echo "$SOURCE_VERSION" > "$TARGET_VERSION_FILE"

echo "Done. Copied:"
find "$TARGET_DIR" -type f | wc -l | xargs echo "  - files:"
find "$TARGET_DIR" -type d | wc -l | xargs echo "  - directories:"

echo ""
echo "Config initialization complete."
