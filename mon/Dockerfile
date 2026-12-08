# syntax=docker/dockerfile:1.7
# pgai-mon image. Build from the repository root:
#   docker build -f mon/Dockerfile -t pgai-mon .
#   docker buildx build --platform linux/amd64,linux/arm64 -f mon/Dockerfile .
# mon/Dockerfile.dockerignore keeps the build context to the files below.
#
# The build stage runs on the BUILD platform and cross-compiles for the target
# one: building DuckDB's C++ under QEMU emulation would take hours.

FROM --platform=$BUILDPLATFORM rust:1.94-bookworm AS build
ARG TARGETARCH
ARG BUILDARCH
# Cross toolchains for whichever architecture is not the build host's. Debian
# bookworm on both sides, so the binary needs the runtime image's glibc 2.36 and
# libstdc++ (DuckDB is C++, built from source: duckdb crate feature "bundled").
RUN set -eux; \
    case "$TARGETARCH" in \
      amd64) target=x86_64-unknown-linux-gnu; pkgs="g++-x86-64-linux-gnu libc6-dev-amd64-cross" ;; \
      arm64) target=aarch64-unknown-linux-gnu; pkgs="g++-aarch64-linux-gnu libc6-dev-arm64-cross" ;; \
      *) echo "unsupported TARGETARCH: $TARGETARCH" >&2; exit 1 ;; \
    esac; \
    if [ "$TARGETARCH" != "$BUILDARCH" ]; then \
      apt-get update; \
      apt-get install -y --no-install-recommends $pkgs; \
      rm -rf /var/lib/apt/lists/*; \
    fi; \
    rustup target add "$target"; \
    echo "$target" > /rust-target
# Compiler, archiver and linker per target triple (cc-rs and cargo read these;
# the native toolchain has the same triplet-prefixed names).
ENV CC_x86_64_unknown_linux_gnu=x86_64-linux-gnu-gcc \
    CXX_x86_64_unknown_linux_gnu=x86_64-linux-gnu-g++ \
    AR_x86_64_unknown_linux_gnu=x86_64-linux-gnu-ar \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=x86_64-linux-gnu-gcc \
    CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
    CXX_aarch64_unknown_linux_gnu=aarch64-linux-gnu-g++ \
    AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
WORKDIR /src/mon
COPY mon/Cargo.toml mon/Cargo.lock mon/rustfmt.toml ./
COPY mon/src ./src
COPY mon/schema ./schema
COPY mon/sql/host_rules.sql ./sql/host_rules.sql
# The tag this image is built for: `pgai-mon --version` and /health report it.
ARG VERSION=dev
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,id=pgai-mon-target-${TARGETARCH},target=/src/mon/target \
    target="$(cat /rust-target)" \
    && PGAI_MON_VERSION="$VERSION" cargo build --release --locked --target "$target" --bin pgai-mon \
    && install -D -m 0755 "target/$target/release/pgai-mon" /out/pgai-mon

FROM debian:bookworm-slim
ARG VERSION=dev
ARG BUILD_TS=unknown
LABEL org.opencontainers.image.title="pgai-mon" \
      org.opencontainers.image.description="PostgresAI monitoring: collector, Parquet store and SQL endpoint" \
      org.opencontainers.image.vendor="PostgresAI" \
      org.opencontainers.image.source="https://gitlab.com/postgres-ai/postgres_ai" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.created="${BUILD_TS}"
# ca-certificates: TLS to S3 and to monitored Postgres (rustls reads the system
# roots); libstdc++6: DuckDB. bash: the compose healthcheck (no HTTP client here).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 pgai \
    && useradd --system --uid 10001 --gid pgai --home-dir /var/lib/pgai-mon --shell /usr/sbin/nologin pgai \
    && install -d -o pgai -g pgai -m 0750 /var/lib/pgai-mon /var/cache/pgai-mon
COPY --from=build /out/pgai-mon /usr/local/bin/pgai-mon
COPY mon/metrics.yml /etc/pgai-mon/metrics.yml
COPY mon/docker/pgai-mon.yml /etc/pgai-mon/pgai-mon.yml
COPY mon/examples/pgai-mon.example.yml /usr/share/pgai-mon/pgai-mon.example.yml
COPY mon/sql/macros.sql /usr/share/pgai-mon/macros.sql
# The AWS RDS CA bundle at the path the RDS collector's connection string names
# (sslrootcert=/etc/ssl/certs/rds-global-bundle.pem). A host bind mount still overrides it.
# The reporter image ships the same file.
COPY reporter/certs/rds-global-bundle.pem /etc/ssl/certs/rds-global-bundle.pem
# Supabase's root CA (Supabase Root 2021 CA, published by Supabase). pgconn.rs uses both
# bundles for verify-ca and verify-full to RDS and Supabase direct hosts without an sslrootcert,
# and a shared machine's tenants get verify-full on these hosts (PGAI_MON_MIN_SSLMODE).
COPY reporter/certs/supabase-prod-ca-2021.pem /etc/ssl/certs/supabase-prod-ca-2021.pem
# Supabase Root 2021 CA for Database Token Access verify-full connections
# (source: https://supabase-downloads.s3-ap-southeast-1.amazonaws.com/prod/ssl/prod-ca-2021.crt).
COPY reporter/certs/supabase-prod-ca-2021.crt /etc/ssl/certs/supabase-prod-ca-2021.crt
# Fails the build if the binary cannot load here (glibc, libstdc++).
RUN /usr/local/bin/pgai-mon --version

USER pgai:pgai
WORKDIR /var/lib/pgai-mon
VOLUME ["/var/lib/pgai-mon"]
# HTTP: /sql, /schema, /health and push ingest need the bearer token; /livez does not.
EXPOSE 8765
ENTRYPOINT ["/usr/local/bin/pgai-mon"]
CMD ["run", "--config", "/etc/pgai-mon/pgai-mon.yml"]
