#!/usr/bin/env bash
# Stage 4 extras on top of setup.sh: every dataset, the Qdrant 1.20.3 server, and Postgres 18.7 +
# pgvector 1.0.0 built into bench/cache/pg (where harness/adapters/pg.py looks). The BEIR files
# (bench/cache/{scifact,nfcorpus,fiqa}*) must be copied from the laptop first. Stops on the first error.
#   env: SKIP_QDRANT=1, SKIP_POSTGRES=1, STANDARD_ONLY=1 (no dbpedia1536_500k, which only the
#        on-demand pdx_head_to_head reads)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
mark() { echo "== $(date -u +%T) setup: $*"; }
mark "stage 4 datasets"
DATASETS=()
[[ -n "${STANDARD_ONLY:-}" ]] && DATASETS=(--only sift arxiv_50k arxiv768_1m)
bench/.venv/bin/python bench/fetch_datasets_v2.py ${DATASETS[@]+"${DATASETS[@]}"}
bench/.venv/bin/python bench/fetch_highdim.py
if [[ -z "${SKIP_QDRANT:-}" ]]; then
    mark "Qdrant"
    mkdir -p bench/cache/bin
    if [[ ! -x bench/cache/bin/qdrant ]]; then
        arch=$(uname -m)
        for t in "$arch-unknown-linux-gnu" "$arch-unknown-linux-musl"; do
            curl -fsSL "https://github.com/qdrant/qdrant/releases/download/v1.20.3/qdrant-$t.tar.gz" \
                | tar xz -C bench/cache/bin && bench/cache/bin/qdrant --version >/dev/null 2>&1 && break
            rm -f bench/cache/bin/qdrant  # the gnu build needs a newer glibc than some images ship
        done
    fi
    bench/cache/bin/qdrant --version
fi
if [[ -z "${SKIP_POSTGRES:-}" ]]; then
    mark "Postgres"
    sudo apt-get install -y -q build-essential bison flex zlib1g-dev libreadline-dev libicu-dev curl
    PG=$PWD/bench/cache/pg
    if [[ ! -x $PG/bin/postgres ]]; then
        mkdir -p "$PG/src" && cd "$PG/src"
        curl -fsSL https://ftp.postgresql.org/pub/source/v18.7/postgresql-18.7.tar.bz2 | tar xj
        (cd postgresql-18.7 && ./configure --prefix="$PG" -q && make -s -j"$(nproc)" && make -s install)
        curl -fsSL https://github.com/pgvector/pgvector/archive/refs/tags/v1.0.0.tar.gz | tar xz
        (cd pgvector-1.0.0 && make -s PG_CONFIG="$PG/bin/pg_config" && make -s PG_CONFIG="$PG/bin/pg_config" install)
        cd - >/dev/null
    fi
    [[ -f $PG/share/postgresql/extension/pg_prewarm.control ]] \
        || make -s -C "$PG/src/postgresql-18.7/contrib/pg_prewarm" install
    "$PG/bin/postgres" --version
fi
mark "stage 4 done"
