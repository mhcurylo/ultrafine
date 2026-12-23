#!/usr/bin/env bash
# Fresh Ubuntu 24.04 VM -> bench venv with ultrafine_vec, the Rig examples, perf, and the
# arXiv 1M / 100k stores in bench/cache/cloud/. Stops on the first error.
#   env: FANOUT_ONLY=1 skips the Rig example and rig-bench builds (run_fanout.sh needs neither).
#        STANDARD_ONLY=1 skips what only the on-demand steps of run_stage4.sh read: the example
#        programs and the arXiv stores. run_stage4.sh sets it when ONLY is empty.
#        ULTRA_ONLY=1 skips the competitors that no ultrafine-only step loads: PDX and hnswlib with
#        their compilers, perf, and the LanceDB and Qdrant clients of rig-bench.
set -euo pipefail
cd "$(dirname "$0")/../.."
mark() { echo "== $(date -u +%T) setup: $*"; }
COMPETITOR_APT=(cmake ninja-build clang-18 libomp-dev) UV_ARGS=() UV_CC=(CC=clang-18 CXX=clang++-18) RIG_FEATURES=()
if [[ -n "${ULTRA_ONLY:-}" ]]; then
    COMPETITOR_APT=() UV_CC=() RIG_FEATURES=(--no-default-features)
    UV_ARGS=(--no-install-package pdxearch --no-install-package hnswlib)
fi
mark "system packages"
sudo apt-get update -q
sudo apt-get install -y -q build-essential git sysbench numactl pkg-config python3.12-dev protobuf-compiler ${COMPETITOR_APT[@]+"${COMPETITOR_APT[@]}"}
if [[ -z "${ULTRA_ONLY:-}" ]]; then
    sudo apt-get install -y -q linux-tools-common "linux-tools-$(uname -r)" || echo "no perf for this kernel"
fi
curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
mark "Python packages"
(cd bench && env ${UV_CC[@]+"${UV_CC[@]}"} uv sync --frozen --python 3.12 ${UV_ARGS[@]+"${UV_ARGS[@]}"})
mark "ultrafine_vec"
if [[ -n "${UF_PYPI_VERSION:-}" ]]; then
    uv pip install --python bench/.venv/bin/python --only-binary=:all: "ultrafine-vec==$UF_PYPI_VERSION"
else
    VIRTUAL_ENV=$PWD/bench/.venv bench/.venv/bin/maturin develop --uv --release --manifest-path python/Cargo.toml
fi
if [[ -z "${FANOUT_ONLY:-}" ]]; then
    if [[ -z "${STANDARD_ONLY:-}" ]]; then
        mark "examples"
        cargo build --release -p rig-ultrafine --examples
        cargo build --release -p ultrafine-vec --example cluster_bench --example fanout_load
    fi
    mark "rig-bench"
    if [[ -n "${UF_CRATES_VERSION:-}" ]]; then
        cargo build --release --manifest-path bench/rig-bench/Cargo.toml ${RIG_FEATURES[@]+"${RIG_FEATURES[@]}"}
    else
        cargo build --release --manifest-path bench/rig-bench/Cargo.toml ${RIG_FEATURES[@]+"${RIG_FEATURES[@]}"} \
            --config "patch.crates-io.ultrafine-vec.path=\"$PWD/rust\"" \
            --config "patch.crates-io.rig-ultrafine.path=\"$PWD/crates/rig-ultrafine\""
    fi
fi
mark "datasets"
bench/.venv/bin/python bench/fetch_datasets_v2.py --only arxiv768_1m
bench/.venv/bin/python bench/fetch_highdim.py
if [[ -z "${STANDARD_ONLY:-}" ]]; then
    mark "arXiv stores"
    bench/.venv/bin/python bench/cloud/prepare.py
fi
mark "done"
