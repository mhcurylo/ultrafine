#!/usr/bin/env bash
# Fresh Ubuntu 24.04 VM -> bench venv with ultrafine_vec, the Rig examples, perf, and the
# arXiv 1M / 100k stores in bench/cache/cloud/. Stops on the first error.
#   env: FANOUT_ONLY=1 skips the Rig example and rig-bench builds (run_fanout.sh needs neither).
set -euo pipefail
cd "$(dirname "$0")/../.."
sudo apt-get update -q
sudo apt-get install -y -q build-essential cmake ninja-build clang-18 libomp-dev git sysbench numactl pkg-config python3.12-dev protobuf-compiler
sudo apt-get install -y -q linux-tools-common "linux-tools-$(uname -r)" || echo "no perf for this kernel"
curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
(cd bench && CC=clang-18 CXX=clang++-18 uv sync --frozen --python 3.12)
if [[ -n "${UF_PYPI_VERSION:-}" ]]; then
    uv pip install --python bench/.venv/bin/python --only-binary=:all: "ultrafine-vec==$UF_PYPI_VERSION"
else
    VIRTUAL_ENV=$PWD/bench/.venv bench/.venv/bin/maturin develop --uv --release --manifest-path python/Cargo.toml
fi
if [[ -z "${FANOUT_ONLY:-}" ]]; then
    cargo build --release -p rig-ultrafine --examples
    cargo build --release -p ultrafine-vec --example cluster_bench --example fanout_load
    if [[ -n "${UF_CRATES_VERSION:-}" ]]; then
        cargo build --release --manifest-path bench/rig-bench/Cargo.toml
    else
        cargo build --release --manifest-path bench/rig-bench/Cargo.toml \
            --config "patch.crates-io.ultrafine-vec.path=\"$PWD/rust\"" \
            --config "patch.crates-io.rig-ultrafine.path=\"$PWD/crates/rig-ultrafine\""
    fi
fi
bench/.venv/bin/python bench/fetch_datasets_v2.py --only arxiv768_1m
bench/.venv/bin/python bench/fetch_highdim.py
bench/.venv/bin/python bench/cloud/prepare.py
