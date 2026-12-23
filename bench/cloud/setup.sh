#!/usr/bin/env bash
# Fresh Ubuntu 24.04 VM -> bench venv with ultrafine_vec, the Rig examples, perf, and the
# arXiv 1M / 100k stores in bench/cache/cloud/. Stops on the first error.
#   env: FANOUT_ONLY=1 skips the Rig example and rig-bench builds (run_fanout.sh needs neither).
#        STANDARD_ONLY=1 skips what only the on-demand steps of run_stage4.sh read: the example
#        programs and the arXiv stores. run_stage4.sh sets it when ONLY is empty.
#        DATASETS (default arxiv768_1m): the `fetch_datasets_v2.py --only` names to fetch; the 100k
#        sets always come too.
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
# Downloads, the extension and rig-bench do not depend on each other: a lane each, and nothing is
# timed until all have ended. A failed lane fails the setup at its `wait`.
lane() { local n=$1; shift; mark "$n"; "$@" 2>&1 | sed "s/^/[$n] /"; mark "$n done"; }
fetch_sift() { bench/.venv/bin/python bench/fetch_datasets_v2.py --only sift; }
fetch_hf() {  # one lane: these share parquet shards
    bench/.venv/bin/python bench/fetch_datasets_v2.py --only "$@"
    bench/.venv/bin/python bench/fetch_highdim.py
}
build_ext() {
    if [[ -n "${UF_PYPI_VERSION:-}" ]]; then
        uv pip install --python bench/.venv/bin/python --only-binary=:all: "ultrafine-vec==$UF_PYPI_VERSION"
    else
        VIRTUAL_ENV=$PWD/bench/.venv bench/.venv/bin/maturin develop --uv --release --manifest-path python/Cargo.toml
    fi
}
build_rig() {
    if [[ -n "${UF_CRATES_VERSION:-}" ]]; then
        cargo build --release --manifest-path bench/rig-bench/Cargo.toml ${RIG_FEATURES[@]+"${RIG_FEATURES[@]}"}
    else
        # The patches rewrite the lockfile; put it back, or every result is recorded as `dirty`.
        local lock=bench/rig-bench/Cargo.lock clean=
        git diff --quiet -- "$lock" && clean=1
        cargo build --release --manifest-path bench/rig-bench/Cargo.toml ${RIG_FEATURES[@]+"${RIG_FEATURES[@]}"} \
            --config "patch.crates-io.ultrafine-vec.path=\"$PWD/rust\"" \
            --config "patch.crates-io.rig-ultrafine.path=\"$PWD/crates/rig-ultrafine\""
        if [[ -n $clean ]]; then git checkout -q -- "$lock"; fi
    fi
}
HF=() PIDS=()
for d in ${DATASETS:-arxiv768_1m}; do
    if [[ $d == sift ]]; then lane sift fetch_sift & PIDS+=($!); else HF+=("$d"); fi
done
lane datasets fetch_hf "${HF[@]}" & PIDS+=($!)
if [[ -z "${FANOUT_ONLY:-}" ]]; then lane rig-bench build_rig & PIDS+=($!); fi
lane ultrafine_vec build_ext
if [[ -z "${FANOUT_ONLY:-}${STANDARD_ONLY:-}" ]]; then
    mark "examples"
    cargo build --release -p rig-ultrafine --examples
    cargo build --release -p ultrafine-vec --example cluster_bench --example fanout_load
fi
for p in "${PIDS[@]}"; do wait "$p"; done
if [[ -z "${STANDARD_ONLY:-}" ]]; then
    mark "arXiv stores"
    bench/.venv/bin/python bench/cloud/prepare.py
fi
mark "done"
