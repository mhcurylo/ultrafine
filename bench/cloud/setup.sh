#!/usr/bin/env bash
# Fresh Ubuntu 24.04 VM -> bench venv with ultrafine_vec, the Rig examples, perf, and the
# arXiv 1M / 100k stores in bench/cache/cloud/. Stops on the first error.
set -euo pipefail
cd "$(dirname "$0")/../.."
sudo apt-get update -q
sudo apt-get install -y -q build-essential git sysbench numactl pkg-config python3.12-dev
sudo apt-get install -y -q linux-tools-common "linux-tools-$(uname -r)" || echo "no perf for this kernel"
curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
(cd bench && uv sync --frozen --python 3.12)
VIRTUAL_ENV=$PWD/bench/.venv bench/.venv/bin/maturin develop --uv --release --manifest-path python/Cargo.toml
cargo build --release -p rig-ultrafine --examples
bench/.venv/bin/python bench/fetch_datasets_v2.py --only arxiv768_1m
bench/.venv/bin/python bench/fetch_highdim.py
bench/.venv/bin/python bench/cloud/prepare.py
