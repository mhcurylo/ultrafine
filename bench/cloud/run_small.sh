#!/usr/bin/env bash
# Rig stages 0-3b of cloud_benchmark_tropical_roofline_specification.md, sized for a VM of up to
# 8 vCPUs (a 12-vCPU project quota, one VM at a time): c4a-standard-8 (8 cores) or
# c4d-standard-8 (4 cores x 2 SMT; its 8T rows use SMT siblings). Run from the repo root on a
# fresh Ubuntu 24.04 VM after cloning the bundle. Every stage runs even if an earlier one failed;
# results land in bench/cache/cloud/, the log in bench/cache/cloud/run.log, and
# bench/cache/cloud/DONE marks the end.
#   env: MAX (default: nproc), SKIP_SETUP=1 to reuse an existing build and data
set -u
cd "$(dirname "$0")/../.."
OUT=bench/cache/cloud
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
MAX=${MAX:-$(nproc)}
PY=bench/.venv/bin/python
BIN=target/release/examples/bench_rig_concurrent
CORES=(); for t in 1 2 4 8 16; do (( t <= MAX )) && CORES+=("$t"); done
SLOTS=(); for s in 1 2 4 8; do (( s <= MAX && MAX % s == 0 )) && SLOTS+=("$s"); done
SLOTS_CSV=$(IFS=,; echo "${SLOTS[*]}")
stage() { echo; echo "== $(date -u +%T) $*"; }
run() { "$@" || echo "!! FAILED ($?): $*"; }

if [[ -z "${SKIP_SETUP:-}" ]]; then
    stage setup
    sudo apt-get update -q && sudo apt-get install -y -q build-essential git sysbench numactl pkg-config python3.12-dev
    curl -LsSf https://astral.sh/uv/0.13.13/install.sh | sh
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    (cd bench && uv sync --frozen --python 3.12)
    VIRTUAL_ENV=$PWD/bench/.venv bench/.venv/bin/maturin develop --uv --release --manifest-path rust/Cargo.toml
    cargo build --release -p rig-ultrafine --examples
    stage data
    $PY bench/fetch_datasets_v2.py --only arxiv768_1m
    $PY bench/fetch_highdim.py
    $PY bench/cloud/prepare.py
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
{ lscpu; numactl --hardware; uname -a; git rev-parse HEAD; echo "RUSTFLAGS=${RUSTFLAGS:-<none>}"; } > "$OUT/machine.txt"
echo "MAX=$MAX cores: ${CORES[*]} slots: $SLOTS_CSV"

pin() { local t=$1; shift; run $PY bench/run_pinned.py --cores "$t" -- $BIN --cores "$t" "$@"; }

stage "stage 0: roof"
for t in "${CORES[@]}"; do run $PY bench/cloud/roof.py --processes "$t" arxiv768_1m --out "$OUT/stage0_roof.jsonl"; done
for t in "${CORES[@]}"; do
    echo "sysbench t=$t"
    sysbench memory --memory-block-size=2G --memory-total-size=128G --memory-oper=read \
        --memory-access-mode=seq --threads="$t" run | grep transferred
done | tee "$OUT/stage0_sysbench.txt"

stage "stage 1: compute line"
pin 1 --store "$OUT/arxiv768_1m" --sweep 1,2,4,8 --out "$OUT/stage1.json"
run $PY bench/bench_pass_split.py --cores 1 --queries 200 arxiv768_1m | tee "$OUT/stage1_pass_split.txt"

stage "stage 2: kinks"
for t in "${CORES[@]}"; do pin "$t" --store "$OUT/arxiv768_1m" --sweep 1,8 --out "$OUT/stage2_t$t.json"; done

stage "stage 2b: emulated slots"
pin "$MAX" --store "$OUT/arxiv768_1m" --slots "$SLOTS_CSV" --out "$OUT/stage2b_$MAX.json"

stage "stage 3b: open loop (decides D-058)"
for d in arxiv768_1m arxiv768_100k; do
    pin "$MAX" --store "$OUT/$d" --load 0.5,0.8,0.9,1.0,1.1 --slots "$SLOTS_CSV" --auto-slots 4 \
        --seconds 5 --repeats 3 --out "$OUT/stage3b_$d.json"
done

stage "stage 3: modes"
for d in arxiv768_1m arxiv768_100k; do
    pin "$MAX" --store "$OUT/$d" --modes B,C --conc 1,4,8,16 --out "$OUT/stage3_$d.json"
done

stage done
date -u > "$OUT/DONE"
