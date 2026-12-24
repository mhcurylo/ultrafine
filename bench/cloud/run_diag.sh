#!/usr/bin/env bash
# Two questions on one VM (after run_small.sh's results):
#  1. x86 only: why the engine's summed scan bandwidth stops at ~50 GB/s on c4d-standard-8 while
#     sysbench reads ~100. perf stat (GHz, IPC) on the roof at 1/2/4 processes, then the roof again
#     with transparent huge pages on (the code table is per-process heap memory).
#  2. D-057's coalescing wait: open loop on arXiv 100k around the load where a lone scan barely
#     fits between arrivals, --hold-frac 0.25 (shipping) vs 0, run A B A B to expose drift; plus
#     arXiv 1M at 50/80/90%. The sender is pinned to a CPU outside the server's set.
#   env: MAX (server cores), SENDER (sender CPU), SKIP_SETUP=1
set -u
source "$(dirname "$0")/perf_window.sh"
cd "$(dirname "$0")/../.."
OUT=bench/cache/cloud/diag
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
stage() { echo; echo "== $(date -u +%T) $*"; }
run() { "$@" || echo "!! FAILED ($?): $*"; }
if [[ -z "${SKIP_SETUP:-}" ]]; then
    stage setup
    bench/cloud/setup.sh || { echo "!! setup failed"; exit 1; }
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
PY=bench/.venv/bin/python
BIN=target/release/examples/bench_rig_concurrent
perf_ready || exit 1
CORES=(); for t in 1 2 4 8; do (( t <= MAX )) && CORES+=("$t"); done
{ lscpu; lscpu -e=CPU,CORE; uname -a; git rev-parse HEAD; cat /sys/kernel/mm/transparent_hugepage/enabled; } > "$OUT/machine.txt"
echo "MAX=$MAX SENDER=$SENDER"

if [[ $(uname -m) == x86_64 ]]; then
    stage "x86 bandwidth: DRAM probe"
    run bench/cloud/mem_probe.sh "$OUT" "$MAX"
    stage "x86 bandwidth: perf stat on the roof"
    for t in "${CORES[@]}"; do
        run perf stat "${PERF_WINDOW[@]}" -e task-clock,cycles,instructions -o "$OUT/perf_roof_t$t.txt" -- \
            $PY bench/cloud/roof.py --processes "$t" --repeats 1 --perf-ctl "$PERF_CTL" arxiv768_1m --out "$OUT/roof_perf.jsonl"
        cat "$OUT/perf_roof_t$t.txt"
    done
    stage "x86 bandwidth: roof with THP=always"
    echo always | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
    for t in "${CORES[@]}"; do run $PY bench/cloud/roof.py --processes "$t" arxiv768_1m --out "$OUT/roof_thp.jsonl"; done
    grep AnonHugePages /proc/meminfo
    echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
fi

stage "profile: batch of 8 at 1 and $MAX threads"
run bench/cloud/profile_batch.sh "$OUT" "$MAX"

pin() { run $PY bench/run_pinned.py --cores "$MAX" -- $BIN --cores "$MAX" --sender-cpu "$SENDER" "$@"; }
stage "hold: arXiv 100k around the lone-scan knee"
for pass in a b; do
    for h in 0.25 0; do
        pin --store bench/cache/cloud/arxiv768_100k --load 0.4,0.45,0.5,0.55,0.6,0.8,0.9 --slots 1 \
            --auto-slots 4 --hold-frac "$h" --seconds 5 --repeats 3 --out "$OUT/hold${h}_100k_$pass.json"
    done
done
stage "hold: arXiv 1M"
for h in 0.25 0; do
    pin --store bench/cache/cloud/arxiv768_1m --load 0.5,0.8,0.9 --slots 1 --auto-slots 4 \
        --hold-frac "$h" --seconds 5 --repeats 3 --out "$OUT/hold${h}_1m.json"
done
stage done
date -u > "$OUT/DONE"
