#!/usr/bin/env bash
# Where does the time of a batch of 8 go that does not shrink with threads? At 1 and MAX threads,
# arXiv 1M, Rig path, one caller. Every count and sample is from the sweep alone:
#  - perf stat: IPC, and task-clock over the sweep's seconds = threads busy on average (idle ->
#    serial part; busy but slow -> spinning or contention)
#  - perf record call graphs, top symbols (Rayon spinning shows as its sleep/steal functions), from
#    a build with frame pointers and line tables. perf_t*.folded has one line per stack, for
#    `inferno-flamegraph` or grep.
#  - the same sweep with --direct (no spawn_blocking hand-off)
#   args: OUT dir, MAX cores
set -u
source "$(dirname "$0")/perf_window.sh"
cd "$(dirname "$0")/../.."
OUT=${1:-bench/cache/cloud/diag}; MAX=${2:-8}
PY=bench/.venv/bin/python EX=release/examples/bench_rig_concurrent
mkdir -p "$OUT"
perf_ready || exit 1
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only RUSTFLAGS="-C force-frame-pointers=yes" \
    cargo build --release -q -p rig-ultrafine --example bench_rig_concurrent --target-dir target/profile || exit 1
{
for t in 1 "$MAX"; do
    common=(--cores "$t" --store bench/cache/cloud/arxiv768_1m --sweep 8 --seconds 10 --repeats 1)
    pin=($PY bench/run_pinned.py --cores "$t" --)
    echo "== t=$t perf stat"
    perf stat "${PERF_WINDOW[@]}" -e task-clock,cycles,instructions -- \
        "${pin[@]}" target/$EX "${common[@]}" --perf-ctl "$PERF_CTL" 2>&1 | grep -vE "^\s*$"
    echo "== t=$t --direct"
    "${pin[@]}" target/$EX "${common[@]}" --direct 2>&1 | tail -4
    echo "== t=$t perf record"
    perf record "${PERF_WINDOW[@]}" -F 999 -g -o "$OUT/perf_t$t.data" -- \
        "${pin[@]}" target/profile/$EX "${common[@]}" --perf-ctl "$PERF_CTL" >/dev/null 2>&1
    perf report -i "$OUT/perf_t$t.data" --stdio --no-children --sort symbol --percent-limit 0.5 2>/dev/null \
        | sed -nE "/^ +[0-9]/s/ +$//p" | head -40
    perf report -i "$OUT/perf_t$t.data" --stdio --no-children --no-inline -g folded,0,caller,function,count --sort symbol 2>/dev/null \
        | sed -nE 's/^([0-9]+) (.+)$/\2 \1/p' > "$OUT/perf_t$t.folded"
done
} 2>&1 | tee "$OUT/profile_batch.txt"
