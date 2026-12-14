#!/usr/bin/env bash
# Where is the ~7 ms per batch of 8 that does not shrink with threads (Stage 2 fit
# T(8,t) = 7.2 + 121.7/t ms on c4a)? At 1 and MAX threads, arXiv 1M, Rig path, one caller:
#  - perf stat task-clock / wall = how many threads are busy on average (idle -> serial part;
#    busy but slow -> spinning or contention)
#  - perf record call graphs, top symbols (Rayon spinning shows as its sleep/steal functions)
#  - the same sweep with --direct (no spawn_blocking hand-off)
#   args: OUT dir, MAX cores
set -u
cd "$(dirname "$0")/../.."
OUT=${1:-bench/cache/cloud/diag}; MAX=${2:-8}
PY=bench/.venv/bin/python; BIN=target/release/examples/bench_rig_concurrent
mkdir -p "$OUT"
sudo sysctl -qw kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0
{
for t in 1 "$MAX"; do
    common=(--cores "$t" --store bench/cache/cloud/arxiv768_1m --sweep 8 --seconds 10 --repeats 1)
    echo "== t=$t perf stat"
    perf stat -e task-clock,cycles,instructions -- $PY bench/run_pinned.py --cores "$t" -- $BIN "${common[@]}" 2>&1 | grep -vE "^\s*$"
    echo "== t=$t --direct"
    $PY bench/run_pinned.py --cores "$t" -- $BIN "${common[@]}" --direct 2>&1 | tail -4
    echo "== t=$t perf record"
    perf record -F 999 -g -o "$OUT/perf_t$t.data" -- $PY bench/run_pinned.py --cores "$t" -- $BIN "${common[@]}" >/dev/null 2>&1
    perf report -i "$OUT/perf_t$t.data" --stdio --no-children --sort symbol --percent-limit 0.5 2>/dev/null \
        | grep -E "^ +[0-9]" | head -40
done
} 2>&1 | tee "$OUT/profile_batch.txt"
