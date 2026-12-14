#!/usr/bin/env bash
# Kill test of an engine change: a batch sweep (Q = 1, 8) of the binary at OLD (default HEAD~1)
# and at HEAD, interleaved old/new per repeat, on arXiv 1M and 100k at each thread count.
# Results land in bench/cache/cloud/ab/{old,new}_<data>_t<T>_r<R>.json, bench/cache/cloud/ab/DONE
# marks the end.
#   env: THREADS (default "1 MAX"), MAX (default nproc), ROUNDS (default 3), OLD (default HEAD~1),
#        SKIP_SETUP=1 to reuse an existing build and data
set -u
cd "$(dirname "$0")/../.."
OUT=bench/cache/cloud/ab
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
if [[ -z "${SKIP_SETUP:-}" ]]; then
    bench/cloud/setup.sh || { echo "!! setup failed"; exit 1; }
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
MAX=${MAX:-$(nproc)}
THREADS=${THREADS:-"1 $MAX"}
ROUNDS=${ROUNDS:-3}
OLD=${OLD:-HEAD~1}
EX=target/release/examples/bench_rig_concurrent
cargo build --release -q -p rig-ultrafine --example bench_rig_concurrent && cp $EX "$OUT/new"
git checkout -q "$OLD" -- rust crates
cargo build --release -q -p rig-ultrafine --example bench_rig_concurrent && cp $EX "$OUT/old"
git checkout -q HEAD -- rust crates
{ git rev-parse "$OLD" HEAD; lscpu; } > "$OUT/machine.txt"
for d in arxiv768_1m arxiv768_100k; do
    for t in $THREADS; do
        for r in $(seq "$ROUNDS"); do
            for b in old new; do
                echo "== $(date -u +%T) $b $d t=$t r=$r"
                bench/.venv/bin/python bench/run_pinned.py --cores "$t" -- "$OUT/$b" --cores "$t" \
                    --store "bench/cache/cloud/$d" --sweep 1,8 --out "$OUT/${b}_${d}_t${t}_r${r}.json" \
                    || echo "!! FAILED $b $d t=$t r=$r"
            done
        done
    done
done
date -u > "$OUT/DONE"
