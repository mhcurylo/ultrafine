#!/usr/bin/env bash
# D-112 kill tests on one VM, arXiv 100k and 1M. (1) rust/examples/fanout_sweep.rs, 8 rotating
# allowed sets: the cost-model gate (`auto`) against inline and forced whole-pool fan-out
# (sweep.md). (2) rust/examples/fanout_load.rs: open-loop direct callers, `auto` against the
# count rule, filtered-only and mixed with unfiltered waves of 8 (load.md). Results land in
# bench/cache/cloud/d112/; DONE marks the end.
#   env: MAX (default nproc), REPS (default 10), SECONDS_PER_POINT (default 4), SKIP_SETUP=1
#   laptop: bench/cloud/drive.sh NAME TYPE IMAGE LABEL d112 bench/cloud/run_d112.sh
set -u
cd "$(dirname "$0")/../.."
OUT=bench/cache/cloud/d112
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
stage() { echo; echo "== $(date -u +%T) $*"; }
run() { "$@" || echo "!! FAILED ($?): $*"; }
if [[ -z "${SKIP_SETUP:-}" ]]; then
    stage setup
    FANOUT_ONLY=1 bench/cloud/setup.sh || { echo "!! setup failed"; date -u > "$OUT/DONE"; exit 1; }
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
MAX=${MAX:-$(nproc)}
REPS=${REPS:-10}
SECS=${SECONDS_PER_POINT:-4}
PY=bench/.venv/bin/python
DOCS=bench/cache/cloud/fanout_docs_32k.f32
Q=bench/cache/cloud/arxiv768_100k/queries.f32
G100K=bench/cache/cloud/arxiv768_100k/store/gen_000001
G1M=bench/cache/cloud/arxiv768_1m/store/gen_000001
{ lscpu; numactl --hardware; uname -a; git rev-parse HEAD; echo "RUSTFLAGS=${RUSTFLAGS:-<none>}"; } > "$OUT/machine.txt"
{ git status --porcelain; echo; git diff HEAD; } > "$OUT/worktree.diff" 2>&1

stage build
run cargo build --release -p ultrafine-vec --example fanout_sweep --example fanout_load
[[ -f $DOCS ]] || run $PY -c "import numpy as np, sys; np.load(sys.argv[1])['D_fp32'][:32768].astype('<f4').tofile(sys.argv[2])" \
    bench/cache/arxiv768_100k.npz "$DOCS"

stage "kill test 1: sweep, MAX=$MAX"
run $PY bench/run_pinned.py --cores "$MAX" -- target/release/examples/fanout_sweep \
    --docs "$DOCS" --queries "$Q" --gen "$G100K" --gen "$G1M" \
    --dense-m 512,1024,1536,2048,3072,4096,6144,8192,16384 \
    --filt-m 256,512,1024,1536,2048,3072,4096,6144,8192,16384 \
    --reps "$REPS" --sets 8 | tee "$OUT/sweep.md"

stage "kill test 2: load, MAX=$MAX"
run $PY bench/run_pinned.py --cores "$MAX" -- target/release/examples/fanout_load \
    --queries "$Q" --gen "$G100K" --gen "$G1M" --seconds "$SECS" | tee "$OUT/load.md"
date -u > "$OUT/DONE"
