#!/usr/bin/env bash
# Single-query fan-out sweep (rust/examples/fanout_sweep.rs) on one VM: 1T against each power of
# two below MAX and MAX itself, dense / full / block / random candidates on arXiv 100k and 1M,
# with 8 rotating allowed sets (sets8.md) and with one reused set (sets1.md). Results land in
# bench/cache/cloud/fanout/; DONE marks the end. LOAD=1 also runs rust/examples/fanout_load.rs
# (open-loop direct callers, two single-query fan-out thresholds, LOAD_GATES as fanout_load --min-docs;
# load.md). On SMT VMs (c4d-standard-8: 4 cores x 2) the
# rows above the core count use SMT siblings, and rayon does not choose which CPUs a cap uses.
#   env: MAX (default nproc), REPS (default 10), SKIP_SETUP=1, SKIP_SWEEP=1, LOAD=1,
#        LOAD_GATES (default 8192,0), SECONDS_PER_POINT (default 4)
#   laptop: bench/cloud/drive.sh NAME TYPE IMAGE LABEL fanout bench/cloud/run_fanout.sh
set -u
cd "$(dirname "$0")/../.."
OUT=bench/cache/cloud/fanout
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
PY=bench/.venv/bin/python
BIN=target/release/examples/fanout_sweep
DOCS=bench/cache/cloud/fanout_docs_32k.f32
{ lscpu; numactl --hardware; uname -a; git rev-parse HEAD; echo "RUSTFLAGS=${RUSTFLAGS:-<none>}"; } > "$OUT/machine.txt"
{ git status --porcelain; echo; git diff HEAD; } > "$OUT/worktree.diff" 2>&1

stage "build"
run cargo build --release -p ultrafine-vec --example fanout_sweep --example fanout_load
# The dense cells index the first 32768 arXiv 100k rows.
[[ -f $DOCS ]] || run $PY -c "import numpy as np, sys; np.load(sys.argv[1])['D_fp32'][:32768].astype('<f4').tofile(sys.argv[2])" \
    bench/cache/arxiv768_100k.npz "$DOCS"

SWEEP_SETS="8 1"
[[ -n "${SKIP_SWEEP:-}" ]] && SWEEP_SETS=""
for sets in $SWEEP_SETS; do
    stage "sweep sets=$sets, MAX=$MAX"
    run $PY bench/run_pinned.py --cores "$MAX" -- $BIN \
        --docs "$DOCS" \
        --queries bench/cache/cloud/arxiv768_100k/queries.f32 \
        --gen bench/cache/cloud/arxiv768_100k/store/gen_000001 \
        --gen bench/cache/cloud/arxiv768_1m/store/gen_000001 \
        --filt-m 256,512,1024,1536,2048,3072,4096,6144,8192,16384,32768 \
        --reps "$REPS" --sets "$sets" | tee "$OUT/sets$sets.md"
done

if [[ -n "${LOAD:-}" ]]; then
    stage "load, MAX=$MAX"
    run $PY bench/run_pinned.py --cores "$MAX" -- target/release/examples/fanout_load \
        --queries bench/cache/cloud/arxiv768_100k/queries.f32 \
        --gen bench/cache/cloud/arxiv768_100k/store/gen_000001 \
        --gen bench/cache/cloud/arxiv768_1m/store/gen_000001 \
        --min-docs "${LOAD_GATES:-8192,0}" --seconds "${SECONDS_PER_POINT:-4}" | tee "$OUT/load.md"
fi
date -u > "$OUT/DONE"
