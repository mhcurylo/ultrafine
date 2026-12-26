#!/usr/bin/env bash
# When does splitting a scan across threads pay (rust/examples/fanout_sweep.rs, fanout_load.rs)?
# Idle sweep over 128, 768 and 1536 dims, single queries and batches; LOAD=1 adds open-loop load.
# Results land in bench/cache/cloud/fanout/; DONE marks the end.
#   env: MAX (threads, default one per core), SECS (per sweep cell, default 0.5), SKIP_SETUP=1,
#        SKIP_SWEEP=1, LOAD=1, LOAD_ARGS_<dim> (fanout_load arguments; a dim without them is not run)
#   laptop: bench/cloud/drive.sh NAME TYPE IMAGE LABEL fanout bench/cloud/run_fanout.sh
set -u
cd "$(dirname "$0")/../.."
OUT=$PWD/bench/cache/cloud/fanout
D=$PWD/bench/cache/fanout-f32
mkdir -p "$OUT" "$D"
exec > >(tee -a "$OUT/run.log") 2>&1
stage() { echo; echo "== $(date -u +%T) $*"; }
run() { "$@" || echo "!! FAILED ($?): $*"; }
if [[ -z "${SKIP_SETUP:-}" ]]; then
    stage setup
    ULTRA_ONLY=1 FANOUT_ONLY=1 STANDARD_ONLY=1 DATASETS="sift arxiv768_1m dbpedia1536_500k" bench/cloud/setup.sh \
        || { echo "!! setup failed"; date -u > "$OUT/DONE"; exit 1; }
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
MAX=${MAX:-$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)}
{ lscpu; numactl --hardware; uname -a; git rev-parse HEAD; echo "threads=$MAX"; } > "$OUT/machine.txt" 2>&1
{ git status --porcelain; echo; git diff HEAD; } > "$OUT/worktree.diff" 2>&1
stage "memory bandwidth, one thread"
sysbench memory --memory-block-size=1G --memory-total-size=40G --memory-oper=read --threads=1 run \
    | grep transferred | tee "$OUT/bandwidth.txt"
stage build
run cargo build --release -p ultrafine-vec --example fanout_sweep --example fanout_load
stage "raw vectors"
run bench/.venv/bin/python - "$D" <<'PY'
import sys, h5py, numpy as np
out = sys.argv[1]
def put(name, docs, queries):
    for part, a in (("docs", docs), ("queries", queries)):
        a = np.asarray(a, "<f4")
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        a.astype("<f4").tofile(f"{out}/{name}_{part}.f32")
with h5py.File("bench/cache/sift-128-euclidean.hdf5") as h:
    put("128", h["train"][:], h["test"][:1000])
for dim, name in (("768", "arxiv768_1m"), ("1536", "dbpedia1536_500k")):
    z = np.load(f"bench/cache/{name}.npz")
    put(dim, z["D_fp32"], z["Q_fp32"])
PY
PIN=(bench/.venv/bin/python bench/run_pinned.py --cores "$MAX" --)
data() { echo --dim "$1" --docs "$D/$1_docs.f32" --queries "$D/$1_queries.f32"; }
if [[ -z "${SKIP_SWEEP:-}" ]]; then
    for cell in "128 1000000" "768 100000" "768 1000000" "1536 500000"; do
        read -r dim n <<< "$cell"
        stage "sweep $dim dims, $n docs, $MAX threads"
        # shellcheck disable=SC2046
        run "${PIN[@]}" target/release/examples/fanout_sweep $(data "$dim") --n "$n" \
            --secs "${SECS:-0.5}" > "$OUT/sweep_${dim}_$n.tsv"
    done
fi
if [[ -n "${LOAD:-}" ]]; then
    for dim in 128 768 1536; do
        args=LOAD_ARGS_$dim
        [[ -n "${!args:-}" ]] || continue
        stage "load, $dim dims: ${!args}"
        # shellcheck disable=SC2046,SC2086
        run "${PIN[@]}" target/release/examples/fanout_load $(data "$dim") ${!args} > "$OUT/load_$dim.md"
    done
fi
date -u > "$OUT/DONE"
