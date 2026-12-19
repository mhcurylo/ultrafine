#!/usr/bin/env bash
# Stage 4 of cloud_benchmark_tropical_roofline_specification.md on an 8-core-tier VM: every table
# at the widest thread count first (8T, or MAX), then 4T, then 1T, so a run cut short still has
# the headline columns. Scripts write fixed JSON names in bench/cache/, so after each run the
# JSONs it touched and its log are moved to bench/cache/cloud/stage4/t<T>/. Every step runs even
# if one fails (each capped by STEP_TIMEOUT); bench/cache/cloud/stage4/DONE marks the end.
#   env: MAX (default nproc), THREAD_LIST (space-separated thread counts, e.g. "4 1"),
#        STEP_TIMEOUT (default 3h), SKIP_SETUP=1, ONLY=<space-separated step names>,
#        TENANT_CELLS (tenant_load `--cells`, default every layout at m = 256, 1024, 4096, 16384),
#        TENANT_MIN_DOCS (tenant_load `--min-docs`, default 8192,8192), STORE_CELLS (store_load),
#        STORE_MIN_DOCS (store_load `--min-docs`, default 8192,131072),
#        CALLERS (run.py `--callers` for batch_competitors, standalone_systems, filtered, tenants;
#        default `cores`: Q=1 again from as many Python threads as cores, the nt_concurrent
#        track; 1 = off),
#        ULTRA_ONLY=1 (skip Postgres/Qdrant setup; ultrafine rows only, plus the FAISS Flat canary in
#        batch_competitors; rig_competitors Option A; pdx_head_to_head full)
set -u
cd "$(dirname "$0")/../.."
OUT=bench/cache/cloud/stage4
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
if [[ -n "${ULTRA_ONLY:-}" ]]; then
    export SKIP_POSTGRES=1 SKIP_QDRANT=1
    UF_FLAG=(--only-ultrafine)
    BATCH_SEL=(--baseline "FAISS Flat")  # ultrafine plus the canary row (benchmark.md)
    DUR_ARGS=(--systems ultrafine:every_op ultrafine:batched ultrafine:none)
    RIG_ARGS=(--engines ultrafine --filters none,1% --tenant-mode fixed)
else
    UF_FLAG=()
    BATCH_SEL=()
    DUR_ARGS=()
    RIG_ARGS=()
fi
if [[ -z "${SKIP_SETUP:-}" ]]; then
    bench/cloud/setup.sh && bench/cloud/setup_stage4.sh || { echo "!! setup failed"; date -u > "$OUT/DONE"; exit 1; }
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
MAX=${MAX:-$(nproc)}
STEP_TIMEOUT=${STEP_TIMEOUT:-3h}
PY=bench/.venv/bin/python
{ lscpu; numactl --hardware; uname -a; git rev-parse HEAD; } > "$OUT/machine.txt"
{ date -u +%F; git rev-parse HEAD; echo "dirty: $(git status --porcelain | wc -l)"
  echo "UF_PYPI_VERSION=${UF_PYPI_VERSION:-local} UF_CRATES_VERSION=${UF_CRATES_VERSION:-local} ULTRA_ONLY=${ULTRA_ONLY:-0}"
  [[ -x bench/cache/bin/qdrant ]] && bench/cache/bin/qdrant --version || echo "qdrant: skipped"
  [[ -x bench/cache/pg/bin/postgres ]] && bench/cache/pg/bin/postgres --version || echo "postgres: skipped"
  uv pip freeze --python "$PY" 2>/dev/null || "$PY" -m pip freeze; } > "$OUT/versions.txt" 2>&1
# The exact tree that ran: dirty file list and the diff against HEAD (untracked files listed, not diffed).
{ git status --porcelain; echo; git diff HEAD; } > "$OUT/worktree.diff" 2>&1
if [[ -n "${THREAD_LIST:-}" ]]; then
    read -r -a THREADS <<< "$THREAD_LIST"
else
    THREADS=("$MAX"); for t in 4 1; do (( t < MAX )) && THREADS+=("$t"); done
fi

step() {  # step T NAME cmd...
    local t=$1 name=$2; shift 2
    [[ -n ${ONLY:-} && " $ONLY " != *" $name "* ]] && return
    local d="$OUT/t$t"; mkdir -p "$d"
    touch "$OUT/.mark"
    echo "== $(date -u +%T) t=$t $name"
    timeout "$STEP_TIMEOUT" "$@" > "$d/$name.log" 2>&1 || echo "!! FAILED ($?) t=$t $name"
    find bench/cache -maxdepth 1 -name '*.json' -newer "$OUT/.mark" -exec cp {} "$d/" \;
    tail -3 "$d/$name.log"
}

for t in "${THREADS[@]}"; do
    # 1. batching table: Q = 1 vs Q = 8 (engine and store), plus the Rig path
    if (( t > 1 || MAX == 1 )); then
        step "$t" batch $PY bench/bench_batch.py --cores "$t" arxiv768_100k arxiv768_1m dbpedia1536_100k
        step "$t" batch_store $PY bench/bench_batch.py --cores "$t" --store arxiv768_100k arxiv768_1m
    fi
    step "$t" rig_sweep_1m $PY bench/run_pinned.py --cores "$t" -- target/release/examples/bench_rig_concurrent \
        --cores "$t" --store bench/cache/cloud/arxiv768_1m --sweep 1,8 --out "$OUT/t$t/rig_sweep_1m.json"
    step "$t" rig_sweep_100k $PY bench/run_pinned.py --cores "$t" -- target/release/examples/bench_rig_concurrent \
        --cores "$t" --store bench/cache/cloud/arxiv768_100k --sweep 1,8 --out "$OUT/t$t/rig_sweep_100k.json"
    step "$t" rig_competitors $PY bench/run_pinned.py --cores "$t" -- bench/rig-bench/target/release/bench_rig_competitors \
        --cores "$t" --npz bench/cache/arxiv768_100k.npz --cache-dir bench/cache/idx/rig \
        --qdrant-bin bench/cache/bin/qdrant --out "$OUT/t$t/rig_competitors.json" \
        ${RIG_ARGS[@]+"${RIG_ARGS[@]}"}
    step "$t" batch_competitors $PY bench/run.py batch --cores "$t" --callers "${CALLERS:-cores}" ${BATCH_SEL[@]+"${BATCH_SEL[@]}"} arxiv768_100k arxiv768_1m
    # 2-3. cross-engine (includes cold_start), filtered, sparse+hybrid, durability, Mem0
    step "$t" standalone_systems $PY bench/run.py systems --cores "$t" --callers "${CALLERS:-cores}" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
    step "$t" filtered $PY bench/run.py filtered --cores "$t" --callers "${CALLERS:-cores}" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
    step "$t" sparse_hybrid $PY bench/bench_sparse_hybrid.py --cores "$t" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
    # 3b. tenant filters: competitors on one collection, then cluster_by by filter shape
    step "$t" tenants $PY bench/run.py tenants --cores "$t" --callers "${CALLERS:-cores}" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
    CB_THREADS=pool; (( t == 1 )) && CB_THREADS=inline
    step "$t" cluster_bench $PY bench/run_pinned.py --cores "$t" -- target/release/examples/cluster_bench \
        --src bench/cache/cloud/arxiv768_1m/store --queries bench/cache/cloud/arxiv768_1m/queries.f32 \
        --threads "$CB_THREADS" --out "$OUT/t$t/cluster_bench.json"
    if [[ $t == "${THREADS[0]}" ]]; then
        step "$t" durability $PY bench/durability_probe.py --cores "$t" ${DUR_ARGS[@]+"${DUR_ARGS[@]}"}
        step "$t" mem0 $PY bench/bench_integrations_mem0.py --cores "$t" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
        # shared documents (10% of rows in two tenants) fall outside every tenant run
        step "$t" cluster_bench_shared $PY bench/run_pinned.py --cores "$t" -- target/release/examples/cluster_bench \
            --src bench/cache/cloud/arxiv768_1m/store --queries bench/cache/cloud/arxiv768_1m/queries.f32 \
            --threads pool --shared 0.1 --out "$OUT/t$t/cluster_bench_shared.json"
        # open-loop tenant traffic: a clustered tenant is a block of slots, a scattered one random
        # slots; one fan-out rule (8192 gathers, a block counts ~m/8) on both sides
        step "$t" tenant_load $PY bench/run_pinned.py --cores "$t" -- target/release/examples/fanout_load \
            --queries bench/cache/cloud/arxiv768_1m/queries.f32 \
            --gen bench/cache/cloud/arxiv768_1m/store/gen_000001 \
            --cells "${TENANT_CELLS:-random:256,block:256,random:1024,block:1024,random:4096,block:4096,random:16384,block:16384}" \
            --min-docs "${TENANT_MIN_DOCS:-8192,8192}" --mix filtered,both
        # a store per tenant: unfiltered single queries on an m-row store, at the 8192-row gate
        # and at 131,072 (a dense row counted as 1/16 of a gather)
        step "$t" store_load $PY bench/run_pinned.py --cores "$t" -- target/release/examples/fanout_load \
            --queries bench/cache/cloud/arxiv768_1m/queries.f32 \
            --gen bench/cache/cloud/arxiv768_1m/store/gen_000001 \
            --cells "${STORE_CELLS:-store:8192,store:16384,store:32768,store:65536,store:131072}" \
            --min-docs "${STORE_MIN_DOCS:-8192,131072}" --mix filtered,both
    fi
    step "$t" standalone_pareto $PY bench/run.py pareto --cores "$t" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
    if (( t > 1 || MAX == 1 )); then
        step "$t" pdx_head_to_head $PY bench/bench_pdx_head_to_head.py --cores "$t" --include-large
    fi
done
date -u > "$OUT/DONE"
