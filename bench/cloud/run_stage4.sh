#!/usr/bin/env bash
# The benchmark tables on one VM: single query; batch, callers and filters; tenants; store; sparse
# and hybrid; Rig. The widest thread count runs first (8T, or MAX) and builds every index, the
# 1-core layouts included; the 1T pass reuses them. A 4T pass on a wider machine is a scaling check:
# ultrafine and FAISS Flat only. Tenants, store, sparse and Rig run at the widest count only.
# Scripts write fixed JSON names in bench/cache/, so after each run the JSONs it touched and its log
# are copied to bench/cache/cloud/stage4/t<T>/. Every step runs even if one fails (each capped by
# STEP_TIMEOUT); bench/cache/cloud/stage4/DONE marks the end.
#   env: MAX (default nproc), THREAD_LIST (space-separated thread counts, e.g. "4 1"),
#        STEP_TIMEOUT (default 3h), SKIP_SETUP=1, ONLY=<space-separated step names>; it is also how
#        the on-demand steps run (batch, batch_store, rig_sweep_1m, rig_sweep_100k, filtered,
#        cluster_bench, cluster_bench_shared, tenant_load, pdx_head_to_head),
#        TENANT_CELLS (tenant_load `--cells`, default every layout at m = 256, 1024, 4096, 16384),
#        TENANT_MIN_DOCS (tenant_load `--min-docs`, default 8192,8192),
#        CALLERS (run.py `--callers` for batch_competitors, tenants, filtered; default `cores`: Q=1
#        again from as many Python threads as cores, the nt_concurrent track; 1 = off),
#        ULTRA_ONLY=1 (skip Postgres/Qdrant setup; ultrafine rows only, plus the FAISS Flat canary in
#        batch_competitors)
set -u
cd "$(dirname "$0")/../.."
OUT=bench/cache/cloud/stage4
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
if [[ -n "${ULTRA_ONLY:-}" ]]; then
    export ULTRA_ONLY SKIP_POSTGRES=1 SKIP_QDRANT=1
    UF_FLAG=(--only-ultrafine)
    BATCH_SEL=(--baseline "FAISS Flat")  # ultrafine plus the canary row (benchmark.md)
    DUR_ARGS=(--systems ultrafine:every_op ultrafine:batched ultrafine:none)
    RIG_ARGS=(--engines ultrafine)
else
    UF_FLAG=()
    BATCH_SEL=()
    DUR_ARGS=()
    RIG_ARGS=(--engines ultrafine,qdrant)
fi
export DATASETS="sift arxiv768_1m arxiv_50k"
if [[ -z "${ONLY:-}" ]]; then export STANDARD_ONLY=1; else DATASETS+=" dbpedia1536_500k"; fi  # pdx_head_to_head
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

WIDEST=${THREADS[0]}
for t in "${THREADS[@]}"; do
    # systems merges its sections into the JSON it finds: each pass starts without the last one's
    rm -f bench/cache/v2_standalone_systems.json
    # ultrafine plus FAISS Flat where only those two run: batch at one core, and every 4T cell on a
    # wider machine
    PARETO_SEL=(${UF_FLAG[@]+"${UF_FLAG[@]}"}) BATCH=(${BATCH_SEL[@]+"${BATCH_SEL[@]}"})
    if (( t < WIDEST )) && [[ -z "${ULTRA_ONLY:-}" ]]; then
        BATCH=(--baseline "FAISS Flat")
        (( t > 1 )) && PARETO_SEL=(--baseline "FAISS IndexFlat")
    fi
    # 1. single query
    step "$t" standalone_pareto $PY bench/run.py pareto --cores "$t" ${PARETO_SEL[@]+"${PARETO_SEL[@]}"}
    # 2. batch and callers at 1M; filter selectivity at 100k
    step "$t" batch_competitors $PY bench/run.py batch --cores "$t" --callers "${CALLERS:-cores}" ${BATCH[@]+"${BATCH[@]}"} arxiv768_1m
    if (( t == WIDEST || t == 1 )); then
        step "$t" filter_cliff $PY bench/run.py systems --only filter-cliff --cores "$t" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
    fi
    if (( t == WIDEST )); then
        # 3. tenant filters
        step "$t" tenants $PY bench/run.py tenants --cores "$t" --callers "${CALLERS:-cores}" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
        # 4. store: open, churn, reader stalls and certificate counters; durability; Mem0
        step "$t" store_systems $PY bench/run.py systems --only cold-start,churn,reader-stalls,certificates --cores "$t" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
        step "$t" durability $PY bench/durability_probe.py --cores "$t" ${DUR_ARGS[@]+"${DUR_ARGS[@]}"}
        step "$t" mem0 $PY bench/bench_integrations_mem0.py --cores "$t" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
        # 5. sparse and hybrid
        step "$t" sparse_hybrid $PY bench/bench_sparse_hybrid.py --cores "$t" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
        # 6. Rig
        step "$t" rig_competitors $PY bench/run_pinned.py --cores "$t" -- bench/rig-bench/target/release/bench_rig_competitors \
            --cores "$t" --npz bench/cache/arxiv768_100k.npz --cache-dir bench/cache/idx/rig \
            --qdrant-bin bench/cache/bin/qdrant --out "$OUT/t$t/rig_competitors.json" \
            ${RIG_ARGS[@]+"${RIG_ARGS[@]}"}
    fi
    # On demand, by name in ONLY.
    if [[ -n "${ONLY:-}" ]]; then
        if (( t > 1 || MAX == 1 )); then
            step "$t" batch $PY bench/bench_batch.py --cores "$t" arxiv768_100k arxiv768_1m dbpedia1536_100k
            step "$t" batch_store $PY bench/bench_batch.py --cores "$t" --store arxiv768_100k arxiv768_1m
            step "$t" pdx_head_to_head $PY bench/bench_pdx_head_to_head.py --cores "$t" --include-large
        fi
        step "$t" rig_sweep_1m $PY bench/run_pinned.py --cores "$t" -- target/release/examples/bench_rig_concurrent \
            --cores "$t" --store bench/cache/cloud/arxiv768_1m --sweep 1,8 --out "$OUT/t$t/rig_sweep_1m.json"
        step "$t" rig_sweep_100k $PY bench/run_pinned.py --cores "$t" -- target/release/examples/bench_rig_concurrent \
            --cores "$t" --store bench/cache/cloud/arxiv768_100k --sweep 1,8 --out "$OUT/t$t/rig_sweep_100k.json"
        step "$t" filtered $PY bench/run.py filtered --cores "$t" --callers "${CALLERS:-cores}" ${UF_FLAG[@]+"${UF_FLAG[@]}"}
        CB_THREADS=pool; (( t == 1 )) && CB_THREADS=inline
        step "$t" cluster_bench $PY bench/run_pinned.py --cores "$t" -- target/release/examples/cluster_bench \
            --src bench/cache/cloud/arxiv768_1m/store --queries bench/cache/cloud/arxiv768_1m/queries.f32 \
            --threads "$CB_THREADS" --out "$OUT/t$t/cluster_bench.json"
        if (( t == WIDEST )); then
            # shared documents (10% of rows in two tenants) fall outside every tenant run
            step "$t" cluster_bench_shared $PY bench/run_pinned.py --cores "$t" -- target/release/examples/cluster_bench \
                --src bench/cache/cloud/arxiv768_1m/store --queries bench/cache/cloud/arxiv768_1m/queries.f32 \
                --threads pool --shared 0.1 --out "$OUT/t$t/cluster_bench_shared.json"
            # open-loop tenant traffic: a clustered tenant is a block of slots, a scattered one random
            # slots; one fan-out rule (8192 candidates) on both sides
            step "$t" tenant_load $PY bench/run_pinned.py --cores "$t" -- target/release/examples/fanout_load \
                --queries bench/cache/cloud/arxiv768_1m/queries.f32 \
                --gen bench/cache/cloud/arxiv768_1m/store/gen_000001 \
                --cells "${TENANT_CELLS:-random:256,block:256,random:1024,block:1024,random:4096,block:4096,random:16384,block:16384}" \
                --min-docs "${TENANT_MIN_DOCS:-8192,8192}" --mix filtered,both
        fi
    fi
    # Edge shards are cached per segment count and no later pass opens this one's; at about 4 GB per
    # arxiv768_1m shard they would crowd the disk. The 1-segment shards stay for the 1T pass.
    if (( t > 1 )); then
        rm -rf bench/cache/idx/edge*_seg"$t" bench/cache/idx/edge*_seg"$t".json
    fi
    echo "== $(date -u +%T) t=$t done; disk $(df -h --output=avail / | tail -1 | tr -d ' ') free"
done
date -u > "$OUT/DONE"
