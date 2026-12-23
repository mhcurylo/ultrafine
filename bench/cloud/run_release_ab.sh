#!/usr/bin/env bash
# The checked-out tree against a release on one VM, ultrafine rows only. Three builds: `wheel` (OLD
# from PyPI), `old` (tag commit OLD_REF built here) and `new` (this tree built here); old against
# new is the code, wheel against old the build. Every round runs each step once per build, back to
# back, in an order that rotates by round; each run is a fresh process with a fresh store.
# Results: bench/cache/cloud/release_ab/r<R>/<build>/t<T>/; release_ab/DONE marks the end.
#   laptop: bench/cloud/drive.sh NAME TYPE IMAGE LABEL release_ab bench/cloud/run_release_ab.sh
#   env: OLD (default 0.4.0), OLD_REF (default the v0.4.0 commit), ROUNDS (default 4),
#        MAX (default nproc), SKIP_SETUP=1 (keeps the builds of an earlier call)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD OUT=$PWD/bench/cache/cloud/release_ab
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
OLD=${OLD:-0.4.0} OLD_REF=${OLD_REF:-8e9b1c5083aa6c806f2e561ef6499c1ea018fdcf08ac7278212e23e6ac4a33cf}
ROUNDS=${ROUNDS:-4} MAX=${MAX:-$(nproc)}
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
finish() { date -u > "$OUT/DONE"; }
trap finish EXIT
venv() {  # venv DIR: the bench environment without the competitors that need a compiler
    (cd bench && UV_PROJECT_ENVIRONMENT=$1 uv sync --frozen --python 3.12 \
        --no-install-package pdxearch --no-install-package hnswlib)
}
builds() {
    ULTRA_ONLY=1 STANDARD_ONLY=1 FANOUT_ONLY=1 bench/cloud/setup.sh || return 1
    venv "$ROOT/bench/.venv-wheel" && venv "$ROOT/bench/.venv-old" || return 1
    uv pip install --python bench/.venv-wheel/bin/python --only-binary=:all: "ultrafine-vec==$OLD" || return 1
    # `maturin develop` leaves the extension in its source tree, so OLD_REF needs a tree of its own.
    git worktree add -f --detach bench/cache/old-src "$OLD_REF" || return 1
    VIRTUAL_ENV=$ROOT/bench/.venv-old bench/.venv-old/bin/maturin develop --uv --release \
        --manifest-path bench/cache/old-src/python/Cargo.toml
}
if [[ -z "${SKIP_SETUP:-}" ]]; then builds || { echo "!! setup failed"; exit 1; }; fi
py() { case $1 in new) echo bench/.venv/bin/python ;; *) echo "bench/.venv-$1/bin/python" ;; esac; }
{ lscpu; uname -a; git rev-parse HEAD; echo "$OLD_REF"
  for b in wheel old new; do echo "$b: $($(py $b) -c 'import ultrafine_vec; print(ultrafine_vec.__file__)')"; done; } | tee "$OUT/machine.txt"

R=0
step() {  # step T NAME args...: once per build
    local t=$1 name=$2 b d; shift 2
    for b in ${ORDER[R % 3]}; do
        d="$OUT/r$R/$b/t$t"; mkdir -p "$d"
        echo "== $(date -u +%T) r=$R t=$t $name $b"
        BENCH_OUT_DIR=$d timeout 20m "$(py "$b")" "$@" > "$d/$name.log" 2>&1 || echo "!! FAILED ($?) r=$R t=$t $name $b"
    done
}
ORDER=("wheel old new" "new wheel old" "old new wheel")
UF=--only-ultrafine SMALL=arxiv_100k_768d,dbpedia_100k_1536d
for ((R = 0; R < ROUNDS; R++)); do
    for t in "$MAX" 1; do
        step "$t" pareto bench/run.py pareto --cores "$t" $UF --suites $SMALL
        step "$t" filter_cliff bench/run.py systems --only filter-cliff --cores "$t" $UF
        step "$t" batch bench/run.py batch --cores "$t" --callers cores $UF arxiv768_1m
    done
    step "$MAX" sparse_hybrid bench/bench_sparse_hybrid.py --cores "$MAX" $UF
    step "$MAX" tenants bench/run.py tenants --cores "$MAX" --callers cores $UF --targets 4096,65536
done
