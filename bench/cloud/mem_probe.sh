#!/usr/bin/env bash
# Is the engine's ~50 GB/s on c4d the DRAM ceiling, or is the engine short of it?
#  - L3 / CCD layout of the visible CPUs (4 cores on one CCD share one GMI link, ~50-60 GB/s)
#  - sysbench with each thread on its own 2 GiB buffer (--memory-scope=local) vs the shared
#    buffer run_small.sh used (global: threads reading the same lines can hit each other's L3)
#  - perf stat on the 4-process roof with dTLB misses, with THP off (madvise) and on
#   args: OUT dir, MAX cores
set -u
cd "$(dirname "$0")/../.."
OUT=${1:-bench/cache/cloud/diag}; MAX=${2:-4}
PY=bench/.venv/bin/python
mkdir -p "$OUT"
{
    echo "== L3 per CPU"
    for c in /sys/devices/system/cpu/cpu[0-9]*; do
        echo "$(basename $c) L3 shared with $(cat $c/cache/index3/shared_cpu_list) size $(cat $c/cache/index3/size)"
    done
    echo "== sysbench, pinned to CPUs 0..t-1"
    for scope in global local; do
        for t in 1 2 4 8; do
            (( t <= MAX )) || continue
            echo -n "scope=$scope t=$t: "
            taskset -c "0-$((t-1))" sysbench memory --memory-block-size=2G --memory-total-size=$((t*32))G \
                --memory-scope=$scope --memory-oper=read --memory-access-mode=seq --threads="$t" run \
                | grep -o "([0-9.]* MiB/sec)"
        done
    done
    sudo sysctl -qw kernel.perf_event_paranoid=-1
    for thp in madvise always; do
        echo "== perf stat, roof t=$MAX, THP=$thp"
        echo $thp | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null
        perf stat -e task-clock,cycles,instructions,dTLB-load-misses,L1-dcache-load-misses -- \
            $PY bench/cloud/roof.py --processes "$MAX" --repeats 1 arxiv768_1m 2>&1 | grep -vE "^\s*$"
    done
    echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null
} 2>&1 | tee "$OUT/mem_probe.txt"
