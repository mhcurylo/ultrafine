# Sourced by the scripts that run `perf`. A benchmark process also loads a store and computes
# reference answers; `"${PERF_WINDOW[@]}"` starts `perf` with its events off, and a program given
# `--perf-ctl "$PERF_CTL"` turns them on around the work it times.
PERF_FIFOS=$(mktemp -d)
mkfifo "$PERF_FIFOS/ctl" "$PERF_FIFOS/ack"
PERF_CTL=$PERF_FIFOS/ctl,$PERF_FIFOS/ack
PERF_WINDOW=(-D -1 --control "fifo:$PERF_CTL")

# Fails unless this machine counts cycles and instructions: without them `perf stat` prints
# `<not supported>` and still exits 0.
perf_ready() {
    sudo sysctl -qw kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0
    local out
    if ! out=$(perf stat -x, -e cycles,instructions true 2>&1) || [[ $out == *"<not"* ]]; then
        echo "!! no hardware counters; create the VM with --performance-monitoring-unit=standard:"
        echo "$out"
        return 1
    fi
}
