#!/usr/bin/env bash
# Laptop side of one unattended cloud run: create the VM, ship the repo bundle and the BEIR files,
# start `CMD`, wait until bench/cache/cloud/<DONE_REL> exists, copy
# bench/cache/cloud/<COPY_REL> to bench/cache/cloud/<LABEL>/, delete the VM, check no disk is left.
#   usage: drive.sh NAME MACHINE_TYPE IMAGE_FAMILY LABEL COPY_REL "CMD" [extra create flags...]
#   env: ZONE (default europe-west4-a), MAX_HOURS (default 14), DISK_GB (default 300), DISK_IOPS (default 6000),
#        DISK_THROUGHPUT (default 500 MB/s), PMU (default standard: core and L2 hardware counters for
#        `perf`; empty for a machine type without them), BUNDLE_REF (default: main's tip; a commit on main that the
#        VM checks out instead, so every machine of a fleet runs the same bench code)
set -u
NAME=$1 TYPE=$2 IMAGE=$3 LABEL=$4 COPY_REL=$5 CMD=$6; shift 6
ZONE=${ZONE:-europe-west4-a}
MAX_HOURS=${MAX_HOURS:-14}
DISK_GB=${DISK_GB:-300}
DISK_IOPS=${DISK_IOPS:-6000}
DISK_THROUGHPUT=${DISK_THROUGHPUT:-500}
PMU=${PMU-standard}
cd "$(dirname "$0")/../.."
CHECKOUT=""
if [[ -n ${BUNDLE_REF:-} ]]; then
    ref=$(git rev-parse --verify -q "$BUNDLE_REF^{commit}") && git merge-base --is-ancestor "$ref" main \
        || { echo "!! BUNDLE_REF=$BUNDLE_REF is not a commit on main"; exit 1; }
    CHECKOUT=" && git reset -q --hard $ref"
fi
TMP=$(mktemp -d)
CREATED=0
cleanup() {
    rm -rf "$TMP"
    if (( CREATED == 1 )); then
        echo "== $(date) $NAME: cleanup delete"
        gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || true
        gcloud compute disks list || true
    fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM
ssh_() { gcloud compute ssh "$NAME" --zone="$ZONE" --quiet --command="$1" -- -o ServerAliveInterval=30 -o ServerAliveCountMax=4 2>/dev/null; }
echo "== $(date) $NAME: create"
git bundle create -q "$TMP/ultrafine.bundle" main
tar czf "$TMP/beir.tgz" -C bench/cache scifact nfcorpus fiqa \
    scifact__BAAI__bge-small-en-v1.5.npz nfcorpus__BAAI__bge-small-en-v1.5.npz \
    fiqa__BAAI__bge-small-en-v1.5.npz scifact__splade.npz fiqa__splade.npz
gcloud compute instances create "$NAME" --zone="$ZONE" --machine-type="$TYPE" \
    --image-family="$IMAGE" --image-project=ubuntu-os-cloud --boot-disk-size="${DISK_GB}GB" \
    --boot-disk-type=hyperdisk-balanced \
    --boot-disk-provisioned-iops="$DISK_IOPS" \
    --boot-disk-provisioned-throughput="$DISK_THROUGHPUT" \
    --boot-disk-auto-delete ${PMU:+--performance-monitoring-unit=$PMU} \
    --max-run-duration="${MAX_HOURS}h" --instance-termination-action=STOP "$@" || exit 1
CREATED=1
copied=0
for i in $(seq 20); do
    if gcloud compute scp "$TMP/ultrafine.bundle" "$TMP/beir.tgz" "$NAME:~" --zone="$ZONE" --quiet >/dev/null 2>&1; then
        copied=1
        break
    fi
    sleep 15
done
if (( copied == 0 )); then
    echo "!! $NAME: scp failed after 20 attempts"
    exit 1
fi
boot_out=$(ssh_ "git clone -q ~/ultrafine.bundle ultrafine && cd ultrafine && git checkout -q -b main origin/main$CHECKOUT \
    && mkdir -p bench/cache && tar xzf ~/beir.tgz -C bench/cache && git log --oneline -1 \
    && (setsid nohup bash -c '$CMD' >/dev/null 2>&1 &) && echo started")
printf '%s\n' "$boot_out"
if [[ "$boot_out" != *started* ]]; then
    echo "!! $NAME: remote start failed"
    exit 1
fi
DONE_REL=$COPY_REL/DONE
DEADLINE=$(($(date +%s) + MAX_HOURS * 3600)) i=0
while (( $(date +%s) < DEADLINE )); do
    i=$((i + 1))
    # The VM watches for DONE and answers at once, or after 5 min; no answer is a lost connection.
    r=$(ssh_ "for _ in \$(seq 30); do test -f ultrafine/bench/cache/cloud/$DONE_REL && echo DONE && break; sleep 10; done; echo waited")
    [[ $r == *DONE* ]] && break
    [[ $r == *waited* ]] || sleep 60
    hb=$(ssh_ "grep '^== ' ultrafine/bench/cache/cloud/$COPY_REL/run.log 2>/dev/null | tail -1")
    echo "== $(date) $NAME poll $i: ${hb:-setup}"
    st=$(gcloud compute instances describe "$NAME" --zone="$ZONE" --format='value(status)' 2>/dev/null)
    if [[ $st == TERMINATED ]]; then  # max run duration hit: start it again just to copy
        echo "== $(date) $NAME stopped before DONE; restarting to copy"
        gcloud compute instances start "$NAME" --zone="$ZONE" --quiet && sleep 60
        break
    fi
done
echo "== $(date) $NAME: copy"
mkdir -p "bench/cache/cloud/$LABEL"
res_copied=0
for i in 1 2 3; do
    if ssh_ "cd ultrafine/bench/cache/cloud && tar czf ~/res.tgz $COPY_REL" \
        && gcloud compute scp "$NAME:~/res.tgz" "$TMP/res.tgz" --zone="$ZONE" --quiet >/dev/null 2>&1; then
        rm -rf "bench/cache/cloud/$LABEL/$COPY_REL"
        if tar xzf "$TMP/res.tgz" -C "bench/cache/cloud/$LABEL"; then
            echo copied
            res_copied=1
            break
        fi
    fi
    sleep 30
done
if (( res_copied == 0 )); then
    echo "!! $NAME: copy failed after 3 attempts"
    exit 1
fi
echo "== $(date) $NAME: delete"
gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet
CREATED=0
gcloud compute disks list
