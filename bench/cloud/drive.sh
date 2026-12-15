#!/usr/bin/env bash
# Laptop side of one unattended cloud run: create the VM, ship the repo bundle and the BEIR files,
# start `CMD`, poll every 5 min until bench/cache/cloud/<DONE_REL> exists, copy
# bench/cache/cloud/<COPY_REL> to bench/cache/cloud/<LABEL>/, delete the VM, check no disk is left.
#   usage: drive.sh NAME MACHINE_TYPE IMAGE_FAMILY LABEL COPY_REL "CMD" [extra create flags...]
#   env: ZONE (default europe-west4-a), MAX_HOURS (default 14)
set -u
NAME=$1 TYPE=$2 IMAGE=$3 LABEL=$4 COPY_REL=$5 CMD=$6; shift 6
ZONE=${ZONE:-europe-west4-a}
MAX_HOURS=${MAX_HOURS:-14}
cd "$(dirname "$0")/../.."
TMP=$(mktemp -d)
ssh_() { gcloud compute ssh "$NAME" --zone="$ZONE" --quiet --command="$1" 2>/dev/null; }
echo "== $(date) $NAME: create"
git bundle create -q "$TMP/ultrafine.bundle" main
tar czf "$TMP/beir.tgz" -C bench/cache scifact nfcorpus fiqa \
    scifact__BAAI__bge-small-en-v1.5.npz nfcorpus__BAAI__bge-small-en-v1.5.npz \
    fiqa__BAAI__bge-small-en-v1.5.npz scifact__splade.npz fiqa__splade.npz
gcloud compute instances create "$NAME" --zone="$ZONE" --machine-type="$TYPE" \
    --image-family="$IMAGE" --image-project=ubuntu-os-cloud --boot-disk-size=200GB \
    --boot-disk-type=hyperdisk-balanced --boot-disk-auto-delete \
    --max-run-duration="${MAX_HOURS}h" --instance-termination-action=STOP "$@" || exit 1
for i in $(seq 20); do
    gcloud compute scp "$TMP/ultrafine.bundle" "$TMP/beir.tgz" "$NAME:~" --zone="$ZONE" --quiet >/dev/null 2>&1 && break
    sleep 15
done
ssh_ "git clone -q ~/ultrafine.bundle ultrafine && cd ultrafine && git checkout -q -b main origin/main \
    && mkdir -p bench/cache && tar xzf ~/beir.tgz -C bench/cache && git log --oneline -1 \
    && (setsid nohup bash -c '$CMD' >/dev/null 2>&1 &) && echo started"
DONE_REL=$COPY_REL/DONE
for i in $(seq $((MAX_HOURS * 12))); do
    sleep 300
    r=$(ssh_ "test -f ultrafine/bench/cache/cloud/$DONE_REL && echo DONE")
    [[ $r == *DONE* ]] && break
    st=$(gcloud compute instances describe "$NAME" --zone="$ZONE" --format='value(status)' 2>/dev/null)
    if [[ $st == TERMINATED ]]; then  # max run duration hit: start it again just to copy
        echo "== $(date) $NAME stopped before DONE; restarting to copy"
        gcloud compute instances start "$NAME" --zone="$ZONE" --quiet && sleep 60
        break
    fi
done
echo "== $(date) $NAME: copy"
mkdir -p "bench/cache/cloud/$LABEL"
for i in 1 2 3; do
    ssh_ "cd ultrafine/bench/cache/cloud && tar czf ~/res.tgz $COPY_REL" \
        && gcloud compute scp "$NAME:~/res.tgz" "$TMP/res.tgz" --zone="$ZONE" --quiet >/dev/null 2>&1 \
        && tar xzf "$TMP/res.tgz" -C "bench/cache/cloud/$LABEL" && echo copied && break
    sleep 30
done
echo "== $(date) $NAME: delete"
gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet
gcloud compute disks list
rm -rf "$TMP"
