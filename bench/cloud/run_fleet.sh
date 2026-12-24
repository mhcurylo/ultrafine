#!/usr/bin/env bash
# Sequential cloud benchmark fleet: one VM at a time in ZONE via bench/cloud/drive.sh.
# Each VM builds/fetches, runs Stage 4 (on the shipped tree, or on a release with UF_VERSION), copies results back, deletes
# the VM and verifies no orphan disks remain, and archives the run via bench/runs.py archive.
#   usage: bench/cloud/run_fleet.sh
#   env: UF_VERSION (default empty: ultrafine and rig-ultrafine are built from the shipped tree;
#        a release needs a BUNDLE_REF whose bench code uses that release's API), MACHINES (default "arm amd intel"), ZONE (default europe-west4-a),
#        MAX_HOURS (default 14), DISK_IOPS (default 6000), DISK_THROUGHPUT (default 500),
#        ULTRA_ONLY=1 (ultrafine rows plus the FAISS Flat canary; setup skips the competitors),
#        TAG (default v<UF_VERSION without dots>, or tree-<commit>), STAGE4_ENV (extra env prefix for run_stage4.sh)
#        PREFIX (default ultrafine: start of every VM name),
#        BUNDLE_REF (passed to drive.sh: the bench commit every VM checks out; default main's tip)
set -u
cd "$(dirname "$0")/../.."

UF_VERSION=${UF_VERSION-}
MACHINES=${MACHINES:-"arm amd intel"}
ZONE=${ZONE:-europe-west4-a}
PREFIX=${PREFIX:-ultrafine}
MAX_HOURS=${MAX_HOURS:-14}
DISK_IOPS=${DISK_IOPS:-6000}
DISK_THROUGHPUT=${DISK_THROUGHPUT:-500}
if [[ -n $UF_VERSION ]]; then
    TAG=${TAG:-v${UF_VERSION//./}}
else
    TAG=${TAG:-tree-$(git rev-parse --short "${BUNDLE_REF:-main}")} || exit 1
fi

export ZONE MAX_HOURS DISK_IOPS DISK_THROUGHPUT
CMD="${STAGE4_ENV:+$STAGE4_ENV }${ULTRA_ONLY:+ULTRA_ONLY=1 }UF_PYPI_VERSION=$UF_VERSION UF_CRATES_VERSION=$UF_VERSION bench/cloud/run_stage4.sh"
FAILED=""

for m in $MACHINES; do
    EXTRA=()
    case "$m" in
        arm)
            NAME=$PREFIX-arm-8
            TYPE=c4a-standard-8
            IMAGE=ubuntu-2404-lts-arm64
            LABEL=${TAG}-arm-8
            ARCH=arm64-c4a
            ;;
        amd)
            NAME=$PREFIX-amd-4
            TYPE=c4d-standard-8
            IMAGE=ubuntu-2404-lts-amd64
            LABEL=${TAG}-amd-4
            ARCH=x86-c4d
            EXTRA=(--threads-per-core=1)
            ;;
        intel)
            NAME=$PREFIX-intel-4
            TYPE=c4-standard-8
            IMAGE=ubuntu-2404-lts-amd64
            LABEL=${TAG}-intel-4
            ARCH=x86-c4
            EXTRA=(--threads-per-core=1)
            ;;
        *)
            echo "!! unknown machine key '$m' (expected arm, amd, or intel)"
            FAILED="${FAILED:+$FAILED }$m"
            continue
            ;;
    esac

    mkdir -p "bench/cache/cloud/$LABEL"
    echo "== $(date) fleet: starting $m ($TYPE / $ARCH -> $LABEL)"
    bench/cloud/drive.sh "$NAME" "$TYPE" "$IMAGE" "$LABEL" stage4 "$CMD" ${EXTRA[@]+"${EXTRA[@]}"} \
        2>&1 | tee "bench/cache/cloud/$LABEL/driver.log"
    rc=${PIPESTATUS[0]}

    if (( rc == 0 )) && [[ -f "bench/cache/cloud/$LABEL/stage4/machine.txt" ]]; then
        dst=$(python3 bench/runs.py archive "bench/cache/cloud/$LABEL/stage4" "$ARCH")
        cp "bench/cache/cloud/$LABEL/driver.log" "$dst/driver.log"
        echo "== $(date) fleet: archived $m -> $dst"
    else
        echo "!! $(date) fleet: FAILED $m (rc=$rc)"
        FAILED="${FAILED:+$FAILED }$m"
        if [[ -f "bench/cache/cloud/$LABEL/stage4/machine.txt" ]]; then
            dst=$(python3 bench/runs.py archive "bench/cache/cloud/$LABEL/stage4" "$ARCH") || true
            [[ -n ${dst:-} && -d ${dst:-} ]] && cp "bench/cache/cloud/$LABEL/driver.log" "$dst/driver.log" || true
            echo "== $(date) fleet: archived partial $m -> ${dst:-none}"
        fi
    fi
done

if [[ -n "$FAILED" ]]; then
    echo "== $(date) fleet finished with failures: $FAILED"
    exit 1
fi
echo "== $(date) fleet finished cleanly for: $MACHINES"
