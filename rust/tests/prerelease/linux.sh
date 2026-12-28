#!/usr/bin/env bash
# Fault devices of the prerelease tests, on Debian or Ubuntu.
#
#   linux.sh packages       install what the others need
#   linux.sh lazyfs <dir>   build LazyFS and mount it at <dir>/mnt
#   linux.sh flakey <dir>   make an ext4 on dm-flakey over a file and mount it at <dir>/mnt
#   linux.sh errors <dir>   writes to the flakey device fail
#   linux.sh ok <dir>       and work again
#   linux.sh cut <dir>      lose power: drop every write from here on, unmount, mount again
#   linux.sh down <dir>     unmount and remove either device
#
# Then PRERELEASE_LAZYFS=<dir> PRERELEASE_FLAKEY=<dir> cargo xtask verify --prerelease.
set -euo pipefail

LAZYFS_REV=045a0b3a1126725e693934e29d3ba15e08cc39ec # 0.3.1
command=$1
dir=${2:-}
root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo -n "$@"; fi; }

name=ultrafine-flakey
# Loads table "<up> <down> <features>". Without --nolockfs the suspend would freeze the file
# system, which writes out what the power loss is to lose.
table() {
    local dev size
    dev=$(cat "$dir/loop")
    size=$(root blockdev --getsz "$dev")
    root dmsetup suspend --nolockfs $name
    root dmsetup load $name --table "0 $size flakey $dev 0 $1"
    root dmsetup resume $name
}

case $command in
packages)
    root apt-get update
    root env DEBIAN_FRONTEND=noninteractive apt-get install -y \
        g++ cmake make git fuse3 libfuse3-dev dmsetup e2fsprogs kmod strace
    grep -qx user_allow_other /etc/fuse.conf || echo user_allow_other | root tee -a /etc/fuse.conf
    root modprobe dm-flakey 2>/dev/null || {
        root apt-get install -y "linux-modules-extra-$(uname -r)" || true
        root modprobe dm-flakey || echo "no dm-flakey in this kernel" >&2
    }
    ;;
lazyfs)
    mkdir -p "$dir"/{mnt,root}
    dir=$(cd "$dir" && pwd)
    if [ ! -x "$dir/src/lazyfs/build/lazyfs" ]; then
        git init -q "$dir/src"
        git -C "$dir/src" fetch -q --depth 1 https://github.com/dsrhaslab/lazyfs "$LAZYFS_REV"
        git -C "$dir/src" checkout -q "$LAZYFS_REV"
        (cd "$dir/src/libs/libpcache" && ./build.sh)
        (cd "$dir/src/lazyfs" && ./build.sh)
    fi
    cat > "$dir/config.toml" <<TOML
[faults]
fifo_path="$dir/faults.fifo"
fifo_path_completed="$dir/done.fifo"
[cache]
apply_eviction=false
[cache.simple]
custom_size="1GB"
blocks_per_page=1
[filesystem]
log_all_operations=false
logfile="$dir/lazyfs.log"
TOML
    rm -f "$dir"/{faults,done}.fifo
    "$dir/src/lazyfs/build/lazyfs" "$dir/mnt" --config-path "$dir/config.toml" \
        -o allow_other -o modules=subdir -o subdir="$dir/root" > "$dir/lazyfs.out" 2>&1 &
    for _ in $(seq 50); do
        mountpoint -q "$dir/mnt" && exit
        sleep 0.2
    done
    cat "$dir/lazyfs.out" >&2
    exit 1
    ;;
flakey)
    mkdir -p "$dir/mnt"
    truncate -s 2G "$dir/disk.img"
    root losetup --find --show "$dir/disk.img" > "$dir/loop"
    dev=$(cat "$dir/loop")
    root dmsetup create $name --table "0 $(root blockdev --getsz "$dev") flakey $dev 0 180 0"
    root mkfs.ext4 -q /dev/mapper/$name
    root mount /dev/mapper/$name "$dir/mnt"
    root chown "$(id -u):$(id -g)" "$dir/mnt"
    ;;
errors) table "0 180 1 error_writes" ;;
ok) table "180 0" ;;
cut)
    table "0 180 1 drop_writes"
    root umount "$dir/mnt"
    table "180 0"
    root mount /dev/mapper/$name "$dir/mnt"
    ;;
down)
    if [ -e "$dir/loop" ]; then
        root umount "$dir/mnt"
        root dmsetup remove $name
        root losetup -d "$(cat "$dir/loop")"
        rm "$dir/loop" "$dir/disk.img"
    else
        fusermount3 -u "$dir/mnt"
    fi
    ;;
*)
    sed -n '2,12s/^# \{0,1\}//p' "$0" >&2
    exit 2
    ;;
esac
