#!/usr/bin/env bash
# Copy a finished Stage 4 run into bench/runs/<date>-<arch>-<bench hash>-<commit>/.
#   bench/archive_run.sh <run dir> <arch>    e.g. bench/archive_run.sh bench/cache/cloud/arm-8/stage4 arm64-c4a
# <commit>: the commit the run measured (last line of machine.txt). <bench hash>: 8 hex of the git
# tree of the harness at that commit (bench/*.py, bench/cloud/, bench/pyproject.toml, bench/uv.lock);
# runs with equal bench hashes ran the same harness and pinned competitor versions.
# <date>: UTC date of machine.txt (written when the run starts).
set -euo pipefail
cd "$(dirname "$0")/.."
src=$1 arch=$2
commit=$(grep -E '^[0-9a-f]{40,64}$' "$src/machine.txt" | tail -1)
hash=$(git ls-tree -r "$commit" -- 'bench/*.py' bench/cloud bench/pyproject.toml bench/uv.lock \
    | git hash-object --stdin | cut -c1-8)
date=$(date -u -r "$src/machine.txt" +%F)
dst="bench/runs/$date-$arch-$hash-${commit:0:10}"
mkdir -p "$dst"
cp -R "$src"/. "$dst/"
if [[ ! -f "$dst/versions.txt" ]]; then  # runs before versions.txt: the lock and the server versions
    { echo "# reconstructed from bench/uv.lock at $commit and run.log"
      grep -E '^(qdrant [0-9]|postgres \(PostgreSQL\))' "$src/run.log" | sort -u || true
      git show "$commit:bench/uv.lock" | awk '/^name = /{n=$3} /^version = /{if(n){print n"=="$3; n=""}}' | tr -d '"'
    } > "$dst/versions.txt"
fi
echo "$dst"
