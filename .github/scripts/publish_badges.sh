#!/usr/bin/env bash
# Force-push DIR's *.json as the single commit of the `badges` branch, unless SHA is no longer the
# tip of main (a newer push owns the badges then).
#   usage: publish_badges.sh DIR
#   env: GH_TOKEN (contents: write), GITHUB_REPOSITORY, SHA
set -euo pipefail
DIR=$1
REMOTE="https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
TIP=$(git ls-remote "$REMOTE" refs/heads/main | cut -f1)
if [[ "$TIP" != "$SHA" ]]; then
    echo "main is at ${TIP:-?}, this run is ${SHA}: not publishing badges"
    exit 0
fi
# The new repo must use the remote's object format (this repository is SHA-256).
FORMAT=$(git rev-parse --show-object-format)
WORK=$(mktemp -d)
cp "$DIR"/*.json "$WORK"/
cd "$WORK"
git init -q -b badges --object-format="$FORMAT"
git add ./*.json
git -c user.name='github-actions[bot]' \
    -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
    commit -q -m "coverage badges for ${SHA}"
git push -q -f "$REMOTE" badges:badges
echo "published badges for ${SHA}"
