#!/usr/bin/env bash
# Cut a template release: set the version in pyproject.toml and pixi.toml,
# commit, and tag the commit vX.Y.Z. Nothing is pushed.
#
# The git tag is what trees record (TEMPLATE_VERSION); the two files are kept
# in step so a tree's copies of them do not contradict it. new_tree.sh refuses
# to scaffold from a release tag whose files disagree.
#
# Usage:
#   tools/release.sh X.Y.Z
#
# Then push both:
#   git push origin main vX.Y.Z

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

usage() {
    awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
}

if [[ $# -ne 1 || "$1" == -h || "$1" == --help ]]; then
    usage >&2
    exit 1
fi
VERSION="$1"
TAG="v${VERSION}"

if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "version must be X.Y.Z, got: $VERSION" >&2
    exit 1
fi
if git -C "$REPO" rev-parse --verify --quiet "refs/tags/$TAG" >/dev/null; then
    echo "tag $TAG already exists" >&2
    exit 1
fi
if [[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]; then
    echo "uncommitted changes to tracked files; commit or stash them first" >&2
    exit 1
fi

for f in pyproject.toml pixi.toml; do
    if [[ "$(grep -c '^version = "' "$REPO/$f")" -ne 1 ]]; then
        echo "$f: expected exactly one top-level 'version = \"...\"' line" >&2
        exit 1
    fi
    sed -i.bak "s/^version = \".*\"$/version = \"${VERSION}\"/" "$REPO/$f"
    rm -f "$REPO/$f.bak"
done

git -C "$REPO" add pyproject.toml pixi.toml
git -C "$REPO" commit -q -m "release ${TAG}"
git -C "$REPO" tag -a "$TAG" -m "$TAG"

echo "released $TAG at $(git -C "$REPO" rev-parse --short HEAD)"
echo "push with: git push origin $(git -C "$REPO" branch --show-current) $TAG"
