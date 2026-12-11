#!/usr/bin/env bash
# Create an isolated experiment tree from this template.
#
# A tree is a fresh git repo with exactly one commit, so the agent cannot see
# prior sessions through `git log --all` or an inherited learnings.md. That
# isolation is the point: each tree is an independent sample of what the
# method finds, not a continuation of the last run.
#
# The tree records which template made it, so results can be traced back:
#   TEMPLATE_COMMIT   full commit hash of this template
#   TEMPLATE_VERSION  `git describe --tags` of that commit: a release tag such
#                     as v0.2.0, or v0.2.0-3-gabc1234 if HEAD is past the tag
#
# Usage:
#   tools/new_tree.sh <target-dir> [--data DIR] [--session-file FILE]
#                     [--overlay DIR] [--allow-dirty]
#
#   --data DIR       dataset directory to link as the tree's data/
#                    (default: this template's data/). Point it somewhere
#                    outside any git repo: if data/ resolves inside one,
#                    `git -C data log` exposes that repo's whole history
#                    from inside the tree.
#   --session-file FILE
#                    becomes the tree's session.toml: the session's tag,
#                    datasets, limits and agent (see README.md). Needed for an
#                    unattended session; `study create` writes one per session.
#                    Without it the tree is for an interactive session on the
#                    reference dataset.
#   --overlay DIR    study-specific files to lay over the scaffold, at the same
#                    relative paths (a domain.md, a starting train.py, checks
#                    for the validator). Committed as a second commit, so the
#                    difference from the template is one `git show`.
#   --allow-dirty    create the tree even though tracked template files have
#                    uncommitted changes. The tree copies working-tree content,
#                    so it then no longer matches TEMPLATE_COMMIT;
#                    TEMPLATE_VERSION gets a -dirty suffix to say so.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
TEMPLATE_DIR="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

TARGET=""
DATA_DIR=""
SESSION_FILE=""
OVERLAY_DIR=""
ALLOW_DIRTY=0

# Print the header comment block, whatever length it happens to be. A fixed
# line range here goes stale silently the first time the header changes.
usage() {
    awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data)
            [[ $# -ge 2 ]] || { echo "--data needs a directory" >&2; exit 1; }
        DATA_DIR="$2"; shift 2 ;;
        --session-file)
            [[ $# -ge 2 ]] || { echo "--session-file needs a file" >&2; exit 1; }
        SESSION_FILE="$2"; shift 2 ;;
        --overlay)
            [[ $# -ge 2 ]] || { echo "--overlay needs a directory" >&2; exit 1; }
        OVERLAY_DIR="$2"; shift 2 ;;
        --allow-dirty)
        ALLOW_DIRTY=1; shift ;;
        -h|--help)
        usage; exit 0 ;;
        -*)
        echo "unknown flag: $1" >&2; exit 1 ;;
        *)
            if [[ -n "$TARGET" ]]; then
                echo "target dir given twice: $TARGET and $1" >&2
                exit 1
            fi
        TARGET="$1"; shift ;;
    esac
done

if [[ -z "$TARGET" ]]; then
    usage >&2
    exit 1
fi
if [[ -e "$TARGET" ]]; then
    echo "refusing to overwrite existing path: $TARGET" >&2
    exit 1
fi

# The tree copies the working-tree content of tracked files, so uncommitted
# edits would land in a tree that claims to come from HEAD. Refuse unless
# asked, and mark the version dirty when allowed.
if [[ -n "$(git -C "$TEMPLATE_DIR" status --porcelain --untracked-files=no)" ]]; then
    if [[ "$ALLOW_DIRTY" -eq 0 ]]; then
        echo "template has uncommitted changes to tracked files:" >&2
        git -C "$TEMPLATE_DIR" status --short --untracked-files=no >&2
        echo "commit them (and tag a release), or pass --allow-dirty." >&2
        exit 1
    fi
    echo "WARNING: template is dirty; the tree will not match TEMPLATE_COMMIT." >&2
fi

# On a release tag vX.Y.Z, the version in pyproject.toml and pixi.toml must
# read X.Y.Z too: both files are copied into the tree, and a stale number there
# would contradict TEMPLATE_VERSION. tools/release.sh keeps them in step.
if release_tag="$(git -C "$TEMPLATE_DIR" describe --tags --exact-match --match 'v[0-9]*' HEAD 2>/dev/null)"; then
    for f in pyproject.toml pixi.toml; do
        file_version="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$TEMPLATE_DIR/$f" | head -n 1)"
        if [[ "$file_version" != "${release_tag#v}" ]]; then
            echo "$f says version ${file_version:-<none>}, but HEAD is tagged ${release_tag}." >&2
            echo "Release with tools/release.sh so the files and the tag agree." >&2
            exit 1
        fi
    done
fi

# Session transcripts are committed into the tree through a git-LFS filter
# declared in .gitattributes. Without git-lfs on PATH that filter is inert and
# the transcripts land as ordinary blobs — recoverable, but it silently
# changes how the tree stores its own evidence. Fail here instead.
if ! git lfs version &>/dev/null; then
    echo "git-lfs is not installed, but .gitattributes routes session" >&2
    echo "transcripts through it. Install git-lfs and re-run." >&2
    exit 1
fi

if [[ -n "$DATA_DIR" ]]; then
    if [[ ! -d "$DATA_DIR" ]]; then
        echo "no such directory: $DATA_DIR" >&2
        exit 1
    fi
    DATA_DIR="$(cd -- "$DATA_DIR" && pwd)"
else
    DATA_DIR="$TEMPLATE_DIR/data"
fi

if [[ -n "$SESSION_FILE" && ! -f "$SESSION_FILE" ]]; then
    echo "no such file: $SESSION_FILE" >&2
    exit 1
fi
if [[ -n "$OVERLAY_DIR" ]]; then
    if [[ ! -d "$OVERLAY_DIR" ]]; then
        echo "no such directory: $OVERLAY_DIR" >&2
        exit 1
    fi
    OVERLAY_DIR="$(cd -- "$OVERLAY_DIR" && pwd)"
fi

mkdir -p "$TARGET"
TARGET="$(cd -- "$TARGET" && pwd)"

git -C "$TEMPLATE_DIR" ls-files -z \
| grep -zvE '^(tools/new_tree\.sh|README\.md|study/.*)$' \
| tar -C "$TEMPLATE_DIR" --null -T - -cf - \
| tar -C "$TARGET" -xf -

# A tree starts with no accumulated state: no prior findings, no prior
# results, no prior plans. Anything inherited here would contaminate the run.
: > "$TARGET/learnings.md"
rm -rf "$TARGET/results" "$TARGET/plans"
mkdir -p "$TARGET/results" "$TARGET/plans"
touch "$TARGET/results/.gitkeep" "$TARGET/plans/.gitkeep"

# Link the dataset in, so a checkout of any historical experiment commit
# resolves its data paths unchanged. Warn loudly if it lands inside a git
# repo — that would expose the repo's history via `git -C data log`.
rm -rf "$TARGET/data"
ln -s "$DATA_DIR" "$TARGET/data"
if data_repo="$(git -C "$(readlink -f "$TARGET/data")" rev-parse --show-toplevel 2>/dev/null)"; then
    echo "WARNING: data/ resolves inside a git repo (${data_repo})." >&2
    echo "         Prior experiment history is readable from inside the tree." >&2
    echo "         Pass --data with a directory outside any repo." >&2
fi

TEMPLATE_SHA="$(git -C "$TEMPLATE_DIR" rev-parse HEAD)"
# --always: falls back to the short hash if no tag is reachable (e.g. a clone
# without tags); --dirty: only reachable with --allow-dirty, see above.
TEMPLATE_VERSION="$(git -C "$TEMPLATE_DIR" describe --tags --always --dirty)"
printf '%s\n' "$TEMPLATE_SHA" > "$TARGET/TEMPLATE_COMMIT"
printf '%s\n' "$TEMPLATE_VERSION" > "$TARGET/TEMPLATE_VERSION"
if [[ -n "$SESSION_FILE" ]]; then
    cp "$SESSION_FILE" "$TARGET/session.toml"
fi
if ! git -C "$TEMPLATE_DIR" describe --tags --exact-match HEAD &>/dev/null; then
    echo "NOTE: template HEAD is not a tagged release (${TEMPLATE_VERSION})." >&2
    echo "      Tag it, or check out a tag, if this tree is for a study." >&2
fi
# -b main, not the git default: the protocol runs the whole session on `main`,
# and its instructions say so by name.
git -C "$TARGET" init -q -b main
# --local, not global: this writes only the tree's .git/config, so creating a
# tree never reconfigures the operator's machine.
git -C "$TARGET" lfs install --local &>/dev/null
git -C "$TARGET" add -A
git -C "$TARGET" commit -q -m "initial scaffold (from template ${TEMPLATE_VERSION} @${TEMPLATE_SHA:0:12})"

if [[ -n "$OVERLAY_DIR" ]]; then
    cp -R "$OVERLAY_DIR/." "$TARGET/"
    git -C "$TARGET" add -A
    if git -C "$TARGET" diff --cached --quiet; then
        echo "NOTE: overlay ${OVERLAY_DIR} changed nothing." >&2
    else
        git -C "$TARGET" commit -q -m "study overlay (from ${OVERLAY_DIR})"
    fi
fi

# Marks what the session was given. tools/run_session.py compares the fixed
# files against this when the session ends.
git -C "$TARGET" tag scaffold

echo "tree ready: $TARGET"
echo "  template  : ${TEMPLATE_DIR} @ ${TEMPLATE_SHA} (${TEMPLATE_VERSION})"
echo "  data      : ${DATA_DIR}"
[[ -n "$OVERLAY_DIR" ]] && echo "  overlay   : ${OVERLAY_DIR}"
echo
if [[ -n "$SESSION_FILE" ]]; then
    echo "  cd $TARGET && pixi run python tools/run_session.py    # unattended"
else
    echo "  cd $TARGET && claude"
fi
