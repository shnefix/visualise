#!/usr/bin/env bash
# Auto-commit and push the ml-explainer skill repo whenever it has changes.
# Run by the Stop hook in ../settings.json (after every Claude turn).
set -u
REPO="${AUTOSYNC_REPO:-$(dirname "$0")/../skills/ml-explainer}"
cd "$REPO" 2>/dev/null || exit 0
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || exit 0

if [ -n "$(git status --porcelain)" ]; then
  git add -A
  files=$(git diff --cached --name-only | head -5 | xargs -r -n1 basename | paste -sd, -)
  git commit -q -m "Auto-sync: ${files:-update} ($(date '+%Y-%m-%d %H:%M'))" || exit 0
fi

# Push anything not yet on the remote (also retries earlier failed pushes).
branch=$(git rev-parse --abbrev-ref HEAD)
if [ -n "$(git log --oneline "origin/$branch..HEAD" 2>/dev/null)" ] || ! git rev-parse -q --verify "origin/$branch" >/dev/null; then
  git push -q origin "$branch" 2>/dev/null \
    || { git pull -q --rebase origin "$branch" && git push -q origin "$branch"; }
fi
