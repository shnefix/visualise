#!/usr/bin/env bash
# Auto-commit and push this project after every Claude turn (Stop hook in ../settings.json).
# Syncs the ml-explainer skill submodule first, then the outer visualise repo
# (which also records the submodule's new commit).
set -u
ROOT="${AUTOSYNC_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"

sync_repo() {
  cd "$1" 2>/dev/null || return 0
  git rev-parse --is-inside-work-tree >/dev/null 2>&1 || return 0
  if [ -n "$(git status --porcelain)" ]; then
    git add -A
    local files
    files=$(git diff --cached --name-only | head -5 | xargs -r -n1 basename | paste -sd, -)
    git commit -q -m "Auto-sync: ${files:-update} ($(date '+%Y-%m-%d %H:%M'))" || return 0
  fi
  local branch
  branch=$(git rev-parse --abbrev-ref HEAD)
  [ "$branch" = HEAD ] && return 0   # detached HEAD: nothing safe to push
  if ! git rev-parse -q --verify "origin/$branch" >/dev/null \
     || [ -n "$(git log --oneline "origin/$branch..HEAD" 2>/dev/null)" ]; then
    git push -q origin "$branch" 2>/dev/null \
      || { git pull -q --rebase origin "$branch" && git push -q origin "$branch"; }
  fi
}

sync_repo "$ROOT/.claude/skills/ml-explainer"
sync_repo "$ROOT"
