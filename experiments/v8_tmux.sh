#!/usr/bin/env bash
# One terminal per finite queue. No wall-time cutoff, polling timer or automatic retry.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ "${1:-}" == --inside ]]; then
  shift
  tag=$1
  shift
  log="../log/$tag.out"
  receipt="../receipts/$tag.exit"
  exec >>"$log" 2>&1
  finish() {
    rc=$?
    printf '%s\n' "$rc" > "$receipt.part"
    mv "$receipt.part" "$receipt"
  }
  trap finish EXIT
  source experiments/v8_env.sh
  git rev-parse HEAD
  date -Is
  "$@"
  date -Is
  exit 0
fi
tag=${1:?tag}
shift
[[ "$tag" =~ ^[a-zA-Z0-9_]+$ ]]
test -z "$(git status --porcelain)"
test ! -e "../receipts/$tag.exit"
test ! -e "../log/$tag.out"
mkdir -p ../log ../receipts
tmux new-session -d -s "sg8-$tag" -c "$PWD" bash experiments/v8_tmux.sh --inside "$tag" "$@"
