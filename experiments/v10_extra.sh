#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ "$1" =~ ^v10_[a-z0-9_]+$ ]]
case "$2" in
  Pose) module=experiments.v10_pose ;;
  CD) module=experiments.v10_consequence ;;
  *) exit 2 ;;
esac
export SG_BATCH=$1
if [[ "${3:-}" == inside ]]; then
  set -C
  exec >"../$1/logs/$2.log" 2>&1
  source experiments/v8_env.sh
  exec python -B -m "$module"
fi
test -z "$(git status --porcelain)"
test -f "../$1/revision.json"
test ! -e "../$1/logs/$2.log"
test ! -e "../$1/status/$2.json"
test ! -e "../$1/$2"
tmux new-session -d -s "${1}_$2" -c "$PWD" bash experiments/v10_extra.sh "$1" "$2" inside
