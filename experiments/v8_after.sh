#!/usr/bin/env bash
# Start from an existing tmux chain. Require a real, successful predecessor receipt.
set -euo pipefail
cd "$(dirname "$0")/.."
tag=${1:?predecessor tag}
shift
[[ "$tag" =~ ^[a-zA-Z0-9_]+$ ]]
status="../receipts/$tag.exit"
while [[ ! -s "$status" ]]; do
  if ! tmux has-session -t "=sg8-$tag" 2>/dev/null && [[ ! -s "$status" ]]; then
    printf 'Missing predecessor receipt for %s\n' "$tag" >&2
    exit 1
  fi
  sleep 5
done
test "$(cat "$status")" = 0
exec "$@"
