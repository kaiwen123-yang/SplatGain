#!/usr/bin/env bash
set -euo pipefail
while [[ ! -s "$BASE/log/edges.exit" ]];do sleep 4;done
test "$(cat "$BASE/log/edges.exit")" = 0
cd "$DATA"
python -Bu "$RENDER" experiments.v3t_film
