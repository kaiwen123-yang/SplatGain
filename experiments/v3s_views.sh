#!/usr/bin/env bash
set -euo pipefail
: "${BASE:?}" "${DATA:?}" "${RENDER:?}"
cd "$BASE/repo"
for n in 1 2 3;do
    while [[ ! -f "$BASE/log/redo$n.exit" ]];do sleep 4;done
    [[ $(cat "$BASE/log/redo$n.exit") == 0 ]]
    python -Bu "$RENDER" experiments.v3s_corridor "$n"
done
python -Bu "$RENDER" experiments.v3s_corridor collect
