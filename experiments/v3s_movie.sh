#!/usr/bin/env bash
set -euo pipefail
: "${BASE:?}" "${RENDER:?}" "${DATA:?}"
for n in 1 2 3; do
    while [[ ! -f "$BASE/boards/$n/limit_plain/scores/summary.csv" ]];do
        if [[ -s "$BASE/log/views.exit" ]];then exit 1;fi
        sleep 5
    done
done
cd "$DATA"
python -Bu "$RENDER" experiments.v3s_film
