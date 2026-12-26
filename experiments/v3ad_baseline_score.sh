#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/extended-read.lock"
flock -n 8
worker(){
    local s=$1 final=full
    if [[ "$s" = plant_3 ]];then final=shorter;fi
    while [[ ! -s "$BASE/gopanel/$final/external/$s/attempt.csv" ]];do
        if [[ -z "${PANEL_SESSION:-}" ]] || ! tmux has-session -t "=$PANEL_SESSION" 2>/dev/null;then
            [[ -s "$BASE/gopanel/$final/external/$s/attempt.csv" ]] && break
            echo "Missing final external attempt for $s" >&2
            return 3
        fi
        sleep 12
    done
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<20000 ));do sleep 10;done
    python -Bu "$RENDER" experiments.v3ad_baseline_score "$s" >> "$BASE/log/strong_$s.log" 2>&1
}
export -f worker
printf '%s\n' plant_3 1_desk2 1_desk 1_xyz 1_room|xargs -r -n1 -P 2 bash -euc 'worker "$1"' _
python -Bu "$RENDER" experiments.v3ad_baseline_score collect
