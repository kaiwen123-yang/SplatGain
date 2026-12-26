#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/second-eth-run.lock"
flock -n 8
: "${GOENV:?Set the path of the validated independent mapper}"
: "${RENDER:?The local renderer bootstrap is required}"
test -x "$BASE/native/sgmap"
test -s results/v3aa/models.csv
test -s results/v3ab/parity_passA.csv
lanes=${ADDITIONAL_JOBS:-3}
[[ "$lanes" =~ ^[1-5]$ ]]
next_scene(){
    local s=$1 mode log="$BASE/log/transfer_$1.log"
    while [[ ! -s "results/eth/additional/${s}_input.csv" ]];do
        if [[ -z "${INPUT_SESSION:-}" ]] || ! tmux has-session -t "=$INPUT_SESSION" 2>/dev/null;then
            [[ -s "results/eth/additional/${s}_input.csv" ]] && break
            echo "No receipt for $s" >&2
            return 3
        fi
        sleep 10
    done
    python -Bu -m experiments.eth_next "$s" poses >> "$log" 2>&1
    for mode in known sensor;do
        while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<25000 ));do sleep 10;done
        python -Bu -m experiments.eth_next "$s" "$mode" >> "$log" 2>&1
        python -Bu "$RENDER" experiments.eth_next_maps "$s" "$mode" >> "$log" 2>&1
    done
}
export -f next_scene
printf '%s\n' plant_3 einstein_1 mannequin_7 kidnap_1 desk_changing_1 | \
    xargs -r -n1 -P "$lanes" bash -euc 'next_scene "$1"' _
python -Bu "$RENDER" experiments.eth_next_maps collect
