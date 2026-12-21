#!/usr/bin/env bash
# Shared by the independent tmux producers and the replay controller.
set -euo pipefail
: "${BASE:?}" "${DATA:?}" "${RENDER:?}"
test "$BASE/run" = "$DATA"
cd "$BASE/repo"
wait_ok(){
    local name
    for name in "$@";do
        while [[ ! -s "$BASE/log/$name.exit" ]]; do sleep 5;done
        [[ $(cat "$BASE/log/$name.exit") == 0 ]] || { echo "Failed prerequisite $name";return 1; }
    done
}
pool(){
    local tag=$1 num=$2 key rc=0 i
    local pids=()
    shift 2
    for ((i=0;i<num;i++)); do
        key=${tag}_$i
        (trap 'echo $? > "$BASE/log/$key.exit"' EXIT
         "$@" "$i" "$num") > "$BASE/log/$key.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}";do wait "$pid" || rc=1; done
    ((rc==0))
}
case "$1" in
    refs) python -Bu -m experiments.v3u_refs ;;
    ledger*) python -Bu -m experiments.v3t_ledger "${1#ledger}" ;;
    replay*) n=${1#replay};wait_ok "ledger$n";python -Bu -m experiments.v3u_revisit "$n" ;;
    revisit) wait_ok replay1 replay2 replay3;python -Bu -m experiments.v3u_revisit collect ;;
    direct*) python -Bu -m experiments.v3u_direct "${1#direct}" 2 ;;
    anchors) wait_ok direct0 direct1;python -Bu "$RENDER" experiments.v3u_anchor ;;
    analyscore) wait_ok analytic0 analytic1 analytic2;python -Bu "$RENDER" experiments.v3u_analytic ;;
    panels) wait_ok refs;python -Bu "$RENDER" experiments.v3u_film_check ;;
    forks) wait_ok refs;bash experiments/v3u_collect.sh ;;
    analytic*) wait_ok refs;python -Bu -m experiments.v3u_stream analytic "${1#analytic}" 3 ;;
    learn) wait_ok forks;bash experiments/v3u_fit.sh ;;
    ready) wait_ok forks;bash experiments/v3u_ready.sh ;;
    contrast) wait_ok learn;bash experiments/v3u_contrast.sh ;;
    repeat) wait_ok learn;bash experiments/v3u_repeat.sh ;;
    reuse) wait_ok learn;bash experiments/v3u_reuse.sh ;;
    cold) wait_ok forks;bash experiments/v3u_cold.sh ;;
    calibration) wait_ok learn cold_joint cold_pool;python -Bu -m experiments.v3u_calibration ;;
    maps)
        wait_ok learn anchors
        pool write "${NMAP:-17}" python -Bu -m experiments.v3u_stream map
        wait_ok analytic0 analytic1 analytic2
        python -B - <<'PY'
from experiments.v3u_stream import DATA,SCENES,JOBS
assert len(JOBS)==32
for a,k in JOBS:
    for s in SCENES:assert (DATA/f'maps/{s}/{a}_{k}/done.json').is_file()
print(len(JOBS)*len(SCENES),'completed')
PY
        ;;
    scores)
        wait_ok learn anchors
        pool score 3 python -Bu "$RENDER" experiments.v3u_eval
        wait_ok maps
        python -Bu -m experiments.v3u_report
        python -Bu -m experiments.v3u_thresholds
        ;;
    blocks) wait_ok board1 board2 board3;python -Bu -m experiments.v3u_survival blocks ;;
    trajectories) wait_ok maps;python -Bu -m experiments.v3u_survival streams ;;
    distance) wait_ok scores;python -Bu -m experiments.v3u_distance ;;
    regions)
        wait_ok scores
        for s in 1_desk 1_desk2 1_xyz 1_room 2_desk 2_xyz 3_long_office_household; do
            python -Bu -m experiments.v3u_regions "$s"
        done
        python -Bu -m experiments.v3u_regions collect
        python -Bu -m experiments.v3u_recovery
        ;;
    board*) n=${1#board};wait_ok learn "ledger$n";python -Bu -m experiments.v3u_board "$n" ;;
    held*) n=${1#held};wait_ok "board$n";python -Bu "$RENDER" experiments.v3u_corridor "$n" ;;
    views) wait_ok held1 held2 held3;python -Bu "$RENDER" experiments.v3u_corridor collect
           python -Bu -m experiments.v3u_bytes ;;
    diagnostics) wait_ok learn;python -Bu -m experiments.v3u_diagnostic ;;
    follow) wait_ok learn;bash experiments/v3u_follow.sh ;;
    table) wait_ok regions views diagnostics revisit;python -Bu -m experiments.v3u_table ;;
    film) wait_ok regions views;cd "$DATA";python -Bu "$RENDER" experiments.v3u_film ;;
    verify) wait_ok table film follow distance;cd "$BASE/repo";python -Bu -m experiments.v3u_verify ;;
    *) echo "Unknown stage";exit 1 ;;
esac
