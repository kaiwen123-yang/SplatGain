#!/usr/bin/env bash
# Each producer writes an exit receipt, not a wall-clock deadline.
set -euo pipefail
: "${BASE:?}" "${DATA:?}" "${RENDER:?}"
cd "$BASE/repo"
wait_ok(){
    for name in "$@";do
        while [[ ! -s "$BASE/log/$name.exit" ]];do sleep 4;done
        if [[ $(cat "$BASE/log/$name.exit") != 0 ]];then echo "Failed producer: $name";return 1;fi
    done
}
case "$1" in
    maps) wait_ok learn; bash experiments/v3t_write.sh ;;
    scores) wait_ok learn; bash experiments/v3t_score.sh ;;
    board*) n=${1#board}; wait_ok learn "ledger$n";python -Bu -m experiments.v3t_board "$n" ;;
    views) wait_ok learn; bash experiments/v3t_views.sh ;;
    analysis) wait_ok forks learn; python -Bu -m experiments.v3t_diagnostic ;;
    edges) wait_ok scores; bash experiments/v3t_edges.sh ;;
    movie) wait_ok edges views analysis; bash experiments/v3t_movie.sh ;;
    table) wait_ok edges analysis views loop replay; python -Bu -m experiments.v3t_bytes; python -Bu -m experiments.v3t_table ;;
    *) echo 'Unknown stage';exit 1 ;;
esac
