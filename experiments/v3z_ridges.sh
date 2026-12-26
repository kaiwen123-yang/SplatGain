#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/ridge_$1.lock"
flock -n 8
run(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<17000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3z_ridges "$@"
}
case "$1" in
    tum)
        run tum
        ;;
    private)
        export -f run
        printf '%s\n' 1 2 3 | xargs -r -n1 -P 2 bash -ec 'run "$1"' _
        run private_collect
        ;;
    eth)
        for s in cables_3 camera_shake_1 planar_2 large_loop_1;do
            for mode in known sensor;do
                while [[ ! -s "results/eth/${s}_${mode}_quality.csv" ]];do
                    if [[ -e "$BASE/log/ethmap.exit" ]];then exit 3;fi
                    sleep 12
                done
                run eth "$s" "$mode"
            done
        done
        run eth_collect
        ;;
    *) exit 2;;
esac
