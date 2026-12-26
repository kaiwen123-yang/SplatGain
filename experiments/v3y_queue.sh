#!/usr/bin/env bash
# A one-shot foreground process suitable for tmux. No timers, cron, pushes or cleanup.
set -euo pipefail
umask 077
: "${BASE:?source the environment first}" "${DATA:?}" "${RENDER:?}"
cd "$BASE/repo"
test "$PWD" = "$BASE/repo"
test "$DATA" = "$BASE/run"
test -s "$RENDER"
scope=${1:-check}
case "$scope" in check|develop|feedback|field|timing|controlled|all) ;; *) exit 2;;esac
mkdir -p "$BASE/log" results/v3w results/v3x results/v3y results/v3z
exec 6>"$BASE/log/research-replay.lock"
flock -n 6
for scene in 1_desk 1_desk2 1_xyz 1_room 2_desk 2_xyz 3_long_office_household;do
    for domain in run smooth;do
        p="$BASE/$domain"
        test -s "$p/data/rgbd_dataset_freiburg$scene/rgb.txt"
        test -s "$p/data/rgbd_dataset_freiburg$scene/depth.txt"
        test -s "$p/tracks/$scene.csv"
        test -s "$p/external/$scene/verified.csv"
    done
done
if [[ "$scope" == "check" ]];then
    python -B - <<'PY'
from experiments.v3w_data import DOMAIN,SCENES,read,digest
from experiments.v3y_learn import code
from experiments.v3z_protocol import CASES
for key in ("original","smooth"):
    folder = DOMAIN[key]
    for name in SCENES:
        r, = read(folder/f"external/{name}/verified.csv")
        assert digest(folder/f"tracks/{name}.csv")==r["track"]
print("Input roots and 14 track digests checked",code(),len(CASES))
PY
    exit 0
fi
stage(){
    local key=$1
    shift
    local marker="$BASE/log/replay_$key"
    printf '%s start %s\n' "$(date -Is)" "$key"
    printf 'running\n' > "$marker.status.tmp"
    mv "$marker.status.tmp" "$marker.status"
    local rc=0
    "$@" >> "$marker.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$marker.status.tmp"
    mv "$marker.status.tmp" "$marker.status"
    printf '%s exit %s %s\n' "$(date -Is)" "$key" "$rc"
    return "$rc"
}
guard(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)<${FREE_MIB:-22000} ));do sleep 12;done
}
if [[ "$scope" = develop || "$scope" = all ]];then
    guard
    stage geometry bash experiments/v3w_analytic.sh smooth
    stage coverage bash experiments/v3w_optics.sh
    stage photograph bash experiments/v3x_color.sh
    stage compact bash experiments/v3x_export.sh
    guard
    stage learn_w bash experiments/v3w_fit.sh
    stage exposure_matched bash experiments/v3x_compare.sh
fi
if [[ "$scope" = feedback || "$scope" = all || "$scope" = develop ]];then
    guard
    stage learn_y bash experiments/v3y_fit.sh
    stage feedback bash experiments/v3y_eval.sh
    stage reopen python -Bu "$RENDER" experiments.v3y_view_check
fi
if [[ "$scope" = controlled || "$scope" = all || "$scope" = develop ]];then
    guard
    stage controlled bash experiments/v3z_factorial.sh
fi
if [[ "$scope" = field || "$scope" = all ]];then
    guard
    for n in 1 2 3;do
        test -s "$COR/paths/$n/queries.npy"
        test -s "$BASE/fields/$n/limit_full/field.npz"
        test -s "$BASE/fields/$n/full/field.npz"
    done
    stage private bash experiments/v3x_corridor.sh
    stage layers bash experiments/v3x_readout.sh
    stage selector bash experiments/v3y_select.sh
    stage appearance bash experiments/v3y_local.sh
fi
if [[ "$scope" = timing || "$scope" = all ]];then
    test -x "$GOENV/equal/okvis2x_app_synchronous"
    export SG_TRIAL=${SG_TRIAL:-replay}
    [[ "$SG_TRIAL" =~ ^[a-zA-Z0-9_]+$ && "$SG_TRIAL" != shared && "$SG_TRIAL" != separate ]]
    stage bench python -Bu -m experiments.v3x_clock
    stage verify python -Bu "$RENDER" experiments.v3x_clock_verify
fi
echo "Completed requested scope $scope"
