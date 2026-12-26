#!/usr/bin/env bash
# Run once in the foreground. A surrounding tmux session owns the lifetime.
set -euo pipefail
umask 077
: "${BASE:?source the experiment environment first}"
cd "$BASE/repo"
[[ "$(pwd -P)" = "$BASE/repo" ]]
mode=${1:-check}
case "$mode" in
    check|learn|field|raw|additional|optical|history|clock) ;;
    *) echo "Unknown route" >&2;exit 2;;
esac
if [[ "$mode" = check ]];then
    python -B - <<'PY'
import csv,hashlib
from pathlib import Path
def read(s):
    with Path("results",s+".csv").open(encoding="utf8") as f:return list(csv.DictReader(f))
for file,n in (("v3z/continuous_summary",24),("v3aa/models",15),("v3aa/paired",12),
               ("v3aa/maps",140),("v3aa/matched_views",2916),("v3ab/timed",84),("v3ab/repeated",84),
               ("v3ac/opacity",24),("v3ac/exchange/opacity",84),("v3ad/polish/chains",64),
               ("v3ad/control/attempts",38),("v3ae/scores",40)):
    rows=read(file)
    assert len(rows)==n,(file,len(rows),n)
    print(file,n)
print("Published counts only. No scientific job was launched.")
PY
    exit 0
fi
: "${RENDER:?set the renderer launcher}" "${DATA:?set the experiment input root}"
test -s "$RENDER"
test "$DATA" = "$BASE/run"
mkdir -p "$BASE/log" "$BASE/tmp"
exec 5>"$BASE/log/iros_$mode.lock"
flock -n 5
mark="$BASE/log/iros_${mode}"
trap 'rc=$?; printf "%d\n" "$rc" > "$mark.exit.tmp";mv "$mark.exit.tmp" "$mark.exit"' EXIT
printf 'running\n' > "$mark.exit.tmp"
mv "$mark.exit.tmp" "$mark.exit"
stage(){
    local label=$1
    shift
    local file="$mark.$label"
    printf '%s  start  %s\n' "$(date -Is)" "$label"
    printf 'running\n' > "$file.status.tmp"
    mv "$file.status.tmp" "$file.status"
    local rc=0
    "$@" >>"$file.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$file.status.tmp"
    mv "$file.status.tmp" "$file.status"
    printf '%s  exit %s  %s\n' "$(date -Is)" "$rc" "$label"
    return "$rc"
}
external(){
    : "${GOENV:?set the independent GOFusion environment}"
    test -x "$GOENV/equal/okvis2x_app_synchronous"
}
case "$mode" in
    learn)
        stage inputs bash experiments/v3y_queue.sh check
        stage controlled bash experiments/v3z_factorial.sh
        stage train_z bash experiments/v3z_fit.sh
        stage evaluate_z bash experiments/v3z_eval.sh
        stage sequence_analytic bash experiments/v3z_stream.sh analytic
        stage sequence_trained bash experiments/v3z_stream.sh learned
        stage pressure bash experiments/v3z_drift.sh
        stage constraint bash experiments/v3z_bound.sh analytic
        stage interaction bash experiments/v3z_bound_pair.sh
        stage constrained_models bash experiments/v3z_bound.sh learned
        stage train_aa bash experiments/v3aa_fit.sh
        stage precision python -Bu -m experiments.v3aa_initial
        stage continuous bash experiments/v3aa_eval.sh &
        one=$!
        stage identical bash experiments/v3aa_matched.sh &
        two=$!
        rc=0
        wait "$one" || rc=1
        wait "$two" || rc=1
        test "$rc" -eq 0
        stage ceiling python -Bu -m experiments.v3aa_choices
        ;;
    field)
        : "${COR:?private corridor input is required}"
        test -s "$COR/paths/1/queries.npy"
        stage prior bash experiments/v3aa_camera.sh
        stage fixed bash experiments/v3aa_views.sh
        stage density bash experiments/v3aa_support.sh
        stage dense bash experiments/v3aa_density_views.sh
        ;;
    raw)
        external
        test -x "$BASE/native/sgmap"
        if [[ ! -x "$BASE/faster/sgtrack" ]];then stage compile bash experiments/v3ad_build.sh;fi
        stage sparse bash experiments/v3ad_sensor.sh orb8 orb_dense sift8
        stage initial bash experiments/v3ad_read.sh orb8 orb_dense sift8
        stage comparison python -Bu -m experiments.v3ad_report sparse
        stage extra_inputs bash experiments/v3ad_inputs.sh
        stage denser bash experiments/v3ad_sensor.sh orb4 orb2
        stage extra_cameras bash experiments/v3ad_read.sh orb4 orb2
        stage total python -Bu -m experiments.v3ad_report
        ;;
    additional)
        external
        test -s "$BASE/smooth/external/1_desk/verified.csv"
        test -x "$BASE/native/sgmap"
        test -s "$BASE/persistent/fit/signed_11/final.pt"
        stage fetch bash experiments/eth_next_inputs.sh
        stage measurement bash experiments/eth_next_run.sh
        ;;
    history)
        test -s "$BASE/native/repeated/r0/1_room/native4once/field.sg16"
        stage filter bash experiments/v3ac_build.sh
        stage geometry bash experiments/v3ac_score.sh
        stage optics bash experiments/v3ac_pool.sh
        ;;
    optical)
        if [[ ! -s "$BASE/source/libfactors.so" ]];then stage compile bash experiments/v3ae_build.sh;fi
        stage maps bash experiments/v3ae_apply.sh
        stage grade bash experiments/v3ae_assess.sh
        ;;
    clock)
        external
        test -x "$BASE/native/sgmap"
        test -s results/v3ab/parity_passA.csv
        test ! -e "$BASE/native/timed"
        test ! -e "$BASE/native/repeated"
        stage first bash experiments/v3ab_cost.sh timed
        stage second bash experiments/v3ab_cost.sh repeated
        stage summary python -Bu -m experiments.v3ab_envelope
        ;;
esac
echo "Finished $mode"
