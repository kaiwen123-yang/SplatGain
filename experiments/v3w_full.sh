#!/usr/bin/env bash
# Work units are explicit. A failure stops dependent evaluation, while siblings finish.
set -euo pipefail
umask 077
cd "$BASE/repo"
domain=${1:-smooth}
[[ "$domain" = smooth || "$domain" = original || "$domain" = transfer ]]
exec 9>"$BASE/log/deployment_$domain.lock"
flock -n 9
test -s results/v3w/models.csv
common=(direct attention_11 pool_11 external_11 attention_29 pool_29 external_29 attention_47 pool_47 external_47)
if [[ "$domain" = smooth ]];then
    common+=(geometry_11 appearance_11 no_update_11 fixed_camera_11)
fi
export HYPOTHESES="${common[*]}"
export DOMAIN_NAME=$domain
run_scene(){
    local scene=$1
    local log="$BASE/log/full_${DOMAIN_NAME}_$scene.log"
    local arms
    read -r -a arms <<<"$HYPOTHESES"
    python -Bu -m experiments.v3w_deploy "$DOMAIN_NAME" "$scene" "${arms[@]}" >>"$log" 2>&1
    python -Bu "$RENDER" experiments.v3w_quality "$DOMAIN_NAME" "$scene" "${arms[@]}" >>"$log" 2>&1
}
export -f run_scene
if [[ "$domain" = transfer ]];then
    scenes=(3_cabinet 2_pioneer_slam3)
else
    scenes=(1_room 1_desk2 1_desk 1_xyz 2_desk 3_long_office_household 2_xyz)
fi
printf '%s\n' "${scenes[@]}" | xargs -r -n1 -P "${DEPLOY_JOBS:-2}" bash -ec 'run_scene "$1"' _
python -Bu "$RENDER" experiments.v3w_comparison "$domain"
