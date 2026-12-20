#!/usr/bin/env bash
# Run once inside tmux from a fresh training directory with the registered sensor caches.
set -euo pipefail
export CODEX_HOOK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD:$PWD/deps:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python}
old=${OLD_LEARN:-../SplatGain-v3j-learn}
test -s "$old/results/v3j/learn/stream_detail.csv"
mkdir -p log output
exec 9>log/v3k.lock
flock -n 9
pids=()
queue(){
    local name=$1
    shift
    (
        trap 'echo $? > "log/$name.exit"' EXIT
        nice -n 10 "$py" -Bu -m "$@"
    ) >"log/$name.log" 2>&1 &
    pids+=($!)
}
join_all(){
    local bad=0
    for pid in "${pids[@]}";do wait "$pid" || bad=1;done
    pids=()
    test "$bad" = 0
}
for scene in 2_xyz 2_desk 3_long_office_household;do
    for j in 0 1;do queue "fork_${scene}_$j" experiments.v3k_forks "$scene" "$j";done
done
join_all
for arm in split mlp one tail plain local;do queue "fit_$arm" experiments.v3k_train "$arm";done
join_all
"$py" -Bu -m experiments.v3k_audit
"$py" -Bu -m experiments.v3k_panel freeze --old "$old"
for j in {0..11};do queue "stream_$j" experiments.v3k_stream "$j";done
for j in {0..3};do queue "panel_$j" experiments.v3k_panel "$j";done
join_all
"$py" -Bu -m experiments.v3k_learn_report terminal --old "$old"
"$py" -Bu -m experiments.v3k_learn_report fixed
"$py" -Bu -m experiments.v3k_attribution
for j in {0..5};do queue "long_$j" experiments.v3k_panel "$j" --slots 6 --extended;done
join_all
"$py" -Bu -m experiments.v3k_long
for j in {0..5};do queue "single_$j" experiments.v3k_single --slot "$j";done
join_all
"$py" -Bu -m experiments.v3k_single
mkdir -p external
for name in src data tracks v3h_maps;do
    if [[ ! -e "external/$name" ]];then ln -s "../$name" "external/$name";fi
    test "$(realpath "external/$name")" = "$(realpath "$name")"
done
for arm in mlp split;do
    for s in 11 29 47;do queue "neigh_${arm}_$s" experiments.v3k_neighbour "${arm}_$s";done
done
join_all
"$py" -Bu -m experiments.v3k_neighbour summary
