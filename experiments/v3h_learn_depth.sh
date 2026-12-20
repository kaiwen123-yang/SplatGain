#!/usr/bin/env bash
# One tmux session per (depth, arm). Reuse six-layer optimizer and schedule.
set -eu
export CODEX_HOOK=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src:.
depth=$1
arm=$2
case "$depth" in 12|24) ;; *) exit 2 ;; esac
case "$arm" in joint|diag) ;; *) exit 2 ;; esac
folder=fit$depth
mkdir -p "$folder"
for seed in 11 29 47; do
    name=${arm}_${seed}
    log="$folder/$name.log"
    printf '%s %s start\n' "$(date -Iseconds)" "$name"
    if nice -n 12 python -u -m experiments.v3h_learn_train --depth "$depth" --output "$folder" \
         --arm "$arm" --seed "$seed" >>"$log" 2>&1; then
        test -s "$folder/$name/model.pt"
        printf '%s %s complete\n' "$(date -Iseconds)" "$name"
    else
        tail -n 40 "$log" >&2
        exit 1
    fi
done
