#!/usr/bin/env bash
# Each arm is independent. Completion is defined by checked model receipts.
set -eu
export CODEX_HOOK=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p fit
for seed in 11 29 47; do
    name=${1}_$seed
    printf '%s %s start\n' "$(date -Iseconds)" "$name"
    if nice -n 10 python -u -B -m experiments.v3j_learn_train --arm "$1" --seed "$seed" >> "fit/$name.log" 2>&1; then
        test -s "fit/$name/model.pt"
        printf '%s %s complete\n' "$(date -Iseconds)" "$name"
    else
        tail -n 30 "fit/$name.log" >&2
        exit 1
    fi
done
