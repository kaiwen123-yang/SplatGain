#!/usr/bin/env bash
# Run from the project root with the desired Python environment activated.
set -eu
export CODEX_HOOK=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src:.
mkdir -p fit
for arm in "$@"; do
    for seed in 11 29 47; do
        name=${arm}_${seed}
        log=fit/$name.log
        printf '%s %s start\n' "$(date -Iseconds)" "$name"
        if nice -n 10 python -u -m experiments.v3h_learn_train --arm "$arm" --seed "$seed" >>"$log" 2>&1; then
            test -s "fit/$name/model.pt"
            printf '%s %s complete\n' "$(date -Iseconds)" "$name"
        else
            tail -n 30 "$log" >&2
            exit 1
        fi
    done
done
