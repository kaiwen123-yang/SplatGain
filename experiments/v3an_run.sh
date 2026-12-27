#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export SG_OPTICAL_LIB="$SG_RUN/native/liboptical.so"
if [[ ${1:-all} != score ]]; then
    g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fPIC -shared \
        src/splatgain/native/optical_budget.cpp -o "$SG_OPTICAL_LIB.part"
    mv "$SG_OPTICAL_LIB.part" "$SG_OPTICAL_LIB"
    python -B -m unittest discover -s tests -p test_v3an_budget.py -v
    python -B -m unittest discover -s tests -p test_v3al_chronology.py -v
    test -s "$SG_RUN/results/v3al/summary.csv"
    python -B -c 'from experiments.v3al_motion import PANEL;print(" ".join(PANEL))' | \
        xargs -P 5 -n1 python -Bu -m experiments.v3an_motion build
fi
python -B -m experiments.v3an_motion panel
python -Bu - <<'PY'
from experiments.v3ah_run import worker, launch
from experiments.v3an_motion import PANEL
launch([worker("budget_"+p, 7200, "v3an_motion", "score", p) for p in reversed(PANEL)], 2)
PY
python -Bu "$RENDER" experiments.v3an_motion collect
