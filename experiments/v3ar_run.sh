#!/usr/bin/env bash
# Trajectories are estimated without queries. Build every map before binding the scoring views.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
action=${1:-all}
[[ $action == all || $action == build || $action == score ]]
cuts=$(python -B -c 'from experiments.v3ar_graph import END;print(*END)')
if [[ $action == all ]]; then
    (
        export CUDA_VISIBLE_DEVICES=""
        python -B -m unittest discover -s tests -p 'test_v3ar*.py' -v
        python -Bu -m experiments.v3ar_graph prepare
        echo "$cuts" | xargs -P 3 -n1 python -Bu -m experiments.v3ar_graph
        python -Bu -m experiments.v3ar_graph assess
        python -Bu -m experiments.v3ar_dense recover
        python -Bu -m experiments.v3ar_dense links
        echo "$cuts" | xargs -P 3 -n1 python -Bu -m experiments.v3ar_dense
        python -Bu -m experiments.v3ar_dense score
        python -B -m experiments.v3ar_rebuild stage
    )
fi
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
if [[ $action != score ]]; then
    echo "$cuts" | xargs -P 2 -n1 python -Bu -m experiments.v3ar_rebuild build
fi
python -B -m experiments.v3ar_rebuild panel
python -B -m experiments.v3ar_alignment
python -Bu - <<'PY'
from experiments.v3ah_run import worker, launch
from experiments.v3ar_graph import END
launch([worker(f"desk_{k}", 6800, "v3ar_rebuild", "score", k) for k in reversed(END)], 2)
PY
python -Bu -m experiments.v3ar_rebuild collect
test -s "$SG_RUN/results/v3ar/summary.csv"
