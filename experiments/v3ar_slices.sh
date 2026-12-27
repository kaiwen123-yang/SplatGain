#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3ar/summary.csv"
exec 7>"$SG_RUN/benchmark.lock"
flock -s 7
python -Bu - <<'PY'
from experiments.v3ah_run import worker,launch
from experiments.v3ar_graph import END
from pathlib import Path
import os
root=Path(os.environ["SG_RUN"])/"revisit_graph/slices"
cuts=[370]+[k for k in END[:-1] if k!=370]
launch([worker(f"slices_{n}",5300,"v3ar_slices",n) for n in cuts if not (root/str(n)/"ablation.csv").exists()],3)
PY
python -Bu -m experiments.v3ar_slices collect
test -s "$SG_RUN/results/v3ar/separation.csv"
