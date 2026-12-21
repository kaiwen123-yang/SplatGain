#!/usr/bin/env bash
set -euo pipefail
: "${BASE:?}" "${DATA:?}"
test "$BASE/run" = "$DATA"
cd "$DATA"
[[ $(cat "$BASE/log/learn.exit") == 0 ]]
pids=()
for ((k=0;k<${NGAP:-21};k++));do
    (trap 'echo $? > "$BASE/log/gapwrite_$k.exit"' EXIT
     python -Bu -m experiments.v3t_spacing map) > "$BASE/log/gapwrite_$k.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
((status==0))
python -B - <<'PY'
from experiments.v3t_spacing import DATA,ORDER,JOBS
for a,k in JOBS:
    for s in ORDER:
        assert (DATA/f'maps/{s}/{a}_{k}/done.json').is_file()
print('completed',len(JOBS)*len(ORDER))
PY
