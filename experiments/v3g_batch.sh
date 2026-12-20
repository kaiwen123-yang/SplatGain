#!/usr/bin/env bash
# Run inside tmux at the project root. No wall-clock termination.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python3}
src=${1:?v3g_export npz required}
out=${2:?run directory required}
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9 || exit 2
key=$(sha256sum "$src" experiments/v3g_tum.py src/splatgain/v3/trajectory.py results/v3d/detail.csv | sha256sum)
if [[ -e "$out/inputs" ]]; then
    [[ "$(cat "$out/inputs")" == "$key" ]] || exit 3
else
    echo "$key" > "$out/inputs"
fi
run_scene() {
    local scene=$1
    [[ -s "$out/$scene.csv" ]] && return 0
    local tmp="$out/$scene.$BASHPID.tmp"
    nice -n 15 "$py" experiments/v3g_tum.py "$src" "$scene" "$tmp" &&
        mv "$tmp" "$out/$scene.csv"
}
export -f run_scene
export out py src
printf '%s\n' 1_desk 1_desk2 1_room 1_xyz 2_desk 2_xyz 3_long_office_household |
    xargs -n 1 -P 6 bash -c 'run_scene "$1"' _
"$py" - "$out" <<'PY'
import csv, math, sys
from pathlib import Path
root = Path(sys.argv[1])
with open('results/v3d/detail.csv') as f:
    old = {r['scene']:r for r in csv.DictReader(f) if r['arm']=='sg'}
rows = []
if len(old) != 7:
    raise ValueError('wrong baseline set')
for scene in sorted(old):
    with (root/(scene+'.csv')).open() as f:
        data = list(csv.DictReader(f))
    if [r['method'] for r in data] != ['issued','historical','left','blend']:
        raise ValueError(scene)
    for row in data:
        if row['common'] != old[scene]['common'] or row['scene'] != scene:
            raise ValueError('reference mismatch')
        for k in ('rpe_mm', 'ate_cm', 'rot_deg', 'anchor_step_mm', 'ordinary_step_mm'):
            if not math.isfinite(float(row[k])):
                raise ValueError('nonfinite score')
        if row['method'] in ('issued', 'historical'):
            tag = 'issued' if row['method']=='issued' else 'final'
            for k in ('rpe_mm','ate_cm'):
                if abs(float(row[k])-float(old[scene][tag+'_'+k]))>1e-7:
                    raise ValueError((scene,tag,k))
    rows.extend(data)
tmp = root/'summary.tmp'
with tmp.open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
tmp.replace(root/'summary.csv')
print('verified', len(rows), 'rows')
PY
sha256sum "$out/summary.csv" > "$out/done"
