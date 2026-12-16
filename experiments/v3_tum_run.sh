#!/usr/bin/env bash
# From repository root. Per-scene 4-way CPU replay with separate logs and no time limit.
set -eu
source_root=${1:?pass the root containing the extracted TUM sequence directories}
out=${2:?pass a NEW work directory}
shift 2
if [ "$#" -eq 0 ]; then set -- xyz desk; fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_track_and_map() {
    local kind="$1" stride="$2" path="$out/${scene}_$1"
    python -B experiments/v3_tum_track.py "$root" --keyframes "$stride" --holdout 40 --folder "$path" &&
    python -B experiments/v3_tum_map.py "$root" --mode tracked --track "$path/track.csv" --folder "${path}_map"
}
for scene in "$@"; do
    case "$scene" in xyz|desk) ;; *) echo 'Expected xyz or desk' >&2; exit 2;; esac
    root="$source_root/rgbd_dataset_freiburg1_$scene"
    [ -f "$root/groundtruth.txt" ] || { echo "Missing sequence $scene" >&2; exit 1; }
    python -B experiments/v3_tum_track.py "$root" --folder "$out/${scene}_0" >"$out/${scene}_0.log" 2>&1 & a=$!
    python -B experiments/v3_tum_map.py "$root" --mode supplied --folder "$out/${scene}_supplied" >"$out/${scene}_supplied.log" 2>&1 & b=$!
    run_track_and_map 40 0 >"$out/${scene}_40.log" 2>&1 & c=$!
    run_track_and_map kf 8 >"$out/${scene}_kf.log" 2>&1 & d=$!
    failed=0
    for task in "$a" "$b" "$c" "$d"; do wait "$task" || failed=1; done
    if [ "$failed" -ne 0 ]; then echo "Check the $scene logs in $out" >&2; exit 1; fi
done
python -B experiments/v3_tum_report.py --source "$out" --folder "$out/tables" "$@"
