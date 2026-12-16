#!/usr/bin/env bash
# Optional CACHE contains D5_steps.csv and D5_k32.npz from the earlier arms.
set -eu
tum=${1:?TUM root}
bench=${2:?folder of D0 and C2 trials}
base=${3:?original pose logs}
traces=${4:?C7 root}
dest=${5:?new result directory}
shift 5
failed=0
for s in "$@"; do
  key=$s
  case "$s" in 1_desk|1_xyz) key=${s#1_} ;; esac
  for arm in C2 C0 C7 supplied; do
    cache_id=$arm
    args=()
    case "$arm" in
      C0) args+=(--track "$base/${key}_40/track.csv")
          if [[ "$s" == 1_* ]]; then cache_id=adjacent; fi ;;
      C2) args+=(--track "$bench/${s}_C2/track.csv") ;;
      C7) args+=(--track "$traces/$key/C7/track.csv") ;;
    esac
    candidate="${CACHE:-}/${s#1_}_$cache_id"
    if [ -n "${CACHE:-}" ] && [ -e "$candidate/D5_k32.npz" ]; then
      args+=(--cache "$candidate")
    fi
    folder="$dest/${s}_$arm"
    if [ -f "$folder/bounded/summary.csv" ]; then continue; fi
    echo "$s $arm"
    nice -n 19 python -Bu experiments/v3_coupled.py "$tum/rgbd_dataset_freiburg$s" \
      --arm "$arm" --control "$bench/${s}_$arm/map.npz" --out "$folder" "${args[@]}" || {
      echo "FAIL $s $arm"
      failed=1
      continue
    }
  done
done
exit "$failed"
