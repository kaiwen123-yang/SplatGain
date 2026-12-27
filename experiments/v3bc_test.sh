#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
dir="$SG_RUN/ordered/native"
export SG_ORDERED_PROBE="$dir/ordered" SG_ORDERED_LIB="$dir/liborder.so"
export SG_VIS_PROBE="$dir/base" SG_SURFACE_LIB="$dir/liborder.so"
for path in "$SG_ORDERED_PROBE" "$SG_VIS_PROBE" "$SG_ORDERED_LIB";do test -s "$path";done
exec 7>"$SG_RUN/benchmark.lock"
flock -s 7
for test in test_v3bc_ordered test_v3ag_visibility test_v3am_consensus;do
    python -B -m unittest discover -s tests -p "$test.py" -v
done
