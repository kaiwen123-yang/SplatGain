#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
out="$SG_RUN/compressed/native"
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader|head -n1|tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
mkdir -p "$out" "$SG_RUN/results/v3bm"
nvcc -O3 -std=c++17 -arch="sm_$arch" -I src/splatgain/native experiments/v3bm_test.cu -o "$out/check"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
"$out/check" > "$out/numbers.part"
cat "$out/numbers.part"
test "$(wc -l < "$out/numbers.part")" = 6
mv "$out/numbers.part" "$SG_RUN/results/v3bm/numerics.csv"
