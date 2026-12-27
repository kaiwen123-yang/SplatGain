#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
out="$SG_RUN/range/native"
export TMPDIR="$SG_RUN/tmp"
mkdir -p "$out" "$TMPDIR"
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader|head -n1|tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a flags <<<"$(pkg-config --cflags --libs libpng libcrypto)"
base=(-O3 -std=c++17 -arch="sm_$arch" -lineinfo -Xcompiler=-pthread -I src/splatgain/native)
nvcc "${base[@]}" -DSG_RANGE_PROBE experiments/v3ag_probe.cu -o "$out/probe.part" "${flags[@]}"
mv "$out/probe.part" "$out/probe"
nvcc "${base[@]}" -DSG_RANGE_PROFILE src/splatgain/native/sgrev.cu -o "$out/sgrev.part" "${flags[@]}" -lcublas -lcusolver
mv "$out/sgrev.part" "$out/sgrev"
sha256sum "$out/sgrev" "$out/probe"
