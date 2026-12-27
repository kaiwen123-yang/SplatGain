#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
export TMPDIR="$SG_RUN/tmp"
out="$SG_RUN/inference/native"
mkdir -p "$out" "$TMPDIR"
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader |head -n1|tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a flags <<<"$(pkg-config --cflags --libs libpng libcrypto)"
nvcc -O3 -std=c++17 -arch="sm_$arch" -lineinfo -Xcompiler=-pthread -I src/splatgain/native \
    experiments/v3aw_layers.cu -o "$out/check_layers.part" "${flags[@]}" -lcublas
mv "$out/check_layers.part" "$out/check_layers"
sha256sum "$out/check_layers"
