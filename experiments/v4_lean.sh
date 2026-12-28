#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?}"
out="$SG_RUN/${SG_BUILD_DIR:-native}"
mkdir -p "$out"
test ! -e "$out/lean"
src=src/splatgain/native
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader --id=0 | tr -d '.')
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a flags <<<"$(pkg-config --cflags --libs libpng libcrypto)"
opts=(-DSG_DETAIL -DSG_DETAIL_LEAN -O3 -std=c++17 -arch="sm_$arch" -lineinfo -Xcompiler=-pthread -I "$src")
nvcc "${opts[@]}" "$src/sgrev.cu" -o "$out/lean.part" "${flags[@]}" -lcublas -lcusolver
nvcc "${opts[@]}" experiments/v4_detail_test.cu -o "$out/lean_test" "${flags[@]}"
"$out/lean_test"
if [[ "${SG_BUILD_DIR:-native}" == guarded ]];then
    nvcc "${opts[@]}" experiments/v4_reserve_test.cu -o "$out/check" "${flags[@]}" -lcublas -lcusolver
    "$out/check"
fi
mv "$out/lean.part" "$out/lean"
sha256sum "$out/lean"
