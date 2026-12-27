#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
dir="$SG_RUN/ordered/native"
export TMPDIR="$SG_RUN/tmp"
mkdir -p "$dir" "$TMPDIR"
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
nvcc -std=c++17 -O3 -arch="sm_$arch" --shared -Xcompiler -fPIC \
  src/splatgain/native/surface_refit.cu -o "$dir/liborder.so.part"
mv "$dir/liborder.so.part" "$dir/liborder.so"
for mode in base ordered;do
    flags=()
    if [[ $mode == ordered ]];then flags=(-DSG_ORDERED_PROBE);fi
    nvcc -std=c++17 -O3 -arch="sm_$arch" -I src/splatgain/native "${flags[@]}" \
        experiments/v3ag_probe.cu -o "$dir/$mode.part"
    mv "$dir/$mode.part" "$dir/$mode"
done
sha256sum "$dir/liborder.so" "$dir/ordered" "$dir/base"
