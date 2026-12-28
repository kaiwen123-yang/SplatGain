#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?}"
mkdir -p "$SG_RUN/native"
bin="$SG_RUN/native"
test ! -e "$bin/sgrev"
test ! -e "$bin/sgtrack"
src=src/splatgain/native
read -r -a libs <<<"$(pkg-config --cflags --libs opencv4)"
g++ -std=c++17 -DSG_DETAIL -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -I "$src" "$src/sgtrack.cpp" "${libs[@]}" -o "$bin/track.part" &
front=$!
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader --id=0 | tr -d '.')
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a flags <<<"$(pkg-config --cflags --libs libpng libcrypto)"
nvcc -DSG_DETAIL -O3 -std=c++17 -arch="sm_$arch" -lineinfo -Xcompiler=-pthread -I "$src" "$src/sgrev.cu" -o "$bin/map.part" "${flags[@]}" -lcublas -lcusolver
wait "$front"
mv "$bin/track.part" "$bin/sgtrack"
mv "$bin/map.part" "$bin/sgrev"
sha256sum "$bin/sgtrack" "$bin/sgrev"
