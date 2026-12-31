#!/usr/bin/env bash
# The compact constructor is opt-in. The frozen full-moment build has its own directory.
set -euo pipefail
: "${SG_RUN:?choose a build root}"
umask 077
cd "$(dirname "$0")/.."
src=src/splatgain/native
out="${1:-$SG_RUN/compact_native}"
test ! -e "$out"
mkdir -p "$out"
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader --id=0 | tr -d '.')
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a libs <<<"$(pkg-config --cflags --libs opencv4)"
read -r -a deps <<<"$(pkg-config --cflags --libs libpng libcrypto)"
g++ -std=c++17 -DSG_COARSE -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror \
    -I "$src" "$src/sgtrack.cpp" "${libs[@]}" -o "$out/track.part" &
front=$!
nvcc -std=c++17 -DSG_COARSE -DSG_COMPACT_SEED -arch="sm_$arch" -O3 --shared -Xcompiler=-pthread,-fPIC \
    -I "$src" "$src/v7_seed.cu" -o "$out/seed.part" "${deps[@]}"
wait "$front"
g++ -std=c++17 -O3 -fPIC -Wall -Wextra -Werror -fopenmp -shared "$src/v8_clearance.cpp" -o "$out/guard.part"
nvcc -std=c++17 -arch="sm_$arch" -O3 -Xcompiler -fPIC --shared "$src/v8_adjoint.cu" -o "$out/adjoint.part"
for target in track seed guard adjoint; do
    dest=$target
    if [[ $dest != track ]]; then dest="$dest.so"; fi
    mv "$out/$target.part" "$out/$dest"
done
(cd "$out" && sha256sum track seed.so guard.so adjoint.so > SHA256SUMS && sha256sum -c SHA256SUMS)
