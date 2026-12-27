#!/usr/bin/env bash
# One standalone TUM example. Supply a new output directory so no earlier field is overwritten.
set -euo pipefail
umask 077
if [[ $# -ne 3 ]];then
    echo "Usage: bash experiments/native_example.sh TUM_SEQUENCE MODEL.sgnet NEW_OUTPUT" >&2
    exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
src="$repo/src/splatgain/native"
test -f "$1/rgb.txt" && test -f "$1/depth.txt" || exit 2
test ! -e "$3" || { echo "Output already exists" >&2; exit 2; }
python3 -B "$repo/experiments/sgnet_check.py" "$2"
mkdir -p "$(dirname "$3")"
mkdir "$3"
out=$(cd "$3" && pwd)
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a front <<<"$(pkg-config --cflags --libs opencv4)"
read -r -a back <<<"$(pkg-config --cflags --libs libpng libcrypto)"
g++ -std=c++17 -O3 -march=native -fopenmp -ffp-contract=off \
    "$src/sgtrack.cpp" -o "$out/sgtrack" "${front[@]}"
nvcc -std=c++17 -O3 -arch="sm_$arch" -Xcompiler=-pthread -I "$src" \
    "$src/sgrev.cu" -o "$out/sgrev" "${back[@]}" -lcublas -lcusolver
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 OMP_WAIT_POLICY=PASSIVE
"$out/sgtrack" --input "$1" --out "$out/input" --stride 4 --features 512 \
    --method orb --threads 12 > "$out/tracking.json"
"$out/sgrev" --input "$out/input/mav0" --out "$out/result" --model "$2" \
    --stride 4 --storage packed --profile full > "$out/mapping.json"
python3 -B "$repo/experiments/sgnet_check.py" "$2" --result "$out"
