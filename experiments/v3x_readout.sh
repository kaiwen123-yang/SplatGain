#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 9>"$BASE/log/verify-layers.lock"
flock -n 9
for n in 1 2 3;do
    test -s "$BASE/wide_private/$n/receipt.csv"
    python -Bu "$RENDER" experiments.v3x_readout "$n"
done
python -Bu "$RENDER" experiments.v3x_readout collect
