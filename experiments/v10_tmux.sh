#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ "$1" =~ ^v10_[a-z0-9_]+$ && "$2" =~ ^[a-zA-Z0-9]+$ ]]
export SG_BATCH=$1
set -C
exec >"../$1/logs/$2.log" 2>&1
source experiments/v8_env.sh
exec python -B -m experiments.v10_queue worker "$2"
