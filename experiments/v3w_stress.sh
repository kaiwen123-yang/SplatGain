#!/usr/bin/env bash
# Run after source, controls, and the trained dense solver are sealed.
set -euo pipefail
umask 077
cd "$BASE/repo"
test -s results/v3w/models.csv
case "$1" in transfer|recovered) ;; *) exit 2;; esac
case "$2" in 3_cabinet|2_pioneer_slam3) ;; *) exit 2;; esac
test -s "$BASE/$1/external/$2/verified.csv"
exec 8>"$BASE/log/stress_$1_$2.lock"
flock -n 8
python -Bu "$RENDER" experiments.v3w_stress "$1" "$2"
