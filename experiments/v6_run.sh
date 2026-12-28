#!/usr/bin/env bash
# Use in tmux, under a separate fresh run root. No time-based kill or remote publication.
set -euo pipefail
umask 077
: "${SG_V3:?provide frozen v3}" "${SG_V4:?provide frozen v4}" "${SG_V5:?provide frozen v5}"
source experiments/v4_env.sh
unset SG_STREAM_MODEL SG_CLOCK_SYSTEM
for old in "$SG_V3" "$SG_V4" "$SG_V5";do test ! "$old" -ef "$SG_RUN";done
exec 9>"$SG_RUN/log/v6-system.lock"
flock -n 9
test -z "$(git status --porcelain --untracked-files=normal)"
head=$(git rev-parse HEAD)
marker="$SG_RUN/receipts/v6-source"
if test -f "$marker";then
    test "$(cat "$marker")" = "$head"
else
    test ! -e "$SG_RUN/receipts/probe.json"
    printf '%s\n' "$head" >"$marker"
fi
for key in inputs packets witness;do
    test -s "$SG_V5/$key/1_desk/seal.json"
    if ! test -e "$SG_RUN/$key";then
        ln -s "$(realpath "$SG_V5/$key")" "$SG_RUN/$key"
    fi
    test "$SG_RUN/$key" -ef "$SG_V5/$key"
done
test -s "$SG_V4/guarded/3/guard/field.sg16"
test -s "$SG_V5/competitive/maps/lap1/sealed.json"
stage(){
    local key=$1
    shift
    local file="$SG_RUN/log/chain-${key}-$(date +%s%N).log" status=0
    printf '%s %s\n' "$(date -Is)" "$key"
    python -B -m "$@" >"$file" 2>&1 || status=$?
    printf '%s\n' "$status" >"$file.exit"
    if ((status));then tail -n 25 "$file";return "$status";fi
}
stage units unittest tests.test_v6_section tests.test_v6_route tests.test_v6_budget tests.test_v6_relation tests.test_v5_compete tests.test_v5_layers
stage probe experiments.v6_probe
stage evidence experiments.v6_data
stage first experiments.v6_main
stage layers experiments.v6_depth
stage audit experiments.v6_audit --live
SG_CLOCK_SYSTEM=v6 stage meter experiments.v5_clock
stage measured experiments.v6_audit --live --clock
stage surface experiments.v6_surface
stage surfaces experiments.v6_compare --live
stage credits experiments.v6_credit
stage route experiments.v6_route
stage trained experiments.v6_compare --live --route
stage section experiments.v6_section
stage visibility experiments.v6_visibility
stage readviews experiments.v6_final --live
SG_STREAM_MODEL=route stage stream experiments.v5_resident --prefetch
stage streaming experiments.v6_final --live --stream
stage agree experiments.v6_agree
stage agreement experiments.v6_check --live
stage profiles experiments.v6_profiles
stage pair experiments.v6_pair
stage paired experiments.v6_check --live --part pair
stage latency experiments.v6_latency
stage measured_twice experiments.v6_check --live --part timing
printf '%s %s\n' "$(date -Is)" "$head" >"$SG_RUN/receipts/v6-complete"
