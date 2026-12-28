#!/usr/bin/env bash
# Fresh worktree only. No automatic push, deletion, or modification of earlier studies.
set -euo pipefail
umask 077
: "${SG_V3:?set the original input root}" "${SG_V4:?set the frozen v4 root}"
source experiments/v4_env.sh
test -s "$SG_V4/guarded/1_room/guard/field.sg16"
test -s "$SG_V4/guarded/3/guard/field.sg16"
test "$SG_RUN" != "$SG_V4"
exec 9>"$SG_RUN/log/v5-system.lock"
flock -n 9
test -z "$(git status --porcelain --untracked-files=normal)"
head=$(git rev-parse HEAD)
sourceid="$SG_RUN/receipts/v5-source"
if test -f "$sourceid";then
    test "$(cat "$sourceid")" = "$head"
else
    test ! -e "$SG_RUN/receipts/sources.json"
    printf '%s\n' "$head" >"$sourceid"
fi
stage(){
    local key=$1
    shift
    local file="$SG_RUN/log/chain-${key}-$(date +%s%N).log" status=0
    printf '%s %s\n' "$(date -Is)" "$key"
    python -B -m "$@" >"$file" 2>&1 || status=$?
    printf '%s\n' "$status" >"$file.exit"
    if ((status));then tail -n 20 "$file";return "$status";fi
}
stage units unittest tests.test_v5_layers tests.test_v5_compete
stage seed experiments.v5_data
stage packets experiments.v5_packets
stage first experiments.v5_fit
stage delivery experiments.v5_delivery
stage scores experiments.v5_score
stage audit experiments.v5_audit --collect
stage sourceview experiments.v5_witness
stage second experiments.v5_second
stage secondcheck experiments.v5_audit --second --collect
stage timing experiments.v5_clock
stage timingcheck experiments.v5_summary --clock --collect
stage rollback experiments.v5_recheck
stage validation experiments.v5_summary --collect
stage resident experiments.v5_resident
stage residentcheck experiments.v5_controls --resident --live
stage mechanism experiments.v5_ablate
stage controls experiments.v5_controls --live
stage prefetch experiments.v5_resident --prefetch
stage check experiments.v5_controls --prefetch --live
stage examples experiments.v5_examples
stage color experiments.v5_color
stage colorcheck experiments.v5_controls --color --live
printf '%s %s\n' "$head" "$(date -Is)" >"$SG_RUN/receipts/v5-system.complete"
