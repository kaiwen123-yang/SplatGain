#!/usr/bin/env bash
# Run inside tmux on a dedicated new worktree. Reuse the frozen, authorized v3 sources.
set -euo pipefail
umask 077
: "${SG_V3:?set SG_V3 to the frozen input root}"
test -s experiments/v4_env.sh
source experiments/v4_env.sh
exec 9>"$SG_RUN/log/v4-chain.lock"
flock -n 9
test -z "$(git status --porcelain --untracked-files=normal)"
rev=$(git rev-parse HEAD)
identity="$SG_RUN/receipts/chain-source"
if test -f "$identity";then
    test "$(cat "$identity")" = "$rev"
else
    test ! -e "$SG_RUN/receipts/diagnosis.json"
    printf '%s\n' "$rev" >"$identity"
fi
stage(){
    local name=$1
    shift
    local log="$SG_RUN/log/chain-$name-$(date +%s%N).log"
    printf '%s %s\n' "$(date -Is)" "$name"
    local status=0
    "$@" >"$log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$log.exit"
    if ((status));then tail -n 16 "$log";return "$status";fi
}
# Reopen validated jobs via their content receipts. Never identify completion from folder presence.
if [[ ! -f "$SG_RUN/native/manifest.sha256" ]];then
    stage build bash experiments/v4_build.sh
    stage lean bash experiments/v4_lean.sh
    stage guardbuild env SG_BUILD_DIR=guarded bash experiments/v4_lean.sh
    (cd "$SG_RUN/native";sha256sum sgrev sgtrack lean ../guarded/lean >manifest.sha256)
fi
(cd "$SG_RUN/native";sha256sum --check manifest.sha256)
stage inputs python -B -m experiments.v4_probe
stage cameras python -B -m experiments.v4_camera &
first=$!
stage external python -B -m experiments.v4_read &
second=$!
failure=0
wait "$first" || failure=1
wait "$second" || failure=1
test "$failure" = 0
stage audit python -B -m experiments.v4_audit collect
stage isolate python -B -m experiments.v4_trial
stage isolatecheck python -B -m experiments.v4_audit seal isolate
stage native python -B -m experiments.v4_native
stage readback python -B -m experiments.v4_audit seal native1
stage reach python -B -m experiments.v4_reach
stage paired python -B -m experiments.v4_clock
stage auditclock python -B -m experiments.v4_audit seal paired
stage corridor python -B -m experiments.v4_corridor
stage privatecheck python -B -m experiments.v4_release_check --local-corridor
stage repeat python -B -m experiments.v4_repeat
stage factorial python -B -m experiments.v4_factorial
stage protect python -B -m experiments.v4_guard
stage guardclock python -B -m experiments.v4_repeat --guard
stage figure python -B -m experiments.v4_figure
printf '%s %s\n' "$rev" "$(date -Is)" >"$SG_RUN/receipts/chain.complete"
