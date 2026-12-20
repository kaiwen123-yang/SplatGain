#!/usr/bin/env bash
# Private GOFusion given-camera build, one fold at a time.
set -euo pipefail
: "${SPLITS:?}" "${GODIR:?}" "${GOENV:?}" "${MAPDIR:?}"
py=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export GLOG_logtostderr=1 OPENCV_LOG_LEVEL=ERROR
mkdir -p "$GODIR" "$MAPDIR"
exec 9>"$GODIR/run.lock"
flock -n 9
for n in 1 2 3;do
    dir="$GODIR/$n"
    dst="$MAPDIR/$n"
    mkdir -p "$dir" "$dst"
    for key in config equal;do
        if [[ ! -e "$dir/$key" ]];then ln -s "$GOENV/$key" "$dir/$key";fi
        test "$(realpath "$dir/$key")" = "$(realpath "$GOENV/$key")"
    done
    echo "fold $n started $(date -Iseconds)"
    if [[ ! -f "$dir/prepared" ]];then
        "$py" -Bu -m experiments.v3j_protocol export "$SPLITS/$n" "$dir"
    fi
    if [[ ! -f "$dir/goRun/wall.json" ]];then
        (cd "$dir" && python3 -Bu "$GOENV/launch.py" goRun)
    fi
    "$py" -Bu -m experiments.v3j_protocol check "$SPLITS/$n" "$dir"
    source_file=("$dir"/goRun/gs/merged/iteration_*/point_cloud.ply)
    test "${#source_file[@]}" = 1
    if [[ ! -e "$dst/GOFusion.ply" ]];then
        cp "${source_file[0]}" "$dst/go.partial"
        mv "$dst/go.partial" "$dst/GOFusion.ply"
    fi
    cmp "${source_file[0]}" "$dst/GOFusion.ply"
    cp "$dir/done.json" "$dst/go.json"
    echo "fold $n verified $(date -Iseconds)"
done
