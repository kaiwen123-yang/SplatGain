"""Fixed-reference and common-support trajectory comparison, including losses."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_tum_map import verify_track
from experiments.v3_track_report import controls
from experiments.v3_track_graph_report import revisit
from experiments.v3_track import rectangular
from splatgain.v3.tum import pairs, poses, role
from splatgain.v3.trajectory import evaluate
from splatgain.v3_track import change


def compare(refs, predictions, count):
    common = set.intersection(set(refs), *(set(x) for x in predictions.values()))
    for arm, trace in predictions.items():
        for label, keys in (("available", sorted(set(refs) & set(trace))), ("common", sorted(common))):
            out = dict(arm=arm, support=label, attempted=count, accepted=len(trace),
                       matched=len(keys), first_index=keys[0] if keys else "")
            if len(keys) >= 2:
                a = [trace[i] for i in keys]
                b = [refs[i] for i in keys]
                d = [change(np.linalg.solve(a[0], X), np.linalg.solve(b[0], Y))
                     for X, Y in zip(a, b, strict=True)]
                m, rad = np.sqrt((np.asarray(d)**2).mean(0))
                out.update(first_m=m, first_deg=np.degrees(rad), **evaluate(a, b))
            yield out


def records(root, base, source, scene):
    key = "1_"+scene if scene in ("desk", "xyz") else scene
    folder = root/f"rgbd_dataset_freiburg{key}"
    packets, _ = pairs(folder)
    paths = dict(controls(folder, packets, base, scene))
    for arm in ("C3", "C3W", "C4", "C5", "C7"):
        paths[arm] = read(source/scene/arm/"track.csv")
    estimates = {arm: verify_track(packets, rows) for arm, rows in paths.items()}
    valid = {i: t for i, (t, _, _) in enumerate(packets) if role(i, 40) == "sensor"}
    reference = poses(folder, valid.values())
    truth = {i: reference[t] for i, t in valid.items() if t in reference}
    return (compare(truth, estimates, len(valid)), revisit(folder, source/scene),
            [dict(index=i, status="no_reference") for i in valid if i not in truth])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    tables = defaultdict(list)
    for scene in a.scenes:
        rows = records(a.root, a.base, a.source, scene)
        for name, group in zip(("paired", "revisit", "without_reference"), rows, strict=True):
            tables[name].extend(dict(scene=scene, **r) for r in group)
    a.output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        if rows:
            save(a.output/(name+".csv"), rectangular(rows))
