"""Audit committed poses relative to the two frozen loop witnesses, after replay."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track import rectangular
from experiments.v3b_track_report import pose, read_if
from splatgain.v3.tum import pairs, poses, role, verify_track
from splatgain.v3_track import change


def audit(scene, arm, folder, packets, truth):
    events = read(folder/"events.csv")
    issued = verify_track(packets, read(folder/"track.csv"))
    horizon = int(read(folder/"done.csv")[0]["horizon"])
    edits, sources = defaultdict(list), defaultdict(list)
    for edit in read_if(folder/"revisions.csv"):
        edits[int(edit["index"])].append(edit)
    for r in read_if(folder/"loops.csv"):
        if r["status"] in ("support", "verified"):
            sources[int(r["index"])].append(int(r["anchor"]))
    history = {}
    for event in events:
        i = int(event["index"])
        if event["loop"] in ("accepted", "graph_reject"):
            if len(sources[i]) != 2 or len(set(sources[i])) != 2:
                raise ValueError("no two independent witnesses")
            for a in sources[i]:
                if a >= i-8*horizon or a not in history:
                    raise ValueError("witness not frozen")
                r = dict(scene=scene, arm=arm, index=i, anchor=a, accepted=int(event["loop"] == "accepted"),
                         elapsed_s=packets[i][0]-packets[a][0], shift_mm=event["loop_mm"],
                         turn_deg=event["loop_deg"], status="missing_reference")
                if i in truth and a in truth:
                    expected = np.linalg.solve(truth[a], truth[i])
                    estimate = np.linalg.solve(history[a], issued[i])
                    m, rad = change(expected, estimate)
                    distances = [np.linalg.norm(T[:3, 3]-truth[a][:3, 3])
                                 for j, T in truth.items() if a <= j <= i]
                    r.update(status="ok", travel_m=max(distances), return_m=distances[-1],
                             residual_m=m, residual_deg=np.degrees(rad), beyond=int(m > .10 or rad > np.pi/36))
                yield r
        for edit in edits[i]:
            j = int(edit["anchor"])
            if not np.array_equal(pose(edit["before"]), history[j]):
                raise ValueError("mismatched old version")
            history[j] = pose(edit["after"])
        if i in issued and i % 8 == 0:
            history[i] = issued[i]


def collect(root, source, scenes, arms):
    details, joint, summary = [], [], []
    for scene in scenes:
        path = root/("rgbd_dataset_freiburg"+scene)
        packets, _ = pairs(path)
        sensors = {i: t for i, (t, _, _) in enumerate(packets) if role(i, 40) == "sensor"}
        ref = poses(path, sensors.values())
        truth = {i: ref[t] for i, t in sensors.items() if t in ref}
        mapped = {}
        for arm in arms:
            rows = list(audit(scene, arm, source/scene/arm, packets, truth))
            details.extend(rows)
            selected = [r for r in rows if r["status"] == "ok" and r["accepted"]]
            mapped[arm] = {(r["index"], r["anchor"]): r for r in selected}
            summary.append(dict(scene=scene, arm=arm, tested=len(rows), committed=sum(r["accepted"] for r in rows),
                                scored=len(selected), beyond=sum(r["beyond"] for r in selected),
                                mean_cm=100*np.mean([r["residual_m"] for r in selected]) if selected else "",
                                mean_deg=np.mean([r["residual_deg"] for r in selected]) if selected else ""))
        if len(arms) > 1:
            for i, a in sorted(set.intersection(*(set(x) for x in mapped.values()))):
                row = dict(scene=scene, index=i, anchor=a)
                for arm in arms:
                    x = mapped[arm][i, a]
                    row.update({arm+"_m": x["residual_m"], arm+"_deg": x["residual_deg"]})
                joint.append(row)
    return dict(details=details, common=joint, summary=summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["full"])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = collect(a.root, a.source, a.scenes, a.arms)
    a.output.mkdir(parents=True, exist_ok=False)
    for name, rows in data.items():
        if rows:
            save(a.output/(name+".csv"), rectangular(rows))
