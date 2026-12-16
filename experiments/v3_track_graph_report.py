"""Join graph, revisit and map readouts after predictions have been sealed."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track import rectangular
from splatgain.v3.tum import pairs, poses
from splatgain.v3_track import change


def revisit(root, source):
    """Use motion capture only to audit excursions and returned pose errors."""
    packets, _ = pairs(root)
    predicted = {int(r["index"]): r for r in read(source/"C7"/"track.csv")}
    matched = poses(root, [packets[i][0] for i in predicted])
    refs = {i: matched[packets[i][0]] for i in predicted if packets[i][0] in matched}
    for r in read(source/"C7"/"events.csv"):
        if r["status"] not in ("support", "accepted"):
            continue
        a, b = int(r["anchor"]), int(r["index"])
        out = dict(anchor=a, index=b, status=r["status"], elapsed_s=packets[b][0]-packets[a][0])
        if a in refs and b in refs:
            distance, rotation = change(refs[a], refs[b])
            window = np.array([T[:3, 3] for i, T in refs.items() if a <= i <= b])
            excursion = np.linalg.norm(window-refs[a][:3, 3], axis=1).max()
            out.update(return_m=distance, return_deg=np.degrees(rotation), excursion_m=excursion)
            anchor = np.asarray(json.loads(predicted[a]["T_wc"]))
            for field, label in (("prior", "before"), ("T_wc", "after")):
                if predicted[b][field]:
                    local = np.linalg.solve(anchor, np.asarray(json.loads(predicted[b][field])))
                    m, rad = change(np.linalg.solve(refs[a], refs[b]), local)
                    out.update({label+"_m": m, label+"_deg": np.degrees(rad)})
        yield out


def matched_queries(left, right):
    def key(r):
        return r["index"], r["clock"], r["all_rays"], r["channels"], r["edge_rays"]
    if [key(r) for r in left] != [key(r) for r in right]:
        raise ValueError("unpaired map output")


def collect(root, source, names, prefix):
    result = defaultdict(list)
    for scene in names:
        seq = scene.split("/")[-1]
        path = source/scene
        folder = path/"C7G"
        base = root/("rgbd_dataset_freiburg"+("1_"+seq if seq in ("desk", "xyz") else seq))
        controls = read(path/"C5_map"/"scores.csv")
        final = [r for r in controls if r["clock"] == "final"]
        scores = read(folder/"scores.csv")
        matched_queries(final, scores)
        for output, rows in (("poses", read(folder/"poses.csv")), ("solver", read(folder/"graph.csv")),
                             ("maps", read(folder/"summary.csv")), ("views", scores),
                             ("revisit", revisit(base, path))):
            result[output].extend(dict(scene=scene, **r) for r in rows)
        if prefix:
            causal = path/"C7P"
            updates = read(causal/"updates.csv") if (causal/"updates.csv").exists() else []
            rows = read(causal/"scores.csv")
            matched_queries(controls, rows)
            before = [r for r in rows if r["clock"] == "arrival" and
                      (not updates or int(r["index"]) < int(updates[0]["index"]))]
            for i, r in enumerate(before):
                c = controls[i*2]
                if any(r[k] != c[k] for k in r if k != "mode"):
                    raise ValueError("map changed before first loop")
            result["prefix"].extend(dict(scene=scene, preloop=len(before), **r)
                                    for r in read(causal/"summary.csv"))
            result["updates"].extend(dict(scene=scene, **r) for r in updates)
            result["prefix_views"].extend(dict(scene=scene, **r) for r in rows)
        if (path/"gauge"/"summary.csv").exists():
            result["gauge"].extend(dict(scene=scene, **r) for r in read(path/"gauge"/"summary.csv"))
            views = read(path/"gauge"/"views.csv")
            for arm in ("C0", "C5", "C7", "C7G"):
                original = read(path/(arm+"_map")/"scores.csv") if arm != "C7G" else scores
                original = [v for v in original if v["clock"] == "final"]
                for mode in ("first", "centres", "orientations"):
                    block = [r for r in views if r["arm"] == arm and r["align"] == mode]
                    matched_queries(original, block)
                    if mode == "first":
                        for expected, actual in zip(original, block, strict=True):
                            for key in expected.keys() & actual.keys():
                                if expected[key] != actual[key]:
                                    raise ValueError("cannot reproduce first-frame score")
            result["gauge_views"].extend(dict(scene=scene, **r) for r in views)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prefix", action="store_true")
    args = p.parse_args()
    data = collect(args.root, args.source, args.scenes, args.prefix)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in data.items():
        if rows:
            save(args.output/(name+".csv"), rectangular(rows))
