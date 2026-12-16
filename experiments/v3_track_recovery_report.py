"""Separate common-support pose errors, losses and all newly restored estimates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track import rectangular
from splatgain.v3.trajectory import evaluate
from splatgain.v3.tum import pairs, poses, role
from splatgain.v3_track import change


def unpack(rows, packets, holdout):
    keys = [(int(r["index"]), float(r["rgb_time"]), float(r["depth_time"])) for r in rows]
    expected = [(i, t, d) for i, (t, d, _) in enumerate(packets) if role(i, holdout) == "sensor"]
    if keys != expected:
        raise ValueError("mismatched trace")
    return {int(r["index"]): np.asarray(json.loads(r["T_wc"])) for r in rows if r["T_wc"]}


def trajectories(packets, truth, arms, holdout):
    """Use fixed stamp association on the complete sensor list, never per method."""
    estimates = {arm: unpack(rows, packets, holdout) for arm, rows in arms.items()}
    common = set.intersection(*(set(v) for v in estimates.values()))
    missing = set(range(len(packets)))-set(estimates["C0"])
    for arm, table in estimates.items():
        for label, support in (("available", set(table)), ("common", common), ("added", missing & set(table))):
            valid = sorted(set(truth) & support)
            rows = dict(holdout=holdout, arm=arm, attempts=len(arms[arm]), accepted=len(table),
                        support=label, subset=len(support), references=len(valid))
            if valid and 0 in truth:
                errors = np.array([change(table[i], truth[i]) for i in valid])
                trans, rad = np.sqrt((errors**2).mean(0))
                rows.update(first_m=trans, first_deg=np.degrees(rad))
                if len(valid) > 1:
                    rows.update(evaluate([table[i] for i in valid], [truth[i] for i in valid]))
            yield rows


def summarize(root, base, source, scene, output):
    out = source/"recovery"/scene
    packets, _ = pairs(root)
    summary, failures, events = [], [], []
    for holdout in (40, 0):
        pred = out/("R0" if holdout else "full")
        arms = dict(C0=read(base/f"{scene}_{holdout}"/"track.csv"), R0=read(pred/"track.csv"))
        if holdout:
            arms.update(R5=read(out/"C5"/"track.csv"), R7=read(out/"C7"/"track.csv"))
        times = [(i, t) for i, (t, _, _) in enumerate(packets) if role(i, holdout) == "sensor"]
        ref = poses(root, [t for i, t in times])
        truth = {i: np.linalg.solve(ref[times[0][1]], ref[t]) for i, t in times if t in ref}
        summary.extend(trajectories(packets, truth, arms, holdout))
        for arm, rows in arms.items():
            failures.extend(dict(holdout=holdout, arm=arm, index=r["index"], status=r["status"])
                            for r in rows if not r["T_wc"])
        if (pred/"events.csv").exists():
            events.extend(dict(holdout=holdout, **r) for r in read(pred/"events.csv"))

    maps, views, support = [], [], {}
    for name, folder in (("C0", source/scene/"C0_map"), ("R0", out/"R0_map"), ("R5", out/"C5_map"),
                         ("R7", out/"C7_map"), ("R0L", out/"R0L_map"), ("R5L", out/"R5L_map")):
        if name.endswith("L") and not (folder/"summary.csv").exists():
            continue
        for r in read(folder/"summary.csv"):
            if int(r["views"])+int(r["missing"]) != len(packets)//40:
                raise ValueError("incomplete reported timeline")
            maps.append(dict(r, arm=name))
        scores = read(folder/"scores.csv")
        seen = set()
        for row in scores:
            key = row["clock"], row["index"]
            s = tuple(row[k] for k in ("rgb_time", "channels", "all_rays", "edge_rays"))
            if key in seen or support.setdefault(key, s) != s:
                raise ValueError("mismatched map support")
            seen.add(key)
            views.append(dict(row, mode=name))
        if seen != set(support):
            raise ValueError("missing held views")
    output.mkdir(parents=True, exist_ok=False)
    for key, rows in (("poses", summary), ("events", events), ("failures", failures),
                      ("maps", maps), ("views", views)):
        if rows:
            save(output/(key+".csv"), rectangular(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    summarize(args.root/f"rgbd_dataset_freiburg{args.scene}", args.base, args.source, args.scene, args.output)
