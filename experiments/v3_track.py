"""Replay C3-C5 on a frozen, sensor-only C0 odometry trace.

C3W writes the corrected map camera without propagating it. C5 records
historical revisions separately for the time-causal C6 anchor experiments.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import low, setup
from experiments.s9_report import read, save
from experiments.v3_tum_map import verify_track
from splatgain.odometry import Observation
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, poses
from splatgain.v3.trajectory import evaluate
from splatgain.v3_track import change, predict, register_window, sample
from splatgain.v3_track_ba import adjust


def dump(T):
    return json.dumps(T.tolist(), separators=(",", ":"), allow_nan=False)


def rectangular(rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    return [{k: r.get(k, "") for k in keys} for r in rows]


def replay(root, packets, base, name):
    estimates = verify_track(packets, base)
    if 0 not in estimates:
        raise ValueError("missing initial pose")
    history, recent, states = [], [], []
    model = SeedMap(max_additions=3072) if name == "C4" else None
    last, separate = 0, None
    rows, events, amendments = [], [], []
    for r in base:
        i = int(r["index"])
        t, _, line = packets[i]
        row = dict(r, prior="", propagated="")
        rows.append(row)
        if i not in estimates:
            row["status"] = "lost_"+r["status"]
            if i % 8 == 0:
                events.append(dict(index=i, status=row["status"]))
            continue
        prior = states[-1][1] @ np.linalg.solve(estimates[last], estimates[i]) if states else estimates[i]
        forecast = predict(states, t)
        pose = prior
        if i % 4 == 0:
            frame = next(read_frames([line], root))
            obs = Observation.from_rgbd(t, frame.K, frame.rgb, frame.depth)
            if i % 8 == 4:
                # Historical validation packet is never in the fitting window or map.
                separate = sample(obs, prior, i)
            else:
                info = dict(status="origin")
                if i:
                    pose, info = register_window(history, obs, prior, forecast, separate, model)
                if name == "C5" and len(recent) >= 2 and separate is not None:
                    revised, report = adjust([(o, T) for _, o, T in recent] + [(obs, pose)], separate)
                    info.update(report)
                    if revised is not None:
                        old_i, old_obs, old_pose = recent[-1]
                        amendments.append(dict(index=i, anchor=old_i, before=dump(old_pose),
                                               after=dump(revised[1])))
                        recent[-1] = (old_i, old_obs, revised[1])
                        history[-1] = sample(old_obs, revised[1], old_i)
                        pose = revised[2]
                recent = (recent+[(i, obs, pose)])[-2:]
                history = (history+[sample(obs, pose, i)])[-8:]
                if model is not None:
                    model.update(low(frame, pose))
                events.append(dict(index=i, **info))
                row["status"] = info["status"]
                separate = None
        carry = prior if name == "C3W" else pose
        row.update(T_wc=dump(pose), prior=dump(prior), propagated=dump(carry))
        states = (states+[(t, carry)])[-2:]
        last = i
    return rows, rectangular(events), amendments


def metrics(root, rows, name):
    """Evaluate only after the predicted trace is sealed, retaining all failures."""
    est = {float(r["rgb_time"]): np.array(json.loads(r["T_wc"])) for r in rows if r["T_wc"]}
    truth = poses(root, est)
    if len(truth) < 2:
        return dict(arm=name, attempted=len(rows), accepted=len(est), references=len(truth))
    first = next(iter(truth))
    rel = [np.linalg.solve(truth[first], T) for T in truth.values()]
    preds = [est[t] for t in truth]
    # C0 always starts at identity, but e.g. fr3/office reference starts later.
    errors = np.asarray([change(A, np.linalg.solve(est[first], B)) for A, B in zip(rel, preds, strict=True)])
    m, rad = np.sqrt((errors**2).mean(0))
    return dict(arm=name, attempted=len(rows), accepted=len(est), references=len(truth),
                first_rmse_m=m, first_rmse_deg=np.degrees(rad), **evaluate(preds, rel))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["C3", "C3W", "C4", "C5"],
                   choices=("C3", "C3W", "C4", "C5"))
    args = p.parse_args()
    setup()
    cv2.setRNGSeed(0)
    packets, _ = pairs(args.root)
    base = read(args.base)
    for name in args.arms:
        out = args.folder/name
        out.mkdir(parents=True, exist_ok=False)
        rows, events, amendments = replay(args.root, packets, base, name)
        save(out/"track.csv", rows)
        save(out/"events.csv", events)
        if amendments:
            save(out/"revisions.csv", amendments)
        result = metrics(args.root, rows, name)
        save(out/"metrics.csv", [result])
        print(name, result, flush=True)


if __name__ == "__main__":
    main()
