"""R0. Insert a three-sensor RGB-D fallback after C0's LK and SIFT both reject.

The complete sensor loop reruns from the first packet. Failed registrations
never advance their reference or consume a held-out frame.
"""
import argparse
from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import setup
from experiments.s9_report import save
from experiments.v3_track import dump, metrics, rectangular
from splatgain.odometry import Observation, Tracker
from splatgain.stream import read_frames, wide_match
from splatgain.v3.tum import pairs, role
from splatgain.v3_track import predict, register_window, sample


def fallback(accepted, obs):
    if len(accepted) < 3:
        return None, dict(status="no_history")
    states = [(old.time, pose) for _, old, pose in accepted]
    velocity = predict(states, obs.time)
    if velocity is None:
        return None, dict(status="gap")
    check, *sources = accepted
    held = sample(check[1], check[2], check[0])
    clouds = [sample(old, pose, key, step=8) for key, old, pose in sources]
    proposal, detail = register_window(clouds, obs, velocity, None, held)
    return (proposal if detail["status"] == "accept" else None), detail


def run(root, holdout=40):
    accepted = deque(maxlen=3)
    packets, _ = pairs(root)
    tracker = Tracker()
    rows, events = [], []
    for i, (t, d, line) in enumerate(packets):
        if role(i, holdout) == "query":
            continue
        frame = next(read_frames([line], root))
        obs = Observation.from_rgbd(t, frame.K, frame.rgb, frame.depth)
        pose, detail = tracker.push(obs)
        status = detail["status"]
        if pose is None and tracker.reference is not None:
            link, wide = wide_match(tracker.reference, obs)
            if link is not None:
                pose = tracker.pose @ np.linalg.inv(link)
                status = "wide"
                attempt = dict(status="unused")
            else:
                pose, attempt = fallback(accepted, obs)
                status = "recovered" if pose is not None else "lost"
            events.append(dict(index=i, previous=accepted[-1][0], local=detail["status"],
                               median_px=detail.get("median_px", ""), n_local=detail["inliers"],
                               wide=wide["status"], n_wide=wide["inliers"], final=status, **attempt))
            if pose is not None:
                tracker.pose, tracker.reference = pose.copy(), obs
        if pose is not None:
            accepted.append((i, obs, pose))
        rows.append(dict(index=i, rgb_time=t, depth_time=d, status=status,
                         T_wc="" if pose is None else dump(pose)))
    return rows, rectangular(events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--holdout", choices=(0, 40), type=int, default=40)
    args = parser.parse_args()
    setup()
    cv2.setRNGSeed(0)
    args.folder.mkdir(parents=True, exist_ok=False)
    rows, events = run(args.root, args.holdout)
    save(args.folder/"track.csv", rows)
    if events:
        save(args.folder/"events.csv", events)
    result = dict(**metrics(args.root, rows, "R0"), holdout=args.holdout,
                  recovered=sum(r["status"] == "recovered" for r in rows))
    save(args.folder/"metrics.csv", [result])
    print(result)
