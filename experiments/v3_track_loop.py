"""C7 repeated-place verification. Preserve the C5 causal trajectory as a control.

Optional probes hide the local pose at selected keyframes, use prior history
only for recovery, and do not change the main sequence or main denominators.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import setup
from experiments.s9_report import read, save
from experiments.v3_track import dump, metrics, rectangular
from experiments.v3_tum_map import verify_track
from splatgain.odometry import Observation
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, poses
from splatgain.v3_track import change
from splatgain.v3_track_loop import Record, descriptor, relocalize


def replay(root, source, probes):
    packets, _ = pairs(root)
    rows = read(source/"C5"/"track.csv")
    estimates = verify_track(packets, rows)

    @lru_cache(maxsize=8)
    def load(i):
        sensor = next(read_frames([packets[i][2]], root))
        return Observation.from_rgbd(sensor.time, sensor.K, sensor.rgb, sensor.depth)

    reports, trials, records = [], [], []
    correction = np.eye(4)
    for r in rows:
        i = int(r["index"])
        prior = correction @ estimates[i] if i in estimates else None
        pose = prior
        if i % 8 == 0 or prior is None:
            obs = load(i)
            if i and (i % 16 == 0 or prior is None):
                proposed, events = relocalize(records, i, obs, load, prior, force=prior is None)
                reports.extend(events or [dict(index=i, status="empty")])
                if proposed is not None:
                    pose = proposed
                    if prior is not None:
                        correction = pose @ np.linalg.inv(estimates[i])
                    r["status"] = "closure" if prior is not None else "recovered"
            if i in probes:
                trial, events = relocalize(records, i, obs, load, force=True)
                trials.append(dict(index=i, proposals=len(events), result="accepted" if trial is not None else "lost",
                                   T_wc=dump(trial) if trial is not None else ""))
            if pose is not None and i % 8 == 0:
                records.append(Record(i, descriptor(obs), pose))
                records = records[-256:]
        r.update(prior=dump(prior) if prior is not None else "",
                 T_wc=dump(pose) if pose is not None else "",
                 propagated=dump(pose) if pose is not None else "")
    return rows, rectangular(reports), trials


def postcheck(root, rows, reports, trials):
    truth = poses(root, [float(r["rgb_time"]) for r in rows])
    truth = {int(r["index"]): truth[float(r["rgb_time"])] for r in rows if float(r["rgb_time"]) in truth}
    allposes = {int(r["index"]): np.asarray(json.loads(r["T_wc"])) for r in rows if r["T_wc"]}
    for row in reports:
        if row["status"] not in ("accepted", "support"):
            continue
        a, i = row["anchor"], row["index"]
        if a in truth and i in truth:
            ref = np.linalg.solve(truth[a], truth[i])
            est = np.linalg.solve(allposes[a], allposes[i])
            m, r = change(ref, est)
            row.update(error_m=m, error_deg=np.degrees(r), wrong=int(m > .10 or np.degrees(r) > 5.))
    first = min(set(truth) & set(allposes), default=None)
    for trial in trials:
        value = trial.pop("T_wc")
        i = trial["index"]
        if value and first is not None and i in truth:
            current = np.linalg.solve(allposes[first], np.asarray(json.loads(value)))
            m, r = change(np.linalg.solve(truth[first], truth[i]), current)
            trial.update(first_m=m, first_deg=np.degrees(r))
    return rectangular(reports), rectangular(trials)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--probes", type=int, nargs="*", default=[32, 160, 320, 400, 480])
    args = p.parse_args()
    setup()
    cv2.setRNGSeed(0)
    out = args.source/"C7"
    out.mkdir(exist_ok=False)
    rows, reports, trials = replay(args.root, args.source, args.probes)
    save(out/"track.csv", rows)
    reports, trials = postcheck(args.root, rows, reports, trials)
    if reports:
        save(out/"events.csv", reports)
    if trials:
        save(out/"probes.csv", trials)
    scores = dict(**metrics(args.root, rows, "C7"),
                  closed=sum(r["status"] == "closure" for r in rows),
                  recovered=sum(r["status"] == "recovered" for r in rows))
    save(out/"metrics.csv", [scores])
    print(scores)
