"""Verify the camera-coordinate recursion on sealed real trajectories, offline."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.s9_report import JOINT, PRE, ROOMS, read, save


def check(path, room, methods):
    data = read(path)
    ref = {int(r["step"]):np.array(json.loads(r["raw_pose"])) for r in data if r["arm"]=="standard"}
    if len(data)!=len(methods)*len(ref):
        raise ValueError("unexpected sample count")
    for arm in methods:
        rows = [r for r in data if r["arm"]==arm]
        if [int(r["step"]) for r in rows]!=sorted(ref):
            raise ValueError("clock mismatch")
        offset = np.eye(4)
        worst = handoff = 0.
        for r in rows:
            if r["room"]!=room:
                raise ValueError("room mismatch")
            t = int(r["step"])
            raw, write, anchor = (np.array(json.loads(r[k+"_pose"])) for k in ("raw","write","anchor"))
            if not np.isfinite([raw,write,anchor]).all():
                raise ValueError("invalid pose")
            predicted = offset @ ref[t]
            error = np.max(np.abs(raw-predicted))
            worst = max(worst, float(error))
            forward = arm.endswith("_pass")
            handoff = max(handoff, float(np.max(np.abs(anchor-(write if forward else raw)))))
            if forward:
                offset = (write @ np.linalg.inv(raw)) @ offset
        if worst>1.e-8 or handoff>1.e-12:
            raise ValueError(f"unexpected odometry or anchor change {room}/{arm} {worst} {handoff}")
        selected = [r for r in rows if int(r["step"])%3==2]
        result = dict(room=room,arm=arm,samples=len(rows),decisions=len(selected),
                      propagation_max=worst,handoff_max=handoff)
        for k in ("write_mm","write_mrad","anchor_mm","anchor_mrad"):
            result["batch_mean_"+k]=round(float(np.mean([float(r[k]) for r in selected])),7)
            result["last_"+k]=round(float(selected[-1][k]),7)
        yield result


def audit(folder):
    records = []
    for room in ROOMS:
        for prefix, methods in (("", JOINT), ("prealign_", PRE)):
            for r in check(folder/f"{prefix}events_{room}.csv",room,methods):
                records.append(dict(family=prefix.rstrip("_") or "joint",**r))
    return records


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s9")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    save(args.output,audit(args.source))
