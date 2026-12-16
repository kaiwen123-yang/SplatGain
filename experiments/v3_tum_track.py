"""Development replay on TUM. Track every paired sensor packet, then evaluate."""
import argparse
from pathlib import Path
import json
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from splatgain.odometry import Tracker, Observation, register
from splatgain.stream import read_frames, wide_match
from splatgain.v3.tum import role
from splatgain.v3.datasets import pairs, poses
from splatgain.v3.trajectory import evaluate
from experiments.s9_report import save


def run(root, holdout, keyframes=0, *, calibrated=False):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    packets, counts = pairs(root, calibrated=calibrated)
    tracker = Tracker()
    anchor = None
    rows, predictions = [], {}
    for i,(t,d,line) in enumerate(packets):
        if role(i,holdout)=="query":
            continue
        f = next(read_frames([line],root))
        obs = Observation.from_rgbd(t,f.K,f.rgb,f.depth)
        pose, report = tracker.push(obs)
        status = report["status"]
        if pose is None and tracker.reference is not None:
            motion, _ = wide_match(tracker.reference,obs)
            if motion is not None:
                pose = tracker.pose@np.linalg.inv(motion)
                tracker.pose, tracker.reference, status = pose.copy(),obs,"wide"
        # Only change accepted keyframes, never retry with a held-out view.
        # A failed keyframe link preserves the normal frame-to-frame estimate.
        if pose is not None and keyframes and i%keyframes==0:
            if anchor is not None:
                old, prior = anchor
                motion, _ = register(old,obs)
                if motion is not None:
                    pose = prior @ np.linalg.inv(motion)
                    tracker.pose, status = pose.copy(),"keyframe"
            anchor = obs, pose.copy()
        if pose is not None:
            predictions[t] = pose
        rows.append(dict(index=i,rgb_time=t,depth_time=d,status=status,
                         T_wc="" if pose is None else json.dumps(pose.tolist(),separators=(",",":"))))
    reference = poses(root,predictions)
    metrics = evaluate([predictions[t] for t in reference],list(reference.values())) if len(reference)>1 else {}
    result = dict(sequence=root.name,holdout=holdout,**counts,attempted=len(rows),
                  accepted=len(predictions),wide=sum(r["status"]=="wide" for r in rows),
                  references=len(reference),**metrics)
    if keyframes:
        result.update(interval=keyframes,links=sum(r["status"]=="keyframe" for r in rows))
    return rows,result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--holdout",type=int,choices=(0,40),default=0)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--keyframes",type=int,choices=(0,8),default=0)
    a = p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    rows,result = run(a.root,a.holdout,a.keyframes)
    save(a.folder/"track.csv",rows)
    save(a.folder/"metrics.csv",[result])
    print(result)
