"""Recompose sensor-only motions from two sealed traces. Exploratory after inspection.

At a keyframe compare its direct link with the chained adjacent motion from
the same anchor. Never use a later timestamp, image score or pose label in this
decision. This replay applies only to a relative tracker independent of the map.
"""
from pathlib import Path
from argparse import ArgumentParser
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_tum_map import run, setup, verify_track
from experiments.v3_tum_report import pool
from splatgain.v3.trajectory import evaluate
from splatgain.v3.tum import pairs, poses


def difference(A,B):
    D = np.linalg.solve(A,B)
    return (float(np.linalg.norm(D[:3,3])),
            float(np.arccos(np.clip((np.trace(D[:3,:3])-1.)*.5,-1.,1.))))


def combine(base, key, stamps):
    if sorted(base)!=sorted(key) or min(base)!=0 or sorted(stamps)!=sorted(base):
        raise ValueError("this diagnostic requires complete paired accepted poses")
    previous = anchor = 0
    track, decisions = {0:base[0].copy()},[]
    for i in sorted(base)[1:]:
        track[i] = track[previous] @ np.linalg.solve(base[previous],base[i])
        if i%8==0:
            if stamps[i]=="keyframe":
                chained = np.linalg.solve(base[anchor],base[i])
                direct = np.linalg.solve(key[anchor],key[i])
                m,rad = difference(chained,direct)
                accept = m<=.02 and rad<=np.pi/180
                if accept:
                    track[i] = track[anchor] @ direct
                decisions.append(dict(index=i,anchor=anchor,delta_mm=m*1000,
                                      delta_deg=np.degrees(rad),accepted=int(accept)))
            anchor = i
        previous = i
    return track,decisions


def trial(root, folder, scene):
    packets, _ = pairs(root)
    a,b = [read(folder/f"{scene}_{name}/track.csv") for name in ("40","kf")]
    raw, direct = [verify_track(packets,r) for r in (a,b)]
    track,changes = combine(raw,direct,{int(r["index"]):r["status"] for r in b})
    out = folder/f"{scene}_guard"
    out.mkdir(exist_ok=False)
    save(out/"links.csv",changes)
    save(out/"track.csv",[dict(r,T_wc=json.dumps(track[int(r["index"])].tolist(),separators=(",",":")),
                                 status="recomposed") for r in a])
    truth = poses(root,[float(r["rgb_time"]) for r in a])
    have = {packets[i][0]:v for i,v in track.items()}
    metrics = evaluate([have[t] for t in truth],list(truth.values()))
    save(out/"metrics.csv",[dict(scene=scene,links=len(changes),accepted=sum(r["accepted"] for r in changes),
                                 references=len(truth),**metrics)])
    frames,scores = run(root,"tracked",out/"track.csv")
    save(out/"frames.csv",frames)
    save(out/"scores.csv",scores)
    save(out/"mapping.csv",[dict(scene=scene,mode="guard",clock=c,attempts=len(frames),
              integrated=sum(int(r["integrated"]) for r in frames),last_points=frames[-1]["points"],
              **pool([r for r in scores if r["clock"]==c])) for c in ("arrival","final")])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("scene",choices=("xyz","desk"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    args = p.parse_args()
    setup()
    trial(args.root/f"rgbd_dataset_freiburg1_{args.scene}",args.folder,args.scene)
