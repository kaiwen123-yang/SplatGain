"""Read every pose exported by the independently executed GS integrator."""
from pathlib import Path
import csv
import os
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.eth_retry import folder
from experiments.eth_data import FILES,VIEWS,PUB,digest,publish,read


def entries(path):
    with path.open() as f:
        stream = csv.reader(f)
        next(stream)
        rows = [r for r in stream if r]
    stamps = np.array([int(r[0]) for r in rows],dtype=np.int64)
    geometry = np.array([list(map(float,r[1:8])) for r in rows])
    return stamps,geometry


def compare(requested,used):
    t,p = entries(requested)
    u,q = entries(used)
    if not (len(t)>0 and len(t)==len(u) and np.all(t[1:]>t[:-1])):
        raise ValueError("wrong number or order of input frames")
    if not (u==t).all():
        raise ValueError("different camera timestamps")
    distance = np.linalg.norm(p[:,:3]-q[:,:3],axis=1)
    angular = (Rotation.from_quat(p[:,3:]).inv()*Rotation.from_quat(q[:,3:])).magnitude()
    if not (np.isfinite(angular).all() and np.isfinite(distance).all()):
        raise ValueError("invalid pose")
    return dict(rows=len(t),clock_exact=1,max_m=float(distance.max()),max_rad=float(angular.max()),
                input_sha=digest(requested),export_sha=digest(used))


def check(s,mode):
    receipt = read(PUB/f"{s}_{mode}_attempts.csv")[-1]
    if int(receipt["accepted"])==0:
        return None
    d = folder(mode,receipt["variant"])/"external"/s
    values = compare(d/"mav0/gt_trajectory.csv",d/"goRun/gt_trajectory.csv-gs.csv")
    assert values["rows"]==int(receipt["writes"])
    row = dict(scene=s,mode=mode,variant=receipt["variant"],**values)
    print(row,flush=True)
    return row


if __name__=="__main__":
    if len(sys.argv)==1:
        records = [check(s,mode) for s in FILES for mode in VIEWS]
        publish(PUB,"integrator_poses",[x for x in records if x is not None])
    else:
        for s in sys.argv[1:]:
            for key in VIEWS:
                check(s,key)
