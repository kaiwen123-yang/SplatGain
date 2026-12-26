"""Freeze and evaluate two floor-specific hypotheses only on the wheeled Pioneer recording."""
import json
import sys
from pathlib import Path
import os
import torch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3x_register import ROOT, PUB, frames, sensors, read, publish, digest, pairs, poses, verify_track, evaluate
from splatgain.v3x_floor import basis,project,refine

SCENE = "2_pioneer_slam3"
MODES = ("planar","planar_fit")


def build():
    source = ROOT/"joint"
    folder = source/"data"/("rgbd_dataset_freiburg"+SCENE)
    traj = source/"tracks"/(SCENE+".csv")
    raw,meta = frames(folder,traj)
    rows = read(traj)
    keys = [int(r["index"]) for r in rows if r["T_wc"] and int(r["index"])%8==0]
    assert len(keys)==277 and keys[0]==0
    data = sensors(raw)
    axes,report = basis(raw[2],data.xyz.cpu().numpy(),data.normal.cpu().numpy(),data.smooth.cpu().numpy())
    print("estimated from floor",report,flush=True)
    flat = project(raw[2],axes)
    refined,log = refine(data,keys,flat,axes)
    snapshots = {}
    for arm,array in zip(MODES,(flat,refined),strict=True):
        base = ROOT/arm
        for child in ("tracks","scores","external","maps","records"):
            (base/child).mkdir(parents=True,exist_ok=True)
        if not (base/"data").exists():
            (base/"data").symlink_to(source/"data")
        assert (base/"data").samefile(source/"data")
        by_id = dict(zip(keys,array,strict=True))
        out = [dict(r,T_wc=json.dumps(by_id[int(r["index"])].tolist(),separators=(",",":")))
               if int(r["index"]) in by_id else r for r in rows]
        publish(base/"tracks",SCENE,out)
        snapshots[arm] = digest(base/"tracks"/(SCENE+".csv"))
    publish(PUB,"floor_trace",log)
    # Only now associate the already sealed camera streams to available mocap poses.
    seq,_ = pairs(folder)
    ref = poses(folder,[v[0] for v in seq])
    ids = [i for i in keys if seq[i][0] in ref]
    results = []
    for name in MODES:
        file = ROOT/name/"tracks"/(SCENE+".csv")
        assert snapshots[name] == digest(file)
        poses_ = verify_track(seq,read(file))
        A = np.array([poses_[k] for k in ids])
        B = np.array([ref[seq[k][0]] for k in ids])
        B = (A[0]@np.linalg.inv(B[0]))@B
        shift = np.linalg.norm(A[:,:3,3]-B[:,:3,3],axis=-1)
        angle = np.rad2deg(Rotation.from_matrix(A[:,:3,:3]@B[:,:3,:3].transpose(0,2,1)).magnitude())
        result = dict(arm=name,sha=snapshots[name],matched=len(ids),**evaluate(A,B),
                      median_m=np.median(shift),p90_m=np.percentile(shift,90),
                      median_deg=np.median(angle),p90_deg=np.percentile(angle,90),**report)
        results.append(result)
        print(result,flush=True)
    publish(PUB,"floor",results)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    build()
