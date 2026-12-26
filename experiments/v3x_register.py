"""An additional geometric test after the two transfer failures. No alignment to query truth."""
from pathlib import Path
import time
import sys
import os
import json

import torch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3w_data import BASE, EXTRA, pairs, verify_track, read, publish, digest
from splatgain.v3x_map import frames, sensors
from splatgain.v3x_register import fit
from splatgain.v3.trajectory import evaluate
from splatgain.v3.tum import poses

PUB = Path(__file__).resolve().parents[1]/"results/v3x"
SRC = BASE/"recovered"
ROOT = BASE/"dense_fit"


def build(s):
    assert s in EXTRA
    root = SRC/"data"/("rgbd_dataset_freiburg"+s)
    path = SRC/"tracks"/(s+".csv")
    raw,meta = frames(root,path)
    rows = read(path)
    keys = [int(r["index"]) for r in rows if r["T_wc"] and int(r["index"])%8==0]
    before = raw[2]
    obs = sensors(raw)
    logs = []
    for arm,ratio in (("depth",0.),("joint",.5)):
        dst = ROOT/arm
        for folder in ("tracks","external","maps","scores","records"):
            (dst/folder).mkdir(exist_ok=True,parents=True)
        if not (dst/"data").exists():
            (dst/"data").symlink_to(SRC/"data")
        assert (dst/"data").samefile(SRC/"data")
        torch.cuda.synchronize()
        start = time.perf_counter()
        P,log = fit(obs,keys,iterations=10,photo=ratio)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        # Same evaluation gauge as the previously generated track.
        gauge = keys.index(8 if s=="3_cabinet" else 0)
        P = before[gauge] @ np.linalg.inv(P[gauge]) @ P
        P[gauge] = before[gauge]
        assert np.isfinite(P).all() and np.allclose(np.linalg.det(P[:,:3,:3]),1.,atol=1.e-5)
        output = {}
        for i,T in zip(keys,P,strict=True):
            output[i] = json.dumps(T.tolist(),separators=(",",":"))
        commit = [dict(r,T_wc=output[int(r["index"])]) if int(r["index"]) in output else r for r in rows]
        publish(dst/"tracks",s,commit)
        logs.extend([dict(scene=s,arm=arm,elapsed_s=elapsed,**q) for q in log])
        print(s,arm,elapsed,log[-1],flush=True)
    publish(PUB,"registration_"+s,logs)


def check():
    results = []
    for s in EXTRA:
        path = SRC/"data"/("rgbd_dataset_freiburg"+s)
        seq,_ = pairs(path)
        refs = poses(path,[r[0] for r in seq])
        common = None
        for arm in ("before","depth","joint"):
            root = SRC if arm=="before" else ROOT/arm
            track = root/"tracks"/(s+".csv")
            estimates = verify_track(seq,read(track))
            valid = [i for i in sorted(estimates) if i%8==0 and seq[i][0] in refs]
            if common is None:
                common = valid
            assert common==valid
            A = np.stack([estimates[k] for k in valid])
            B = np.stack([refs[seq[k][0]] for k in valid])
            B = A[0]@np.linalg.inv(B[0])@B
            degrees = np.rad2deg(Rotation.from_matrix(A[:,:3,:3]@B[:,:3,:3].transpose(0,2,1)).magnitude())
            shift = np.linalg.norm(A[:,:3,3]-B[:,:3,3],axis=1)
            row = dict(scene=s,arm=arm,matched=len(A),**evaluate(A,B),
                median_deg=np.median(degrees),p90_deg=np.percentile(degrees,90),median_m=np.median(shift),
                p90_m=np.percentile(shift,90),sha=digest(track))
            results.append(row)
            print(row,flush=True)
    publish(PUB,"registration",results)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    if sys.argv[1]=="check":
        check()
    else:
        build(sys.argv[1])
