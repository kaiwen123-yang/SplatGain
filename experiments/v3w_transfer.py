"""Admit two public stress sequences with unchanged sensor clocks. No call to poses here."""
import os
import time
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import torch

from experiments.v3v_poses import build
from experiments.v3v_smooth import regularize
from experiments.v3l_external import run as external
from experiments.v3w_data import DOMAIN, EXTRA, PUB, verify_track, pairs, role, publish, read, digest
from splatgain.stream import read_frames, wide_match
from splatgain.odometry import Tracker, Observation

BASE = DOMAIN["transfer"]


def prepare(s):
    if s not in EXTRA:
        raise ValueError("unexpected sequence")
    info = json.loads((BASE/(s+".json")).read_text())
    print(info,flush=True)
    path = BASE/"data"/("rgbd_dataset_freiburg"+s)
    seq,_ = pairs(path)
    assert len(seq)==info["pairs"]
    raw, revised = BASE/"prior",BASE/"revised"
    for d in (BASE,raw,revised):
        for f in ("tracks","reports","maps","external","scores"):
            (d/f).mkdir(exist_ok=True,parents=True)
        if not (d/"data").exists():
            (d/"data").symlink_to(BASE/"data")
        assert (d/"data").samefile(BASE/"data")
    if (BASE/"reports"/(s+".csv")).is_file():
        rec, = read(BASE/"reports"/(s+".csv"))
        assert rec["track"]==digest(BASE/"tracks"/(s+".csv"))
        return
    start = time.perf_counter()
    tracker = Tracker()
    rows = []
    for i,(t,dt,line) in enumerate(seq):
        if role(i,40)=="query":
            continue
        fr = next(read_frames([line],path))
        obs = Observation.from_rgbd(t,fr.K,fr.rgb,fr.depth)
        pose, report = tracker.push(obs)
        status = report["status"]
        if pose is None and tracker.reference is not None:
            motion,_ = wide_match(tracker.reference,obs)
            if motion is not None:
                pose = tracker.pose@np.linalg.inv(motion)
                tracker.pose,tracker.reference,status = pose.copy(),obs,"wide"
        rows.append(dict(index=i,rgb_time=t,depth_time=dt,status=status,
                         T_wc="" if pose is None else json.dumps(pose.tolist(),separators=(",",":"))))
        if i%250==0:
            print(s,i,status,flush=True)
    publish(raw/"tracks",s,rows)
    priors = verify_track(seq,rows)
    found = sorted(i for i in priors if i%8==0)
    if not found or found[0]!=0 or len(found)<3:
        raise ValueError(("unusable initial path",s,len(found)))
    before = time.perf_counter()
    build(s,source=raw,alt=revised,gauge=0)
    fit = verify_track(seq,read(revised/"tracks"/(s+".csv")))
    assert sorted(fit)==sorted(priors)
    A = np.stack([priors[k] for k in found])
    B = np.stack([fit[k] for k in found])
    final = regularize(A,B,found,4.,0)
    assert np.allclose(final[0],np.eye(4))
    bykey = dict(zip(found,final,strict=True))
    out = []
    for r in rows:
        if r["index"] in bykey:
            r = dict(r,T_wc=json.dumps(bykey[r["index"]].tolist(),separators=(",",":")))
        out.append(r)
    publish(BASE/"tracks",s,out)
    assert sorted(verify_track(seq,out))==sorted(fit)
    receipt = dict(**info,nonquery=len(rows),localized=len(priors),wide=sum(r["status"]=="wide" for r in rows),
                   planned=len(seq[::8]),writes=len(found),failed=len(seq[::8])-len(found),
                   track=digest(BASE/"tracks"/(s+".csv")),original=digest(raw/"tracks"/(s+".csv")),
                   revised=digest(revised/"tracks"/(s+".csv")),front_s=before-start,graph_s=time.perf_counter()-before)
    publish(BASE/"reports",s,[receipt])
    print(receipt,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    s = sys.argv[1]
    if sys.argv[2]=="prepare":
        prepare(s)
    elif sys.argv[2]=="external" and s in EXTRA:
        external(BASE,Path(os.environ["GOENV"]),s)
    else:
        raise ValueError("unsupported action")
