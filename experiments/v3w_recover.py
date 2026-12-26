"""Independent post-hoc dense trajectory study. Never overwrite the original stress test."""
from pathlib import Path
import time
import os
import json
import sys
import cv2
import torch
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3v_poses import build
from experiments.v3v_smooth import regularize
from experiments.v3l_external import run as external
from experiments.v3w_data import DOMAIN, EXTRA, PUB, verify_track, pairs, role, publish, read, digest
from splatgain.stream import read_frames
from splatgain.v3w_direct import pyramid, align

RAW = DOMAIN["transfer"]
BASE = RAW.parent / "recovered"


def extrapolate(motion,ratio):
    if not np.isfinite(ratio) or ratio<=0:
        raise ValueError("nonpositive interval")
    f = min(ratio,3.)
    nxt = np.eye(4)
    nxt[:3,:3] = Rotation.from_rotvec(Rotation.from_matrix(motion[:3,:3]).as_rotvec()*f).as_matrix()
    nxt[:3,3] = motion[:3,3]*f
    return nxt


def track(s):
    if s not in EXTRA:
        raise ValueError(s)
    before = time.monotonic()
    raw = BASE/"prior"
    fit = BASE/"revised"
    for d in (BASE,raw,fit):
        for part in ("maps","scores","external","reports","tracks"):
            (d/part).mkdir(exist_ok=True,parents=True)
        if not (d/"data").exists():
            (d/"data").symlink_to(RAW/"data")
        assert (d/"data").samefile(RAW/"data")
    path = BASE/"data"/("rgbd_dataset_freiburg"+s)
    seq,_ = pairs(path)
    stored = raw/"tracks"/(s+".csv")
    if not stored.exists():
        p = np.eye(4)
        reference = None
        motion = np.eye(4)
        last, interval = 0.,.0333
        rows, records = [], []
        for i,(t,dt,line) in enumerate(seq):
            if role(i,40)=="query":
                continue
            fr = next(read_frames([line],path))
            current = pyramid(fr.rgb,fr.depth,fr.K)
            answer, meta = p,dict(status="origin")
            if reference is not None:
                initial = extrapolate(motion,(t-last)/interval)
                delta,meta = align(reference,current,initial)
                if delta is None and not np.array_equal(initial,np.eye(4)):
                    delta,meta = align(reference,current,np.eye(4))
                    if delta is not None:
                        meta["status"] = "restart"
                if delta is not None:
                    p = p @ np.linalg.inv(delta)
                    answer = p
                    motion, interval = delta, t-last
                else:
                    answer = None
            if answer is not None:
                reference = current
                last = t
            rows.append(dict(index=i,rgb_time=t,depth_time=dt,status=meta["status"],
                             T_wc="" if answer is None else json.dumps(p.tolist(),separators=(",",":"))))
            records.append(dict(index=i,**{k:meta.get(k,"") for k in
                        ("status","min_ratio","steps","overlap","score","plane","color")}))
            if i%250==0:
                print(s,i,meta["status"],sum(bool(x["T_wc"]) for x in rows),flush=True)
        publish(raw/"reports",s,records)
        publish(raw/"tracks",s,rows)
    rows = read(stored)
    orig = verify_track(seq,rows)
    ids = sorted(i for i in orig if i%8==0)
    assert len(ids)>=3 and ids[0]==0
    middle = time.monotonic()
    build(s,source=raw,alt=fit,gauge=0)
    revised = verify_track(seq,read(fit/"tracks"/(s+".csv")))
    A = np.stack([orig[k] for k in ids])
    B = np.stack([revised[k] for k in ids])
    updated = regularize(A,B,ids,4.,0)
    book = dict(zip(ids,updated,strict=True))
    out = [dict(r,T_wc=json.dumps(book[int(r["index"])].tolist(),separators=(",",":")))
           if int(r["index"]) in book else r for r in rows]
    assert verify_track(seq,out).keys()==orig.keys()
    publish(BASE/"tracks",s,out)
    telemetry = read(raw/"reports"/(s+".csv"))
    receipt = dict(scene=s,pairs=len(seq),nonquery=len(rows),localized=len(orig),planned=len(seq[::8]),
               writes=len(ids),failed=len(seq[::8])-len(ids),
               restart=sum(r["status"]=="restart" for r in rows),
               weak_directions=sum(bool(r["min_ratio"]) and float(r["min_ratio"])<1.e-5 for r in telemetry),
               raw=digest(stored),track=digest(BASE/"tracks"/(s+".csv")),front_s=middle-before,refine_s=time.monotonic()-middle)
    publish(BASE/"reports",s,[receipt])
    print(receipt,flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cv2.setRNGSeed(0)
    s = sys.argv[1]
    if sys.argv[2]=="prepare":
        track(s)
    elif sys.argv[2]=="external" and s in EXTRA:
        external(BASE,Path(os.environ["GOENV"]),s)
    else:
        raise ValueError("unexpected task")
