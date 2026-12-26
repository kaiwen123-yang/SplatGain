"""Run sensor tracking first. Supply external poses in a separate geometry-only lane."""
from pathlib import Path
import json
import time
import os
import cv2
import sys
import numpy as np
from experiments.eth_data import ROOT,PUB,FILES,Video,track,trace,read,publish,digest,VIEWS
from experiments.v3w_recover import extrapolate
from splatgain.v3w_direct import pyramid,align


def estimate(video):
    prior,reference = np.eye(4),None
    motion,interval = np.eye(4),.035
    previous = None
    poses,diagnostic = {},[]
    for i,t in enumerate(video.times):
        if i%8==4:
            continue
        rgb,z = video.read(i)
        current = pyramid(rgb.astype("f")/255.,z.astype("f")/5000.,video.K)
        accepted = True
        info = dict(status="origin")
        if reference is not None:
            seed = extrapolate(motion,(t-previous)/interval)
            step,info = align(reference,current,seed)
            if step is None:
                step,info = align(reference,current,np.eye(4))
                if step is not None:
                    info["status"] = "restart"
            accepted = step is not None
            if accepted:
                prior = prior@np.linalg.inv(step)
                motion,interval = step,t-previous
        if accepted:
            poses[i] = prior.copy()
            previous = t
            reference = current
        diagnostic.append(dict(index=i,accepted=int(accepted),status=info["status"],
                         **{k:info.get(k,"") for k in ("overlap","score","plane","color","min_ratio")}))
        if i%200==0:
            print(video.name,i,len(poses),flush=True)
    return poses,diagnostic


def store(video,mode):
    name = video.name
    d = ROOT/mode
    for p in ("tracks","reports","external","maps","scores"):
        (d/p).mkdir(exist_ok=True,parents=True)
    src = d/"reports"/(name+".csv")
    if src.is_file():
        track(video,mode)
        return
    start = time.monotonic()
    if mode=="sensor":
        poses,diagnostic = estimate(video)
        assert not (set(poses)&set(video.queries))
        publish(d/"reports",name+"_events",diagnostic)
    elif mode=="known":
        supplied = video.truth()
        first = next(i for i in video.writes if i in supplied)
        origin = np.linalg.inv(supplied[first])
        poses = {i:origin@supplied[i] for i in video.writes if i in supplied}
    else:
        raise ValueError(mode)
    elapsed = time.monotonic()-start
    accepted = [i for i in video.writes if i in poses]
    rows = [dict(index=i,time=video.times[i],T_wc=json.dumps(poses[i].tolist(),separators=(",",":"))
                 if i in poses else "") for i in video.writes]
    publish(d/"tracks",name,rows)
    _,_,sensor = video.mapping(accepted)
    record = dict(scene=name,mode=mode,frames=len(video.times),scheduled=len(video.writes),
                  written=len(accepted),missing=len(video.writes)-len(accepted),
                  queries=len(video.queries),sensor=sensor,track=digest(trace(name,mode)),
                  mono=video.component_sha[0],rgbd=video.component_sha[1],
                  localization_s=elapsed,localized_nonquery=len(poses) if mode=="sensor" else "")
    publish(d/"reports",name,[record])
    print(record,flush=True)


def run(s):
    v = Video(s)
    try:
        store(v,"sensor")
        store(v,"known")
        reference = v.truth()
        rows = []
        for mode in VIEWS:
            poses,h = track(v,mode)
            common = sorted(set(poses)&set(reference))
            T0 = poses[common[0]]@np.linalg.inv(reference[common[0]])
            delta = np.array([np.linalg.inv(T0@reference[i])@poses[i] for i in common])
            trans = np.linalg.norm(delta[:,:3,3],axis=1)
            rot = np.rad2deg(np.arccos(np.clip((np.trace(delta[:,:3,:3],axis1=1,axis2=2)-1.)*.5,-1.,1.)))
            rows.append(dict(**h,common=len(common),no_reference=sum(i not in reference for i in v.queries),
                        anchored_rmse_cm=100.*float(np.mean(trans**2)**.5),anchored_median_deg=float(np.median(rot)),
                        height=v.shape[0],width=v.shape[1]))
        publish(PUB,s+"_tracks",rows)
    finally:
        v.close()


if __name__=="__main__":
    cv2.setNumThreads(1)
    run(sys.argv[1])
