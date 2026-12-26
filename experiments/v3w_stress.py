"""Stress support for two new TUM trajectories, preserving the failure and the recovery separately."""
import os
import sys
import time
import json
from pathlib import Path
import tempfile

import torch
import cv2
import numpy as np

from experiments.v3w_data import (BASE, DOMAIN, EXTRA, PUB, digest, read, pairs, role, publish,
                                  directory, verify_track)
from experiments.v3w_deploy import deploy, ALL
from experiments.v3w_quality import evaluate as score_wide
from experiments.v3v_writer import transaction, save, checkpoint, append, SeedMap, Origins, Ledger, camera
from experiments.v3o_controls import metric
from experiments.v3l_score import evaluate, query_list
from experiments.v3p_eval import mask
from experiments.s7_cross import low
from splatgain.stream import read_frames
from splatgain.v3.tum import poses
from splatgain.v3.trajectory import evaluate as tracking


def sequence(folder,s):
    path = folder/"data"/("rgbd_dataset_freiburg"+s)
    pairs_all,_ = pairs(path)
    track = verify_track(pairs_all,read(folder/"tracks"/(s+".csv")))
    ids = sorted(k for k in track if k%8==0)
    assert all(role(k,40)=="sensor" for k in ids)
    return {i:low(next(read_frames([pairs_all[i][-1]],path)),track[i]) for i in ids}


def direct(folder,s,arm):
    out = folder/"maps"/s/(arm+"_0")
    out.parent.mkdir(exist_ok=True,parents=True)
    if (out/"sealed.csv").is_file():
        r, = read(out/"sealed.csv")
        assert SeedMap.load(out/"map.npz").fingerprint==r["output_sha"]
        return
    stamp = digest(folder/"tracks"/(s+".csv"))
    frames = sequence(folder,s)
    ids = list(frames)
    start = time.monotonic()
    state = SeedMap(max_additions=3072)
    ledger,book = Ledger(),Origins()
    events = []
    for t,i in enumerate(ids):
        f = frames[i]
        if arm=="fusion":
            state.update(f)
            continue
        if t and t%2==0:
            continue
        old = state
        state = append(state,ledger,book,i,f)
        if not t:
            prev = f
            continue
        mid = frames[ids[t+1]] if t+1<len(ids) else None
        end = frames[ids[t+2]] if t+2<len(ids) else None
        state,record,_,_,edit = transaction(old,state,book,ledger,f,prev,mid,end,None,"anchor")
        assert i==record["index"]
        events.append(record)
        if mid is not None:
            prev = camera(mid,edit["delta"])
            state = append(state,ledger,book,ids[t+1],prev)
    seconds = time.monotonic()-start
    assert state.frames == len(frames)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp)
        checkpoint(d/"map.npz",state)
        if events:
            save(d/"events.csv",events)
        r = dict(scene=s,arm=arm,seed=0,track_sha=stamp,output_sha=state.fingerprint,
                 writes=state.frames,points=len(state.counts),seconds=seconds)
        assert SeedMap.load(d/"map.npz").fingerprint==state.fingerprint
        save(d/"sealed.csv",[r])
        (d/"done.json").write_text(json.dumps(r))
        d.rename(out)
    print(s,arm,state.frames,len(state.counts),seconds,flush=True)


def sealed(folder,s,arms):
    for a in arms:
        d = folder/"external"/s if a=="go" else folder/"maps"/s/(a+"_0")
        assert (d/("verified.csv" if a=="go" else "sealed.csv")).is_file()


def evaluate_trajectory(folder,s):
    path = folder/"data"/("rgbd_dataset_freiburg"+s)
    frame,_ = pairs(path)
    ref = poses(path,[r[0] for r in frame])
    row = []
    for stage in ("prior","revised","final"):
        d = folder if stage=="final" else folder/stage
        t = verify_track(frame,read(d/"tracks"/(s+".csv")))
        valid = [k for k in sorted(t) if k%8==0 and frame[k][0] in ref]
        x = np.stack([t[k] for k in valid])
        y = np.stack([ref[frame[k][0]] for k in valid])
        error = tracking(x,y) if len(valid)>1 else {}
        row.append(dict(scene=s,run=folder.name,stage=stage,span=len(frame),attempted=len(frame[::8]),
                        written=sum(k%8==0 for k in t),available=len(valid),first=valid[0],last=valid[-1],
                        **error))
    return row


def run(name,s):
    if name not in ("transfer","recovered") or s not in EXTRA:
        raise ValueError("unknown stress run")
    folder = BASE/name
    os.chdir(folder)
    # A worker serves a single run. Query caches never span camera conventions.
    DOMAIN["transfer"] = folder
    tag = "" if name=="transfer" else "recovered_"
    controls = ["go","fusion","anchor"]
    for a in ("fusion","anchor"):
        direct(folder,s,a)
    sealed(folder,s,controls)
    deploy("transfer",s,ALL,tag=tag)
    trajectory = evaluate_trajectory(folder,s)
    publish(PUB,f"{name}_{s}_trajectory",trajectory)
    results = []
    model = metric()
    for a in controls:
        d = folder/"external"/s if a=="go" else folder/"maps"/s/(a+"_0")
        out = folder/f"scores/{s}/{a}_0"
        out.mkdir(parents=True,exist_ok=True)
        if not (out/"summary.csv").exists():
            evaluate(s,a,0,d,out,model,save_views=False)
        if not (out/"correct.bin").exists():
            mask(s,d,out)
        r, = read(out/"summary.csv")
        results.append(r)
    for a in ALL:
        score_wide("transfer",s,tag+a,model)
        r, = read(directory("transfer",s,tag+a)/"quality.csv")
        results.append(r)
    for field in ("track","views","planned","valid","missing"):
        assert len({r[field] for r in results})==1
    expected = [(int(r["index"]),int(r["valid"])) for r in read(folder/f"scores/{s}/go_0/per_view.csv")]
    for a in ALL:
        path = directory("transfer",s,tag+a)
        assert [(int(r["index"]),int(r["valid"])) for r in read(path/"views.csv")]==expected
    original, = read(folder/f"external/{s}/verified.csv")
    assert original["track"]==results[0]["track"]
    out = []
    for r in results:
        out.append(dict(run=name,scene=s,available=int(original["writes"]),scheduled=int(original["planned"]),
                        **{field:r[field] for field in ("arm","points","views","planned","missing","valid","track","map_sha",
                          "mae_cm","capped_cm","ok2_pct","ok5_pct","ok10_pct","edge10_pct","miss_pct","close_pct",
                          "psnr","ssim","lpips")}))
    publish(PUB,f"{name}_{s}_quality",out)
    print("finished",name,s,flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.082)
    run(sys.argv[1],sys.argv[2])
