"""Evaluate complete persistent trajectories at unchanged write times and held cameras."""
from statistics import mean
from collections import Counter
from pathlib import Path
import time
import os
import sys
import numpy as np
import torch
import cv2

from experiments.v3aa_train import (ROOT,PUB,KINDS,SEEDS,TRAIN,DEV,analytic,initialize,commit,
               load,read,publish,digest,restore,signature,sensor,propose,evidence)
from experiments.v3z_bound import compare_poses,ROOT as PREVIOUS
from experiments.v3x_compare import refine,encode,readout,metric,DOMAIN,SUMMARY,paired
from splatgain.v3aa_interaction import Interaction

INTERVENTIONS = ("blank","shift","inverse","blind","sequential")
ANALYTIC = ("direct","sensor")
METHODS = (*KINDS,*INTERVENTIONS,"first")
REG = ("direct","sensor","plain","pool","external","blank","shift")
JOBS = [(v,0) for v in ANALYTIC]+[(a,k) for k in SEEDS for a in METHODS]


def network(kind,k):
    if kind in ANALYTIC:
        return None,"analytic","none"
    if kind=="first":
        d = ROOT/f"fit/signed_{k}"
        h, = read(d/"receipt.csv")
        assert h["code"]==signature() and digest(d/"first.pt")==h["stage1"]
        net = Interaction("signed")
        net.load_state_dict(torch.load(d/"first.pt",weights_only=True,map_location="cpu",mmap=True))
        return net.cuda().eval(),h["stage1"],"none"
    trained = kind if kind in KINDS else "signed"
    net,r = restore(trained,k)
    return net,r["model"],kind if kind in INTERVENTIONS else "none"


@torch.inference_mode()
def rollout(data,kind,net,variant):
    torch.cuda.synchronize()
    start = time.monotonic()
    g = initialize(data)
    trajectory,events = [data.T[0]],[]
    for i in range(1,len(data.T)):
        s = sensor(data,i,g,data.T[i])
        P = propose(s)
        S,t = evidence(data,i)
        response = analytic(P,S,t,kind) if net is None else net(P,S,t,intervene=variant)
        n = len(g)
        g,T,delta = commit(s,P,response,S,t)
        twist = 1000.*float((T[:3,3]-data.T[i,:3,3]).norm())
        if not torch.isfinite(g).all():
            raise ValueError("nonfinite committed field")
        events.append(dict(write=i,points=len(g),added=len(g)-n,old=int((response["a"][:,0]>0).sum()),
                      move_mm=twist,normalized=delta,active=int(response.get("active",0)),
                      link_l1=float(response.get("link_l1",0.)),bias_rms=float(response.get("bias_rms",0.))))
        trajectory.append(T)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    return g.detach().clone(),events,torch.stack(trajectory).cpu().numpy(),elapsed


def run(s):
    if s not in DEV:
        raise ValueError(s)
    os.chdir(DOMAIN["smooth"])
    data,meta = load("smooth",s)
    version = signature()
    for arm,k in JOBS:
        d = ROOT/f"maps/{s}/{arm}_{k}"
        d.mkdir(parents=True,exist_ok=True)
        if (d/"seal.csv").exists():
            tag, = read(d/"seal.csv")
            assert tag["code"]==version and tag["track"]==meta["track"] and tag["sensor"]==meta["sensor"]
            assert tag["map"]==digest(d/"field.sg16") and tag["trace"]==digest(d/"events.csv")
            assert tag["applied"]==digest(d/"poses.npy")
            continue
        net,sha,variant = network(arm,k)
        inference,events,path,seconds = rollout(data,arm,net,variant)
        # Clone outside inference mode for the independent colour-only optimization.
        g = inference.clone()
        del net,inference
        film,loss = refine(g,data,steps=3,mode="uniform",robust_scale=None)
        assert torch.equal(g[:,:11],film[:,:11])
        map_sha,size = encode(film,d)
        np.save(d/"poses.npy",path,allow_pickle=False)
        publish(d,"events",events)
        record = dict(**meta,arm=arm,seed=k,code=version,weights=sha,elapsed_overlapped=seconds,
               map=map_sha,bytes=size,points=len(g),trace=digest(d/"events.csv"),applied=digest(d/"poses.npy"),
               updates=len(events),old=sum(r["old"] for r in events),born=sum(r["added"] for r in events),
               shift_mm=mean(r["move_mm"] for r in events),worst=max(r["normalized"] for r in events),
               violations=sum(r["normalized"]>2.e-6 for r in events),active=sum(r["active"] for r in events),
               mean_bias=mean(r["bias_rms"] for r in events),link=mean(r["link_l1"] for r in events),
               before=loss[0]["objective"],after=loss[-1]["objective"])
        publish(d,"seal",[record])
        print("closed",s,arm,k,len(g),seconds,record["violations"],flush=True)
        del g,film
    del data
    net = metric()
    # No evaluation image or reference trajectory is used until every branch has closed.
    for arm,k in JOBS:
        d = ROOT/f"maps/{s}/{arm}_{k}"
        if (d/"quality.csv").exists():
            continue
        poses = compare_poses(s,np.load(d/"poses.npy",allow_pickle=False))
        quality = readout(s,d,net)
        publish(d,"quality",[dict(**poses,**quality,readout=digest(d/"views.csv"))])
        print(s,arm,k,quality["ok10_pct"],quality["edge10_pct"],flush=True)


def collect():
    summary,receipts,expanded,repeat = [],[],[],[]
    for s in DEV:
        ref, = read(DOMAIN["smooth"]/f"scores/{s}/anchor_0/summary.csv")
        seed_size = set()
        for a,k in JOBS:
            d = ROOT/f"maps/{s}/{a}_{k}"
            r, = read(d/"seal.csv")
            q, = read(d/"quality.csv")
            assert all(r[key]==ref[key] for key in ("track","writes"))
            assert all(q[key]==ref[key] for key in ("valid","views","missing","planned"))
            assert r["map"]==digest(d/"field.sg16") and int(r["bytes"])==72+16*int(r["points"])
            assert r["code"]==signature() and r["applied"]==digest(d/"poses.npy")
            assert r["trace"]==digest(d/"events.csv") and q["readout"]==digest(d/"views.csv")
            assert float(r["worst"])<=2.e-6 and int(r["violations"])==0
            assert int(r["updates"])==int(r["writes"])-1
            seed_size.add(int(r["points"])-int(r["born"]))
            receipts.append(r)
            v = dict(scene=s,arm=a,seed=k,points=int(r["points"]),bytes=int(r["bytes"]),shift_mm=float(r["shift_mm"]),**q)
            summary.append(v)
            if a=="sensor":
                past, = read(PREVIOUS/s/"sensor/report.csv")
                repeat.append(dict(scene=s,delta_pp=float(q["ok10_pct"])-float(past["ok10_pct"]),
                                   delta_pose_cm=float(q["rmse_cm"])-float(past["rmse_cm"])))
            for seed in (SEEDS if k==0 else (k,)):
                expanded.append(dict(scene=s,arm=a,seed=seed,**{key:float(v[key]) for key in SUMMARY}))
        assert len(seed_size)==1
    assert len(receipts)==len(DEV)*len(JOBS)
    records = {}
    for a in (*ANALYTIC,*METHODS):
        p = [r for r in summary if r["arm"]==a]
        assert len(p)==(4 if a in ANALYTIC else 12)
        records[a] = dict(arm=a,fields=len(p),**{x:mean(float(r[x]) for r in p) for x in
                    ("bytes","shift_mm","rmse_cm","angle_deg",*SUMMARY)})
    pairs = []
    for a in records:
        if a=="signed":
            continue
        c = paired(expanded,"signed",a)
        x,b = records["signed"],records[a]
        geometry = x["edge10_pct"]>=b["edge10_pct"] and x["miss_pct"]<=b["miss_pct"]
        breadth = c["delta_pp"]>0. and c["pos_scenes"]>=3 and c["pos_seeds"]==3
        appearance = x["psnr"]>=b["psnr"] and x["ssim"]>=b["ssim"] and x["lpips"]<=b["lpips"]
        pairs.append(dict(**c,required=int(a in REG),geometry=int(geometry),breadth=int(breadth),
                          color=int(appearance),passes=int(geometry and breadth)))
    for name,data in (("maps",receipts),("scores",summary),("summary",list(records.values())),
                     ("paired",pairs),("sensor_repeat",repeat)):
        publish(PUB,name,data)
    print("complete",len(receipts),all(r["passes"] for r in pairs if r["required"]),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.085)
    if sys.argv[1]=="collect":
        collect()
    else:
        run(sys.argv[1])
