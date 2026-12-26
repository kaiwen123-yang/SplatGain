"""Retain every actual edit in an unbroken Gaussian stream. Score after the field is sealed."""
from pathlib import Path
import os
from hashlib import sha256
from statistics import mean
import time
import sys
import torch
import cv2
import numpy as np

from experiments.v3z_protocol import (PUB, OUT, DEV, DOMAIN, load, read, digest, publish,
                                     sensor, propose, apply, policy, BUDGET)
from experiments.v3z_train import SEEDS,KINDS,restore,signature
from experiments.v3z_eval import METHODS, TESTS, deploy
from experiments.v3x_compare import encode,metric,readout,refine,SUMMARY,paired
from splatgain.v3z_layer import reproject
from splatgain.v3z_actions import emit
from splatgain.v3x_compact import unpack

ROOT = OUT/"continuous"
BASELINES = ("coverage","first_sequential","first_joint","sequential","relinearized")
ANALYTIC = [(a,0) for a in BASELINES]
MODELS = [(a,k) for k in SEEDS for a in METHODS]
FLAVORS = ("native","polished")


def arms(name):
    if name=="analytic":
        return ANALYTIC
    if name=="learned":
        return MODELS
    raise ValueError(name)


def location(s,a,k):
    return ROOT/s/f"{a}_{k}"


def version():
    return sha256((signature()+digest(Path(__file__))+digest(Path(__file__).with_name("v3z_eval.py"))).encode()).hexdigest()


@torch.no_grad()
def build(data,arm,k,models):
    # Shared first emission from an empty map. No initial old surface is available.
    first = sensor(data,0,data.T.new_empty(0,14),data.T[0])
    g = emit(first,first.pose,data.depth.new_ones(len(first.index)))
    initial = sha256(g.cpu().numpy().tobytes()).hexdigest()
    trace = []
    for t in range(1,len(data.T)):
        torch.cuda.synchronize()
        start = time.monotonic()
        state = sensor(data,t,g,data.T[t])
        P = propose(state)
        if arm.startswith("first_"):
            updated,Q = state,P
        else:
            updated,Q = reproject(state,P)
        st,p,camera,a = deploy(state,P,updated,Q,models,arm,k)
        field,T = apply(st,p,camera,a)
        torch.cuda.synchronize()
        seconds = time.monotonic()-start
        assert (field[:,10]>=0).all() and field.isfinite().all()
        change = (field[:len(g),:3]-g[:,:3]).norm(dim=1)
        R = T[:3,:3].T@data.T[t,:3,:3]
        extra = len(field)-len(g)
        assert 0<=extra<=25*BUDGET and ((a>0.).sum(0)<=BUDGET).all()
        trace.append(dict(write=t,prior=len(g),candidates=len(st.index),added=extra,points=len(field),
                      edited=int((change>1.e-5).sum()),attenuated=int((field[:len(g),10]<g[:,10]-1.e-6).sum()),
                      trans_mm=1000.*float((T[:3,3]-data.T[t,:3,3]).norm()),
                      rot_deg=float(torch.rad2deg(torch.acos(((R.trace()-1.)*.5).clamp(-1.,1.)))),
                      elapsed_s=seconds))
        g = field
    assert len(g)==len(first.index)+sum(x["added"] for x in trace)
    return g,trace,initial


def pipeline(s,mode):
    assert s in DEV
    os.chdir(DOMAIN["smooth"])
    data,info = load("smooth",s)
    jobs = arms(mode)
    for name,k in jobs:
        d = location(s,name,k)
        d.mkdir(exist_ok=True,parents=True)
        family = name if name in KINDS else "attention"
        if (d/"receipt.csv").exists():
            rec, = read(d/"receipt.csv")
            assert rec["code"]==version() and rec["track"]==info["track"] and rec["sensor"]==info["sensor"]
            assert rec["events"]==digest(d/"events.csv")
            if k:
                h, = read(OUT/f"fit/{family}_{k}/receipt.csv")
                assert h["weights"]==rec["weights"]
            assert all(rec[f]==digest(d/f/"field.sg16") for f in FLAVORS)
            continue
        bank = {}
        weight = "analytic"
        if k:
            model,h = restore(family,k)
            weight = h["weights"]
            bank[family,k] = model
        field,trace,initial = build(data,name,k,bank)
        publish(d,"events",trace)
        native,size = encode(field,d/"native")
        colored,log = refine(field,data,steps=3,mode="uniform",robust_scale=None)
        assert torch.equal(field[:,:11],colored[:,:11])
        polished,check = encode(colored,d/"polished")
        assert check==size and np.array_equal(unpack((d/"native/field.sg16").read_bytes())[:,:11],
                                             unpack((d/"polished/field.sg16").read_bytes())[:,:11])
        times = [x["elapsed_s"] for x in trace]
        receipt = dict(**info,arm=name,seed=k,code=version(),weights=weight,initial=initial,events=digest(d/"events.csv"),
                       native=native,polished=polished,bytes=size,points=len(field),step_s_excl_first=sum(times),
                       p95_step_ms=1000.*np.percentile(times,95),trans_mm=mean(x["trans_mm"] for x in trace),
                       rot_deg=mean(x["rot_deg"] for x in trace),edited=sum(x["edited"] for x in trace),
                       attenuated=sum(x["attenuated"] for x in trace),objective_before=log[0]["objective"],
                       objective_after=log[-1]["objective"])
        publish(d,"receipt",[receipt])
        print("closed",s,name,k,len(field),size,round(sum(times),2),flush=True)
        del bank,colored,field
        if k:
            del model
    del data
    net = metric()
    for name,k in jobs:
        d = location(s,name,k)
        for f in FLAVORS:
            p = d/f
            if (p/"scores.csv").is_file():
                continue
            summary = readout(s,p,net)
            publish(p,"scores",[dict(**summary,view_hash=digest(p/"views.csv"))])
            print("read",s,name,k,f,summary["ok10_pct"],summary["psnr"],flush=True)


def collect(mode):
    jobs = ANALYTIC if mode=="analytic" else ANALYTIC+MODELS
    records,receipts,macros,pairs = [],[],[],[]
    for s in DEV:
        reference, = read(DOMAIN["smooth"]/f"scores/{s}/anchor_0/summary.csv")
        initial = set()
        for a,k in jobs:
            d = location(s,a,k)
            h, = read(d/"receipt.csv")
            assert h["code"]==version() and h["track"]==reference["track"] and h["writes"]==reference["writes"]
            assert (h["scene"],h["arm"],int(h["seed"]))==(s,a,k)
            assert digest(d/"events.csv")==h["events"] and int(h["bytes"])==72+16*int(h["points"])
            initial.add(h["initial"])
            log = read(d/"events.csv")
            assert len(log)+1==int(h["writes"]) and log[-1]["points"]==h["points"]
            assert all(x["points"]==y["prior"] for x,y in zip(log,log[1:]))
            assert float(h["objective_after"])<=float(h["objective_before"])
            receipts.append(h)
            counts = []
            for f in FLAVORS:
                p = d/f
                assert h[f]==digest(p/"field.sg16")
                r, = read(p/"scores.csv")
                assert r.pop("view_hash")==digest(p/"views.csv")
                assert all(r[kw]==reference[kw] for kw in ("views","valid","planned","missing"))
                counts.append([(q["index"],q["ok10"],q["hit"]) for q in read(p/"views.csv")])
                records.append(dict(scene=s,arm=a,seed=k,color=f,points=h["points"],bytes=h["bytes"],**r))
            assert counts[0]==counts[1]
        assert len(initial)==1
    for f in FLAVORS:
        subset = [r for r in records if r["color"]==f]
        expanded = []
        for q in subset:
            for k in (SEEDS if not q["seed"] else [q["seed"]]):
                expanded.append(dict(scene=q["scene"],seed=k,arm=q["arm"],**{x:float(q[x]) for x in SUMMARY}))
        for name in sorted({r["arm"] for r in subset}):
            z = [q for q in subset if q["arm"]==name]
            macros.append(dict(color=f,arm=name,fields=len(z),
                          **{m:mean(float(x[m]) for x in z) for m in (*SUMMARY,"bytes")}))
        if mode!="analytic":
            idx = {q["arm"]:q for q in macros if q["color"]==f}
            for a in (*BASELINES,*(q for q in METHODS if q!="attention")):
                p = paired(expanded,"attention",a)
                m,b = idx["attention"],idx[a]
                control = m["edge10_pct"]>=b["edge10_pct"] and m["miss_pct"]<=b["miss_pct"]
                stable = p["delta_pp"]>0 and p["pos_scenes"]>=3 and p["pos_seeds"]==3
                pairs.append(dict(color=f,**p,guard=int(control),passes=int(stable and control)))
    root = "continuous" if mode!="analytic" else "continuous_analytic"
    for key,group in (("",records),("_receipts",receipts),("_summary",macros),("_pairs",pairs)):
        if group:
            publish(PUB,root+key,group)
    print(root,len(receipts),len(records),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.065)
    if sys.argv[1]=="collect":
        collect(sys.argv[2])
    else:
        pipeline(sys.argv[1],sys.argv[2])
