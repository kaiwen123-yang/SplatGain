"""Recompute actual correspondences after a frozen S8 continuous correction."""
from argparse import ArgumentParser
from copy import copy
from dataclasses import replace
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s8_joint import (inputs, readout, score, low, center, alter, stress,
                                  ROOMS, setup, write, Tiled, camera, digest, UNITS)
from experiments.s8_window import old_members, adjust, matches, pick, commit
from splatgain.window import Choice, ACTIONS


def labels(view, birth, mid, cut=None):
    y,x = np.unravel_index(birth,view.size)
    inside = (x>=mid[0]-10)&(x<mid[0]+10)&(y>=mid[1]-10)&(y<mid[1]+10)
    d = view.depth[y,x]
    if cut is None:
        cut = float(np.median(d[inside])) if inside.any() else np.inf
    return np.where(inside,(d>cut).astype(int),-1),cut


def freeze(model,view):
    mid = center(view)
    surface,_ = old_members({"center":model.field.center.numpy()},view,mid)
    match = matches(model,view)
    birth = pick(match[2],model.max_additions,0)
    groups,cut = labels(view,birth,mid)
    return surface,match,birth,groups,cut


def apply_plan(before,view,plan,choice,refresh=False):
    members,match,birth,group,cut = plan
    moved = adjust(before,members,choice.x)
    fit = replace(view,pose=camera(view.pose,choice.x))
    bits = ACTIONS[choice.action]
    old = birth[(group<0)|bits[group].astype(bool)]
    if refresh:
        match = matches(moved,fit)
        birth = pick(match[2],moved.max_additions,0)
        group,_ = labels(fit,birth,center(fit),cut)
    add = birth[(group<0)|bits[group].astype(bool)]
    next_map = commit(moved,fit,match,add)
    overlap = len(np.intersect1d(old,add))
    return next_map,fit.pose,(len(old),len(add),overlap)


def load_plans(path):
    plans = {}
    with path.open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = int(r["step"]),int(r["case"]),r["arm"]
            x = np.array([float(r[f"x{i}"]) for i in range(8)])/UNITS
            if key in plans:
                raise ValueError("duplicate state")
            plans[key] = (Choice(x,int(r["action"]),0.),r["frozen"],r["state"])
    return plans


def run(a,n):
    import cv2
    from splatgain.stream import RGBDStream
    sealed = load_plans(a.source/f"joint_{n}.csv")
    items = inputs(a.work,n)
    seq,pose = readout(a.work,n,items)
    system = RGBDStream(stride=4,max_additions=3072)
    backend = Tiled(a.device)
    cv2.setRNGSeed(2407)
    rows = []
    for t,f in enumerate(items):
        if t%3==2:
            before = copy(system.mapper)
        step = system.push(f)
        if not step["committed"]:
            raise ValueError("tracking mismatch")
        if t%3!=2:
            continue
        nominal = low(f,np.asarray(step["pose"]))
        mid = center(nominal)
        q = seq._read(seq.queries[t//3],True)
        for code in a.cases:
            delta,shift,missing = stress(code,t+100*ROOMS.index(n))
            base,ids = alter(before,nominal,mid,shift,missing)
            v = replace(nominal,pose=camera(nominal.pose,delta))
            plan = freeze(base,v)
            s,m,b,g,_ = plan
            h = digest(ids,m[0],m[1],b,g,s,v.pose)
            for name in ("branch","all_refit","profile","sequential","pose"):
                action,lock,state = sealed[t,code,name]
                if h!=lock:
                    raise ValueError("different candidates")
                same,_,_ = apply_plan(base,v,plan,action)
                if same.fingerprint!=state:
                    raise ValueError("original decision drift")
                fresh,T,(initial,total,common) = apply_plan(base,v,plan,action,True)
                metrics,_ = score(fresh,pose(q.pose),q,backend)
                rows.append(dict(room=n,step=t,query=q.uid,case=code,arm=name,
                                 frozen=h,original=state,state=fresh.fingerprint,
                                 initial=initial,actual=total,common=common,
                                 points=len(fresh.counts),**metrics))
        print(n,t,len(rows),flush=True)
    return rows


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"results/s8")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--cases",type=int,nargs="+",choices=range(8),default=list(range(8)))
    p.add_argument("rooms",nargs="+",choices=ROOMS)
    a = p.parse_args()
    setup()
    for name in a.rooms:
        out = a.folder/f"reassociate_{name}.csv"
        if out.exists():
            p.error("new receipt required")
        write(out,run(a,name))
