"""S8 independent one-step interventions, frozen candidates and real RGB-D scans."""
from argparse import ArgumentParser
from copy import copy
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s8_window import Window, low, links, center, alter
from experiments.s7_views import measures
from experiments.s7_delivery import ROOMS
from splatgain.geometry import so3_log
from splatgain.real.sequence import Sequence, digest
from splatgain.tiled import Tiled
from splatgain.window import ACTIONS, UNITS, camera


def inputs(work,room):
    if room=="bonn":
        from experiments.s7_sensor import unassisted_inputs
        return unassisted_inputs(work,"identity")
    from experiments.s4_deadline import frames
    return frames(room,work)[1]


def readout(work,room,items):
    from experiments.s2_inputs import ROOMS as PATHS
    seq = Sequence(work/PATHS[room]/"sequence.json",1)
    if ([(f.uid,f.time) for f in items]!=[(m["id"],m["timestamp"]) for m in seq.maps]
            or len(items)!=3*len(seq.queries)):
        raise ValueError("different map inputs")
    def pose(T):
        P = np.linalg.solve(np.array(seq.maps[0]["T_wc"]),T)
        if room!="bonn":
            P[:3,3] *= .256
        return P
    return seq,pose


def score(model,T,query,backend):
    state = {k:v.numpy() for k,v in vars(model.field).items()}
    image = backend(state,query.K,T,query.size)[0]
    z = np.where(image[...,5]>0,image[...,5],np.inf)
    m, ok = measures(z,image[...,:3],query)
    return m,ok


def stress(case,i):
    """One shared pose error, local displacement and deletion, in all 2^3 combinations."""
    rng = np.random.default_rng(82000+i)
    direction = rng.normal(size=(2,3))
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    v = np.r_[direction[0]*.02,direction[1]*.012,0.,0.]/UNITS if case&1 else np.zeros(8)
    shift = float(rng.choice([-1,1]))*.035 if case&2 else 0.
    return v,shift,bool(case&4)


def error(T,true):
    return (float(1000*np.linalg.norm(T[:3,3]-true[:3,3])),
            float(1000*np.linalg.norm(so3_log(T[:3,:3].T@true[:3,:3]))))


def make(before,view,prior,features,ids,backend,steps):
    mid = center(view)
    w = Window(before,view,prior,mid,features,backend)
    choices,stat = w.solve(steps)
    frozen = digest(ids,w.match[0],w.match[1],w.new,w.labels,w.surface,view.pose)
    data = dict(frozen=frozen,moved=int(w.surface.sum()),tracks=len(features[0]),
                available0=int((w.labels==0).sum()),available1=int((w.labels==1).sum()),
                outside=int((w.labels<0).sum()),**stat)
    return w,choices,data


def proposals(work,n,case_ids,steps):
    import cv2
    from splatgain.stream import RGBDStream
    render = Tiled("cpu",blur_var=.09/16)
    items = inputs(work,n)
    cv2.setRNGSeed(2407)
    system = RGBDStream(stride=4,max_additions=3072)
    for t,f in enumerate(items):
        if t%3==2:
            before = copy(system.mapper)
            refpose = system.tracker.pose.copy()
        row = system.push(f)
        if not row["committed"]:
            raise ValueError("lost sensor path")
        if t%3!=2:
            continue
        nominal = low(f,np.asarray(row["pose"]))
        last = low(items[t-1],refpose)
        features = links(items[t-1],f,refpose)
        mid = center(nominal)
        for code in case_ids:
            start = time.perf_counter()
            delta,shift,missing = stress(code,t+100*ROOMS.index(n))
            base,source = alter(before,nominal,mid,shift,missing)
            v = replace(nominal,pose=camera(nominal.pose,delta))
            w,choices,meta = make(base,v,last,features,source,render,steps)
            if code==0 and w.write(choices["standard"])[0].fingerprint!=system.mapper.fingerprint:
                raise ValueError("unchanged arm does not match original map")
            meta.update(room=n,case=code,step=t,uid=f.uid,removed=len(before.counts)-len(source),
                        steps=steps,solve_ms=round((time.perf_counter()-start)*1000,4))
            yield items,meta,w,choices,nominal.pose


def run(a,n):
    from splatgain.window import Choice
    backend = Tiled(a.device)
    results = []
    seq = None
    for items,meta,w,choices,nominal in proposals(a.work,n,a.cases,a.steps):
        t = meta["step"]
        # All decisions for this clone are fixed before the query is read.
        if seq is None:
            seq,pose = readout(a.work,n,items)
        q = seq._read(seq.queries[t//3],True)
        if sum(v.time<q.time for v in items)!=t+1:
            raise ValueError("sensor order")
        target = pose(np.array(seq.maps[t]["T_wc"]))
        cache = {}
        for arm,c in choices.items():
            model,T = w.write(c)
            stamp = model.fingerprint
            if stamp not in cache:
                cache[stamp] = score(model,pose(q.pose),q,backend)
            m,good = cache[stamp]
            if arm=="keep":
                control = good
            diff = good-control
            trans,angle = error(T,nominal)
            dist,rot = error(T,target)
            results.append(dict(**meta,query=q.uid,arm=arm,action=c.action,state=stamp,
                 points=len(model.counts),cost=c.loss,fit_delta=choices["keep"].loss-c.loss,
                 to_base_mm=trans,to_base_mrad=angle,to_given_mm=dist,to_given_mrad=rot,
                 **{f"x{i}":v for i,v in enumerate(c.x*UNITS)},
                 repair=int((diff>0).sum()),harm=int((diff<0).sum()),**m))
        print(n,t,meta["case"],meta["available0"],meta["available1"],meta["solve_ms"],flush=True)
        if a.first:
            break
    return results


def write(out,rows):
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("x",encoding="utf8",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def setup():
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--cases",nargs="+",type=int,choices=range(8),default=list(range(8)))
    p.add_argument("--first",action="store_true")
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("rooms",nargs="+",choices=ROOMS)
    a = p.parse_args()
    setup()
    for name in a.rooms:
        out = a.folder/f"joint_{name}.csv"
        if out.exists():
            p.error("new receipt required")
        write(out,run(a,name))
