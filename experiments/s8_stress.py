"""Post-hoc dose check of RGB-D pose transfer, with new directions and fixed gate."""
from argparse import ArgumentParser
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s8_handoff import (system, inputs, make, check, low, links, ROOMS, setup,
                                   readout, score, write, Tiled, camera, error)
from experiments.s8_reassociate import freeze, apply_plan
from splatgain.window import UNITS

LEVELS = (1,2,5,10,20)


def delta(room,t,mm):
    rng = np.random.default_rng(91200+100*ROOMS.index(room)+t)
    axes = rng.normal(size=(2,3))
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    return np.r_[.001*mm*axes[0],.0006*mm*axes[1],0.,0.]/UNITS


def run(a,n):
    items = inputs(a.work,n)
    s = system()
    render = Tiled("cpu",blur_var=.09/16)
    backend = Tiled(a.device)
    rows = []
    seq = None
    for t,f in enumerate(items):
        before = copy(s.mapper)
        ref = s.tracker.pose.copy()
        row = s.push(f)
        if not row["committed"]:
            raise ValueError("lost sensor input")
        nominal = np.asarray(row["pose"])
        if t%3==0:
            anchor = nominal
        if t%3!=2:
            continue
        track = links(items[t-1],f,ref)
        for mm in LEVELS:
            init = camera(nominal,delta(n,t,mm))
            view = low(f,init)
            w,options,h = make(before,view,low(items[t-1],ref),track,np.arange(len(before.counts)),render,2)
            fixed,_ = w.write(options["standard"])
            original,T = w.write(options["branch"])
            decision = check(items[t-2],anchor,f,init,T)
            fresh,_,(old,new,common) = apply_plan(before,view,freeze(before,view),options["branch"],True)
            dist,rot = error(T,nominal)
            if seq is None:
                seq,pose = readout(a.work,n,items)
            q = seq._read(seq.queries[t//3],True)
            if sum(i.time<q.time for i in items)!=t+1:
                raise ValueError("wrong readout")
            for tag,model in zip(("base","fixed","refresh"),(fixed,original,fresh),strict=True):
                stats,good = score(model,pose(q.pose),q,backend)
                if tag=="base":
                    baseline = good
                diff = good-baseline
                rows.append(dict(room=n,step=t,query=q.uid,mm=mm,arm=tag,frozen=h["frozen"],
                                 fit_mm=dist,fit_mrad=rot,**decision,initial=old,actual=new,
                                 common=common,repair=int((diff>0).sum()),harm=int((diff<0).sum()),
                                 state=model.fingerprint,**stats))
        print(n,t,len(rows),flush=True)
    return rows


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("rooms",nargs="+",choices=ROOMS)
    a = p.parse_args()
    setup()
    for name in a.rooms:
        path = a.folder/f"stress_{name}.csv"
        if path.exists():
            p.error("new receipt required")
        write(path,run(a,name))
