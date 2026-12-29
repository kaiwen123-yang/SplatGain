"""Freeze camera-only evidence available at deployment and evaluate on controlled data."""
import os
import sys
import json
import cv2
import numpy as np
from experiments.v7_map import ROOT,run,read,source,setup,emit,sha,atomic,DEV,MODES,PRIVATE
from experiments.v5_data import CASES
from experiments.v7_flow import load,PUBLIC
from experiments import v7_data as data
from experiments.v7_causes import distances
from splatgain.v7_pose import graph,correct,trust
from splatgain.v7_register import reference,attenuate

DEST=ROOT/"registration"


def generate(s,m,mode):
    c,z,k,T,g=source(s,m)
    variant="full"
    U=T
    meta=data.location(s,m,mode)/"seal.json"
    if mode!="real":
        if s in PUBLIC:
            variant="sample"
            ids=np.unique(np.rint(np.linspace(0,len(T)-1,min(len(T),12))).astype(int))
            c,z,T=c[ids],z[ids],T[ids]
        rec=json.loads(meta.read_text())
        U,_,worlds=data.distort(T,g,np.random.default_rng(rec["seed"]),mode)
        g=worlds[-1]
    e=load(s,variant)
    x,stats=graph(U,e)
    photo=reference(c,z,k,U,g)
    gx=trust(x,stats)
    px=attenuate(photo)
    ratio=np.minimum(1.,stats[:,0]/.5)
    combined=ratio[:,None]*gx+(1-ratio[:,None])*px
    src=np.column_stack([x,stats,photo,gx,px,combined]).astype("f")
    assert src.shape==(len(U),41)and np.isfinite(src).all()
    d=DEST/m/mode/s
    d.mkdir(exist_ok=True,parents=True)
    np.save(d/"signals.npy",src)
    atomic(d/"seal.json",dict(source=sha(meta),data=sha(d/"signals.npy")))
    print(s,m,mode)
    if s in PUBLIC and m=="direct" and mode!="real":
        return [dict(scene=s,variant=mode,arm=a,**distances(T,correct(U,w)),moved=int((np.linalg.norm(w,axis=1)>.01).sum()))
                for a,w in (("zero",gx*0.),("graph",gx),("photo",photo[:,:6]),("attenuate",px),("mixed",combined))]
    return []


def signals(s,m,mode):
    d=DEST/m/mode/s
    meta=json.loads((d/"seal.json").read_text())
    assert meta["source"]==sha(data.location(s,m,mode)/"seal.json") and meta["data"]==sha(d/"signals.npy")
    return np.load(d/"signals.npy")


if __name__=="__main__":
    os.umask(0o077)
    work=list(reversed(data.plan()))
    if sys.argv[1:]:
        setup()
        cv2.setNumThreads(1)
        j=int(sys.argv[1])
        rows=[r for q in work[j::6] for r in generate(*q)]
        emit.save("register_"+str(j),rows)
    else:
        jobs={str(i):(set(),"v7_register",[str(i)],[f"results/register_{i}.csv",
           *[f"registration/{m}/{v}/{s}/seal.json"for s,m,v in work[i::6]]]) for i in range(6)}
        run("register",jobs,6)
        emit.save("registration",[r for j in range(6)for r in read(ROOT/"results"/f"register_{j}.csv")])
