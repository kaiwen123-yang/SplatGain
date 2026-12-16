"""Rolling single-edit continuation effects. No scoring queries enter this pass."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import replace
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_targets import (room,FOLDS,Measurement,support,digest,consensus,
                                     support_set,MultiDepth,Tiled,lift,write)
from splatgain.seedmap import SeedMap
from splatgain.retention import evidence,roll,DIM


def observed(frames):
    samples = [Measurement(f.time,f.K,f.pose,f.depth) for f in frames]
    weights = [support(v,samples[max(0,i-3):i])[...,-1] for i,v in enumerate(samples)]
    other = [consensus(frames,v) for v in frames]
    return weights,other


def effects(project,groups,pairs):
    result = np.zeros((48,3))
    before = project()["keep"]
    for k in groups:
        b = project(k)
        if not np.array_equal(before,b["keep"]):
            raise ValueError("baseline drift")
        for j,(y,x,z,w) in enumerate(pairs):
            d = (abs(b["wide"][y,x]-z)<=.10).astype(np.int8)-(abs(before[y,x]-z)<=.10)
            result[k,j] = np.sum(w*d)
    return result


def run(args):
    a,n = args
    rec,_,frames,batches = room(a.work,n)
    render = MultiDepth(Tiled("cuda",blur_var=.09/16))
    mapper = SeedMap(max_additions=3072)
    counts = []
    for i,(f,g) in enumerate(batches):
        for v in frames[3*i:3*i+3]:
            mapper.update(v)
        np.testing.assert_array_equal(mapper.field.center.numpy(),f["center"])
        np.testing.assert_array_equal(mapper.field.ids.numpy(),f["ids"])
        counts.append(mapper.counts.copy())
    weights,other = observed(frames)
    old = json.loads((ROOT/"results/s5/targets.json").read_bytes())["clips"][n]
    with np.load(a.labels/(n+".npz"),allow_pickle=False) as f:
        if (old["hash"]!=digest(f["values"]) or str(f["manifest"])!=rec["manifest"]
            or f["identities"].tolist()!=[digest(g) for _,g in batches]):
            raise ValueError("not the S5 map")
        original = f["values"][:,:,:,:,-1]
    m = len(batches)
    x = np.zeros((m,48,m,DIM),np.float32)
    # At each age, distinguish prospective and replay labels. The last map lacks the former.
    y = np.zeros((m,48,m,2,3),float)
    present = np.zeros((m,48,m,2),bool)
    jobs = 0
    for birth,(initial,reg) in enumerate(batches[:-1]):
        ids = np.flatnonzero(reg>=0)
        groups = np.unique(reg[ids])
        anchor = frames[3*birth+2]
        for i in range(birth+1,m):
            field = batches[i][0]
            age = i-birth
            x[birth,:,age] = evidence(field,ids,reg[ids],initial["log_scale"][ids],counts[birth][ids],
                                      counts[i],frames[3*i+2],age)
            region = lift(reg,initial,field)
            for clock,j in enumerate((i,birth)):
                if j==m-1:
                    continue
                present[birth,groups,age,clock] = True
                for h,t in enumerate((3*j+3,3*j+5)):
                    v = frames[t]
                    z,c = other[t]
                    raw = support_set(v,anchor,weights[t])
                    pairs = [(*raw[:3],np.ones_like(raw[2])),raw,support_set(replace(v,depth=z),anchor,c/4.)]
                    d = effects(render.prepare(field,region,anchor.pose[:3,:3],v),groups,pairs)
                    jobs += len(groups)
                    y[birth,:,age,clock] += .5*d
                    if i==m-1:
                        ref = original[birth,:,h,1]
                        np.testing.assert_allclose(d,ref[...,0]-ref[...,1],atol=1.e-4,rtol=1.e-5)
        print(n,birth,jobs,flush=True)
    p = present[...,1]
    net = np.where(present[...,0],y[...,:,1].mean(-1),y[...,1,1])
    value = roll(net,p)
    np.savez(a.folder/(n+".npz"),x=x,y=y,present=present,manifest=rec["manifest"])
    return n,dict(hash=digest(x,y,present),manifest=rec["manifest"],trials=jobs,positions=int(p.sum()),
                  both=int(present[...,0].sum()),future_only=int((present[...,0]&~p).sum()),
                  positive=int((net[p]>0).sum()),negative=int((net[p]<0).sum()),
                  option_positive=int((value[p]>0).sum()),net=float(net[p].sum()),
                  tail=float(y[...,1,1][p&~present[...,0]].sum()))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("labels","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    if a.output.exists():
        raise FileExistsError(a.output)
    with ProcessPoolExecutor(a.workers) as pool:
        d = dict(pool.map(run,[(a,n) for n in FOLDS]))
    write(a.output,dict(clips=d))
