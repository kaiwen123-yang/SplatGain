"""Six disjoint isolated-region transition labels. Reads mapping frames only."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import room,Tiled,Measurement,support,digest
from experiments.s2_inputs import FOLDS,write
from splatgain.birth import witnesses,MENU,COUNT
from splatgain.multidepth import MultiDepth

HORIZONS = (1,3,6,9)
CLASSES = ("near_repaired","far_repaired","miss_repaired",
           "correct_to_near","correct_to_far","correct_to_miss")


def status(z,t):
    good = np.abs(z-t)<=.10
    return np.where(good,0,np.where(z<=0,3,np.where(z<t,1,2)))


def transitions(before,after,weight):
    # Ignore changes between two different kinds of erroneous predictions.
    repair = (before!=0)&(after==0)
    damage = (before==0)&(after!=0)
    idx = np.where(repair,before-1,np.where(damage,after+2,6))
    return np.stack([np.bincount(idx,minlength=7)[:6],
                     np.bincount(idx,weights=weight,minlength=7)[:6]])


def measure(project,view,anchor,weight,groups):
    y,x,_ = witnesses(view,anchor)
    t,w = view.depth[y,x].astype(float),weight[y,x].astype(float)
    invalid = ~((view.depth>=.12)&(view.depth<=8.))
    labels = np.zeros((COUNT,6,2,6))
    unknown = np.zeros((COUNT,6,2),np.int32)
    base = project()["keep"]
    before = status(base[y,x],t)
    base_hit = base[invalid]>0
    for k in groups:
        d = project(k)
        if not np.array_equal(base,d["keep"]):
            raise ValueError("different baseline")
        for i,act in enumerate(MENU[1:]):
            z = d[act]
            labels[k,i] = transitions(before,status(z[y,x],t),w)
            hit = z[invalid]>0
            unknown[k,i] = [np.count_nonzero(hit&~base_hit),np.count_nonzero(~hit&base_hit)]
    return labels,unknown,len(x),int(invalid.sum())


def summarize(y,seen):
    result = {}
    for t,label in enumerate(("raw","joint")):
        net = y[...,t,:3].sum(-1)-y[...,t,3:].sum(-1)
        d = {}
        for j,h in enumerate(HORIZONS):
            d[str(h)] = dict(prefixes=int(seen[:,j].sum()),
                total=y[:,:,j,:,t,:].sum((0,1,2)).tolist(),by_action=y[:,:,j,:,t,:].sum((0,1)).tolist())
        for j in (2,3):
            idx = seen[:,j]
            short = net[idx,:,:2].mean(2)
            long = net[idx,:,j]
            signs = np.bincount((3*(np.sign(short)+1)+np.sign(long)+1).astype(int).ravel(),minlength=9)
            d["short_vs_"+str(HORIZONS[j])] = dict(sign=signs.reshape(3,3).tolist(),
                short=short.sum((0,1)).tolist(),long=long.sum((0,1)).tolist())
        result[label] = d
    return result


def run(name,a,render):
    rec,_,frames,prefix = room(a.work,name)
    with np.load(a.single/(name+".npz"),allow_pickle=False) as f:
        old = dict(f)
    if rec["manifest"]!=str(old["manifest"]) or [digest(g) for _,g in prefix]!=old["identities"].tolist():
        raise ValueError("cohort drift")
    samples = [Measurement(f.time,f.K,f.pose,f.depth) for f in frames]
    weights = [support(s,samples[max(i-3,0):i])[...,-1] for i,s in enumerate(samples)]
    y = np.zeros((len(prefix),COUNT,len(HORIZONS),6,2,6))
    unknown = np.zeros(y.shape[:-2]+(2,),np.int32)
    seen = np.zeros((len(prefix),len(HORIZONS)),bool)
    support_count = np.zeros((len(prefix),len(HORIZONS),2),int)
    start = perf_counter()
    num = 0
    for i,(field,g) in enumerate(prefix[:-1]):
        groups = np.flatnonzero(old["counts"][i])
        np.testing.assert_array_equal(np.bincount(g[g>=0],minlength=COUNT),old["counts"][i])
        j = 3*i+2
        anchor = frames[j]
        for b,h in enumerate(HORIZONS):
            if j+h>=len(frames):
                continue
            v = frames[j+h]
            if v.time<=anchor.time:
                raise ValueError("chronology")
            project = render.prepare(field,g,anchor.pose[:3,:3],v)
            label,unobserved,n,m = measure(project,v,anchor,weights[j+h],groups)
            num += len(groups)
            y[i,:,b],unknown[i,:,b],seen[i,b] = label,unobserved,True
            support_count[i,b] = [n,m]
            if b<2:
                paired = label.reshape(COUNT,6,2,2,3).sum(-1).reshape(COUNT,6,4)
                np.testing.assert_array_equal(paired.astype(np.float32),old["targets"][i,:,b])
        print(name,i+1,num,round(perf_counter()-start,1),flush=True)
    result = summarize(y,seen)
    pack = dict(events=y.astype(np.float32),unknown=unknown,seen=seen,identities=old["identities"],
                counts=old["counts"],manifest=old["manifest"])
    np.savez(a.folder/(name+".npz"),**pack)
    return dict(**result,interventions=num,hash=digest(pack["events"],unknown,seen),
                support=support_count.sum(0).tolist(),unknown=unknown.sum((0,1,3)).tolist())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    p.add_argument("--single",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    a.folder.mkdir(exist_ok=False,parents=True)
    render = MultiDepth(Tiled("cuda",blur_var=.09/16))
    write(a.output,dict(classes=CLASSES,menu=MENU[1:],horizons=HORIZONS,
        clips={n:run(n,a,render) for n in FOLDS}))
