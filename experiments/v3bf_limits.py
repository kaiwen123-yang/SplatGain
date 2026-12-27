"""Localize rejection by replaying each actual gate on the same non-query slices."""
from collections import Counter
import sys
import cv2
import numpy as np
from experiments.v3bf_intervals import ROOT,OUT,read,publish,digest,current,censored,cluster,PANEL
from splatgain.v3be_surface import recover,interval_range,assign

NAMES=("enough","elongated","flat","facing","bracket","consistent","width","length","fits","allocated")


def measure(g):
    p=float(np.median([item.pitch for item in g]))
    X=np.concatenate([s.samples for s in g])
    C=X.mean(0)
    v,basis=np.linalg.eigh(np.cov(X.T))
    good=["enough"]
    if v[2]<12.*v[1]:
        return good
    good.append("elongated")
    if np.sqrt(max(0.,v[0]))>.9*p:
        return good
    good.append("flat")
    t=basis[:,2]
    vdir=C-np.mean([h.origin for h in g],axis=0)
    n=vdir-t*(vdir@t)
    if np.linalg.norm(n)<.1:
        return good
    good.append("facing")
    n/=np.linalg.norm(n)
    if v[1]>3.*v[0] and abs(n@basis[:,0])>.8:
        n=basis[:,0]*np.sign(n@basis[:,0])
    m=np.cross(t,n)
    m/=np.linalg.norm(m)
    frames={}
    for h in g:
        denom=h.rays@n
        if denom.min()<.38:
            continue
        offset=h.origin-C
        z=-(offset@n)/denom
        if z.min()<.25:
            continue
        u=offset@m+z*(h.rays@m)
        u.sort(axis=1)
        if np.median(u[:,-1]-u[:,0])>10.*p:
            continue
        frames.setdefault(h.frame,[]).append(u)
    if len(frames)<5:
        return good
    good.append("bracket")
    obs=np.stack([np.median(np.concatenate(h),axis=0) for h in frames.values()])
    a,u=interval_range(obs[:,:2])
    b,w=interval_range(obs[:,2:])
    if max(u,w)>.85*p:
        return good
    good.append("consistent")
    if not .35*p<=b-a<=6.5*p:
        return good
    good.append("width")
    r=np.quantile((X-C)@t,[.003,.997])
    if (r[1]-r[0]+p)<max(7.*p,4.*(b-a)):
        return good
    good.append("length")
    assert recover(g) is not None
    good.append("fits")
    return good


def stored(mode,s,scale):
    d=ROOT/mode/s
    r,=[q for q in read(d/"receipt.csv") if int(q["sampling"])==scale]
    p=d/f"depth{scale}.npz"
    assert digest(p)==r["signature"]
    return censored.load(p)


def run(mode,s):
    reports=[]
    for scale in (1,2):
        obs=stored(mode,s,scale)
        counts=Counter()
        pool=[]
        for g in cluster(obs):
            if len({q.frame for q in g})<5:
                continue
            out=measure(g)
            item=recover(g)
            assert (item is not None)==("fits" in out)
            if item is not None:
                pool.append(item)
            counts.update(out)
        counts["allocated"]=len(assign(current(mode,s),pool)) if pool else 0
        reports.append(dict(mode=mode,scene=s,sampling=scale,**{k:counts[k] for k in NAMES}))
    publish(ROOT/mode/s,"limits",reports)
    print(mode,s,[r["enough"] for r in reports],flush=True)


def collect():
    records=[q for m,s in PANEL for q in read(ROOT/m/s/"limits.csv")]
    actual=read(OUT/"censored.csv")
    for r,v in zip(records,actual,strict=True):
        assert r["enough"]==v["multiview"] and r["fits"]==v["accepted"] and r["allocated"]==v["edited_groups"]
        assert np.all(np.diff([int(r[k]) for k in NAMES])<=0)
    publish(OUT,"limits",records)


if __name__=="__main__":
    cv2.setNumThreads(1)
    assert __debug__
    if sys.argv[1]=="collect":
        collect()
    else:
        run(*sys.argv[1:])
