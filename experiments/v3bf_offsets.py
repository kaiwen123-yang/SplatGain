"""Screen candidate supports and report rejection stages, without publishing local geometry."""
from collections import Counter
import sys
import numpy as np
import cv2
from experiments.v3bf_limits import stored,PANEL,current,ROOT,OUT,publish,read,cluster
from splatgain.v3bf_offsets import sheet
from splatgain.v3be_surface import assign

SETTINGS=("fixed","range","offset")
STAGES=("near","axial","shape","spread","orientation","unbounded","conflict","extent","length","accept")


def fit(mode,name,k):
    pool=[g for g in cluster(stored(mode,name,k)) if len(set(p.frame for p in g))>=5]
    g=current(mode,name) if pool else None
    rows=[]
    for method in SETTINGS:
        counts=Counter()
        shapes=[]
        available=[]
        for grp in pool:
            reason,q,_=sheet(grp,shared=method=="offset",noise=method!="fixed")
            counts[reason]+=1
            if q is not None:
                shapes.append(q)
                x,y,z=np.abs(q.local(g[:,:3])).T
                eligible=(x<q.width/2+.65*q.pitch)&(y<q.span/2+q.pitch)&(z<1.5*q.pitch)&(g[:,10]>0.)
                available.append(int(eligible.sum()))
        possible=assign(g,shapes) if shapes else []
        assert sum(counts.values())==len(pool)
        rows.append(dict(mode=mode,scene=name,sampling=k,method=method,groups=len(pool),
                **{t:counts[t] for t in STAGES},with_points=sum(q>0 for q in available),
                nearby=sum(available),scheduled=len(possible),assigned=sum(len(m.indices) for m in possible)))
    return rows


def run(mode,s):
    records=fit(mode,s,1)+fit(mode,s,2)
    publish(ROOT/mode/s,"offsets",records)
    print(mode,s,[(r["groups"],r["axial"],r["accept"],r["nearby"],r["assigned"]) for r in records],flush=True)


def collect():
    out=[r for x,y in PANEL for r in read(ROOT/x/y/"offsets.csv")]
    assert len(out)==66
    publish(OUT,"offsets",out)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        run(*sys.argv[1:])
