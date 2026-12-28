"""Finite visible-surface substitutions. Oracle template availability is explicit."""
import csv
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from experiments.v4_queue import ROOT


def distance(d,A):
    return np.linalg.norm(d-A@np.linalg.lstsq(A,d,rcond=1.e-10)[0])


def render(x,depth,span,dx,ghost,bar,block):
    # Pinhole horizontal row, fronto-parallel background with a step for pose evidence.
    w=(x+dx)/520
    background=depth+.72+.34*(w*(depth+.72)+span>.158)
    fg=np.abs(w*depth+span)<block/2
    extra=np.abs(w*(depth-.24)+span+.074)<.027
    return np.where(ghost & extra,depth-.24,np.where(bar & fg,depth,background))


def one(layout,z,base,pose,old,gap,noise):
    width=(.008,.015,.030,.060)[layout]
    x=np.arange(-120.,121.)[None,:]
    views=np.array([-base,0.,base])[:,None]
    offset=pose*4.
    def predict(dx,ghost,bar):
        return render(x,z,views,dx,ghost,bar,width)
    truth=predict(0.,False,True)
    y=truth.copy()
    keep=np.ones_like(y,dtype=bool)
    if noise=="hole":
        keep[truth==z]=False
    if noise=="transient":
        y[0,90:145]=z-.4
    options=list(itertools.product([0,1],repeat=3))
    losses=[]; future=[]; outputs=[]
    for p,h,n in options:
        shift=offset-4*p
        b=predict(shift,old and not h,not gap or n)
        outputs.append(b)
        losses.append(float(np.minimum(abs(b-y),.25)[keep].sum()))
        t=render(x,z,base*1.45,0,False,True,width)
        v=render(x,z,base*1.45,shift,old and not h,not gap or n,width)
        future.append(int((abs(t-v)>.1).sum()))
    choice=int(np.argmin(losses))
    # Difference between missing and filled predictions after fitting shared image shift.
    pred=predict(offset,old,False)
    filled=predict(offset,old,True)
    deriv=lambda bar:(predict(offset+1,old,bar)-predict(offset-1,old,bar))/2
    d=distance((pred-filled)[keep],np.column_stack([deriv(False)[keep],-deriv(True)[keep]]))
    return dict(layout=layout,z=z,base=base,pose=pose,ghost=old,gap=gap,noise=noise,
                distance=float(d),support=int((truth==z).sum()),uncertain=sum(x==min(losses) for x in losses),
                none=future[0],camera=future[4],retire=future[2],insert=future[1],
                picked=choice,joint=future[choice],oracle=min(future))


def run():
    rows=[one(*v) for v in itertools.product(range(4),(1.,2.,3.),(.01,.09),
          (0,1),(0,1),(0,1),("clean","hole","transient"))]
    assert len(rows)==576 and all(r["oracle"]==0 for r in rows)
    assert any(r["joint"] for r in rows if r["noise"]=="hole")
    assert distance(np.ones(2),np.ones((2,1)))<1.e-10
    assert abs(distance(np.array([1.,-1.]),np.ones((2,1)))-2**.5)<1.e-10
    save("synthetic",rows)


def save(name,rows):
    f=ROOT/"results"/(name+".csv")
    with f.with_suffix(".part").open("w",newline="") as t:
        w=csv.DictWriter(t,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    f.with_suffix(".part").replace(f)
    print(name,len(rows))


if __name__=="__main__":
    run()
