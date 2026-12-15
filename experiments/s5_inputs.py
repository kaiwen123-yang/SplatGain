"""Prepare candidate-locked current inputs on mapping observations only."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import room,FOLDS,digest
from experiments.s2_inputs import write
from splatgain.direct import descriptor
from splatgain.surfaces import surfaces
from splatgain.footprint import radius


def run(n,a):
    rec,_,frames,prefix = room(a.work,n)
    x,r,t,c,ids = [],[],[],[],[]
    for i,(field,g) in enumerate(prefix):
        views = frames[i*3:i*3+3]
        x.append(descriptor(field,g,views))
        t.append(surfaces(field,g,views[-1],np.arange(48)))
        r.append(radius(field,g))
        c.append(np.bincount(g[g>=0],minlength=48))
        ids.append(digest(g))
    x,r,t,c = map(np.stack,(x,r,t,c))
    np.testing.assert_array_equal(c,t[...,1].sum(2))
    np.savez(a.folder/(n+".npz"),x=x,t=t,c=c,r=r,ids=np.array(ids),manifest=rec["manifest"])
    layers = t.reshape(len(t),48,4,4,-1)
    counts = layers[...,0]>0
    print(n,len(t),flush=True)
    return dict(hash=digest(x,t,c,r),manifest=rec["manifest"],active=int((c>0).sum()),
                layered=int(((counts[...,:3].sum(-1)>1).any(-1)&(c>0)).sum()),
                density=t.astype(float).sum((0,1,2)).tolist())


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    write(a.output,dict(clips={n:run(n,a) for n in FOLDS}))
