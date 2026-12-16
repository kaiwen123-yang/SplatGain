"""Freeze selected Gaussian identity and time-ordered physical evidence. Map only."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_evidence import room,FOLDS,digest
from experiments.s2_inputs import write
from splatgain.multiview import Probe


def generate(a,n,probe):
    rec,_,frames,batches = room(a.work,n)
    with np.load(a.inputs/(n+".npz"),allow_pickle=False) as f:
        if str(f["manifest"])!=rec["manifest"] or [digest(g) for _,g in batches]!=f["ids"].tolist():
            raise ValueError("input drift")
        count = f["c"]
    history,identity,cost = [],[],[]
    for i,(field,g) in enumerate(batches):
        triplet = frames[3*i:3*i+3]
        t = perf_counter()
        tokens,ids = probe(field,g,triplet,np.arange(48))
        elapsed = (perf_counter()-t)*1000
        subset = np.arange(i%4,48,4)[::-1]
        t = perf_counter()
        x,h = probe(field,g,triplet,subset)
        cost.append([elapsed,(perf_counter()-t)*1000])
        np.testing.assert_array_equal(x,tokens[subset])
        np.testing.assert_array_equal(h,ids[subset])
        np.testing.assert_array_equal((ids>=0).any(-1),count[i]>0)
        history.append(tokens)
        identity.append(ids)
    x,h = np.stack(history),np.stack(identity)
    np.savez(a.folder/(n+".npz"),tokens=x,points=h,manifest=rec["manifest"])
    valid = h>=0
    tracked = (x[...,0]>0).sum(-1)
    print(n,int(valid.sum()),int((tracked==3).sum()),flush=True)
    return dict(hash=digest(x,h),present=np.bincount(tracked[valid],minlength=4).tolist(),
                total=int(valid.sum()),cost_ms=cost,cohorts=[digest(g) for _,g in batches])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    for k in ("inputs","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    probe = Probe()
    write(a.output,dict(clips={n:generate(a,n,probe) for n in FOLDS}))
