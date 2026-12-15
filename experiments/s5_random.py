"""Offline matched random opportunity distribution. Fixed oracle labels are never exported to a trainer."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_inputs import FOLDS,digest,write

S5 = ROOT/"results/s5"


def run(a):
    info,ref = (json.loads((S5/(k+".json")).read_bytes())["clips"] for k in ("select","opportunity"))
    rng = np.random.default_rng(6701)
    totals = np.zeros((a.repeats,2))
    result = {}
    for n in FOLDS:
        q = np.load(a.folder/(n+".npy"),allow_pickle=False)
        if digest(q)!=ref[n]["hash"]:
            raise ValueError("different oracle")
        values = q[...,3]
        trial = np.zeros_like(totals)
        for doc in info[n].values():
            for i,e in enumerate(doc["events"]):
                base = np.array(list(map(int,e["actions"])))
                ids = np.array(e["groups"]["full"])
                k = len(e["groups"]["mixed"])
                draws = ids[np.argpartition(rng.random((a.repeats,len(ids))),k-1,axis=1)[:,:k]]
                for j in (0,1):
                    v = values[i,j]
                    regret = v.max(1)-v[np.arange(48),base]
                    trial[:,j] += regret[draws].sum(1)
        totals += trial
        result[n] = dict(mean=trial.mean(0).tolist(),p025=np.percentile(trial,2.5,axis=0).tolist(),
                         p975=np.percentile(trial,97.5,axis=0).tolist())
    return dict(repeats=a.repeats,seed=6701,mean=totals.mean(0).tolist(),max=totals.max(0).tolist(),
                p025=np.percentile(totals,2.5,axis=0).tolist(),p975=np.percentile(totals,97.5,axis=0).tolist(),clips=result)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=1000)
    a = p.parse_args()
    write(a.output,run(a))
