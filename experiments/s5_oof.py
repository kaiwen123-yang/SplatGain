"""Nested out-of-fold local scores. Neither outer room nor inner target enters a fit."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_select import FOLDS,SEEDS,Direct,data,fit,state,digest,save_json,S5,restore


def job(task):
    a,names,s = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    test = [n for n in FOLDS if n not in names]
    if len(names)==3:
        n = test[0]
        sel = json.loads((S5/"select.json").read_bytes())["clips"][n][str(s)]
        m = restore(Direct("local"),a.local/f"{n}_base_{s}.npz",sel["weights"])
    else:
        pieces = [data(a,n,True) for n in names]
        train = tuple(torch.from_numpy(np.concatenate(t)) for t in zip(*pieces,strict=True))
        m = fit(train,"local",s)
    report = []
    for n in test:
        held = next((k for k in test if k!=n),"meeting")
        obs = data(a,n,False)
        with torch.no_grad():
            pred = m(torch.from_numpy(obs["x"]),torch.from_numpy(obs["c"])).numpy()
        if len(names)==3 and digest(pred)!=sel["prediction"]:
            raise ValueError("different outer control")
        tag = f"{held}_{n}_{s}"
        np.save(a.folder/(tag+".npy"),pred,allow_pickle=False)
        report.append(dict(held=held,target=n,train=names,seed=s,tag=tag,weights=state(m),prediction=digest(pred)))
    return report


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("inputs","label","local","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    a.folder.mkdir(exist_ok=False,parents=True)
    tasks = [(a,t,s) for m in (2,3) for t in combinations(FOLDS,m) for s in SEEDS]
    with ProcessPoolExecutor(a.workers) as pool:
        reports = [row for batch in pool.map(job,tasks) for row in batch]
    save_json(a.output,dict(episodes=reports))
