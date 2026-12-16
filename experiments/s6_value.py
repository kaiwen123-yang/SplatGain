"""Fit continuation values on strictly disjoint rooms. No reference labels."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_select import FOLDS,SEEDS,digest,checkpoint,save_json
from splatgain.duration import Value
from splatgain.retention import roll
from splatgain.contextual import objective


def examples(a,n,kind):
    with np.load(a.ages/(n+".npz"),allow_pickle=False) as f:
        x,y,valid = f["x"],f["y"],f["present"]
        lock = json.loads((ROOT/"results/s6/ages.json").read_bytes())["clips"][n]
        if digest(x,y,valid)!=lock["hash"] or str(f["manifest"])!=lock["manifest"]:
            raise ValueError("window mismatch")
    # Average clocks only when both are present. Zero change is a valid observation.
    signal = y[...,1] if kind!="vote" else y[...,2]
    reward = (signal*valid).sum(-1)/valid.sum(-1).clip(1)
    available = valid[...,1]
    target = roll(reward,available,0. if kind=="immediate" else .8)
    return x[available],target[available].astype(np.float32),reward[available]


def job(task):
    a,held,seed,kind = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [n for n in FOLDS if n!=held]
    d = [examples(a,n,kind) for n in names]
    x,target = [torch.from_numpy(np.concatenate([r[j] for r in d])) for j in (0,1)]
    y = torch.stack((target.relu(),(-target).relu()),-1)
    torch.manual_seed(seed)
    m = Value()
    opt = torch.optim.AdamW(m.parameters(),lr=.004)
    rng = torch.Generator().manual_seed(900+seed)
    trace = []
    for i in range(192):
        ids = torch.randint(len(x),(256,),generator=rng)
        _,p = m(x[ids])
        loss = objective(p,y[ids],"poisson")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if i in (0,95,191):
            trace.append(float(loss.detach()))
    h = checkpoint(m.eval(),a.folder/f"{held}_{kind}_{seed}.npz")
    r = dict(train=names,held=held,kind=kind,seed=seed,weights=h,trace=trace)
    if held in FOLDS:
        v,z,reward = examples(a,held,kind)
        with torch.no_grad():
            estimate = m(torch.from_numpy(v))[0].numpy()
        take = estimate>0
        r["offline"] = dict(total=len(v),continued=int(take.sum()),beneficial=int((take&(z>0)).sum()),
                            adverse=int((take&(z<0)).sum()),gain=float(reward[take].sum()),
                            always=float(reward.sum()),best=float(reward.clip(0).sum()))
    return r


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("ages","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    tasks = [(a,n,s,kind) for n in (*FOLDS,"meeting") for s in SEEDS
             for kind in ("learned","immediate","vote")]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(job,tasks))
    save_json(a.output,dict(fits=rows))
