"""Nested, signed marginal benefit calibration and baseline selection controls."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s6_expert import S6,FOLDS,ALL,SEEDS,inputs,digest,checkpoint,save_json
from splatgain.callvalue import Benefit,route
from splatgain.contextual import objective


def price_proxy(a,names):
    docs = json.loads((S6/"probe.json").read_bytes())["clips"]
    matrix,times = [],[]
    for n in names:
        info = json.loads((ROOT/"results/s2/maps.json").read_bytes())["clips"][n]
        for i,pair in enumerate(docs[n]["cost_ms"]):
            points = info["events"][3*i+2]["points"]
            for size,time in zip((48,12),pair):
                matrix.append([points/10000.,size])
                times.append(time)
    return np.linalg.lstsq(matrix,times,rcond=None)[0].clip(0).tolist()


def samples(a,held,n,seed,kind):
    key = f"{held}_{n}_{seed}"
    if held==n:
        raise ValueError("outer leakage")
    obs,_ = inputs(a,n)
    oof = json.loads((ROOT/"results/s5/oof.json").read_bytes())["episodes"]
    entry = next(v for v in oof if v["tag"]==key)
    p = np.load(a.oof/(key+".npy"),allow_pickle=False)
    if digest(p)!=entry["prediction"] or set(entry["train"])!=set(FOLDS)-{n,held}:
        raise ValueError("wrong inner local")
    expected = json.loads((S6/"calls.json").read_bytes())["episodes"][key]
    with np.load(a.calls/(key+".npz"),allow_pickle=False) as f:
        y = f["changes"]
        if digest(y,f["swaps"],f["actions"])!=expected["hash"]:
            raise ValueError("different pairs")
    target = y[...,1]
    if kind=="consensus":
        target = y[...,2]
    elif kind=="raw":
        target = y[...,0]
    elif kind=="agree":
        target = np.where(target*y[...,2]>0,target,0.)
    valid = obs["c"][:-1]>0
    return obs["x"][:-1][valid],p[:-1][valid],obs["r"][:-1][valid].astype(np.float32),target[valid]


def job(spec):
    a,held,s,kind = spec
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [n for n in FOLDS if n!=held]
    values = [samples(a,held,n,s,kind) for n in names]
    x,p,r,t = (torch.from_numpy(np.concatenate(v)) for v in zip(*values,strict=True))
    y = torch.stack((t.relu(),(-t).relu()),-1)
    cost = price_proxy(a,names)
    torch.manual_seed(s)
    model = Benefit()
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    rng = torch.Generator().manual_seed(s+700)
    trace = []
    for i in range(192):
        idx = torch.randint(len(x),(128,),generator=rng)
        out = model(x[idx],p[idx],r[idx])
        loss = objective(out,y[idx],"poisson")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if i in (0,95,191):
            trace.append(float(loss.detach()))
    h = checkpoint(model.eval(),a.folder/f"{held}_{kind}_{s}.npz")
    return dict(held=held,train=names,kind=kind,seed=s,weights=h,trace=trace,cost=cost,
                active=len(x),changed=(t!=0).sum((0,2)).tolist())


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("inputs","probe","oof","calls","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    tasks = [(a,n,s,k) for n in ALL for k in ("joint","consensus","agree","raw") for s in SEEDS]
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(job,tasks))
    save_json(a.output,dict(fits=rows))
