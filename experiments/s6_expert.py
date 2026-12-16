"""Cross-fit the expert independently from the cheap proposal. Map frames only."""
from argparse import ArgumentParser
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_select import S5,SEEDS,FOLDS,checkpoint,save_json,restore,Direct,data,digest
from experiments.s5_fit import example
from experiments.s5_retry import relative
from splatgain.point_expert import PointExpert
from splatgain.hard import decide
from splatgain.contextual import objective

S6 = ROOT/"results/s6"
ALL = (*FOLDS,"meeting")


def inputs(a,n):
    obs = data(a,n,False)
    lock = json.loads((S6/"probe.json").read_bytes())["clips"][n]
    with np.load(a.probe/(n+".npz"),allow_pickle=False) as f:
        t = f["tokens"]
        if (lock["hash"]!=digest(t,f["points"]) or lock["cohorts"]!=obs["ids"].tolist()
                or str(f["manifest"])!=str(obs["manifest"])):
            raise ValueError("probe drift")
    return obs,t


def fit(a,names,s,mode):
    pieces = []
    for n in names:
        obs,t = inputs(a,n)
        _,_,c,y = example(a,n,"joint")
        pieces.append((obs["x"][:-1][c>0],t[:-1][c>0],y[c>0]))
    x,t,y = [torch.from_numpy(np.concatenate(v)) for v in zip(*pieces,strict=True)]
    torch.manual_seed(s)
    m = PointExpert(mode)
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(s+700)
    trace = []
    for i in range(192):
        idx = torch.randint(len(x),(128,),generator=rng)
        p = m(x[idx],t[idx])
        loss = objective(p,y[idx],"poisson")+.25*relative(p,y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if i in (0,63,191):
            trace.append(float(loss.detach()))
    return m.eval(),trace


def tag(names,seed,mode):
    return "".join(str(FOLDS.index(n)) for n in names)+f"_{mode}_{seed}"


def job(task):
    a,names,s,mode = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m,trace = fit(a,names,s,mode)
    key = tag(names,s,mode)
    h = checkpoint(m,a.folder/(key+".npz"))
    output = {}
    for n in FOLDS:
        if n in names:
            continue
        d,t = inputs(a,n)
        x,t = (torch.from_numpy(v).flatten(0,1) for v in (d["x"],t))
        with torch.no_grad():
            v = m(x,t)
            choices = {}
            routes = ("normal","wrong","current","off","uniform") if len(names)==3 else ("normal",)
            for route in routes:
                p = v if route=="normal" else m(x,t,route)
                ids = decide(p).reshape(-1,48).numpy()
                ids[d["c"]==0] = 0
                choices[route] = ["".join(map(str,row)) for row in ids]
        output[n] = dict(choices=choices,hash=digest(v.numpy()))
    return dict(seed=s,train=names,mode=mode,weights=h,key=key,trace=trace,
                params=sum(t.numel() for t in m.parameters()),outputs=output)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("inputs","teacher","probe","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    if a.output.exists():
        raise FileExistsError(a.output)
    tasks = [(a,t,s,mode) for r in (2,3,4) for t in combinations(FOLDS,r)
             for s in SEEDS for mode in ("attention","mlp")]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(job,tasks):
            rows.append(row)
            if len(rows)%6==0:
                print(len(rows),row["key"],flush=True)
    save_json(a.output,dict(fits=rows,steps=192,batch=128))
