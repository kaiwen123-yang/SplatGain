"""Exploratory sparse signed-value model. Fit only on the inner expert swaps."""
from argparse import ArgumentParser
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s6_gate import samples,price_proxy
from experiments.s6_expert import ALL,FOLDS,SEEDS,S6,checkpoint,save_json
from splatgain.hurdle import Hurdle,loss


def job(args):
    a,held,s = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [n for n in FOLDS if n!=held]
    rows = []
    for n in names:
        for j in SEEDS:
            x,p,r,y = samples(a,held,n,j,"joint")
            with np.load(a.calls/f"{held}_{n}_{j}.npz",allow_pickle=False) as f:
                with np.load(a.inputs/(n+".npz"),allow_pickle=False) as batch:
                    changed = f["swaps"][batch["c"][:-1]>0]
            if np.any(y[~changed]!=0):
                raise ValueError("change conditioning")
            rows.append((x,p,r,y,changed))
    x,p,r,y,changed = [torch.from_numpy(np.concatenate(v)) for v in zip(*rows,strict=True)]
    torch.manual_seed(s)
    m = Hurdle()
    opt = torch.optim.AdamW(m.parameters(),lr=.003)
    rng = torch.Generator().manual_seed(s+900)
    trace = []
    for i in range(256):
        ix = torch.randint(len(x),(384,),generator=rng)
        result = loss(m(x[ix],p[ix],r[ix]),y[ix],changed[ix])
        opt.zero_grad(set_to_none=True)
        result.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if i in (0,127,255):
            trace.append(float(result.detach()))
    weights = checkpoint(m.eval(),a.folder/f"{held}_{s}.npz")
    return dict(train=names,held=held,seed=s,weights=weights,trace=trace,cost=price_proxy(a,names))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("inputs","probe","calls","oof","folder","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(job,[(a,n,s) for n in ALL for s in SEEDS]))
    save_json(a.output,dict(fits=rows))
