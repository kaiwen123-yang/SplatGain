"""Post-hoc reranker diagnostics. Do not change any S5 primary result."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_fit import S5,FOLDS,SEEDS,example,checkpoint,data,save_json,splice,Expert,objective
from splatgain.birth import MENU
from splatgain.hard import score,decide

CASES = {"long":(192,False),"rank":(64,True),"longrank":(192,True)}


def relative(rates,y):
    """Pairwise logistic on two clocks and the average, with keep included. Equal targets abstain."""
    def values(a):
        v = a[...,0]-a[...,1]
        v = torch.cat((v,v.mean(-1,keepdim=True)),-1)
        return torch.cat((torch.zeros_like(v[:,:1]),v),1)
    p,t = map(values,(rates,y))
    delta = t[:,:,None]-t[:,None,:]
    mask = delta>0
    weight = delta.relu().sqrt().clamp_max(3.)*mask
    loss = F.softplus(p[:,None,:]-p[:,:,None])*weight
    return loss.sum()/weight.sum().clamp_min(1.)


def worker(job):
    a,n,mode,s,use_rank = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [h for h in FOLDS if h!=n]
    raw = [example(a,r,"joint") for r in names]
    x,t,c,y = (torch.from_numpy(np.concatenate(v)) for v in zip(*raw,strict=True))
    torch.manual_seed(s)
    m = Expert(mode)
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(s+700)
    trace,outputs = [],[]
    for step in range(1,193):
        ids = torch.randint(len(x),(8,),generator=rng)
        active = c[ids]>0
        p = m(x[ids][active],t[ids][active])
        target = y[ids][active]
        loss = objective(p,target,"poisson")
        if use_rank:
            loss = loss+.25*relative(p,target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if step in (1,64,128,192):
            trace.append([step,float(loss.detach()),float(norm)])
        if step in (64,192):
            if step==64 and not use_rank:
                from experiments.s4_fit import state
                ref = json.loads((S5/"fits.json").read_bytes())["fits"]
                expected = next(v["weights"] for v in ref if (v["held"],v["seed"],v["design"])==(n,s,mode))
                if state(m)!=expected:
                    raise ValueError("primary control not reproduced")
                continue
            case = next(k for k,v in CASES.items() if v==(step,use_rank))
            name = mode+"_"+case
            weights = checkpoint(m,a.folder/f"{n}_{name}_{s}.npz")
            report = dict(held=n,train=names,design=name,seed=s,weights=weights,trace=trace.copy())
            with torch.no_grad():
                paths = {} if n=="meeting" else predict(a,n,m,s,mode,case)
            outputs.append((report,paths))
    return outputs


def predict(a,n,model,s,mode,case):
    obs = data(a,n,False)
    x,t = (torch.from_numpy(obs[k]).flatten(0,1) for k in ("x","t"))
    selection = json.loads((S5/"select.json").read_bytes())["clips"][n][str(s)]["events"]
    local = torch.tensor([list(map(int,r["actions"])) for r in selection]).flatten()
    name = mode+"_"+case
    out = {}
    pred = model(x,t)
    v = score(pred)
    opt = decide(pred)
    scores = torch.cat((torch.full_like(v[:,:1],.1),v),1)
    diff = scores.max(1).values-scores.gather(1,local[:,None]).squeeze(1)
    careful = torch.where(diff>.05,opt,local)
    specs = [(name,"mixed",opt),(name+"_safe","mixed",careful),(name+"_full","full",opt)]
    if case=="longrank":
        specs.extend([(name+"_"+k,k,opt) for k in ("conflict","random","gap")])
        specs.append((name+"_early","mixed",decide(pred,"early")))
        if mode=="attention":
            for route in ("wrong","off"):
                specs.append((name+"_"+route,"mixed",decide(model(x,t,route))))
    for key,route,ids in specs:
        out[key] = [splice(row["actions"],a,row["groups"][route])
                    for row,a in zip(selection,ids.reshape(-1,48).numpy(),strict=True)]
    return out


def main(a):
    raw = (S5/"fits.json").read_bytes()
    docs = json.loads(raw)["clips"]
    for doc in docs.values():
        for e in doc["events"]:
            e["choices"] = {k:v for k,v in e["choices"].items() if k.startswith(("base_","switch_mlp_mean_"))}
    a.folder.mkdir(exist_ok=False,parents=True)
    tasks = [(a,n,m,s,ranking) for ranking in (True,False) for m in ("attention","mlp")
             for n in (*FOLDS,"meeting") for s in SEEDS]
    fits = []
    with ProcessPoolExecutor(a.workers) as pool:
        for values in pool.map(worker,tasks):
            for ev,paths in values:
                fits.append(ev)
                for k,rows in paths.items():
                    for row,text in zip(docs[ev["held"]]["events"],rows,strict=True):
                        row["choices"][k+"_"+str(ev["seed"])] = text
                if len(fits)%15==0:
                    print(len(fits),flush=True)
    save_json(a.output,dict(menu=MENU,source=sha256(raw).hexdigest(),fits=fits,clips=docs))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("inputs","teacher","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    main(p.parse_args())
