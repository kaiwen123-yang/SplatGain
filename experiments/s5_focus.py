"""Cross-fitted residual ranking. Uses no reference labels and no query selection."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_select import S5,SEEDS,FOLDS,data,checkpoint,initial,select,Direct,restore,save_json,digest
from experiments.s5_fit import example,splice,MENU
from splatgain.correction import Correction,correction_loss

DESIGNS = {f"{kind}_{which}":(kind,which) for which in ("mixed","all","conflict","random")
           for kind in ("attention","mlp")}


def prep(a,held,n,s,which,lock):
    x,t,c,y = example(a,n,"joint")
    tag = f"{held}_{n}_{s}"
    meta = lock[tag]
    p = np.load(a.oof/(tag+".npy"),allow_pickle=False)
    if digest(p)!=meta["prediction"] or set(meta["train"])!=set(FOLDS)-{held,n}:
        raise ValueError("inner leakage")
    mask = np.zeros_like(c,bool)
    for i in range(len(x)):
        _,gap = initial(p[i],c[i])
        selected = select(x[i],c[i],gap,which,.25,s,i)
        mask[i,selected] = True
    return x,t,p[:-1],y,mask


def worker(job):
    a,n,s,key = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mode,which = DESIGNS[key]
    names = [r for r in FOLDS if r!=n]
    lock = {v["tag"]:v for v in json.loads((S5/"oof.json").read_bytes())["episodes"]}
    vals = [prep(a,n,h,s,which,lock) for h in names]
    x,t,p,y,mask = (torch.from_numpy(np.concatenate(z)) for z in zip(*vals,strict=True))
    torch.manual_seed(s)
    m = Correction(mode)
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(s+700)
    trace = []
    for step in range(1,129):
        ids = torch.randint(len(x),(8,),generator=rng)
        active = mask[ids]
        base = p[ids][active]
        scores = m(x[ids][active],t[ids][active],base)
        loss = correction_loss(scores,base,y[ids][active])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if step in (1,64,128):
            trace.append([step,float(loss.detach()),float(norm)])
    weights = checkpoint(m,a.folder/f"{n}_{key}_{s}.npz")
    log = dict(held=n,seed=s,train=names,design=key,weights=weights,trace=trace,
               params=sum(v.numel() for v in m.parameters()),active=int(mask.sum()))
    paths = {}
    if n in FOLDS:
        first = json.loads((S5/"select.json").read_bytes())["clips"][n][str(s)]
        sample = data(a,n,False)
        local = restore(Direct("local"),a.local/f"{n}_base_{s}.npz",first["weights"])
        with torch.no_grad():
            x,t,c = (torch.from_numpy(sample[k]) for k in ("x","t","c"))
            p = local(x,c)
            if digest(p.numpy())!=first["prediction"]:
                raise ValueError("local forecast mismatch")
            m.eval()
            def evaluate(route="normal",careful=False):
                return m.adjust(x.flatten(0,1),t.flatten(0,1),p.flatten(0,1),route,careful).numpy().reshape(-1,48)
            choices = evaluate()
            specs = [(key,"mixed",choices)]
            if which in ("conflict","random"):
                specs.append((key+"_same",which,choices))
            if which=="mixed":
                for method in ("full","random","conflict","gap","high"):
                    specs.append((key+"_"+method,method,choices))
                specs.append((key+"_safe","mixed",evaluate(careful=True)))
                if mode=="attention":
                    for path in ("wrong","off","unordered"):
                        specs.append((key+"_"+path,"mixed",evaluate(path)))
            for k,route,actions in specs:
                paths[k] = [splice(e["actions"],v,e["groups"][route])
                            for e,v in zip(first["events"],actions,strict=True)]
    return log,paths


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("inputs","teacher","local","oof","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    a.folder.mkdir(exist_ok=False,parents=True)
    raw = (S5/"fits.json").read_bytes()
    docs = json.loads(raw)["clips"]
    for doc in docs.values():
        for e in doc["events"]:
            e["choices"] = {k:v for k,v in e["choices"].items() if k.startswith(("base_","switch_mlp_mean_"))}
    fits = []
    tasks = [(a,n,s,k) for k in DESIGNS for n in (*FOLDS,"meeting") for s in SEEDS]
    with ProcessPoolExecutor(a.workers) as pool:
        for ev,paths in pool.map(worker,tasks):
            fits.append(ev)
            for k,seq in paths.items():
                for e,text in zip(docs[ev["held"]]["events"],seq,strict=True):
                    e["choices"][k+"_"+str(ev["seed"])] = text
            if len(fits)%15==0:
                print(len(fits),ev["design"],flush=True)
    save_json(a.output,dict(menu=MENU,source=sha256(raw).hexdigest(),fits=fits,clips=docs,steps=128))
