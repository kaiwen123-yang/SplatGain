"""Fit a local opportunity router with independent nested local forecasts."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_focus import prep,example,splice,S5,FOLDS,SEEDS,save_json,data,checkpoint,restore,Direct,Correction,MENU
from splatgain.contextual import objective
from splatgain.hard import Expert,decide
from splatgain.opportunity import Opportunity,opportunity_target,pick


def train(a,n,s,agree):
    info = {e["tag"]:e for e in json.loads((S5/"oof.json").read_bytes())["episodes"]}
    names = [h for h in FOLDS if h!=n]
    rows = []
    for h in names:
        x,_,p,y,mask = prep(a,n,h,s,"all",info)
        b = example(a,h,"consensus")[-1]
        rows.append((x,p,y,b,mask))
    x,p,y,b,valid = (torch.from_numpy(np.concatenate(t)) for t in zip(*rows,strict=True))
    torch.manual_seed(s)
    model = Opportunity()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(s+700)
    trace = []
    for step in range(128):
        idx = torch.randint(len(x),(8,),generator=rng)
        m = valid[idx]
        rates = p[idx][m]
        label = opportunity_target(rates,y[idx][m],b[idx][m] if agree else None)
        pred = model(x[idx][m],rates)
        loss = objective(pred,label,"poisson")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if step in (0,63,127):
            trace.append(float(loss.detach()))
    return model.eval(),trace,names


def expert(n,s,k,a):
    focus = k.endswith("_mixed")
    doc = json.loads((S5/("focus.json" if focus else "retry.json")).read_bytes())
    w = next(v for v in doc["fits"] if (v["held"],v["seed"],v["design"])==(n,s,k))
    if n in w["train"]:
        raise ValueError("split drift")
    net = (Correction if focus else Expert)(k.split("_")[0])
    folder = a.focus if focus else a.retry
    return restore(net,folder/f"{n}_{k}_{s}.npz",w["weights"])


def worker(args):
    a,n,s,agree = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model,trace,names = train(a,n,s,agree)
    kind = "agree" if agree else "primary"
    h = checkpoint(model,a.folder/f"{n}_{kind}_{s}.npz")
    report = dict(held=n,seed=s,train=names,kind=kind,trace=trace,weights=h)
    paths = {}
    if n in FOLDS:
        obs = data(a,n,False)
        first = json.loads((S5/"select.json").read_bytes())["clips"][n][str(s)]
        local = restore(Direct("local"),a.local/f"{n}_base_{s}.npz",first["weights"])
        x,t,c = (torch.from_numpy(obs[k]) for k in ("x","t","c"))
        with torch.no_grad():
            p = local(x,c)
            query = model(x.flatten(0,1),p.flatten(0,1)).reshape(len(x),48,4)
            locations = {k:[pick(pred,count,k).tolist() for pred,count in zip(query,c,strict=True)]
                         for k in ("regret","harm","utility")}
            report["selection"] = locations
            for design,short in (("attention_mixed","ca"),("mlp_mixed","cm"),
                                 ("attention_long","la"),("mlp_long","lm")):
                m = expert(n,s,design,a)
                args = x.flatten(0,1),t.flatten(0,1)
                out = m.adjust(*args,p.flatten(0,1)) if short[0]=="c" else decide(m(*args))
                for key,masks in locations.items():
                    label = f"{kind}_{short}_{key}"
                    paths[label] = [splice(row["actions"],v,g) for row,v,g in
                        zip(first["events"],out.numpy().reshape(-1,48),masks,strict=True)]
    return report,paths


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("inputs","teacher","local","oof","focus","retry","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    if a.output.exists():
        p.error("fresh output required")
    a.folder.mkdir(exist_ok=False,parents=True)
    raw = (S5/"focus.json").read_bytes()
    docs = json.loads(raw)["clips"]
    for d in docs.values():
        for e in d["events"]:
            e["choices"] = {k:v for k,v in e["choices"].items() if k.startswith("base_")}
    tasks = [(a,n,s,agree) for agree in (False,True) for n in (*FOLDS,"meeting") for s in SEEDS]
    fits = []
    with ProcessPoolExecutor(a.workers) as pool:
        for ev,paths in pool.map(worker,tasks):
            fits.append(ev)
            for k,seq in paths.items():
                for e,v in zip(docs[ev["held"]]["events"],seq,strict=True):
                    e["choices"][k+"_"+str(ev["seed"])] = v
    save_json(a.output,dict(menu=MENU,source=sha256(raw).hexdigest(),fits=fits,clips=docs))
