"""Small leave-room-out experts and frozen selection policies. No reference reads."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s5_select import S5,FOLDS,SEEDS,data,checkpoint,save_json
from splatgain.birth import MENU
from splatgain.hard import Expert,decide
from splatgain.contextual import objective
from splatgain.real.sequence import digest

DESIGNS = {m:(m,"joint") for m in ("attention","mlp","uniform")}
for method in ("attention","mlp"):
    for label in ("raw","consensus","early","late"):
        DESIGNS[method+"_"+label] = (method,label)


def example(a,n,label):
    x = data(a,n,False)
    with np.load(a.teacher/(n+".npz"),allow_pickle=False) as f:
        ref = json.loads((S5/"targets.json").read_bytes())["clips"][n]
        y = f["values"]
        if (digest(y)!=ref["hash"] or str(x["manifest"])!=str(f["manifest"]) or
            not np.array_equal(x["c"],f["counts"]) or not np.array_equal(x["ids"],f["identities"])):
            raise ValueError("teacher mismatch")
    column = {"raw":0,"consensus":2}.get(label,1)
    # Sample, region, observation, map clock, action, source, gain/harm.
    v = y[...,column,:].mean(2).swapaxes(2,3)
    if label=="early":
        v[...,1,:] = v[...,0,:]
    elif label=="late":
        v[...,0,:] = v[...,1,:]
    if len(v)+1!=len(x["x"]):
        raise ValueError("right-censoring error")
    return x["x"][:-1],x["t"][:-1],x["c"][:-1],v


def fit(a,names,s,design):
    mode,label = DESIGNS[design]
    if not names or not set(names)<=set(FOLDS):
        raise ValueError("unexpected training rooms")
    pieces = [example(a,n,label) for n in names]
    x,t,c,y = (torch.from_numpy(np.concatenate(v)) for v in zip(*pieces,strict=True))
    torch.manual_seed(s)
    model = Expert(mode)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(s+700)
    trace = []
    for step in range(64):
        ids = torch.randint(len(x),(8,),generator=rng)
        active = c[ids]>0
        out = model(x[ids][active],t[ids][active])
        loss = objective(out,y[ids][active],"poisson")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if step in (0,31,63):
            trace.append([step+1,float(loss.detach()),float(norm)])
    return model.eval(),trace


def splice(local,choices,group):
    selected = np.asarray(group,int)
    old = np.array(list(map(int,local)))
    old[selected] = choices[selected]
    return "".join(map(str,old))


@torch.no_grad()
def predict(model,d,selection,tag):
    x,t = (torch.from_numpy(d[k]).flatten(0,1) for k in ("x","t"))
    pred = model(x,t)
    if not torch.isfinite(pred).all():
        raise FloatingPointError("nonfinite rates")
    def to_ids(p,score="mean"):
        return decide(p,score).numpy().reshape(-1,48)
    paths = {tag:("mixed",to_ids(pred))}
    if tag in ("attention","mlp"):
        for route in ("random","gap","conflict","high","full","eighth","half"):
            paths[tag+"_"+route] = (route,paths[tag][1])
        for choice in ("early","late","floor","guard"):
            paths[tag+"_use_"+choice] = ("mixed",to_ids(pred,choice))
    if tag=="attention":
        for route in ("off","wrong","unordered","uniform"):
            paths["cut_"+route] = ("mixed",to_ids(model(x,t,route)))
    out = {}
    for k,(route,choices) in paths.items():
        out[k] = [splice(e["actions"],v,e["groups"][route])
                  for e,v in zip(selection["events"],choices,strict=True)]
    return out,pred.numpy().reshape(len(d["x"]),48,6,2,2)


def worker(task):
    a,n,s,k = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [r for r in FOLDS if r!=n]
    m,trace = fit(a,names,s,k)
    weights = checkpoint(m,a.folder/f"{n}_{k}_{s}.npz")
    report = dict(held=n,train=names,seed=s,design=k,trace=trace,weights=weights,
                  params=sum(v.numel() for v in m.parameters()))
    choices = {}
    if n in FOLDS:
        selection = json.loads((S5/"select.json").read_bytes())["clips"][n][str(s)]
        x = data(a,n,False)
        if x["ids"].tolist()!=[v["cohort_hash"] for v in selection["events"]]:
            raise ValueError("cohort drift")
        choices,v = predict(m,x,selection,k)
        report["prediction"] = digest(v)
        np.save(a.folder/f"{n}_{k}_{s}.npy",v,allow_pickle=False)
    return report,choices


def main(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    a.folder.mkdir(exist_ok=False,parents=True)
    raw = (S5/"select.json").read_bytes()
    first = json.loads(raw)["clips"]
    controls = json.loads((ROOT/"results/s3/balance.json").read_bytes())["clips"]
    clips = {}
    for n in FOLDS:
        rows = []
        for i,ref in enumerate(controls[n]["events"]):
            base = {f"base_{s}":first[n][str(s)]["events"][i]["actions"] for s in SEEDS}
            base.update({k:ref["choices"][k] for k in ("wide","geometry_aligned",
                         *(f"switch_mlp_mean_{s}" for s in SEEDS))})
            if ref["cohort_hash"]!=first[n]["11"]["events"][i]["cohort_hash"]:
                raise ValueError("different cohort")
            rows.append(dict(n=ref["n"],after=ref["after"],cohort_hash=ref["cohort_hash"],choices=base))
        clips[n] = dict(manifest=controls[n]["manifest"],events=rows)
    fits = []
    tasks = [(a,n,s,k) for k in DESIGNS for s in SEEDS for n in (*FOLDS,"meeting")]
    with ProcessPoolExecutor(a.workers) as pool:
        for ev,paths in pool.map(worker,tasks):
            fits.append(ev)
            for name,seq in paths.items():
                for row,v in zip(clips[ev["held"]]["events"],seq,strict=True):
                    row["choices"][name+"_"+str(ev["seed"])] = v
            if len(fits)%15==0:
                print(len(fits),ev["design"],flush=True)
    save_json(a.output,dict(selection=sha256(raw).hexdigest(),menu=MENU,steps=64,batch=8,
                            designs=DESIGNS,torch=str(torch.__version__),fits=fits,clips=clips))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs","teacher","folder","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    main(p.parse_args())
