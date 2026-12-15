"""Frozen S4 map decisions for held-out rooms. No camera query or evaluation reads."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_fit import SEEDS,STEPS,BATCH,actions
from experiments.s2_inputs import OUT,FOLDS
from splatgain.birth import MENU
from splatgain.rayrisk import RayRisk,utility
from splatgain.layer_attention import LayerAttention
from splatgain.real.sequence import digest
from splatgain.contextual import objective
from splatgain.footprint import balanced

# Mode, supervision, local profile, hard feasibility
DESIGNS = {k:(k,"single",True,True) for k in
           ("physical","local","dense","self","wrong","reverse","symmetric","plain")}
for arch in ("physical","local"):
    for label,profile,mask in (("proxy",True,False),("two",True,False),("six",True,False),
                               ("raw",True,True),("long",True,True),("no_profile",False,True)):
        DESIGNS[arch+"_"+label] = (arch,label,profile,mask)
LAYERS = {mode+"_"+link:(mode,"single",False,True) for mode in ("query","pool","ordered")
          for link in ("softplus","log")}
LINKS = {mode+"_"+link:(mode,"single",True,True) for mode in ("physical","local")
         for link in ("log","scaled","split")}
SUITES = {"graph":DESIGNS,"layers":LAYERS,"links":LINKS}
S4 = ROOT/"results/s4"


def load_inputs(a,n,training):
    with np.load(a.proxy/(n+".npz"),allow_pickle=False) as f:
        features,c,identity,m = f["features"],f["counts"],f["identities"],str(f["manifest"])
        proxy = f["targets"] if training else None
    with np.load(a.graph/(n+".npz"),allow_pickle=False) as g:
        if m!=str(g["manifest"]) or not np.array_equal(g["identities"],identity) or not np.array_equal(g["counts"],c):
            raise ValueError("graph mismatch")
        local,edge,latest = (g[k] for k in ("local","edge","latest"))
        np.testing.assert_array_equal(features[:,:,2],latest[0])
        graph = json.loads((S4/"graph.json").read_bytes())["clips"][n]
        if digest(local,edge,latest)!=graph["hash"]:
            raise ValueError("wrong graph variant")
    if not training:
        return features,c,local,edge,latest,identity,m
    with np.load(a.label/(n+".npz"),allow_pickle=False) as t:
        if m!=str(t["manifest"]) or not np.array_equal(t["identities"],identity) or not np.array_equal(t["counts"],c):
            raise ValueError("label mismatch")
        events,seen = t["events"],t["seen"]
        if digest(events,t["unknown"],seen)!=json.loads((S4/"targets.json").read_bytes())["clips"][n]["hash"]:
            raise ValueError("wrong target source")
    return features[:-1],c[:-1],local[0,:-1],edge[0,:-1],proxy,events[:-1],seen[:-1]


def targets(proxy,y,seen,label):
    if not seen[:,:2].all():
        raise ValueError("missing short targets")
    if label=="proxy":
        return proxy[...,2:].mean(2)
    rates = y[...,int(label!="raw"),:]
    if label=="long":
        weights = seen.astype(np.float32)
        weights /= weights.sum(1,keepdims=True)
        rates = (rates*weights[:,None,:,None,None]).sum(2)
    else:
        rates = rates[:,:,:2].mean(2)
    if label=="two":
        return rates.reshape(*rates.shape[:-1],2,3).sum(-1)
    return rates


def training_set(a,names):
    if not set(names)<=set(FOLDS) or not names:
        raise ValueError("bad split")
    return tuple(np.concatenate(v) for v in zip(*(load_inputs(a,n,True) for n in names),strict=True))


def fit(train,design,seed,steps=STEPS):
    mode,label,profile,mask = next(v[design] for v in SUITES.values() if design in v)
    y = targets(*train[4:],label)
    data = tuple(torch.from_numpy(v) for v in (*train[:4],y))
    torch.manual_seed(seed)
    m = (LayerAttention(mode,design.split("_")[-1]) if design in LAYERS else
         RayRisk(mode,y.shape[-1],mask,local_features=profile,
                 link=design.split("_")[-1] if design in LINKS else "softplus"))
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(seed+700)
    trace = []
    for step in range(steps):
        ids = torch.randint(len(y),(BATCH,),generator=rng)
        x,c,local,edge,truth = (v[ids] for v in data)
        rates = m(x,c,local,edge)
        ok = c>0
        loss = objective(rates[ok],truth[ok],"poisson")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if step in (0,steps//2,steps-1):
            trace.append([step+1,float(loss.detach()),float(norm)])
    return m.eval(),trace


def state(model):
    return sha256(b"".join(v.numpy().tobytes() for v in model.state_dict().values())).hexdigest()


def choices(rates,c,permit,price=1.):
    raw = actions(utility(rates,price),c)
    return [v if flag else v.replace("6","0") for v,flag in zip(raw,permit,strict=True)]


@torch.no_grad()
def infer(model,design,n,test,permit):
    x,c,local,edge,latest = [torch.from_numpy(v) for v in test[:5]]
    rates = model(x,c,local[0],edge[0])
    if not torch.isfinite(rates).all():
        raise FloatingPointError("prediction")
    out = {design:choices(rates,c,permit)}
    drift = []
    if design in LAYERS and design.startswith(("query_","ordered_")):
        for route in ("wrong","uniform","zero"):
            alt = model(x,c,None,None,route)
            out[design+"_"+route] = choices(alt,c,permit)
    if design=="physical":
        for route in ("off","wrong","reverse","self"):
            alt = model(x,c,local[0],edge[0],route)
            out["cut_"+route] = choices(alt,c,permit)
    if design in ("physical","local"):
        for price in (.75,1.5,2.):
            out[f"{design}_cost{price:g}"] = choices(rates,c,permit,price)
        for i in range(1,len(local)):
            pert = x.clone()
            pert[:,:,2] = latest[i]
            changes = []
            for obs,l,e in ((x,local[0],edge[i]),(x,local[i],edge[i]),(pert,local[i],edge[i])):
                alternative = choices(model(obs,c,l,e),c,permit)
                changes.append(sum(a!=b for u,v in zip(out[design],alternative,strict=True)
                                   for a,b in zip(u,v,strict=True)))
            drift.append(changes)
    return out,drift,rates.numpy()


def job(job_spec):
    a,n,seed,design,permit = job_spec
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = [k for k in FOLDS if k!=n]
    train = training_set(a,names)
    m,trace = fit(train,design,seed)
    test = load_inputs(a,n,False)
    out,drift,rates = infer(m,design,n,test,permit)
    np.save(a.cache/(n+"_"+design+"_"+str(seed)+".npy"),rates,allow_pickle=False)
    return dict(held=n,train=names,seed=seed,design=design,trace=trace,params=sum(v.numel() for v in m.parameters()),
                weights=state(m),forecast=digest(rates),drift=drift),out


def main(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    a.cache.mkdir(exist_ok=False,parents=True)
    clips,permits = {},{}
    source = json.loads((ROOT/"results/s3/budget.json").read_bytes())["clips"]
    controls = json.loads((ROOT/"results/s3/balance.json").read_bytes())["clips"]
    for n in FOLDS:
        data = load_inputs(a,n,False)
        if data[-1]!=source[n]["manifest"]:
            raise ValueError("room drift")
        events = []
        permits[n] = []
        for j,(row,ctrl) in enumerate(zip(source[n]["events"],controls[n]["events"],strict=True)):
            if row["cohort_hash"]!=data[-2][j] or row["cohort_hash"]!=ctrl["cohort_hash"]:
                raise ValueError("ID drift")
            risk = row["report"]
            value = balanced(risk["pre"],risk["post"])
            if value!=ctrl["balance"]:
                raise ValueError("gate drift")
            permits[n].append(value>0)
            prior = {k:ctrl["choices"][k] for k in ("wide","geometry_aligned","backup_wide",
                     *(f"switch_{kind}_mean_{s}" for kind in ("mlp","coupled") for s in SEEDS))}
            events.append(dict(after=row["after"],cohort_hash=row["cohort_hash"],n=row["n"],choices=prior,balance=value))
        clips[n] = dict(manifest=data[-1],events=events,active=int((data[1]>0).sum()))
    fits = []
    suite = SUITES[a.suite]
    tasks = [(a,n,s,k,permits[n]) for k in suite for s in SEEDS for n in FOLDS]
    with ProcessPoolExecutor(a.workers) as pool:
        for ev,paths in pool.map(job,tasks):
            fits.append(ev)
            for label,seq in paths.items():
                for e,v in zip(clips[ev["held"]]["events"],seq,strict=True):
                    e["choices"][label+"_"+str(ev["seed"])] = v
            if len(fits)%12==0:
                print(len(fits),ev["design"],flush=True)
    result = dict(menu=MENU,designs=suite,steps=STEPS,batch=BATCH,torch=str(torch.__version__),fits=fits,clips=clips)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("proxy","graph","label","cache","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--suite",choices=tuple(SUITES),default="graph")
    main(p.parse_args())
