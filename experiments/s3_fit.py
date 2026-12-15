"""Small CPU fits. Freeze the full sequence of decisions before opening query views."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s2_fit import SEEDS,BATCH,STEPS,FOLDS,OUT,MENU,CohortModel,actions
from splatgain.contextual import Remove,Gated,objective
from splatgain.real.sequence import digest

# Architecture, observed features, label attribution, raw fraction, loss.
DESIGNS = {name:(name,"proxy","proxy",0.,"huber") for name in
           ("mlp","coupled","attention","feedback","spatial","conflict","reliability","agree",
            "diagonal","cross","self")}
for arch in ("mlp","coupled"):
    for tag,setting in {
        "target":("proxy","single",0.,"huber"),
        "input":("single","proxy",0.,"huber"),
        "both":("single","single",0.,"huber"),
        "raw":("proxy","proxy",1.,"huber"),
        "mix":("proxy","proxy",.5,"huber"),
        "mean":("proxy","proxy",0.,"poisson"),
        "square":("proxy","proxy",0.,"square")}.items():
        DESIGNS[arch+"_"+tag] = (arch,*setting)


INTERVAL = {arch+"_interval_"+w:(arch,"proxy","single",frac,"huber")
            for arch in ("mlp","coupled","cross") for w,frac in (("joint",0.),("raw",1.))}


def create(arch):
    if arch in ("mlp","coupled","attention"):
        return CohortModel(arch)
    if arch in ("cross","self"):
        return Gated(arch)
    return Remove(arch)


def extract(folder,n,training):
    with np.load(folder/(n+".npz"),allow_pickle=False) as f:
        keys = ["features","counts","identities","manifest"]
        if training:
            keys.append("targets")
        return {k:f[k] for k in keys}


def example(dirs,n,design,training):
    _,source,label,raw,_ = design
    x = extract(dirs[source],n,False)
    if not training:
        return x
    y = extract(dirs[label],n,True)
    for k in ("manifest","identities","counts"):
        np.testing.assert_array_equal(x[k],y[k])
    v = y["targets"]
    targets = ((1-raw)*v[...,2:]+raw*v[...,:2]).mean(2)
    if len(targets)+1!=len(x["counts"]):
        raise ValueError("inconsistent future horizons")
    return x["features"][:-1],x["counts"][:-1],targets


def fit(design,train,seed):
    torch.manual_seed(seed)
    m = create(design[0])
    opt = torch.optim.AdamW(m.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(seed+700)
    trace = []
    for step in range(STEPS):
        ids = torch.randint(len(train[0]),(BATCH,),generator=rng)
        x,c,y = (t[ids] for t in train)
        valid = c>0
        loss = objective(m(x,c)[valid],y[valid],design[-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        if step in (0,STEPS//2,STEPS-1):
            trace.append([step+1,float(loss.detach()),float(norm)])
    return m.eval(),trace


def job(args):
    dirs,test,seed,name = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    design = INTERVAL[name] if name in INTERVAL else DESIGNS[name]
    names = [n for n in FOLDS if n!=test]
    train = tuple(torch.from_numpy(np.concatenate(v)) for v in zip(*[
        example(dirs,n,design,True) for n in names],strict=True))
    model,trace = fit(design,train,seed)
    d = example(dirs,test,design,False)
    x,c = (torch.from_numpy(d[k]) for k in ("features","counts"))
    paths = {}
    with torch.no_grad():
        for route in ([None,"off","wrong"] if name=="cross" else [None]):
            out = model(x,c) if route is None else model(x,c,route)
            if not torch.isfinite(out).all():
                raise FloatingPointError("bad prediction")
            key = (name if route is None else name+"_"+route)+"_"+str(seed)
            paths[key] = actions(out[...,0]-out[...,1],c)
    evidence = dict(held=test,train=names,prefixes=len(train[0]),seed=seed,design=name,trace=trace,
                    params=sum(p.numel() for p in model.parameters()),
                    state=sha256(b"".join(a.numpy().tobytes() for a in model.state_dict().values())).hexdigest())
    if isinstance(model,Gated):
        evidence.update(gates=model.gate.detach().tanh().tolist())
    return evidence,paths,d["identities"].tolist(),str(d["manifest"])


def main(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    dirs = dict(proxy=a.proxy,single=a.single)
    if a.suite=="interval":
        hashes = json.loads((ROOT/"results/s3/interval.json").read_bytes())["clips"]
        for n in FOLDS:
            for key,which in (("proxy","old"),("single","new")):
                with np.load(dirs[key]/(n+".npz"),allow_pickle=False) as f:
                    if digest(f["targets"])!=hashes[n][which]:
                        raise ValueError("interval source mismatch")
    orig = json.loads((OUT/"factorial.json").read_bytes())["clips"]
    clips = {}
    for n in FOLDS:
        events = [dict(r,choices={k:r["choices"][k] for k in ("wide","geometry_aligned")})
                  for r in orig[n]["events"]]
        clips[n] = dict(manifest=orig[n]["manifest"],events=events)
    suite = INTERVAL if a.suite=="interval" else DESIGNS
    jobs = [(dirs,n,s,k) for k in suite for s in SEEDS for n in FOLDS]
    fits = []
    with ProcessPoolExecutor(a.workers) as pool:
        for ev,paths,identities,manifest in pool.map(job,jobs):
            n = ev["held"]
            fits.append(ev)
            if manifest!=clips[n]["manifest"]:
                raise ValueError("different map")
            for label,values in paths.items():
                for i,(r,v,h) in enumerate(zip(clips[n]["events"],values,identities,strict=True)):
                    if r["cohort_hash"]!=h or label in r["choices"]:
                        raise ValueError("different cohort or duplicate")
                    if ev["design"] in ("mlp","coupled"):
                        ref = ev["design"]+"_aligned_"+str(ev["seed"])
                        if orig[n]["events"][i]["choices"][ref]!=v:
                            raise ValueError(("S2 control mismatch",n,i,label))
                    r["choices"][label] = v
            if len(fits)%12==0:
                print(len(fits),ev["design"],flush=True)
    result = dict(designs=suite,steps=STEPS,batch=BATCH,seeds=SEEDS,menu=MENU,
                  torch=str(torch.__version__),fits=fits,clips=clips)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proxy",type=Path,required=True)
    p.add_argument("--single",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--suite",choices=("main","interval"),default="main")
    main(p.parse_args())
