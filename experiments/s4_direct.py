"""Fast path without trial renders. Train on mapping frames and time matched RGB-D streams."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np
import torch
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s4_live import FOLDS,build,training,data_for,previous_fit,S3,Tiled,state,evaluate
from experiments.s2_fit import SEEDS
from experiments.s4_deadline import frames
from experiments.s2_evidence import room,digest
from splatgain.direct import Direct,descriptor
from splatgain.contextual import objective


def dataset(n,a):
    rec,_,obs,prefix = room(a.work,n)
    y = []
    with np.load(a.label/(n+".npz"),allow_pickle=False) as f:
        if (str(f["manifest"])!=rec["manifest"] or f["identities"].tolist()!=[digest(g) for _,g in prefix]
                or not f["seen"][:-1,:2].all()):
            raise ValueError("candidate drift")
        if digest(f["events"],f["unknown"],f["seen"])!=json.loads(
            (ROOT/"results/s4/targets.json").read_bytes())["clips"][n]["hash"]:
            raise ValueError("wrong teacher")
        y = f["events"][:-1,:,:2,:,1,:].mean(2)
        y = y.reshape(*y.shape[:-1],2,3).sum(-1)
        count = f["counts"][:-1]
    x = np.stack([descriptor(h,g,obs[3*i:3*i+3]) for i,(h,g) in enumerate(prefix[:-1])])
    return x,count,y


def fit(data,mode,seed):
    torch.manual_seed(seed)
    model = Direct(mode)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(seed+700)
    for _ in range(64):
        ids = torch.randint(len(data[0]),(8,),generator=rng)
        x,c,y = [v[ids] for v in data]
        rates = model(x,c)
        loss = objective(rates[c>0],y[c>0],"poisson")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
        opt.step()
    return model.eval()


def run(n,a,cache,low,full):
    names = [v for v in FOLDS if v!=n]
    train = tuple(torch.from_numpy(np.concatenate(t)) for t in zip(*(cache[v] for v in names),strict=True))
    old = training(data_for(a.proxy,names),names,True)
    previous = previous_fit(S3["mlp_mean"],old,11)[0]
    seq,items,origin,factor = frames(n,a.work)
    ref = json.loads((ROOT/f"results/s3/live/{n}.json").read_bytes())["arms"]
    if state(previous)!=ref["switch_mlp_mean_11"]["weights"]:
        raise ValueError("different baseline refit")
    models = {f"{k}_{s}":fit(train,k,s) for k in ("time","local") for s in SEEDS}
    jobs = {"keep":(None,"free",None),"mlp_mean_11":(previous,"switch",None)}
    jobs.update({k:(m,"free",descriptor) for k,m in models.items()})
    jobs.update({"tight_"+k:(m,"r25",descriptor) for k,m in models.items() if k.endswith("_11")})
    alternative = "periodic" if a.periodic else "bounded" if a.bounded else None
    if alternative:
        jobs = {k:v for k,v in jobs.items() if k in ("keep","time_11","local_11")}
        jobs.update({alternative+"_"+k:(m,alternative,descriptor) for k,m in models.items()})
    timed = [k for k in jobs if k=="keep" or k.endswith("_11")]
    orders = [timed,list(reversed(timed)),[k for k in jobs if k not in timed]]
    maps,logs,times = {},{},{}
    for k in ("time_11",alternative+"_time_11" if alternative else "mlp_mean_11"):
        m,guard,encoder = jobs[k]
        build(items[:3],"network",low,full,m,shared=True,guard=guard,encoder=encoder)
    for repeat,order in enumerate(orders):
        for k in order:
            m,guard,encoder = jobs[k]
            row,fields = build(items,"keep" if m is None else "network",low,full,m,
                              shared=True,guard=guard,encoder=encoder)
            if row["centres"]!=ref["keep"]["centres"]:
                raise ValueError("trajectory drift")
            decisions = [e for e in row["events"] if "edit" in e]
            if [e["edit"]["cohort"] for e in decisions]!=[e["edit"]["cohort"] for e in ref["keep"]["events"] if "edit" in e]:
                raise ValueError("ID drift")
            states = [e["state"] for e in decisions]
            if k not in logs:
                logs[k] = dict(weights=state(m) if m else None,centres=row["centres"],states=states,
                    actions=[e["edit"]["actions"] for e in decisions])
                if guard in ("periodic","bounded"):
                    logs[k]["checks"] = [{t:e["edit"][t] for t in ("proposed","balance","mass","allowed")
                                          if t in e["edit"]} for e in decisions]
                maps[k] = fields
            elif states!=logs[k]["states"]:
                raise ValueError("timing order changed decisions")
            if k in timed:
                times.setdefault(k,[]).append(dict(elapsed=[e["ms"] for e in row["events"]],
                    forward_ms=[e["edit"]["network_ms"] for e in decisions],
                    decision_ms=[e["edit"]["decision_ms"] for e in decisions]))
        print(n,repeat,"done",flush=True)
    evaluate(seq,dict(factor=factor),items,maps,logs,{},full)
    for k in (("keep",) if alternative else ("keep","mlp_mean_11")):
        for clock in ("arrival","final"):
            if logs[k][clock]["per_view"]!=ref["keep" if k=="keep" else "switch_"+k][clock]["per_view"]:
                raise ValueError("different control")
    if alternative:
        direct = json.loads((ROOT/f"results/s4/direct/{n}.json").read_bytes())["arms"]
        for k,v in logs.items():
            control = direct[k.removeprefix(alternative+"_")]
            if v["weights"]!=control["weights"] or (not k.startswith(alternative+"_") and v["states"]!=control["states"]):
                raise ValueError("different fast controls")
    return dict(manifest=seq.sha,train=names,params=sum(p.numel() for p in models["time_11"].parameters()),
                orders=orders,arms=logs,timing=times)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=ROOT/"work")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--periodic",action="store_true")
    mode.add_argument("--bounded",action="store_true")
    for key in ("proxy","label","folder"):
        p.add_argument("--"+key,type=Path,required=True)
    a = p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    cache = {n:dataset(n,a) for n in FOLDS}
    low,full = Tiled("cuda",blur_var=.09/16),Tiled("cuda")
    for n in (*FOLDS,"meeting"):
        result = run(n,a,cache,low,full)
        with (a.folder/(n+".json")).open("x",encoding="utf8",newline="") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
