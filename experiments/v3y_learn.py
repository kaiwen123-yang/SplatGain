"""Train with withheld sensor frames and an explicit centre-only intervention."""
from hashlib import sha256
from pathlib import Path
import gzip
import time
import sys
import os
import numpy as np
import cv2
import torch
from experiments.v3w_data import BASE, load, digest, read, publish
from experiments.v3w_learn import (params_hash, plan, TRAIN, KINDS, SEEDS, LENGTH, EPOCHS, PER_STREAM,
                                    code as prior_version)
from splatgain.v3y_influence import Influence
from splatgain.v3y_field import prepare, materialize, adjusted
from splatgain.v3w_field import readout

MAIN = BASE/"influence"
PUB = Path(__file__).resolve().parents[1]/"results/v3y"


def code():
    root = Path(__file__).resolve().parents[1]
    names = ("v3y_influence.py","v3y_field.py","v3x_map.py")
    files = [Path(__file__)]+[root/"src/splatgain"/p for p in names]
    return sha256((prior_version()+"".join(digest(p) for p in files)).encode()).hexdigest()


def loss(data,t,model):
    if not LENGTH-1<=t<len(data.T)-3:
        raise ValueError("missing source or supervision")
    start,end = t-LENGTH+1,t+1
    baseline,fixed,context = prepare(data,start,end)
    g,twist = materialize(data,start,end,model,context)
    field = adjusted(g,fixed)
    ablated = torch.cat((field[:,:3],baseline[:,3:]),1)
    keys = [t+1,t+3]
    gt = data.depth[keys]
    valid = data.valid[keys].float()
    edge = data.edge[keys]
    def mean(x):
        return (valid*x).sum()/valid.sum().clamp_min(1.)
    def evaluate(f):
        rgb,depth,alpha = readout(f,data.T[keys],data.K,160,120)
        diff = ((depth.flatten(1)-gt).square()+.003**2).sqrt()
        hit = torch.sigmoid((alpha.flatten(1).clamp(0.,1.)-.5)/.075)
        ok = hit*torch.sigmoid((.10-diff)/.025)
        geo = hit*diff.clamp_max(.5)+.5*(1-hit)
        photo = ((rgb.reshape(2,-1,3)-data.rgb[keys]).square()+.002**2).sqrt().mean(-1)
        return (geo+.10*(1.-ok))*(1.+.6*edge),mean(ok),mean(photo),mean(hit)
    with torch.no_grad():
        old,old_ok,_,_ = evaluate(baseline)
    new,ok,color,hit = evaluate(field)
    center,center_ok,_,_ = evaluate(ablated)
    # Include losses on every valid ray, including the complement of old failures.
    harm = mean((new-old).relu())
    value = mean(new)+.34*color+.7*mean(center)+.35*harm
    penalty = .003*((twist[:,:3]/.02).square().mean()+(twist[:,3:]/.01).square().mean())
    return value+penalty,torch.stack([old_ok,ok,center_ok,mean(new),color,hit,harm]).detach()


def restore(kind,seed,device="cuda"):
    d = MAIN/"fit"/f"{kind}_{seed}"
    r, = read(d/"receipt.csv")
    assert (r["kind"],int(r["seed"]),int(r["steps"]))==(kind,seed,EPOCHS*PER_STREAM*len(TRAIN))
    assert r["code"]==code() and r["filesha"]==digest(d/"model.pt") and r["trace"]==digest(d/"steps.csv")
    net = Influence(kind)
    net.load_state_dict(torch.load(d/"model.pt",weights_only=True,mmap=True,map_location="cpu"))
    return net.eval().to(device),r


def train(kind,seed,scenes,smoke=False):
    if kind not in KINDS or seed not in SEEDS:
        raise ValueError("unregistered variant")
    d = MAIN/"fit"/f"{kind}_{seed}"
    if not smoke:
        d.mkdir(exist_ok=True,parents=True)
        if (d/"receipt.csv").exists():
            restore(kind,seed,"cpu")
            return
    torch.manual_seed(seed)
    model = Influence(kind)
    initial = params_hash(model)
    model.train().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=4.e-5,weight_decay=.01,fused=True)
    jobs = plan(scenes)
    assert len(set(jobs))==len(jobs)==len(TRAIN)*PER_STREAM
    generator = torch.Generator().manual_seed(seed)
    trace, schedule = [],sha256()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(jobs),generator=generator)
        schedule.update(order.numpy().tobytes())
        for index in order.tolist():
            s,t = jobs[index]
            step = len(trace)+1
            lr = 4.e-5*min(1.,step/24.)*(.2+.8*np.cos(np.pi/2.*step/(EPOCHS*len(jobs)))**2)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            cost,audit = loss(scenes[s],t,model)
            cost.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            assert audit.isfinite().all() and cost.isfinite()
            opt.step()
            rec = dict(step=step,epoch=epoch+1,scene=s,end=t,lr=lr,cost=float(cost.detach()),grad=float(grad),
                       **dict(zip(("old","new","centres","geometry","color","hit","harm"),audit.tolist(),strict=True)))
            trace.append(rec)
            if step==1 or step%36==0 or smoke:
                print(kind,seed,rec,torch.cuda.max_memory_allocated(),flush=True)
            if smoke and step==3:
                assert all(torch.isfinite(p).all() for p in model.parameters())
                assert initial!=params_hash(model)
                print("smoke ok",time.monotonic()-start,flush=True)
                return
    elapsed = time.monotonic()-start
    assert all(torch.isfinite(p).all() for p in model.parameters())
    torch.save(model.state_dict(),d/"stage.pt")
    os.replace(d/"stage.pt",d/"model.pt")
    publish(d,"steps",trace)
    record = dict(kind=kind,seed=seed,initial=initial,order=schedule.hexdigest(),code=code(),
            parameters=sum(p.numel() for p in model.parameters()),steps=len(trace),seconds=elapsed,
            peak_bytes=torch.cuda.max_memory_allocated(),filesha=digest(d/"model.pt"),trace=digest(d/"steps.csv"))
    publish(d,"receipt",[record])
    print("trained",record,flush=True)


def seal():
    records = []
    folder = PUB/"curves"
    folder.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        batch = []
        for kind in KINDS:
            _,r = restore(kind,seed,"cpu")
            d = MAIN/"fit"/f"{kind}_{seed}"
            rows = read(d/"steps.csv")
            assert len(rows)==EPOCHS*len(TRAIN)*PER_STREAM
            assert {x["scene"] for x in rows}==set(TRAIN)
            assert len({(x["scene"],x["end"]) for x in rows})==len(TRAIN)*PER_STREAM
            dst = folder/f"{kind}_{seed}.csv.gz"
            dst.write_bytes(gzip.compress((d/"steps.csv").read_bytes(),mtime=0))
            assert sha256(gzip.decompress(dst.read_bytes())).hexdigest()==r["trace"]
            batch.append(r)
        assert all(len({x[k] for x in batch})==1 for k in ("initial","order","parameters","code"))
        records.extend(batch)
    publish(PUB,"models",records)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    if sys.argv[1]=="seal":
        seal()
    else:
        data = {s:load("original",s)[0] for s in TRAIN}
        if sys.argv[1]=="smoke":
            train("attention",11,data,True)
        else:
            for k in SEEDS:
                train(sys.argv[1],k,data)
