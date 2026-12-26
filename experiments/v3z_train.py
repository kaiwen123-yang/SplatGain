"""Learn the weights and action costs of the actual reprojected joint solve."""
import os
import sys
import time
from pathlib import Path
from hashlib import sha256
import gzip
import cv2
import torch
import numpy as np

from experiments.v3z_protocol import (PUB,OUT,TRAIN,CASES,load,times,actual,entry,future,real_edges,apply,readout,
                                      digest,read,publish)
from experiments.v3w_learn import params_hash
from experiments.v3y_learn import code as previous_code
from splatgain.v3z_layer import Revising,reproject

KINDS = ("attention","pool","external")
SEEDS = (11,29,47)
EPOCHS = 2
WINDOWS = 36
STEPS = len(TRAIN)*WINDOWS*len(CASES)*EPOCHS


def signature():
    root = Path(__file__).resolve().parents[1]
    parts = [Path(__file__),root/"experiments/v3z_protocol.py"]
    parts += [root/"src/splatgain"/f"v3z_{k}.py" for k in ("actions","schur","layer")]
    parts.append(root/"src/splatgain/v3_learn.py")
    return sha256((previous_code()+"".join(digest(p) for p in parts)).encode()).hexdigest()


def loss(data,t,state,prop,model):
    x,a,code = model(state,prop)
    g,T = apply(state,prop,x,a,dense=True)
    # Render both real post-action views and a held world frame for each future time.
    V,idx = future(data,t,T,"follow")
    rgb,z,alpha = readout(g,torch.cat((data.T[idx],V)),data.K,160,120)
    y = idx+idx
    valid = data.valid[y].float()
    edge = real_edges(data,y).float()
    gt = data.depth[y]
    d = ((z.flatten(1)-gt).square()+.003**2).sqrt()
    hit = torch.sigmoid((alpha.flatten(1)-.50)/.070)
    score = hit*torch.sigmoid((.10-d)/.020)
    geo = hit*d.clamp_max(.45)+.45*(1.-hit)
    img = ((rgb.flatten(1,2)-data.rgb[y]).square()+.003**2).sqrt().mean(-1)
    def mean(v):
        return (valid*v).sum(1)/valid.sum(1).clamp_min(1.)
    per = mean((1.+edge)*(geo+.16*(1.-score))+.25*img)
    # The data term uses only future writes. No corruption index, clean pose or hole mask is a target.
    value = per[:2].mean()+.55*per[2:].mean()+.00025*code.square().mean()
    audit = torch.stack((mean(score)[:2].mean(),mean(score)[2:].mean(),mean(geo).mean(),mean(img).mean(),
                         mean(hit).mean(),x.norm(),a.sum(),code.abs().mean()))
    return value,audit.detach()


def restore(name,k,device="cuda"):
    d = OUT/"fit"/f"{name}_{k}"
    info, = read(d/"receipt.csv")
    assert info["family"]==name and int(info["seed"])==k and int(info["steps"])==STEPS
    assert info["code"]==signature() and info["trace"]==digest(d/"steps.csv")
    assert info["weights"]==digest(d/"model.pt")
    net = Revising(name)
    net.load_state_dict(torch.load(d/"model.pt",weights_only=True,map_location="cpu",mmap=True))
    return net.eval().to(device),info


def train(name,k,streams,*,pilot=False):
    if name not in KINDS or k not in SEEDS or tuple(streams)!=TRAIN:
        raise ValueError("unexpected training setup")
    d = OUT/"fit"/f"{name}_{k}"
    if not pilot:
        d.mkdir(parents=True,exist_ok=True)
        if (d/"receipt.csv").exists():
            restore(name,k,"cpu")
            return
    torch.manual_seed(k)
    net = Revising(name)
    initial = params_hash(net)
    net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(),lr=4.e-5,weight_decay=.01,fused=True)
    generator = torch.Generator().manual_seed(k)
    training = [(s,i,case) for s in TRAIN for i in times(streams[s],WINDOWS) for case in CASES]
    assert len(set(training))==len(training)==STEPS//EPOCHS
    schedule = sha256()
    trace = []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(training),generator=generator)
        schedule.update(order.numpy().tobytes())
        for j in order.tolist():
            s,t,case = training[j]
            data = streams[s]
            with torch.no_grad():
                source,T,_ = actual(data,s,t)
                state,prop = reproject(*entry(data,t,source,T,case))
            i = len(trace)+1
            lr = 4.e-5*min(1.,i/40.)*(.20+.80*np.cos(np.pi*.5*i/STEPS)**2)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            objective,audit = loss(data,t,state,prop,net)
            assert audit.isfinite().all() and objective.isfinite()
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),.25,error_if_nonfinite=True)
            if pilot:
                assert norm.item()>0. and net.heads[0][-1].weight.grad.norm().item()>0.
                assert net.msg[0].weight.grad.norm().item()>0.
            opt.step()
            rec = dict(step=i,epoch=epoch+1,scene=s,event=t,variant=case,lr=lr,objective=float(objective.detach()),
                       grad=float(norm),**dict(zip(("fixed","follow","geo","rgb","hit","step_norm",
                                                     "action","amplitude"),audit.tolist(),strict=True)))
            trace.append(rec)
            if i==1 or i%72==0 or pilot:
                print(name,k,i,rec,torch.cuda.max_memory_allocated(),flush=True)
            if pilot and i==5:
                assert params_hash(net)!=initial
                print("smoke complete",time.monotonic()-start,flush=True)
                return
    elapsed = time.monotonic()-start
    assert len(trace)==STEPS and all(torch.isfinite(p).all() for p in net.parameters())
    torch.save(net.state_dict(),d/"model.tmp")
    os.replace(d/"model.tmp",d/"model.pt")
    publish(d,"steps",trace)
    r = dict(family=name,seed=k,initial=initial,schedule=schedule.hexdigest(),code=signature(),steps=STEPS,
             parameters=sum(p.numel() for p in net.parameters()),seconds=elapsed,
             peak_allocated=torch.cuda.max_memory_allocated(),weights=digest(d/"model.pt"),trace=digest(d/"steps.csv"))
    publish(d,"receipt",[r])
    print("trained",r,flush=True)


def seal():
    dst = PUB/"curves"
    dst.mkdir(parents=True,exist_ok=True)
    receipts = []
    for k in SEEDS:
        group = []
        for name in KINDS:
            _,r = restore(name,k,"cpu")
            trace = OUT/f"fit/{name}_{k}/steps.csv"
            content = read(trace)
            assert len(content)==STEPS and {q["scene"] for q in content}==set(TRAIN)
            assert {q["variant"] for q in content}==set(CASES)
            assert len({(q["scene"],q["event"],q["variant"],q["epoch"]) for q in content})==STEPS
            f = dst/f"{name}_{k}.csv.gz"
            f.write_bytes(gzip.compress(trace.read_bytes(),mtime=0))
            assert sha256(gzip.decompress(f.read_bytes())).hexdigest()==r["trace"]
            group.append(r)
        assert all(len({v[j] for v in group})==1 for j in ("schedule","initial","code","parameters","steps"))
        receipts.extend(group)
    publish(PUB,"models",receipts)
    print("verified",len(receipts),STEPS*len(receipts),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.065)
    name = sys.argv[1]
    if name=="seal":
        seal()
    else:
        inputs = {s:load("original",s)[0] for s in TRAIN}
        if name=="smoke":
            train("attention",11,inputs,pilot=True)
        else:
            for k in SEEDS:
                train(name,k,inputs)
