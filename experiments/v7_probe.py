"""Is the previous surface still detectable? Small matched diagnostics, no geometry claim."""
import json
import os
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.v7_neighbors import path,DEST
from experiments.v7_data import location,CASES,ALTER,EVAL,PUBLIC
from experiments.v7_register import signals
from experiments.v7_map import run,ROOT,emit
from experiments.v4_queue import sha,atomic
from experiments.v4_sources import read
from experiments.v7_optdata import HOME,SINGLE
from experiments.v5_summary import verify_group

STORE=ROOT/"material_probe"
KINDS=("source","proposal","nearest","catalog","wrong","moment")
TRIALS=(11,29,47)


def inputs(s,mode):
    op=HOME/"direct"/mode/s
    loc=path(s,"direct",mode)
    b=location(s,"direct",mode)
    file=b/"bank.pt"
    assert sha(file)==json.loads((b/"seal.json").read_text())["file"]
    entry=torch.load(file,map_location="cpu",weights_only=True)
    y=entry["labels"]["y"].flatten()
    b=entry["inputs"]
    x=b["features"]
    v=b["views"]
    poses=torch.tensor(signals(s,"direct",mode)).asinh()
    raw=torch.cat([x,v.mean(-2),v.amin(-2),v.amax(-2)],-1)
    motion=poses[:,None].expand(-1,x.shape[1],-1)
    optics=torch.load(op/"response.pt",weights_only=True,map_location="cpu").float()
    data=torch.load(loc/"catalog.pt",weights_only=True,map_location="cpu")["features"].float()
    code=torch.cat([raw,motion,optics.flatten(-2),data[:,:,0],data.mean(-2),
                    data.amin(-2),data.amax(-2)],-1).flatten(0,1)
    assert code.shape[-1]==446
    return code,y


def prepare(j):
    records=[]
    group=[(s,v)for s in CASES for v in (*ALTER,*SINGLE)]+[(s,v)for s in PUBLIC for v in EVAL]
    for s,v in group[j::6]:
        x,y=inputs(s,v)
        take=torch.nonzero(y>=0).flatten()
        if s in CASES:
            gen=torch.Generator().manual_seed(group.index((s,v)))
            take=take[torch.randperm(len(take),generator=gen)[:1024]]
        records.append((s,v,x[take].half(),y[take]))
    STORE.mkdir(exist_ok=True,parents=True)
    torch.save(records,STORE/f"data{j}.pt")


def features(q,kind):
    # Shared 446-dimensional input; mask branches instead of changing model size.
    x=q.float().clone()
    if kind=="source":
        x[:,165:]=0.
    elif kind=="proposal":
        x[:,326:]=0.
    elif kind=="nearest":
        x[:,356:]=0.
    elif kind=="wrong":
        x[:,326:]=x[:,326:].roll(41,0)
    elif kind=="moment":
        x[:,:326]=0.
    return x


def trial(kind,seed):
    data=[t for j in range(6) for t in torch.load(STORE/f"data{j}.pt",map_location="cpu",weights_only=True)]
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(446,256),nn.SiLU(),nn.LayerNorm(256),nn.Linear(256,128),
          nn.SiLU(),nn.LayerNorm(128),nn.Linear(128,4)).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    x=torch.cat([features(a,kind).half()for s,v,a,y in data if s in CASES]).cuda()
    y=torch.cat([t for s,v,a,t in data if s in CASES]).cuda()
    weights=(y.bincount().float().mean()/y.bincount().float()).sqrt()
    steps=0
    for e in range(8):
        for ix in torch.randperm(len(x),device="cuda").split(2048):
            optimizer.zero_grad(set_to_none=True)
            cost=F.cross_entropy(net(x[ix].float()),y[ix],weight=weights)
            cost.backward()
            optimizer.step()
            steps+=1
    assert all(int(t["step"])==steps for t in optimizer.state.values())
    torch.save(dict(model=net.state_dict(),optimizer=optimizer.state_dict(),steps=steps),STORE/f"{kind}_{seed}.pt")
    rows=[]
    with torch.no_grad():
        for s,v,a,t in data:
            if s in CASES:
                continue
            scores=net(features(a.cuda(),kind))
            pred=scores.argmax(1).cpu()
            tally=(4*t+pred).bincount(minlength=16).tolist()
            rows.append(dict(scene=s,variant=v,arm=kind,seed=seed,train=len(y),steps=steps,n=len(t),
                nll=F.cross_entropy(scores,t.cuda(),reduction="sum").item(),
                **{f"n{j//4}{j%4}":k for j,k in enumerate(tally)}))
    emit.save(f"probe_{kind}_{seed}",rows)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if not sys.argv[1:]:
        verify_group(ROOT,"neighbors",6)
        jobs={str(j):(set(),"v7_probe",["prepare",str(j)],[f"material_probe/data{j}.pt"])for j in range(6)}
        deps=set(jobs)
        for seed in TRIALS:
            for k in KINDS:
                jobs[f"{k}_{seed}"]=(deps,"v7_probe",[k,str(seed)],[f"results/probe_{k}_{seed}.csv",
                                                   f"material_probe/{k}_{seed}.pt"])
        run("material_probe",jobs,6)
        emit.save("material_probe",[r for j in TRIALS for a in KINDS for r in read(ROOT/"results"/f"probe_{a}_{j}.csv")])
    elif sys.argv[1]=="prepare":
        prepare(int(sys.argv[2]))
    else:
        trial(sys.argv[1],int(sys.argv[2]))
