"""Matched 20-object refit and four fixed inner validation records. No held images are scored."""
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from experiments.v7_map import ROOT,sha,emit,run,atomic,read
from experiments.v7_windows import WINDOWS,data,block,KINDS as VARIANTS
from experiments.v4_sources import V3
from experiments.v5_summary import verify_group
from splatgain.v7_ownership import Ownership,Local,KINDS
from splatgain.v7_bounds import combined

VALID=("cubicle_frame","kitchen_mantis","office_ship","outdoor_mouse")
TRAIN=tuple(s for s in data.TRAIN if s not in VALID)
assert len(TRAIN)==20 and not {s.split("_")[1]for s in TRAIN}&{s.split("_")[1]for s in VALID}
SEEDS=(11,29,47)
EPOCHS=4
PERIOD=len(TRAIN)*len(VARIANTS)*WINDOWS
STEPS=EPOCHS*PERIOD
DEST=ROOT/"ownership"
KEYS=("loss","cause","open","projection","pose","accuracy","utility")


def schedule(seed):
    rng=np.random.default_rng(75572+seed)
    rows=[]
    for j in range(EPOCHS):
        items=[(s,v,i)for s in TRAIN for v in VARIANTS for i in range(WINDOWS)]
        rng.shuffle(items)
        rows.extend(items)
    assert len(rows)==STEPS
    return rows


def model(kind,seed):
    torch.manual_seed(seed)
    net=Local() if kind=="local" else Ownership(kind)
    backbone="none"
    if kind!="local":
        d=V3/"rays/fit"/f"joint_{seed}"/"final.pt"
        state=torch.load(d,map_location="cpu",mmap=True,weights_only=True)["model"]
        net.layers.load_state_dict({k[7:]:x for k,x in state.items()if k.startswith("layers.")})
        backbone=sha(d)
    digest=hashlib.sha256()
    for p in net.parameters():
        digest.update(p.detach().numpy().tobytes())
    return net.cuda(),backbone,digest.hexdigest()


def weighted(x,w):
    return (x*w).sum()/w.sum().clamp_min(1.)


def objective(out,b,y):
    cls=y["cause"].flatten()
    eligible=(cls>=0)
    scale=b["image"].new_tensor([.56,1.,1.65,1.45])
    weight=y["weight"].flatten()*eligible*scale[cls.clamp_min(0)]
    def causal(r):
        return weighted(F.cross_entropy(r[...,:4].reshape(-1,4),cls,ignore_index=-1,reduction="none"),weight)
    loss_c=causal(out["raw"])+.18*causal(out["first"])
    good=(out["raw"][...,:4].argmax(-1).flatten()==cls)&eligible
    accuracy=good.sum()/eligible.sum().clamp_min(1)
    wanted=y["open"].float()
    importance=y["weight"]*y["identifiable"]
    def binary(q,t,weights):
        return weighted(F.binary_cross_entropy_with_logits(q,t,reduction="none"),weights)
    optic=binary(out["open"],wanted,importance*(1.+6.*wanted))
    iris=b["proposal"]
    target=y["reference"]
    tau,front,B,rear=b["layers"].unbind(-1)
    rear_valid=((target-rear).abs()<.08)&(B>.55)&(rear>front+.10)
    confidence=binary(out["support"],rear_valid.float(),importance*(1.+4.*wanted))
    rescue=binary(out["birth"],(y["cause"]==3).float(),y["weight"]*(y["cause"]>=0))
    thin=binary(out["opacity"],y["ridge"].float(),y["weight"]*y["valid"]*(1.+8.*y["ridge"].float()))
    utility=F.smooth_l1_loss(out["utility"],(y["utility"][...,1:]/.08).clamp(-4.,4.),reduction="none")
    estimate=weighted(utility.mean(-1),y["weight"])
    # A surrogate composition on a fixed pair of layers. Final scores always use the actual SGX.
    shift=(out["uv"][...,0]-(b["L"]*out["x"][:,None]).sum(-1)).clamp(-3.,3.)*.02
    old=out["prob"][...,2]
    expose=out["open"].sigmoid()*out["support"].sigmoid()
    cut=expose*(.7+.30*old)
    thick=tau*(1.-cut)+cut*tau.clamp_max(.07)
    z,a=combined(thick,(front+shift).clamp_min(.01),B,rear)
    insert=out["prob"][...,3]*out["birth"].sigmoid()*(1.-expose)*.78
    m=insert+(1.-insert)*a
    candidate=iris[...,0]+.02*out["uv"][...,1].tanh()
    predicted=(insert*candidate+(1.-insert)*a*z)/m.clamp_min(.001)
    dist=(predicted-target).abs()
    projection=weighted(.1*torch.log1p(dist/.02)+.05*torch.relu(.7-m),importance)
    goal=y["goal"]
    pose=F.smooth_l1_loss(2.5*torch.tanh(out["x"][1:]/2.5),goal[1:])
    pose=pose+.15*F.smooth_l1_loss(out["mean"][1:],goal[1:])+.1*F.smooth_l1_loss(out["prior"][1:],goal[1:])
    regular=.00025*out["raw"].square().mean()+.0003*out["uv"].square().mean()
    total=.75*loss_c+.78*optic+.20*confidence+.18*rescue+.14*thin+.4*estimate+.60*pose+.4*projection+regular
    return total,torch.stack([total,loss_c,optic,projection,pose,accuracy,estimate])


def step(net,b,y):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(b)
    return objective(out,b,y)


def folder(kind,j):
    return DEST/f"{kind}_{j}"


@torch.inference_mode()
def validate(net):
    net.eval()
    results=[]
    for s in VALID:
        for v in VARIANTS:
            allrows=[]
            for i in range(WINDOWS):
                b,y=block(s,v,i,True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    out=net(b)
                _,loss=objective(out,b,y)
                active=y["identifiable"]
                back=(out["open"]>0)
                mask=y["open"]
                p=out["raw"][...,:4].argmax(-1)
                counts=[((y["cause"]==j)&(p==k)).sum()for j in range(4)for k in range(4)]
                states=[active&mask&back,active&~mask&back,active&mask&~back,active&~mask&~back]
                allrows.append(torch.cat([loss,torch.stack([t.sum()for t in states]+counts).float()]))
            values=torch.stack(allrows)
            avg=values[:,:len(KEYS)].mean(0).tolist()
            sums=values[:,len(KEYS):].double().sum(0).tolist()
            assert np.isfinite(avg).all()
            results.append(dict(scene=s,variant=v,**dict(zip(KEYS,avg)),
                   **dict(zip(("tp","fp","fn","tn",*(f"n{j}{k}"for j in range(4)for k in range(4))),map(int,sums)))))
    net.train()
    return results


def save_state(path,payload):
    torch.save(payload,path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)


def pilot():
    b,y=block(TRAIN[0],"mixed",0,True)
    records=[]
    for kind in (*KINDS,"local"):
        net,back,init=model(kind,SEEDS[0])
        loss,stats=step(net,b,y)
        loss.backward()
        assert all(x.grad is not None and x.grad.isfinite().all()for x in net.parameters())
        if kind!="local":
            norms=[float(v.weight.grad.norm())for v in (net.input[0],net.layers[0].qkv,net.layers[5].qkv,
                               net.pair[1],net.feedback_layer[0],net.action[1],net.end[2])]
            assert min(norms)>0,norms
        count=sum(x.numel()for x in net.parameters())
        print(kind,count,stats.detach().tolist())
        records.append(dict(kind=kind,parameters=count,start=init,values=stats.detach().tolist()))
        del net,stats,loss
    assert len({r["start"]for r in records[:-1]})==1
    atomic(DEST/"pilot.json",records)


def train(kind,j):
    path=folder(kind,j)
    path.mkdir(parents=True,exist_ok=True)
    net,back,init=model(kind,j)
    order=schedule(j)
    hash_schedule=hashlib.sha256(json.dumps(order).encode()).hexdigest()
    if kind=="local":
        params=[dict(params=net.parameters(),base=4.e-4)]
    else:
        params=[dict(params=net.layers.parameters(),base=2.e-5),
              dict(params=[p for n,p in net.named_parameters()if not n.startswith("layers.")],base=1.4e-4)]
    opt=torch.optim.AdamW(params,weight_decay=.01,fused=True)
    count=sum(x.numel()for x in net.parameters())
    sizes=[x.numel() for x in net.parameters()]
    history=[]
    report=[]
    state=path/"state.pt"
    if state.exists():
        prior=torch.load(state,map_location="cpu",weights_only=True,mmap=True)
        assert (init,hash_schedule,kind,j)==(prior["start"],prior["schedule"],prior["kind"],prior["seed"])
        history=prior["history"]
        report=prior["report"]
        net.load_state_dict(prior["model"],strict=True)
        opt.load_state_dict(prior["optimizer"])
        del prior
    tic=time.monotonic()
    for i in range(len(history),STEPS):
        s,v,tile=order[i]
        b,y=block(s,v,tile,True)
        opt.zero_grad(set_to_none=True)
        factor=min((i+1)/150.,1.)*(.2+.8*.5*(1.+math.cos(math.pi*i/STEPS)))
        for group in opt.param_groups:
            group["lr"]=group["base"]*factor
        loss,values=step(net,b,y)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        row=values.detach().tolist()
        assert np.isfinite(row).all()
        history.append((s,v,tile,*row,float(norm)))
        j0=i+1
        if j0%60==0:
            print(kind,j,j0,round(float(np.mean([r[3]for r in history[-60:]])),5),
                round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated())
        if j0%PERIOD==0:
            result=validate(net)
            report.extend(dict(step=j0,**t)for t in result)
            print("inner",kind,j,j0,round(float(np.mean([r["loss"]for r in result])),6))
        if j0%480==0:
            save_state(state,dict(start=init,kind=kind,seed=j,schedule=hash_schedule,history=history,report=report,
                         model=net.state_dict(),optimizer=opt.state_dict()))
    assert len(history)==STEPS and len(report)==EPOCHS*len(VALID)*len(VARIANTS)
    assert len(opt.state)==len(sizes)and all(int(z["step"])==STEPS for z in opt.state.values())
    assert all(t.isfinite().all() for t in net.parameters())
    with (path/"curve.csv").open("w",newline="")as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["scene","variant","tile",*KEYS,"grad"])
        w.writerows(history)
    atomic(path/"validation.json",report)
    save_state(path/"net.pt",{k:v.cpu()for k,v in net.state_dict().items()})
    rec=dict(kind=kind,seed=j,steps=STEPS,parameters=count,start=init,prior=back,schedule=hash_schedule,
        peak=torch.cuda.max_memory_allocated(),weights=sha(path/"net.pt"),curve=sha(path/"curve.csv"),
        validation=sha(path/"validation.json"),state=sha(state))
    atomic(path/"receipt.json",rec)


def restore(kind,j):
    path=folder(kind,j)
    rec=json.loads((path/"receipt.json").read_text())
    assert (rec["kind"],rec["seed"],rec["steps"])==(kind,j,STEPS)
    assert rec["weights"]==sha(path/"net.pt")
    net=Local()if kind=="local"else Ownership(kind)
    net.load_state_dict(torch.load(path/"net.pt",map_location="cpu",mmap=True,weights_only=True))
    return net.eval().cuda(),rec["weights"]


def verify(k,j):
    p=folder(k,j)
    rec=json.loads((p/"receipt.json").read_text())
    for f,h in (("curve.csv","curve"),("validation.json","validation"),("state.pt","state"),("net.pt","weights")):
        assert sha(p/f)==rec[h]
    state=torch.load(p/"state.pt",map_location="cpu",mmap=True,weights_only=True)
    net=torch.load(p/"net.pt",map_location="cpu",mmap=True,weights_only=True)
    assert rec["steps"]==STEPS==len(state["history"])
    assert [tuple(r[:3])for r in state["history"]]==schedule(j)
    assert all(torch.equal(v,state["model"][k])for k,v in net.items())
    assert len(state["optimizer"]["state"])==len(net)and all(int(x["step"])==STEPS for x in state["optimizer"]["state"].values())
    report=json.loads((p/"validation.json").read_text())
    assert report==state["report"]
    return rec,[dict(kind=k,seed=j,**v)for v in report]


def queue(small=False):
    verify_group(ROOT,"windows_train",6)
    tests=("local",) if small else KINDS
    group="owner_local" if small else "owner_fit"
    tasks={}
    for j in SEEDS:
        for kind in tests:
            path=folder(kind,j).relative_to(ROOT).as_posix()+"/"
            label=f"{j}_{kind}"
            tasks[label]=(set(),"v7_owner",["train",kind,str(j)],[path+f for f in
                        ("receipt.json","curve.csv","net.pt","validation.json")])
    run(group,tasks,3 if small else 6)
    rows=[];scores=[]
    for j in SEEDS:
        for kind in tests:
            rec,table=verify(kind,j)
            rows.append(rec)
            scores+=table
    emit.save(group+"_models",rows)
    emit.save(group+"_validation",scores)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="train":
        torch.cuda.set_per_process_memory_fraction(.13)
        train(sys.argv[2],int(sys.argv[3]))
    else:
        assert sys.argv[1]in ("fit","local")and (DEST/"pilot.json").exists()
        queue(sys.argv[1]=="local")
