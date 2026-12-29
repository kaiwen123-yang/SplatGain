"""Identical schedules and data across the 2x2 message/mixer controls and two negative controls."""
import os
import sys
import json
import time
import hashlib
import csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiments.v4_sources import read,V3,preload
from experiments.v4_queue import run,ROOT,sha,atomic
from experiments.v4_controls import save
from experiments.v5_fit import teacher,SEEDS
from experiments.v5_data import CASES
from experiments.v7_data import load,ALTER,plan
from experiments.v7_map import setup
from splatgain.v7_responsibility import Responsibility,KINDS

MODELS=ROOT/"cause"
PARAMETERS=42838498
STEPS=432


def schedule(seed):
    rng=np.random.default_rng(seed)
    trials=[]
    for epoch in range(3):
        tasks=[(s,v,epoch) for s in CASES for v in ("real",ALTER[epoch])]
        rng.shuffle(tasks)
        trials+=tasks
    assert len(trials)==STEPS
    return trials


def network(k,seed):
    assert k in KINDS and seed in SEEDS
    torch.manual_seed(seed)
    model=Responsibility(k)
    backbone=V3/"rays/fit"/f"joint_{seed}"/"final.pt"
    prior=torch.load(backbone,map_location="cpu",mmap=True,weights_only=True)
    model.layers.load_state_dict({n[7:]:v for n,v in prior["model"].items()if n.startswith("layers.")})
    assert sum(p.numel()for p in model.parameters())==PARAMETERS
    digest=hashlib.sha256()
    for p in model.parameters():
        digest.update(p.detach().numpy().tobytes())
    return model.cuda(),sha(backbone),digest.hexdigest()


def objective(net,b,sup,epoch):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(b)
    field=out["field"]
    base,metrics=teacher(field,b["target"],[epoch,epoch+3],b["g"],joint_profile=True)
    raw=out["raw"]
    loss=base+.0005*raw.square().mean()+.001*out["x"].square().mean()+.001*out["uv"].square().mean()
    cls=pose=correct=loss.new_zeros(())
    if sup:
        goal=sup["y"].flatten()
        # Class weights fixed from training-only counts, mild clipping against overbalancing.
        weights=loss.new_tensor([1.6,1.5,.9,.75])
        def nll(x):
            logits=x[...,:4].flatten(0,1)
            return F.cross_entropy(logits,goal,weight=weights,ignore_index=-1,reduction="sum")/(goal>=0).sum().clamp_min(1)
        cls=nll(raw)+.2*nll(out["first"])
        pose=F.smooth_l1_loss(out["x"][1:],sup["goal"][1:])
        correct=((raw[...,:4].flatten(0,1).argmax(-1)==goal).sum()/(goal>=0).sum().clamp_min(1))
        if net.kind!="unlabelled":
            loss=loss+.32*cls+.08*pose
    return loss,torch.cat([metrics,torch.stack([cls,pose,correct])])


def directory(k,j):
    return MODELS/f"{k}_{j}"


def restore(k,j):
    d=directory(k,j)
    rec=json.loads((d/"receipt.json").read_text())
    assert (rec["kind"],rec["seed"],rec["steps"])==(k,j,STEPS)
    assert sha(d/"net.pt")==rec["weights"]
    model=Responsibility(k)
    model.load_state_dict(torch.load(d/"net.pt",map_location="cpu",mmap=True,weights_only=True))
    return model.eval().cuda(),rec["weights"]


def pilot():
    b,sup=load(CASES[0],"direct","mix1",True)
    tests=[]
    for k in KINDS:
        net,_,init=network(k,11)
        loss,metrics=objective(net,b,sup,0)
        loss.backward()
        values=[float(layer.weight.grad.norm())for layer in
                (net.input[0],net.sight[0],net.layers[0].qkv,net.layers[5].qkv,net.q,net.reply[0],net.heads[1][-1])]
        assert all(np.isfinite(v)and v>0 for v in values)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        tests.append(dict(kind=k,start=init,loss=float(loss.detach()),norms=values))
        print(k,tests[-1]["loss"],values)
        del net
    assert len({q["start"] for q in tests})==1
    atomic(ROOT/"receipts/start_cause.json",tests)


def train(k,j):
    root=directory(k,j)
    root.mkdir(exist_ok=True,parents=True)
    net,prior,init=network(k,j)
    order=schedule(j)
    sched=hashlib.sha256(json.dumps(order).encode()).hexdigest()
    start=[p.detach().clone()for p in (net.layers[0].qkv.weight,net.heads[1][-1].weight)]
    opt=torch.optim.AdamW([dict(params=net.layers.parameters(),lr=2.e-5),
                         dict(params=[p for n,p in net.named_parameters()if not n.startswith("layers.")],lr=1.5e-4)],
                         weight_decay=.01,fused=True)
    history=[]
    ck=root/"state.pt"
    if ck.exists():
        data=torch.load(ck,weights_only=True,map_location="cpu")
        assert data["start"]==init and data["schedule"]==sched
        net.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
        history=data["history"]
        del data
    tic=time.monotonic()
    cache={}
    for step in range(len(history),STEPS):
        s,v,epoch=order[step]
        if v=="real":
            if s not in cache:
                cache[s]=load(s,"direct","real",True)
            b,sup=cache[s]
        else:
            b,sup=load(s,"direct",v,True)
        opt.zero_grad(set_to_none=True)
        loss,metrics=objective(net,b,sup,epoch)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        values=[float(loss.detach()),float(norm),*metrics.detach().tolist()]
        assert np.isfinite(values).all()
        history.append([step+1,s,v,epoch,*values])
        if (step+1)%24==0:
            print(k,j,step+1,round(float(np.mean([r[4]for r in history[-24:]])),5),
                  round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated())
        if (step+1)%72==0:
            torch.save(dict(start=init,schedule=sched,model=net.state_dict(),optimizer=opt.state_dict(),
                      history=history),root/"state.part")
            (root/"state.part").replace(ck)
    assert len(history)==STEPS and all(int(v["step"])==STEPS for v in opt.state.values())
    assert len(opt.state)==len(list(net.parameters()))
    updates=[float((p.detach()-q).norm())for p,q in zip((net.layers[0].qkv.weight,net.heads[1][-1].weight),start)]
    assert min(updates)>0 and all(torch.isfinite(p).all()for p in net.parameters())
    curve=root/"curve.csv"
    with curve.open("w",newline="")as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("step packet variant epoch total grad depth narrow separation rgb good cause pose accuracy".split())
        w.writerows(history)
    torch.save({k:v.cpu()for k,v in net.state_dict().items()},root/"net.part")
    (root/"net.part").replace(root/"net.pt")
    atomic(root/"receipt.json",dict(kind=k,seed=j,steps=STEPS,parameters=PARAMETERS,prior=prior,start=init,
           schedule=sched,weights=sha(root/"net.pt"),history=sha(curve),trunk=updates[0],head=updates[1],
           peak=torch.cuda.max_memory_allocated(),last_acc=float(np.mean([r[-1] for r in history if r[2]==ALTER[-1]]))))


def confirm():
    result=[]
    for j in SEEDS:
        group=[]
        for k in KINDS:
            d=directory(k,j)
            r=json.loads((d/"receipt.json").read_text())
            history=read(d/"curve.csv")
            assert len(history)==STEPS and r["history"]==sha(d/"curve.csv") and r["weights"]==sha(d/"net.pt")
            assert [(q["packet"],q["variant"],int(q["epoch"]))for q in history]==schedule(j)
            end=torch.load(d/"net.pt",weights_only=True,map_location="cpu",mmap=True)
            state=torch.load(d/"state.pt",weights_only=True,map_location="cpu",mmap=True)
            assert all(torch.equal(t,state["model"][p])for p,t in end.items())
            assert all(int(t["step"])==STEPS for t in state["optimizer"]["state"].values())
            assert len(state["history"])==STEPS and state["start"]==r["start"]
            group.append(r)
        for t in ("schedule","prior","start"):
            assert len({q[t] for q in group})==1
        result+=group
    assert len({q["weights"]for q in result})==len(SEEDS)*len(KINDS)
    save("training",result)


def queue():
    from experiments.v5_summary import verify_group
    verify_group(ROOT,"observe",6)
    jobs={"pilot":(set(),"v7_train",["pilot"],["receipts/start_cause.json"])}
    for j in SEEDS:
        for k in KINDS:
            d=f"cause/{k}_{j}/"
            jobs[f"{k}_{j}"]=({"pilot"},"v7_train",["train",k,str(j)],[d+"receipt.json",d+"net.pt",d+"curve.csv"])
    jobs["confirm"]=(set(jobs),"v7_train",["confirm"],["results/training.csv"])
    run("fit7",jobs,6)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]==["pilot"]:
        setup()
        pilot()
    elif sys.argv[1:]==["confirm"]:
        confirm()
    elif sys.argv[1:]:
        setup()
        torch.cuda.set_per_process_memory_fraction(.15)
        train(sys.argv[2],int(sys.argv[3]))
    else:
        queue()
