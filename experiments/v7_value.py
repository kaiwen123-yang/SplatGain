"""Train action-conditioned value at the same cadence as the shared-material model."""
from contextlib import contextmanager
import hashlib
import json
import os
import sys
from unittest.mock import patch
import torch
import torch.nn.functional as F
from experiments import v7_train as fit,v7_causes as diag,v7_choice as previous,v7_offers as bank
from experiments.v7_map import ROOT,run,setup,read,emit,sha,atomic
from experiments.v5_summary import verify_group
from splatgain.v7_value import ValueUpdate,PointValue,value_loss
from splatgain.v7_responsibility import KINDS

DEST=ROOT/"value"
SIZE=43590076
SMALL=103310
EXTRA=previous.EXTRA


def features(b):
    return {k:v for k,v in b.items()if k not in ("target","teach")}


def objective(net,b,sup,epoch):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(features(b))
    base,metrics=fit.teacher(out["field"],b["target"],[epoch,epoch+3],b["g"],joint_profile=True)
    loss=base+.0005*(out["raw"].square().mean()+out["predicted"].square().mean())
    loss=loss+.001*out["x"].square().mean()+.001*out["uv"].square().mean()
    goal=sup["goal"][1:] if sup else torch.zeros_like(out["x"][1:])
    pose=F.smooth_l1_loss(2.5*torch.tanh(out["x"][1:]/2.5),goal)
    prior=F.smooth_l1_loss(out["mu"][1:],goal)+.25*F.smooth_l1_loss(out["initial"][1:],goal)
    loss=loss+.26*pose+.07*prior
    cls=correct=loss.new_zeros(())
    if sup:
        y=sup["y"].flatten()
        count=(y[:,None]==torch.arange(4,device=y.device)).sum(0)
        weights=1/count.float().clamp_min(64.)
        def nll(x):
            err=F.cross_entropy(x[...,:4].flatten(0,1),y,ignore_index=-1,reduction="none")
            w=weights[y.clamp_min(0)]*(y>=0)
            return (w*err).sum()/w.sum().clamp_min(.1)
        cls=nll(out["raw"])+.20*nll(out["first"])
        correct=(out["raw"][...,:4].argmax(-1).flatten()==y).sum()/(y>=0).sum().clamp_min(1)
        label=(sup["credit"]/.10).clamp(-3.,3.)
        value=F.smooth_l1_loss(out["predicted"][b["legal"]],label[b["legal"]])
        loss=loss+.40*cls+.24*value
    intervention=value_loss(out,b,b["teach"])
    scale=0. if net.control=="unlabelled" else .34
    return loss+scale*intervention,torch.cat([metrics,torch.stack([cls,pose,correct])])


@contextmanager
def adapter():
    for key in ("receipts","results"):
        (DEST/key).mkdir(exist_ok=True,parents=True)
    with patch.multiple(fit,ROOT=DEST,MODELS=DEST/"trained",PARAMETERS=SIZE,STEPS=previous.STEPS,
                        Responsibility=ValueUpdate,objective=objective,schedule=previous.schedule,load=bank.load), \
         patch.multiple(diag,load=bank.load,CONTROLS=diag.CONTROLS+EXTRA),patch.object(emit,"ROOT",DEST):
        yield


def restore(k,j):
    with patch.multiple(fit,MODELS=DEST/"trained",STEPS=previous.STEPS,Responsibility=ValueUpdate):
        return fit.restore(k,j)


def local(j):
    torch.manual_seed(j)
    net=PointValue().cuda()
    assert sum(p.numel()for p in net.parameters())==SMALL
    d=DEST/"point"/str(j)
    d.mkdir(exist_ok=True,parents=True)
    order=previous.schedule(j)
    schedule=hashlib.sha256(json.dumps(order).encode()).hexdigest()
    opt=torch.optim.AdamW(net.parameters(),lr=3.e-4,weight_decay=.01,fused=True)
    history=[]
    ck=d/"state.pt"
    if ck.exists():
        o=torch.load(ck,weights_only=True,map_location="cpu")
        assert o["schedule"]==schedule
        history=o["history"]
        net.load_state_dict(o["model"]);opt.load_state_dict(o["optimizer"])
    for idx in range(len(history),len(order)):
        s,v,e=order[idx]
        b,_=bank.load(s,"direct",v,True)
        opt.zero_grad(set_to_none=True)
        out=net(features(b))
        loss=value_loss(out,b,b["teach"])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append((s,v,e,float(loss.detach()),float(norm)))
        if (idx+1)%72==0:
            torch.save(dict(schedule=schedule,model=net.state_dict(),optimizer=opt.state_dict(),
                 history=history),ck.with_suffix(".part"))
            ck.with_suffix(".part").replace(ck)
            print(j,idx+1,history[-1][-2])
    assert len(history)==648 and all(int(z["step"])==648 for z in opt.state.values())
    torch.save({k:v.cpu()for k,v in net.state_dict().items()},d/"net.pt")
    atomic(d/"receipt.json",dict(seed=j,parameters=SMALL,schedule=schedule,steps=len(history),
              weights=sha(d/"net.pt"),state=sha(ck),first=history[0][-2],last=history[-1][-2]))


def point(j):
    d=DEST/"point"/str(j)
    rec=json.loads((d/"receipt.json").read_text())
    assert rec["weights"]==sha(d/"net.pt")and rec["steps"]==648
    net=PointValue()
    net.load_state_dict(torch.load(d/"net.pt",map_location="cpu",weights_only=True))
    return net.eval().cuda(),rec["weights"]


def queue():
    verify_group(ROOT,"offers",6)
    jobs={"pilot":(set(),"v7_value",["pilot"],["value/receipts/start_cause.json"])}
    for j in fit.SEEDS:
        for k in KINDS:
            path=f"value/trained/{k}_{j}/"
            jobs[f"{k}_{j}"]=({"pilot"},"v7_value",["train",k,str(j)],[path+f for f in ("receipt.json","net.pt","curve.csv")])
    jobs["confirm"]=(set(jobs),"v7_value",["confirm"],["value/results/training.csv"])
    for i in range(6):
        jobs[f"eval_{i}"]=({"confirm"},"v7_value",["assess",str(i)],[f"value/results/cause_{i}.csv"])
    run("value",jobs,6)
    emit.save("value_training",read(DEST/"results/training.csv"))
    rows=[r for i in range(6)for r in read(DEST/"results"/f"cause_{i}.csv")]
    assert len(rows)==len(diag.PUBLIC)*len(diag.EVAL)*(len(diag.ARMS)+len(EXTRA))
    emit.save("value_causes",rows)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="small":
        verify_group(ROOT,"offers",6)
        run("small",{str(j):(set(),"v7_value",["local",str(j)],
            [f"value/point/{j}/"+k for k in ("net.pt","state.pt","receipt.json")]) for j in fit.SEEDS},3)
        emit.save("value_point",[json.loads((DEST/"point"/str(j)/"receipt.json").read_text())for j in fit.SEEDS])
    elif sys.argv[1]=="local":
        setup()
        torch.cuda.set_per_process_memory_fraction(.08)
        local(int(sys.argv[2]))
    else:
        with adapter():
            task=sys.argv[1]
            if task=="pilot":
                setup()
                fit.pilot()
            elif task=="train":
                setup()
                torch.cuda.set_per_process_memory_fraction(.14)
                fit.train(sys.argv[2],int(sys.argv[3]))
            elif task=="confirm":
                fit.confirm()
            else:
                diag.assess(int(sys.argv[2]))
