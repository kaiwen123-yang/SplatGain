"""Matched end-to-end fitting of the discrete camera and foreground interaction."""
import json
import math
import os
from itertools import product
from time import perf_counter
import sys

import numpy as np
import torch

from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v9_options import checked,TRAIN,DIAGNOSTIC,init
from splatgain.v9_partition import Editor,pack,supervised,SEEDS,TYPES

EPOCHS=10
STEPS=len(TRAIN)*EPOCHS
TARGET=ROOT/"v9/partition"
CONFIGS=tuple(product(SEEDS,TYPES))


def example(s):
    if s not in TRAIN+DIAGNOSTIC:
        raise ValueError("only fitting windows have labels")
    buf=checked(s)
    target=checked(s,"labels")["target"]
    assert target.shape==buf["obs"].shape
    packet=pack(buf)
    return packet,target[packet["ids"]]


def prediction(model,trial):
    packet,target=trial
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        ans=model(packet)
    loss,parts=supervised(ans,target,packet["valid"])
    with torch.no_grad():
        x=ans[-1]
        consider=packet["live"]
        chosen=x.action.argmax(-1)
        accept=((chosen>0)&consider).float().sum()/consider.sum()
        cov=x.derivative
        off=cov-torch.diag_embed(cov.diagonal(dim1=-2,dim2=-1))
        info=torch.stack((loss.detach(),*parts,accept,x.camera.max(1).values.mean(),off.abs().amax()))
    return loss,info


def load(kind,seed,folder=None):
    if (seed,kind)not in CONFIGS:
        raise ValueError("unregistered model")
    path=(folder or TARGET)/kind/str(seed)
    row=json.loads((path/"verified.json").read_text())
    assert row["kind"]==kind and row["seed"]==seed and row["step"]==STEPS
    assert row["net"]==sha(path/"model.pt")
    with torch.device("meta"):
        model=Editor(kind)
    state=torch.load(path/"model.pt",map_location="cpu",mmap=True,weights_only=True)
    model.load_state_dict(state,strict=True,assign=True)
    return model.cuda().eval()


def train(kind,seed,*,trainset=TRAIN,epochs=EPOCHS,publish=True):
    if (seed,kind)not in CONFIGS or not set(trainset)<=set(TRAIN):
        raise ValueError("unexpected supervision")
    if publish:
        assert trainset==TRAIN and epochs==EPOCHS
    init()
    torch.manual_seed(seed)
    rng=np.random.default_rng(42000+seed)
    model=Editor(kind).cuda()
    count=sum(p.numel()for p in model.parameters())
    net_signature=sum(float(p.detach().double().sum())for p in model.parameters()if p.requires_grad and p.numel()<2000)
    opt=torch.optim.AdamW(model.parameters(),lr=7.e-5,weight_decay=.015,betas=(.9,.975),fused=True)
    corpus=[example(s)for s in trainset]
    val=[example(s)for s in DIAGNOSTIC]if publish else corpus[:1]
    train_samples=sum(int(x["live"].sum())for x,_ in corpus)
    history=[]
    torch.cuda.synchronize()
    start=perf_counter()
    first_grad=0.
    for epoch in range(epochs):
        logs=[]
        model.train()
        for q,ix in enumerate(rng.permutation(len(corpus))):
            step=epoch*len(corpus)+q+1
            rate=7.e-5*min(1.,step/24.)*(.2+.4*(1.+math.cos(math.pi*step/(len(corpus)*epochs))))
            opt.param_groups[0]["lr"]=rate
            opt.zero_grad(set_to_none=True)
            loss,info=prediction(model,corpus[ix])
            loss.backward()
            if step==1:
                assert model.embed[0].weight.grad.norm()>0. and model.return_message.weight.grad.norm()>0.
                if kind=="conditional":
                    first_grad=float(model.blocks[-1].scale.grad.norm())
                    assert first_grad>0.
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.75)
            opt.step()
            logs.append(torch.cat([info,norm.detach().reshape(1)]))
        with torch.no_grad():
            model.eval()
            validation=torch.stack([prediction(model,q)[1]for q in val])
            result=torch.stack(logs)
            assert torch.isfinite(validation).all() and torch.isfinite(result).all()
            values=result.mean(0).tolist()
            dev=validation.mean(0).tolist()
            row=dict(kind=kind,seed=seed,params=count,step=step,epoch=epoch+1,
                     examples=train_samples,start_sum=net_signature,first_response_grad=first_grad,
                     loss=values[0],cost=values[1],action=values[2],pose=values[3],
                     chosen=values[4],strongest=values[5],offdiag=values[6],gradient=values[7],
                     check_loss=dev[0],check_action=dev[2],check_pose=dev[3],check_chosen=dev[4],
                     elapsed_s=perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            print(kind,seed,step,round(row["loss"],5),round(row["check_loss"],5),
                  round(row["elapsed_s"],3),flush=True)
            history.append(row)
    if publish:
        assert step==STEPS
        folder=TARGET/kind/str(seed)
        folder.mkdir(parents=True,exist_ok=False)
        torch.save(model.state_dict(),folder/"model.pt")
        torch.save(dict(optimizer=opt.state_dict(),rng=rng.bit_generator.state,epoch=epochs,
                        cpu=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state(),step=step,
                        seed=seed,kind=kind),folder/"state.pt")
        atomic(folder/"verified.json",dict(kind=kind,seed=seed,step=step,params=count,
                   net=sha(folder/"model.pt"),optimizer=sha(folder/"state.pt")))
        restored=load(kind,seed)
        assert all(torch.equal(x,y)for x,y in zip(model.state_dict().values(),restored.state_dict().values(),strict=True))
        save(f"v9_partition_train_{kind}_{seed}",history)
    return model,history


def verify(kind,seed):
    path=TARGET/kind/str(seed)
    doc=json.loads((path/"verified.json").read_text())
    assert doc["kind"]==kind and doc["step"]==STEPS and doc["seed"]==seed
    assert doc["net"]==sha(path/"model.pt")and doc["optimizer"]==sha(path/"state.pt")
    state=torch.load(path/"state.pt",map_location="cpu",mmap=True,weights_only=True)
    assert state["step"]==STEPS and state["kind"]==kind and state["seed"]==seed and state["epoch"]==EPOCHS
    assert all(int(t["step"])==STEPS and torch.isfinite(t["exp_avg"]).all() and torch.isfinite(t["exp_avg_sq"]).all()
               for t in state["optimizer"]["state"].values())
    weights=torch.load(path/"model.pt",map_location="cpu",mmap=True,weights_only=True)
    assert sum(q.numel()for q in weights.values())==doc["params"]and all(torch.isfinite(q).all()for q in weights.values())
    return dict(kind=kind,seed=seed,step=STEPS,params=doc["params"],names=len(weights),
                optimized=len(state["optimizer"]["state"]),model_bytes=(path/"model.pt").stat().st_size,
                state_bytes=(path/"state.pt").stat().st_size)


def queue():
    assert (ROOT/"receipts/v9_options.exit").read_text().strip()=="0"
    jobs={}
    for seed,kind in CONFIGS:
        folder=f"v9/partition/{kind}/{seed}"
        jobs[f"fit_{kind}_{seed}"]=(set(),"v9_partition_train",["fit",kind,str(seed)],
                 [folder+"/"+k for k in ("model.pt","state.pt","verified.json")]+[
                     f"results/v9_partition_train_{kind}_{seed}.csv"])
    jobs["check"]=(set(jobs),"v9_partition_train",["check"],["results/v9_partition_models.csv"])
    run("v9_partition_train",jobs,3)
    save("v9_partition_train",[r for seed,kind in CONFIGS for r in
                               read(ROOT/f"results/v9_partition_train_{kind}_{seed}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1:]==["check"]:
        torch.set_num_threads(2)
        save("v9_partition_models",[verify(kind,seed)for seed,kind in CONFIGS])
    else:
        _,op,kind,n=sys.argv
        assert op=="fit"
        train(kind,int(n))
