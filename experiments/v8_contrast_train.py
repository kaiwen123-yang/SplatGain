"""Matched continuations from the same trained solver, with no evaluation examples."""
from itertools import product
import json
from math import cos,pi
import os
import sys
from time import perf_counter

import numpy as np
import torch
from experiments.v4_queue import ROOT,atomic,sha,run
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import init,gpu
from experiments.v8_data import TRAIN,DIAGNOSTIC
from experiments.v8_residual_train import example,consequence,SEEDS
from experiments.v8_optimize import read as project
from splatgain.v8_rendered import quantize
from splatgain.v8_optics import risk
from splatgain.v8_contrast import editor,RULES,triplet_loss

EPOCHS=8
SIZE=1024
STEPS=EPOCHS*len(TRAIN)
HOME=ROOT/"contrast_fit"
TASKS=tuple(product(SEEDS,RULES))


@torch.no_grad()
def selected(target,cap=SIZE):
    """Sample complete orientations on training targets, uniformly over the list at each radius."""
    n,h,w=target.shape
    valid=(target>=.30)&(target<=8.)
    ix=torch.arange(h*w,device=target.device).reshape(h,w)
    result=[]
    for r in (3,7):
        directions=[]
        for dy,dx in ((0,r),(r,0),(r,r),(r,-r)):
            y=slice(dy,h-dy)
            x=slice(abs(dx),w-abs(dx))
            step=dy*w+dx
            centre=ix[y,x]
            coords=torch.stack((centre-step,centre,centre+step),-1)
            depth=target.flatten(1)[:,coords]
            good=valid.flatten(1)[:,coords].all(-1)&((depth[..., [0,2]]-depth[...,1,None])>.1000001).all(-1)
            frame,u,v=torch.where(good)
            directions.append((frame,coords[u,v]))
        frame=torch.cat([x[0]for x in directions])
        triples=torch.cat([x[1]for x in directions])
        bins=torch.zeros((n,cap,3),device=target.device,dtype=torch.long)
        weights=target.new_zeros((n,cap))
        for j in range(n):
            a=triples[frame==j]
            keep=min(cap,len(a))
            if keep:
                sel=torch.linspace(0,len(a)-1,keep,device=a.device).round().long()
                bins[j,:keep]=a[sel]
                weights[j,:keep]=1.
        result.append((bins,weights))
    return tuple(torch.cat(v,1)for v in zip(*result,strict=True))


def data(s):
    assert s in TRAIN+DIAGNOSTIC
    args=example(s)
    return *args,*selected(args[4])


def load(rule,seed,resume=False):
    if (seed,rule)not in TASKS:
        raise ValueError("unknown contrast treatment")
    folder=(ROOT/"residual_fit/odds" if resume else HOME/rule)/str(seed)
    item=json.loads((folder/"verified.json").read_text())
    assert item["step"]==(480 if resume else STEPS)and item["seed"]==seed
    assert item["kind"]==("odds"if resume else rule)and item["net"]==sha(folder/"model.pt")
    with torch.device("meta"):
        model=editor(rule)
    state=torch.load(folder/"model.pt",map_location="cpu",weights_only=True,mmap=True)
    model.load_state_dict(state,strict=True,assign=True)
    return model.cuda().eval()


def objective(net,rule,record,indices):
    pair,packet,V,K,d,c,protected,positions,active=record
    updated,_,actions=net(pair,packet)
    old,new=[project(g,V[indices],K)for g in quantize(updated,pair)]
    base,geo,photo=risk(old,new,d[indices],c[indices].float()/255.,"marginal")
    event,harm=consequence(old,new,d[indices],protected[indices])
    shape=triplet_loss(old,new,d[indices],positions[indices],active[indices])
    reg=actions.square().mean()
    k=0. if rule in ("no_shape","bias_base")else .085
    loss=base+.7*event+.45*harm+.025*reg+k*shape
    r=net.summary()
    v=torch.stack([loss,geo,photo,event,harm,shape,reg,r[:,0].mean(),r[:,0].max(),r[:,3].mean()])
    return loss,v.detach()


def fit(rule,seed,train=TRAIN,epochs=EPOCHS,publish=True):
    if publish:
        assert train==TRAIN and epochs==EPOCHS
    assert set(train)<=set(TRAIN)
    init()
    torch.manual_seed(seed)
    rng=np.random.default_rng(91000+seed)
    net=load(rule,seed,True).train()
    num=sum(v.numel()for v in net.parameters())
    assert num==42620266
    optimizer=torch.optim.AdamW([{"params":net.solver.parameters()},{"params":net.action.parameters()}],
                                  lr=1.e-5,weight_decay=.012,betas=(.9,.97),fused=True)
    corpus=[data(s)for s in train]
    checks=[data(s)for s in (DIAGNOSTIC if publish else DIAGNOSTIC[:1])]
    support=sum(int(v[-1].sum())for v in corpus)
    seen=sum(int(v[-1].sum())for v in checks)
    assert support>0 and seen>0
    history=[]
    torch.cuda.synchronize()
    tic=perf_counter()
    for epoch in range(epochs):
        stats=[]
        for i,j in enumerate(rng.permutation(len(corpus))):
            step=epoch*len(corpus)+i+1
            factor=min(1.,step/20.)*(.25+.375*(1.+cos(pi*step/(len(corpus)*epochs))))
            for group,rate in zip(optimizer.param_groups,(.000010,.00016),strict=True):
                group["lr"]=rate*factor
            optimizer.zero_grad(set_to_none=True)
            views=gpu(rng.choice(6,size=2,replace=False),torch.long)
            loss,rec=objective(net,rule,corpus[j],views)
            loss.backward()
            if step==1:
                assert net.solver.precision[-1][-1].weight.grad.norm()>0
                assert net.solver.sources.weight.grad.norm()>0
                assert net.action[-1].weight.grad.norm()>0
                if rule in ("signed","absolute","shuffled","no_shape","bias","bias_base"):
                    assert net.solver.blocks[-1].scale.grad.norm()>0
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
            optimizer.step()
            stats.append(torch.cat((rec,norm.detach().reshape(1))))
        with torch.no_grad():
            study=torch.stack([objective(net,rule,t,slice(None))[1]for t in checks])
            a=torch.stack(stats)
            assert torch.isfinite(a).all()and torch.isfinite(study).all()
            values=a.mean(0).tolist()
            diag=study.mean(0).tolist()
            row=dict(kind=rule,seed=seed,step=step,epoch=epoch+1,params=num,train_samples=support,
                     diag_samples=seen,loss=values[0],geo=values[1],photo=values[2],event=values[3],
                     harm=values[4],triplets=values[5],action=values[6],stationarity=values[7],
                     maximum=float(a[:,8].max()),response=values[9],grad=values[10],
                     diag_geo=diag[1],diag_photo=diag[2],diag_event=diag[3],diag_harm=diag[4],
                     diag_triplets=diag[5],diag_maximum=float(study[:,8].max()),
                     elapsed=perf_counter()-tic,allocated=torch.cuda.max_memory_allocated())
            print(row,flush=True)
            history.append(row)
    if publish:
        dest=HOME/rule/str(seed)
        dest.mkdir(exist_ok=False,parents=True)
        torch.save(net.state_dict(),dest/"model.pt")
        torch.save(dict(optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,seed=seed,
                        step=step,kind=rule),dest/"optimizer.pt")
        state=torch.load(dest/"model.pt",map_location="cpu",weights_only=True)
        assert step==STEPS and all(torch.equal(state[k],p.cpu())and torch.isfinite(state[k]).all()
                                   for k,p in net.state_dict().items())
        opt=torch.load(dest/"optimizer.pt",map_location="cpu",weights_only=True)
        history_state=opt["optimizer"]["state"]
        assert len(history_state)>60 and all(int(v["step"])==step and torch.isfinite(v["exp_avg"]).all()
            and torch.isfinite(v["exp_avg_sq"]).all()for v in history_state.values())
        parent=ROOT/f"residual_fit/odds/{seed}/model.pt"
        atomic(dest/"verified.json",dict(net=sha(dest/"model.pt"),optimizer=sha(dest/"optimizer.pt"),
              step=step,seed=seed,kind=rule,params=num,parent=sha(parent)))
        save(f"contrast_fit_{rule}_{seed}",history)
    return history


def queue():
    assert (ROOT/"receipts/residual_fit.exit").read_text().strip()=="0"
    jobs={}
    for n,rule in TASKS:
        outputs=[f"contrast_fit/{rule}/{n}/{k}"for k in ("model.pt","optimizer.pt","verified.json")]
        jobs[f"{n}_{rule}"]=(set(),"v8_contrast_train",[rule,str(n)],outputs+[f"results/contrast_fit_{rule}_{n}.csv"])
    run("contrast_fit",jobs,6)
    save("contrast_fit",[v for n,rule in TASKS for v in read(ROOT/f"results/contrast_fit_{rule}_{n}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,rule,seed=sys.argv
        fit(rule,int(seed))
