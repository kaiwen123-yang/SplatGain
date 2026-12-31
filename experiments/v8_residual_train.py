"""Compare robust directed messages on common protected inputs. Only original fitting data train the editor."""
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
from experiments.v8_condition_color import colored
from experiments.v8_data import TRAIN,DIAGNOSTIC
from experiments.v8_store import V7,init,gpu
from experiments.v8_refit import load as restore,SEEDS
from experiments.v8_optimize import read as draw
from splatgain.v8_residual import KINDS,ProtectedEditor
from splatgain.v8_rendered import quantize
from splatgain.v8_optics import risk

METHODS=KINDS+("unprotected",)
EPOCHS=8
HOME=ROOT/"residual_fit"


def model_kind(kind):
    return "odds" if kind=="unprotected" else kind


def initialize(kind,seed):
    base="pool" if kind=="pool_native" else "joint"
    trained=restore(base,seed)
    model=ProtectedEditor(model_kind(kind))
    model.inherit(trained.state_dict())
    return model.cuda()


@torch.no_grad()
def example(s):
    assert s in TRAIN+DIAGNOSTIC
    pair,packet=colored(s)
    path=V7/"inputs"/s
    assert sha(path/"target.npz")==json.loads((path/"seal.json").read_text())["files"]["target.npz"]
    with np.load(path/"target.npz",allow_pickle=False)as record:
        depth=gpu(record["z"].astype("f")/5000.)
        rgb=gpu(record["rgb"],torch.uint8)
        poses=gpu(np.linalg.inv(record["T"]))
    assert len(poses)==6
    K=poses.new_tensor([[525.,0.,320.],[0.,525.,240.],[0.,0.,1.]])
    (z0,_,a0),(z1,_,a1)=[draw(v,poses,K)for v in pair]
    z=torch.where(a1>=.5,z1,torch.where(a0>=.5,z0,0.))
    protected=(z>0.)&((z-depth).abs()<=.10)&(depth>=.30)&(depth<=8.)
    return pair,packet,poses,K,depth,rgb,protected


def consequence(old,new,d,known):
    """Differentiate expected hit, miss and too-near cost, with extra weight on existing hits."""
    z0,_,a0=old
    z1,_,a1=new
    first=torch.sigmoid((a1-.5)/.055)
    second=(1.-first)*torch.sigmoid((a0-.5)/.055)
    def surface(z):
        diff=z-d
        distance=diff.abs()
        return (torch.sigmoid((.10-distance)/.019)+.35*torch.sigmoid((.02-distance)/.007)
                -.35*torch.sigmoid((-.10-diff)/.018))
    utility=first*surface(z1)+second*surface(z0)-.45*(1.-first-second)
    valid=(d>=.30)&(d<=8.)
    cost=(1.35-utility)*valid
    harm=(cost*known).sum()/known.sum().clamp_min(1)
    return cost.sum()/valid.sum().clamp_min(1),harm


def objective(model,kind,record,index):
    pair,packet,poses,K,depth,rgb,protected=record
    fields,_,actions=model(pair,packet)
    quantized=quantize(fields,pair)
    old,new=[draw(g,poses[index],K)for g in quantized]
    d=depth[index]
    reg=actions.square().mean()
    base,geo,photo=risk(old,new,d,rgb[index].float()/255.,"marginal")
    event,harm=consequence(old,new,d,protected[index])
    value=base+.7*event+(.0 if kind=="unprotected" else .45)*harm+.025*reg
    diagnostics=model.summary()
    return value,torch.cat([torch.stack([value.detach(),geo,photo,event.detach(),harm.detach(),reg.detach()]),
                            diagnostics.mean(0),diagnostics[:,0].max().reshape(1)])


def fit(kind,seed,train=TRAIN,epochs=EPOCHS,publish=True):
    assert kind in METHODS and seed in SEEDS and set(train)<=set(TRAIN)
    if publish:
        assert train==TRAIN and epochs==EPOCHS
    init()
    torch.manual_seed(seed)
    rng=np.random.default_rng(4000+seed)
    model=initialize(kind,seed)
    model.train()
    optimizer=torch.optim.AdamW([{"params":model.solver.parameters()},{"params":model.action.parameters()}],
                                 lr=.00001,weight_decay=.012,betas=(.9,.97),fused=True)
    corpus=[example(s)for s in train]
    validation=[example(s)for s in DIAGNOSTIC]
    params=sum(p.numel()for p in model.parameters())
    history=[]
    torch.cuda.synchronize()
    tic=perf_counter()
    for epoch in range(epochs):
        logs=[]
        for i,j in enumerate(rng.permutation(len(corpus))):
            step=epoch*len(corpus)+i+1
            rate=min(1.,step/20.)*(.25+.375*(1.+cos(pi*step/(len(corpus)*epochs))))
            for group,lr in zip(optimizer.param_groups,(.000010,.00016),strict=True):
                group["lr"]=lr*rate
            optimizer.zero_grad(set_to_none=True)
            cameras=gpu(rng.choice(6,size=2,replace=False),torch.long)
            value,stats=objective(model,kind,corpus[j],cameras)
            value.backward()
            if step==1:
                assert model.solver.sources.weight.grad.norm()>0
                assert model.solver.precision[-1][-1].weight.grad.norm()>0
                assert model.action[-1].weight.grad.norm()>0
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
            optimizer.step()
            logs.append(torch.cat((stats,norm.detach().reshape(1))))
        with torch.no_grad():
            checks=torch.stack([objective(model,kind,test,slice(None))[1]for test in validation])
            logs=torch.stack(logs)
            assert torch.isfinite(logs).all() and torch.isfinite(checks).all()
            loss,geo,photo,event,harm,change,err,active,saturated,cross,_,grad=logs.mean(0).tolist()
            diag,gd,pd,ev,hm,*_=checks.mean(0).tolist()
            row=dict(kind=kind,seed=seed,step=step,epoch=epoch+1,params=params,loss=loss,geometry=geo,
                     photo=photo,event=event,harm=harm,change=change,stationarity=err,
                     max_error=float(logs[:,10].max()),active=active,saturated=saturated,cross=cross,
                     grad=grad,diagnostic=diag,diag_geometry=gd,diag_photo=pd,diag_event=ev,diag_harm=hm,
                     elapsed=perf_counter()-tic,allocated=torch.cuda.max_memory_allocated())
            print(row,flush=True)
            history.append(row)
    if publish:
        folder=HOME/kind/str(seed)
        folder.mkdir(parents=True,exist_ok=False)
        torch.save(model.state_dict(),folder/"model.pt")
        torch.save(dict(optimizer=optimizer.state_dict(),step=step,seed=seed,kind=kind,
                        rng=rng.bit_generator.state),folder/"optimizer.pt")
        saved=torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
        assert all(torch.equal(p.cpu(),saved[k])and torch.isfinite(saved[k]).all()
                   for k,p in model.state_dict().items())
        training=torch.load(folder/"optimizer.pt",map_location="cpu",weights_only=True)
        state=training["optimizer"]["state"]
        assert len(state)>60 and all(int(v["step"])==step and torch.isfinite(v["exp_avg"]).all() and
                                    torch.isfinite(v["exp_avg_sq"]).all()for v in state.values())
        atomic(folder/"verified.json",dict(net=sha(folder/"model.pt"),optimizer=sha(folder/"optimizer.pt"),
                                           step=step,seed=seed,kind=kind,params=params))
        save(f"residual_fit_{kind}_{seed}",history)
    return history


def load(kind,seed):
    assert kind in METHODS and seed in SEEDS
    folder=HOME/kind/str(seed)
    info=json.loads((folder/"verified.json").read_text())
    assert info["kind"]==kind and info["seed"]==seed and info["step"]==len(TRAIN)*EPOCHS
    assert info["net"]==sha(folder/"model.pt")
    model=ProtectedEditor(model_kind(kind))
    model.load_state_dict(torch.load(folder/"model.pt",map_location="cpu",weights_only=True))
    return model.cuda().eval()


def queue():
    checks=read(ROOT/"results/protected_color.csv")
    assert set(TRAIN+DIAGNOSTIC)<={r["scene"]for r in checks}
    tasks={}
    for seed in SEEDS:
        for kind in METHODS:
            files=[f"residual_fit/{kind}/{seed}/{k}"for k in ("model.pt","optimizer.pt","verified.json")]
            tasks[f"{seed}_{kind}"]=(set(),"v8_residual_train",[kind,str(seed)],
                                              files+[f"results/residual_fit_{kind}_{seed}.csv"])
    run("residual_fit",tasks,6)
    save("residual_fit",[r for n in SEEDS for k in METHODS for r in
                         read(ROOT/f"results/residual_fit_{k}_{n}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        fit(sys.argv[1],int(sys.argv[2]))
    else:
        queue()
