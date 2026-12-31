"""Paired interventions share the source measurements. Both train through written Gaussian fields."""
from math import cos,pi
import json
import os
import sys
from time import perf_counter

import torch
import numpy as np
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_birth_data import TRAIN,DIAGNOSTIC,fetch
from experiments.v8_residual_train import load as previous,SEEDS
from experiments.v8_store import V7,init,gpu
from experiments.v8_optimize import read as draw
from splatgain.v8_joint_write import KINDS,JointWriter,pair_error
from splatgain.v8_rendered import grid
from splatgain.v8_optics import risk

HOME=ROOT/"joint_pose"
EPOCHS=8


def teaching(s):
    assert s in TRAIN+DIAGNOSTIC
    samples=fetch(s)
    # Only these labelled fitting windows can supply other camera targets.
    path=V7/"inputs"/s
    meta=json.loads((path/"seal.json").read_text())
    assert sha(path/"target.npz")==meta["files"]["target.npz"]
    with np.load(path/"target.npz",allow_pickle=False)as f:
        views=gpu(np.linalg.inv(f["T"]))
        d=gpu(f["z"].astype("f")/5000.)
        rgb=gpu(f["rgb"],torch.uint8)
    assert len(d)==len(rgb)==len(views)==6
    K=gpu([[525.,0.,320.],[0.,525.,240.],[0.,0.,1.]])
    return samples,views,K,d,rgb


def quantized(g):
    origin=g[:,:3].detach().amin(0)
    span=(g[:,:3].detach().amax(0)-origin).clamp_min(1.e-7)
    pos=origin+span*grid((g[:,:3]-origin)/span,65535.)
    return torch.cat((pos,g[:,3:7],g[:,7:10].half().float(),grid(g[:,10:],255.)),1)


def objective(net,kind,example,ids):
    samples,views,K,d,rgb=example
    values=[]
    cameras=[]
    metrics=[]
    for sample in samples:
        fields,pose,reg,checks=net(sample)
        first,second=[draw(quantized(g),views[ids],K)for g in fields]
        loss,geometry,appearance=risk(first,second,d[ids],rgb[ids].float()/255.,"marginal")
        values.append(loss+.025*reg)
        cameras.append(pose)
        metrics.extend([geometry,appearance,checks[:,0].mean(),checks[:,1].mean()])
    translation,rotation=pair_error(*cameras)
    drift,spin=pair_error(samples[0]["pose"],cameras[0])
    total=.5*(values[0]+values[1])+.006*(drift+spin)
    if kind!="unpaired":
        total=total+.08*(translation+rotation)
    return total,torch.stack([total.detach(),*metrics,translation.detach(),rotation.detach(),drift.detach(),spin.detach()])


def new_model(kind,n):
    net=JointWriter(kind)
    net.load_state_dict(previous("odds",n).state_dict(),strict=True)
    return net.cuda()


def fit(kind,n,train=TRAIN,epochs=EPOCHS,save_state=True):
    assert n in SEEDS and kind in KINDS and set(train)<=set(TRAIN)
    if save_state:
        assert epochs==EPOCHS and train==TRAIN
    init()
    torch.manual_seed(n)
    rng=np.random.default_rng(744+n)
    net=new_model(kind,n)
    net.train()
    opt=torch.optim.AdamW([{"params":net.solver.parameters()},{"params":net.action.parameters()}],
                         lr=.000012,weight_decay=.012,betas=(.9,.97),fused=True)
    cases=[teaching(s)for s in train]
    checks=[teaching(s)for s in DIAGNOSTIC]
    torch.cuda.synchronize()
    start=perf_counter()
    history=[]
    count=sum(p.numel()for p in net.parameters())
    assert count==42620266
    for epoch in range(epochs):
        block=[]
        for j,idx in enumerate(rng.permutation(len(cases))):
            step=epoch*len(cases)+j+1
            factor=min(1.,step/20.)*(.25+.375*(1.+cos(pi*step/(len(cases)*epochs))))
            for pg,lr in zip(opt.param_groups,(.000014,.00015),strict=True):
                pg["lr"]=lr*factor
            opt.zero_grad(set_to_none=True)
            sample=gpu(rng.choice(6,2,replace=False),torch.long)
            loss,metrics=objective(net,kind,cases[idx],sample)
            loss.backward()
            if step==1:
                for param in (net.solver.precision[-1][-1].weight,net.action[-1].weight,net.solver.sources.weight):
                    assert torch.isfinite(param.grad).all() and param.grad.norm()>0.
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
            opt.step()
            block.append(torch.cat([metrics,norm.detach().reshape(1)]))
        with torch.no_grad():
            internal=torch.stack([objective(net,kind,x,slice(None))[1]for x in checks])
            log=torch.stack(block)
            assert torch.isfinite(log).all()and torch.isfinite(internal).all()
            val=internal.mean(0).tolist()
            train_stats=log.mean(0).tolist()
            tags=("loss","original_geo","original_photo","original_block","original_pair",
                  "noisy_geo","noisy_photo","noisy_block","noisy_pair","translation",
                  "rotation","drift","spin","grad")
            row=dict(kind=kind,seed=n,epoch=epoch+1,step=step,params=count,
                     **dict(zip(tags,train_stats,strict=True)),
                     **{"diag_"+k:x for k,x in zip(tags[:-1],val,strict=True)},
                     elapsed=perf_counter()-start,allocated=torch.cuda.max_memory_allocated())
            history.append(row)
            print(row,flush=True)
    if save_state:
        dest=HOME/kind/str(n)
        dest.mkdir(exist_ok=False,parents=True)
        torch.save(net.state_dict(),dest/"model.pt")
        torch.save(dict(optimizer=opt.state_dict(),step=step,seed=n,kind=kind,
                        rng=rng.bit_generator.state),dest/"optimizer.pt")
        saved=torch.load(dest/"model.pt",weights_only=True,map_location="cpu")
        assert all(torch.equal(saved[k],v.cpu())and torch.isfinite(saved[k]).all()for k,v in net.state_dict().items())
        raw=torch.load(dest/"optimizer.pt",weights_only=True,map_location="cpu")
        state=raw["optimizer"]["state"]
        assert len(state)>60 and all(int(t["step"])==step and torch.isfinite(t["exp_avg"]).all()and
                                    torch.isfinite(t["exp_avg_sq"]).all()for t in state.values())
        atomic(dest/"verified.json",dict(kind=kind,seed=n,step=step,params=count,net=sha(dest/"model.pt"),
                                          optimizer=sha(dest/"optimizer.pt")))
        save(f"joint_pose_{kind}_{n}",history)
    return history


def load(kind,n):
    assert kind in KINDS and n in SEEDS
    folder=HOME/kind/str(n)
    record=json.loads((folder/"verified.json").read_text())
    assert record["step"]==EPOCHS*len(TRAIN) and record["seed"]==n and record["kind"]==kind
    assert sha(folder/"model.pt")==record["net"]
    model=JointWriter(kind)
    model.load_state_dict(torch.load(folder/"model.pt",weights_only=True,map_location="cpu"))
    return model.cuda().eval()


def queue():
    jobs={}
    for k in KINDS:
        for n in SEEDS:
            files=[f"joint_pose/{k}/{n}/{f}"for f in ("model.pt","optimizer.pt","verified.json")]
            jobs[f"{n}_{k}"]=(set(),"v8_joint_fit",[k,str(n)],files+[f"results/joint_pose_{k}_{n}.csv"])
    run("joint_pose",jobs,6)
    save("joint_pose",[row for k in KINDS for n in SEEDS for row in read(ROOT/f"results/joint_pose_{k}_{n}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        fit(sys.argv[1],int(sys.argv[2]))
    else:
        queue()
