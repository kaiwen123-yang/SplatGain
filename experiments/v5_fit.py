"""Offline paired surface training on the same 72 TUM packets; never import the query reader."""
import csv
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from experiments.v4_queue import ROOT,atomic,sha,run
from experiments.v4_sources import V3,preload
from experiments.v5_packets import DEST,BANK,CASES
from splatgain.v5_layers import LayerUpdate,KINDS

SEEDS=(11,29,47)
EPOCHS=3
STEPS=EPOCHS*len(CASES)
FITS=ROOT/"trained"


def packet(name,train=False):
    d=DEST/name
    s=json.loads((d/"seal.json").read_text())
    assert sha(d/"bank.pt")==s["data"] and sha(BANK/name/"seal.json")==s["source"]
    b=torch.load(d/"bank.pt",map_location="cuda",weights_only=True)
    if train:
        assert name in CASES
        f=BANK/name/"target.npz"
        assert sha(f)==json.loads((f.parent/"seal.json").read_text())["files"][f.name]
        with np.load(f) as a:
            # Keep RGB in bytes and depth in integers until the two targets are sampled.
            b["target"]=tuple(torch.as_tensor(a[k].astype(dtype),device="cuda") for k,dtype in
                    (("rgb","u1"),("z","i4"),("T","f")))
    return b


def network(kind,seed):
    assert kind in KINDS and seed in SEEDS
    torch.manual_seed(seed)
    net=LayerUpdate(kind)
    path=V3/"rays/fit"/f"joint_{seed}"/"final.pt"
    prior=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    trunk={k[7:]:v for k,v in prior["model"].items()if k.startswith("layers.")}
    net.layers.load_state_dict(trunk,strict=True)
    expected=42687064 if hasattr(net,"observation") else 42673240
    assert sum(p.numel()for p in net.parameters())==getattr(net,"parameter_count",expected)
    return net.cuda(),sha(path)


def teacher(field,target,ids,reference=None,*,joint_profile=False):
    import gsplat
    rgb,z,T=target
    c=rgb[ids].float()/255.
    d=z[ids].float()/5000.
    valid=(d>=.30)&(d<=8.)
    shape=d.shape
    # Joint threshold: centre and both flanks from one direction in one camera.
    ridges=torch.zeros_like(valid)
    wings=torch.zeros_like(valid)
    for dim in (1,2):
        for r in (3,7):
            left,right=d.roll(r,dim),d.roll(-r,dim)
            good=valid & (left>d+.1)&(right>d+.1)&(left<=8)&(right<=8)
            good.narrow(dim,0,r).fill_(False)
            good.narrow(dim,shape[dim]-r,r).fill_(False)
            ridges |= good
            wings |= good.roll(r,dim)|good.roll(-r,dim)
    K=field.new_tensor([[525.,0.,320.],[0.,525.,240.],[0.,0.,1.]])[None].repeat(len(ids),1,1)
    img,a,_=gsplat.rasterization(*(field[:,s].contiguous()for s in
          (slice(0,3),slice(3,7),slice(7,10),10,slice(11,14))),torch.linalg.inv(T[ids]).contiguous(),
          K,640,480,packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
    pred=img[...,3]
    alpha=a[...,0]
    err=(pred-d).abs()
    depth=(err/.10).clamp_max(4)+.4*(err/.02).clamp_max(1)
    color=(img[...,:3]+.05*(1-a)-c).abs().mean(-1)
    absent=F.relu(.7-alpha)
    def avg(x,w):
        return (x*w).sum()/w.sum().clamp_min(1)
    core=avg(depth+2*absent,valid)
    thin=avg(depth+2*absent,ridges|wings)
    violation=[]
    for dim in (1,2):
        for r in (3,7):
            valid_pair=valid&(d.roll(r,dim)>d+.1)&(d.roll(-r,dim)>d+.1)
            valid_pair&=(d.roll(r,dim)<=8)&(d.roll(-r,dim)<=8)
            valid_pair.narrow(dim,0,r).fill_(False)
            valid_pair.narrow(dim,shape[dim]-r,r).fill_(False)
            gap=torch.minimum(pred.roll(r,dim),pred.roll(-r,dim))-pred
            violation.append(avg(F.relu(.11-gap).clamp_max(.5),valid_pair))
    separation=torch.stack(violation).mean()
    loss=core+.045*thin+.15*separation+2*color.mean()
    if joint_profile:
        from splatgain.v6_route import profile_loss
        loss=loss+.085*profile_loss(d,pred,alpha,valid)
    if reference is not None:
        # Same target, frozen seed. Penalize damage to previously supported
        # surfaces separately from recovery on previously incorrect pixels.
        with torch.no_grad():
            old,op,_=gsplat.rasterization(*(reference[:,s].contiguous() for s in
                    (slice(0,3),slice(3,7),slice(7,10),10,slice(11,14))),
                    torch.linalg.inv(T[ids]).contiguous(),K,640,480,packed=False,eps2d=.09,
                    near_plane=.05,render_mode="RGB+ED")
            good0=((old[...,3]-d).abs()<=.10)&(op[...,0]>=.5)&valid
            diff0=(old[...,:3]+.05*(1-op)-c).abs().mean(-1)
        success=torch.sigmoid((.10-err)/.014)*torch.sigmoid((alpha-.5)/.055)
        harm=avg(1-success,good0)
        repair=avg(1-success,valid&~good0)
        loss=loss+.45*harm+.18*repair+3*F.relu(color-diff0).mean()
    hit=avg(((err<=.1)&(alpha>=.5)).float(),valid)
    return loss,torch.stack([core,thin,separation,color.mean(),hit])


def step(net,b,epoch):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        g,x,u,head=net(b)
    loss,stats=teacher(g,b["target"],[epoch,epoch+3],b["field"] if "witness" in b else None)
    loss=loss+.001*head.square().mean()+.002*x.square().mean()+.001*u.square().mean()
    return loss,stats


def pilot():
    b=packet(CASES[0],True)
    out=[]
    for k in KINDS:
        net,prior=network(k,11)
        loss,stats=step(net,b,0)
        loss.backward()
        norms=[float(layer.weight.grad.norm()) for layer in
              (net.output[0][-1],net.output[1][-1],net.layers[0].qkv,net.layers[5].qkv,net.response[0])]
        assert all(np.isfinite(x)and x>0 for x in norms)
        out.append(dict(kind=k,loss=float(loss.detach()),norms=norms))
        print(out[-1])
        del net
    atomic(ROOT/"receipts/pilot.json",out)


def directory(kind,seed):
    return FITS/f"{kind}_{seed}"


def train(kind,seed):
    assert (ROOT/"receipts/pilot.json").exists()
    folder=directory(kind,seed)
    folder.mkdir(parents=True,exist_ok=True)
    net,prior=network(kind,seed)
    initial=[z.detach().clone() for z in (net.layers[0].qkv.weight,net.output[1][1].weight)]
    optim=torch.optim.AdamW([dict(params=net.layers.parameters(),lr=1.e-5),
            dict(params=[v for k,v in net.named_parameters() if not k.startswith("layers.")],lr=1.e-4)],
             weight_decay=.01,fused=True)
    cache={}
    rng=np.random.default_rng(seed)
    plan=[(epoch,str(name))for epoch in range(EPOCHS)for name in rng.permutation(CASES)]
    history=[]
    ck=folder/"state.pt"
    if ck.exists():
        record=torch.load(ck,map_location="cpu",weights_only=True)
        assert record["plan"]==plan and record["prior"]==prior
        net.load_state_dict(record["weights"])
        optim.load_state_dict(record["optim"])
        history=record["history"]
        del record
    start=time.monotonic()
    for j in range(len(history),len(plan)):
        epoch,name=plan[j]
        if name not in cache:
            cache[name]=packet(name,True)
        optim.zero_grad(set_to_none=True)
        loss,stats=step(net,cache[name],epoch)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        if j==0:
            assert all(not torch.equal(t,z) for t,z in
                       zip(initial,(net.layers[0].qkv.weight,net.output[1][1].weight),strict=True))
        numbers=[float(loss.detach()),float(norm),*stats.detach().tolist()]
        assert np.isfinite(numbers).all()
        history.append([j+1,epoch,name,*numbers])
        if (j+1)%24==0:
            print(kind,seed,j+1,round(np.mean([r[3]for r in history[-24:]]),6),
                  round(time.monotonic()-start,2),torch.cuda.max_memory_allocated())
        if (j+1)%72==0:
            torch.save(dict(plan=plan,prior=prior,weights=net.state_dict(),optim=optim.state_dict(),
                       history=history),folder/"state.part")
            (folder/"state.part").replace(ck)
    assert len(history)==STEPS and all(torch.isfinite(v).all() for v in net.parameters())
    assert all(int(optim.state[v]["step"])==STEPS for v in net.parameters())
    changes=[float((z.detach()-t).norm()) for t,z in
             zip(initial,(net.layers[0].qkv.weight,net.output[1][1].weight),strict=True)]
    assert min(changes)>0.
    with (folder/"curve.csv").open("w",newline="")as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("step epoch packet loss grad core thin separation color good10".split())
        writer.writerows(history)
    final=folder/"net.pt"
    torch.save({k:v.detach().cpu()for k,v in net.state_dict().items()},final)
    atomic(folder/"receipt.json",dict(kind=kind,seed=seed,prior=prior,parameters=sum(p.numel() for p in net.parameters()),
               trunk_change=changes[0],head_change=changes[1],
               updates=len(history),weights=sha(final),curve=sha(folder/"curve.csv"),peak=torch.cuda.max_memory_allocated()))


def restore(kind,seed):
    folder=directory(kind,seed)
    r=json.loads((folder/"receipt.json").read_text())
    assert (r["kind"],r["seed"],r["updates"])==(kind,seed,STEPS)
    assert sha(folder/"net.pt")==r["weights"]
    net=LayerUpdate(kind)
    net.load_state_dict(torch.load(folder/"net.pt",weights_only=True,map_location="cpu"))
    return net.cuda().eval(),r["weights"]


if __name__=="__main__":
    torch.set_num_threads(1)
    os.umask(0o077)
    if len(sys.argv)>1:
        preload()
        torch.cuda.set_per_process_memory_fraction(.17)
        if sys.argv[1]=="pilot":
            pilot()
        else:
            train(sys.argv[1],int(sys.argv[2]))
    else:
        assert not json.loads((ROOT/"receipts/packets.json").read_text())["failed"]
        jobs={"first":(set(),"v5_fit",["pilot"],["receipts/pilot.json"])}
        for i in SEEDS:
            for k in KINDS:
                jobs[f"{i}_{k}"]=({"first"},"v5_fit",[k,str(i)],[f"trained/{k}_{i}/receipt.json",f"trained/{k}_{i}/net.pt"])
        run("trained",jobs,4)
