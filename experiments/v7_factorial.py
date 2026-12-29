"""Replay the eight actual subsets of the existing perturbations on training and calibration data."""
import os
import sys
import json
from functools import lru_cache
import torch
import numpy as np
from experiments import v7_windows as old
from experiments.v7_map import ROOT,setup,run,atomic,emit,sha
from experiments.v5_summary import verify_group
from splatgain.v7_factorial import decompose,mismatch,label
from splatgain.v7_windows import render,select,split
from splatgain.v7_replenish import camera

DEST=old.HERE/"interventions"
NAMES=old.NAMES


def intervention(s,v,g,n):
    # Mirror the original generator. Reconstructed outputs must match the original
    # camera bias and ordered retained field exactly before any target is used.
    if (s,v)not in NAMES:
        raise ValueError("no controlled targets on the external evaluation streams")
    idx=NAMES.index((s,v))
    rng=np.random.default_rng(363251+idx*29)
    bound=rng.uniform(.15,.65,(n,1))
    bias=rng.normal(size=(n,6))*bound*(rng.random((n,1))<.72)
    bias[0]=0.
    if v!="mixed":
        return torch.ones(len(g),device=g.device,dtype=torch.bool),torch.zeros_like(g[:,:3])
    x=g[:,:3].cpu().numpy()
    cell=.035+rng.uniform(0.,.085)
    key=np.floor((x+rng.random(3))/cell)
    _,rev=np.unique(key,axis=0,return_inverse=True)
    rev=rev.reshape(-1)
    chosen=rng.random(rev.max()+1)
    keep=chosen[rev]>.16
    shift=(chosen>.16)&(chosen<.38)
    offsets=rng.normal(0.,.024,(len(chosen),3))*shift[:,None]
    return torch.as_tensor(keep,device=g.device),g.new_tensor(offsets[rev])


def draw(g,k,T,indices):
    K,V=camera(k,T,g)
    stack=[]
    for j in range(0,len(T),4):
        sl=slice(j,j+4)
        img,alpha,_=render(g,V[sl],K,480,640)
        stack.append(torch.cat([select(img,indices[sl]),select(alpha,indices[sl])],-1))
    return torch.cat(stack)


def packet(pack,k):
    return pack[k].transpose(0,1).flatten(1,2).contiguous().cuda()


@torch.inference_mode()
def generate(s,v):
    if (s,v)not in NAMES:
        raise ValueError(s)
    _,_,k,T,_=old.source(s)
    folder=old.DEST/s/v
    record=json.loads((folder/"seal.json").read_text())
    pack,supervision=old.files(s,v,True)
    ix=packet(pack,"px")
    old_id=packet(pack,"id")
    matched=packet(pack,"match")
    g=torch.load(old.sealed(s,"field.pt"),map_location="cuda",weights_only=True)
    U,h,goal=old.modify(s,v,T,g)
    keep,delta=intervention(s,v,g,len(T))
    full=g.clone()
    full[:,:3]+=delta
    assert torch.equal(h,full[keep])and len(h)==record["points"]
    assert torch.equal(torch.as_tensor(goal).half(),supervision["goal"])
    assert torch.all(delta[~keep]==0.)
    states={}
    for corrected in range(8):
        mask=corrected&({"real":0,"motion":1,"mixed":7}[v])
        if mask in states:
            states[corrected]=states[mask]
            continue
        f=g if corrected&2 else full
        f=f if corrected&4 else f[keep]
        states[corrected]=draw(f,k,T if corrected&1 else U,ix)
    raw=torch.stack(list(states.values()),-2)
    # Check that the teacher's corrupted starting image is the one the network actually saw.
    alpha=packet(pack,"opacity")
    depth=packet(pack,"ed")
    gap=(raw[...,0,4].half().float()-alpha.float()).abs()
    z_gap=(raw[...,0,3].half().float()-depth.float()).abs()
    assert gap.max()<=.001 and z_gap.max()<=.01,(gap.max(),z_gap.max())
    cost=mismatch(raw)
    assert torch.isfinite(cost).all()and (cost[...,7]==0.).all()
    effects,terms=decompose(cost)
    error=(effects.sum(-1)-cost[...,0]).abs().max()
    assert error<3.e-6
    if v=="real":
        assert not effects.any()
    if v=="motion":
        assert not effects[...,1:].any()
    truth=label(cost)
    offsets=(-delta[keep][old_id]/.02)*matched[...,None]
    impact=(terms[...,3:].abs().sum(-1)>.35)
    earlier=packet(supervision,"cause")
    same=(truth>0)&(earlier>0)
    wanted=split(dict(cost=cost,effect=effects,displacement=offsets,restore=truth))
    target=DEST/s/v
    target.mkdir(parents=True,exist_ok=True)
    identity=old.dump(target/"target.pt",wanted)
    record=dict(scene=s,variant=v,source=record["observed"],field=record["source"],target=identity,
        tokens=ix.numel(),previous=len(g),retained=len(h),moved=int((delta.abs().sum(-1)>0).sum()),
        changed=int((offsets.abs().sum(-1)>0).sum()),interactive=int(impact.sum()),
        negative=int((effects.min(-1).values<-.10).sum()),delta_max=float(error),
        alpha_max=float(gap.max()),depth_max=float(z_gap.max()),ambiguous=int((truth<0).sum()),
        both=int(same.sum()),conflict=int(((truth!=earlier)&same).sum()),
        **{"role"+str(j):int((truth==j).sum())for j in range(4)})
    atomic(target/"seal.json",record)
    print(s,v,record["conflict"],record["both"],record["changed"],record["interactive"],float(error))


@lru_cache(maxsize=72)
def labels(s,v):
    if (s,v)not in NAMES:
        raise ValueError("no external supervision")
    p=DEST/s/v
    meta=json.loads((p/"seal.json").read_text())
    assert sha(p/"target.pt")==meta["target"] and meta["source"]==json.loads(
               (old.DEST/s/v/"seal.json").read_text())["observed"]
    item=torch.load(p/"target.pt",weights_only=True,map_location="cpu",mmap=True)
    assert set(item)=={"restore","cost","effect","displacement"}
    return item


def target(s,v,i):
    return {k:(x[i].to(device="cuda",non_blocking=True).float()if x.dtype==torch.float16 else
                 x[i].to(device="cuda",non_blocking=True))for k,x in labels(s,v).items()}


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if len(sys.argv)>1:
        setup()
        torch.cuda.set_per_process_memory_fraction(.10)
        for s,v in NAMES[int(sys.argv[1])::6]:
            generate(s,v)
    else:
        verify_group(ROOT,"windows_train",6)
        tasks={str(i):(set(),"v7_factorial",[str(i)],[f"object_study/interventions/{s}/{v}/seal.json"
                for s,v in NAMES[i::6]])for i in range(6)}
        run("interventions",tasks,3)
        emit.save("interventions",[json.loads((DEST/s/v/"seal.json").read_text())for s,v in NAMES])
