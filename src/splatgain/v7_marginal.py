"""Visibility-preserving single-Gaussian counterfactuals, sampled solely from the write stream."""
import os
import ctypes
import fcntl
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import numpy as np
import torch
from .v7_observe import render


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    file=Path(os.environ["SG_RUN"])/"tmp"/f"marginal-{arch}-{key}.so"
    with file.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.exists():
            out=file.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,
                            str(src),"-o",str(out)],check=True)
            out.replace(file)
    func=ctypes.CDLL(str(file)).marginal
    func.argtypes=[ctypes.c_int]*8+[ctypes.c_void_p]*11+[ctypes.c_int,ctypes.c_void_p]
    func.restype=ctypes.c_int
    return func


def invoke(field,trial,n,owner,z,rgb,metadata,info,frame,rate):
    keys=("isect_offsets","flatten_ids","means2d","conics","depths")
    args=[metadata[k].contiguous()for k in keys]+[field,trial,owner,z,rgb,info]
    B,H,W=z.shape
    assert rgb.shape==(B,H,W,3)
    tile=metadata["tile_size"]
    assert args[0].numel()==B*((H+tile-1)//tile)*((W+tile-1)//tile)
    assert args[4].numel()==len(field)*B and args[2].numel()==2*B*len(field)
    assert n<=len(field) and field.shape==(len(field),14) and info.shape==(len(field),18)
    assert trial.shape==owner.shape==(len(field),) and rate>=1 and field.is_cuda
    for i,t in enumerate(args):
        wanted=torch.int32 if i in (0,1,7)else torch.uint8 if i==9 else torch.float32
        assert t.dtype==wanted and t.device==field.device and t.is_contiguous()
    code=extension()(B,W,H,tile,args[1].numel(),len(field),n,frame,*(v.data_ptr()for v in args),rate,
                     torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("marginal CUDA error "+str(code))


def make(b,trial):
    n=len(b["g"])
    new=trial[n:]
    # Compare on quantized opacities, including an explicit opt-out for nominal changes.
    keep=new[:,10]*255.>.5
    field=torch.cat([b["g"],new[keep]],0).contiguous()
    alpha=torch.cat([trial[:n,10],new[keep,10]]).mul(255.).round().clamp(0,255).div(255.)
    count=b["legal"].size(1)
    assert len(new)==count*len(b["legal"])
    owner=torch.arange(len(new),device=trial.device,dtype=torch.int32)//count
    owners=torch.cat([owner.new_full((n,),-1),owner[keep]])
    return field,alpha,owners


@torch.inference_mode()
def accumulate(field,alpha,owners,n,c,z,k,T,rate=1,prepared=None,batch=4):
    info=field.new_zeros(len(field),18)
    K=field.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    V=torch.linalg.inv(field.new_tensor(T))
    h,w=z.shape[1:]
    field=field.contiguous()
    for i in range(0,len(T),batch):
        sl=slice(i,i+batch)
        if prepared is None:
            depth=field.new_tensor(z[sl].astype("f")/5000.)
            rgb=torch.as_tensor(np.ascontiguousarray(c[sl]),device=field.device)
        else:
            depth=prepared[0][sl]
            rgb=prepared[1][sl]
        _,_,meta=render(field,V[sl],K,h,w)
        invoke(field,alpha,n,owners,depth,rgb,meta,info,i,rate)
    assert torch.isfinite(info).all() and (info>=0).all()
    return info*rate


def score(stats):
    hit,drop,fill,hole,better,worse,fix,breaks,found,lost,less,more,bright,fade=stats[:,:14].unbind(-1)
    gain=hit+.8*fill+1.7*better+.2*fix+.5*found+.10*less+.12*bright
    harm=drop+2.5*hole+1.7*worse+.3*breaks+lost+.15*more+.12*fade
    return gain,harm


def submit(field,alpha,n,stats,policy):
    delta=alpha-torch.cat([field[:n,10],torch.zeros_like(alpha[n:])])
    gain,harm=score(stats)
    supported,breach,impact,uncovered=stats[:,14:].unbind(1)
    ratio=gain/(gain+harm+.001)
    old=torch.arange(len(field),device=field.device)<n
    allowed=torch.where(old,breach>1.1*supported,supported>2*breach)
    strong=torch.where(old,breach>2.5*supported,supported>4*breach)
    can_fill=(~old)&(uncovered>.08)&(supported>breach)&(stats[:,8]>0)
    stable=(stats[:,9]==0)&(stats[:,3]<.03)
    if policy=="raw":
        a=torch.ones_like(gain)
    elif policy=="vote":
        a=allowed.float()
    elif policy=="value":
        a=(ratio>.55).float()
    elif policy=="care":
        a=(strong&stable&(ratio>.68)&(impact>.2)).float()
    elif policy=="holes":
        a=can_fill.float()
    elif policy=="cap":
        a=((allowed&stable&(ratio>.56))|can_fill).float()
    elif policy=="balance":
        a=(((ratio-.48)*2.4).clamp(0.,1.)*allowed*stable)
        a=torch.where(can_fill,a.new_ones(()),a)
    elif policy=="old":
        a=((old&allowed&stable&(ratio>.56))|can_fill).float()
    elif policy=="protect":
        a=((strong&stable&(ratio>.77)&(impact>.15))|can_fill).float()
    elif policy=="color":
        a=((allowed&stable&(ratio>.57)&(stats[:,12]>stats[:,13]))|can_fill).float()
    else:
        raise ValueError(policy)
    p=field.clone()
    p[:n,10]+=delta[:n]*a[:n]
    p[n:,10]=alpha[n:]*a[n:]
    p[:,10].clamp_(0,1)
    return torch.cat([p[:n],p[n:][p[n:,10]*255>.5]])
