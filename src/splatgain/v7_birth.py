"""Per-splat coordinate descent and depth-moment protection on genuine camera witnesses."""
import os
import ctypes
import hashlib
import fcntl
from pathlib import Path
from functools import lru_cache
import subprocess
import torch
from .v7_observe import render
from .v7_replenish import camera


@lru_cache(None)
def extension():
    src=Path(__file__).with_name("v7_refine_birth.cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()+src.with_name("v7_barrier.cu").read_bytes()).hexdigest()[:20]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"birth-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            temp=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(temp)],check=True)
            temp.replace(path)
    fn=ctypes.CDLL(str(path)).refine_birth
    fn.argtypes=[ctypes.c_int]*8+[ctypes.c_void_p]*15
    fn.restype=ctypes.c_int
    return fn


def accumulate(meta,field,alpha,owner,rgb,d,foreground,back,gate,start,info):
    b,h,w=d.shape
    n=len(field);previous=n-len(owner)
    args=[meta[k].contiguous()for k in ("isect_offsets","flatten_ids","means2d","conics","depths")]
    args.extend([field,alpha,owner,rgb,d,foreground.contiguous(),back.contiguous(),gate.contiguous(),info])
    tile=meta["tile_size"]
    assert args[0].numel()==b*((w+tile-1)//tile)*((h+tile-1)//tile)
    assert args[2].shape==(b,n,2)and args[3].shape==(b,n,3)and args[4].shape==(b,n)
    assert alpha.shape==(n,)and field.shape==(n,14)and rgb.shape==(b,h,w,3)
    assert foreground.shape==back.shape==gate.shape==(b,h,w)and info.shape==(len(owner),12)and owner.ndim==1
    for i,t in enumerate(args):
        typ=torch.int32 if i in (0,1,7)else torch.uint8 if i==8 else torch.float32
        assert t.is_cuda and t.device==d.device and t.is_contiguous()and t.dtype==typ
    code=extension()(b,h,w,n,previous,tile,args[1].numel(),start,*(t.data_ptr()for t in args),
                     torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("birth derivative CUDA error "+str(code))


def step(alpha,info,*,geometry=.20,guard=.035,prior=.001,trust=.15,rate=.75):
    c,h,m,q,z,g,agree,block,unsafe,opposition,fill,bad=info.unbind(1)
    ridge=prior*(.02+q)
    preserve=guard*unsafe+trust*.01*block
    target=(.4*agree+.30*fill)/(m+.03)
    value=(c+geometry*z+ridge*(target-alpha)-preserve*alpha)/(h+geometry*g+ridge+preserve+1.e-6)
    update=alpha+rate*value.clamp(-.8,.8)
    return torch.where(m>.02,update.clamp(0.,.93),0.)


@torch.no_grad()
def fit(base,add,owner,k,T,rgb,depth,obs,policy,steps,*,gate=None,seed=0.):
    if len(add)==0:
        for j in steps:
            yield j,base
        return
    n=len(base)
    field=torch.cat([base,add]).contiguous()
    field[n:,10]=.95
    K,V=camera(k,T,base)
    mask=(obs[...,9]*obs[...,10])if gate is None else gate
    strength=field[:,10].clone()
    strength[n:]=seed
    active=owner.int().contiguous()
    for j in range(max(steps)):
        data=field.new_zeros(len(add),12)
        for i in range(0,len(depth),6):
            sl=slice(i,i+6)
            _,_,meta=render(field,V[sl],K,*depth.shape[1:])
            accumulate(meta,field,strength,active,rgb[sl],depth[sl],obs[sl,...,0],obs[sl,...,1],
                       mask[sl],i,data)
        assert torch.isfinite(data).all()
        revised=step(strength[n:],data,**policy)
        strength[n:]=revised
        if j+1 in steps:
            keep=revised>.5/255.
            saved=add[keep].clone()
            saved[:,10]=revised[keep]
            yield j+1,torch.cat([base,saved])
