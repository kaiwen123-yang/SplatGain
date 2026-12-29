"""Build the per-axis quartic once, then test several physical replacements."""
import os
import ctypes
from pathlib import Path
import subprocess
from functools import lru_cache
import fcntl
import hashlib
import torch
from .v7_stencil import GRID,choose,alter,footprint
from .v7_observe import render
from .v7_write import unpack_record,permissions
from .v7_bounds import bounds,separate
from .v7_replenish import camera


@lru_cache(maxsize=1)
def extension():
    src=Path(__file__).with_name("v7_stencil.cu")
    h=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    p=Path(os.environ["SG_RUN"])/"tmp"/f"stencil-{arch}-{h}.so"
    with p.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not p.exists():
            part=p.with_suffix(".part")
            subprocess.run(["nvcc","-O3","-shared","-arch=sm_"+arch,"-Xcompiler=-fPIC",str(src),"-o",str(part)],check=True)
            part.replace(p)
    fn=ctypes.CDLL(str(p)).stencil
    fn.argtypes=[ctypes.c_int]*7+[ctypes.c_void_p]*15+[ctypes.c_float]*3+[ctypes.c_void_p]
    fn.restype=ctypes.c_int
    return fn


def add(meta,features,level,fraction,votes,depth,total,out,*,penalty=.12,guard=.7,boost=1.5):
    b,h,w=depth.shape
    n=len(out)
    tmp=out.new_zeros(b,n,3,8)
    names=("isect_offsets","flatten_ids","means2d","conics","depths","opacities")
    items=[meta[k].contiguous()for k in names]+[x.contiguous()for x in (features,level,fraction,votes,depth,total)]
    items.extend([out.new_tensor(GRID),tmp,out])
    assert b*n*24<2**31 and b*h*w<2**31 and n*3*len(GRID)*5<2**31
    tile=meta["tile_size"]
    assert 0<tile<=32 and items[0].numel()==b*((w+tile-1)//tile)*((h+tile-1)//tile)
    for j,t in enumerate(items):
        assert t.is_contiguous()and t.is_cuda and t.device==out.device
        assert t.dtype==(torch.int if j<2 else torch.float32)
    assert items[2].shape==(b,n,2)and items[3].shape==(b,n,3)and items[4].shape==items[5].shape==(b,n)
    assert features.shape==(b,n,3,3)and all(t.shape==depth.shape for t in items[7:12])
    assert out.shape==(n,3,len(GRID),5)
    status=extension()(b,h,w,n,tile,items[1].numel(),len(GRID),*(q.data_ptr()for q in items),penalty,
                       guard,boost,torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError("rank-one profile update failed "+str(status))
    return tmp


@torch.inference_mode()
def accumulate(g,ev,record,k,T,d,*,analytic=False,batch=4,tol=.075,condition=None,**opts):
    obs,hints=ev
    if condition is None:
        y=unpack_record(record)
        condition=permissions(y,record["px"].long(),obs,hints,variant="analytic"if analytic else "live")
    K,V=camera(k,T,g)
    n=len(g)
    out=g.new_zeros(n,3,len(GRID),5)
    evidence=[]
    for i in range(0,len(T),batch):
        sl=slice(i,i+batch)
        level,opened,wall,confidence=[t[sl]for t in condition]
        _,alpha,meta=render(g,V[sl],K,*d.shape[-2:])
        tau,F,B,R=separate(meta,level)
        near,far=obs[sl,...,0],obs[sl,...,1]
        lo,hi,feasible=bounds(F,B,R,far,tol,coverage=.55)
        allow=opened&feasible&((R-far).abs()<tol)&((F-near).abs()<.09)
        act=allow&(tau>hi)
        fraction=(hi/tau.clamp_min(.0001)).clamp(0.,1.)
        w=act*confidence-wall.float()
        projection=footprint(g,V[sl],K,meta["conics"])
        add(meta,projection,level,fraction,w,d[sl],alpha[...,0],out,**opts)
        evidence.append(torch.stack([opened.sum(),allow.sum(),act.sum(),wall.sum()]))
    assert out.isfinite().all()
    return out,torch.stack(evidence).sum(0)


def revise(g,coefs,mode="forward",*,ridge=.035,mask=None):
    axis,level,bias,score=choose(coefs,ridge=ridge,centered=mode=="centered")
    if mode=="reverse":
        bias=-bias
    elif mode=="transverse":
        axis=(axis+1)%3
    elif mode=="permute":
        active=(level>0).nonzero().flatten()
        changed=active.roll(211)
        axis[active]=axis[changed]
        level[active]=level[changed]
        bias[active]=bias[changed]
    elif mode=="weak":
        level=level*.25
    elif mode=="zero":
        bias=bias*0.
    elif mode not in ("forward","centered"):
        raise ValueError(mode)
    if mask is not None:
        level=level*mask
    result=alter(g,axis,level,bias)
    return result,(level>0).sum(),((level>0)&(bias!=0.)).sum()
