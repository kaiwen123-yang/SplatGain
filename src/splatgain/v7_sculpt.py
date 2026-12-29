"""Shape and peak from shared log-absorption requests in physical Gaussian coordinates."""
import ctypes
import fcntl
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
import torch
from torch.nn import functional as F
from .v7_observe import render
from .v7_replenish import camera
from .v7_stencil import axes,footprint


@lru_cache(maxsize=1)
def library():
    source=Path(__file__).with_suffix(".cu")
    h=hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    path=Path(os.environ["SG_RUN"])/"tmp"/f"sculpt-{arch}-{h}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".part")
            subprocess.run(["nvcc","-O3","-arch=sm_"+arch,"-shared","-Xcompiler=-fPIC",
                           str(source),"-o",str(tmp)],check=True)
            tmp.replace(path)
    fn=ctypes.CDLL(str(path)).sculpt
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*10
    fn.restype=ctypes.c_int
    return fn


def update(meta,g,V,K,planes,out):
    b,h,w,c=planes.shape
    tile=meta["tile_size"]
    n=len(g)
    assert c==3 and 0<tile<=32 and b*n*9<2**31 and n*38<2**31 and b*h*w*3<2**31
    assert out.shape==(n,38)and out.is_contiguous()
    args=[meta[k].contiguous()for k in ("isect_offsets","flatten_ids","means2d","conics","depths","opacities")]
    assert args[0].numel()==b*((w+tile-1)//tile)*((h+tile-1)//tile)
    assert args[2].shape==(b,n,2)and args[3].shape==(b,n,3)and args[4].shape==args[5].shape==(b,n)
    jac=footprint(g,V,K,args[3])
    assert jac.shape==(b,n,3,3)
    args.extend([jac,planes.contiguous(),out])
    for i,t in enumerate(args):
        assert t.is_cuda and t.is_contiguous()and t.device==g.device
        assert t.dtype==(torch.int if i<2 else torch.float32)
    rc=library()(b,h,w,n,tile,args[1].numel(),*(t.data_ptr()for t in args),torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError("log profile accumulation failed "+str(rc))


def requests(obs,depth,posterior=None,mode="strict",anchor=.075):
    p=obs.float()
    near,far=p[...,0],p[...,1]
    known=p[...,9]>.5
    ratio=p[...,10]
    strict=known&(ratio>.72)&(p[...,4]<.032)&(p[...,2]>=2)&(p[...,3]>=3)
    face=known&(ratio<.19)
    gap=strict
    if mode=="permissive":
        gap=known&(ratio>.58)
    elif mode=="shuffle":
        gap=torch.zeros_like(strict)
        for i in range(len(gap)):
            mask=known[i]
            gap[i][mask]=strict[i][mask].roll(71)
    elif mode=="observed":
        if posterior is None or posterior.shape!=depth.shape:
            raise ValueError("a writer-side posterior is required")
        use=posterior>=0.
        gap=torch.where(use,known&(posterior>.45)&(ratio>.42),strict)
        face=torch.where(use,known&(posterior<.10)&(ratio<.38),face)
    elif mode!="strict":
        raise ValueError(mode)
    face=face&~gap
    focus=F.max_pool2d(gap.float()[:,None],11,1,5)[:,0]>.5
    fixed=(depth>=.3)&(depth<=8.)&~(gap|face)&focus
    cut=torch.where(gap|face,near+.55*(far-near),depth+.07)
    target=gap.float()*.045+face.float()*2.8
    weight=gap*ratio+.18*face*(1.-ratio)+anchor*fixed.float()
    return torch.stack([cut,target,weight],-1)


def collect(g,k,T,measure,batch=3):
    K,V=camera(k,T,g)
    out=g.new_zeros(len(g),38)
    for i in range(0,len(V),batch):
        sl=slice(i,i+batch)
        _,_,meta=render(g,V[sl],K,*measure.shape[1:3])
        update(meta,g,V[sl],K,measure[sl],out)
    assert torch.isfinite(out).all()
    return out


BLOCKS={"peak":(0,),"centre":(1,2,3),"shape":(4,5,6),"joint":tuple(range(7)),
        "geometry":tuple(range(1,7)),"centred":(0,4,5,6)}


def estimate(stats,mode="joint",ridge=.12):
    if stats.ndim!=2 or stats.size(1)!=38 or ridge<=0.:
        raise ValueError("expected 38 statistics per Gaussian and positive regularization")
    if mode not in BLOCKS:
        raise ValueError(mode)
    choice=list(BLOCKS[mode])
    selected=(stats[:,35]>.015).nonzero().flatten()
    delta=stats.new_zeros(len(stats),7)
    if not len(selected):
        return delta
    subset=stats[selected]
    a,b=torch.tril_indices(7,7,device=stats.device)
    H=stats.new_zeros(len(subset),7,7)
    H[:,a,b]=subset[:,:28]
    H[:,b,a]=subset[:,:28]
    penalty=stats.new_tensor([.40,1.,1.,1.,1.4,1.4,1.4])
    precision=ridge*(subset[:,0:1]+.5)*penalty
    H.diagonal(dim1=-2,dim2=-1).add_(precision)
    reduced=H[:,choice][:,:,choice]
    rhs=subset[:,28:35][:,choice]
    result,info=torch.linalg.solve_ex(reduced,rhs[...,None])
    if (info!=0).any()or not result.isfinite().all():
        raise ValueError("invalid optical update")
    delta[selected[:,None],choice]=result.squeeze(-1)
    return delta


def apply(g,raw,amount=1.,*,reverse=False,shuffle=False):
    if raw.shape!=(len(g),7)or not 0.<=amount<=2.:
        raise ValueError("invalid field step")
    d=raw.clone()
    if shuffle:
        hit=(d.abs().sum(-1)>0.).nonzero().flatten()
        d[hit]=raw[hit.roll(191)]
    # Scale all components of a step together so a linear prediction remains meaningful.
    limits=g.new_tensor([2.25,.72,.72,.72,.72,.72,.72])
    d*=amount/(d.abs()/limits).amax(-1,keepdim=True).clamp_min(1.)
    offset=(axes(g)@d[:,1:4,None]).squeeze(-1)
    result=g.clone()
    result[:,:3]+= -offset if reverse else offset
    result[:,7:10]*=d[:,4:7].exp()
    result[:,10]=(g[:,10]*d[:,0].exp()).clamp_max(1.)
    return result
