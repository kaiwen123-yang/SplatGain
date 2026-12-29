"""Spatially coherent allocation of optical thickness. All evidence is from the writer."""
from pathlib import Path
from functools import lru_cache
import torch
from torch.nn import functional as F
import ctypes
import fcntl
import hashlib
import subprocess
import os
from .v7_observe import render
from .v7_replenish import camera
from .v7_riskblend import scale_peak


@lru_cache(maxsize=1)
def library():
    src=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    path=Path(os.environ["SG_RUN"])/"tmp"/f"contour-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".part")
            subprocess.run(["nvcc","-O3","-arch=sm_"+arch,"-shared","-Xcompiler=-fPIC",
                           str(src),"-o",str(tmp)],check=True)
            tmp.replace(path)
    f=ctypes.CDLL(str(path)).contour
    f.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9
    f.restype=ctypes.c_int
    return f


def track(meta,planes):
    b,h,w,c=planes.shape
    tile=meta["tile_size"]
    n=meta["means2d"].size(1)
    assert c==7 and 0<tile<=32 and n<2**24 and b*n*6<2**31
    out=planes.new_zeros((b,n,6))
    args=[meta[k].contiguous()for k in ("isect_offsets","flatten_ids","means2d","conics","depths","opacities")]
    assert args[0].numel()==b*((w+tile-1)//tile)*((h+tile-1)//tile)
    assert args[2].shape==(b,n,2)and args[3].shape==(b,n,3)and args[4].shape==args[5].shape==(b,n)
    args.extend([planes.contiguous(),out])
    for i,a in enumerate(args):
        assert a.device==planes.device and a.is_cuda and a.is_contiguous()
        assert a.dtype==(torch.int32 if i<2 else torch.float32)
    status=library()(b,h,w,n,tile,args[1].numel(),*(a.data_ptr()for a in args),torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError("optical coverage lookup failed "+str(status))
    return out


def masks(obs,learned):
    p=obs.float()
    f,r=p[...,0],p[...,1]
    known=p[...,9]>.5
    strict=known&(p[...,10]>.72)&(p[...,4]<.032)&(p[...,2]>=2)&(p[...,3]>=3)
    near=known&(p[...,10]<.19)
    cut=f+.55*(r-f)
    primary=cut*strict
    confidence=known&(p[...,10]>.58)&(learned>.27)
    def wider(x,k):
        return F.max_pool2d(x[:,None],2*k+1,1,k)[:,0]
    inside=primary
    around=wider(primary,3)
    broad=wider(primary,7)
    learned_gate=wider(cut*confidence,3)
    trusted=cut*(strict&((learned<0.)|(learned>.14)))
    values=torch.stack([inside,around,broad,cut*near,learned_gate,trusted],-1)
    return torch.cat([values,values.amax(-1,keepdim=True)],-1)


def importance(g,k,T,ev,posterior):
    assert len(g)%2==0
    K,V=camera(k,T,g)
    n=len(g)//2
    mass=g.new_zeros((n,6))
    count=torch.zeros_like(mass)
    for j in range(0,len(T),4):
        sl=slice(j,j+4)
        support=masks(ev[sl],posterior[sl])
        _,_,meta=render(g,V[sl],K,*ev.shape[1:3])
        weights=track(meta,support)
        x=weights[:,:n]+weights[:,n:]
        mass+=x.sum(0)
        count+=(x>.02).sum(0)
    assert mass.isfinite().all()
    return mass,count


def policies(t,n):
    x,a,b,solid,learned,guarded=t.unbind(1)
    active=(x>.001).float()
    trusted=((x>.015)&(n[:,0]>=2)).float()
    local=(a>.01).float()
    broad=(b>.01).float()
    # Only a test of spatial dependence. Preserve the mass histogram exactly.
    offsets=local.roll(613)
    return dict(half=local*0.,open=active,local=local,broad=broad,twice=trusted,
                exclusive=((x>.01)&(x>.30*solid)).float(),
                graded=(a/(a+.15)).clamp(0.,1.),learned=(learned>.01).float(),
                checked=(guarded>.01).float(),shuffled=offsets)


def assign(g,w,mode):
    assert len(g)==2*len(w)
    # w=0 splits optical thickness equally, w=1 chooses the strictly fitted pair member.
    mix=.5+.5*w
    fractions=torch.cat([1.-mix,mix])
    q=g.clone()
    alpha=q[:,10].clone()
    value=scale_peak(alpha,fractions,"linear"if mode=="linear"else "thick")
    q[:,10]=value
    if mode=="area":
        # First-order projected mass neglects the antialiasing floor and occlusion.
        scale=(fractions*alpha/value.clamp_min(1.e-7)).sqrt().clamp(.22,1.)
        q[:,7:10]*=torch.where(value>0.,scale,torch.ones_like(scale))[:,None]
    elif mode not in ("linear","thick"):
        raise ValueError(mode)
    return q
