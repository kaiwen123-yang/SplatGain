"""A closed-form attenuation and footprint update given foreground transmittance bounds."""
import os
import ctypes
from pathlib import Path
import fcntl
import hashlib
import subprocess
from functools import lru_cache
import torch
from .v7_bounds import separate,bounds
from .v7_interval import select
from .v7_observe import render


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"project-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            part=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(part)],check=True)
            part.replace(path)
    fn=ctypes.CDLL(str(path)).moments
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*12
    fn.restype=ctypes.c_int
    return fn


def moments(meta,cut,ratio,w,depth,out):
    names=("isect_offsets","flatten_ids","means2d","conics","depths","opacities")
    values=[meta[k].contiguous()for k in names]+[q.contiguous()for q in (cut,ratio,w,depth)]
    B,H,W=cut.shape
    N=len(out)
    tile=meta["tile_size"]
    assert out.is_contiguous()and out.is_cuda and out.dtype==torch.float32 and out.shape==(N,11)
    assert all(q.device==out.device and q.dtype==(torch.int32 if i<2 else torch.float32)for i,q in enumerate(values))
    assert all(q.shape==(B,H,W)for q in values[6:])and 0<tile<=32
    assert values[4].shape==values[5].shape==(B,N)
    assert values[0].numel()==B*((W+tile-1)//tile)*((H+tile-1)//tile)
    assert values[2].shape==(B,N,2)and values[3].shape==(B,N,3)
    status=extension()(B,H,W,N,tile,values[1].numel(),*(q.data_ptr()for q in values),out.data_ptr(),
                       torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError("attenuation moments CUDA error "+str(status))


def box(A,C,D,r,s,maximum=7.,shrink=7.):
    """Minimize A a² + 2C a k + D k² - 2 r a - 2 s k over a bounded rectangle."""
    det=(A*D-C.square()).clamp_min(1.e-12)
    a0=(D*r-C*s)/det
    b0=(A*s-C*r)/det
    zero=torch.zeros_like(a0)
    left=zero+maximum
    top=zero+shrink
    a=torch.stack([a0,zero,left,r/A,(r-C*top)/A],0).clamp(0.,maximum)
    b=torch.stack([b0,s/D,(s-C*left)/D,zero,top],0).clamp(0.,shrink)
    cost=A*a.square()+2*C*a*b+D*b.square()-2*(r*a+s*b)
    i=cost.argmin(0,keepdim=True)
    return a.gather(0,i)[0],b.gather(0,i)[0]


def apply(g,stats,*,penalty=.1,keep=.5,amplitude=7.,scale=7.,gain=1.,ridge=.05):
    h=stats[:,:3]+keep*stats[:,5:8]+penalty*stats[:,8:11]
    A,C,D=h.unbind(-1)
    r,s=stats[:,3:5].unbind(-1)
    a,k=box(A+ridge,C,D+ridge,r*gain,s*gain,maximum=amplitude,shrink=scale)
    out=g.clone()
    out[:,10]*=(-a).exp()
    out[:,7:10]*=(1.+k[:,None]).rsqrt()
    return out


def accumulate(g,K,V,d,obs,evidence,mode="cross",tol=.075,coverage=.55):
    total=g.new_zeros(len(g),11)
    amounts=[]
    # Keep the temporary label planes bounded independently of sequence length.
    for i in range(0,len(d),5):
        sl=slice(i,i+5)
        level,passed,protected,weight=select(obs[sl],evidence[sl],mode)
        pixel=d[sl]
        _,_,meta=render(g,V[sl],K,*pixel.shape[-2:])
        tau,F,B,R=separate(meta,level)
        front,far=obs[sl,...,0],obs[sl,...,1]
        lo,hi,feasible=bounds(F,B,R,far,tol,coverage=coverage)
        active=passed&feasible&((R-far).abs()<tol)&((F-front).abs()<.09)
        need=active&(tau>hi)
        ratio=(hi/tau.clamp_min(.0001)).clamp(0.,1.)
        votes=weight*(need.float()-protected.float())
        moments(meta,level,ratio,votes,pixel,total)
        amounts.append(torch.stack([passed.sum(),active.sum(),need.sum(),protected.sum()]))
    return total,torch.stack(amounts).sum(0)
