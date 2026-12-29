"""Cross-camera budget for the surface that becomes visible after opening a contour."""
import ctypes
import os
import hashlib
import fcntl
import subprocess
from pathlib import Path
from functools import lru_cache
import torch
from torch.nn import functional as F
from .v7_observe import render
from .v7_replenish import camera
from .v7_bounds import separate,bounds

POLICIES=("tight","adaptive","wide","zero")


@lru_cache(maxsize=1)
def module():
    source=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    path=Path(os.environ["SG_RUN"])/"tmp"/f"gap-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".part")
            subprocess.run(["nvcc","-O3","-arch=sm_"+arch,"-shared","-Xcompiler=-fPIC",str(source),"-o",str(tmp)],check=True)
            tmp.replace(path)
    fn=ctypes.CDLL(str(path)).gap_cap
    fn.argtypes=[ctypes.c_int]*7+[ctypes.c_void_p]*10
    fn.restype=ctypes.c_int
    return fn


def append(meta,old,peak,requests,result,counters):
    b,h,w,c=requests.shape
    tile=meta["tile_size"]
    n=len(peak)
    assert c==5 and 0<tile<=32 and 0<old<=n and b*n*3<2**31 and n*4<2**31 and b*h*w*5<2**31
    assert result.shape==(4,n)and counters.shape==(4,)and peak.shape==(n,)
    args=[meta[k].contiguous()for k in ("isect_offsets","flatten_ids","means2d","conics","depths")]
    assert args[0].numel()==b*((w+tile-1)//tile)*((h+tile-1)//tile)
    assert args[2].shape==(b,n,2)and args[3].shape==(b,n,3)and args[4].shape==(b,n)
    args.extend([peak,requests.contiguous(),result,counters])
    for i,q in enumerate(args):
        assert q.is_cuda and q.device==peak.device and q.is_contiguous()
        assert q.dtype==(torch.int if i in (0,1,7,8)else torch.uint8 if i==5 else torch.float32)
    status=module()(b,h,w,n,old,tile,args[1].numel(),*(q.data_ptr()for q in args),torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError("gap limit failed "+str(status))


def request(meta,ev):
    p=ev.float()
    near,far=p[...,0],p[...,1]
    gap=(p[...,9]>.5)&(p[...,10]>.72)&(p[...,4]<.032)&(p[...,2]>=2)&(p[...,3]>=3)
    cut=(near+.55*(far-near))*gap
    tau,u,mass,v=separate(meta,cut)
    lo,hi,possible=bounds(u,mass,v,far,.065,coverage=.57)
    # The bounds assume fixed conditional means. Only the additional optical depth is certified.
    headroom=(hi-tau).clamp(0.,.135)
    cap=torch.where(possible&((v-far).abs()<.07),headroom*.7,tau*0.+.022)
    # Expanding the spatial scope is a distinct intervention. Outside the original
    # gaps, only full coverage over the enlarged neighborhood is tested.
    broaden=F.max_pool2d(cut[:,None],5,1,2)[:,0]
    plane=torch.where(gap,cut,broaden)
    inactive=near*0.-1.
    fixed=lambda v:torch.where(gap,near*0.+v,inactive)
    return torch.stack([plane,fixed(.045),fixed(cap),torch.where(plane>0.,.045,inactive),fixed(0.)],-1)


def cap(g,n,k,T,ev,batch=3):
    K,V=camera(k,T,g)
    peak=(g[:,10]*255.).round().byte().contiguous()
    limits=peak.int()[None].repeat(4,1)
    counts=limits.new_zeros(4)
    h,w=ev.shape[1:3]
    for i in range(0,len(V),batch):
        sl=slice(i,i+batch)
        _,_,original=render(g[:n],V[sl],K,h,w)
        data=request(original,ev[sl])
        _,_,meta=render(g,V[sl],K,h,w)
        append(meta,n,peak,data,limits,counts)
    assert ((limits>=0)&(limits<=peak[None])).all()and (limits[:,:n]==peak[:n]).all()
    assert (limits[2]<=limits[0]).all()and (limits[3]<=limits[0]).all()
    return dict(zip(POLICIES,limits.byte().cpu().numpy(),strict=True)),dict(zip(POLICIES,counts.tolist(),strict=True))
