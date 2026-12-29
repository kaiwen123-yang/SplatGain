"""Accumulate a write-ray visibility budget, then edit physical Gaussian axes."""
import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from functools import lru_cache
import torch


@lru_cache(None)
def extension():
    import fcntl
    src=Path(__file__).with_name("v6_rays.cu")
    sm="".join(map(str,torch.cuda.get_device_capability()))
    name=hashlib.sha256(src.read_bytes()).hexdigest()[:24]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"ray-{name}-{sm}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            out=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+sm,
                            str(src),"-o",str(out)],check=True)
            out.replace(path)
    fn=ctypes.CDLL(str(path)).credit
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*10
    fn.restype=ctypes.c_int
    return fn


def accumulate(g,meta,view,K,d,sums):
    h,w=d.shape
    tile=meta["tile_size"]
    co=meta["conics"].reshape(-1,3)
    z=meta["depths"].reshape(-1)
    uv=meta["means2d"].reshape(-1,2)
    offsets=meta["isect_offsets"].reshape(-1)
    ids=meta["flatten_ids"].reshape(-1)
    assert offsets.numel()==((w+tile-1)//tile)*((h+tile-1)//tile)
    assert len(z)==len(co)==len(uv)==len(g) and g.shape==(len(g),14)
    assert sums.shape==(len(g),10) and tile<=32 and meta["width"]==w and meta["height"]==h
    cam=torch.cat([view[:3,:3].flatten(),K.diag()[:2],K[:2,2]])
    args=(offsets,ids,g,uv,co,z,d,cam,sums)
    assert all(t.is_contiguous()and t.device==g.device and t.dtype==(torch.int32 if i<2 else torch.float32)
               for i,t in enumerate(args))and g.is_cuda
    code=extension()(h,w,tile,len(ids),*(t.data_ptr()for t in args),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("ray accumulation CUDA error "+str(code))


@torch.inference_mode()
def evidence(g,z,k,T):
    import gsplat
    import numpy as np
    # This path is used during deployment. Do not import the evaluation stack.
    cloud=tuple(g[:,j].contiguous() for j in
                (slice(0,3),slice(3,7),slice(7,10),10,slice(11,14)))
    g=g.contiguous()
    sums=g.new_zeros(len(g),10)
    h,w=z.shape[-2:]
    fx,fy,cx,cy=k
    K=g.new_tensor([[fx,0.,cx+.5],[0.,fy,cy+.5],[0.,0.,1.]])
    views=g.new_tensor(np.linalg.inv(T))
    for start in range(0,len(z),16):
        block=z[start:start+16] if torch.is_tensor(z) else g.new_tensor(z[start:start+16].astype("f")/5000.)
        for i,d in enumerate(block):
            view=views[start+i]
            _,_,meta=gsplat.rasterization(*cloud[:5],view[None],K[None],w,h,
                        packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
            accumulate(g,meta,view,K,d,sums)
    assert torch.isfinite(sums).all() and (sums>=0).all()
    return sums


def pressure(stats):
    # Cols 0/1: supported/contradicted alpha. Col 2: contradiction with backing.
    # Cols 3:6 / 6:9: mass variation under unit log-scale change.
    good,bad,covered=stats[:,:3].unbind(1)
    local=stats[:,6:9]/(stats[:,3:6]+stats[:,6:9]+2.)
    directional=local*(covered/(covered+1.))[:,None]
    return directional,covered/(good+covered+2.)


def budget(g,stats,mode):
    axis,opaque=pressure(stats)
    p=g.clone()
    if mode=="fade":
        p[:,10]*=torch.exp(-1.7*opaque)
    else:
        if mode=="even":
            axis=axis.mean(1,keepdim=True).expand_as(axis)
        elif mode=="rotate":
            axis=axis.roll(1,1)
        elif mode not in ("cut","strong"):
            raise ValueError(mode)
        p[:,7:10]*=torch.exp(-(2.8 if mode=="strong"else 1.35)*axis)
    return p


def decide(old,updated,base,after,variant):
    """Protect supported old centres. Count newly blocked rays against every birth."""
    n=len(old)
    g=updated.clone()
    src=base[:,:3]
    dst=after[:n,:3]
    # Require covered foreground conflicts before accepting any edit of an old Gaussian.
    permit=(src[:,2]>3.)&(src[:,2]>1.5*src[:,0])&(dst[:,1]<src[:,1])
    supported,breach=after[n:,:2].unbind(1)
    accept=(supported>1.)&(supported>2*breach)
    if variant=="keep":
        permit[:]=False
    if variant=="all":
        accept[:]=True
    g[:n]=torch.where(permit[:,None],updated[:n],old)
    g[n:,10]*=accept
    return g
