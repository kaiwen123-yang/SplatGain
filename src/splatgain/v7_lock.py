"""Post-quantization checks and monotone withdrawal on measured writing rays."""
import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import torch
from .v7_observe import render
from .v5_wire import decode,TYPE
from .v7_replenish import camera
from .v7_barrier import replace_opacity
import numpy as np


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    body=src.read_bytes()+src.with_name("v7_barrier.cu").read_bytes()
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(body).hexdigest()[:20]
    file=Path(os.environ["SG_RUN"])/"tmp"/f"lock-{arch}-{key}.so"
    with file.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.exists():
            p=file.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(p)],check=True)
            p.replace(file)
    fn=ctypes.CDLL(str(file)).lock_changes
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*12
    fn.restype=ctypes.c_int
    return fn


def examine(meta,x,y,depth,error,mask,counts):
    B,H,W=depth.shape
    n=len(x)
    keys=("isect_offsets","flatten_ids","means2d","conics","depths")
    args=[meta[k].contiguous()for k in keys]+[x,y,depth.contiguous(),error.contiguous(),mask,counts]
    tile=meta["tile_size"]
    assert args[0].numel()==B*((W+tile-1)//tile)*((H+tile-1)//tile)
    assert args[2].shape==(B,n,2) and args[3].shape==(B,n,3) and args[4].shape==(B,n)
    assert x.shape==y.shape==mask.shape==(n,) and counts.shape==(6,) and depth.shape==error.shape
    for i,t in enumerate(args):
        dtype=torch.int32 if i in (0,1,9,10)else torch.uint8 if i in (5,6)else torch.float32
        assert t.is_contiguous()and t.device==depth.device and t.dtype==dtype and t.is_cuda
    code=extension()(B,H,W,n,tile,args[1].numel(),*(v.data_ptr()for v in args),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("withdrawal CUDA error "+str(code))


def opacity(payload):
    return np.frombuffer(payload,TYPE,offset=40,count=(len(payload)-72)//20)["rgba"][:,0].copy()


def codebook(device):
    # Match the host decoder's double-to-float rounding. GPU reciprocal multiplication need not be identical.
    return torch.tensor((np.arange(256,dtype=np.float64)/255.).astype("f"),device=device)


@torch.inference_mode()
def enforce(original,proposed,k,T,depth,mode,batch=5):
    assert mode in ("coverage","ten","two")
    x=torch.tensor(opacity(original),device=depth.device)
    y=torch.tensor(opacity(proposed),device=depth.device)
    assert replace_opacity(original,y.cpu().numpy())==proposed
    f=torch.tensor(decode(original),device=depth.device)
    table=codebook(depth.device)
    assert torch.equal(table[x.long()],f[:,10])
    K,V=camera(k,T,f)
    before=torch.empty_like(depth)
    covered=torch.empty_like(depth,dtype=torch.bool)
    for j in range(0,len(depth),batch):
        sl=slice(j,j+batch)
        I,a,_=render(f,V[sl],K,*depth.shape[-2:])
        before[sl]=I[...,3]
        covered[sl]=a[...,0]>=.5
    available=(depth>=.3)&(depth<=8.)
    margin=(before-depth).abs()
    eps=torch.where((margin<=.02)&(mode=="two"),.02,.10)
    protect=covered&available&(margin<=.10)&(mode!="coverage")
    rounds=[]
    while True:
        locked=torch.zeros_like(y,dtype=torch.int32)
        counts=locked.new_zeros(6)
        for j in range(0,len(depth),batch):
            sl=slice(j,j+batch)
            f[:,10]=table[y.long()]
            image,alpha,meta=render(f,V[sl],K,*depth.shape[-2:])
            gap=(alpha[...,0]<.5)&covered[sl]
            depth_fail=protect[sl]&((image[...,3]-depth[sl]).abs()>eps[sl])
            flag=gap|depth_fail
            if not flag.any():
                continue
            # The stock render may cull zero-opacity atoms. Reproject the union of the endpoints.
            f[:,10]=table[torch.maximum(x,y).long()]
            _,_,union=render(f,V[sl],K,*depth.shape[-2:])
            tolerance=torch.where(gap,1.e4,eps[sl])*flag
            examine(union,x,y,depth[sl],tolerance,locked,counts)
        affected=locked.bool()&(x!=y)
        summary=counts.tolist()
        rounds.append([*summary,int(affected.sum())])
        if not summary[0]:
            break
        if not affected.any():
            # Explicitly count and record a complete reversion if a finite-precision boundary is unresolved.
            assert (x!=y).any()
            rounds[-1][-1]=int((x!=y).sum())
            y=x.clone()
        else:
            y[affected]=x[affected]
    return replace_opacity(original,y.cpu().numpy()),rounds
