"""Batched optical witnesses with a fixed-size source-camera workspace."""
from functools import lru_cache
import ctypes
from pathlib import Path
import os
import hashlib
import fcntl
import subprocess
import torch
from torch.nn import functional as F
from .v7_observe import render
from .v7_peel import cameras,pixels


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    file=Path(os.environ["SG_RUN"])/"tmp"/f"fused-{arch}-{key}.so"
    with file.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.exists():
            part=file.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(part)],check=True)
            part.replace(file)
    lib=ctypes.CDLL(str(file))
    assign=lib.two_layers
    assign.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*10
    assign.restype=ctypes.c_int
    texture=lib.follow_color
    texture.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*9
    texture.restype=ctypes.c_int
    small=lib.follow_half
    small.argtypes=texture.argtypes
    small.restype=ctypes.c_int
    return assign,texture,small


def warps(T,near):
    R=T[:,:3,:3]
    O=T[:,:3,3]
    src=R[near].transpose(-1,-2)@R[:,None]
    trans=(O[near]-O[:,None])@R
    return torch.cat([src,trans[:,:,None]],2).contiguous()


def verify(rgb,depth,k,T,near,rays):
    assert depth.ndim==3 and rgb.shape==(*depth.shape,3)
    n,h,w=depth.shape
    assert 3<=n<=1024 and n*h*w<500000000 and k.shape==(4,)
    assert T.shape==(n,4,4)and rays.shape==(h*w,3)and near.size(0)==n and 1<=near.size(1)<=14
    assert rgb.dtype==torch.uint8 and near.dtype==torch.int32
    assert depth.is_cuda and all(t.is_contiguous()and t.device==depth.device for t in (rgb,depth,k,T,near,rays))
    assert all(t.dtype==torch.float32 for t in (depth,k,T,rays))


def layers(start,near,transform,rays,d,rgb,guide,k):
    b,h,w=guide.shape
    n=near.size(1)
    assert 0<=start<=len(d)-b and guide.shape[1:]==d.shape[1:]
    assert transform.shape==(len(d),n,4,3)and guide.is_contiguous()
    keys=torch.full((b,2,n,h,w),-1,device=d.device,dtype=torch.long)
    out=d.new_zeros(b,h,w,2,6)
    nodes=(near,transform,rays,d,rgb,guide,k,keys,out)
    code=extension()[0](b,h,w,start,n,*(r.data_ptr()for r in nodes),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("optical layer reduction failed "+str(code))
    return out


def texture(near,T,rays,d,rgb,obs,k):
    n,h,w=d.shape
    assert obs.shape==(n,h,w,14)and obs.is_contiguous()and obs.dtype in (torch.float16,torch.float32)and obs.device==d.device
    out=obs.new_zeros(n,h,w,8)
    nodes=(near,T,rays,d,rgb,obs,k,out)
    status=extension()[2 if obs.dtype==torch.float16 else 1](
        n,h,w,near.size(1),*(q.data_ptr()for q in nodes),torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError("texture support failed "+str(status))
    return out


def judge(color,depth,guide,alpha,values):
    f,g=values.unbind(-2)
    rgb=color.float()/255.
    front,far=f[...,0],g[...,0]
    dc=(rgb-f[...,1:4]).abs().mean(-1)
    db=(rgb-g[...,1:4]).abs().mean(-1)
    seen,views=f[...,5],g[...,5]
    spread,noise=f[...,4],g[...,4]
    gate=(views>=2)&(noise<.065)&(far>front+.10)&(seen>=1)&(front>.2)&(far<8.)&(alpha>.5)
    peak=F.max_pool2d(db*gate,9,1,4)
    cliff=(peak-db).clamp_min(0.)
    relative=(db/(peak+.018)).clamp(0,1)
    missing=F.max_pool2d((depth<.3).float(),11,1,5)
    relief=(F.max_pool2d(depth,15,1,7)-guide>.10).float()
    known=gate&((missing>0)|(relief>0))&(peak>.07)
    photo=torch.sigmoid((.065+noise*.30-db)/.018)
    adaptive=torch.sigmoid((.49-relative)/.12)
    agreement=torch.sigmoid((dc-spread-db+.01)/.025)
    value=photo*(.68*adaptive+.32*agreement)
    return torch.stack([front,far,seen,views,noise,db,dc,peak,gate.float(),known.float(),value,missing,relief,cliff],-1)


@torch.no_grad()
def observe(rgb,d,k,T,g,maximum=14,batch=5,compact=False):
    if not torch.is_tensor(T):
        T=d.new_tensor(T)
    rgb=rgb.contiguous()
    d=d.contiguous()
    near=cameras(T,maximum)
    mat=warps(T,near)
    near=near.int().contiguous()
    rays=pixels(k,d)
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    calibration=d.new_tensor(k)
    verify(rgb,d,calibration,T,near,rays)
    inverse=torch.linalg.inv(T)
    n,h,w=d.shape
    assert g.dtype==d.dtype and g.device==d.device
    out=d.new_empty((n,h,w,14),dtype=torch.float16 if compact else torch.float32)
    for i in range(0,n,batch):
        sl=slice(i,i+batch)
        z=d[sl]
        renderings,a,_=render(g,inverse[sl],K,h,w)
        model=renderings[...,3]
        A=a[...,0]
        guide=torch.where((z>=.3)&((z-model<.10)|(A<.5)),z,model)
        summary=layers(i,near,mat,rays,d,rgb,guide,calibration)
        out[sl]=judge(rgb[sl],z,guide,A,summary)
    if compact:
        return out,texture(near,T,rays,d,rgb,out,calibration)
    out=out.half().float()
    return out,texture(near,T,rays,d,rgb,out,calibration).half().float()
