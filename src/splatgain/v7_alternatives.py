"""A motion-by-site table of possible single-ray edits. No intervention labels."""
import ctypes
import fcntl
import hashlib
import os
import subprocess
from pathlib import Path
from functools import lru_cache
import torch
import torch.nn.functional as F
from .v7_observe import render


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"local-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            out=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,
                            str(src),"-o",str(out)],check=True)
            out.replace(path)
    fn=ctypes.CDLL(str(path)).alternatives
    fn.argtypes=[ctypes.c_int]*7+[ctypes.c_void_p]*11
    fn.restype=ctypes.c_int
    return fn


def read(field,meta,px,d,rgb):
    B,N=px.shape
    H,W,tile=(meta[k]for k in ("height","width","tile_size"))
    dst=d.new_empty(B,N,20)
    keys=("isect_offsets","flatten_ids","means2d","conics","depths")
    buf=[meta[k].contiguous()for k in keys]+[x.contiguous()for x in (field,px,d,rgb,dst)]
    assert field.shape==(len(field),14) and rgb.shape==(B,N,3) and d.shape==px.shape
    assert buf[4].shape==(B,len(field))and buf[2].numel()==2*B*len(field) and buf[3].numel()==3*B*len(field)
    assert buf[0].numel()==B*((W+tile-1)//tile)*((H+tile-1)//tile)
    for i,v in enumerate(buf):
        assert v.is_cuda and v.device==d.device and v.dtype==(torch.int32 if i<2 else torch.int64 if i==6 else torch.float32)
    status=extension()(B,W,H,tile,len(field),N,buf[1].numel(),*(v.data_ptr()for v in buf),
                       torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError("optical hypotheses CUDA error "+str(status))
    return dst


def motions(s):
    u=s[:,:6]
    choices=torch.stack([u*0,u,s[:,12:18],s[:,23:29],s[:,29:35],s[:,35:41]],1)
    return 4*torch.tanh(choices/4.)


def matrix(q):
    a,b,c,d=F.normalize(q,dim=-1).unbind(-1)
    return torch.stack([(1-2*(c*c+d*d)),2*(b*c-a*d),2*(b*d+a*c),
                2*(b*c+a*d),1-2*(b*b+d*d),2*(c*d-a*b),
                2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],-1).unflatten(-1,(3,3))


@torch.inference_mode()
def tables(b,k,h,w):
    g=b["g"]
    move=motions(b["signals"])
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]])
    rot=matrix(b["rot"])
    q=matrix(torch.cat([torch.ones_like(move[...,:1]),.005*move[...,3:]],-1))
    R=q@rot[:,None]
    t=b["origin"][:,None]+.02*move[...,:3]
    V=torch.eye(4,device=g.device)[None,None].repeat(len(t),6,1,1)
    V[:,:,:3,:3]=R.transpose(-1,-2)
    V[:,:,:3,3]=-(R.transpose(-1,-2)@t[...,None]).squeeze(-1)
    # Deduplicate the zero-motion states exactly. Evidence is gathered back in the original order.
    allviews=V.flatten(0,1)
    active=(move.abs().sum(-1)>1.e-7)
    active[:,0]=True
    chosen=active.flatten().nonzero().flatten()
    ref=(active.flatten().long().cumsum(0)-1).reshape_as(active)
    ref=torch.where(active,ref,ref[:,:1])
    out=[]
    mismatch=[]
    for start in range(0,len(chosen),8):
        sl=chosen[start:start+8]
        camera=sl//6
        img,a,meta=render(g,allviews[sl],K,h,w)
        px=b["px"][camera]
        x=read(g,meta,px,b["depth"][camera],b["rgb"][camera])
        alpha=a[...,0].flatten(1).gather(1,px)
        ed=img[...,3].flatten(1).gather(1,px)
        expected=(ed-b["depth"][camera]).mul(5).clamp(-1,1)
        mismatch.append(torch.stack([(x[...,0]-alpha).abs().amax(),
            ((x[...,1]-expected).abs()*(alpha>.5)).amax()]))
        out.append(x)
    result=torch.cat(out)[ref].transpose(1,2).contiguous()
    mismatch=torch.stack(mismatch).amax(0)
    assert torch.isfinite(result).all()and mismatch[0]<.00012 and mismatch[1]<.006,mismatch
    return result*b["legal"][...,None,None]
