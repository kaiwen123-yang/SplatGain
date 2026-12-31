"""Fused per-Gaussian moment accumulation and colour coding on the delivered two-layer geometry."""
import ctypes
from pathlib import Path

import numpy as np
import torch

from .v5_wire import decode
from .v8_adjoint import _prepared,_project
from .v8_radiance import encode


def native(path):
    dll=ctypes.CDLL(str(Path(path).resolve()))
    def fn(name,count,pointers):
        f=getattr(dll,name)
        f.argtypes=[ctypes.c_void_p]+[ctypes.c_int]*count+[ctypes.c_void_p]*pointers
        f.restype=ctypes.c_int
        return f
    return fn("viewwise_adjoint",7,12),fn("collect_views",2,4),fn("solve_views",2,5)


def execute(fn,nums,*args):
    if any(not x.is_contiguous() or not x.is_cuda or x.device!=args[0].device for x in args):
        raise ValueError("native arrays must share the current CUDA device")
    with torch.cuda.device(args[0].device):
        if fn(torch.cuda.current_stream().cuda_stream,*nums,*(x.data_ptr() for x in args)):
            raise ArithmeticError("view-colour kernel failed")


@torch.no_grad()
def moments(pair,t,k,z,rgb,op,batch=2):
    if (len(pair)!=2 or batch not in (1,2,4,8) or z.ndim!=3 or len(z)<1 or t.shape!=(len(z),4,4)
         or rgb.shape!=(*z.shape,3) or len(k)!=4 or min(k[:2])<=0 or rgb.dtype!=torch.uint8
         or not t.is_cuda or any(x.dtype!=torch.float32 for x in (*pair,t,z))
         or any(x.device!=t.device for x in (*pair,z,rgb)) or
         any(q.ndim!=2 or q.shape[1]!=14 or not len(q) or len(q)>76000000 for q in pair)):
        raise ValueError("invalid camera, appearance field or observation")
    _,h,w=z.shape
    proj=t.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    centres=t[:,:3,3].contiguous()
    V=torch.linalg.inv(t).contiguous()
    prepared=tuple(_prepared(x)for x in pair)
    results=[t.new_zeros((28,len(g)))for g in pair]
    for start in range(0,len(z),batch):
        ix=slice(start,start+batch)
        view=V[ix]
        intr=proj[None].repeat(len(view),1,1)
        (a,m),(b,n)=[_project(x,view,intr,h,w)for x in prepared]
        common=(*a,*b,z[ix].contiguous(),rgb[ix].contiguous())
        for j,refs in enumerate((m,n)):
            count=len(pair[j])
            tmp=t.new_zeros((len(view),count,4))
            execute(op[0],(len(view),w,h,0,j,count,len(refs[-1])),*refs,tmp,*common)
            execute(op[1],(count,len(view)),prepared[j][0],centres[ix],tmp,results[j])
            del tmp
        del a,b,m,n,common,refs
    return results


def apply(g,stats,op,channels):
    if (channels not in (0,1,3) or stats.shape!=(28,len(g)) or g.ndim!=2 or g.shape[1]!=14 or
            stats.dtype!=torch.float or g.dtype!=torch.float or len(g)<1):
        raise ValueError("unexpected moment or colour dimensions")
    rgb=g.new_empty((len(g),3),dtype=torch.uint8)
    delta=g.new_zeros((len(g),3,channels),dtype=torch.int8)
    failures=g.new_zeros(1,dtype=torch.int32)
    execute(op[2],(len(g),channels),g[:,11:].contiguous(),stats,rgb,delta,failures)
    return rgb,delta,failures


@torch.no_grad()
def finish(base,stream,intrinsic,kernel,channels,batch=2):
    t,c,z=stream
    split=int.from_bytes(base[:4],"little")+4
    def send(x):
        return torch.as_tensor(x,device="cuda")
    pair=tuple(send(decode(data))for data in (base[4:split],base[split:]))
    stats=moments(pair,send(np.ascontiguousarray(t,dtype="f")),intrinsic,send(z.astype("f")*.2),
                  send(np.ascontiguousarray(c)),kernel,batch)
    items=[apply(g,b,kernel,channels)for g,b in zip(pair,stats,strict=True)]
    if any(int(fail)>0 for _,_,fail in items):
        raise ArithmeticError("unstable three-dimensional projection solve")
    rgb,step=(torch.cat([r[i]for r in items]).cpu().numpy()for i in (0,1))
    return encode(base,rgb,step)
