"""Inspect a frozen Gaussian overlay before and after alpha accumulation."""
import ctypes
from pathlib import Path

import torch
from splatgain.v7_observe import render


def library(path):
    fn=ctypes.CDLL(str(Path(path).resolve())).peak_support
    fn.argtypes=[ctypes.c_void_p]+[ctypes.c_int]*5+[ctypes.c_void_p]*7
    fn.restype=ctypes.c_int
    return fn


@torch.no_grad()
def separate(g,V,K,h,w,fn):
    if (g.shape[-1]!=14 or g.ndim!=2 or not len(g)or not g.is_cuda or not len(V)
        or V.shape!=(len(V),4,4)or K.shape!=(3,3)
        or any(y.dtype!=torch.float32 or y.device!=g.device for y in (g,V,K))):
        raise ValueError("CUDA float32 maps, camera matrices and calibration required")
    v,n=len(V),len(g)
    g=g.contiguous()
    with torch.cuda.device(g.device):
        _,acc,meta=render(g,V,K,h,w)
        uv,q,d,offset,ids=(meta[k].contiguous()for k in (
            "means2d","conics","depths","isect_offsets","flatten_ids"))
        if (offset.shape!=(v,(h+15)//16,(w+15)//16)or ids.ndim!=1 or ids.dtype!=torch.int32 or
            offset.dtype!=torch.int32 or len(ids)>=2**31 or uv.shape!=(v,n,2)or q.shape!=(v,n,3)
            or d.shape!=(v,n)or any(x.dtype!=g.dtype for x in (uv,q,d))):
            raise ValueError("unexpected gsplat index layout")
        out=g.new_empty((v,h,w,8))
        args=(g,uv,q,d,offset,ids,out)
        code=fn(torch.cuda.current_stream().cuda_stream,v,w,h,n,len(ids),*(x.data_ptr()for x in args))
        if code:
            raise ArithmeticError("invalid Gaussian support")
        return out,acc[...,0]


def rule(out,z,power=.5,require_pair=False,closest=False):
    """The front still must beat the map depth; the score never uses a reference."""
    hi,lo,d,other,union,number,first,_=out.unbind(-1)
    ref=first if closest else d
    take=(hi>=power)&(ref>0.)&((z==0.)|(z>=ref-.1))
    if require_pair:
        take=take&(lo>=.5)&((d-other).abs()<.05)
    return torch.where(take,ref,z),take
