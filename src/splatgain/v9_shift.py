"""Test robustness to a single reprojection offset per section, using evaluation data only."""
import ctypes
from pathlib import Path
import torch
from .v9_observation import backproject

RADII=(0,1,2,4)


def project(ids,truth,k,h,w,views):
    rays=backproject(ids%(h*w),truth,k,w)
    q=rays.reshape(-1,3)@views[:,:3,:3].transpose(1,2)+views[:,:3,3,None].transpose(1,2)
    z=q[...,2]
    u=(k[0]*q[...,0]/z.clamp_min(.01)+k[2]).round()
    v=(k[1]*q[...,1]/z.clamp_min(.01)+k[3]).round()
    pairs=torch.stack([u,v],-1).clamp(-1.e6,1.e6).int().reshape(len(views),-1,3,2)
    return pairs.contiguous(),z.reshape(len(views),-1,3).contiguous()


def module(path):
    handle=ctypes.CDLL(str(Path(path).resolve())).profile_shift
    handle.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*5+[ctypes.c_void_p]
    handle.restype=ctypes.c_int
    return handle


def shifts(pos,z,d,fn,bias=0):
    v,n,_=z.shape
    if (pos.dtype!=torch.int32 or pos.shape!=(*z.shape,2)or z.dtype!=torch.double or
            d.dtype!=torch.double or d.ndim!=3 or len(d)!=v or z.shape[-1]!=3 or
            any(not x.is_cuda or not x.is_contiguous() or x.device!=d.device for x in (pos,z,d))):
        raise ValueError("incompatible reprojection storage")
    out=torch.empty(v,n,4,device=z.device,dtype=torch.uint8)
    if n==0:
        return out
    code=fn(torch.cuda.current_stream(z.device).cuda_stream,pos.data_ptr(),z.data_ptr(),
            d.data_ptr(),n,v,d.shape[2],d.shape[1],bias,out.data_ptr())
    if code:
        raise ArithmeticError("profile shift kernel failed")
    return out


def reduce(minimum,inverse,n,labels):
    # Choose a common orientation before reducing across directions at each centre.
    if minimum.shape!=(len(labels),len(inverse),4):
        raise ValueError("mismatched exposure votes")
    layers=[]
    for q in (0,2):
        x=minimum[...,q+1]
        one=x.amin(0)
        two=x.topk(2,dim=0,largest=False).values[1]if len(x)>1 else torch.full_like(one,99)
        absent=torch.full_like(x,99)
        lo=torch.where((labels==0)[:,None],x,absent).amin(0)
        hi=torch.where((labels==1)[:,None],x,absent).amin(0)
        layers.append(torch.stack((minimum[...,q].amin(0),one,two,torch.maximum(lo,hi)),1))
    values=torch.cat(layers,1).int()
    result=torch.full((n,8),99,dtype=torch.int32,device=minimum.device)
    result.scatter_reduce_(0,inverse[:,None].expand_as(values),values,"amin")
    return result.reshape(n,2,4)
