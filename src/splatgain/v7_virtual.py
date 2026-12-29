"""Synthesize potential shape witnesses in intermediate cameras, using only map measurements."""
from pathlib import Path
from functools import lru_cache
import fcntl
import ctypes
import hashlib
import os
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
import torch


@lru_cache(maxsize=1)
def extension():
    src=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    path=Path(os.environ["SG_RUN"])/"tmp"/f"virtual-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(tmp)],check=True)
            tmp.replace(path)
    fn=ctypes.CDLL(str(path)).virtual_views
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*10
    fn.restype=ctypes.c_int
    return fn


def intermediate(T,fraction=.5):
    if len(T)<3 or T.shape[1:]!=(4,4)or not 0.<=fraction<=1. or not np.isfinite(T).all():
        raise ValueError("expected at least three write cameras and a segment fraction")
    A=T[:-1];B=T[1:]
    q=A.copy()
    angle=Rotation.from_matrix(A[:,:3,:3].transpose(0,2,1)@B[:,:3,:3]).as_rotvec()
    q[:,:3,:3]=A[:,:3,:3]@Rotation.from_rotvec(angle*fraction).as_matrix()
    q[:,:3,3]=(1.-fraction)*A[:,:3,3]+fraction*B[:,:3,3]
    return q


def correspondences(T,Q,left,maximum,omit=False):
    distance=torch.cdist(Q[:,:3,3],T[:,:3,3])
    angle=1.-Q[:,:3,2]@T[:,:3,2].T
    if omit:
        distance=distance.masked_fill(left[:,None]==torch.arange(len(T),device=T.device)[None],torch.inf)
    ids=(distance+1.2*angle).argsort(dim=1,stable=True)[:,:min(maximum,len(T)-int(omit))]
    R=T[ids][:,:,:3,:3]
    A=R.transpose(-1,-2)@Q[:,None,:3,:3]
    b=(T[ids][:,:,:3,3]-Q[:,None,:3,3])@Q[:,:3,:3]
    return ids.int().contiguous(),torch.cat([A,b[:,:,None]],2).contiguous()


def project(depth,rgb,k,T,Q,left,maximum=14,omit=False):
    n,h,w=depth.shape
    b=len(Q)
    near,trans=correspondences(T,Q,left,maximum,omit)
    count=near.size(1)
    record=torch.full((b,count,h,w),-1,dtype=torch.long,device=depth.device)
    result=depth.new_zeros(b,h,w,16)
    args=[near,trans,depth.new_tensor(k),depth,rgb,left.int().contiguous(),T[:,:3,3].contiguous(),record,result]
    assert n*h*w*3<2**31 and b*count*h*w<2**31 and b*h*w*16<2**31
    assert left.shape==(b,)and len(k)==4 and rgb.shape==(*depth.shape,3)
    assert T.shape==(n,4,4) and Q.shape==(b,4,4) and near.min()>=0 and near.max()<n
    for i,t in enumerate(args):
        assert t.is_contiguous()and t.is_cuda and t.device==depth.device
        assert t.dtype=={0:torch.int32,4:torch.uint8,5:torch.int32,7:torch.int64}.get(i,torch.float32)
    rc=extension()(b,h,w,count,*(a.data_ptr()for a in args),torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError("virtual camera rasterization failed "+str(rc))
    return result


def agreement(q,law):
    z=q[...,2]
    close=q[...,3]
    if law=="nearest":
        return q[...,0],q[...,1]>0.
    if law=="dense":
        return q[...,4],q[...,4]>.0
    test=(z>.0)&(close>=2.)
    if law=="sides":
        test&=(q[...,8]>0)&(q[...,9]>0)
    if law=="color":
        test&=(q[...,10]>.012)&(q[...,11]<.075)
    if law=="strict":
        test&=(q[...,10]>.015)&(q[...,11]<.065)&(q[...,7]==0.)&(close>=3)
    return z,test


def proposals(q,law,radius,cap):
    if radius<1 or not 0<cap<=q.shape[1]*q.shape[2]:
        raise ValueError("invalid profile request")
    z,active=agreement(q,law)
    b,h,w=z.shape
    result=[]
    for axis in (2,1):
        width=1 if axis==2 else w
        left=z.roll(radius,axis)
        right=z.roll(-radius,axis)
        valid=active&active.roll(radius,axis)&active.roll(-radius,axis)
        valid&=(torch.minimum(left,right)>z+.10)
        valid.narrow(axis,0,radius).fill_(False)
        valid.narrow(axis,z.size(axis)-radius,radius).fill_(False)
        # A second surviving layer near the same centre can corroborate an actual gap.
        rivals=((q[...,5]-left).abs()<.12)|((q[...,5]-right).abs()<.12)
        weight=q[...,3].clamp(1,8).sqrt()/(1.+q[...,11]*8.)
        quality=weight+.5*weight.roll(radius,axis)+.5*weight.roll(-radius,axis)+.3*rivals.float()
        value,idx=(quality*valid).flatten(1).topk(cap,1)
        batch=torch.arange(b,device=z.device)[:,None].expand_as(idx)
        keep=value>0.
        location=idx[keep][:,None]+idx.new_tensor([-width*radius,0,width*radius])
        ref=z.flatten(1)[batch[keep][:,None],location]
        result.append((batch[keep],location,ref,value[keep]))
    return tuple(torch.cat(parts)for parts in zip(*result,strict=True))
