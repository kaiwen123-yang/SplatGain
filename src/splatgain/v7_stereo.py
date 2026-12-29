"""Multiview RGB witnesses for both missing surface samples and true background apertures."""
import ctypes
from pathlib import Path
import hashlib
import os
import fcntl
from functools import lru_cache
import subprocess
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from .v7_peel import pixels
from .v7_rim import unique


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    file=Path(os.environ["SG_RUN"])/"tmp"/f"stereo-{arch}-{key}.so"
    with file.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.exists():
            out=file.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(out)],check=True)
            out.replace(file)
    fn=ctypes.CDLL(str(file)).stereo
    fn.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*9
    fn.restype=ctypes.c_int
    return fn


def neighbours(T,count=10):
    R=T[:,:3,:3]
    O=T[:,:3,3]
    reach=torch.cdist(O,O)
    orientation=R[:,:,2]@R[:,:,2].T
    # Target useful disparity without selecting only the closest, nearly-identical photographs.
    score=orientation-(reach/.075).clamp_min(.02).log().abs()*.15
    score.fill_diagonal_(-torch.inf)
    return score.argsort(dim=1,descending=True,stable=True)[:,:min(len(T)-1,count)].contiguous()


def choose(rgb,d,obs,cap):
    n,h,w=d.shape
    gray=rgb.float().mean(-1)/255.
    mx=F.max_pool2d(gray,7,1,3)
    mn=-F.max_pool2d(-gray,7,1,3)
    valid=(d>=.3)&(d<=8.)
    edge=(F.max_pool2d(d,7,1,3)-d>.10)|~valid
    holes=F.max_pool2d((~valid).float(),9,1,4)
    uncertainty=obs[...,9].float()
    # Include known depth controls across the field, not just holes.
    preference=(mx-mn).clamp_max(.5)*(.18+.62*edge+holes*.30+uncertainty*.6)+.055*(~valid)+.065*uncertainty
    addr=torch.arange(h*w,device=d.device)
    tie=((addr*1664525+1013904223)&65535).float()/65536.
    priority=preference.flatten(1)*(.48+.52*tie)
    hit=priority.view(n,h,w)
    hit[:,:4]=0;hit[:,-4:]=0;hit[:,:,:4]=0;hit[:,:,-4:]=0
    val,ix=priority.topk(cap,1)
    f=torch.arange(n,device=d.device)[:,None].expand_as(ix)
    return (f*h*w+ix)[val>.016].int().contiguous()


def match(ids,near,rgb,d,k,T):
    n,h,w=d.shape
    assert rgb.is_cuda and rgb.is_contiguous()and rgb.dtype==torch.uint8 and rgb.shape==(n,h,w,3)
    assert 4<=near.shape[1]<n and ids.ndim==1 and ids.numel()>0 and n*h*w<2**30
    assert ids.min()>=0 and ids.max()<n*h*w and near.min()>=0 and near.max()<n
    assert near.size(0)==n and d.dtype==torch.float32 and T.shape==(n,4,4)
    R=T[:,:3,:3]
    O=T[:,:3,3]
    M=R[:,None].transpose(-1,-2)@R[near]
    t=((O[:,None]-O[near])[:,:,None]@R[near])
    x=torch.cat([M,t],2).contiguous()
    rays=pixels(k,d)
    descriptors=torch.zeros((n,h,w,3),device=d.device,dtype=torch.int32)
    results=d.new_zeros(len(ids),6)
    args=(ids.int().contiguous(),near.int().contiguous(),x,d.new_tensor(k),rays,rgb,descriptors,results)
    assert all(t.device==d.device and t.is_contiguous()for t in args)
    assert x.dtype==torch.float32 and x.shape==(n,near.size(1),4,3) and args[3].shape==(4,)
    code=extension()(n,h,w,len(ids),near.size(1),*(t.data_ptr()for t in args),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("stereo CUDA error "+str(code))
    return results


def verify(ids,records,d,k,T,near):
    h,w=d.shape[-2:]
    rays=pixels(k,d)
    image=d.new_zeros(d.shape)
    image.view(-1)[ids.long()]=records[:,0]
    R=T[:,:3,:3];O=T[:,:3,3]
    output=[]
    for start in range(0,len(ids),8192):
        sl=slice(start,start+8192)
        f=ids[sl].long()//(h*w)
        q=ids[sl].long()%(h*w)
        z=records[sl,0]
        world=O[f]+(R[f]@rays[q,:,None]).squeeze(-1)*z[:,None]
        g=near[f]
        view=torch.einsum("nti,ntij->ntj",world[:,None]-O[g],R[g])
        a,b,Z=view.unbind(-1)
        x=(a*k[0]/Z.clamp_min(.1)+k[2]).round().long()
        y=(b*k[1]/Z.clamp_min(.1)+k[3]).round().long()
        inside=(Z>.16)&(x>=1)&(y>=1)&(x<w-1)&(y<h-1)
        addr=(y*w+x).clamp(0,h*w-1)
        delta=d.flatten(1)[g,addr]-Z
        legal=inside&(d.flatten(1)[g,addr]>=.3)&(d.flatten(1)[g,addr]<=8.)
        valid=inside&((O[f,None]-O[g]).norm(dim=-1)>.008)
        tol=(.011+.010*Z.square()).clamp_max(.045)
        raw=legal&(delta.abs()<tol)
        free=legal&(delta>.07)
        votes=valid&False
        exact=valid&((image.flatten(1)[g,addr]-Z).abs()<tol)
        for off in (0,1,-1,w,-w):
            votes|=valid&((image.flatten(1)[g,(addr+off).clamp(0,h*w-1)]-Z).abs()<tol)
        output.append(torch.stack([exact.sum(1),votes.sum(1),raw.sum(1),free.sum(1),
            ((O[f,None]-O[g]).norm(dim=-1)*exact).amax(1)/z.clamp_min(.1)],1))
    return torch.cat(output)


@torch.no_grad()
def infer(rgb,d,k,T,obs,cap=14000):
    t=d.new_tensor(T)
    pair=neighbours(t)
    ids=choose(rgb,d,obs,cap)
    result=match(ids,pair,rgb,d,k,t)
    flags=verify(ids,result,d,k,t,pair)
    return ids,torch.cat([result,flags],1)


def tests(records):
    z,error,second,texture,count,curve,exact,loose,raw,free,span=records.unbind(-1)
    finite=(z>.205)&(z<3.8)&(count>=5)
    reliable=finite&(error<.19)&(second-error>.023)&(texture>.06)
    checked=reliable&(loose>=2)&(exact>=1)&(span>.025)
    strict=checked&(exact>=2)&(error<.128)&(second-error>.05)&(free<=2)
    return dict(valid=finite,unique=reliable,mutual=checked,strict=strict,
                sensor=checked&(raw>=1),unsupported=checked&(raw==0),cross=checked&(free>2))
