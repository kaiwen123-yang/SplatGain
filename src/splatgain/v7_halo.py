"""Dense flank witnesses, without requiring three high-scoring independent tiles."""
import ctypes
import hashlib
import fcntl
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import torch
from .v7_virtual import correspondences,project


@lru_cache(maxsize=1)
def library():
    src=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    path=Path(os.environ["SG_RUN"])/"tmp"/f"halo-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".part")
            subprocess.run(["nvcc","-O3","-arch=sm_"+arch,"-shared","-Xcompiler=-fPIC",
                           str(src),"-o",str(tmp)],check=True)
            tmp.replace(path)
    func=ctypes.CDLL(str(path)).halo
    func.restype=ctypes.c_int
    func.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*9
    return func


def collect(d,rgb,ev,k,T,Q):
    h,w=d.shape[-2:]
    poses=d.new_tensor(T)
    virtual=d.new_tensor(Q)
    start=torch.arange(len(Q),device=d.device)
    indices,_=correspondences(poses,virtual,start,14)
    out=d.new_empty(len(Q),h,w,16)
    assert len(Q)*h*w*16<2**31 and len(T)*h*w*14<2**31
    for i in range(0,len(Q),4):
        sl=slice(i,i+4)
        op=virtual[sl]
        near=indices[sl]
        estimated=project(d,rgb,k,poses,op,start[sl])
        R=poses[near.long(),:3,:3]
        A=op[:,None,:3,:3].transpose(-2,-1)@R
        shift=op[:,None,:3,3]-poses[near.long(),:3,3]
        b=(shift.unsqueeze(-2)@R)
        matrix=torch.cat([A,b],-2).contiguous()
        result=out[sl].zero_()
        args=[near,matrix,d.new_tensor(k),d,rgb,ev,estimated,result]
        for j,v in enumerate(args):
            assert v.device==d.device and v.is_cuda and v.is_contiguous()
            assert v.dtype=={0:torch.int32,4:torch.uint8,5:torch.float16}.get(j,torch.float32)
        assert ev.shape==(*d.shape,14)
        rc=library()(h,w,len(op)*h*w,near.size(1),*(a.data_ptr()for a in args),
                     torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError("dense evidence failed "+str(rc))
    return out


def confidence(table,law):
    f,b,obs,support,rear,spread,steady,open_count,solid,bg=table[...,:10].unbind(-1)
    valid=(f>.25)&(obs>=2.)
    distant=valid&(b>f+.10)&(bg>=1.)
    smooth=(steady/(1.+spread*7.)).clamp(0.,1.)
    gap=(.5*rear+.5*(open_count/(.9+solid+open_count))).clamp(0.,1.)
    through=torch.sigmoid((gap-.24)*7.)*(support/(support+1.))
    surface=(.26+.43*smooth+.31*(1.-through)).clamp(0.,1.)
    if law=="geometric":
        surface=surface*0.+.8
        through=through*0.+.6
    elif law=="bright":
        through=(open_count/(1.+open_count+solid))*(.4+.6*rear)
    elif law=="steady":
        surface=surface*smooth.sqrt()
        through=through*(1.-.7*smooth)
    elif law!="colour":
        raise ValueError(law)
    return surface*valid,through*distant


def sites(table,fg,bg,radius,*,method="ridge",centers=None,maximum=128,axial=False):
    """Measure a narrow cross-section and require local support, not a 2-D mask."""
    b,h,w=fg.shape
    z,rear=table[...,0],table[...,1]
    assert table.shape==(b,h,w,16)
    groups=[]
    axes=((0,1),(1,0))if axial else ((0,1),(1,0),(1,1),(1,-1))
    for dy,dx in axes:
        delta=dy*w+dx
        r=radius
        passes=(fg>.07)&(z>.25)
        if centers is not None:
            passes&=centers
        guard=r+(method=="flex")
        if dx:
            passes[:,:,:guard]=False
            passes[:,:,-guard:]=False
        if dy:
            passes[:,:guard]=False
            passes[:,-guard:]=False
        values=[]
        for sign in (1,-1):
            merit=torch.zeros_like(fg)
            target=merit
            offset=torch.zeros_like(fg,dtype=torch.int16)
            for k in ((r,r-1,r+1)if method=="flex"else (r,)):
                def sample(x):
                    return x.roll((dy*sign*k,dx*sign*k),(1,2))
                level=sample(z)
                first=level>z+.1
                back=torch.where(first,level,sample(rear))
                score=torch.where(first,sample(fg),sample(bg))
                reward=score*((back>z+.1)&(back<=8.))*(1. if k==r else .82)
                preferred=reward>merit
                offset=torch.where(preferred,-sign*delta*k,offset)
                merit=torch.maximum(merit,reward)
                target=torch.where(preferred,back,target)
            values.append((merit,target,offset))
        left,right=values
        passes&=(left[0]>.025)&(right[0]>.025)
        support=fg*(left[0]*right[0]).sqrt()
        if method!="flat":
            c=table[...,10:13]
            sid=[]
            for sign in (1,-1):
                sid.append(c.roll((dy*r*sign,dx*r*sign),(1,2)))
            contrast=torch.minimum((c-sid[0]).abs().mean(-1),(c-sid[1]).abs().mean(-1))
            contrast-=.43*(sid[0]-sid[1]).abs().mean(-1)
            prominence=fg-.5*(fg.roll((dy*r,dx*r),(1,2))+fg.roll((-dy*r,-dx*r),(1,2)))
            support=support*(.26+torch.sigmoid(16.*(contrast-.038))+.8*prominence.clamp(0.,1.))
        if method=="spread":
            # One winner per small cell retains weak isolated profiles amid many similar edges.
            from .v7_observe import bins
            width=int(maximum**.5)
            pos=bins(support*passes,width,width)
            rank=(support*passes).flatten(1).gather(1,pos)
        else:
            rank,pos=(support*passes).flatten(1).topk(maximum,1)
        valid=rank>0.
        f=torch.arange(b,device=z.device)[:,None].expand_as(pos)[valid]
        addr=pos[valid]
        def read(x):
            return x.flatten(1)[f,addr]
        ix=torch.stack([addr+read(left[2]),addr,addr+read(right[2])],1)
        ref=torch.stack([read(left[1]),read(z),read(right[1])],1)
        groups.append((f,ix,ref,(1.35*rank[valid]).clamp(.12,1.5)))
    return tuple(torch.cat(g)for g in zip(*groups,strict=True))


def combine(table,px,front,back):
    fg,bg=confidence(table,"colour")
    mask=torch.zeros_like(fg,dtype=torch.bool)
    idx=px.long().flatten(1)
    mask.flatten(1).scatter_(1,idx,True)
    fg.flatten(1).scatter_(1,idx,front.flatten(1))
    bg.flatten(1).scatter_(1,idx,back.flatten(1))
    return fg,bg,mask
