"""Fit one shared attenuation per Gaussian using virtual-view profiles and optional source anchors."""
import os
from pathlib import Path
import hashlib
from functools import lru_cache
import fcntl
import ctypes
import subprocess
import torch
from .v7_observe import render
from .v7_replenish import camera
from .v7_virtual import proposals


@lru_cache(maxsize=1)
def extension():
    src=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    path=Path(os.environ["SG_RUN"])/"tmp"/f"virtual-loss-{arch}-{key}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            temp=path.with_suffix(".part")
            subprocess.run(["nvcc","-O3","-arch=sm_"+arch,"-shared","-Xcompiler=-fPIC",str(src),"-o",str(temp)],check=True)
            temp.replace(path)
    lib=ctypes.CDLL(str(path))
    trace=lib.capture_virtual
    trace.argtypes=[ctypes.c_int]*8+[ctypes.c_void_p]*10
    trace.restype=ctypes.c_int
    derivative=lib.fit_virtual
    derivative.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*8
    derivative.restype=ctypes.c_int
    return trace,derivative


def capture(g,meta,ids,cap):
    n=len(g)
    b=meta["means2d"].size(0)
    h,w,tile=(meta[k]for k in ("height","width","tile_size"))
    selected=ids.int().contiguous()
    lengths=selected.new_zeros(ids.shape)
    data=g.new_zeros(*ids.shape,cap,3)
    if not len(ids):
        return data,lengths
    assert n<2**24 and b*h*w<2**31 and ids.min()>=0 and ids.max()<b*h*w and data.numel()<2**31
    args=[meta[k].contiguous()for k in ("isect_offsets","flatten_ids","means2d","conics","depths")]
    args.extend([g[:,10].contiguous(),selected,lengths,data])
    for i,t in enumerate(args):
        assert t.device==g.device and t.is_cuda and t.is_contiguous()
        assert t.dtype==(torch.int32 if i in (0,1,6,7)else torch.float32)
    assert args[0].numel()==b*((h+tile-1)//tile)*((w+tile-1)//tile)
    assert args[2].shape==(b,n,2)and args[3].shape==(b,n,3)and args[4].shape==(b,n)
    code=extension()[0](h,w,n,b,tile,args[1].numel(),ids.numel(),cap,
                       *(t.data_ptr()for t in args),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("ray capture failed "+str(code))
    return data,lengths


def differentiate(data,sizes,targets,weights,state,gradient):
    n=len(targets)
    losses=targets.new_zeros(n)
    if not n:
        return losses
    cap=data.size(-2)
    assert data.shape==(n,3,cap,3)and sizes.shape==targets.shape==(n,3)
    assert weights.shape==(n,)and state.ndim==1 and gradient.shape==state.shape
    assert data.numel()<2**31
    args=(data,sizes,targets,weights,state,gradient,losses)
    for i,t in enumerate(args):
        assert t.device==data.device and t.is_cuda and t.is_contiguous()
        assert t.dtype==(torch.int32 if i==1 else torch.float32)
    code=extension()[1](n,cap,*(t.data_ptr()for t in args),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("ray objective failed "+str(code))
    return losses


def concatenate(chunks):
    if not chunks:
        return None
    return tuple(torch.cat(parts).contiguous()for parts in zip(*chunks,strict=True))


def rows(g,K,V,h,w,source=None,synthetic=None,*,law="double",radius=3,maximum=192,cap=160):
    all_rows=[]
    stats=dict(profiles=0,incomplete=0,partial=0,usable=0)
    for start in range(0,len(V),4):
        sl=slice(start,start+4)
        image,opacity,meta=render(g,V[sl],K,h,w)
        if synthetic is not None:
            p=synthetic[sl].float()
            f,sites,ref,strength=proposals(p,law,radius,maximum)
            strength=(strength*.30).clamp(.35,1.5)
        else:
            raw=source[sl]
            field=image[...,3]
            agree=(raw>=.3)&(raw<=8.)&((field-raw).abs()<=.035)&(opacity[...,0]>=.5)
            loc=torch.arange(h*w,device=g.device)
            idx=torch.arange(len(raw),device=g.device)[:,None]+start
            score=((loc*1664525+idx*1013904223)&65535).float()/65536.
            gain,px=(score*agree.flatten(1)).topk(maximum,1)
            f=(idx-start).expand_as(px)[gain>0]
            sample=px[gain>0]
            sites=sample[:,None].expand(-1,3)
            ref=field.flatten(1)[f,sample,None].expand_as(sites)
            strength=field.new_full((len(sites),),-1./3.)
        if not len(sites):
            continue
        records,totals=capture(g,meta,sites+f[:,None]*h*w,cap)
        overflow=(totals>cap).any(-1)
        incomplete=(totals==0).any(-1)
        keep=~(overflow|incomplete)
        stats["profiles"]+=len(sites)
        stats["partial"]+=int(overflow.sum())
        stats["incomplete"]+=int((incomplete&~overflow).sum())
        stats["usable"]+=int(keep.sum())
        if keep.any():
            all_rows.append((records[keep],totals[keep],ref[keep],strength[keep]))
    return concatenate(all_rows),stats


def fit(g,selection,steps=(16,64),*,protect=None,strength=1.,ridge=.002,allow=None):
    if not steps or min(steps)<1:
        raise ValueError("positive evaluation iterations required")
    if selection is None:
        for j in steps:
            yield j,g,0.
        return
    state=g.new_ones(len(g))
    first=torch.zeros_like(state)
    second=torch.zeros_like(state)
    blocks=[selection]
    if protect is not None and strength>0.:
        blocks.append((*protect[:3],protect[3]*strength))
    for j in range(1,max(steps)+1):
        grad=ridge*(state-1.)
        loss=state.new_zeros(())
        for data in blocks:
            loss+=differentiate(*data,state,grad).sum()
        first.mul_(.9).add_(grad,alpha=.1)
        second.mul_(.99).addcmul_(grad,grad,value=.01)
        rate=(.095 if j<=36 else .036)*(1.-.99**j)**.5/(1.-.9**j)
        state.addcdiv_(first,second.sqrt()+1.e-7,value=-rate).clamp_(0.,1.)
        if allow is not None:
            state.masked_fill_(~allow,1.)
        if j in steps:
            assert torch.isfinite(state).all()and torch.isfinite(loss)
            q=g.clone()
            q[:,10]*=state
            yield j,q,float(loss)
