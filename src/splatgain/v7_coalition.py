"""Telescoping optical change attribution for interacting edits on one fixed basis."""
import os
from pathlib import Path
import ctypes
import hashlib
import fcntl
from functools import lru_cache
import subprocess
import torch
from .v7_replenish import camera
from .v7_observe import render
from .v5_wire import decode


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    arch="".join(map(str,torch.cuda.get_device_capability()))
    token=hashlib.sha256(src.read_bytes()+src.with_name("v7_barrier.cu").read_bytes()).hexdigest()[:20]
    path=Path(os.environ["SG_RUN"])/"tmp"/f"coalition-{arch}-{token}.so"
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            p=path.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(p)],check=True)
            p.replace(path)
    fn=ctypes.CDLL(str(path)).coalition
    fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*12
    fn.restype=ctypes.c_int
    return fn


def shares(meta,x,y,d,records,stats):
    names=("isect_offsets","flatten_ids","means2d","conics","depths")
    values=[meta[k].contiguous()for k in names]+[x,y,d.contiguous(),records,d.new_zeros(d.shape),stats]
    b,h,w=d.shape
    n=len(x)
    tile=meta["tile_size"]
    assert 0<tile<=32 and values[0].numel()==b*((h+tile-1)//tile)*((w+tile-1)//tile)
    assert values[2].shape==(b,n,2) and values[3].shape==(b,n,3)and values[4].shape==(b,n)
    assert x.shape==y.shape==(n,)and records.shape==(n,16)and stats.shape==(2,)
    for i,t in enumerate(values):
        dtype=torch.int if i in (0,1,10)else torch.uint8 if i in (5,6)else torch.float
        assert t.dtype==dtype and t.is_contiguous()and t.is_cuda and t.device==d.device
    code=extension()(b,h,w,n,tile,values[1].numel(),*(v.data_ptr()for v in values),
                     torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("prefix attribution failed "+str(code))
    return values[9]


@torch.no_grad()
def evaluate(code,before,after,k,T,depth):
    g=torch.tensor(decode(code),device=depth.device)
    K,V=camera(k,T,g)
    x=torch.tensor(before,device=g.device)
    y=torch.tensor(after,device=g.device)
    g[:,10]=torch.maximum(x,y).float()/255.
    credits=g.new_zeros((len(g),16))
    counts=torch.zeros(2,device=g.device,dtype=torch.int32)
    total=g.new_zeros((),dtype=torch.float64)
    for i in range(0,len(T),5):
        sl=slice(i,i+5)
        _,_,meta=render(g,V[sl],K,*depth.shape[1:])
        total+=shares(meta,x,y,depth[sl],credits,counts).sum(dtype=torch.float64)
    left,right=credits[:,12:14].sum(0,dtype=torch.float64)
    mean=(credits[:,0]-credits[:,1]).sum(dtype=torch.float64)
    error=torch.stack([left-total,right-total,mean-total]).abs().amax()
    assert torch.isfinite(credits).all()
    return credits,dict(net=float(total),forward=float(left),reverse=float(right),mean=float(mean),
              worst=float(error),events=int(counts[0]),overflow=int(counts[1]))


def policy(credits,initial,target,label):
    pos,neg,fix,damage,fine,blur,fill,drop,clear,block,conflict,spread,fwd,rev,same,impact=credits.unbind(-1)
    reward=pos+.30*fix+.12*fine+.3*fill+.09*clear
    risk=neg+.45*damage+.15*blur+1.50*drop+.10*block
    agree=reward/(reward+risk+.03)
    open_ray=target>initial
    if label=="net":
        return (pos>=neg).long()*256
    if label=="forward":
        return (fwd>=0).long()*256
    if label=="reverse":
        return (rev>=0).long()*256
    if label=="soft":
        return ((.35+1.3*(agree-.25)).clamp(0.,1.)*256).round().long()
    if label=="risk":
        return ((agree>.45)|(open_ray&(fill>0)&(fix>=damage))).long()*256
    if label=="consensus":
        accept=(fwd>=0)&(rev>=0)&(reward>risk+.12*spread)
        return accept.long()*256
    if label=="restore":
        accept=(reward>risk*.95)&((drop==0)|open_ray)
        return accept.long()*256
    if label=="shuffled":
        # Preserve the accepted count in every *signed byte change* stratum.
        span=(pos>=neg).long()
        change=target.int()-initial.int()
        order=change.argsort(stable=True)
        keys=change[order]
        starts=torch.searchsorted(keys,keys)
        sizes=torch.searchsorted(keys,keys,right=True)-starts
        rank=torch.arange(len(order),device=order.device)
        perm=starts+(rank-starts+43)%sizes
        return span.new_empty(span.shape).scatter_(0,order,span[order[perm]])*256
    raise ValueError(label)
