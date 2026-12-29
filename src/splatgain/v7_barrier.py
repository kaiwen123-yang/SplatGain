"""Conservative constraints on joint visibility edits under a fixed projected basis."""
import ctypes
import fcntl
import hashlib
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import numpy as np
import torch
from .v5_wire import TYPE,encode,decode
from .v7_observe import render

POLICIES={"coverage":0,"ten":1,"two":2,"measured":3}


def basis(old,candidate):
    """Embed both fields in one basis. Significant moves cross-fade between two ordinary atoms."""
    n=len(old)
    if n>len(candidate):
        raise ValueError("missing original addresses")
    here=candidate[:n]
    dist=np.linalg.norm(old[:,:3]-here[:,:3],axis=1)
    shape=abs(np.log(here[:,7:10]/old[:,7:10])).max(1)
    angles=1.-abs((old[:,3:7]*here[:,3:7]).sum(1))
    moved=(dist>.0004)|(shape>.005)|(angles>.0001)
    keep=old.copy()
    keep[~moved,11:]=here[~moved,11:]
    keep[~moved,10]=here[~moved,10]
    b=np.vstack([keep,here[moved],candidate[n:]])
    start=np.zeros(len(b),dtype="u1")
    start[:n]=np.rint(255*old[:,10])
    target=np.rint(255*b[:,10]).astype("u1")
    target[:n][moved]=0
    # The metadata must admit all contributors visible at either endpoint.
    b[:,10]=np.maximum(start,target).astype("f")/255.
    return encode(b),start,target,moved


def replace_opacity(payload,values):
    code=bytearray(payload[:-32])
    rows=np.frombuffer(code,TYPE,offset=40)
    assert values.shape==(len(rows),)and values.dtype==np.uint8
    rows["rgba"][:,0]=values
    return bytes(code)+hashlib.sha256(code).digest()


def interpolate(before,after,fraction):
    diff=after.int()-before.int()
    step=torch.div(diff*fraction,256,rounding_mode="trunc")
    return (before.int()+step).to(torch.uint8)


@lru_cache(None)
def extension():
    src=Path(__file__).with_suffix(".cu")
    key=hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch="".join(map(str,torch.cuda.get_device_capability()))
    p=Path(os.environ["SG_RUN"])/"tmp"/f"barrier-{arch}-{key}.so"
    with p.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not p.exists():
            out=p.with_suffix(".part")
            subprocess.run(["nvcc","-shared","-O3","-Xcompiler=-fPIC","-arch=sm_"+arch,str(src),"-o",str(out)],check=True)
            out.replace(p)
    fn=ctypes.CDLL(str(p)).barrier
    fn.argtypes=[ctypes.c_int]*7+[ctypes.c_void_p]*11
    fn.restype=ctypes.c_int
    return fn


def constrain(meta,before,after,d,limits,counter,mode):
    b,h,w=d.shape
    tile=meta["tile_size"]
    n=len(before)
    args=[meta[k].contiguous()for k in ("isect_offsets","flatten_ids","means2d","conics","depths")]
    args.extend([before,after,d.contiguous(),limits,counter])
    assert args[0].numel()==b*((w+tile-1)//tile)*((h+tile-1)//tile)
    assert args[2].shape==(b,n,2) and args[3].shape==(b,n,3)and args[4].shape==(b,n)
    assert before.shape==after.shape==limits.shape==(n,)and counter.shape==(4,)
    assert before.is_cuda and 0<tile<=32
    for i,t in enumerate(args):
        typ=torch.int32 if i in (0,1,8,9)else torch.uint8 if i in (5,6)else torch.float32
        assert t.is_contiguous()and t.device==d.device and t.dtype==typ
    code=extension()(b,h,w,n,tile,args[1].numel(),POLICIES[mode],*(v.data_ptr()for v in args),
                     torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError("opacity barrier CUDA error "+str(code))


@torch.inference_mode()
def interval(payload,initial,candidate,k,T,depth,modes=("coverage","ten","two"),batch=6):
    field=torch.tensor(decode(payload),device=depth.device)
    x=torch.tensor(initial,device=depth.device)
    y=torch.tensor(candidate,device=depth.device)
    assert torch.equal(torch.maximum(x,y),(field[:,10]*255.).round().byte())
    K=field.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    poses=torch.linalg.inv(field.new_tensor(T))
    limit={n:torch.full_like(x,256,dtype=torch.int32) for n in modes}
    counts={n:limit[n].new_zeros(4)for n in modes}
    for i in range(0,len(depth),batch):
        sl=slice(i,i+batch)
        _,_,meta=render(field,poses[sl],K,*depth.shape[1:])
        for n in modes:
            constrain(meta,x,y,depth[sl],limit[n],counts[n],n)
    return {n:(interpolate(x,y,limit[n]).cpu().numpy(),counts[n].cpu().tolist())for n in modes}


@torch.inference_mode()
def compare(payload,initial,variants,k,T,depth,batch=6):
    # Re-rasterize the serialized endpoints. This check includes the stock early-stop rule.
    g=torch.tensor(decode(payload),device=depth.device)
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    V=torch.linalg.inv(g.new_tensor(T))
    values={key:g.new_zeros(9,dtype=torch.long)for key in variants}
    def state(op,sl):
        g[:,10]=torch.as_tensor(op,device=g.device).float()/255.
        out,alpha,_=render(g,V[sl],K,*depth.shape[1:])
        valid=alpha[...,0]>=.5
        d=depth[sl]
        measured=(d>=.3)&(d<=8.)
        delta=out[...,3]-d
        return valid,valid&measured,valid&measured&(delta.abs()<=.10),valid&measured&(delta.abs()<=.02)
    for i in range(0,len(depth),batch):
        sl=slice(i,i+batch)
        base=state(initial,sl)
        for k,op in variants.items():
            other=state(op,sl)
            mask=[(v&~q).sum()for v,q in zip(base,other)]+[(~v&q).sum()for v,q in zip(base,other)]
            values[k]+=torch.stack([*mask,base[0].sum()])
    return {k:t.cpu().tolist() for k,t in values.items()}
