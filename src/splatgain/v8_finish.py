"""Integrated deployment pass on exactly the retained low-resolution RGB-D writes."""
from hashlib import sha256
import numpy as np
from .v5_wire import HEADER,TYPE,decode,encode
from .v8_clear import measure,update


def sealed(base,g,color=False):
    body = bytearray(base if color else encode(g))
    new = np.frombuffer(body,TYPE,len(g),HEADER.size)
    if color:
        new["rgba"][:,1:]=np.rint(g*255.)
    else:
        new["q"]=np.frombuffer(base,TYPE,len(g),HEADER.size)["q"]
    body[-32:]=sha256(body[:-32]).digest()
    return bytes(body)


def protect(pair, folder, pose, lib, threads, policy, batch, adjoint=None):
    n=len(pose)
    sensor=np.memmap(folder/"coarse.bin",offset=16,mode="r",dtype=[
        ("c","u1",(120,160,3)),("d","<u2",(120,160))])
    assert len(sensor)==n
    k=(131.25,131.25,79.625,59.625)
    values=[decode(p) for p in pair]
    info=measure(values,k,pose,sensor["d"],sensor["c"],lib,threads)
    guarded=tuple(sealed(data,update(g,ev,"guard"))for data,g,ev in zip(pair,values,info,strict=True))
    if policy=="guard":
        return guarded
    import torch
    if policy not in ("guard_rgb","guard_unit"):
        raise ValueError("unknown optical update")
    fields=[torch.as_tensor(decode(p),device="cuda")for p in guarded]
    T=torch.as_tensor(pose,dtype=torch.float32,device="cuda")
    d=torch.as_tensor(sensor["d"].astype("f")*.2,device="cuda")
    c=torch.as_tensor(np.ascontiguousarray(sensor["c"]),device="cuda")
    if adjoint is not None:
        from .v8_adjoint import transport
        col=transport(fields,T,k,d,c,adjoint,anchored=policy=="guard_rgb",batch=batch)
    else:
        from .v8_tint import correct
        passes=correct(fields,T,k,d,c,step=1,anchored=policy=="guard_rgb",mode="pair",batch=batch)
        _,col,_=next(passes)
        passes.close()
    output=tuple(sealed(p,correction.cpu().numpy(),color=True)for p,correction in zip(guarded,col,strict=True))
    assert all(len(f)==len(b) for f,b in zip(pair,output,strict=True))
    return output
