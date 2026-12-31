"""Compute support for one independent sequence ahead of its colour and edit pass."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .v3x_compact import unpack
from .v5_wire import TYPE,HEADER,decode
from .v8_deploy import K,observations
from .v8_condition import condition
from .v8_context import means
from .v8_support import edited,gather,parameters


@dataclass
class Prepared:
    folder: Path
    stream: tuple
    guarded: tuple
    packet: dict
    times: tuple
    ambient: bytes
    mean_s: float


@torch.no_grad()
def prepare(future,folder,native):
    src,meta=future.result()
    if src!=folder/"tracker/mav0":
        raise ValueError("unmatched recording")
    t0=perf_counter()
    if "adjusted_camera"in meta:
        src=folder/"revised/mav0"
    stream=observations(src)
    t,c,z=stream
    if len(t)!=meta["writes"]:
        raise ValueError("incomplete writing stream")
    seed=unpack((folder/"seed.sg16").read_bytes())
    t1=perf_counter()
    worker=torch.cuda.Stream()
    with torch.cuda.stream(worker):
        guarded,packet=condition(seed,c,z,K,t,native/"guard.so",threads=4)
        worker.synchronize()
    # Bound the lifetime of GPU tensors on the auxiliary stream. The model
    # receives a fresh copy only after the parent has consumed this future.
    frozen={name:value.cpu()for name,value in packet.items()}
    del packet
    t2=perf_counter()
    if "adjusted_camera"in meta:
        colour_poses=np.load(src/"rgb.npy",allow_pickle=False)
        ambient=means((colour_poses,c,z),K)
    else:
        ambient=means(stream,K)
    return Prepared(folder,stream,guarded,frozen,(t0,t1,t2),ambient,perf_counter()-t2)


def patch_shape(raw,old,y):
    """Retain all positions and recode only rotated quaternions, scales and alpha."""
    if (old.shape!=y.shape or old.shape[1]!=14 or len(raw)!=HEADER.size+len(y)*TYPE.itemsize+32
            or not np.array_equal(old[:,:3],y[:,:3]) or not np.array_equal(old[:,9],y[:,9])
            or not np.array_equal(old[:,11:],y[:,11:]) or not np.isfinite(y).all()
            or (y[:,7:9]<=0.).any()or (y[:,10]<0.).any()or (y[:,10]>1.).any()):
        raise ValueError("unexpected geometry change")
    data=bytearray(raw)
    rec=np.frombuffer(data,dtype=TYPE,count=len(y),offset=HEADER.size)
    rec["s"][:,:2]=y[:,7:9]
    rec["rgba"][:,0]=np.rint(y[:,10]*255.)
    changed=(old[:,3:7]!=y[:,3:7]).any(1)
    # Same canonical 10-bit coordinates as v5_wire.encode. Inactive bytes are untouched.
    if changed.any():
        q=y[changed,3:7].astype("d")
        if not np.allclose(np.linalg.norm(q,axis=1),1.,rtol=0.,atol=1.e-4):
            raise ValueError("rotation drift")
        k=abs(q).argmax(1)
        q*=np.sign(q[np.arange(len(q)),k,None])
        v=q[np.arange(4)[None]!=k[:,None]].reshape(-1,3)
        bits=np.rint(v*(511.*np.sqrt(2))).clip(-511,511).astype("i4")+511
        bits=bits.astype("u4")
        rec["q"][changed]=k.astype("u4")|(bits[:,0]<<2)|(bits[:,1]<<12)|(bits[:,2]<<22)
    if (rec["s"]<=0.).any() or not np.isfinite(rec["s"]).all():
        raise ArithmeticError("unrepresentable half scale")
    data[-32:]=sha256(data[:-32]).digest()
    return bytes(data)


@torch.inference_mode()
def sparse(raw,stream,k,lib,strength):
    if not strength:
        return raw
    t,_,z=stream
    cut=int.from_bytes(raw[:4],"little")+4
    banks=(raw[4:cut],raw[cut:])
    original=tuple(decode(v)for v in banks)
    pair=tuple(torch.as_tensor(x,device="cuda") for x in original)
    values=gather(torch.cat(pair),t,z,k,lib)
    pieces=[]
    for buf,g,x,v in zip(banks,original,pair,values.split([len(g)for g in pair]),strict=True):
        y=edited(x,parameters(x,v,strength),"mass").cpu().numpy()
        pieces.append(patch_shape(buf,g,y))
    return raw[:4]+b"".join(pieces)
