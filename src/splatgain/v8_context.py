"""Optional support refinement before a directional colour refit and a compact angular background."""
import numpy as np
import torch
from .v5_wire import decode
from .v8_unranged import SIDE,CELLS,SIZE,MAGIC,PRIOR,solve,encode,unpack,decode_bytes
from .v8_support import gather,parameters,edited,rewrite


def means(stream,intrinsic):
    """Only failed depth measurements enter the table. No query camera or RGB is retained."""
    t,rgb,z=stream
    fx,fy,cx,cy=intrinsic
    if z.ndim!=3 or rgb.shape!=(*z.shape,3) or t.shape!=(len(z),4,4):
        raise ValueError("unmatched colour input")
    h,w=z.shape[1:]
    y,x=np.indices((h,w),dtype=np.float32)
    rays=np.stack([(x-cx)/fx,(y-cy)/fy,np.ones_like(x)],-1).reshape(-1,3)
    total=np.zeros((CELLS,4),dtype=np.float64)
    for T,c,d in zip(t,rgb,z,strict=True):
        unmeasured=np.flatnonzero((d<1500)|(d>40000))
        if not len(unmeasured):
            continue
        direction=rays[unmeasured]@T[:3,:3].astype("f").T
        major=np.abs(direction).argmax(1)
        ix=np.arange(len(major))
        a=direction[ix,major]
        face=major*2+(a<0)
        def bin_id(k):
            u=direction[ix,(major+k)%3]/np.abs(a)
            return ((u+1.)*(SIDE*.5)).astype(np.int64).clip(0,SIDE-1)
        key=(face*SIDE+bin_id(1))*SIDE+bin_id(2)
        total[:,0]+=np.bincount(key,minlength=CELLS)
        values=c.reshape(-1,3)[unmeasured]
        for k in range(3):
            total[:,k+1]+=np.bincount(key,weights=values[:,k],minlength=CELLS)
    total[:,1:]=total[:,1:]/255.-PRIOR*total[:,:1]
    return encode(solve(torch.from_numpy(total)))


@torch.inference_mode()
def reshape(raw,stream,k,lib,strength):
    if strength==0.:
        return raw
    t,_,z=stream
    cut=int.from_bytes(raw[:4],"little")+4
    pair=tuple(torch.as_tensor(decode(buf),device="cuda")for buf in (raw[4:cut],raw[cut:]))
    values=gather(torch.cat(pair),t,z,k,lib)
    out=[edited(g,parameters(g,v,strength),"mass").cpu().numpy()
         for g,v in zip(pair,values.split([len(g)for g in pair]),strict=True)]
    field,clipped=rewrite(raw,out,directional=False)
    if clipped:
        raise ArithmeticError("a pure shape update changed a position")
    return field


def split(buf,device):
    if buf[:8]!=MAGIC or len(buf)<SIZE+8 or buf[SIZE:SIZE+8]!=b"SG8DIR01":
        raise ValueError("expected a signed angular table followed by a directional map")
    return buf[SIZE:],decode_bytes(unpack(buf[:SIZE],device)).float()
