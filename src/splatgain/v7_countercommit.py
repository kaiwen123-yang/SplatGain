"""Ablate an unconditional opacity floor and location while preserving physical addresses and budget."""
import numpy as np
import torch
from .v7_barrier import replace_opacity
from .v7_lock import opacity
from .v5_wire import decode,encode
from .v7_aperture_action import shift,retire,birth
from .v7_replenish import insert
from scipy.spatial.transform import Rotation


def continuous(b,decision,k,M,width,cap=192):
    # Identical masks and ordering to birth(), with the final opacity floor removed.
    p=b["levels"].float()
    posterior=decision["layer"].softmax(-1)
    amount=decision["birth"].clamp(0.,1.)
    cause=decision["cause"].softmax(-1)[...,3]
    rear=(posterior[...,1]>posterior[...,0]*1.8)&(p[...,5]>.25)
    z=torch.where(rear,p[...,5],p[...,2])
    obs=b["views"].float()
    chosen=torch.where(rear[...,None,None],obs[...,27:54],obs[...,:27])
    matches=(chosen[...,1]>.5)&(chosen[...,2].abs()<1.75)
    rgb=(chosen[...,9:12]*matches[...,None]).sum(-2)/matches.sum(-1,keepdim=True).clamp_min(1.)
    confidence=torch.where(rear,posterior[...,1],posterior[...,0])
    before=b["render"].float()
    needed=(before[...,3]-z>.07)|(before[...,4]<.60)
    approved=(matches.sum(-1)>=2)&(z>=.30)&(z<=8.)&needed&(confidence>.35)&(amount>.015)
    w=(.3+.7*cause)*confidence*amount*approved
    best,idx=w.flatten(1).topk(min(cap,w[0].numel()),1)
    take=best>.006
    frame=torch.arange(len(p),device=p.device)[:,None].expand_as(idx)[take]
    ids=idx[take]
    pixels=b["px"].flatten(1)[frame,ids]
    depth=z.flatten(1)[frame,ids]
    color=rgb.flatten(1,2)[frame,ids]
    alpha=amount.flatten(1)[frame,ids].clamp_max(.83)
    rotation=p.new_tensor(Rotation.from_matrix(M[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    return insert(frame,pixels//width,pixels%width,depth,color,rotation,k,p.new_tensor(M),.74,alpha,best[take])


def rearrange(code,proposal,old):
    """Preserve each initial 8-bit peak stratum and the signed histogram, including idle atoms."""
    x=opacity(code)
    y=opacity(proposal)
    if not 0<old<=len(x)or len(x)!=len(y)or replace_opacity(code,y)!=proposal:
        raise ValueError("mismatched basis")
    result=y.copy()
    stratum=x.astype(int)+256*(np.arange(len(x))>=old)
    order=np.argsort(stratum,kind="stable")
    boundaries=np.r_[0,np.flatnonzero(np.diff(stratum[order]))+1,len(x)]
    for first,end in zip(boundaries[:-1],boundaries[1:],strict=True):
        ids=order[first:end]
        result[ids]=y[np.roll(ids,len(ids)//2)]
    return replace_opacity(code,result)


def commit(raw,g,b,answer,k,T,h,w,*,controls):
    if min(h,w)<8 or len(opacity(raw))!=len(g):
        raise ValueError("invalid sensor or field size")
    P=shift(T,answer["pose"])
    old=retire(g,b,answer)
    new=continuous(b,answer,k,P,w)
    x=encode(torch.cat([old,new]).cpu().numpy())
    if not controls:
        return x
    standard=birth(b,answer,k,P,h,w)
    assert torch.equal(new[:,:10],standard[:,:10])and torch.equal(new[:,11:],standard[:,11:])
    assert torch.allclose(standard[:,10],new[:,10].clamp_min(.22))
    alpha=opacity(x)
    alpha[:len(g)]=opacity(raw)
    alpha[len(g):]=0
    empty=replace_opacity(x,alpha)
    direct=encode(torch.cat([old,standard]).cpu().numpy())
    return dict(flex=x,direct=direct,empty=empty,swapped=rearrange(empty,x,len(g)))


def audit(blobs,n):
    ref=blobs["empty"]
    before=opacity(ref)
    assert len(before)>=n and (before[n:]==0).all()
    for k in ("flex","direct","swapped"):
        x=blobs[k]
        assert replace_opacity(ref,opacity(x))==x
    f=opacity(blobs["flex"]);d=opacity(blobs["direct"])
    assert (f[:n]==d[:n]).all()and (f[n:]<=d[n:]).all()
    assert rearrange(ref,blobs["flex"],n)==blobs["swapped"]
    left=f.astype(int)-before
    right=opacity(blobs["swapped"]).astype(int)-before
    assert np.array_equal(np.bincount(left+255,minlength=511),np.bincount(right+255,minlength=511))
    assert len(decode(ref))==len(f)
