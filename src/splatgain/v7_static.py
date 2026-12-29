"""Fixed-capacity reductions for repeated physical attention on a CUDA stream.

Shape padding changes the size of reductions, not the identity of their participants.
The original forward implementation stays separate for matched field evaluation.
"""
import torch
import torch.nn.functional as F
from functools import lru_cache
from .v7_ownership import grouped


@lru_cache(maxsize=32)
def constants(device,dtype):
    return tuple(torch.tensor(v,device=device,dtype=dtype)for v in
          ([0.,1.,1.,1.],[32.,32.,.15,32.],[8.,8.,6.,3.],[2.,2.,2.,.014],
          [[int(bool(s&b))for b in (1,2,4)]for s in range(8)]))


def remap(ids):
    flat=ids.reshape(-1)
    order,indices=torch.sort(flat,stable=True)
    active=torch.cat([torch.ones_like(order[:1]),(order[1:]!=order[:-1]).long()])
    rank=active.cumsum(0)-1
    result=rank.new_zeros(rank.shape).scatter_(0,indices,rank)
    # Padded entries never enter a sum, even when ID zero is active.
    reps=rank.new_zeros(rank.shape).scatter_reduce_(0,rank,order,reduce="amax",include_self=False)
    return reps,result.view_as(ids)


def exchange(query,key,value,ids,valid,pool):
    frames,pixels,heads,r=query.shape
    n=frames*pixels
    key_id=ids.reshape(-1)
    camera=torch.arange(frames,device=ids.device)[:,None].expand_as(ids).reshape(-1)
    unique,pair=remap(camera*n+key_id)
    support=valid.reshape(-1,1).float()
    count=grouped(support,pair,n)
    weight=support/count[pair].clamp_min(1.)
    Q=F.softplus(query.float()).view(n,heads,r)+.02
    K=F.softplus(key.float()).view(n,heads,r)+.02
    V=value.float().view(n,heads,-1)
    gate=(query.float().sigmoid()+key.float().sigmoid()).mean(-1).view(n,heads,1)*.5
    if pool:
        Q=Q*0.+1.
        K=K*0.+1.
    pairwise=K[...,None]*torch.cat([V*gate,torch.ones_like(gate)],-1)[:,:,None]
    moments=pairwise.flatten(1)*weight
    other=grouped(moments,key_id,n)[key_id]-grouped(moments,pair,n)[pair]
    present=(count>0).float()
    total=grouped(present,unique%n,n)[key_id]-present[pair]
    weighted=(other.view_as(pairwise)*Q[...,None]).sum(-2)
    result=weighted[...,:-1]/weighted[...,-1:].clamp_min(1.e-5)
    result=result*(total>.5)[:,:,None]*support[:,:,None]
    return result.reshape(frames,pixels,-1),total.clamp_min(0.).reshape(frames,pixels)


def compress(ids,enabled):
    # ids are in [0,n) after remap, with no repeated output address.
    return torch.arange(ids.numel(),device=ids.device),torch.where(enabled,ids,0)


def masks(x):
    return constants(x.device,x.dtype)[4]


def conditional(b,weights,x):
    """Four conditional local energies after removing the whole site from the camera.

    Each column uses the same weight state, fixed other-site pose and its own
    positive priors. The camera-only hypothesis can only exploit motion inferred
    elsewhere. A birth breaks the high-precision map association at a finite cost.
    """
    w,q,_,_,_=weights
    active,lo,ln,prec,_=constants(x.device,x.dtype)
    move=x[...,None,:]*active[:,None]
    residual=b["obs"][...,None,:]-move@b["J"].transpose(-1,-2)
    d=b["resid"][...,None]-(move*b["L"][...,None,:]).sum(-1)
    o=b["before"]
    A=b["A"];B=b["B"]
    link=prec*b["match"][...,None]
    a=(q*B.square()).sum(-1,keepdim=True)+lo+link
    f=(w*A.square()).sum(-1,keepdim=True)+ln+link
    y1=(q*B*o).sum(-1,keepdim=True)-link*d
    y2=(residual*(w*A)[...,None,:]).sum(-1)+link*d
    det=a*f-link.square()
    u=(f*y1+link*y2)/det
    v=(a*y2+link*y1)/det
    base=(w[...,None,:]*residual.square()).sum(-1)+(q*o.square()).sum(-1,keepdim=True)+link*d.square()
    cost=(base-u*y1-v*y2).clamp_min(0.)+(det/(lo*ln)).log()
    cost=cost-b["match"][...,None]*prec.log()
    return cost,u,v
