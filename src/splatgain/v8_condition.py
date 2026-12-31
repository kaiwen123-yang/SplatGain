"""Gather competing rays on a field that has already paid the cost of free-space conflicts."""
import numpy as np
import torch
from .v5_wire import encode,decode
from .v8_finish import sealed
from .v8_clear import measure,update
from .v8_groups import pack,proposals
from .v8_sparse import attach


def reduce_grid(c,z,k):
    # Match the explicit single sample selected by the mapping front end, not a resized RGB-D image.
    fx,fy,cx,cy=k
    return (np.ascontiguousarray(c[:,1::4,1::4]),np.ascontiguousarray(z[:,1::4,1::4]),
            (fx/4.,fy/4.,(cx-1.)/4.,(cy-1.)/4.))


def guard(pair,k,poses,z,c,library,threads):
    raw=tuple(encode(g)for g in pair)
    decoded=tuple(decode(v)for v in raw)
    evidence=measure(decoded,k,poses,z,c,library,workers=threads)
    after=tuple(sealed(v,update(g,b,"guard"))for v,g,b in zip(raw,decoded,evidence,strict=True))
    return after,evidence


def statistics(e):
    """Counts are from all source views. Occlusions do not vote against support."""
    yes,no,hidden,through,mass=e[:,:5].unbind(1)
    total=yes+no+1.
    conflict=(.25*no+.75*through)/total
    reliable=yes/total
    x=e[:,12]/(e[:,11]+2.)
    y=e[:,14]/(e[:,13]+2.)
    obs=total.log()/5.
    scatter=e[:,15]/(mass+1.)/.06
    return torch.stack([reliable,conflict,x,y,obs,scatter],-1)


def selected(poses,c,z,ix,device,labels=None):
    t=torch.as_tensor(np.ascontiguousarray(poses[ix]),dtype=torch.float32,device=device)
    rgb=torch.as_tensor(np.ascontiguousarray(c[ix]),dtype=torch.uint8,device=device)
    d=torch.as_tensor(np.ascontiguousarray(z[ix]),device=device,dtype=torch.float32)
    mm=torch.where((d>=1500)&(d<=40000),(d*.2).round(),0.).int()
    if labels is None:
        tags=np.arange(len(t))>=len(t)//2
    else:
        tags=labels[ix]
    groups=torch.as_tensor(tags,device=device,dtype=torch.long)
    return t,mm,rgb,groups


@torch.no_grad()
def condition(old,c,z,k,poses,library,*,device="cuda",threads=3,new=None,labels=None,group=True):
    """Input depths are in 1/5000 m. Construct all choices before any extra camera is opened."""
    if not (len(c)==len(z)==len(poses)>=8 and z.dtype==np.uint16 and c.dtype==np.uint8):
        raise ValueError("expected at least eight aligned writing frames")
    ix=np.linspace(0,len(c)-1,min(16,len(c))).round().astype(int)
    t,d,rgb,tag=selected(poses,c,z,ix,device,labels)
    if new is None:
        new=proposals(t,k,d,rgb,int(.65*len(old))).cpu().numpy()
    base,raw=guard((old,new),k,poses,z,c,library,threads)
    if not group:
        return base,None
    pair=tuple(torch.as_tensor(decode(a),device=device)for a in base)
    packet=pack(*pair,None,None,t,k,d,rgb,cap=8,tile=4)
    attach(pair,packet,t,k,d,rgb,tag)
    values=[]
    for i,e in enumerate(raw):
        data=statistics(torch.as_tensor(e,device=device))
        values.append(data[packet["ids"][...,i]])
    packet["observed"]=torch.stack(values,2)
    if not torch.isfinite(packet["observed"]).all() or packet["x"].shape[-1]!=48:
        raise ValueError("unexpected support evidence")
    return base,packet
