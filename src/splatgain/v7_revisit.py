"""Decide at the overlap of camera groups and before/after optical contexts, one signed edit per slot."""
import torch
import numpy as np
from .v7_marginal import invoke
from .v7_replenish import camera
from .v7_observe import render
from .v7_barrier import replace_opacity
from .v7_arbitrate import measures,permutation
from .v5_wire import decode


def target(initial,raised,protected,n):
    if len(initial)!=len(raised)or len(protected)<n or n<1:
        raise ValueError("incompatible input lengths")
    change=raised.copy()
    lower=protected[:n]<initial[:n]
    change[:n][lower]=protected[:n][lower]
    return change


def collect(code,x,y,k,T,d,rgb,fold):
    g=torch.tensor(decode(code),device=d.device)
    n=len(g)
    K,V=camera(k,T,g)
    owners=torch.full((n,),-1,dtype=torch.int32,device=g.device)
    a=g.clone()
    b=g.clone()
    a[:,10]=x.float()/255.
    b[:,10]=y.float()/255.
    g[:,10]=torch.maximum(a[:,10],b[:,10])
    before=a[:,10].contiguous()
    after=b[:,10].contiguous()
    stats=g.new_zeros(2,2,n,18)
    for j in (0,1):
        ids=torch.tensor(np.flatnonzero(fold==j),device=d.device)
        if not len(ids):
            raise ValueError("empty corroboration group")
        for sl in ids.split(4):
            _,_,meta=render(g,V[sl],K,*d.shape[1:])
            z=d[sl].contiguous()
            c=rgb[sl].contiguous()
            invoke(a,after,n,owners,z,c,meta,stats[j,0],0,1)
            invoke(b,before,n,owners,z,c,meta,stats[j,1],0,1)
    assert torch.all(torch.isfinite(stats))
    return stats


def decide(stats,x,y,n):
    gain,cost,features=measures(stats[:,None])
    gain=gain[:,0];cost=cost[:,0]
    data=features[:,0]
    clear=data[...,10]
    new=data[...,11]
    lost=data[...,9]
    damage=data[...,7]
    healed=data[...,6]
    delta=gain-cost+.32*clear-.60*new-.75*lost-.45*damage
    valid=data[...,16]>.005
    visible=valid.any(1)
    all_groups=visible.all(0)
    net=delta.sum((0,1))
    safe=delta.sum(1).amin(0)>=0.
    joint=(delta.sum(0).amin(0)>=0.)&safe&(net>.002)
    robust=(delta.amin((0,1))>=0.)&all_groups&(net>.01)
    consistent=joint&all_groups
    supported=(data[...,14].sum((0,1))>2.*data[...,15].sum((0,1)))
    legitimate=clear.sum((0,1))>new.sum((0,1))
    reached=(data[...,8].sum((0,1))>0.)
    acceptable=(lost.sum((0,1))==0.)&(healed.sum((0,1))>=damage.sum((0,1)))
    veto=(damage.sum((0,1))==0.)&(new.sum((0,1))==0.)&(lost.sum((0,1))==0.)
    older=torch.arange(len(x),device=x.device)<n
    up=y>x
    down=y<x
    repair=up&reached&supported&acceptable
    shrink=down&legitimate&acceptable
    direction=(up&supported)|shrink
    allowed=consistent&direction
    best=allowed|repair
    proposal=torch.where(up,torch.ones_like(net),.25*torch.ones_like(net))
    vote=(gain.sum((0,1))+.005)/(gain.sum((0,1))+cost.sum((0,1))+.015)
    weight=(1.5*vote-.57).clamp(0.,1.)
    return dict(down=down,up=up,both=y!=x,pooled=net>0.,agreement=joint,supported=allowed,
                robust=robust&direction,safe=best,only_fix=repair,focus=shrink&consistent|repair,
                old=best&older,clean=best&veto,weak=best*proposal,front=best&(~up|veto),
                light=weight*best,swapped=permutation(best,x,y))


def apply(code,x,y,dose):
    value=x.float()+dose*(y.float()-x.float())
    return replace_opacity(code,value.round().clamp(0.,255.).byte().cpu().numpy())
