"""Score each peak twice, before the rest of the edits and after their collective application."""
import torch
import numpy as np
from .v7_observe import render
from .v7_marginal import invoke
from .v7_replenish import camera
from .v7_barrier import replace_opacity,interval
from .v5_wire import decode


def paired(code,start,target,k,T,d,rgb,ev):
    cloud=torch.tensor(decode(code),device=d.device)
    n=len(cloud)
    K,V=camera(k,T,cloud)
    before=cloud.clone()
    after=cloud.clone()
    before[:,10]=torch.as_tensor(start,device=d.device)/255.
    after[:,10]=torch.as_tensor(target,device=d.device)/255.
    cloud[:,10]=torch.maximum(before[:,10],after[:,10])
    owners=torch.full((n,),-1,device=d.device,dtype=torch.int32)
    final=after[:,10].contiguous()
    initial=before[:,10].contiguous()
    stats=cloud.new_zeros(2,2,2,n,18)
    for j in range(0,len(T),4):
        sl=slice(j,j+4)
        sensor=d[sl]
        values=ev[sl].float()
        rear=(values[...,9]>.5)&(values[...,10]>.72)&(values[...,3]>=3)&(values[...,2]>=2)&(values[...,4]<.032)
        foreground=(values[...,9]>.5)&(values[...,10]<.16)&(values[...,2]>=3)
        alternate=torch.where(rear,values[...,1],torch.where(foreground,values[...,0],sensor))
        _,_,meta=render(cloud,V[sl],K,*d.shape[-2:])
        # Use the same support for both signed tests and for the two observation models.
        parity=(torch.arange(len(sensor),device=d.device)+j)%2
        for b in range(2):
            for m,z in enumerate((sensor,alternate)):
                reference=torch.where((parity==b)[:,None,None],z,0.).contiguous()
                invoke(before,final,n,owners,reference,rgb[sl],meta,stats[b,m,0],j,1)
                invoke(after,initial,n,owners,reference,rgb[sl],meta,stats[b,m,1],j,1)
    assert stats.isfinite().all()
    return stats


def measures(q):
    # Each component has gain and harm channels, measured with and without all the other proposals.
    forward,back=q.unbind(2)
    reverse=back.clone()
    reverse[...,:14]=back[...,:14].reshape(*back.shape[:-1],7,2).flip(-1).flatten(-2)
    x=torch.stack([forward,reverse],2)
    p,n,fill,hole,better,worse,fix,breaks,added,lost,relief,close,bright,fade=x[...,:14].unbind(-1)
    gain=p+.20*fill+1.75*better+.5*fix+.4*added+.12*relief+.4*bright
    cost=n+1.4*hole+1.8*worse+.8*breaks+1.6*lost+.30*close+.65*fade
    return gain,cost,x


def decisions(stats,start,target):
    gain,cost,x=measures(stats)
    net=gain-cost
    # Dimensions are observation group, measurement type, pre/post and physical address.
    raw=net[:,0].sum((0,1))
    sensed=net[:,1].sum((0,1))
    left=net[:,1,0].sum(0)
    right=net[:,1,1].sum(0)
    independent=net[:,1].sum(1)
    pair=(left>=0.)&(right>=0.)&(sensed>0.)
    mass=x[:,1].sum((0,1))
    clear=(mass[:,10]>=mass[:,11])&(mass[:,6]>=mass[:,7])
    safe=(mass[:,9]==0)&(mass[:,7]==0)
    known=(independent>=0.).all(0)
    conditional=(mass[:,15]>.35*mass[:,14])&(mass[:,12]>mass[:,13])
    rising=target>start
    protected=(known&clear&pair)&(rising|safe|conditional)
    shots=gain[:,1].sum((0,1))
    harms=cost[:,1].sum((0,1))
    fractional=((shots+.005)/(shots+harms+.02)*1.7-.68).clamp(0.,1.)
    fresh=mass[:,8]>mass[:,9]
    choice=protected|(fresh&pair&rising)
    allowed=(sensed>0.)&(raw>=0.)
    return dict(sensed=(sensed>0.),raw=raw>0.,before=left>0.,after=right>0.,paired=pair,
        dual=allowed,conservative=protected,cover=choice,soft=fractional,
        raise_only=rising,reduce_only=~rising,dual_raise=rising&allowed,
        selective=rising|protected,openings=rising|(pair&conditional),light=choice.float()*.45)


def permutation(mask,start,target):
    change=target.long()-start.long()
    order=change.argsort(stable=True)
    key=change[order]
    lo=torch.searchsorted(key,key)
    length=torch.searchsorted(key,key,right=True)-lo
    i=torch.arange(len(key),device=mask.device)
    src=lo+(i-lo+length//2)%length
    return torch.empty_like(mask).scatter_(0,order,mask[order[src]])


def save(code,start,target,flags):
    values=(start.float()+(target.float()-start.float())*flags).round().byte()
    return replace_opacity(code,values.cpu().numpy())


def protected(code,start,actual,k,T,d):
    envelope=np.maximum(start,actual)
    maximum=replace_opacity(code,envelope)
    response=interval(maximum,start,actual,k,T,d,modes=("coverage",),batch=4)
    return replace_opacity(code,response["coverage"][0])
