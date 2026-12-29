"""Short joint readjustment. Preserve the source surface only when depth AND appearance agree."""
import numpy as np
import torch
from torch.nn import functional as F
from .v7_reveal import field,targets
from .v7_bounds import separate,bounds
from .v7_absorb import optical_depth
from .v7_observe import render
from .v7_replenish import camera


def retained(image,alpha,depth,colour,rear):
    valid=(depth>=.3)&(depth<=8.)
    close=(image[...,3]-depth).abs()<.032
    photo=(image[...,:3]-colour).abs().mean(-1)<.075
    return valid&close&photo&(alpha>.65)&~rear


def requests(F0,B,R,target,rear,face):
    lo,hi,ok=bounds(F0,B,R,target,.055,coverage=.62)
    reliable=ok&((rear&((R-target).abs()<.075))|(face&((F0-target).abs()<.075)))
    # The kernel interprets [0,1) as an upper bound, [1,infinity) as a lower bound.
    upper=torch.where(reliable,.85*hi.clamp(0.,.85),torch.full_like(hi,.045))
    lower=torch.where(reliable,(1.1*lo).clamp(1.,5.),torch.full_like(lo,2.8))
    return torch.where(rear,upper,lower)


def fit(g,anchor,rgb,d,k,T,obs,steps,*,preserve=True):
    K,V=camera(k,T,g)
    rng=np.random.default_rng(9181)
    count=max(steps)
    seq=np.concatenate([rng.permutation(len(V))for _ in range(count*3//len(V)+1)])[:count*3]
    order=torch.tensor(seq,device=g.device).reshape(-1,3)
    labels=targets(obs,"strict")
    bank=[]
    with torch.no_grad():
        for i in range(0,len(V),3):
            sl=slice(i,i+3)
            image,alpha,_=render(anchor,V[sl],K,*d.shape[-2:])
            bank.append(retained(image,alpha[...,0],d[sl],rgb[sl],labels[4][sl]))
        stable=torch.cat(bank)
    state=g.new_zeros(len(g),10,requires_grad=True)
    optimizer=torch.optim.Adam([state],lr=.032,fused=True)
    extent=.60*g[:,7:10].amax(1,keepdim=True).clamp(.001,.025)
    def avg(v,w):
        return (v*w).sum()/w.sum().clamp_min(1.)
    def sample():
        x=field(g,state,extent)
        return torch.where(g[:,10:11]>0.,x,g)
    for j,ids in enumerate(order):
        optimizer.zero_grad(set_to_none=True)
        cloud=sample()
        img,a,meta=render(cloud,V[ids],K,*d.shape[-2:])
        alpha=a[...,0]
        z=img[...,3]
        delta=img[...,:3]-rgb[ids]
        error=delta.abs().mean(-1)
        edge=(delta[:,1:]-delta[:,:-1]).abs().mean()+(delta[:,:,1:]-delta[:,:,:-1]).abs().mean()
        colour=1.5*error.mean()+.5*avg(error,obs[ids,...,9])+.25*edge
        limit,fixed,wanted,y,rear,face=[v[ids]for v in labels]
        known=(d[ids]>=.30)&(d[ids]<=8.)&~rear
        diff=(z-d[ids]).abs()
        depth=avg(.055*torch.log1p(diff/.023)+.05*torch.sigmoid((diff-.10)/.02)+
                  .08*F.relu(.78-alpha),known)
        branch=avg(.05*torch.log1p((z-y).abs()/.02)+.1*F.relu(.80-alpha),wanted)
        with torch.no_grad():
            _,F0,B,R=separate(meta,limit)
            ask=requests(F0,B,R,y,rear,face)
        ray=optical_depth(meta,limit,ask,wanted/wanted.sum().clamp_min(1.))
        loss=colour+depth+.0008*state.square().mean()+.7*branch+.045*ray
        if preserve:
            risk=.085*F.relu(.71-alpha)+.055*torch.log1p(F.relu(diff-.023)/.02)+.08*torch.sigmoid((diff-.09)/.02)
            loss=loss+.65*avg(risk,stable[ids])+.17*avg(risk,stable[ids]&face)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([state],.2,error_if_nonfinite=True)
        if j==int(.72*count):
            optimizer.param_groups[0]["lr"]=.012
        optimizer.step()
        if j+1 in steps:
            yield j+1,sample().detach(),float(loss.detach())
