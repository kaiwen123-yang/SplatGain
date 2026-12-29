"""Re-optimize only where a physical back layer can sustain an opening."""
import numpy as np
import torch
from torch.nn import functional as F
from .v7_reveal import field,targets
from .v7_absorb import optical_depth
from .v7_observe import render
from .v7_bounds import separate,bounds,cost
from .v7_patch import trust


def select(obs,view,method):
    level,_,_,_,open_ray,front=targets(obs,"strict")
    pattern,paint,aligned=trust(view)
    original=open_ray
    veto=paint|pattern
    if method=="scramble":
        # Exact number of vetoed pixels per source, locations permuted within original openings.
        changed=veto.clone()
        for i in range(len(veto)):
            m=original[i]
            changed[i][m]=veto[i][m].roll(113)
        veto=changed
    if method in ("cross","fixedcross","stable","surface"):
        veto=veto|~aligned
    if method=="interval":
        veto=torch.zeros_like(veto)
    if method=="depth":
        veto=pattern
    if method=="solid":
        veto=veto|(view[...,3]>=3)
    if method=="hard":
        veto=veto|(view[...,3]>=2)|~aligned|(view[...,0]<3)
    protect=(original&veto)
    face=front|protect
    right=original&~veto
    p=obs[...,10]
    fraction=torch.where(right,p,torch.where(protect,.9,.2*(1.-p)))
    return level*(right|face),right,face,fraction*(right|face)


def loss_info(meta,level,front,far,through,keep,epsilon,minimum):
    tau,F,B,R=separate(meta,level.contiguous())
    desired=torch.where(through,far,front)
    lower,upper,yes=bounds(F,B,R,desired,epsilon,coverage=minimum)
    # High quality measurements may disagree with a faulty old conditional depth.
    # Reject a rear request if the measured rear surface is unavailable in the field.
    carve=through&yes&((R-far).abs()<epsilon)&((F-front).abs()<.09)
    valid=carve|(keep&yes)
    err=cost(tau,lower,upper,valid)
    return err,valid,carve,tau


def area(g,inv,K,H,W,labels):
    # Use exact thickness derivatives only to find splats touching accepted rear-ray hypotheses.
    y=g.detach().clone().requires_grad_(True)
    level,open_ray,_,_=labels
    mass=g.new_zeros(len(g))
    for i in range(0,len(inv),5):
        p=slice(i,i+5)
        _,_,meta=render(y,inv[p],K,H,W)
        tau,_,_,_=separate(meta,(level[p]*open_ray[p]).contiguous())
        d,=torch.autograd.grad(tau.sum(),y)
        mass+=d[:,10].abs()
    return mass>1.e-6


def adjust(g,u,ext,freeze,method):
    h=field(g,u,ext)
    if freeze is None:
        return h
    position=torch.where(freeze[:,None],g[:,:3],h[:,:3])
    scale=torch.where(freeze[:,None],g[:,7:10],h[:,7:10])
    opacity=torch.where(freeze,g[:,10],h[:,10])
    if method in ("surface","stable"):
        position=g[:,:3]
    if method=="surface":
        scale=torch.minimum(g[:,7:10],scale)
    return torch.cat([position,g[:,3:7],scale,opacity[:,None],h[:,11:]],1)


def fit(g,base,rgb,depth,k,T,obs,features,mode,steps,rate=1.):
    V=torch.linalg.inv(g.new_tensor(T))
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    x=torch.zeros((len(g),10),device=g.device,requires_grad=True)
    # Stop at the same prefix of the same camera order as the former 288-step controls.
    length=max(steps)
    rng=np.random.default_rng(9181)
    order=np.concatenate([rng.permutation(len(V))for _ in range(length*3//len(V)+1)])[:length*3]
    order=torch.tensor(order.reshape(-1,3),device=g.device)
    optimizer=torch.optim.Adam([x],lr=.034*rate,fused=True)
    extent=.6*g[:,7:10].amax(1,keepdim=True).clamp(.001,.025)
    labels=select(obs,features,mode)
    level,opened,face,weight=labels
    freeze=None
    if mode in ("lock","fixedcross","surface","stable"):
        active=area(g,V,K,*depth.shape[1:],labels)
        freeze=~active
        freeze[base:]=False
    footprint=len(g)if freeze is None else int((~freeze).sum())
    count=int(opened.sum())
    def avg(v,w):
        return (v*w).sum()/w.sum().clamp_min(1.)
    for j,idx in enumerate(order):
        optimizer.zero_grad(set_to_none=True)
        f=adjust(g,x,extent,freeze,mode)
        img,a,meta=render(f,V[idx],K,*depth.shape[1:])
        C=rgb[idx]
        d=depth[idx]
        valid=(d>=.3)&(d<=8.)
        luminance=img[...,:3]-C
        err=luminance.abs().mean(-1)
        edge=(luminance[:,1:]-luminance[:,:-1]).abs().mean()+(luminance[:,:,1:]-luminance[:,:,:-1]).abs().mean()
        appearance=1.5*err.mean()+.5*avg(err,obs[idx,:,:,9])+.25*edge
        z=img[...,3]
        near=obs[idx,:,:,0]
        far=obs[idx,:,:,1]
        passed=opened[idx]
        w=weight[idx]
        eligible=passed|face[idx]
        if mode=="veto":
            req=torch.where(passed,.045,2.8)
            optical=optical_depth(meta,level[idx],req,w/w.sum().clamp_min(1.))
            carve=passed
        else:
            tol=.035 if mode=="precise"else .075
            confidence=.75 if mode=="hard"else .55
            E,eligible,carve,_=loss_info(meta,level[idx],near,far,passed,face[idx],tol,confidence)
            optical=avg(E,w*eligible)
        truth=torch.where(carve,far,near)
        distance=(z-d).abs()
        sensor=avg(.055*torch.log1p(distance/.023)+.05*torch.sigmoid((distance-.10)/.02)+
                   .08*F.relu(.78-a[...,0]),valid&~carve)
        metric=avg(.05*torch.log1p((z-truth).abs()/.02)+.10*F.relu(.80-a[...,0]),w*eligible)
        loss=appearance+sensor+.0008*x.square().mean()+.045*optical+.70*metric
        loss.backward()
        torch.nn.utils.clip_grad_norm_([x],.2,error_if_nonfinite=True)
        if j==207:
            optimizer.param_groups[0]["lr"]=.012*rate
        optimizer.step()
        if j+1 in steps:
            yield j+1,adjust(g,x.detach(),extent,freeze,mode),float(loss.detach()),footprint,count
