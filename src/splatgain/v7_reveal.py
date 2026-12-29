"""Test colour-conditioned recovery on the actual field. No special depth readout."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from .v7_absorb import optical_depth
from .v7_peel import pixels
from .v7_rim import unique
from .v7_observe import render


def geometry(rgb,depth,K,T,evidence,cap=6800):
    """Supply narrow foreground support. Each selected centre has an independent depth witness."""
    D=evidence[...,0]
    known=evidence[...,9]>0
    p=evidence[...,10]
    importance=(1.-p)*known*(evidence[...,2].clamp_max(6.)+.1*evidence[...,5])
    v,idx=importance.flatten(1).topk(cap,1)
    b=torch.arange(len(idx),device=idx.device)[:,None].expand_as(idx)
    take=v>.35
    b=b[take]
    i=idx[take]
    z=D.flatten(1)[b,i]
    ray=pixels(K,depth)
    w=depth.new_tensor(T)
    loc=(w[b,:3,:3]@ray[i,:,None]).squeeze(-1)*z[:,None]+w[b,:3,3]
    unit=z/np.sqrt(K[0]*K[1])
    sel=unique(loc,unit*1.25,v[take])
    c=rgb.reshape(len(rgb),-1,3)[b,i]
    q=depth.new_tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    size=unit[:,None]*depth.new_tensor([.60,.60,.26])
    a=(.4+.38*(1.-p.flatten(1)[b,i]))[:,None]
    cloud=torch.cat([loc,q[b],size,a,c],1)
    return cloud[sel]


def targets(obs,kind):
    near,far,front,rear,noise,error,first,peak,available,known,ratio,missing,relief,change=obs.unbind(-1)
    common=known.bool()
    if kind=="relative":
        floor=-F.max_pool2d(-error,9,1,4)
        rel=((peak-error)/(peak-floor+.02)).clamp(0,1)
        ratio=rel*torch.sigmoid((.12-error)/.03)
    if kind=="shuffle":
        ratio=ratio.clone()
        # Preserve per-camera prevalence and eligibility, move the vote within the same camera.
        for i in range(len(ratio)):
            selected=common[i]
            ratio[i][selected]=ratio[i][selected].roll(71)
    back=common&(ratio>.58)
    face=common&(ratio<.19)
    if kind=="strict":
        back&=(rear>=3)&(front>=2)&(noise<.032)&(ratio>.72)
    if kind=="all":
        back=common
        face=face&False
    cut=near+.55*(far-near)
    request=torch.where(back,.045,2.8)
    certainty=torch.where(back,ratio,.18*(1.-ratio))*(back|face)
    z=torch.where(back,far,near)
    return cut,request,certainty,z,back,face


def field(g,state,extent):
    d=state.tanh()
    local=g[:,:3]+extent*d[:,:3]
    scale=g[:,7:10]*torch.exp(1.45*d[:,3:6])
    # Allow opening a formerly saturated stack while keeping the initial amplitudes.
    alpha=(torch.logit(g[:,10:11].clamp(.0001,.9999))+10.*d[:,6:7]).sigmoid()
    color=(g[:,11:]+.4*d[:,7:]).clamp(0.,1.)
    return torch.cat([local,g[:,3:7],scale,alpha,color],1)


def fit(g,rgb,depth,k,T,obs,kind,steps):
    V=torch.linalg.inv(g.new_tensor(T))
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    x=torch.zeros((len(g),10),device=g.device,requires_grad=True)
    optimizer=torch.optim.Adam([x],lr=.034,fused=True)
    rng=np.random.default_rng(9181)
    length=max(steps)
    seq=np.concatenate([rng.permutation(len(V))for _ in range(length*3//len(V)+1)])[:length*3]
    order=torch.tensor(seq,device=g.device).reshape(-1,3)
    extent=.60*g[:,7:10].amax(1,keepdim=True).clamp(.001,.025)
    labels=targets(obs,kind)
    def avg(v,w):
        return (v*w).sum()/w.sum().clamp_min(1.)
    for j,idx in enumerate(order):
        optimizer.zero_grad(set_to_none=True)
        f=field(g,x,extent)
        rendered,a,meta=render(f,V[idx],K,*depth.shape[-2:])
        C=rgb[idx]
        d=depth[idx]
        valid=(d>=.30)&(d<=8.)
        limit,ask,w,target,rear,front=[v[idx]for v in labels]
        color=rendered[...,:3]-C
        err=color.abs().mean(-1)
        edge=(color[:,1:]-color[:,:-1]).abs().mean()+(color[:,:,1:]-color[:,:,:-1]).abs().mean()
        rgb_loss=1.50*err.mean()+.5*avg(err,obs[idx,:,:,9])+.25*edge
        z=rendered[...,3]
        mask=(~rear) if kind not in ("rgbd","pure") else torch.ones_like(valid)
        distance=(z-d).abs()
        sensor=avg(.055*torch.log1p(distance/.023)+.05*torch.sigmoid((distance-.10)/.02)+
                   .08*F.relu(.78-a[...,0]),valid&mask)
        loss=rgb_loss+sensor+.0008*x.square().mean()
        if kind not in ("rgbd","pure","thickness"):
            loss=loss+.7*avg(.05*torch.log1p((z-target).abs()/.02)+.1*F.relu(.80-a[...,0]),w)
        if kind not in ("rgbd","pure","redepth"):
            strength=.045 if kind!="force"else .15
            loss=loss+strength*optical_depth(meta,limit,ask,w/w.sum().clamp_min(1.))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([x],.2,error_if_nonfinite=True)
        if j==int(.72*length):
            optimizer.param_groups[0]["lr"]=.012
        optimizer.step()
        if j+1 in steps:
            yield j+1,field(g,x.detach(),extent),float(loss.detach())
