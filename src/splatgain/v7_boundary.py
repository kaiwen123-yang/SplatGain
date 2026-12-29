"""Joint colour and depth layers on a fixed visible-surface proposal set."""
import numpy as np
import torch
from torch.nn import functional as F
from .v7_layers import layer_score
from .v7_observe import render
from .v7_refit import weights
from .v7_rim import details,refine
from .v6_budget import evidence


def propose(c,z,k,T,initial,cap=14000):
    p,stats,mask=details(c,z,k,T,cap=cap,voxel=1.25)
    ok,neg,free,side,span,rgb,_=stats.unbind(-1)
    # Include partially measured and one-sided foreground. No segmentation input.
    reliable=(ok>=3)&(free<.5)&(span>.007)&(rgb<.16)
    p=p[reliable]
    stats=evidence(initial,z,k,T)
    cut=refine(initial,stats,2.6,.015)
    return p,cut


def parameterize(g,state,extent,kind):
    d=state.tanh()
    rgb=(g[:,11:]+.35*d[:,7:]).clamp(0,1)
    sigma=g[:,7:10]*torch.exp(1.12*d[:,3:6])
    scale=extent*.35 if kind=="rigid" else extent
    p=g[:,:3]+scale*d[:,:3]
    # Continuous log-odds updates, including very opaque and almost empty cells.
    opacity=(torch.logit(g[:,10:11].clamp(.001,.999))+d[:,6:7]*3.5).sigmoid()
    return torch.cat([p,g[:,3:7],sigma,opacity,rgb],1)


def fit(g,c,z,k,T,kind,steps,seed=881):
    rgb=g.new_tensor(np.ascontiguousarray(c)).div_(255.)
    d=g.new_tensor(z.astype("f")/5000.)
    V=torch.linalg.inv(g.new_tensor(T))
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]])
    state=torch.zeros((len(g),10),device=g.device,requires_grad=True)
    opt=torch.optim.Adam([state],lr=.045,fused=True)
    rng=np.random.default_rng(seed)
    n=max(steps)
    order=torch.tensor(np.concatenate([rng.permutation(len(V))for i in range(n*3//len(V)+1)])[:n*3].reshape(n,3),
                       device=g.device)
    mask,edge,front,back,contrast=weights(rgb,d)
    trust=mask*(1.-edge*.65)
    spatial=1+2*contrast+edge*2
    extent=g[:,7:10].amax(1,keepdim=True).clamp(.001,.025)*.55
    outputs=[]
    def avg(v,w):
        return (v*w).sum()/w.sum().clamp_min(1.)
    for j,batch in enumerate(order):
        opt.zero_grad(set_to_none=True)
        f=parameterize(g,state,extent,kind)
        I,alpha,meta=render(f,V[batch],K,d.size(-2),d.size(-1))
        C=rgb[batch];Z=d[batch]
        color=I[...,:3]-C
        a=alpha[...,0]
        error=(I[...,3]-Z).abs()
        correct=.04*torch.log1p(error/.02)+.06*torch.sigmoid((error-.02)/.006)+.04*torch.sigmoid((error-.10)/.02)
        good=trust[batch]
        radiance=avg(color.abs().mean(-1),spatial[batch])
        structure=((color[:,1:]-color[:,:-1]).abs().mean()+(color[:,:,1:]-color[:,:,:-1]).abs().mean())*.5
        metric=avg(correct+.12*F.relu(.78-a),good)
        cost=1.4*radiance+.50*structure+metric+.001*state.square().mean()
        if kind!="mean":
            # Avoid treating unmeasured silhouette regions as occupied or empty.
            # A missing return contributes appearance agreement, not a depth value.
            w=(mask[batch]+(1-mask[batch])*.3)*spatial[batch]
            sharp=1.2 if kind=="rigid" else .8 if kind=="balanced" else .10
            beta=.9 if kind=="appearance" else .4
            shape=layer_score(meta,f[:,11:],Z,C,w/w.sum().clamp_min(1.),coupling=beta,sharp=sharp)
            cost=cost+.055*shape
        cost.backward()
        torch.nn.utils.clip_grad_norm_([state],.2,error_if_nonfinite=True)
        if j==int(n*.7):
            opt.param_groups[0]["lr"]=.02
        opt.step()
        if j+1 in steps:
            outputs.append((j+1,parameterize(g,state.detach(),extent,kind),float(cost.detach())))
    return outputs
