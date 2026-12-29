"""Controlled inverse rendering of a delivered field, using writing RGB-D only."""
import numpy as np
import torch
from torch.nn import functional as F
from .v7_observe import render


def weights(c,d):
    ok=(d>=.3)&(d<=8.)
    core=ok.float()
    edge=torch.zeros_like(d)
    ahead=torch.zeros_like(d)
    behind=torch.zeros_like(d)
    change=torch.zeros_like(d)
    for step in (-3,3):
        for axis in (1,2):
            z=d.roll(step,axis)
            color=c.roll(step,axis)
            region=ok.roll(step,axis)
            ahead+=ok&region&(z>d+.10)
            behind+=ok&region&(z<d-.10)
            edge+=ok&~region
            change+=(c-color).abs().mean(-1)
    for v in (ahead,behind,change,edge):
        v[:,:3]=0;v[:,-3:]=0;v[:,:,:3]=0;v[:,:,-3:]=0
    bound=(ahead+behind+.4*edge).clamp_max(1.)
    contrast=(change*3.).clamp_max(1.)
    # Trust the measured surface away from discontinuities, colour throughout the image.
    return core,bound,ahead.clamp_max(1.),behind.clamp_max(1.),contrast


def objective(image,a,c,d,kind):
    opacity=a[...,0]
    pred=image[...,3]
    rgb=image[...,:3]
    residual=pred-d
    mask,edge,above,below,texture=weights(c,d)
    color=(rgb-c).abs().mean(-1)
    def avg(x,w):
        return (x*w).sum()/w.sum().clamp_min(1.)
    if kind=="rgb":
        return color.mean()
    if kind=="basic":
        return color.mean()+avg(residual.abs().clamp_max(.4)+.1*(1.-opacity),mask)
    # Three-dimensional depth only at valid sensor positions. No interpolation through holes.
    e=residual.abs()
    metric=.065*torch.log1p(e/.035)+.04*torch.sigmoid((e-.10)/.018)+.05*F.relu(.77-opacity)
    loss=avg(metric,mask*(1.-.4*edge))+1.6*color.mean()+.22*avg(color,texture)
    if kind!="all":
        weight=edge if kind!="contrast"else texture
        dx=rgb[:,1:]-rgb[:,:-1]-c[:,1:]+c[:,:-1]
        dy=rgb[:,:,1:]-rgb[:,:,:-1]-c[:,:,1:]+c[:,:,:-1]
        sharp=(dx.abs().mean()+dy.abs().mean())*.5
        loss=loss+.28*avg(color,weight)+.65*sharp+.20*avg(metric,above+below)
    if kind in ("free","accent"):
        # The free-space side should not drag the front toward the measured background.
        loss=loss+.22*avg(F.softplus((-residual-.04)*12)/12.,below)
    return loss


def decode_state(g,state,kind,scale):
    delta=state.tanh()
    rgb=(g[:,11:]+.22*delta[:,:3]).clamp(0,1)
    if kind=="rgb":
        return torch.cat([g[:,:11],rgb],1)
    p=g[:,:3]+scale*delta[:,3:6]*.85
    coeff=g[:,7:10]*torch.exp(.82*delta[:,6:9])
    gain=g[:,10:11]
    a=(gain+.95*gain*(1-gain)*delta[:,9:10]*1.7).clamp(.0,.999)
    if kind=="static":
        p=g[:,:3]
    return torch.cat([p,g[:,3:7],coeff,a,rgb],1)


def adjust(g,c,z,k,T,kind,steps,save_at):
    import gsplat
    assert len(g)>0
    g=g.detach()
    rgb=g.new_tensor(np.ascontiguousarray(c))
    rgb/=255.
    d=g.new_tensor(z.astype("f")/5000.)
    V=torch.linalg.inv(g.new_tensor(T))
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]])
    scale=g[:,7:10].amax(-1,keepdim=True).clamp(.0008,.06)
    state=torch.zeros((len(g),10),device=g.device,requires_grad=True)
    optim=torch.optim.Adam([state],lr=.075,fused=True)
    rng=np.random.default_rng(321)
    idx=np.concatenate([rng.permutation(len(T))for _ in range(1+steps*3//len(T))])[:steps*3]
    idx=torch.tensor(idx.reshape(-1,3),device=g.device)
    values=[]
    for j in range(steps):
        optim.zero_grad(set_to_none=True)
        planes=decode_state(g,state,kind,scale)
        view=idx[j]
        I,alpha,meta=render(planes,V[view],K,z.shape[1],z.shape[2])
        loss=objective(I,alpha,rgb[view],d[view],kind)+.001*state.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([state],.1,error_if_nonfinite=True)
        if j==int(steps*.75):
            optim.param_groups[0]["lr"]=.025
        optim.step()
        if j+1 in save_at:
            result=decode_state(g,state.detach(),kind,scale)
            if kind=="accent":
                r=result.clone()
                r[:,7:10]*=.82
                r[:,10]=(r[:,10]*1.25).clamp_max(.99)
                result=r
            values.append((j+1,result,float(loss.detach())))
    return values
