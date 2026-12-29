"""Support the rear surface and measured holes with independently corroborated world samples."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .v7_peel import cameras,pixels
from .v7_rim import unique,multiview
from .v7_observe import render
from .v7_interval import select
from .v7_bounds import separate


def camera(k,T,g):
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    return K,torch.linalg.inv(g.new_tensor(T))


def insert(ids,y,x,z,color,rot,k,poses,width,alpha,quality):
    unit=z/float(np.sqrt(k[0]*k[1]))
    r=torch.stack([(x-k[2])/k[0],(y-k[3])/k[1],torch.ones_like(z)],1)
    p=poses[ids,:3,3]+(poses[ids,:3,:3]@r[...,None]).squeeze(-1)*z[:,None]
    sel=unique(p,unit*1.4,quality)
    sigma=unit[:,None]*z.new_tensor([width,width,.28])
    return torch.cat([p,rot[ids],sigma,alpha[:,None],color],1)[sel]


def candidates(g,k,T,d,rgb,obs,pattern,cap=1800):
    K,V=camera(k,T,g)
    rotation=g.new_tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    poses=g.new_tensor(T)
    view=cameras(poses,12)
    rays=pixels(k,d)
    h,w=d.shape[1:]
    rear=[];holes=[]
    for i in range(0,len(d),5):
        sl=slice(i,i+5)
        pic,z=d[sl],obs[sl]
        bound,opening,_,_=select(z,pattern[sl],"cross")
        img,alpha,meta=render(g,V[sl],K,h,w)
        _,_,a,far=separate(meta,bound)
        back=opening&((a<.85)|((far-z[...,1]).abs()>.07))
        level=z[...,10]*z[...,3].clamp_max(8.)*back
        v,idx=level.flatten(1).topk(cap,1)
        src=torch.arange(len(pic),device=g.device)[:,None].expand_as(idx)
        active=v>0
        cam=src[active]+i
        y,x=idx[active]//w,idx[active]%w
        rear.append(torch.stack([cam,y,x,v[active]],1))
        # Prefer true measured support where the optical field is absent.
        valid=(pic>=.3)&(pic<=8.)&~opening
        fragile=valid&(alpha[...,0]<.78)
        # Deterministic dither keeps a blank wall from consuming a single scanline.
        address=torch.arange(h*w,device=g.device)
        spread=((address*1664525+(src[:,:1]+i)*1013904223)&65535).float()/65536.
        importance=(fragile*(1.-alpha[...,0])).flatten(1)*(.30+.70*spread)
        wgt,order=importance.topk(cap,1)
        take=wgt>0
        cam=src[take]+i
        idx=order[take]
        y,x=idx//w,idx%w
        ray=rays[idx]
        loc=poses[cam,:3,3]+(poses[cam,:3,:3]@ray[...,None]).squeeze(-1)*d[cam,y,x][:,None]
        evidence=multiview(loc,cam,rgb[cam,y,x].float()/255.,d,rgb,poses[:,:3,:3],poses[:,:3,3],k,view)
        ok,negative,clear,side,span,err,known=evidence.unbind(-1)
        credible=(ok>=2)&(clear==0)&(err<.11)&(span>.008)
        holes.append(torch.stack([cam,y,x,ok-err],1)[credible])
    def make(items,depth,width,alpha):
        all=torch.cat(items)
        f,y,x=all[:,:3].long().unbind(-1)
        z=depth[f,y,x]
        return insert(f,y,x,z,rgb[f,y,x].float()/255.,rotation,k,poses,width,
                      torch.full_like(z,alpha),all[:,3])
    return make(rear,obs[...,1],1.25,.69),make(holes,d,.98,.68)
