"""Convert learned cross-view signals to a single ordinary 3D Gaussian field."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .v7_rim import unique
from .v7_replenish import camera
from .v7_bounds import separate,bounds
from .v7_project import moments,apply
from .v7_observe import render
from .v7_interval import select

PROFILES={
    # Required optical score, attenuation scale, sensor and foreground penalties.
    "main":(.60,2.25,.05,.28),
    "care":(.80,1.55,.10,.55),
    "strong":(.42,3.2,.025,.18),
    "sharp":(.68,3.2,.04,.34),
    "release":(.28,2.25,.05,.28),
}


def unpack_record(record):
    x=record["stats"].float()
    return dict(prob=x[...,:4],rear=x[...,4],support=x[...,5],birth=x[...,6],ridge=x[...,7],
                value=x[...,8:11],u=x[...,11],v=x[...,12],x=record["pose"].float())


def shift_cameras(T,means):
    update=2.5*torch.tanh(means.median(0).values/2.5)
    delta=update.cpu().numpy()
    refined=T.copy()
    refined[:,:3,:3]=Rotation.from_rotvec(.01*delta[:,3:]).as_matrix()@T[:,:3,:3]
    refined[:,:3,3]+=.02*delta[:,:3]
    return refined


def expand(idx,pred,shape):
    n,h,w=shape
    x=pred.new_zeros(n,h*w)
    x.scatter_(1,idx,pred)
    return x.view(n,h,w)


def move(g,ids,y,T):
    # The site displacement is the visible atom's depth along this camera's optical axis.
    k=g.new_tensor(T[:,:3,2])
    influence=y["prob"][...,2]*torch.sigmoid(2.*y["value"][...,1])*y["match"]
    delta=.015*torch.tanh(y["u"]/1.25)
    vector=k[:,None]*delta[...,None]
    indices=ids.flatten()
    mass=g.new_zeros(len(g)).index_add_(0,indices,influence.flatten())
    shift=g.new_zeros(len(g),3).index_add_(0,indices,(vector*influence[...,None]).flatten(0,1))
    correction=shift/(3.+mass[:,None])
    out=g.clone()
    out[:,:3]+=correction
    return out


def insert(field,y,pixels,obs,T,k,rgb,*,limit=384):
    w=rgb.shape[2]
    i=torch.arange(len(rgb),device=field.device)[:,None]
    selected=obs.flatten(1,2)[i,pixels]
    support=selected[...,2]
    admitted=(selected[...,8]>.5)&(y["rear"]<.50)&(support>=2)
    needed=y["prob"][...,3]*y["birth"]*torch.sigmoid(2.*y["value"][...,2])
    value,index=(admitted*needed).topk(min(limit,pixels.size(1)),1)
    use=value>.06
    f=i.expand_as(value)[use]
    idx=index[use]
    if not len(idx):
        return field
    pix=pixels[f,idx]
    v,u=pix//w,pix%w
    d=selected[f,idx,0]+.012*torch.tanh(y["v"][f,idx])
    ray=torch.stack([(u-k[2])/k[0],(v-k[3])/k[1],torch.ones_like(d)],-1)
    t=field.new_tensor(T)
    p=t[f,:3,3]+(t[f,:3,:3]@ray[...,None]).squeeze(-1)*d[:,None]
    unit=d/float(np.sqrt(k[0]*k[1]))
    density=unit[:,None]*field.new_tensor([.49,.66,.24])
    opacity=(.22+.7*value[use]).clamp_max(.88)
    rot=field.new_tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    birth=torch.cat([p,rot[f],density,opacity[:,None],rgb[f,v,u].float()/255.],1)
    active=unique(p,unit*1.2,opacity)
    return torch.cat([field,birth[active]])


def permissions(y,px,obs,aux,profile="main",variant="live"):
    threshold=PROFILES[profile][0]
    near,far=obs[...,0],obs[...,1]
    _,baseline,wall,_=select(obs,aux,"cross")
    a=y["prob"]
    p=y["rear"]
    # Calibrate optical evidence together with the predicted cost of clearing the old peak.
    value=y["value"][...,1]
    if variant=="noactor":
        score=p
    else:
        score=(.52*p+.23*y["support"]+.15*a[...,2]+.10*torch.sigmoid(value*3.))
        score=score*(1.-.64*y["ridge"])
    if variant=="roll":
        score=score.roll(7,1)
    confidence=expand(px,score,near.shape)
    touched=expand(px,torch.ones_like(score),near.shape)>.5
    eligible=(obs[...,8]>.5)&(far>near+.1)&(near>=.3)
    open_ray=eligible&torch.where(touched,confidence>threshold,baseline)
    preserve=eligible&~open_ray&torch.where(touched,confidence<.28,wall)
    if variant=="analytic":
        open_ray=baseline
        preserve=wall
        confidence=obs[...,10]
    weight=torch.where(touched,confidence,obs[...,10])
    cut=(near+.55*(far-near))*(preserve|open_ray)
    return cut,open_ray,preserve,weight


def project(g,K,V,d,obs,conditions,*,tol=.075):
    evidence=g.new_zeros(len(g),11)
    counts=[]
    for i in range(0,len(V),5):
        sl=slice(i,i+5)
        level,opened,wall,w=(x[sl]for x in conditions)
        _,_,meta=render(g,V[sl],K,*d.shape[-2:])
        tau,F,B,R=separate(meta,level)
        front,far=obs[sl,...,0],obs[sl,...,1]
        lo,hi,feasible=bounds(F,B,R,far,tol,coverage=.55)
        allow=opened&feasible&((R-far).abs()<tol)&((F-front).abs()<.09)
        needed=allow&(tau>hi)
        atten=(hi/tau.clamp_min(.0001)).clamp(0,1)
        weight=needed*w-wall.float()*.65
        moments(meta,level,atten,weight,d[sl],evidence)
        counts.append(torch.stack([opened.sum(),allow.sum(),needed.sum(),wall.sum()]))
    return evidence,torch.stack(counts).sum(0)


def revise(g,observed,record,rgb,d,k,T,*,profile="main",variant="live"):
    obs,aux=observed
    # Feature rows were written as windows x cameras x contiguous rays.
    ids=record["old"].long()
    px=record["px"].long()
    y=unpack_record(record)
    y["match"]=record["match"]
    V0=T if variant in ("analytic","geometry","locked","norigid")else shift_cameras(T,y["x"])
    f=move(g,ids,y,T) if variant not in ("analytic","geometry","locked","noold") else g
    if variant not in ("analytic","geometry","locked","nonew"):
        f=insert(f,y,px,obs,V0,k,rgb)
    masks=permissions(y,px,obs,aux,profile,variant)
    K,V=camera(k,V0,g)
    stat,count=project(f,K,V,d,obs,masks)
    _,gain,penalty,keep=PROFILES[profile]
    if variant=="geometry":
        return f,count
    return apply(f,stat,gain=gain,penalty=penalty,keep=keep),count
