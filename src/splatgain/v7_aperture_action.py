"""Apply the *same* layer, registration and physical-column decisions across mapping controls."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .v7_aperture_net import CUES
from .v7_virtual_fit import fit,capture,concatenate
from .v7_replenish import camera,insert
from .v7_observe import render
from .v7_barrier import replace_opacity


@torch.inference_mode()
def predict(net,b,variant="live",block=32):
    f,p,n=b["px"].shape
    assert p%block==0
    pieces={k:v.flatten(0,1).unflatten(0,(-1,block))for k,v in b.items()if k in CUES}
    out=[]
    for i in range(0,f*(p//block),6):
        sl=slice(i,i+6)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            a=net({k:v[sl]for k,v in pieces.items()},variant)
        out.append({k:a[k].float()for k in ("layer","cause","pose","birth","old")})
    result={k:torch.cat([q[k]for q in out])for k in out[0]}
    result["pose"]=result["pose"].reshape(f,-1,6).median(1).values
    for k in ("layer","cause","old","birth"):
        a=result[k]
        result[k]=a.reshape(f,p,*a.shape[2:])
    assert all(t.isfinite().all()for t in result.values())
    return result


def geometric(b):
    x=b["views"].float()
    p=b["levels"]
    observed=x[...,6]
    vote=(x[...,23]*observed).sum(-1)/(observed.sum(-1)+.01)
    missing=x[...,7].mean(-1)
    valid=(p[...,5]>0).float()
    strength=((vote-.24)*6.+.6*missing+2.*(p[...,11].float()-.06)).clamp(-3.,3.)
    strength=torch.where(valid.bool(),strength,strength*0.-3.)
    return dict(layer=torch.stack([-strength,strength,strength*0.-.65],-1),
        pose=x.new_zeros(len(x),6),old=torch.zeros_like(b["addresses"]).float(),
        birth=x.new_zeros(*p.shape[:-1]),cause=x.new_zeros(*p.shape[:-1],4))


def shift(Q,pose):
    correction=pose.detach().cpu().double().numpy().clip(-1.5,1.5)
    M=Q.copy()
    M[:,:3,3]+=np.einsum("nij,nj->ni",Q[:,:3,:3],correction[:,:3]*.01)
    M[:,:3,:3]=Q[:,:3,:3]@Rotation.from_rotvec(correction[:,3:]*.005).as_matrix()
    return M


def retire(g,b,decision):
    """One averaged vote per physical splat and camera before taking a shared optical step."""
    loc=b["addresses"].long()
    strength=b["previous"].float().norm(dim=-2).sum(-2)
    roles=decision["cause"].softmax(-1)[...,2]
    w=strength.clamp_max(1.)*(.25+.75*roles.mean(-1,keepdim=True))
    q=decision["old"].clamp(-1.5,.7)
    index=loc.flatten(1)
    measures=g.new_zeros(len(index),len(g)).scatter_add_(1,index,w.flatten(1))
    values=torch.zeros_like(measures).scatter_add_(1,index,(w*q).flatten(1))
    score=(values/measures.clamp_min(.2)).sum(0)/(measures>.0).sum(0).clamp_min(1.)
    revised=g.clone()
    revised[:,10]=(g[:,10]*(1.+score*.85)).clamp(0.,1.)
    return revised


def birth(b,decision,k,M,h,w,cap=192):
    p=b["levels"].float()
    probability=decision["layer"].softmax(-1)
    u=decision["birth"].clamp(0.,1.)
    cause=decision["cause"].softmax(-1)[...,3]
    destination=(probability[...,1]>probability[...,0]*1.8)&(p[...,5]>.25)
    z=torch.where(destination,p[...,5],p[...,2])
    views=b["views"].float()
    value=torch.where(destination[...,None,None],views[...,27:54],views[...,:27])
    consistent=(value[...,1]>.5)&(value[...,2].abs()<1.75)
    rgb=(value[...,9:12]*consistent[...,None]).sum(-2)/consistent.sum(-1,keepdim=True).clamp_min(1.)
    confirmed=consistent.sum(-1)>=2
    probability=torch.where(destination,probability[...,1],probability[...,0])
    field=b["render"].float()
    needed=((field[...,3]-z>.07)|(field[...,4]<.60))
    active=confirmed&(z>=.30)&(z<=8.)&needed&(probability>.35)&(u>.015)
    weight=(.3+.7*cause)*probability*u*active
    best,idx=weight.flatten(1).topk(min(cap,weight[0].numel()),1)
    good=best>.006
    cam=torch.arange(len(p),device=p.device)[:,None].expand_as(idx)[good]
    chosen=idx[good]
    px=b["px"].flatten(1)[cam,chosen]
    value=z.flatten(1)[cam,chosen]
    color=rgb.flatten(1,2)[cam,chosen]
    a=u.flatten(1)[cam,chosen].clamp(.22,.83)
    transform=p.new_tensor(M)
    orientation=p.new_tensor(Rotation.from_matrix(M[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    return insert(cam,px//w,px%w,value,color,orientation,k,transform,.74,a,best[good])


def probability(b,decision):
    p=b["levels"].float()
    q=decision["layer"].softmax(-1)
    ready=(p[...,2]>=.30)&(p[...,5]>p[...,2]+.10)
    # A training imbalance multiplier is not an optical coefficient.
    rear=q[...,1]/(q[...,1]+q[...,0]*2.75+q[...,2]*.55+.001)
    front=q[...,0]/(q[...,0]+q[...,1]*.45+q[...,2]*.35+.001)
    return p,front,torch.where(ready,rear,0.)


def choose(b,decision,h,w,mode,cap=160):
    """Both diagonal directions and the two axes. Unconfirmed sides may use a directly visible far layer."""
    p,front,rear=probability(b,decision)
    if mode=="roll":
        rear=rear.roll(25,2)
    if mode=="front":
        rear=rear*0.
    if mode=="rear":
        rear=(p[...,5]>.3).float()
    score=front
    ix=b["px"].long().flatten(1)
    n=len(p)
    batch=torch.arange(n,device=ix.device)[:,None]
    dense=p.new_zeros(n,h*w,4)
    dense[batch,ix]=torch.stack([p[...,2],p[...,5],score,rear],-1).flatten(1,2)
    z=p[...,2].flatten(1)
    strength=score.flatten(1)
    keep=(z>.30)&(strength>.32)
    entries=[]
    for r in ((3,7)if mode=="both"else (3,)):
        for delta in (r,w*r,w*r+r,w*r-r):
            ids=ix[...,None]+ix.new_tensor([-delta,delta])
            valid=keep&(ix%w>=r)&(ix%w<w-r)&(ix//w>=r)&(ix//w<h-r)
            sides=dense[batch[...,None],ids.clamp(0,h*w-1)]
            near,far,fg,bg=sides.unbind(-1)
            direct=near>z[...,None]+.1
            target=torch.where(direct,near,far)
            trust=torch.where(direct,fg,bg)
            threshold=.49 if mode=="strict"else .085
            suitable=(target>z[...,None]+.1)&(trust>threshold)
            usable=valid&suitable.all(-1)
            reward=(strength*(trust[...,0]*trust[...,1]).sqrt())*usable
            good,idx=reward.topk(cap,1)
            accept=good>0.
            view=batch.expand_as(idx)[accept]
            selected=idx[accept]
            pos=ix[view,selected]
            points=pos[:,None]+ix.new_tensor([-delta,0,delta])
            ref=torch.stack([target[view,selected,0],z[view,selected],target[view,selected,1]],-1)
            entries.append((view,points,ref,good[accept].clamp(.08,1.)))
    if mode in ("open","combined","strict","roll","rear","individual"):
        risk=rear.flatten(1)
        cutoff=.70 if mode=="strict"else .25
        rank,sample=risk.topk(3*cap,1)
        use=rank>cutoff
        f=batch.expand_as(sample)[use]
        sample=sample[use]
        px=ix[f,sample]
        ref=p[...,5].flatten(1)[f,sample]
        if mode=="individual":
            entries=[]
        entries.append((f,px[:,None].expand(-1,3),ref[:,None].expand(-1,3),-.19*rank[use]))
        # Visible foreground sites in the same tiles guard against through-paint false gaps.
        v,idx=(strength*(z>.3)).topk(3*cap,1)
        active=v>.68
        f=batch.expand_as(idx)[active]
        sample=idx[active]
        px=ix[f,sample]
        ref=z[f,sample]
        entries.append((f,px[:,None].expand(-1,3),ref[:,None].expand(-1,3),-.11*v[active]))
    return tuple(torch.cat(group)for group in zip(*entries,strict=True))


def rays(g,k,Q,h,w,proposals,cap=160):
    K,V=camera(k,Q,g)
    v,px,reference,weights=proposals
    parts=[]
    for i in range(0,len(Q),4):
        sl=slice(i,i+4)
        eligible=(v>=i)&(v<i+4)
        if not eligible.any():
            continue
        _,_,meta=render(g,V[sl],K,h,w)
        data,n=capture(g,meta,px[eligible]+(v[eligible,None]-i)*h*w,cap)
        ok=((n>0)&(n<=cap)).all(-1)
        if ok.any():
            parts.append((data[ok],n[ok],reference[eligible][ok],weights[eligible][ok]))
    return concatenate(parts)


def amend(payload,q):
    return replace_opacity(payload,(q[:,10]*255.).round().byte().cpu().numpy())
