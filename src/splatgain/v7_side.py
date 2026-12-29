"""Test the two sides in object space, not at the depth of their visible backgrounds."""
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F
from .v7_rim import neighborhood,unique
from .v5_layers import multiply


def projection(x,R,O,near,d,K):
    h,w=d.shape[-2:]
    p=torch.einsum("nvi,nvij->nvj",x[:,None]-O[near],R[near])
    u,v,z=p.unbind(-1)
    a=(u*K[0]/z.clamp_min(.1)+K[2]).round().long()
    b=(v*K[1]/z.clamp_min(.1)+K[3]).round().long()
    valid=(a>=0)&(a<w)&(b>=0)&(b<h)&(z>.10)
    idx=(b*w+a).clamp(0,w*h-1)
    measured=d.flatten(1)[near,idx]
    valid&=(measured>=.3)&(measured<=8.)
    return measured-z,valid,idx,z


def collect(d,rgb,K,T,limit):
    R=T[:,:3,:3]
    O=T[:,:3,3]
    location=[]
    h,w=d.shape[1:]
    for i in range(0,len(d),8):
        block=d[i:i+8]
        score,gradient,far,empty=neighborhood(block)
        # Tie-breaking is by pixel index, unrelated to reference masks.
        key=torch.arange(w*h,device=d.device)
        rand=((key*1664525+1013904223)%65536).float()/65536.
        mass=score.flatten(1).clamp_max(1)*(.25+rand)+score.flatten(1)*.1
        val,ids=mass.topk(limit,1)
        b=torch.arange(len(block),device=d.device)[:,None].expand_as(ids)
        location.append(torch.stack([b+i,ids//w,ids%w],-1)[val>0])
    n,y,x=torch.cat(location).unbind(1)
    dep=d[n,y,x]
    normal=torch.stack([(x-K[2])/K[0],(y-K[3])/K[1],torch.ones_like(dep)],1)
    p=O[n]+torch.bmm(R[n],normal[...,None]).squeeze(-1)*dep[:,None]
    cost=torch.cdist(O,O)+1.5*(1.-R[:,:,2]@R[:,:,2].T)
    top=cost.argsort(stable=True,dim=1)[:,:min(11,len(T))]
    return n,y,x,dep,p,top


def lateral(p,depth,axis,R,k,r):
    plane=torch.stack([axis[:,0]/k[0],axis[:,1]/k[1],torch.zeros_like(depth)],1)
    return p+(R@plane.unsqueeze(-1)).squeeze(-1)*(depth*r)[:,None]


@torch.inference_mode()
def split(c,z,k,T,cap=4096):
    """Nominate separate, common and strict support sets from identical source points."""
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(np.ascontiguousarray(c),device="cuda")
    t=d.new_tensor(T)
    R=t[:,:3,:3];O=t[:,:3,3]
    q=d.new_tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    n,y,x,depth,p,near=collect(d,rgb,k,t,cap)
    axes=d.new_tensor([[1.,0.],[0.,1.],[1.,1.],[-1.,1.]])
    keep=[];records=[];hit=[];parts=[]
    for start in range(0,len(p),16384):
        sl=slice(start,start+16384)
        cam=n[sl]; ids=near[cam]
        center=p[sl]
        delta,valid,_,Z=projection(center,R,O,ids,d,k)
        tol=(.009+.004*Z.square()).clamp_max(.05)
        match=valid&(delta.abs()<tol)
        good=((O[ids]-O[cam,None]).norm(dim=-1)>.01)&match
        support=good.sum(-1)
        pass_count=(valid&(delta>.10)).sum(-1)
        permit=(support>=2)&(pass_count<=support*.45)
        rank=torch.zeros_like(support,dtype=d.dtype)
        best=d.new_zeros(len(cam),5)
        best_pair=ids.new_full((len(cam),2*ids.size(1)),-1)
        for radius in (3,7):
            for j,xaxis in enumerate(axes):
                v=xaxis[None].expand(len(cam),-1)
                votes=[]; loc=[];solid=[]
                for sign in (-1,1):
                    tip=lateral(center,depth[sl],v,R[cam],k,sign*radius)
                    diff,known,address,dz=projection(tip,R,O,ids,d,k)
                    behind=good&known&(diff>.10)
                    votes.append(behind)
                    solid.append((good&known&(diff.abs()<=tol)).sum(-1))
                    loc.append(torch.where(behind,address+ids*d.size(1)*d.size(2),-1))
                left,right=votes
                a=left.sum(-1);b=right.sum(-1)
                common=(left&right).sum(-1)
                # Require at least two distinct confirming frames in the union.
                eligible=permit&(a>0)&(b>0)&((left|right).sum(-1)>=2)
                score=(torch.minimum(a,b).float()+.2*(a+b)+.2*common)/(1.+.25*(solid[0]+solid[1]))
                score=score*eligible*(1.45 if radius==3 else 1.)
                better=score>rank
                meta=torch.stack([torch.full_like(a,radius),torch.full_like(a,j),common,
                               torch.minimum(a,b),torch.maximum(solid[0],solid[1])],1)
                best=torch.where(better[:,None],meta.float(),best)
                best_pair=torch.where(better[:,None],torch.cat(loc,1),best_pair)
                rank=torch.maximum(rank,score)
        take=rank>0.
        keep.append(take)
        records.append(best[take])
        hit.append(best_pair[take])
        parts.append(rank[take])
    keep=torch.cat(keep)
    meta,where,rank=torch.cat(records),torch.cat(hit),torch.cat(parts)
    loc=p[keep]
    width=depth[keep]/float(np.sqrt(k[0]*k[1]))
    choose=unique(loc,width*1.60,rank)
    a=axes[meta[:,1].long()]
    half=torch.atan2(a[:,1],a[:,0])*.5
    zero=torch.zeros_like(half)
    rot=multiply(q[n[keep]],torch.stack([half.cos(),zero,zero,half.sin()],1))
    short=torch.where(meta[:,0]==3.,.48,.85)
    scale=torch.stack([short,short*1.6,.27*torch.ones_like(short)],1)*width[:,None]
    color=rgb[n[keep],y[keep],x[keep]].float()/255.
    amp=(.51+.13*rank).clamp(.5,.94)
    splat=torch.cat([loc,F.normalize(rot,dim=-1),scale,amp[:,None],color],1)
    return splat[choose],meta[choose],rank[choose],where[choose],d


def footprint(index,d,select):
    p=index[select].flatten()
    ids=p[p>=0].unique()
    image=torch.zeros_like(d)
    image.view(-1)[ids]=d.view(-1)[ids]
    return image
