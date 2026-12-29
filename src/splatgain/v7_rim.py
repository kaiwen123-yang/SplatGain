"""Visibility-conditioned resampling of partially observed surfaces, with asymmetric occlusion."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from .v5_layers import multiply


def neighborhood(d):
    """A single depth or supported-to-unknown transition can propose a foreground sample."""
    valid=(d>=.3)&(d<=8)
    grad=d.new_zeros(*d.shape,2)
    empty=torch.zeros_like(d)
    far=torch.zeros_like(d)
    contour=torch.zeros_like(d)
    for step in (1,3,6):
        for axis in (1,2):
            front=d.roll(step,axis)
            back=d.roll(-step,axis)
            a=(front>d+.10)&(front<=8)
            b=(back>d+.10)&(back<=8)
            mask_a=(front==0)
            mask_b=(back==0)
            dat=(a.float()-b.float())+.45*(mask_a.float()-mask_b.float())
            grad[...,2-axis]+=dat
            far+=(a|b)
            empty+=(mask_a|mask_b)
            contour+=(a&b)
    valid[:,:6]=False
    valid[:,-6:]=False
    valid[:,:,:6]=False
    valid[:,:,-6:]=False
    strength=(far+empty*.28+contour*4)*valid
    return strength,grad,far,empty


def integer_key(xyz,edge):
    # 19 bits per spatial coordinate, 3 for the dyadic resolution level.
    octave=torch.floor(torch.log2((edge/.0008).clamp_min(1.))).long().clamp_max(7)
    spacing=.0008*2.**octave
    ijk=torch.floor(xyz/spacing[:,None]).long()+(1<<18)
    if not ((ijk>=0)&(ijk<(1<<19))).all():
        raise ValueError("unsupported map extent")
    return (((octave<<19)+ijk[:,0])<<19|ijk[:,1])<<19|ijk[:,2]


def unique(xyz,edge,quality):
    key=integer_key(xyz,edge)
    ids=quality.argsort(descending=True,stable=True)
    ids=ids[key[ids].argsort(stable=True)]
    keep=torch.ones_like(ids,dtype=torch.bool)
    if len(ids):
        keep[1:]=key[ids[:-1]]!=key[ids[1:]]
    return ids[keep]


def multiview(xyz,n,colors,depth,rgb,R,O,k,neigh):
    h,w=depth.shape[1:]
    fx,fy,cx,cy=k
    result=[]
    for i in range(0,len(xyz),32768):
        s=slice(i,i+32768)
        f=neigh[n[s]]
        vec=xyz[s,None]-O[f]
        pt=torch.einsum("nki,nkij->nkj",vec,R[f])
        a,b,d=pt.unbind(-1)
        x=(a*fx/d.clamp_min(.01)+cx).round().long()
        y=(b*fy/d.clamp_min(.01)+cy).round().long()
        inside=(x>=1)&(x<w-1)&(y>=1)&(y<h-1)&(d>.2)
        x=x.clamp(1,w-2)
        y=y.clamp(1,h-2)
        z=depth[f,y,x]
        diff=z-d
        good=inside&(z>=.3)&(z<=8)
        tol=(.009+.004*d**2).clamp(max=.06)
        agree=good&(diff.abs()<tol)
        cross=good&(diff>.08)
        neighbor=torch.stack([depth[f,y+v,x+u]-d for u,v in ((0,1),(0,-1),(1,0),(-1,0))],-1)
        adjacent=(neighbor.abs()<tol[...,None]).any(-1)
        clear=cross&~adjacent
        photometric=(rgb[f,y,x].float()/255-colors[s,None]).abs().mean(-1)
        baseline=(O[n[s]][:,None]-O[f]).norm(dim=-1)/d.clamp_min(.1)
        span=(agree*baseline).amax(1)
        color=(photometric*agree).sum(1)/agree.sum(1).clamp_min(1)
        result.append(torch.stack([agree.sum(1).float(),cross.sum(1).float(),clear.sum(1).float(),
               (inside&adjacent).sum(1).float(),span,color,good.sum(1).float()],-1))
    return torch.cat(result) if result else xyz.new_zeros(0,7)


@torch.inference_mode()
def details(c,z,k,T,cap=3800,voxel=1.5,prepared=None):
    if prepared is None:
        d=torch.tensor(z.astype("f")/5000.,device="cuda")
        rgb=torch.tensor(np.ascontiguousarray(c),device=d.device)
    else:
        d,rgb=prepared
    rot=d.new_tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    t=d.new_tensor(T)
    R=t[:,:3,:3];O=t[:,:3,3]
    cost=torch.cdist(O,O)+1.5*(1-R[:,:,2]@R[:,:,2].T)
    cost.fill_diagonal_(torch.inf)
    neigh=cost.argsort(stable=True,dim=1)[:,:10]
    h,w=d.shape[-2:]
    fx,fy,cx,cy=k
    buf=[]
    for start in range(0,len(d),8):
        segment=d[start:start+8]
        strength,grad,far,empty=neighborhood(segment)
        # Deterministic tie breaking with no evaluator mask or pixels.
        addr=torch.arange(h*w,device=d.device,dtype=torch.long).view(1,h,w)
        noise=(addr*1664525+(torch.arange(len(segment),device=d.device)[:,None,None]+start)*1013904223)&65535
        val=strength.clamp(max=1.)*(.25+.75*noise.float()/65536.)+.1*strength
        top,indices=val.flatten(1).topk(cap,dim=1,sorted=True)
        i=torch.arange(len(segment),device=d.device)[:,None].expand_as(indices)
        y,x=indices//w,indices%w
        buf.append(torch.stack([i+start,y,x,top,grad[i,y,x,0],grad[i,y,x,1],far[i,y,x],empty[i,y,x]],-1).flatten(0,1))
    cand=torch.cat(buf)
    cand=cand[cand[:,3]>0]
    n,y,x=cand[:,:3].long().unbind(1)
    front=d[n,y,x]
    angle=torch.atan2(cand[:,5],cand[:,4])*.5
    unit=torch.stack([(x-cx)/fx,(y-cy)/fy,torch.ones_like(front)],-1)
    xyz=O[n]+torch.bmm(R[n],unit[...,None]).squeeze(-1)*front[:,None]
    colors=rgb[n,y,x].float()/255.
    info=multiview(xyz,n,colors,d,rgb,R,O,k,neigh)
    agree,cross,clear,_,span,color,_=info.unbind(-1)
    grade=agree-.6*clear-.15*cross+.05*cand[:,3]-color+.25*span.clamp_max(.5)
    unit_size=front/float(np.sqrt(fx*fy))
    permitted=(agree>=2)&(clear<=.4*agree)&(span>.005)
    take=permitted.nonzero().flatten()
    ids=take[unique(xyz[take],unit_size[take]*voxel,grade[take])]
    zero=torch.zeros_like(angle)
    axis=torch.stack([angle.cos(),zero,zero,angle.sin()],-1)
    quat=F.normalize(multiply(rot[n],axis),dim=-1)
    width=unit_size[:,None]*d.new_tensor([.50,1.05,.25])
    amp=(.55+.10*agree-.10*clear).clamp(.4,.88)
    g=torch.cat([xyz,quat,width,amp[:,None],colors],1)
    return g[ids],info[ids],cand[ids,6:]


def refine(g,stat,strength,guard=0.,rotation=0):
    """The pressure from occupied background competes with established surface mass."""
    useful,_,covered=stat[:,:3].unbind(1)
    pressure=stat[:,6:9]/(stat[:,3:6]+stat[:,6:9]+.5)
    confidence=covered/(covered+2.)
    share=(covered/(covered+useful+1.)-guard).clamp(min=0)/(1.-guard)
    score=pressure.roll(rotation,1)*(confidence*share.sqrt())[:,None]
    result=g.clone()
    result[:,7:10]*=torch.exp(-strength*score)
    return result
