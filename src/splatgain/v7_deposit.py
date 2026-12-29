"""Place only the missing absorption between two already composited ray segments."""
import torch
from scipy.spatial.transform import Rotation
from .v7_replenish import camera
from .v7_observe import render
from .v7_rim import unique,multiview
from .v7_peel import cameras
from .v7_bounds import separate


def feasible(tau,F,B,R,z,*,target=.78,accuracy=.055,limit=.995):
    """Intersection of coverage and both depth half-lines, for a new opacity a at z.

    A(a) = A0 + T(1-B) a. The numerator of depth minus z*A(a) is
    e0 + T B (z-R) a. A, e are affine even when the rear layer is absent.
    """
    if not (.5<=target<1. and .0<accuracy<.20 and .0<limit<=.999):
        raise ValueError("invalid coverage, accuracy or maximum absorption")
    T=(-tau).exp()
    base=-torch.expm1(-tau)
    mass=base+T*B
    addition=T*(1.-B)
    err=base*(F-z)+T*B*(R-z)
    slope=T*B*(z-R)
    lower=torch.zeros_like(z)
    upper=torch.full_like(z,limit)
    valid=(z>=.3)&(z<=8.)&(tau>=0.)&(B>=0.)&(B<=1.)
    for a,b in ((mass-target,addition),(accuracy*mass-err,accuracy*addition-slope),
                (accuracy*mass+err,accuracy*addition+slope)):
        boundary=-a/torch.where(b!=0.,b,torch.ones_like(b))
        lower=torch.where(b>0.,torch.maximum(lower,boundary),lower)
        upper=torch.where(b<0.,torch.minimum(upper,boundary),upper)
        valid=valid&((b!=0.)|(a>=0.))
    valid=valid&(upper>=lower)
    return torch.where(valid,lower,0.),torch.where(valid,upper,0.),valid


def radius(dist,peak,maximum,bound=.025):
    """Axis-aligned bound on the tail at a competing pixel in the source camera."""
    if not .0<bound<1. or maximum<=0.:
        raise ValueError("invalid tail limit")
    q=(peak/bound).clamp_min(1.00001).log()
    variance=dist.square()/(2.*q)-.09
    return variance.clamp_min(0.).sqrt().clamp_max(maximum)


def combine_evidence(ev,d):
    p=ev.float()
    known=p[...,9]>.5
    far=known&(p[...,10]>.72)&(p[...,4]<.032)&(p[...,2]>=2)&(p[...,3]>=3)
    near=known&(p[...,10]<.19)&(p[...,2]>=2)
    plain=(d>=.30)&(d<=8)&~known
    z=torch.where(far,p[...,1],torch.where(near,p[...,0],torch.where(plain,d,0.)))
    # Layer ambiguity is deliberately not converted into a solid foreground target.
    return z,near,far,plain


def widths(z,far,idx,peak,k):
    frame,y,x=idx.unbind(1)
    h,w=z.shape[1:]
    # Find observed surfaces beyond the new deposit in a 7x7 footprint.
    off=torch.arange(-3,4,device=z.device)
    u,v=torch.meshgrid(off,off,indexing="xy")
    u=u.flatten()
    v=v.flatten()
    b=y[:,None]+v
    a=x[:,None]+u
    inside=(b>=0)&(a>=0)&(b<h)&(a<w)
    depth=z[frame[:,None],b.clamp(0,h-1),a.clamp(0,w-1)]
    layer=far[frame[:,None],b.clamp(0,h-1),a.clamp(0,w-1)]
    other=inside&(depth>z[frame,y,x,None]+.10)
    # If both offsets are nonzero at least one is >= ||(u,v)||/sqrt(2).
    # Assign that axis the full constraint. Stronger than a radial lower bound.
    x_axis=u.abs()>=v.abs()
    xdist=torch.where(other&x_axis,u.abs(),9).amin(1).float()
    ydist=torch.where(other&~x_axis,v.abs(),9).amin(1).float()
    width=torch.stack([radius(xdist,peak,1.08),radius(ydist,peak,1.08)],1)
    cap=torch.minimum(width[:,0],width[:,1])
    fast=width.clamp_min(.15)
    overlap=(layer&other).any(1)
    legal=cap>=.15
    return fast,legal,overlap


def assign(g,d,rgb,k,T,obs,maximum=4200):
    """Make groups once, from actual writes only. Store measurements until spatial de-duplication."""
    z,near,far,plain=combine_evidence(obs,d)
    K,V=camera(k,T,g)
    h,w=d.shape[1:]
    poses=g.new_tensor(T)
    rot=g.new_tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    neighbor=cameras(poses,12)
    portions=[]
    for i in range(0,len(V),3):
        sl=slice(i,i+3)
        target=z[sl]
        img,alpha,meta=render(g,V[sl],K,h,w)
        tau,F,B,R=separate(meta,target)
        lo,hi,ok=feasible(tau,F,B,R,target)
        old=img[...,3]
        a=alpha[...,0]
        # A thin centre has evidence in front of the current surface.
        # An added deposit cannot remove an already opaque foreground.
        need=(a<.58)|(old>target+.075)
        quality=lo*(.6+near[sl].float()+.8*far[sl].float()+.65*(a<.5))
        eligible=ok&need&(lo>.015)
        addr=torch.arange(w*h,device=g.device)
        seed=torch.arange(i,i+len(a),device=g.device)[:,None]
        noise=((addr*1664525+(seed+1)*1013904223)&65535).float()/65536.
        weight=(quality*eligible).flatten(1)*(.78+.22*noise)
        value,loc=weight.topk(min(maximum,h*w),1)
        use=value>0.
        b=torch.arange(len(a),device=g.device)[:,None].expand_as(loc)[use]
        y=loc[use]//w
        x=loc[use]%w
        peak=lo[b,y,x]+.18*(hi[b,y,x]-lo[b,y,x])
        portions.append((torch.stack([b+i,y,x],1),value[use],peak,lo[b,y,x],hi[b,y,x],a[b,y,x]))
    idx,rank,peak,lo,hi,opacity=(torch.cat(q)for q in zip(*portions,strict=True))
    f,y,x=idx.unbind(1)
    Z=z[f,y,x]
    r=torch.stack([(x-k[2])/k[0],(y-k[3])/k[1],torch.ones_like(Z)],1)
    xyz=poses[f,:3,3]+(poses[f,:3,:3]@r[...,None]).squeeze(-1)*Z[:,None]
    color=rgb[f,y,x].float()/255.
    checks=multiview(xyz,f,color,d,rgb,poses[:,:3,:3],poses[:,:3,3],k,neighbor)
    count,cross,clear,_,span,error,_=checks.unbind(-1)
    signed=(count>=2)&(span>.005)&(error<.14)
    positive=signed&(clear<1.)
    width,passable,overlap=widths(z,far,idx,peak,k)
    rear=far[f,y,x]
    front=near[f,y,x]
    flat=plain[f,y,x]
    strong=(rear&signed)|(front&positive)|(flat&positive)
    # A rear-surface agreement is independent of the near-surface extent.
    # Keep a looser control for geometrically confirmed foreground.
    extra=front&signed&(count>=3)&(2.*clear<count)
    unit=Z/float((k[0]*k[1])**.5)
    edge=(1.25-.45*overlap.float())*unit
    q=rank+.025*count-.05*clear-error
    accepted=strong&passable
    size=Z[:,None]*torch.stack([width[:,0]/float(k[0]),width[:,1]/float(k[1]),.24*unit/Z],1)
    result=torch.cat([xyz,rot[f],size,peak[:,None],color],1)
    flags=dict(front=front,rear=rear,flat=flat,hole=opacity<.50,signed=signed,valid=passable,
               border=overlap,accepted=accepted,extra=extra)
    return dict(g=result,flags=flags,edge=edge,quality=q,unit=unit,low=lo,high=hi)


def proposed(pool,method):
    flags=pool["flags"]
    keep=flags["accepted"]
    if method in ("front","rear","flat","hole","border"):
        keep=keep&flags[method]
    elif method=="relaxed":
        keep=keep|(flags["extra"]&flags["valid"])
    elif method=="free":
        keep=flags["valid"]
    elif method=="outside":
        keep=keep&~flags["front"]
    elif method not in ("joint","broad","minimum","fixed","rotate"):
        raise ValueError(method)
    ids=keep.nonzero().flatten()
    take=unique(pool["g"][ids,:3],pool["edge"][ids],pool["quality"][ids])
    chosen=ids[take]
    g=pool["g"][chosen].clone()
    if method=="rotate":
        g[:,7:9]=g[:,[8,7]]
    if method=="broad":
        g[:,7:9]=1.08*pool["unit"][chosen,None]
    if method=="minimum":
        g[:,10]=pool["low"][chosen]
    if method=="fixed":
        g[:,10]=.73
    return g
