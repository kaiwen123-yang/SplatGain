"""Bounded post-seal camera intervention. Never used to revise the mapping or test cameras."""
import math
import torch
import torch.nn.functional as F


def rotation(w):
    """Exponential map around the local camera centre in world coordinates."""
    x,y,z=w.unbind(-1)
    t=x*0.
    matrix=torch.stack([t,-z,y,z,t,-x,-y,x,t],-1).unflatten(-1,(3,3))
    length=w.norm(dim=-1)
    a=torch.sinc(length/math.pi)
    b=.5*torch.sinc(.5*length/math.pi).square()
    return torch.eye(3,device=w.device,dtype=w.dtype)+a[...,None,None]*matrix+b[...,None,None]*(matrix@matrix)


def apply(T,t):
    U=T.clone()
    U[:,:3,:3]=rotation(t[:,3:])@T[:,:3,:3]
    U[:,:3,3]+=t[:,:3]
    return U


def nearest(src,T,groups,side,n=4):
    diff=torch.cdist(T[:,:3,3],src[:,:3,3])
    angle=1.-T[:,:3,2]@src[:,:3,2].T
    if int((groups==side).sum())<n:
        raise ValueError("not enough cameras for disjoint groups")
    cost=(diff+1.4*angle).masked_fill((groups!=side)[None],torch.inf)
    return cost.argsort(dim=1,stable=True)[:,:n]


def project(T,points,src,k,d,neighbours):
    # points are local, one cloud per evaluated view. Observations come from another camera.
    r=T[:,:3,:3]
    lever=points@r.transpose(1,2)
    relative=lever[:,None]+(T[:,None,:3,3]-src[neighbours][:,:,:3,3])[:,:,None]
    R=src[neighbours][:,:,:3,:3]
    local=relative@R
    X,Y,Z=local.unbind(-1)
    depth=Z.clamp_min(.1)
    x=(X*k[0]/depth+k[2]).round().long()
    y=(Y*k[1]/depth+k[3]).round().long()
    h,w=d.shape[1:]
    inside=(Z>.15)&(x>=2)&(x<w-2)&(y>=2)&(y<h-2)
    x=x.clamp(2,w-3)
    y=y.clamp(2,h-3)
    def read(dx,dy):
        return d[neighbours[...,None],y+dy,x+dx]
    z=read(0,0)
    measured=inside&(z>=.30)&(z<=8.)
    return local,lever,R,x,y,z,measured,read


def residual(T,points,valid,src,k,d,match,gate=.20):
    local,lever,R,x,y,z,measured,read=project(T,points,src,k,d,match)
    p=z.clamp_min(.30)
    nu=(x-k[2])/k[0]
    nv=(y-k[3])/k[1]
    left,right,up,down=read(-2,0),read(2,0),read(0,-2),read(0,2)
    limits=(.025+.007*p.square()).clamp_max(.10)
    for val in (left,right,up,down):
        measured&=(val>=.30)&(val<=8.)&((val-z).abs()<limits)
    gx=(right-left)*k[0]/(4.*p)
    gy=(down-up)*k[1]/(4.*p)
    normal=F.normalize(torch.stack([-gx,-gy,1.+nu*gx+nv*gy],-1),dim=-1)
    witness=torch.stack([nu*p,nv*p,p],-1)
    difference=((witness-local)*normal).sum(-1)
    world=normal@R.transpose(-1,-2)
    change=torch.cross(lever[:,None].expand_as(world),world,dim=-1)
    J=torch.cat([world,change],-1)
    angle=(normal*(witness/p[...,None])).sum(-1).abs().clamp(0.,1.)
    matched=measured&valid[:,None]&((z-local[...,2]).abs()<gate)
    weight=matched*angle.square()/(1.+(difference/.045).square())
    return J,difference,weight


def limit(x,bound):
    return x*(bound/x.norm(dim=-1,keepdim=True).clamp_min(bound))


def estimate(T,points,valid,src,k,d,match):
    state=T.new_zeros(len(T),6)
    scale=T.new_tensor([.02,.02,.02,.01,.01,.01])
    for radius in (.30,.25,.20,.16,.13):
        U=apply(T,state)
        J,r,w=residual(U,points,valid,src,k,d,match,radius)
        rows=(J*scale/.025).flatten(1,2).double()
        weighted=rows.transpose(1,2)*w.flatten(1).double()[:,None]
        gain=(weighted@(r.flatten(1).double()[...,None]/.025)).squeeze(-1)
        H=weighted@rows
        eye=torch.eye(6,device=T.device,dtype=H.dtype)
        reg=2.+.0015*w.sum((1,2)).double()
        rhs=gain-reg[:,None]*(state/scale).double()
        step=torch.linalg.solve_ex(H+reg[:,None,None]*eye,rhs).result.to(T.dtype)*scale
        reliable=(w.sum((1,2))>40.)&torch.isfinite(step).all(-1)
        delta=torch.cat([limit(step[:,:3],.045),limit(step[:,3:],.0225)],-1)
        value=torch.where(reliable[:,None],state+delta,state)
        state=torch.cat([limit(value[:,:3],.15),limit(value[:,3:],.075)],-1)
    return state


def support(T,points,valid,src,k,d,matches):
    local,_,_,_,_,z,measured,_=project(T,points,src,k,d,matches)
    mask=measured&valid[:,None]
    delta=local[...,2]-z
    return torch.stack([mask,mask&(delta.abs()<=.03),mask&(delta.abs()<=.10),
                        mask&(delta<-.10),mask&(delta>.10)],-1).sum((1,2))
