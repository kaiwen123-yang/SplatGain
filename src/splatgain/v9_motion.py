"""Shared range perturbations in a two-exposure, multi-camera RGB-D update.

This module never sees reference trajectories or evaluation images. All residuals
are linearised using the input streams in the same order as the writing cameras.
"""
from __future__ import annotations

import numpy as np
import torch

UNIT_T=.03
UNIT_R=.015


def exposure(rgb,depth,poses,indices,factor=1.):
    """Depth camera to RGB camera using the two surrounding tracking samples."""
    from scipy.spatial.transform import Rotation
    rgb,depth,indices=map(np.asarray,(rgb,depth,indices))
    if (rgb.ndim!=1 or len(rgb)<2 or rgb.shape!=depth.shape or poses.shape!=(len(rgb),4,4)
        or not np.all(np.diff(rgb)>0) or not np.isfinite(poses).all()
        or not np.isfinite(depth).all() or np.any(abs(depth-rgb)>.02001)
        or indices.ndim!=1 or np.any(indices<0)or np.any(indices>=len(rgb))):
        raise ValueError("invalid tracking clock")
    # Reverse the same estimated velocity for the signed control.
    dt=depth[indices]-rgb[indices]
    partner=indices+np.where(dt>=0,1,-1)
    partner=np.where((partner<0)|(partner>=len(rgb)),2*indices-partner,partner)
    delta=rgb[partner]-rgb[indices]
    ratio=dt/delta*factor
    if not np.isfinite(ratio).all() or np.any(abs(ratio)>1.):
        raise ValueError("unsuitable exposure bracket")
    view=poses[indices]
    relative=np.linalg.inv(view)@poses[partner]
    omega=Rotation.from_matrix(relative[:,:3,:3]).as_rotvec()
    out=np.tile(np.eye(4),(len(indices),1,1))
    out[:,:3,:3]=Rotation.from_rotvec(omega*ratio[:,None]).as_matrix()
    out[:,:3,3]=relative[:,:3,3]*ratio[:,None]
    return out


def adjacent(t,count=6):
    """Two time neighbours plus nearby viewing directions, fixed before fitting."""
    n=len(t)
    if n<=count or count<2:
        raise ValueError("need more distinct views")
    pos=t[:,:3,3]
    d=torch.cdist(pos,pos)+1.4*(1.-t[:,:3,2]@t[:,:3,2].T)
    ix=torch.arange(n,device=t.device)
    d[(ix[:,None]-ix[None]).abs()==1]=-1.
    d.fill_diagonal_(torch.inf)
    return d.argsort(dim=1,stable=True)[:,:count]


def profile(J,b,r,w,*,eliminate=True):
    """Normal equations for K relative twists with one range nuisance per pixel.

    J is [batch,pixels,neighbours,cues,6]. A point is shared across ALL
    neighbours and cues. The subtraction therefore has off-diagonal blocks.
    """
    if J.ndim!=5 or J.shape[-1]!=6 or any(x.shape!=J.shape[:-1]for x in (b,r,w)):
        raise ValueError("unexpected local equation dimensions")
    B,P,K,C,_=J.shape
    A=J.permute(0,2,1,3,4).reshape(B,K,P*C,6)
    W=w.transpose(1,2).reshape(B,K,P*C,1)
    R=r.transpose(1,2).reshape(B,K,P*C,1)
    H=J.new_zeros((B,K,6,K,6))
    index=torch.arange(K,device=J.device)
    H[:,index,:,index,:]=((A*W).transpose(-2,-1)@A).transpose(0,1)
    H=H.reshape(B,6*K,6*K)
    g=(A.transpose(-2,-1)@(W*R)).reshape(B,K*6)
    if eliminate:
        Cxy=((w*b)[...,None]*J).sum(-2).reshape(B,P,K*6)
        d=1.+(w*b.square()).sum((-1,-2))
        gy=(w*r*b).sum((-1,-2))
        Q=Cxy/d[...,None]
        H=H-Q.transpose(-2,-1)@Cxy
        g=g-(Q.transpose(-2,-1)@gy[...,None]).squeeze(-1)
    return H,g


def scatter(H,g,src,other,N):
    """Pull back the K differences to source and target world poses."""
    B,K=other.shape
    u=H.reshape(B,K,6,K,6)
    v=g.reshape(B,K,6)
    blocks=torch.cat((u.sum(1,keepdim=True),-u),1)
    blocks=torch.cat((blocks.sum(3,keepdim=True),-blocks),3)
    blocks=blocks.transpose(2,3).reshape(-1,6,6)
    ids=torch.cat((src[:,None],other),1)
    vector=torch.cat((v.sum(1,keepdim=True),-v),1)
    out=H.new_zeros((N*N,6,6))
    out.index_add_(0,(ids[:,:,None]*N+ids[:,None,:]).reshape(-1),blocks)
    q=g.new_zeros((N,6)).index_add_(0,ids.flatten(),vector.reshape(-1,6))
    return out.reshape(N,N,6,6).transpose(1,2).reshape(6*N,6*N),q.flatten()


def local(view,x):
    return (x-view[...,None,:3,3])@view[...,:3,:3]


def world(view,x):
    return x@view[...,:3,:3].transpose(-2,-1)+view[...,None,:3,3]


def derivative(a,X):
    return torch.cat((a*UNIT_T,torch.linalg.cross(X,a,dim=-1)*UNIT_R),-1)


def gather(image,ids,point,k):
    """Bilinear scalar values and their exact piecewise 3-D derivatives."""
    _,h,w=image.shape
    x,y,z=point.unbind(-1)
    inv=z.clamp_min(.1).reciprocal()
    u,v=k[0]*x*inv+k[2],k[1]*y*inv+k[3]
    inside=(z>.25)&(u>=0)&(u<w-1)&(v>=0)&(v<h-1)
    u,v=u.clamp(0,w-1.001),v.clamp(0,h-1.001)
    i,j=u.long(),v.long()
    a,b=u-i,v-j
    ix=(ids[...,None]*h+j)*w+i
    flat=image.reshape(-1)
    aa,ab,ba,bb=(flat[ix+offset]for offset in (0,1,w,w+1))
    left=torch.lerp(aa,ba,b)
    right=torch.lerp(ab,bb,b)
    value=torch.lerp(left,right,a)
    dx=(right-left)*k[0]*inv
    dy=torch.lerp(ba-aa,bb-ab,a)*k[1]*inv
    dz=-(dx*x+dy*y)*inv
    width=(torch.maximum(torch.maximum(aa,ab),torch.maximum(ba,bb))-
           torch.minimum(torch.minimum(aa,ab),torch.minimum(ba,bb)))
    return value,torch.stack((dx,dy,dz),-1),inside,width


def grid(depth,k,stride=4,phase=0):
    _,h,w=depth.shape
    y,x=torch.meshgrid(torch.arange((phase//stride)%stride,h,stride,device=depth.device),
                       torch.arange(phase%stride,w,stride,device=depth.device),indexing="ij")
    x,y=x.flatten(),y.flatten()
    rays=torch.stack(((x.to(depth)-k[2])/k[0],(y.to(depth)-k[3])/k[1],
                      torch.ones_like(x,dtype=depth.dtype)),-1)
    return y,x,rays


def equations(t,relative,z,gray,k,source,other,samples,*,photo=1.,geom=1.):
    """Both target clocks share the writing camera and its latent depth."""
    y,x,rays=samples
    depth=t@relative
    d=z[source[:,None],y,x]
    D=depth[source]
    X=world(D,d[...,None]*rays)
    axis=rays@D[:,:3,:3].transpose(-1,-2)
    ref,grad,visible,_=gather(gray,source,local(t[source],X),k)
    grad=grad@t[source,:3,:3].transpose(-2,-1)
    target=depth[other]
    Y=local(target,X[:,None])
    measurement,slope,active,width=gather(z,other,Y,k)
    good=(d>=.3)&(d<=8.)
    discrepancy=Y[...,2]-measurement
    ok=(good[:,None]&active&(measurement>=.3)&(measurement<=8.)&
        (width<.05+.016*measurement)&(discrepancy.abs()<.095+.018*measurement.square()))
    sigma=.012+.0025*d.square()
    dt=.012+.0025*measurement.square()
    normal=-slope
    normal[...,2]+=1.
    # Reduce grazing gradients where a one-pixel change would hide the surface.
    scale=(dt.square()+(.003*normal.norm(dim=-1)).square()).sqrt()
    normal=normal@target[...,:3,:3].transpose(-2,-1)/scale[...,None]
    rz=discrepancy/scale
    wz=ok.to(z)*geom/(1.+(.5*rz).square())
    target=t[other]
    obs,dc,seen,_=gather(gray,other,local(target,X[:,None]),k)
    rc=(obs-ref[:,None])/.065
    wc=(ok&seen&visible[:,None]).to(z)*photo/((1.+(.5*rc).square())*(1.+(.4*rz).square()))
    dc=dc@target[...,:3,:3].transpose(-2,-1)/.065
    direction=torch.stack((normal,dc),-2)
    J=derivative(direction,X[:,None,:,None])
    bz=(normal*axis[:,None]).sum(-1)
    bc=((dc-grad[:,None]/.065)*axis[:,None]).sum(-1)
    b=torch.stack((bz,bc),-1)*sigma[:,None,:,None]
    r=torch.stack((rz,rc),-1)
    w=torch.stack((wz,wc),-1)
    return tuple(p.transpose(1,2).contiguous()for p in (J,b,r,w))


def update(t,step,limit=1.):
    """Left world increment, translation in metres and rotation in radians."""
    from scipy.spatial.transform import Rotation
    delta=step.reshape(-1,6).double().cpu().numpy()
    unit=np.maximum(1.,np.linalg.norm(delta,axis=1,keepdims=True)/limit)
    delta=delta/unit
    add=np.tile(np.eye(4),(len(delta),1,1))
    add[:,:3,:3]=Rotation.from_rotvec(delta[:,3:]*UNIT_R).as_matrix()
    add[:,:3,3]=delta[:,:3]*UNIT_T
    out=t.new_tensor(add)@t
    return out


def intensity(c):
    # c is uint8 RGB; blur the photometric residual, never the geometric one.
    rgb=c.float()/255.
    y=(rgb*rgb.new_tensor([.299,.587,.114])).sum(-1)
    from torch.nn.functional import pad,avg_pool2d
    return avg_pool2d(pad(y[:,None],(1,1,1,1),mode="replicate"),3,1)[:,0]


@torch.no_grad()
def solve(t,relative,z,c,k,*,steps=6,stride=4,batch=12,neighbours=6,photo=1.,geom=1.,
          eliminate=True,damping=.001,prior=.5):
    n=len(t)
    if (n<=neighbours or t.shape!=relative.shape or t.shape!=(n,4,4) or
        z.shape!=c.shape[:-1] or len(z)!=n or c.shape[-1]!=3 or steps<1 or
        min(stride,batch)<1 or min(prior,damping,photo,geom)<0 or photo+geom==0):
        raise ValueError("inconsistent writing frames")
    ids=adjacent(t,neighbours)
    gray=intensity(c).to(z)
    initial=t.clone()
    ledger=[]
    for i in range(steps):
        samples=grid(z,k,stride,phase=(i*5+1)%(stride**2))
        H=torch.zeros((6*n,6*n),dtype=torch.double,device=t.device)
        g=H.new_zeros(6*n)
        counts=H.new_zeros(5)
        for start in range(0,n,batch):
            src=torch.arange(start,min(n,start+batch),device=t.device)
            dest=ids[src]
            J,b,r,w=equations(t,relative,z,gray,k,src,dest,samples,photo=photo,geom=geom)
            A,y=profile(J,b,r,w,eliminate=eliminate)
            L,q=scatter(A.double(),y.double(),src,dest,n)
            H+=L
            g+=q
            counts+=torch.stack(((w[...,0]>0).sum(),(w[...,1]>0).sum(),
                                 (w*r.square()).sum(),w.sum(),(w*b.square()).sum()))
        # Anchor the very first RGB pose. Never introduce reference information.
        H=.5*(H[6:,6:]+H[6:,6:].T)
        g=g[6:]
        H.diagonal().add_(prior+damping*H.diagonal().abs())
        step=torch.linalg.solve(H,-g)
        residual=(H@step+g).norm()/g.norm().clamp_min(1.e-10)
        assert torch.isfinite(step).all()and float(residual)<1.e-6
        t=update(t,torch.cat((g.new_zeros(6),step))*.85)
        a,b,err,mass,weight=counts.tolist()
        ledger.append(dict(iteration=i+1,geo=int(a),photo=int(b),weighted_error=err/max(mass,1.),
                           information=weight,relative_residual=float(residual),max_step=float(step.view(-1,6).norm(dim=-1).max())))
    assert torch.equal(t[0],initial[0]) and torch.isfinite(t).all()
    return t,ledger


@torch.no_grad()
def warp(c,z,relative,k,batch=8):
    """RGB sampled at measured depth points. Out-of-bounds pixels keep their original values."""
    from torch.nn.functional import grid_sample
    n,h,w=z.shape
    y,x,rays=grid(z,k,1)
    out=c.clone()
    for start in range(0,n,batch):
        i=slice(start,start+batch)
        p=world(relative[i],z[i].flatten(1)[...,None]*rays)
        px,py,d=p.unbind(-1)
        u=k[0]*px/d.clamp_min(.1)+k[2]
        v=k[1]*py/d.clamp_min(.1)+k[3]
        valid=(z[i].flatten(1)>=.3)&(z[i].flatten(1)<=8.)&(d>.25)&(u>=0)&(u<=w-1)&(v>=0)&(v<=h-1)
        uv=torch.stack((2.*u/(w-1)-1.,2.*v/(h-1)-1.),-1).reshape(-1,h,w,2)
        val=grid_sample(c[i].float().permute(0,3,1,2),uv.float(),align_corners=True)
        xnew=val.permute(0,2,3,1).round().clamp(0,255).byte()
        out[i]=torch.where(valid.view(-1,h,w,1),xnew,c[i])
    return out
