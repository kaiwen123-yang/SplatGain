"""A one-sided, non-increasing perturbation of the actual 3D Gaussian density."""
import ctypes
from pathlib import Path
import math
import numpy as np
import torch

from .v8_support import edited

VARIANTS=("paired","pooled","centre","symmetric","reversed","weak","strong","strict","displaced","bounded")


def observations(lib,g,t,k,depth,group,threads=3):
    n,h,w=depth.shape
    if (t.shape!=(n,4,4)or len(k)!=4 or group.shape!=(n,)or set(map(int,group))!={0,1} or
            g.shape!=(len(g),14)or depth.dtype!=np.uint16 or not np.isfinite(t).all()):
        raise ValueError("inconsistent support evidence")
    fn=ctypes.CDLL(str(Path(lib).resolve())).sg_tangent_support
    fn.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*6
    fn.restype=ctypes.c_int
    out=np.zeros((len(g),2,9,3),dtype=np.int32)
    arrays=[np.ascontiguousarray(v,dtype=dtype)for v,dtype in (
        (k,"d"),(np.linalg.inv(t.astype("d"))[:,:3,:],"d"),(depth,"<u2"),(group,"u1"),(g,"f"),(out,"i4"))]
    rc=fn(n,len(g),h,w,threads,*(v.ctypes.data for v in arrays))
    if rc or (out[...,2]>out[...,1]).any()or (out[...,0]+out[...,1]>n).any():
        raise ArithmeticError("invalid support ledger")
    return out


def quadrature(like):
    step=like.new_tensor([-math.sqrt(3.),0.,math.sqrt(3.)])
    x,y=torch.meshgrid(step,step,indexing="ij")
    u=like.new_tensor([1./6.,2./3.,1./6.])
    w=u[:,None]*u[None]
    return torch.stack([torch.ones_like(x),x,y],-1).reshape(9,3),w.flatten()


def axes(like):
    angles=torch.arange(16,dtype=like.dtype,device=like.device)*(math.pi/8.)
    a=torch.stack([angles.cos(),angles.sin()],1)
    blocks=[like.new_tensor([[1.,0.,0.]])]
    for r in (0.,.45,1.,2.):
        u=a[:8]if r==0. else a
        blocks.append(torch.cat((like.new_full((len(u),1),r),u),1))
    return torch.nn.functional.normalize(torch.cat(blocks),dim=1)


def proposal(votes,mode):
    """Choose a direction with positive margin in both sets from a fixed dictionary."""
    if mode not in VARIANTS or votes.shape[1:]!=(2,9,3):
        raise ValueError("invalid attenuation policy")
    votes=votes.to(torch.float32)
    nodes,weight=quadrature(votes)
    directions=axes(votes)
    if mode=="centre":
        directions=directions[:1]
    if mode=="symmetric":
        directions=directions[1:9]
    hit,free,clear=votes.unbind(-1)
    if mode=="pooled":
        hit,free,clear=(v.sum(1,keepdim=True)for v in (hit,free,clear))
    positive=clear if mode=="strict"else (.65*clear+.35*free)
    margin=(positive-.50*hit)/(hit+free+2.)
    basis=weight[:,None]*(nodes@directions.T).square()
    scores=(margin@basis).amin(1)
    best,index=scores.max(-1)
    b=directions[index].clone()
    eta=best.clamp_min(0.)*{"weak":.40,"strong":2.40}.get(mode,1.2)
    if mode=="reversed":
        b[:,0]*=-1.
    if mode=="displaced":
        eta=eta.roll(len(votes)//2,0)
        b=b.roll(len(votes)//2,0)
    return b,eta


def shift_field(g,b,eta):
    """Complete the square for exp[-eta/2 (b0+bx*u+by*v)^2] in tangent units."""
    if (g.shape!=(len(g),14)or b.shape!=(len(g),3)or eta.shape!=(len(g),)
        or not torch.isfinite(eta).all()or (eta<0.).any()):
        raise ValueError("invalid precision update")
    c,x,y=b.unbind(-1)
    a,d=g[:,7:9].unbind(-1)
    factor=eta/(1.+eta*(x.square()+y.square()))
    u,v=-factor*c*x*a,-factor*c*y*d
    xx,yy,xy=(1.-factor*x.square())*a.square(),(1.-factor*y.square())*d.square(),-factor*x*y*a*d
    angle=.5*torch.atan2(2.*xy,xx-yy)
    angle=torch.where(angle>torch.pi/4,angle-torch.pi/2,angle)
    angle=torch.where(angle< -torch.pi/4,angle+torch.pi/2,angle)
    angle=torch.where(xy==0.,0.,angle)
    cs,sn=angle.cos(),angle.sin()
    sa=(cs.square()*xx+2.*cs*sn*xy+sn.square()*yy).clamp_min(1.e-16).sqrt()
    sd=(cs.square()*yy-2.*cs*sn*xy+sn.square()*xx).clamp_min(1.e-16).sqrt()
    scale=torch.stack((sa/a,sd/d),1)
    area=(1.+eta*(x.square()+y.square())).rsqrt()
    result=edited(g,(None,angle,scale,area),"tensor")
    w,i,j,k=g[:,3:7].unbind(1)
    X=torch.stack((1.-2.*(j*j+k*k),2.*(i*j+w*k),2.*(i*k-w*j)),1)
    Y=torch.stack((2.*(i*j-w*k),1.-2.*(i*i+k*k),2.*(j*k+w*i)),1)
    result[:,:3]+=u[:,None]*X+v[:,None]*Y
    result[:,10]*=torch.exp(-.5*factor*c.square())
    result=torch.where((eta>0.)[:,None],result,g)
    # Guard the analytic mass relation before wire quantization.
    ratio=result[:,7:9].prod(1)/g[:,7:9].prod(1)
    if not torch.allclose(ratio,area,atol=2.e-5,rtol=1.e-5):
        raise ArithmeticError("determinant mismatch")
    return result,area


def correct(g,votes,mode,chunk=32768):
    out=[]
    stats=[]
    for x,q in zip(g.split(chunk),votes.split(chunk),strict=True):
        b,a=proposal(q,mode)
        if mode=="bounded":
            # Limit pre-quantization displacement without breaking the density identity.
            movement=b[:,0].abs()*(b[:,1:]*x[:,7:9]).norm(dim=1)
            extra=movement-.020*b[:,1:].square().sum(1)
            a=torch.minimum(a,.020/extra.clamp_min(1.e-10))
        v,w=shift_field(x,b,a)
        out.append(v)
        stats.append(torch.stack([a,w,(v[:,:3]-x[:,:3]).norm(dim=1),
                                  (b[:,0]!=0.)&((b[:,1:]!=0.).any(1))&(a>0.)],1))
    return torch.cat(out),torch.cat(stats)
