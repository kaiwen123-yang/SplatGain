"""Finite, coupled support changes in a Gaussian camera model.

A candidate changes the precision as well as the right side. Each source region
has two possible measurement rows, an old surface and a birth. The Woodbury
response and determinant are evaluated together, without inverting a downdate.
"""
from dataclasses import dataclass
from math import log,pi,sqrt
import torch
from .v3ae_factors import STEP,BIRTH,SLOTS
from .v3ah_choices import camera

DELTA=.35
CREDIT=2.*log(6./sqrt(2.*pi))


@dataclass
class Contact:
    direction:torch.Tensor
    error:torch.Tensor
    precision:torch.Tensor
    anchor:torch.Tensor

    def to(self,device):
        return Contact(**{k:v.to(device) for k,v in vars(self).items()})

    def check(self):
        rows,n=self.direction.shape
        if (n<1 or rows%2 or self.precision.shape!=(rows,) or self.error.shape!=(rows,)
                or self.anchor.shape!=(n+6,) or (self.precision<0).any() or (self.precision>1.).any()
                or self.anchor[:6].count_nonzero() or not all(torch.isfinite(v).all() for v in vars(self).values())):
            raise ValueError("invalid camera-contact model")
        return self


def strengths(a):
    return torch.stack((1.-a[:,0],BIRTH+a[:,1]),dim=1)


def posterior(c,w,*,leverage=False):
    # In variance-normalized coordinates the camera prior has unit precision.
    G=c.direction
    weight=w.reshape(-1)*c.precision
    Q=weight[:,None]*G
    H=G.T@Q+torch.eye(G.shape[1],device=G.device,dtype=G.dtype)
    h=-(Q.T@c.error)
    L=torch.linalg.cholesky(H)
    y=torch.cholesky_solve(h[:,None],L)[:,0]
    err=c.error+G@y
    if not leverage:
        return y,err,L
    W=torch.linalg.solve_triangular(L,G.T,upper=False).T.reshape(-1,2,G.shape[1])
    pair=W@W.transpose(1,2)
    return y,err,L,pair


def integrated(c,a,*,volume=True,reward=CREDIT):
    # Reference implementation for dense finite-state tests.
    w=strengths(a)
    y,e,L=posterior(c,w)
    score=.5*(y.square().sum()+((e.square()-reward)*c.precision*w.flatten()).sum())
    return score+L.diagonal().log().sum() if volume else score


def costs(c,a,values,*,volume=True,condition=True,reward=CREDIT,partition=False):
    """For each replaceable pair, subtract the value at the current state.

    Other groups remain fixed. Gains from changing two different regions
    simultaneously are generally not additive.
    """
    s=strengths(a)
    y,error,L,k=posterior(c,s,leverage=True)
    d=(strengths(values)[None]-s[:,None])*c.precision.reshape(-1,1,2)
    u,v=d.unbind(-1)
    e,f=error.reshape(-1,2).unbind(-1)
    e,f=e[:,None],f[:,None]
    a0,b0,c0=k[:,0,0,None],k[:,0,1,None],k[:,1,1,None]
    det=(1.+u*a0)*(1.+v*c0)-u*v*b0.square()
    if condition:
        # Signed rank updates, including one zero or two negative weights.
        quad=(u*(1.+v*c0)*e.square()+v*(1.+u*a0)*f.square()-2.*u*v*b0*e*f)/det
    else:
        quad=u*e.square()+v*f.square()
    penalty=det.log() if volume and condition else torch.zeros_like(quad)
    out=.5*(quad-reward*(u+v)+penalty)
    if partition:
        return out,det,quad,penalty
    return out-out[:,:1]


def commit(c,u):
    delta,_,_=posterior(c,strengths(u))
    return torch.cat((c.anchor[:6],c.anchor[6:]+DELTA*delta))


def sensor_rows(data,points,direction,owner,*,limit=6,chunk=8192):
    """One projected point-to-plane residual per region and action family.

    Pool only near-surface witnesses. A far return in free space reduces
    confidence, a nearer occluder is censored, and unknown depth has no vote.
    Point-to-plane rows use a fixed correspondence for this decision only.
    """
    N=len(data.T)
    if N<2 or limit<1 or len(points)!=len(owner) or direction.shape!=(len(points),3):
        raise ValueError("invalid view inventory")
    axes=data.T[:,:3,2]
    dist=torch.cdist(data.T[:,:3,3],data.T[:,:3,3])+1.5*(1.-axes@axes.T)
    dist.fill_diagonal_(torch.inf)
    neighbour=dist.argsort(dim=1,stable=True)[:,:min(limit,N-1)]
    codes=owner//SLOTS
    slots=N*SLOTS
    # Intermediates are contracted over each (source region, witness rank)
    # before allocating a column for every camera.
    K=neighbour.shape[1]
    sums=points.new_zeros(slots,K,9)
    R=data.T[:,:3,:3]
    t=data.T[:,:3,3]
    for start in range(0,len(points),chunk):
        end=start+chunk
        p=points[start:end,:3]
        norm=direction[start:end]
        idx=neighbour[codes[start:end]]
        base=t[idx]
        local=torch.einsum("bkd,bkde->bke",p[:,None]-base,R[idx])
        z=local[:,:,2]
        uv=local[:,:,:2]/z.clamp_min(.1)[...,None]*data.K.diagonal()[:2]+data.K[:2,2]
        x,y=uv.round().long().unbind(-1)
        pix=(y*160+x).clamp(0,19199)
        d=data.depth[idx,pix]
        valid=(z>.15)&(x>=0)&(x<160)&(y>=0)&(y<120)&(d>.30)&(d<8.)
        world=(R[idx]@data.xyz[idx,pix,...,None])[...,0]+base
        n=(R[idx]@data.normal[idx,pix,...,None])[...,0]
        n=torch.where(((p[:,None]-base)*n).sum(2,keepdim=True)>0.,-n,n)
        scale=(.009+.004*d.square()).clamp_max(.080)
        e=((p[:,None]-world)*n).sum(2)/scale
        band=(.025+.008*d.square()).clamp_max(.15)
        agree=(norm[:,None]*n).sum(2).abs()
        contact=valid&(abs(z-d)<1.6*band)&(agree>.60)&data.smooth[idx,pix].bool()
        farther=valid&(d>z+1.6*band)
        vote=contact.to(d.dtype)*agree.square()/(1.+.25*e.square())
        rot=torch.linalg.cross(p[:,None].expand_as(n),n,dim=-1)
        J=torch.cat((n,rot),2)*p.new_tensor(STEP)/scale[:,:,None]
        features=torch.cat((J*vote[:,:,None],(e*vote)[:,:,None],vote[:,:,None],
                 (farther|contact).to(p.dtype)[:,:,None]),2)
        sums.index_add_(0,owner[start:end].long(),features)
    total=sums[:,:,7].sum(1)
    confidence=(total/(sums[:,:,8].sum(1)+2.)).clamp(0.,1.)
    value=sums[:,:,:7]/total.clamp_min(1.e-7)[:,None,None]
    slot=torch.arange(slots,device=points.device)
    source=slot//SLOTS
    assert (neighbour[source]!=source[:,None]).all()
    G=points.new_zeros(slots,N,6)
    G[slot[:,None],neighbour[source]]=-value[:,:,:6]
    G[slot,source]=value[:,:,:6].sum(1)
    assert float(G.sum(1).abs().max())<1.e-4
    return G,value[:,:,6].sum(1),confidence


@torch.no_grad()
def form(data,src,board):
    G,e,precision=sensor_rows(data,src.field,src.direction,src.owner)
    anchor=camera(board,torch.zeros_like(board.direct),coupled=False)
    J=G[:,1:].reshape(len(G),-1)
    c=Contact(DELTA*J,e+J@anchor[6:],precision,anchor)
    return c.check()
