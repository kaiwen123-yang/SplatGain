"""A bounded alternative surface on each ray and one shared, robust camera update."""
from typing import NamedTuple
import torch


class Response(NamedTuple):
    twist: torch.Tensor
    old: torch.Tensor
    new: torch.Tensor
    force: torch.Tensor
    cross: torch.Tensor
    leverage: torch.Tensor
    pressure: torch.Tensor
    stiffness: torch.Tensor
    active: torch.Tensor
    stationarity: torch.Tensor
    odds: torch.Tensor


def interval(features):
    """Return floor and ceiling from confirmed support and observed free space only."""
    old,extra=features.unbind(-2)
    lo=.60*old[...,1]*extra[...,0]
    hi=1.-.85*extra[...,1]
    return lo,hi


def scalar(t,b,a,mu,p,lo,hi,cap):
    """Profile out the old surface and a bounded switch under Huber force clipping.

    a is the effective stiffness after removing the old surface.
    cap is a force limit, not a distance cutoff.
    """
    ratio=a*mu/(mu+a*b.square())
    free=ratio*(t-b*p)
    u0=(p+b*free/mu).clamp(min=lo,max=hi)
    trial=a*(t-b*u0)
    q=trial.clamp(min=-cap,max=cap)
    target=p+b*q/mu
    u=target.clamp(min=lo,max=hi)
    side=(target<lo).to(t.dtype)-(target>hi).to(t.dtype)
    stiffness=torch.where(side==0,ratio,a)*(trial.abs()<cap)
    pressure=b*q-mu*(u-p)
    return q,u,stiffness,side,pressure


def energy(t,b,a,mu,p,lo,hi,cap):
    """The convex profiled objective, including the Huber linear branches."""
    q,u,_,_,_=scalar(t,b,a,mu,p,lo,hi,cap)
    return (q*(t-b*u-.5*q/a)+.5*mu*(u-p).square()).sum(-1)


def action(j,x):
    return (j@x.unsqueeze(-1)).squeeze(-1)


def system(j,d,s):
    return torch.diag_embed(d)+(j.transpose(-1,-2)*s.unsqueeze(-2))@j


def linear(h,v):
    return torch.linalg.solve_ex(h,v,check_errors=False).result


def direction(j,d,x,q,s):
    gradient=d*x-action(j.transpose(-1,-2),q)
    delta=linear(system(j,d,s),gradient.unsqueeze(-1)).squeeze(-1)
    return gradient,delta


@torch.no_grad()
def search(r,j,b,a,mu,p,d,lo,hi,cap,steps):
    """Batched damped semismooth Newton steps on six camera parameters."""
    x=torch.zeros_like(d)
    scale=x.new_tensor([1.,.5,.25,.125,.0625,.03125,.015625,0.])
    # Armijo candidates use a common line. Tiny Newton steps take the full update,
    # as the objective difference may round to zero in single precision.
    for _ in range(steps):
        t=r-action(j,x)
        q,_,s,_,_=scalar(t,b,a,mu,p,lo,hi,cap)
        grad,delta=direction(j,d,x,q,s)
        candidates=x.unsqueeze(1)-scale[:,None]*delta.unsqueeze(1)
        new=t.unsqueeze(1)+scale[:,None]*action(j,delta).unsqueeze(1)
        cost=energy(new,*(v.unsqueeze(1)for v in (b,a,mu,p,lo,hi,cap)))
        cost+=.5*(d.unsqueeze(1)*candidates.square()).sum(-1)
        decrease=(grad*delta).sum(-1,keepdim=True).clamp_min(0.)
        choices=cost<=cost[:,-1:]-.05*decrease*scale
        ids=choices.to(torch.int32).argmax(1)
        small=decrease<torch.finfo(r.dtype).eps*8.*(1.+cost[:,-1:].abs())
        amount=torch.where(small,scale[0],scale[ids,None])
        x=x-delta*amount
    return x


def solve(r,j,b,w,lam,mu,p,d,lo,hi,cap,*,steps=5,movable=True):
    """Recover the local implicit derivative using the final active set.

    Away from kinks this is the derivative at a stationary solution. A nonzero
    stationarity residual indicates approximation error and must be reported.
    """
    if steps<1:
        raise ValueError("positive iteration count required")
    if not movable:
        j=j*0.
    a=(w.reciprocal()+lam.reciprocal()).reciprocal()
    point=search(r,j,b,a,mu,p,d,lo,hi,cap,steps)
    t0=r-action(j,point)
    q0,_,s0,_,_=scalar(t0,b,a,mu,p,lo,hi,cap)
    _,delta=direction(j,d,point,q0,s0)
    # Keep the line-searched forward value. Differentiate the Newton fixed point.
    x=point+(delta.detach()-delta)
    t=r-action(j,x)
    q,u,s,side,pressure=scalar(t,b,a,mu,p,lo,hi,cap)
    h=system(j,d,s)
    projection=j@linear(h,j.transpose(-1,-2))
    leverage=projection.diagonal(dim1=-2,dim2=-1)*s
    # Column k asks what a unit inward move of a *binding* endpoint does to b_i q_i.
    # The diagonal has a different direct term and is omitted from these messages.
    coeff=s*b
    directed=projection*coeff.unsqueeze(-1)*(coeff*side).unsqueeze(-2)
    directed=directed-torch.diag_embed(directed.diagonal(dim1=-2,dim2=-1))
    # Shift the candidate prior and both endpoints by the same log-odds amount.
    # The active coordinate changes at rate v(1-v), preserving the interval order.
    v=torch.where(side>0,lo,torch.where(side<0,hi,p))
    odds=projection*coeff.unsqueeze(-1)*(coeff*v*(1.-v)).unsqueeze(-2)
    odds=odds-torch.diag_embed(odds.diagonal(dim1=-2,dim2=-1))
    gradient=d*x-action(j.transpose(-1,-2),q)
    stationarity=gradient.norm(dim=-1)/(1.+(d*x).norm(dim=-1))
    return Response(x,q/lam,u,q,directed,leverage,pressure,s,side,stationarity,odds)
