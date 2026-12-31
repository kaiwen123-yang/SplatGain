"""A newborn is rigidly attached to its measuring camera. Only old matches can move that camera."""
from typing import NamedTuple
import torch

from .v8_bound import action,linear,system


class Motion(NamedTuple):
    twist: torch.Tensor
    old: torch.Tensor
    new: torch.Tensor
    force: torch.Tensor
    leverage: torch.Tensor
    cross: torch.Tensor
    leave_out: torch.Tensor
    energy: torch.Tensor
    relative_update: torch.Tensor


def given_switch(r,j,w,lam,d,u):
    """The exact camera and old-surface block minimizer when the assignments are held fixed."""
    data=w*(1.-u).square()
    gamma=lam*data/(lam+data)
    jt=j.transpose(-1,-2)
    h=system(j,d,gamma)
    basis=linear(h,jt)
    xi=action(basis,gamma*r)
    t=r-action(j,xi)
    q=gamma*t
    return xi,q/lam,t,gamma,basis


def choose(t,y,w,mu,p,lo,hi):
    load=w*(t-y).square()
    return ((load+mu*p)/(load+mu)).clamp(min=lo,max=hi)


def energy(r,j,x,y,u,w,lam,mu,p,d):
    error=r-action(j,x)-y
    surface=w*((1.-u)*error).square()+lam*y.square()+mu*(u-p).square()
    return .5*((d*x.square()).sum(-1)+surface.sum(-1))


def derive(j,r,w,lam,d,u):
    """At fixed input parameters return d(t_i)/d(u_j) with the re-solved camera."""
    xi,y,t,gamma,basis=given_switch(r,j,w,lam,d,u)
    slope=-2.*w*(1.-u)*(lam/(lam+w*(1.-u).square())).square()
    gram=j@basis
    cross=-gram*(slope*t).unsqueeze(-2)
    return xi,y,t,gamma,gram,cross


def solve(r,j,w,lam,mu,p,d,lo,hi,*,steps=3,movable=True):
    """Block coordinate descent. No claim of a global optimum of the coupled problem."""
    if steps<0:
        raise ValueError("negative block count")
    if not movable:
        j=torch.zeros_like(j)
    u=p.clamp(min=lo,max=hi)
    for _ in range(steps):
        _,y,t,_,_=given_switch(r,j,w,lam,d,u)
        u=choose(t,y,w,mu,p,lo,hi)
    xi,y,t,gamma,gram,cross=derive(j,r,w,lam,d,u)
    leverage=gram.diagonal(dim1=-2,dim2=-1)*gamma
    leave=t/(1.-leverage).clamp_min(1.e-5)
    move=(choose(t,y,w,mu,p,lo,hi)-u).abs().amax(-1)
    return Motion(xi,y,u,gamma*t,leverage,cross,leave,energy(r,j,xi,y,u,w,lam,mu,p,d),move)
