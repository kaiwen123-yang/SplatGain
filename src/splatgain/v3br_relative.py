"""Separate all-old drift from the camera increment induced by a specified surface action."""
import torch
from .v3bl_contact import Contact,DELTA,posterior,strengths


def current(c,u):
    return c.precision*strengths(u).flatten()


def change(c,u):
    """Return all-old, joint, recentered and score-centered increments in camera coordinates."""
    empty=torch.zeros_like(u)
    empty[:,1]=-.25
    y0,e0,L0=posterior(c,strengths(empty))
    y,e,L=posterior(c,strengths(u))
    d=current(c,u)-current(c,empty)
    def solve(rhs):
        drive=-(c.direction.T@(d*rhs))
        return torch.cholesky_solve(drive[:,None],L)[:,0]
    carry=solve(e0)
    zeroed=solve(c.error)
    def expand(t):
        return torch.cat((c.anchor[:6],t*DELTA))
    return expand(y0),expand(y),expand(carry),expand(zeroed)


def alternatives(c,u):
    a,b,x,y=change(c,u)
    if not torch.allclose(b-a,x,atol=2.e-4,rtol=3.e-4):
        raise ArithmeticError("inconsistent finite camera difference")
    zero=c.anchor
    return dict(origin=zero,common=zero+a,joint=zero+b,relative=zero+x,
                centered=zero+y,reverse=zero-x,half=zero+.5*x,double=zero+2.*x)
