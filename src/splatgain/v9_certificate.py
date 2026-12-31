"""Sufficient stability conditions for hard geometric actions after an intervention."""
import torch
from .v9_strips import JITTER


def margins(x,margin=.08):
    z=x.double().clone()
    z[...,1:]-=margin
    top,idx=z.topk(2,dim=-1)
    return idx[...,0],top[...,0]-top[...,1]


def mass(logits):
    prior=-.5*logits.new_tensor(JITTER,dtype=torch.double).square().sum(1)/1.5**2
    return prior+logits.double().logsumexp(-1).sum(1)


def keep(left,right,live,margin=.08):
    """Elementwise perturbations at each camera and cell bound a change in its log factor.

    The bound covers any perturbation no larger than the measured score changes
    in each (cell, rotation). It assumes the same discrete options and priors.
    """
    if left.shape!=right.shape or left.shape[2:]!=(9,4)or live.shape!=left.shape[:2]:
        raise ValueError("different camera action sets")
    a,b=mass(left),mass(right)
    eps=(left.double()-right.double()).abs().amax(-1)
    if not torch.isfinite(eps).all()or eps[~live].any():
        raise ValueError("invalid score envelope")
    radius=eps.sum(1)
    if ((a-b).abs()>radius+1.e-8).any():
        raise ArithmeticError("local log partition bound failed")
    winner=a.argmax(1)
    lower=(a-radius).gather(1,winner[:,None])
    possible=a+radius>=lower-1.e-6
    camera=possible.sum(1)==1
    action,gap=margins(left,margin)
    target=action.gather(2,winner[:,None,None].expand(-1,live.shape[1],1))
    accepted=(action==target)&(gap>2.*eps+1.e-6)
    fixed=(accepted|~possible[:,None]).all(2)&live
    # For a new point, a change in the winning camera can change its physical location.
    physical=fixed&(camera[:,None]|(target.squeeze(-1)<2))
    return camera,fixed,physical,possible,eps


def response(probability,posterior,live):
    """Exact within-camera covariance and support upper bounds for different cells."""
    x=probability[...,2:].double().sum(-1)
    p=posterior.double()
    p=p/p.sum(-1,keepdim=True)
    centred=x-(x*p[:,None]).sum(-1,keepdim=True)
    cov=(centred*p[:,None])@centred.transpose(-1,-2)
    var=cov.diagonal(dim1=-2,dim2=-1)
    spread=x.amax(-1)-x.amin(-1)
    cap=(1.-p.max(-1).values).clamp_min(0.)[:,None]*spread.square()
    bound=torch.minimum(cap,.25*spread.square())
    if (var>bound+1.e-10).any()or (cov.square()>var[:,:,None]*var[:,None,:]+1.e-10).any():
        raise ArithmeticError("finite camera variance bound failed")
    other=live[:,:,None]&live[:,None,:]&~torch.eye(live.shape[1],device=x.device,dtype=torch.bool)[None]
    return var,spread,torch.where(other,cov,0.),bound
