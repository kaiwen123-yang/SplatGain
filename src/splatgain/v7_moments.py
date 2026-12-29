"""Equivalent profiles of colocated deposits: match central absorption, image integral or second moment."""
from math import comb
import torch


def moments(alpha,count):
    """Radial integrals for u = exp(-rho^2/2), ignoring the pixel variance and finite renderer cutoffs."""
    if count not in (1,2,4):
        raise ValueError("supported optical multiplicities are 1, 2 and 4")
    if not torch.isfinite(alpha).all()or (alpha<0).any()or (alpha>1).any():
        raise ValueError("opacity outside the probability simplex")
    a=alpha.double()
    child=-torch.expm1(torch.log1p(-a)/count)
    area=torch.zeros_like(child)
    second=torch.zeros_like(child)
    for j in range(1,count+1):
        coefficient=(-1.)**(j+1)*comb(count,j)*child.pow(j)
        area+=coefficient/j
        second+=coefficient/(j*j)
    return child.to(alpha),area.to(alpha),second.to(alpha)


def equivalent(a,count,law):
    child,i0,i1=moments(a,count)
    safe=1.e-12
    if law=="area":
        alpha=a
        variance=i0/a.clamp_min(safe)
    elif law=="two":
        variance=i1/i0.clamp_min(safe)
        alpha=(i0.square()/i1.clamp_min(safe)).clamp_max(1.)
        # When the unconstrained peak exceeds one, keep the feasible peak and the zeroth moment.
        variance=torch.maximum(variance,i0)
    elif law=="peak":
        alpha=i0.clamp_max(1.)
        variance=torch.ones_like(a)
    elif law=="outer":
        alpha=a
        variance=count*child/a.clamp_min(safe)
    else:
        raise ValueError(law)
    return alpha,torch.where(a>0.,variance.sqrt(),torch.ones_like(a))


def change(field,amount,count,law):
    if amount.shape!=(len(field),)or (amount<0).any()or (amount>1.).any():
        raise ValueError("strength must be a per-splat fraction")
    a=field[:,10]
    alpha,stretch=equivalent(a,count,law)
    q=field.clone()
    q[:,10]=torch.lerp(a,alpha,amount)
    q[:,7:10]=field[:,7:10]*(1.+amount*(stretch.square()-1.))[:,None].sqrt()
    return q


def duplicate(field,amount,count=2):
    if not ((amount==0.)|(amount==1.)).all():
        raise ValueError("binary test requires a common choice at each location")
    a=field[:,10]
    child=moments(a,count)[0]
    q=field[:,None].expand(-1,count,-1).contiguous()
    q[:,:,10]=torch.where(amount[:,None]>0.,child[:,None],0.)
    q[:,0,10]=torch.where(amount>0.,child,a)
    return q.flatten(0,1)


def collapse(left,right,gate):
    """One 3-D Gaussian for a pair, in the pair's original local frame.

    Include the squared between-centre offsets on the diagonals. Retain both
    component masses and use the calibrated single-deposit footprint model.
    """
    if left.shape!=right.shape or gate.shape!=(len(left),):
        raise ValueError("mismatched correspondence list")
    if not torch.equal(left[:,3:7],right[:,3:7]):
        raise ValueError("only aligned rotations can be collapsed")
    p=left[:,10];q=right[:,10]
    a=moments(p,2)[0]
    b=moments(q,2)[0]
    # Use undivided second endpoint wherever the optical contour was protected.
    a=torch.where(gate,torch.zeros_like(a),a)
    b=torch.where(gate,q,b)
    mass=a+b-.5*a*b
    pa=(a-.25*a*b)/mass.clamp_min(1.e-9)
    pa=torch.where(mass>0.,pa,0.)
    pb=1.-pa
    center=pa[:,None]*left[:,:3]+pb[:,None]*right[:,:3]
    offset=left[:,:3]-right[:,:3]
    # Inverse unit-quaternion rotation of the offset.
    w=left[:,3:4];v=-left[:,4:7]
    t=2.*torch.cross(v,offset,dim=-1)
    local=offset+w*t+torch.cross(v,t,dim=-1)
    peak=1.-(1.-a)*(1.-b)
    factor=torch.where(peak>0.,mass/peak.clamp_min(1.e-8),torch.ones_like(peak))
    var=factor[:,None]*(pa[:,None]*left[:,7:10].square()+pb[:,None]*right[:,7:10].square())
    var+=(pa*pb)[:,None]*local.square()
    color=pa[:,None]*left[:,11:]+pb[:,None]*right[:,11:]
    result=torch.cat([center,left[:,3:7],var.sqrt(),peak[:,None],color],-1)
    return torch.where(gate[:,None],right,result)
