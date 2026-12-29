"""Conditional evidence for every pose / shared old displacement / free depth subset."""
import torch
from .v7_factorial import decompose


def masks(x):
    return x.new_tensor([[int(bool(s&b))for b in (1,2,4)]for s in range(8)])


def energies(b,terms,x,u0,variance):
    """Pose and the old prior are supplied by all other sites, never by this ray alone.

    For a given subset, integrate only its active scalar coordinates (old,new).
    Fixed-zero coordinates become identity blocks. This keeps the determinant
    and prior normalization valid for all ranks including a camera-only subset.
    """
    W,Q,link,old,new=terms
    J,A,B=b["J"],b["A"],b["B"]
    y=b["obs"]
    r=b["before"]
    d=b["resid"]
    c,o,n=masks(d).unbind(-1)
    v=lambda a:a[...,None]
    # Two states of the external pose prediction, no 8 x feature materialization.
    delta=(J*x.unsqueeze(-2)).sum(-1)
    delta_d=(b["L"]*x).sum(-1)
    base=v((W*y.square()).sum(-1))+v((W*(delta.square()-2.*y*delta)).sum(-1))*c
    cross=v((W*A*y).sum(-1))-v((W*A*delta).sum(-1))*c
    obs=v(d)-v(delta_d)*c
    # Opening the association weakens a normalized match likelihood.
    tau=v(link)*(1.-.985*n)
    obs_cost=tau*obs.square()-torch.log(1.-.985*n)*v(b["match"].to(y.dtype))
    precision=b["match"].to(y.dtype)/(.45+variance.clamp_min(0.))
    P=v(old+precision)
    S=v(new)
    a=(v((Q*B.square()).sum(-1))+P+tau)*o+(1.-o)
    f=(v((W*A.square()).sum(-1))+S+tau)*n+(1.-n)
    l=tau*o*n
    yo=(v((Q*r*B).sum(-1)+precision*u0)-tau*obs)*o
    yn=(cross+tau*obs)*n
    det=(a*f-l.square()).clamp_min(1.e-8)
    old_est=(f*yo+l*yn)/det
    new_est=(a*yn+l*yo)/det
    # The leave-out old prediction is available only in the active-old alternative.
    # Its normalizer and completion-of-the-square constant are accounted for here.
    normalizer=det/((P*o+1.-o)*(S*n+1.-n))
    objective=base+v((Q*r.square()).sum(-1))+obs_cost+v((old+precision)*(precision*u0/(old+precision)).square())*o
    residual=objective-old_est*yo-new_est*yn
    energy=residual+normalizer.log()
    return energy,old_est,new_est,obs+old_est-new_est


def descriptor(b,w,x,old,variance):
    energy,u,v,depth=energies(b,w,x,old,variance)
    phi,interactions=decompose(energy)
    tag=masks(energy)
    flags=tag.expand(*energy.shape,3)
    share=phi.unsqueeze(-2)*flags
    delta=energy[...,:1]-energy
    # Signed interaction for each proposed subset relative to its singleton effects.
    solo=interactions[...,:3]
    joint=delta-(solo[...,None,:]*flags).sum(-1)
    features=torch.stack([energy,delta,joint,u,v,depth,u-old[...,None],
                      (v-u),variance[...,None].expand_as(energy)],-1)
    return torch.cat([flags,features.asinh(),share.asinh()],-1)


def neutral(x):
    flags=masks(x).expand(*x.shape[:2],8,3)
    return torch.cat([flags,x.new_zeros(*flags.shape[:-1],12)],-1)
