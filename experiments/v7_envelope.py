"""Post-seal necessary conditions, no production map output or model fitting."""
import numpy as np


def absorption(a):
    previous=np.concatenate([np.ones_like(a[...,:1]),np.cumprod(1.-a[...,:-1],-1)],axis=-1)
    return a*previous


def limits(alpha,z,mass=.5):
    """Tight independent optical extrema in the continuous, non-terminating relaxation.

    Any feasible weights of total A>=mass can be uniformly scaled to mass.
    For sorted depths the minimum and maximum put as much mass as possible
    in each prefix and suffix respectively. The maximal suffix contribution
    at fixed A is (1-A) * (1-T_suffix) / T_suffix, capped by A.
    """
    if not 0<mass<1 or alpha.shape!=z.shape or z.shape[-1]<1:
        raise ValueError("expected nonempty sorted ray lists")
    if np.any((alpha<0.)|(alpha>1.)) or not np.isfinite(z).all():
        raise ValueError("invalid attenuation data")
    # Mask padding so that it cannot participate in a depth ordering test.
    order=np.maximum.accumulate(np.where(alpha>0,z,-np.inf),axis=-1)
    if np.any((alpha>0)&(z<order-1.e-6)):
        raise ValueError("ray not in order of depth")
    before=np.cumprod(1.-alpha,axis=-1)
    cumulative=np.minimum(mass,1.-before)
    l=np.diff(cumulative,axis=-1,prepend=0.)
    reverse=np.cumprod(1.-alpha[...,::-1],axis=-1)
    tail=np.minimum(mass,(1.-mass)*(1.-reverse)/np.maximum(reverse,1.e-15))
    u=np.diff(tail,axis=-1,prepend=0.)[...,::-1]
    possible=1.-before[...,-1]>=mass-1.e-10
    lower=(l*z).sum(-1)/mass
    upper=(u*z).sum(-1)/mass
    return possible,lower,upper


def feasible(alpha,z,target,slack=0.):
    if z.shape[-2]!=3 or z.shape[:-1]!=target.shape:
        raise ValueError("expected left, centre, right rays with matching target depths")
    present,near,far=limits(alpha,z,mass=.5-slack)
    lo=np.maximum(np.maximum(near,.30-slack),target-.10-slack)
    hi=np.minimum(np.minimum(far,8.+slack),target+.10+slack)
    band=present&(lo<=hi+1.e-10)
    possible=band.all(-1)&(np.minimum(hi[...,0],hi[...,2])-lo[...,1]>.1000001-slack)
    return dict(covered=present.all(-1),center=band[...,1],sides=band[...,[0,2]].all(-1),
                bands=band.all(-1),envelope=possible)


def intensity(gate,z):
    # The installed renderer discards the contribution that would trigger early termination.
    a=np.where(gate>=1./255.,np.minimum(.999,gate),0.)
    weights=absorption(a)*(np.cumprod(1.-a,axis=-1)>1.e-4)
    A=weights.sum(-1)
    return (weights*z).sum(-1)/np.maximum(A,1.e-12),A


def hits(d,a,ref,margin=0.):
    valid=(a>=.5+margin)&(d>=.3+margin)&(d<=8.-margin)&(abs(d-ref)<=.1-margin)
    return valid.all(-1)&(np.minimum(d[...,0],d[...,2])-d[...,1]>.1000001+margin)
