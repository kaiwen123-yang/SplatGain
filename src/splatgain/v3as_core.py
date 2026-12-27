"""Cap a tangential footprint contraction and protect the original single-kernel core.

The bound is for one unnormalized projected Gaussian with a fixed projection
Jacobian and positive pixel floor. It says nothing about the depth of a mixture.
"""
from dataclasses import dataclass
import numpy as np


def peak(logit):
    return np.exp(-np.logaddexp(0., -np.asarray(logit,dtype="d")))


@dataclass
class Restriction:
    log_scale: np.ndarray
    logit: np.ndarray
    radius: np.ndarray
    capped: np.ndarray
    slack: np.ndarray


def protect(before, requested, logit, *, radius=None, threshold=.5, maximum=.99):
    """Use a common contraction cap, then compensate exactly for the worst axis.

    With radius omitted, keep all locations at which the undisturbed kernel
    reaches the threshold. A peak already above the maximum has no headroom.
    Precision of the stored scales and logit is accounted for after conversion.
    """
    b = np.asarray(before)
    t = np.asarray(requested)
    l = np.asarray(logit)
    if (b.ndim != 2 or not len(b) or b.shape[1]!=3 or t.shape!=b.shape or l.shape!=(len(b),)
            or not all(x.dtype.kind=="f" and x.dtype.itemsize>=4 and np.isfinite(x).all() for x in (b,t,l))
            or not 0.<threshold<maximum<1. or (np.abs(l)>24.).any()):
        raise ValueError("invalid kernel shape, precision, peak or threshold")
    if (not np.array_equal(b[:,0], b[:,1]) or not np.array_equal(b[:,2], t[:,2])
            or (b[:,:2]<t[:,:2]).any()):
        raise ValueError("expected a circular source with tangent-only contraction")
    if radius is not None and (not np.isscalar(radius) or not 0.<float(radius)<=5.):
        raise ValueError("invalid core radius")
    a = peak(l)
    if radius is None:
        if np.any(a<=threshold):
            raise ValueError("an opacity contour needs an active source")
        r2 = 2.*np.log(a/threshold)
    else:
        r2 = np.full_like(a,float(radius)**2)
    logroom = np.maximum(np.log(maximum/a),0.)
    cap = .5*np.log1p(2.*logroom/r2)
    desired = b[:,:2].astype("d")-t[:,:2].astype("d")
    result = b.copy()
    result[:,:2] = b[:,:2].astype("d")-np.minimum(desired,cap[:,None])
    # Round a cap violation back towards the original width, never away from it.
    diff = b[:,:2].astype("d")-result[:,:2]
    breach = diff>cap[:,None]
    result[:,:2] = np.where(breach,np.nextafter(result[:,:2],b[:,:2]),result[:,:2])
    worst = (b[:,:2].astype("d")-result[:,:2]).max(1)
    cost = .5*r2*np.expm1(2.*worst)
    target = a*np.exp(cost)
    logits = np.where(worst>0.,np.log(target)-np.log1p(-target),l).astype(l.dtype)
    up = np.nextafter(logits,np.full_like(logits,np.inf))
    logits = np.where((peak(logits)<target) & (peak(up)<=maximum) & (worst>0.),up,logits)
    # Never move an already saturated original.
    logits = np.where((peak(logits)>maximum)&(worst>0.),np.nextafter(logits,l),logits)
    slack = np.log(peak(logits)/a)-cost
    if (slack.min() < -1.e-7 or (peak(logits)>np.maximum(a,maximum)+1.e-12).any()
            or (logits<l).any() or (worst<0.).any() or (worst>cap+1.e-12).any()):
        raise ArithmeticError("failed single-kernel certificate")
    return Restriction(result, logits, np.sqrt(r2), desired.max(1)>cap, slack)


def equal_area(before, after):
    """Same per-point 3-D tangent area, original in-plane orientation."""
    delta = after[:,:2].astype("d").mean(1)
    other = before.copy()
    other[:,:2] = delta[:,None]
    return other
