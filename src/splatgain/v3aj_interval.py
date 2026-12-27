"""Feasibility of a depth hit along a ray with a single variable contributor."""
import numpy as np


def absorb_interval(prefix_t, prefix_m, tail_a, tail_m, z, truth, *, eps=.1, minimum=.5):
    """Find every a in [0,1] satisfying the depth tolerance and coverage.

    Prefix transmittance and first moment are accumulated from the camera.
    Tail alpha and first moment are local, i.e. before multiplication by
    prefix_t or (1-a). The depth order and all other splats are frozen.
    """
    t, p, b, m, z, d = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64)
                                             for x in (prefix_t, prefix_m, tail_a, tail_m, z, truth)])
    if (eps <= 0 or not 0. < minimum <= 1. or not np.isfinite(eps) or
            not all(np.isfinite(x).all() for x in (t, p, b, m, z, d)) or
            (p < 0.).any() or (m < 0.).any() or (z <= 0.).any() or (d <= 0.).any() or
            ((t < 0.) | (t > 1.) | (b < 0.) | (b > 1.)).any()):
        raise ValueError("invalid ray")
    a0, a1 = 1.-t+t*b, t*(1.-b)
    m0, m1 = p+t*m, t*(z-m)
    lo, hi, ok = np.zeros_like(t), np.ones_like(t), np.ones_like(t, dtype=bool)
    # Intersect c + a k >= 0. Handle zero slope explicitly, including full occlusion.
    for c, k in ((a0-minimum, a1), (m0-(d-eps)*a0, m1-(d-eps)*a1),
                 ((d+eps)*a0-m0, (d+eps)*a1-m1)):
        root = -c/np.where(k != 0., k, 1.)
        lo = np.where(k > 0., np.maximum(lo, root), lo)
        hi = np.where(k < 0., np.minimum(hi, root), hi)
        ok &= (k != 0.) | (c >= 0.)
    return lo, hi, ok & (lo <= hi)


def widths(gap, radius, drift, peak=.98, *, eps=.1, floor=.3):
    """A co-depth foreground splat in front of an opaque, parallel backing plane.

    Return lower/upper admissible *projected* Gaussian standard deviations in pixels.
    Sensitivity model: only a lateral displacement along the sampled diameter.
    A gap greater than 0.30 m also guarantees the two 0.1 m discontinuities when eps=.1.
    """
    gap, radius, drift, peak = np.broadcast_arrays(*[np.asarray(x, dtype="d")
                                                    for x in (gap, radius, drift, peak)])
    if (not all(np.isfinite(x).all() for x in (gap, radius, drift, peak)) or
            not np.isfinite(eps) or not np.isfinite(floor) or eps <= 0. or floor <= 0.
            or (gap <= 2.*eps).any() or (radius <= 0.).any()
            or (drift < 0.).any() or (peak <= 0.).any() or (peak > 1.).any()):
        raise ValueError("require a genuine depth break and finite optical parameters")
    low, high = 1.-eps/gap, eps/gap
    center = np.sqrt(2.*np.log(np.maximum(1., peak/low)))
    side = np.sqrt(2.*np.log(np.maximum(1., peak/high)))
    lower = np.divide(drift, center, out=np.full_like(gap, np.inf), where=center>0.)
    lower = np.where((drift == 0.) & (peak >= low), 0., lower)
    upper = np.divide(radius-drift, side, out=np.full_like(gap, -np.inf), where=side>0.)
    lower = np.maximum(floor, lower)
    return lower, upper, (peak >= low) & (drift < radius) & (lower <= upper)


def margin(gap, radius, peak=.98, *, eps=.1, floor=.3):
    """Largest admissible symmetric lateral uncertainty. Negative means no solution."""
    _, _, yes = widths(gap, radius, 0., peak, eps=eps, floor=floor)
    gap, radius, peak = np.broadcast_arrays(*[np.asarray(x, dtype="d") for x in (gap, radius, peak)])
    a = np.sqrt(2.*np.log(np.maximum(1., peak/(1.-eps/gap))))
    b = np.sqrt(2.*np.log(np.maximum(1., peak*gap/eps)))
    delta = np.minimum(radius*a/np.maximum(a+b, 1.e-15), radius-floor*b)
    return np.where(yes, np.maximum(delta, 0.), -1.)
