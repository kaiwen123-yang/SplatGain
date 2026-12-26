"""Convex outer bounds for compatible multi-source fusion at a fixed anchor.

Only the anchor, the number of other sources and the stored pre-reassociation
estimate are arguments. A sweep is a composition of projections onto convex
supersets, not the Euclidean projection onto their intersection.
"""
from functools import lru_cache
import numpy as np


@lru_cache(None)
def attenuation(m):
    """Upper bound on sum(w*t)/(1+sum(w)) when w <= exp(-t**2/2)."""
    if not isinstance(m, (int, np.integer)) or m < 0:
        raise ValueError("negative or noninteger source count")
    if not m:
        return 0.
    lo, hi = 1., 2.
    while hi**2 - 1 < m * np.exp(-.5*hi**2):
        hi *= 2.
    for _ in range(60):
        t = (lo + hi)/2
        if t**2 - 1 < m * np.exp(-.5*t*t):
            lo = t
        else:
            hi = t
    return hi - 1./hi + 1.e-12


def bounds(base, K, m, *, tight=True):
    a = np.asarray(base, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() or (a[:, 2] <= .05).any():
        raise ValueError("invalid anchor")
    f = np.diag(K)[:2].min()
    if not np.isfinite(f) or f <= 0:
        raise ValueError("bad focal length")
    beta = attenuation(m)
    rho = m/(m+1.)
    z = a[:, 2]
    tau = np.minimum(.15, .03 + .007*z*z)
    # Separate radial and depth bounds. A convex combination, not a new ray measurement.
    radius = (z+tau)/f * (min(2*rho, 1.5*beta) if tight else 2*rho)
    # Conservative slack for float32 gates and storage, in metres.
    return tau*rho + 4.e-6, radius + 4.e-6


def sweep(base, stale, K, m, *, tight=True):
    """Return a safe partial centre correction and a squared-error decrease bound."""
    base = np.asarray(base, dtype=np.float64)
    stale = np.asarray(stale, dtype=np.float64)
    if stale.shape != base.shape or not np.isfinite(stale).all():
        raise ValueError("bad transported estimate")
    dz, radius = bounds(base, K, m, tight=tight)
    z = base[:, 2]
    clipped = stale.copy()
    clipped[:, 2] = np.clip(clipped[:, 2], z - dz, z + dz)
    gain = (stale[:, 2] - clipped[:, 2])**2
    # Orthogonal distance to the anchor line in Euclidean 3-D.
    c = np.einsum("ij,ij->i", clipped, base) / np.einsum("ij,ij->i", base, base)
    radial = clipped - c[:, None]*base
    norm = np.linalg.norm(radial, axis=1)
    excess = np.maximum(0., norm-radius)
    clipped -= radial * (excess / np.maximum(norm, 1.e-14))[:, None]
    gain += excess**2
    # Re-apply the depth constraint. Do not claim an exact intersection projection.
    prior = clipped[:, 2].copy()
    clipped[:, 2] = np.clip(prior, z - dz, z + dz)
    gain += (prior-clipped[:, 2])**2
    return clipped, gain


def priorities(base, old, stale, K, m):
    """Rank without corrected masks, new weights, new assignments or future imagery."""
    moved = np.linalg.norm(stale - old, axis=1)
    projected, gain = sweep(base, stale, K, m)
    anchor = np.linalg.norm(stale - base, axis=1)
    return projected, gain, {"transport": moved, "anchor": anchor,
                             "tube": np.sqrt(gain) + anchor}
