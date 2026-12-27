"""Directional, temporal optical bounds from observed free space only."""
import numpy as np


def temporal_limit(center, alpha, T, K, depths, *, robust=True, votes=3, ordered=True, radius=1):
    """An old foreground may block a recently measured surface.

    Every independent time contributes at most one bound. A renewed observation
    of the old surface resets pending contradictions. Farther geometry that
    is occluded is never removed just because a closer body is present.
    """
    if (center.ndim != 2 or center.shape[1] != 3 or alpha.shape != (len(center),) or
            depths.ndim != 3 or T.shape != (len(depths), 4, 4) or K.shape != (3, 3)
            or not isinstance(votes, int) or votes < 1 or votes > len(T)
            or not all(np.isfinite(v).all() for v in (center, alpha, T, K, depths))
            or (alpha < 0.).any() or (alpha > 1.).any()):
        raise ValueError("invalid observations or optical parameters")
    n = len(center)
    h, w = depths.shape[1:]
    if not isinstance(radius, int) or radius < 1 or min(h, w) < 2*radius+1:
        raise ValueError("invalid witness window")
    closest = depths
    if robust:
        padded = np.pad(depths, ((0, 0), (radius, radius), (radius, radius)))
        half = radius*2+1
        closest = np.minimum.reduce([padded[:, y:y+h, x:x+w] for y in range(half) for x in range(half)])
    strongest = np.ones((votes, n), dtype="f")
    count = np.zeros(n, np.int32)
    restored = np.zeros(n, bool)
    for j, pose in enumerate(T):
        q = (center-pose[:3, 3])@pose[:3, :3]
        z = q[:, 2]
        u, v = np.rint(q[:, :2]/np.maximum(z[:, None], .1)*K.diagonal()[:2]+K[:2, 2]).astype(int).T
        use = np.flatnonzero((u >= 1) & (u < w-1) & (v >= 1) & (v < h-1) & (z >= .30) & (z <= 8.))
        x, y = u[use], v[use]
        seen = depths[j, y, x]
        threshold = np.minimum(.15, .025+.008*z[use]**2)
        if ordered:
            idx = use[(seen >= .30) & (seen <= 8.) & (np.abs(seen-z[use]) <= threshold)]
            restored[idx] |= count[idx] >= votes
            strongest[:, idx] = 1.
            count[idx] = 0
        near = closest[j, y, x] if robust else seen
        gap = seen-z[use]
        clear = ((near >= .30) & (seen <= 8.) & (near-z[use] > np.maximum(.10, 1.6*threshold)))
        idx = use[clear]
        # For one old foreground in front of an opaque measured plane,
        # a_i (z_back-z_i) <= 0.1 m. Use the measured center as that plane.
        limit = (.10 / gap[clear]).astype("f")
        count[idx] += 1
        for row in strongest:
            before = row[idx]
            row[idx] = np.minimum(before, limit)
            limit = np.maximum(before, limit)
    return np.minimum(alpha, strongest[-1]), count, restored


def exact_budget(before, after):
    """Same TOTAL 8-bit extinction decrease, allocated proportionally over the same old field."""
    a, b = (np.rint(v*255).astype(np.int64) for v in (before, after))
    if np.any((a < 0) | (a > 255) | (b < 0) | (b > a)):
        raise ValueError("not a valid attenuation")
    n = a.sum()
    if n == 0:
        return before.copy()
    numerator = a*b.sum()
    clean, rem = numerator//n, numerator % n
    gap = int(b.sum()-clean.sum())
    if gap:
        idx = np.argsort(-rem, kind="stable")[:gap]
        clean[idx] += 1
    assert clean.sum() == b.sum() and not np.any((clean < 0) | (clean > a))
    return (clean/255.).astype(before.dtype)
