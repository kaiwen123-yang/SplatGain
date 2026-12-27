"""Paired tests of a thin surface AND its two physical neighbours.

All offsets are native image pixels. No query mask is an input to a mapper.
"""
from dataclasses import dataclass

import numpy as np

from splatgain.v3z_edges import separated, valid


@dataclass(frozen=True)
class Triples:
    shape: tuple
    radius: int
    pivots: np.ndarray
    centers: np.ndarray
    steps: np.ndarray
    reference: np.ndarray


def triples(z, radius):
    """Each center contributes once. Retain every direction supported by the reference."""
    center, _ = separated(z, radius)
    pivots = np.flatnonzero(center)
    yy, xx = np.unravel_index(pivots, z.shape)
    refs, indices, offsets = [], [], []
    h, w = z.shape
    depth = z.astype("d", copy=False).ravel()
    for dy, dx in ((0, radius), (radius, 0), (radius, radius), (radius, -radius)):
        keep = (yy >= dy) & (yy < h-dy) & (xx >= abs(dx)) & (xx < w-abs(dx))
        ix = np.flatnonzero(keep)
        step = dy * w + dx
        rays = depth[pivots[ix, None] + np.array([-step, 0, step])]
        keep = valid(rays).all(1) & (rays[:, [0, 2]] - rays[:, 1:2] > .1000001).all(1)
        refs.append(rays[keep])
        indices.append(ix[keep])
        offsets.append(np.full(int(keep.sum()), step, dtype=int))
    centers = np.concatenate(indices)
    assert np.array_equal(np.unique(centers), np.arange(len(pivots)))
    return Triples(z.shape, radius, pivots, centers, np.concatenate(offsets), np.concatenate(refs))


def paired(ctx, depth, *, relaxed=True):
    """Hit requires all depth errors <=10 cm and both foreground contrasts >10 cm.

    A relaxed hit applies one common integer shift to the three predicted
    positions. It is a sensitivity test, never a replacement for the primary.
    """
    if ctx.shape != depth.shape or not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("invalid metric depth")
    n = len(ctx.pivots)
    h, w = ctx.shape
    z = depth.ravel()
    index = ctx.pivots[ctx.centers, None] + ctx.steps[:, None] * np.arange(-1, 2)
    yy, xx = np.divmod(index, w)

    def match(dy, dx):
        ok = ((yy+dy >= 0) & (yy+dy < h) & (xx+dx >= 0) & (xx+dx < w)).all(1)
        reading = z[(index[ok] + dy*w + dx)].astype("d", copy=False)
        agree = valid(reading) & (np.abs(reading - ctx.reference[ok]) <= .10)
        profile = (reading[:, [0, 2]] - reading[:, 1:2] > .1000001).all(1)
        return ok, agree, profile

    def collapse(which):
        hits = np.zeros(n, dtype=bool)
        hits[ctx.centers[which]] = True
        return hits

    _, correct, good = match(0, 0)
    head = collapse(correct[:, 1])
    # The historical centre test accepts every positive reading within
    # tolerance of a valid reference. A triple also needs the reading in range.
    middle = z[index[:,1]].astype("d",copy=False)
    outside = collapse((middle>0.) & ~valid(middle) & (np.abs(middle-ctx.reference[:,1])<=.10))
    assert not (outside&head).any()
    all_depth = collapse(correct.all(1))
    joint = collapse(correct.all(1) & good)
    behind = collapse(correct[:, (0, 2)].all(1))
    values = dict(centers=n, center=int(head.sum()), center_outside=int(outside.sum()),
                  both_background=int(behind.sum()),
                  three_depth=int(all_depth.sum()), three_shape=int(joint.sum()),
                  center_only=int((head & ~behind).sum()))
    assert values["three_shape"] <= values["three_depth"] <= values["center"] <= n
    if relaxed:
        tolerant = joint.copy()
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if not (dy or dx):
                    continue
                ok, agree, profile = match(dy, dx)
                ok[ok] = agree.all(1) & profile
                tolerant |= collapse(ok)
        values["three_shift2"] = int(tolerant.sum())
    return values


def scaled(z, stride, offset):
    """Nearest-neighbour reconstruction of a regular, phase-correct depth grid."""
    if not 0 <= offset < stride or min(z.shape) < stride:
        raise ValueError("bad sampling lattice")
    def positions(n):
        indices = np.floor((np.arange(n) - offset) / stride + .5).astype(int)
        return np.clip(indices, 0, (n-1-offset)//stride)*stride + offset
    return z[np.ix_(*map(positions, z.shape))]


def warp(z, source_to_target, K):
    """Nearest projected pixel, frontmost depth. Holes remain unknown."""
    if z.ndim != 2 or source_to_target.shape != (4, 4) or K.shape != (3, 3):
        raise ValueError("invalid projection")
    y, x = np.nonzero(valid(z))
    d = z[y, x].astype("d")
    xyz = np.stack([x, y, np.ones(len(d))]) * d
    M = K @ source_to_target[:3, :3] @ np.linalg.inv(K)
    uvz = M @ xyz + (K @ source_to_target[:3, 3])[:, None]
    good = valid(uvz[2])
    u, v, distance = uvz[:, good]
    i = np.rint(u / distance).astype(int)
    j = np.rint(v / distance).astype(int)
    visible = (i >= 0) & (j >= 0) & (i < z.shape[1]) & (j < z.shape[0])
    output = np.full(z.shape, np.inf)
    np.minimum.at(output, (j[visible], i[visible]), distance[visible])
    output[~np.isfinite(output)] = 0.
    return output
