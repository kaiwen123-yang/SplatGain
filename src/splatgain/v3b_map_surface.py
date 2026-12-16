"""Reversible tangential shrinkage. Supports append-only SeedMap identities.

The input pose and centre association are never changed. The owner must start a
fresh accumulator after reassociation, topology changes or an anchor revision.
"""
from copy import copy
from dataclasses import replace
import numpy as np
import torch


class SurfaceVotes:
    """One vote per separated keyframe from a centre and four footprint probes."""

    def __init__(self):
        self.stats = np.zeros((0, 4), dtype=np.int32)
        self.last = None
        self.time = -np.inf
        self.rows = 0

    def observe(self, model, view):
        if view.mask is not None or view.time <= self.time or view.time != model.last_time:
            raise ValueError("expected the just-integrated RGB-D frame")
        n = len(model.counts)
        if n < self.rows or model.frames < 1:
            raise ValueError("requires append-only identities")
        if n > self.rows:
            self.stats = np.concatenate((self.stats, np.zeros((n-self.rows, 4), np.int32)))
        self.time = view.time
        prev = self.rows
        self.rows = n
        if self.last is not None:
            distance = np.linalg.norm(self.last[:3, 3]-view.pose[:3, 3])
            cosine = .5*(np.trace(self.last[:3, :3].T @ view.pose[:3, :3])-1.)
            if distance < .04 and cosine > np.cos(np.deg2rad(3.)):
                return False
        self.last = view.pose.copy()
        if not prev:
            return True
        # Only old points can acquire evidence. Newly inserted points have
        # not yet been seen in an independent sensor packet.
        field = model.field
        p = (field.center.numpy()[:prev]-view.pose[:3, 3]) @ view.pose[:3, :3]
        z = p[:, 2]
        focal = np.diag(view.K)[:2]
        uv = (p[:, :2]/np.maximum(z[:, None], .05))*focal+view.K[:2, 2]
        h, w = view.size
        inside = (z > .05) & ((uv >= 3) & (uv < [w-3, h-3])).all(1)
        ids = np.flatnonzero(inside)
        x, y = np.rint(uv[ids]).astype(int).T
        z = z[ids]
        radius = np.exp(field.log_scale.numpy()[ids, :2].max(1))*np.sqrt(np.prod(focal))/z
        r = np.clip(np.rint(radius).astype(int), 1, min(12, (min(h, w)-1)//2))
        d = view.depth[y, x]
        valid = (d >= .12) & (d <= 8.)
        tol = .02+.004*d*d
        support = valid & (np.abs(z-d) < tol)
        # A nearer observation can be an occluder; do not vote it down.
        centre_free = valid & (d-z > .10)
        farther = np.zeros(len(ids), np.int32)
        for i, j in ((-1, 0), (0, -1), (1, 0), (0, 1)):
            a, b = x+i*r, y+j*r
            contained = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            observed = view.depth[b.clip(0, h-1), a.clip(0, w-1)]
            farther += contained & (observed <= 8.) & (observed-z > .10)
        free = centre_free & (farther >= 3)
        rim = support & (farther >= 1)
        self.stats[ids, 0] += support
        self.stats[ids, 1] += free
        self.stats[ids, 2] += rim
        self.stats[ids, 3] += (support | free)
        return True

    def publish(self, model):
        if model.last_time != self.time or len(model.counts) != self.rows:
            raise ValueError("stale vote state")
        support, free, rim, seen = self.stats.T
        # Each view votes at most once; two independent observations are
        # required. Later support reversibly dilutes older conflicts.
        risk = free+rim
        strength = np.where(risk >= 2, risk/np.maximum(seen, 1), 0.)
        ratio = 1.-strength*(1.-.5/.62)
        values = model.field.log_scale.numpy()
        original = np.exp(values[:, :2].astype(float).sum(1))
        area = np.dot(original, ratio*ratio)/original.sum()
        def scaled(multiplier):
            result = copy(model)
            scales = model.field.log_scale.clone()
            scales.numpy()[:, :2] += np.log(multiplier)
            result.field = replace(model.field, log_scale=scales)
            return result
        maps = dict(base=model, target=scaled(ratio[:, None]), mean=scaled(np.sqrt(area)), all=scaled(.5/.62))
        return maps, dict(points=self.rows, altered=int((strength > 0).sum()),
                          supported=int((support >= 2).sum()), centre_risk=int((free >= 2).sum()),
                          rim_risk=int((rim >= 2).sum()), relative_area=float(area))
