"""Causal Gaussian ownership and three ways to revise a past map keyframe.

Only the most recent integration can be reopened here, as required by the
three-frame BA. Reassociation replays exactly that packet from a checkpoint.
"""
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .odometry import transform, xyz
from .seedmap import SeedMap, _matches


@dataclass(frozen=True)
class Support:
    key: int
    rows: np.ndarray
    pixels: np.ndarray
    local: np.ndarray
    pose: np.ndarray
    time: float


def _validate_pose(T):
    if (T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0., 0., 0., 1.])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1.e-6)
            or np.linalg.det(T[:3, :3]) <= 0):
        raise ValueError("need a rigid T_wc")


def covariance(field):
    axes = field.orientation.numpy()*np.exp(field.log_scale.numpy())[:, None, :]
    return axes @ axes.transpose(0, 2, 1)


class Anchored:
    """Gaussians retain a logical ID even if SeedMap reuses retired row numbers."""
    def __init__(self, quota=3072):
        self.model = SeedMap(max_additions=quota)
        self.support = []
        self.next_id = 0
        self.last_frame = self.checkpoint = None
        self.ids = np.empty(0, dtype=np.int64)
        self.owner = np.empty(0, dtype=np.int64)
        self.last_seen = np.empty(0)

    def integrate(self, key, frame):
        if self.support and key <= self.support[-1].key:
            raise ValueError("anchors must advance")
        valid = np.isfinite(frame.depth) & (frame.depth >= .12) & (frame.depth <= 8.)
        old, pixels = _matches(self.model.field, frame, valid)
        checkpoint = copy(self.model), self.ids, self.owner, self.last_seen
        n = len(self.ids)
        result = self.model.update(frame)
        count = result["added"]
        missing = valid.ravel().copy()
        missing[pixels] = False
        candidates = np.flatnonzero(missing)
        if len(candidates) > count:
            candidates = candidates[((np.arange(count)+.5)*len(candidates)/count).astype(int)]
        added = np.arange(n, n+count, dtype=np.int64)
        rows = np.r_[old, added]
        sites = np.r_[pixels, candidates]
        y, x = np.unravel_index(sites, frame.size)
        points = xyz(np.c_[x, y], frame.depth[y, x], frame.K)
        if result["matched"] != len(old) or len(rows) != len(sites):
            raise RuntimeError("seed association changed")
        self.support.append(Support(key, rows, sites, points, frame.pose, frame.time))
        self.checkpoint, self.last_frame = checkpoint, frame
        self.ids = np.r_[self.ids, np.arange(self.next_id, self.next_id+count, dtype=np.int64)]
        self.next_id += count
        self.owner = np.r_[self.owner, np.full(count, key, dtype=np.int64)]
        self.last_seen = np.r_[self.last_seen, np.full(count, frame.time)]
        self.last_seen[old] = frame.time
        return result

    def revise(self, key, new, policy):
        if policy not in ("rigid", "fixed", "replay"):
            raise ValueError("unknown revision policy")
        if not self.support or key != self.support[-1].key or self.checkpoint is None:
            raise ValueError("only latest unmodified integration may be revised")
        _validate_pose(new)
        obs = self.support[-1]
        owned = np.flatnonzero(self.owner == key)
        mixed = obs.rows[self.model.counts[obs.rows] > 1]
        result = dict(key=key, owned=len(owned), mixed=len(mixed), retired=0)
        if policy == "replay":
            # Preserve all earlier rows; retire IDs born on the old pose.
            self.support.pop()
            state, self.ids, self.owner, self.last_seen = self.checkpoint
            self.model = copy(state)
            self.integrate(key, replace(self.last_frame, pose=new))
            result["retired"] = len(owned)
        else:
            field = self.model.field
            A = new @ np.linalg.inv(obs.pose)
            center = field.center.numpy().copy()
            axes = field.orientation.numpy().copy()
            axes[owned] = A[:3, :3] @ axes[owned]
            if policy == "rigid":
                center[owned] = transform(center[owned], A)
            else:
                # Exact change to equal-weight means with frozen association.
                difference = transform(obs.local, new)-transform(obs.local, obs.pose)
                center[obs.rows] += difference/self.model.counts[obs.rows, None]
            self.model.field = replace(field, center=torch.from_numpy(center),
                                       orientation=torch.from_numpy(axes))
            self.support[-1] = replace(obs, pose=new)
            self.last_frame = replace(self.last_frame, pose=new)
        self.checkpoint = None
        return result

    def metadata(self):
        """Submaps group 8 consecutive map slots; local coordinates are in owner frame."""
        n = len(self.ids)
        local = np.empty((n, 3))
        axes = np.empty((n, 3, 3))
        for obs in self.support:
            ids = np.flatnonzero(self.owner == obs.key)
            local[ids] = transform(self.model.field.center.numpy()[ids], np.linalg.inv(obs.pose))
            axes[ids] = obs.pose[:3, :3].T @ self.model.field.orientation.numpy()[ids]
        count = self.model.counts
        return dict(uid=self.ids, source=self.owner, submap=self.owner//64,
                    local=local, local_axes=axes, last_seen=self.last_seen, updates=count-1,
                    confidence=count/(count+2.), anchor=np.array([s.key for s in self.support]),
                    T_wc=np.array([s.pose for s in self.support]),
                    stamps=np.array([s.time for s in self.support]),
                    indptr=np.r_[0, np.cumsum([len(s.rows) for s in self.support])],
                    support_ids=np.concatenate([self.ids[s.rows] for s in self.support]),
                    source_pixels=np.concatenate([s.pixels for s in self.support]),
                    support_local=np.concatenate([s.local for s in self.support]))

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez(stream, **self.metadata())
