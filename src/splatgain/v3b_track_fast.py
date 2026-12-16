"""Lower-cost sensor front end. No change to full-resolution map writes.

This branch reduces the internal optical-flow pyramid and support density,
sets a bounded retrieval shortlist, and only runs local bundle adjustment
every fourth map slot. The independent R0 escape path remains full VGA.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .odometry import (Observation, Tracker, motion, project, refine_depth, register,
                       transform, xyz)
from .v3_track import sample
from .v3_track_loop import similarity
from .v3_track_pair import Features
from .v3b_track import Frontend


def reduced(obs):
    K = obs.K.copy()
    K[:2] *= .5
    return Observation(obs.time, K, cv2.pyrDown(obs.gray), obs.z[::2, ::2])


def align(a, b, count=220):
    """Half-scale KLT with bidirectional and depth validation, T_current_previous."""
    left, right = reduced(a), reduced(b)
    info = dict(inliers=0)
    def reject(reason):
        return None, dict(info, status=reason)
    p = cv2.goodFeaturesToTrack(left.gray, count, .007, 5, mask=(left.z > 0).astype(np.uint8))
    if p is None or len(p) < 16:
        return reject("few_features")
    options = dict(winSize=(15, 15), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, .03))
    q, ok, _ = cv2.calcOpticalFlowPyrLK(left.gray, right.gray, p, None, **options)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(right.gray, left.gray, q, None, **options)
    p, q, back = (v.reshape(-1, 2) for v in (p, q, back))
    keep = ((ok*rev).ravel() != 0) & (np.linalg.norm(p-back, axis=1) < .65)
    keep &= ((q >= 0) & (q < np.array(right.z.shape[::-1]))).all(1)
    p, q = p[keep], q[keep].astype(float)
    if len(p) < 16:
        return reject("few_matches")
    x, y = np.rint(p).astype(int).T
    cloud = xyz(p, left.z[y, x], left.K)
    ok, rot, trans, idx = cv2.solvePnPRansac(cloud, q, right.K, None, iterationsCount=100,
                                             reprojectionError=1.5, confidence=.999,
                                             flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return reject("pnp")
    idx = idx.ravel()
    info["inliers"] = len(idx)
    if len(idx) < 16 or len(idx) < .35*len(p):
        return reject("few_inliers")
    cloud, q = cloud[idx], q[idx]
    if np.linalg.svd(q-q.mean(0), compute_uv=False)[1] < 5*np.sqrt(len(q)):
        return reject("narrow")
    rot, trans = cv2.solvePnPRefineLM(cloud, q, right.K, None, rot, trans)
    T = motion(trans, rot)
    if not np.isfinite(T).all() or transform(cloud, T)[:, 2].min() <= .05:
        return reject("invalid")
    T, _ = refine_depth(left, right, T, cloud, q)
    camera = transform(cloud, T)
    if not np.isfinite(camera).all() or camera[:, 2].min() <= .05:
        return reject("depth")
    if np.median(np.linalg.norm(project(camera, right.K)-q, axis=1)) > .85:
        return reject("reprojection")
    return T, dict(info, status="accepted")


class LightTracker(Tracker):
    def push(self, obs):
        if self.reference is None:
            return super().push(obs)
        if self.time >= obs.time:
            raise ValueError("time must advance")
        self.time = obs.time
        M, info = align(self.reference, obs)
        if M is None:
            M, info = register(self.reference, obs)
            if M is not None:
                info["status"] = "full_retry"
        if M is None:
            return None, info
        self.pose = self.pose @ np.linalg.inv(M)
        self.reference = obs
        return self.pose.copy(), info


def signature(desc):
    """Four ten-bit words per binary descriptor. Used only for shortlisting."""
    out = np.zeros((4, 1024), np.float32)
    for j in range(4):
        word = desc[:, 2*j].astype(np.int32)*4 + (desc[:, 2*j+1] >> 6)
        out[j] = np.bincount(word, minlength=1024)
    v = out.ravel()
    return v / max(1., np.linalg.norm(v))


@dataclass(frozen=True)
class Compact(Features):
    vector: np.ndarray


def compact(obs):
    small = reduced(obs)
    keys, desc = cv2.SIFT_create(nfeatures=320).detectAndCompute(
        small.gray, (small.z > 0).astype(np.uint8))
    if not keys:
        return None
    p = np.array([key.pt for key in keys])*2
    x, y = np.rint(p).astype(int).T
    h, w = obs.z.shape
    z = obs.z[y.clip(0, h-1), x.clip(0, w-1)]
    valid = (x > 1) & (x < w-2) & (y > 1) & (y < h-2) & (z > 0.)
    _, orb = cv2.ORB_create(nfeatures=300).detectAndCompute(small.gray, None)
    if orb is None:
        return None
    return Compact(obs.K, obs.z.shape, p[valid], xyz(p[valid], z[valid], obs.K),
                   desc[valid], orb, signature(orb))


class FastFrontend(Frontend):
    def __init__(self, *, horizon=16, capacity=160, loop_stride=32, direct_full=False):
        super().__init__("full", horizon=horizon, capacity=capacity, loop_stride=loop_stride)
        self.tracker = LightTracker()
        self.direct_full = bool(direct_full)

    _extract = staticmethod(compact)

    @staticmethod
    def _sample(obs, pose, i):
        return sample(obs, pose, i, step=24)

    def _direct(self, a, b):
        return register(a, b) if self.direct_full else align(a, b, count=320)

    def _ranks(self, records, eligible, features):
        keys = sorted(((float(features.vector @ records[j].features.vector), j)
                       for j in eligible), reverse=True)[:12]
        return [(similarity(features.orb, records[j].features.orb), j) for _, j in keys]

    def _check_window(self, i, info):
        return i % 16 == 0 or info.get("direct") == "guard"

    def _check_ba(self, i):
        return i % 32 == 0
