"""Frozen RGB-D place descriptors for direct, bidirectional keyframe edges."""
from dataclasses import dataclass

import cv2
import numpy as np

from .odometry import motion, project, transform, xyz
from .v3_track import change, delta
from .v3_track_loop import descriptor, similarity


@dataclass(frozen=True)
class Features:
    K: np.ndarray
    shape: tuple
    image: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray
    orb: np.ndarray


def extract(obs):
    keys, desc = cv2.SIFT_create(nfeatures=800).detectAndCompute(obs.gray, (obs.z > 0).astype(np.uint8))
    if not keys:
        return None
    p = np.array([k.pt for k in keys])
    x, y = np.rint(p).astype(int).T
    h, w = obs.z.shape
    z = obs.z[y.clip(0, h-1), x.clip(0, w-1)]
    valid = (x > 1) & (y > 1) & (x < w-2) & (y < h-2) & (z > 0.)
    return Features(obs.K, obs.z.shape, p[valid], xyz(p[valid], z[valid], obs.K), desc[valid], descriptor(obs))


def candidates(history, obs):
    n = len(history)
    if obs is None:
        return []
    ranked = sorted(((similarity(h.orb, obs.orb), i) for i, h in enumerate(history[:-3]) if h is not None),
                    reverse=True)
    recent = [i for i in range(max(0, n-3), n) if history[i] is not None]
    return recent + [i for score, i in ranked[:3] if score >= 8]


def _pnp(A, b, K):
    valid, r, t, subset = cv2.solvePnPRansac(A, b, K, None, iterationsCount=150, reprojectionError=2.5,
                                             confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not valid or len(subset) < 12:
        return None
    return subset.ravel(), r, t


def pair(a, b):
    """Estimate T_ab. Neither direction uses a prior pose for matching or PnP."""
    if a is None or b is None or min(len(a.points), len(b.points)) < 12:
        return None, dict(status="no_features")
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio(x, y):
        return {i.queryIdx: i.trainIdx for i, j in matcher.knnMatch(x, y, k=2) if i.distance < .75*j.distance}

    ab, ba = ratio(a.descriptors, b.descriptors), ratio(b.descriptors, a.descriptors)
    shared = [(i, j) for i, j in ab.items() if ba.get(j) == i]
    info = dict(matches=len(shared))
    if len(shared) < 16:
        return None, dict(info, status="few_matches")
    left, right = np.asarray(shared).T
    forward = _pnp(b.points[right], a.image[left], a.K)
    reverse = _pnp(a.points[left], b.image[right], b.K)
    if forward is None or reverse is None:
        return None, dict(info, status="pnp")
    idx = np.intersect1d(forward[0], reverse[0])
    info["inliers"] = len(idx)
    if len(idx) < 14 or len(idx) < .35*len(shared):
        return None, dict(info, status="few_inliers")
    left, right = left[idx], right[idx]
    for f, which in ((a, left), (b, right)):
        grid = (f.image[which]*[4/f.shape[1], 3/f.shape[0]]).astype(int) @ [1, 4]
        if len(np.unique(grid)) < 4:
            return None, dict(info, status="narrow")
    rf, tf = cv2.solvePnPRefineLM(b.points[right], a.image[left], a.K, None, *forward[1:])
    rr, tr = cv2.solvePnPRefineLM(a.points[left], b.image[right], b.K, None, *reverse[1:])
    first, second = motion(tf, rf), np.linalg.inv(motion(tr, rr))
    m, rad = change(first, second)
    info.update(reverse_m=m, reverse_deg=np.degrees(rad))
    if m > .04 or rad > np.radians(2.):
        return None, dict(info, status="disagree")
    d = delta(first, second)*.5
    estimate = first @ motion(d[:3], d[3:])
    p1, p2 = transform(b.points[right], estimate), transform(a.points[left], np.linalg.inv(estimate))
    if min(p1[:, 2].min(), p2[:, 2].min()) < .05:
        return None, dict(info, status="behind")
    err = np.maximum(np.linalg.norm(project(p1, a.K)-a.image[left], axis=1),
                     np.linalg.norm(project(p2, b.K)-b.image[right], axis=1))
    error3d = np.linalg.norm(p1-a.points[left], axis=1)
    info.update(px=np.median(err), xyz_m=np.median(error3d))
    if info["px"] > 1.5 or info["xyz_m"] > .04:
        return None, dict(info, status="inconsistent")
    return estimate, dict(info, status="accepted")
