"""Bounded appearance retrieval, RGB-D verification and causal relocalisation.

The archive stores descriptors and poses. The caller supplies old sensor
frames on demand. No externally supplied camera or query is used here.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .stream import wide_match
from .v3_track import change, delta
from .odometry import motion


@dataclass(frozen=True)
class Record:
    index: int
    desc: np.ndarray
    pose: np.ndarray


def descriptor(obs):
    _, desc = cv2.ORB_create(nfeatures=450).detectAndCompute(obs.gray, None)
    return desc if desc is not None else np.empty((0, 32), dtype=np.uint8)


def similarity(a, b):
    if min(len(a), len(b)) < 2:
        return 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    return sum(i.distance < .75*j.distance for i, j in bf.knnMatch(a, b, k=2))


def compatible(a, b):
    m, rad = change(a, b)
    return m <= .035 and rad <= np.radians(2.)


def departed(records, j):
    """Require intervening estimated travel, not only an old timestamp."""
    prior = records[j].pose
    return any(m > .45 or rad > np.radians(40.)
               for m, rad in (change(prior, r.pose) for r in records[j+1:]))


def relocalize(records, index, obs, load, prior=None, force=False):
    """Seek two compatible old views. Corrections only affect current/future frames."""
    query = descriptor(obs)
    eligible = [(j, r) for j, r in enumerate(records)
                if r.index < index and (force or index-r.index >= 96)]
    ranked = sorted(((similarity(query, r.desc), j) for j, r in eligible), reverse=True)
    reports = []
    votes = []
    for count, j in ranked[:4]:
        r = records[j]
        row = dict(index=index, anchor=r.index, matches=count, inliers=0, verified=0,
                   gap=index-r.index, status="appearance")
        reports.append(row)
        if count < 8:
            break
        if not force and not departed(records, j):
            row["status"] = "no_departure"
            continue
        link, detail = wide_match(load(r.index), obs)
        row.update(inliers=detail["inliers"], verified=detail.get("depth_verified", 0))
        if link is None or detail["inliers"] < 24 or row["verified"] < 12:
            row["status"] = detail["status"] if link is None else "weak"
            continue
        hypothesis = r.pose @ np.linalg.inv(link)
        row["status"] = "unconfirmed"
        if prior is not None:
            d, rad = change(prior, hypothesis)
            row.update(shift_mm=d*1000, turn_deg=np.degrees(rad))
            if d > .45 or rad > np.radians(30.):
                row["status"] = "gross_conflict"
                continue
        for first, old in votes:
            if not compatible(old, hypothesis):
                row["status"] = "disagree"
                continue
            d = delta(old, hypothesis)*.5
            fused = old @ motion(d[:3], d[3:])
            first["status"], row["status"] = "support", "accepted"
            return fused, reports
        votes.append((row, hypothesis))
    return None, reports
