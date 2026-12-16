"""Bounded online RGB-D front end. No file reader, supplied pose or query stream.

The returned pose is the camera to write now. Historical changes are absolute
camera-to-world poses, and never include the current frame. Each attach_map
reference is consumed once; the caller owns the underlying immutable version.
"""
from collections import deque
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .odometry import Observation, Tracker, motion, register, transform
from .stream import SensorFrame, wide_match
from .v3_track import change, delta, predict, register_window, sample
from .v3_track_ba import adjust
from .v3_track_graph import Factor, solve
from .v3_track_loop import compatible, departed, similarity
from .v3_track_pair import extract, pair


@dataclass
class Anchor:
    index: int
    pose: np.ndarray
    features: object
    cloud: object
    edge: np.ndarray | None
    targets: tuple = ()


def recover(history, obs):
    """Same permission as R0. The third frame is withheld from the two-frame fit."""
    if len(history) < 3:
        return None, "no_history"
    forecast = predict([(o.time, T) for _, o, T in history], obs.time)
    if forecast is None:
        return None, "gap"
    (j, old, T), *sources = history
    check = sample(old, T, j)
    clouds = [sample(o, P, key, step=8) for key, o, P in sources]
    proposal, report = register_window(clouds, obs, forecast, None, check)
    return (proposal if report["status"] == "accept" else None), report["status"]


def active_graph(active, current, targets, *, pinned=False):
    """Fix one boundary anchor, retain local increments and still-active loop factors.

    Loop targets are expressed in the frozen world of the two older supporters.
    Once outside the lag, a pose can serve as a reference but is never changed.
    """
    if len(active) < 2 or len(targets) != 2:
        raise ValueError("need a boundary, a past camera and two loop targets")
    initial = [k.pose for k in active]+[current]
    edges = []
    for j, (a, b) in enumerate(zip(initial, initial[1:]), 1):
        temporal = active[j].edge if j < len(active) else np.linalg.solve(a, b)
        if temporal is None:
            raise ValueError("broken camera chain")
        edges.append(Factor(j-1, j, temporal, False))
        votes = active[j].targets if j < len(active) else targets
        for absolute in votes:
            edges.append(Factor(0, j, np.linalg.solve(initial[0], absolute), True))
    soft, report = solve(initial, edges, steps=8)
    if not pinned:
        return soft, report
    from .v3b_track_pin import pin
    constrained, info = pin(initial, edges, targets)
    move, turn = change(current, soft[-1])
    before = np.mean([change(soft[-1], T) for T in targets], axis=0)
    after = np.mean([change(constrained[-1], T) for T in targets], axis=0)
    info.update(soft_mm=move*1000, soft_deg=np.degrees(turn), raw_cost=report["initial_cost"],
                soft_cost=report["final_cost"], soft_error_mm=before[0]*1000,
                soft_error_deg=np.degrees(before[1]), pin_error_mm=after[0]*1000,
                pin_error_deg=np.degrees(after[1]))
    return constrained, info


def _native(row):
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}


class Frontend:
    """One push per strictly increasing non-query sensor index.

    C0 and C2 retain the old odometry and fixed-link guard. R0 adds a local
    recovery to C0. write uses the window only for map cameras. window adds
    local BA and carries its correction. full adds verified loop factors.
    pin is a separate constrained-endpoint ablation.
    """
    MODES = ("C0", "C2", "R0", "write", "window", "full", "pin")

    def __init__(self, mode="full", *, horizon=16, capacity=160, loop_stride=16):
        if mode not in self.MODES or not 2 <= horizon < capacity or loop_stride < 8 or loop_stride % 8:
            raise ValueError("invalid configuration")
        self.mode = mode
        self.horizon = horizon
        self.loop_stride = loop_stride
        self.anchors = deque(maxlen=capacity)
        self.frames = deque(maxlen=2)
        self.history = deque(maxlen=3)
        self.tracker = Tracker()
        self.check = self.model = None
        self.last_index, self.gap = -1, 0
        self.last_candidates = []
        self.last_carry = None

    def attach_map(self, model):
        """Borrow the previous version for the next push only."""
        self.model = model

    _extract = staticmethod(extract)
    _sample = staticmethod(sample)

    @staticmethod
    def _direct(a, b):
        return register(a, b)

    def _ranks(self, records, eligible, features):
        return [(similarity(features.orb, records[j].features.orb), j) for j in eligible]

    def _check_window(self, i, info):
        return True

    def _check_ba(self, i):
        return True

    def _loop(self, i, features, prior, active, force=False):
        if features is None:
            return (), "no_features"
        records = list(self.anchors)
        candidates = []
        for j, a in enumerate(records):
            if a.features is None or (not force and (i-a.index < 96 or a.index >= active[0].index)):
                continue
            candidates.append(j)
        candidates = self._ranks(records, candidates, features)
        votes = []
        for score, j in sorted(candidates, reverse=True)[:4]:
            old = records[j]
            report = dict(anchor=old.index, orb=score, status="appearance")
            self.last_candidates.append(report)
            if score < 8:
                break
            if not force and not departed(records, j):
                report["status"] = "no_departure"
                continue
            link, detail = pair(old.features, features)
            report.update(_native(detail))
            if link is None:
                continue
            target = old.pose @ link
            report["status"] = "unconfirmed"
            if not force:
                d, r = change(prior, target)
                report.update(prior_mm=float(d*1000), prior_deg=float(np.degrees(r)))
                if d > .45 or r > np.radians(30.):
                    report["status"] = "gross_conflict"
                    continue
            for other, vote in votes:
                if not compatible(target, vote):
                    report["status"] = "disagree"
                    continue
                other["status"], report["status"] = "support", "verified"
                return (vote, target), "verified"
            votes.append((report, target))
        return (), "rejected" if self.last_candidates else "no_history"

    def _change(self, anchor, new, revisions):
        if np.allclose(anchor.pose, new, rtol=0, atol=1.e-10):
            return
        offset = new @ np.linalg.inv(anchor.pose)
        if anchor.cloud is not None:
            anchor.cloud.points = transform(anchor.cloud.points, offset)
        anchor.pose = new.copy()
        revisions[anchor.index] = new.copy()

    def _key(self, i, obs, prior, features, model, info):
        current = prior.copy()
        active = [a for a in self.anchors if a.index >= i-8*self.horizon]
        previous = list(self.anchors)[-1] if self.anchors else None
        updates = {}
        if self.mode in ("C2", "write", "window", "full", "pin") and previous is not None:
            M, report = self._direct(self.frames[-1], obs)
            info["direct"] = report["status"]
            if M is not None:
                direct = previous.pose @ np.linalg.inv(M)
                d, angle = change(prior, direct)
                info.update(direct_mm=d*1000, direct_deg=np.degrees(angle))
                if d <= .02 and angle <= np.pi/180:
                    current, info["prior"] = direct, "direct"
                else:
                    info["direct"] = "guard"
        if self.mode in ("write", "window", "full", "pin") and active and self.check is not None and self._check_window(i, info):
            clouds = [a.cloud for a in active[-8:] if a.cloud is not None]
            forecast = predict([(o.time, T) for _, o, T in self.history], obs.time)
            current, receipt = register_window(clouds, obs, current, forecast, self.check, model)
            info["window"] = receipt.pop("status")
            info.update(receipt)
            info["map_used"] = int(info["map_rays"] > 0)
            info["map_accepted"] = int(info["map_used"] and info["window"] == "accept")
            if self.mode != "write" and len(active) >= 2 and self._check_ba(i):
                local = [(o, a.pose) for o, a in zip(self.frames, active[-2:], strict=True)]
                revised, report = adjust(local+[(obs, current)], self.check)
                info.update(report)
                if revised is not None:
                    self._change(previous, revised[1], updates)
                    previous.edge = np.linalg.solve(active[-2].pose, revised[1])
                    current = revised[2]
        increment = None if previous is None else np.linalg.solve(previous.pose, current)
        votes = ()
        if self.mode in ("full", "pin") and len(active) >= 2 and i % self.loop_stride == 0:
            targets, status = self._loop(i, features, current, active)
            info["loop"] = status
            if targets:
                poses, details = active_graph(active, current, targets, pinned=self.mode == "pin")
                shift, turn = change(current, poses[-1])
                before = np.mean([np.linalg.norm(delta(current, v)) for v in targets])
                after = np.mean([np.linalg.norm(delta(poses[-1], v)) for v in targets])
                info.update(loop_mm=1000*shift, loop_deg=np.degrees(turn), **details)
                stable = details["final_cost"] < details["initial_cost"]
                if self.mode == "pin":
                    stable = (details["final_cost"] <= details["initial_cost"]
                              and details["max_edge_mm"] <= 60. and details["max_edge_deg"] <= 3.)
                if (stable and after < before
                        and shift <= .45 and turn <= np.radians(30.)):
                    for a, T in zip(active[1:], poses[1:-1], strict=True):
                        self._change(a, T, updates)
                    current, votes, info["loop"] = poses[-1], targets, "accepted"
                else:
                    info["loop"] = "graph_reject"
        self.anchors.append(Anchor(i, current.copy(), features, self._sample(obs, current, i), increment, votes))
        for a in list(self.anchors)[:-8]:
            a.cloud = None
        self.frames.append(obs)
        self.check = None
        return current, updates

    def push(self, i, frame):
        start = perf_counter()
        model, self.model = self.model, None
        if (not isinstance(frame, SensorFrame) or i <= self.last_index or i < 0
                or not np.isfinite(frame.time) or frame.time <= self.tracker.time):
            raise ValueError("need increasing sensor indices and timestamps")
        self.last_index = i
        self.last_candidates = []
        info = dict(status="missing", keyframe=int(i % 8 == 0), prior="adjacent",
                    recovery="none", gap_before=self.gap, loop="off", ba="off", window="off",
                    map_attached=int(model is not None), map_rays=0, map_used=0, map_accepted=0,
                    accepted=0, n_revisions=0)
        if frame.rgb is None or frame.depth is None:
            self.gap += 1
            self.tracker.time = frame.time
            info["dt_ms"] = (perf_counter()-start)*1000
            return None, {}, info
        obs = Observation.from_rgbd(frame.time, frame.K, frame.rgb, frame.depth)
        prior, report = self.tracker.push(obs)
        info.update(status=report["status"], local=report["status"],
                    local_inliers=report.get("inliers", 0))
        features = None
        if prior is None and self.tracker.reference is not None:
            M, report = wide_match(self.tracker.reference, obs)
            info["wide"] = report["status"]
            if M is not None:
                prior, info["recovery"] = self.tracker.pose @ np.linalg.inv(M), "wide"
            elif self.mode not in ("C0", "C2"):
                prior, info["r0"] = recover(self.history, obs)
                if prior is not None:
                    info["recovery"] = "R0"
                elif self.mode in ("full", "pin") and self.anchors:
                    features = self._extract(obs)
                    proposals, info["relocalize"] = self._loop(i, features, None, [], force=True)
                    if proposals:
                        d = delta(*proposals)*.5
                        prior = proposals[0] @ motion(d[:3], d[3:])
                        info["recovery"] = "archive"
            if prior is not None:
                info["status"] = info["prior"] = info["recovery"]
                self.tracker.reference = obs
        if prior is None:
            self.gap += 1
            info.update(dt_ms=(perf_counter()-start)*1000, cache=len(self.anchors))
            return None, {}, _native(info)
        pose, revisions = prior, {}
        if i % 8 == 0:
            if features is None and self.mode in ("full", "pin"):
                features = self._extract(obs)
            pose, revisions = self._key(i, obs, prior, features, model, info)
        elif i % 8 == 4:
            self.check = sample(obs, prior, i)
        carry = prior if self.mode == "write" else pose
        self.gap = 0
        self.last_carry = self.tracker.pose = carry.copy()
        self.history.append((i, obs, carry.copy()))
        info.update(accepted=1, n_revisions=len(revisions), cache=len(self.anchors),
                    dt_ms=(perf_counter()-start)*1000)
        return pose.copy(), revisions, _native(info)
