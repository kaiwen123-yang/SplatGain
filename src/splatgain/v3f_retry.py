"""Optional RGB-D recovery after rejection by the standard adjacent tracker."""
from dataclasses import replace

import cv2
import numpy as np
from .odometry import Tracker, register, motion
from .v3_track import change, delta, Level, pyramid, sample


def fit(a, b, epipolar=False):
    if not 0 < b.time-a.time <= .20:
        return None, dict(status='gap')
    M, forward = register(a, b, more_features=True, epipolar=epipolar)
    N, backward = register(a, b, more_features=True, reverse=True, epipolar=epipolar)
    info = {'forward': forward['status'], 'backward': backward['status']}
    if M is not None and N is not None:
        shift, angle = change(M, N)
        if shift > .12 or angle > np.deg2rad(2.5):
            return None, dict(info, status='conflict')
    candidates = [(T, meta) for T, meta in ((M,forward), (N,backward)) if T is not None]
    if not candidates:
        return None, dict(info, status='unsupported')
    T, meta = max(candidates, key=lambda p: p[1]['inliers'])
    if np.linalg.norm(T[:3,3]) > .45 or change(np.eye(4), T)[1] > np.deg2rad(30):
        return None, dict(info, status='jump')
    return T, dict(meta, **info, status='epipolar_retry' if epipolar else 'rgbd_retry')


def retry(a, b):
    T, meta = fit(a, b)
    if T is None and meta['status'] in ('unsupported', 'conflict'):
        return fit(a, b, epipolar=True)
    return T, meta


def plane_retry(a, b, velocity):
    """Use the previous body rate as a prior, never as an image-free output.

    Point/plane and brightness residuals update constrained directions. With
    a blank wall, tangential motion is weak and can inherit prior error.
    Checker rays are withheld from the fit. Use original depths for validation.
    """
    dt = b.time-a.time
    if velocity is None or not 0 < dt <= .15:
        return None
    step = velocity*dt
    for v, bound in ((step[:3], 2.5*dt), (step[3:], 3.*dt)):
        v *= min(1., bound/max(1.e-10, np.linalg.norm(v)))
    prior = motion(step[:3], step[3:])
    source = sample(a, np.eye(4), -1, step=4)
    if len(source) < 160:
        return None
    held = np.arange(len(source)) % 4 == 0
    trial, check = source.subset(~held), source.subset(held)
    # Fill only small holes with >= 5 locally agreeing samples.
    def total(x):
        return cv2.boxFilter(x, -1, (5, 5), normalize=False)
    n = total((b.z > 0).astype('f'))
    mean = total(b.z)/np.maximum(n, 1.)
    var = total(b.z*b.z)/np.maximum(n, 1.)-mean**2
    target = replace(b, z=np.where((b.z == 0) & (n >= 5) & (var < .03**2), mean, b.z))
    T = prior.copy()
    steps = 0
    levels = [Level(im, target, i) for i, im in enumerate(pyramid(target.gray))]
    for level in reversed(levels):
        old = level.score(trial,T)[0].mean()
        for _ in range(5):
            system = level.system(trial,T)
            if system is None:
                break
            H, rhs = system[:2]
            damping = .001*np.maximum(1.,H.diagonal()) + np.array([900.,900.,900.,6400.,6400.,6400.])
            update = np.linalg.solve(H+np.diag(damping),-rhs)
            proposed = T@np.linalg.inv(motion(update[:3],update[3:]))
            new = level.score(trial,proposed)[0].mean()
            if not new < old:
                break
            T, old = proposed, new
            steps += 1
    raw = Level(b.gray.astype('f'), b, 0)
    before = raw.score(check,prior)[0]
    after, cells = raw.score(check,T)
    good = (after < 1.) & (cells >= 0)
    shift, angle = change(prior,T)
    if (not steps or good.sum() < 32 or len(np.unique(cells[good])) < 2
            or after.mean() > before.mean()+.01 or shift > .12 or angle > .10):
        return None
    return T


class RetryTracker(Tracker):
    def __init__(self):
        super().__init__()
        self.velocity = None

    def coast(self, obs, gap):
        """Keep an internal motion prior only. Do not emit a pose or map write.

        After all registration and relocalization attempts have failed, a short
        gap can still be bridged by the next measured image pair. The gap
        itself must remain missing, and the prediction's error can persist.
        """
        if self.reference is None or self.velocity is None or not 1 <= gap <= 4:
            return False
        dt = obs.time-self.reference.time
        if not 0 < dt <= .10:
            return False
        inc = self.velocity*dt
        for v, limit in ((inc[:3], 2.5*dt), (inc[3:], 3.*dt)):
            v *= min(1., limit/max(1.e-10, np.linalg.norm(v)))
        self.pose = self.pose @ motion(inc[:3], inc[3:])
        self.reference = obs
        return True

    def push(self, obs):
        previous, anchor = self.reference, self.pose.copy()
        pose, meta = super().push(obs)
        if previous is None:
            return pose, meta
        dt = obs.time-previous.time
        if pose is not None:
            self.velocity = delta(anchor,pose)/dt
            return pose, meta
        M, result = retry(self.reference, obs)
        if M is None:
            T = plane_retry(self.reference, obs, self.velocity)
            if T is None:
                return None, dict(meta, retry=result['status'])
            self.pose = anchor@T
            self.reference = obs
            self.velocity = delta(anchor,self.pose)/dt
            return self.pose.copy(), dict(status='plane_retry', original=meta['status'])
        self.reference = obs
        self.pose = self.pose @ np.linalg.inv(M)
        self.velocity = delta(anchor,self.pose)/dt
        return self.pose.copy(), dict(result, original=meta['status'])
