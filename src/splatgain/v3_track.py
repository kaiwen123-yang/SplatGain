"""Causal co-visible RGB-D registration for TUM v3. Poses are camera to world.

This module sees an odometry prior, current frame, sensor-only history and
optionally the map before fusion. Evaluation and trajectory labels live outside.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .odometry import motion, project, transform, xyz


def delta(A, B):
    D = np.linalg.solve(A, B)
    return np.r_[D[:3, 3], cv2.Rodrigues(D[:3, :3])[0].ravel()]


def change(A, B):
    d = delta(A, B)
    return np.linalg.norm(d[:3]), np.linalg.norm(d[3:])


def predict(history, now):
    """Constant body velocity extrapolation in the same local chart as LM."""
    if len(history) < 2:
        return None
    (t0, a), (t1, b) = history[-2:]
    if t1 <= t0 or now <= t1 or now-t1 > 3*(t1-t0):
        return None
    step = delta(a, b) * ((now-t1)/(t1-t0))
    return b @ motion(step[:3], step[3:])


@dataclass
class Cloud:
    points: np.ndarray   # world coordinates
    gray: np.ndarray     # N x 3, sampled on Gaussian pyramid 1, 2, 4
    indices: np.ndarray  # source keyframe index or -1 (fused map)

    def __len__(self):
        return len(self.points)

    def subset(self, mask):
        return Cloud(self.points[mask], self.gray[mask], self.indices[mask])

    @staticmethod
    def combine(clouds):
        return Cloud(*(np.concatenate([getattr(c, k) for c in clouds])
                       for k in ("points", "gray", "indices")))


def pyramid(gray):
    base = gray.astype(np.float32)
    half = cv2.pyrDown(base)
    return base, half, cv2.pyrDown(half)


def sample(obs, pose, index, step=12):
    if step % 4:
        raise ValueError("pyramid-aligned step required")
    y, x = np.mgrid[4:obs.z.shape[0]-4:step, 4:obs.z.shape[1]-4:step]
    y, x = y.ravel(), x.ravel()
    valid = obs.z[y, x] > 0
    y, x = y[valid], x[valid]
    points = xyz(np.c_[x, y], obs.z[y, x], obs.K)
    colors = np.column_stack([img[y//s, x//s] for s, img in zip((1, 2, 4), pyramid(obs.gray))])
    return Cloud(transform(points, pose), colors, np.full(len(x), index, dtype=int))


def visible(points, pose, K, shape, pad=2):
    """Project through the given T_wc. Keep original identities through culling."""
    pc = (points - pose[:3, 3]) @ pose[:3, :3]
    ids = np.flatnonzero(pc[:, 2] > .1)
    uv = project(pc[ids], K)
    good = ((uv >= pad) & (uv < np.array(shape[::-1])-pad)).all(1)
    idx = ids[good]
    return idx, pc[idx], uv[good]


def map_cloud(model, obs, pose, count=3000):
    """Closest previously supported centre in each 4x4 bin, before this update."""
    if hasattr(model, "feedback_subset"):
        model = model.feedback_subset(obs, pose)
    keep = model.counts >= (2 if model.frames >= 2 else 1)
    ids = np.flatnonzero(keep)
    idx, pc, uv = visible(model.field.center.numpy()[ids], pose, obs.K, obs.z.shape)
    px = (uv[:, 0]//4 + (obs.z.shape[1]//4+1)*(uv[:, 1]//4)).astype(int)
    order = np.lexsort((ids[idx], pc[:, 2], px))
    chosen = order[np.diff(px[order], prepend=-1) != 0]
    if len(chosen) > count:
        chosen = chosen[((np.arange(count)+.5)*len(chosen)/count).astype(int)]
    ids = ids[idx[chosen]]
    colors = (model.field.rgb.numpy()[ids] @ np.array([.299, .587, .114])) * 255.
    return Cloud(model.field.center.numpy()[ids].astype(float),
                 np.repeat(colors[:, None], 3, axis=1), np.full(len(ids), -1))


def choose(history, obs, pose):
    """Rank up to eight prior keyframes by projected, depth-consistent overlap."""
    scored = []
    for cloud in history[-8:]:
        if not len(cloud):
            continue
        _, pc, uv = visible(cloud.points[::3], pose, obs.K, obs.z.shape)
        x, y = np.rint(uv).astype(int).T
        overlap = np.count_nonzero(np.abs(pc[:, 2]-obs.z[y, x]) < .10)
        score = overlap / max(1, len(cloud.points[::3]))
        if score >= .12:
            scored.append((score, cloud))
    scored.sort(key=lambda x: -x[0])
    return scored[:3]


def bilinear(img, uv):
    x, y = np.floor(uv).astype(int).T
    a, b = (uv-np.c_[x, y]).T
    return ((1-b)*((1-a)*img[y, x]+a*img[y, x+1])
            + b*((1-a)*img[y+1, x]+a*img[y+1, x+1]))


def image_jacobian(p, gradient, K):
    """Jacobian of image intensity w.r.t. left perturbation of T_cw."""
    xy = gradient * K.diagonal()[:2] / p[:, 2:]
    g = np.c_[xy, -np.sum(xy*p[:, :2], axis=1)/p[:, 2]]
    return np.c_[g, np.cross(p, g)]


class Level:
    def __init__(self, gray, obs, level):
        s = 2**level
        self.K = obs.K.copy()
        self.K[:2] /= s
        self.Z = obs.z[::s, ::s]
        self.I = gray
        self.level = level
        self.gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.125)
        self.gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.125)

    def system(self, cloud, pose):
        """Reassociate robust point-to-plane and brightness terms on one scale."""
        idx, p, uv = visible(cloud.points, pose, self.K, self.Z.shape)
        x, y = np.rint(uv).astype(int).T
        u = x[:, None]+[0, -1, 1, 0, 0]
        v = y[:, None]+[0, 0, 0, -1, 1]
        z = self.Z[v, u]
        valid = (z.min(1) > 0) & (np.ptp(z, axis=1) < .08)
        valid &= np.abs(z[:, 0]-p[:, 2]) < .04+.025*self.level
        if valid.sum() < 64:
            return None
        idx, p, uv = idx[valid], p[valid], uv[valid]
        pixel = np.stack([u[valid], v[valid]], -1).reshape(-1, 2)
        c, left, right, top, bottom = xyz(pixel, z[valid].ravel(), self.K).reshape(-1, 5, 3).transpose(1, 0, 2)
        n = np.cross(right-left, bottom-top)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-10)
        depth_err = np.sum((p-c)*n, axis=1)
        gray_err = bilinear(self.I, uv)-cloud.gray[idx, self.level]
        gradient = np.column_stack((bilinear(self.gx, uv), bilinear(self.gy, uv)))
        photo = image_jacobian(p, gradient, self.K)
        J = np.concatenate((np.c_[n, np.cross(p, n)]/.012, photo/12.))
        r = np.r_[depth_err/.012, gray_err/12.]
        w = 1./(1.+r*r)
        H = (J.T*w) @ J
        b = J.T @ (w*r)
        block = (uv * [4/self.Z.shape[1], 3/self.Z.shape[0]]).astype(int) @ [1, 4]
        good = (np.abs(depth_err) <= .024) & (np.abs(gray_err) <= 24)
        occupancy = np.bincount(block[good], minlength=12)
        return H, b, idx, np.bincount(good.astype(int), minlength=2)[1], occupancy

    def score(self, cloud, pose):
        """One score per source ray. Missing/censored evidence costs the cap."""
        loss = np.full(len(cloud), 2.)
        idx, p, uv = visible(cloud.points, pose, self.K, self.Z.shape)
        x, y = np.rint(uv).astype(int).T
        depth = np.abs(self.Z[y, x]-p[:, 2])/.04
        gray = np.abs(bilinear(self.I, uv)-cloud.gray[idx, self.level])/32.
        loss[idx] = np.minimum(depth, 1.) + np.minimum(gray, 1.)
        regions = np.full(len(cloud), -1)
        regions[idx] = (uv * [4/self.Z.shape[1], 3/self.Z.shape[0]]).astype(int) @ [1, 4]
        return loss, regions


def observability(H):
    """Translation/rotation Schur minima in metres/radians for the local chart."""
    eig = np.linalg.eigvalsh(H)
    a, b, c = H[:3, :3], H[:3, 3:], H[3:, 3:]
    t = a - b @ np.linalg.pinv(c, hermitian=True) @ b.T
    r = c - b.T @ np.linalg.pinv(a, hermitian=True) @ b
    return dict(eig_min=eig[0], eig_max=eig[-1], cond=eig[-1]/max(eig[0], 1.e-12),
                obs_t=np.linalg.eigvalsh(t)[0], obs_r=np.linalg.eigvalsh(r)[0])


def optimise(levels, cloud, initial):
    """Coarse-to-fine robust LM. Trial acceptance retains the source denominator."""
    pose = initial.copy()
    nstep = 0
    for level in reversed(levels):
        damping = .002
        old, _ = level.score(cloud, pose)
        for _ in range(4):
            system = level.system(cloud, pose)
            if system is None:
                break
            H, b = system[:2]
            regularised = H+np.diag(damping*np.maximum(1., H.diagonal()))
            step = np.linalg.solve(regularised, -b)
            if np.linalg.norm(step) < 1.e-5:
                break
            trial = pose @ np.linalg.inv(motion(step[:3], step[3:]))
            new, _ = level.score(cloud, trial)
            if new.mean() < old.mean():
                pose, old = trial, new
                damping = max(damping*.5, 1.e-5)
                nstep += 1
            else:
                damping *= 10.
    return pose, nstep


def validation(level, separate, prior, trial):
    a, blocks = level.score(separate, prior)
    b, _ = level.score(separate, trial)
    valid = (a < 2.) & (blocks >= 0)
    gains = []
    for j in range(12):
        select = valid & (blocks == j)
        if select.sum() >= 8:
            gains.append((a[select]-b[select]).mean())
    return dict(test_rays=int(valid.sum()), test_blocks=len(gains),
                test_gain=float((a-b).mean()) if len(a) else 0.,
                test_agree=sum(v >= -.01 for v in gains),
                test_worst=min(gains, default=0.))


def reason(info):
    if info["inliers"] < 140 or info["blocks"] < 6:
        return "sparse"
    if info["cond"] > 1.e5 or min(info["obs_t"], info["obs_r"]) < 1.e4:
        return "degenerate"
    if info["shift_mm"] > 40 or info["turn_deg"] > 2:
        return "conflict"
    if info["gain"] <= 0:
        return "fit"
    if info["test_blocks"] < 5 or info["test_gain"] < -.01:
        return "history"
    if info["test_agree"] < .5*info["test_blocks"] or info["test_worst"] < -.12:
        return "region"
    return "accept"


def register_window(history, obs, prior, forecast, separate, model=None):
    """The independent check frame never enters the fit or the frozen map."""
    chosen = choose(history, obs, prior)
    info = dict(anchors="|".join(str(c.indices[0]) for _, c in chosen),
                overlap=max((s for s, _ in chosen), default=0.),
                map_rays=0, forecast=0, steps=0, status="no_overlap")
    if not chosen or separate is None:
        return prior, info
    sources = [c for _, c in chosen]
    if model is not None:
        old = map_cloud(model, obs, prior)
        info["map_rays"] = len(old)
        sources.append(old)
    cloud = Cloud.combine(sources)
    levels = [Level(gray, obs, j) for j, gray in enumerate(pyramid(obs.gray))]
    initial = prior
    if forecast is not None:
        m, rad = change(forecast, prior)
        info.update(vel_mm=m*1000, vel_deg=np.degrees(rad))
        if m < .035 and rad < .03:
            a = levels[-1].score(cloud, prior)[0]
            b = levels[-1].score(cloud, forecast)[0]
            if b.mean() < a.mean():
                initial = forecast
                info["forecast"] = 1
    trial, steps = optimise(levels, cloud, initial)
    level = levels[0]
    system = level.system(cloud, trial)
    if system is None:
        return prior, dict(info, status="insufficient")
    H, _, idx, inliers, occupancy = system
    shift, turn = change(prior, trial)
    before = level.score(cloud, prior)[0]
    after = level.score(cloud, trial)[0]
    info.update(steps=steps, correspondences=len(idx), inliers=int(inliers),
                blocks=int((occupancy >= 8).sum()), cells="|".join(map(str, occupancy)),
                shift_mm=shift*1000, turn_deg=np.degrees(turn), gain=(before-after).mean(),
                **observability(H), **validation(level, separate, prior, trial))
    info["status"] = reason(info)
    return (trial if info["status"] == "accept" else prior), info
