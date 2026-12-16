"""Local RGB-D bundle adjustment. Update only after independent checks.

Jointly adjust landmarks and two camera poses. First of three frames is
fixed. Pixels and depths are sensor measurements, without supplied poses.
"""
import cv2
import numpy as np

from .odometry import motion, project, transform, xyz
from .v3_track import Level, change, validation


def tracks(frames):
    """Construct three-view tracks with bidirectional LK and projective gates."""
    source, pose = frames[-1]
    p = cv2.goodFeaturesToTrack(source.gray, 500, .01, 10, mask=(source.z > 0).astype(np.uint8))
    if p is None or len(p) < 24:
        return None
    p = p.reshape(-1, 2)
    x, y = np.rint(p).astype(int).T
    z = source.z[y, x]
    world = transform(xyz(p, z, source.K), pose)
    valid = np.ones(len(world), dtype=bool)
    terms = []
    for obs, Twc in frames[:-1]:
        pc = transform(world, np.linalg.inv(Twc))
        guess = project(pc, obs.K)
        ok = np.isfinite(guess).all(1) & (pc[:, 2] > .12)
        ok &= ((guess > 3) & (guess < np.array(obs.z.shape[::-1])-4)).all(1)
        q = np.where(ok[:, None], guess, p).astype(np.float32)
        q, good, _ = cv2.calcOpticalFlowPyrLK(source.gray, obs.gray, p, q,
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW, maxLevel=2)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(obs.gray, source.gray, q, p.copy(),
                                                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW, maxLevel=2)
        ok &= (good.ravel() != 0) & (reverse.ravel() != 0)
        ok &= (np.linalg.norm(back-p, axis=1) < 1.) & (np.linalg.norm(guess-q, axis=1) < 10.)
        h, w = obs.z.shape
        x, y = np.rint(q).astype(int).T
        ok &= (x > 0) & (x < w-1) & (y > 0) & (y < h-1)
        measured = obs.z[y.clip(0, h-1), x.clip(0, w-1)]
        valid &= ok & (measured > 0.) & (np.abs(measured-pc[:, 2]) < .06)
        terms.append(np.c_[q, measured])
    terms.append(np.c_[p, z])
    occupied = (p[valid] * [4/source.z.shape[1], 3/source.z.shape[0]]).astype(int) @ [1, 4]
    if valid.sum() < 24 or len(np.unique(occupied)) < 5:
        return None
    return world[valid], np.array(terms, dtype=float)[:, valid]


def linearise(P, poses, K, measured):
    """Per-track robust residual and Jacobians; camera variables exclude gauge."""
    rows = np.zeros((len(P), 9, 3+12))
    residual = np.zeros((len(P), 9))
    scale = np.array([1.3, 1.3, .018])
    for j, (pose, calibration, obs) in enumerate(zip(poses, K, measured, strict=True)):
        L = np.linalg.inv(pose)
        pc = transform(P, L)
        if (pc[:, 2] <= .05).any():
            raise ValueError("bundle step crossed camera")
        proj = project(pc, calibration)
        select = slice(3*j, 3*j+3)
        residual[:, select] = (np.c_[proj, pc[:, 2]]-obs)/scale
        g = np.zeros((len(P), 3, 3))
        g[:, 0, 0] = calibration[0, 0]/pc[:, 2]
        g[:, 1, 1] = calibration[1, 1]/pc[:, 2]
        g[:, :2, 2] = -(proj-calibration[:2, 2])/pc[:, 2, None]
        g[:, 2, 2] = 1.
        g /= scale[None, :, None]
        rows[:, select, :3] = g @ L[:3, :3]
        if j:
            k = 3+6*(j-1)
            rows[:, select, k:k+6] = np.concatenate((g, np.cross(pc[:, None], g)), axis=2)
    return residual, rows


def solve_step(residual, rows, damping):
    """Eliminate independent 3D points. Never form a dense landmark Hessian."""
    jt = (rows/(1.+residual[..., None]**2)).transpose(0, 2, 1)
    H = jt @ rows
    rhs = -jt @ residual[..., None]
    A, B, C = H[:, :3, :3], H[:, :3, 3:], H[:, 3:, 3:].sum(0)
    A = A + np.eye(3)*np.maximum(1., A.diagonal(axis1=1, axis2=2))[:, None, :]*damping
    C += np.diag(damping*np.maximum(1., C.diagonal()))
    left = np.linalg.solve(A, B).transpose(0, 2, 1)
    cam = np.linalg.solve(C - (left@B).sum(0), (rhs[:, 3:]-left@rhs[:, :3]).sum(0))
    dP = np.linalg.solve(A, rhs[:, :3]-B@cam)
    return cam.reshape(2, 6), dP[..., 0]


def bundle(P, poses, K, measured):
    damping = .001
    residual, rows = linearise(P, poses, K, measured)
    cost = initial = np.log1p(residual**2).mean()
    for _ in range(5):
        cam, dP = solve_step(residual, rows, damping)
        proposal = [poses[0]]
        for c, d in zip(poses[1:], cam, strict=True):
            proposal.append(c @ np.linalg.inv(motion(d[:3], d[3:])))
        try:
            r, J = linearise(P+dP, proposal, K, measured)
        except ValueError:
            damping *= 10.
            continue
        score = np.log1p(r**2).mean()
        if score < cost:
            P, poses, residual, rows = P+dP, proposal, r, J
            cost, damping = score, max(1.e-5, damping*.5)
        else:
            damping *= 10.
    return poses, initial, cost


def adjust(frames, separate):
    """Return revised poses or decline the entire update, including its past anchor."""
    data = tracks(frames)
    if data is None:
        return None, dict(ba="no_tracks")
    P, measurements = data
    original = [pose for _, pose in frames]
    revised, before, after = bundle(P, original, [obs.K for obs, _ in frames], measurements)
    info = dict(ba_tracks=len(P), ba_before=before, ba_after=after)
    if after >= before:
        return None, dict(info, ba="loss")
    for j in (1, 2):
        obs = frames[j][0]
        m, rad = change(original[j], revised[j])
        level = Level(obs.gray.astype(np.float32), obs, 0)
        test = validation(level, separate, original[j], revised[j])
        info.update({f"ba{j}_mm": m*1000, f"ba{j}_deg": np.degrees(rad),
                     f"ba{j}_gain": test["test_gain"], f"ba{j}_blocks": test["test_blocks"]})
        if m > .02 or rad > np.pi/180:
            return None, dict(info, ba="conflict")
        if test["test_blocks"] < 5 or test["test_gain"] < -.01 or test["test_worst"] < -.12:
            return None, dict(info, ba="history")
    return revised, dict(info, ba="accept")
