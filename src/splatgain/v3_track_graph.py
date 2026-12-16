"""Gauge-fixed, robust SE(3) graph on recorded causal keyframe constraints.

The solver never reads images, ground truth or query scores. This experiment
refits all prior poses at the end of the sequence, not at arrival time.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .odometry import motion


@dataclass(frozen=True)
class Factor:
    a: int
    b: int
    target: np.ndarray
    loop: bool


def cross(x):
    return np.array([[0., -x[2], x[1]], [x[2], 0., -x[0]], [-x[1], x[0], 0.]])


def inverse_left(w):
    angle = np.linalg.norm(w)
    W = cross(w)
    c = 1./12. if angle < 1.e-5 else (1.-(.5*angle)/np.tan(.5*angle))/angle**2
    return np.eye(3)-W*.5+c*(W@W)


def residual_jacobian(A, B, expected):
    """Block derivatives wrt right increments, ordered [translation, rotation]."""
    R = A[:3, :3].T @ B[:3, :3]
    t = A[:3, :3].T @ (B[:3, 3]-A[:3, 3])
    Q = expected[:3, :3].T
    w = Rotation.from_matrix(Q @ R).as_rotvec()
    H, G = np.zeros((6, 6)), np.zeros((6, 6))
    H[:3, :3], H[:3, 3:] = -Q, Q @ cross(t)
    H[3:, 3:] = -inverse_left(w) @ Q
    G[:3, :3], G[3:, 3:] = Q @ R, inverse_left(-w)
    return np.r_[Q @ (t-expected[:3, 3]), w], H, G


def system(poses, edges):
    """A double-vote loop is one observation group with two half-weight factors."""
    values, rows, cols, residuals = [], [], [], []
    cost = 0.
    ij, ik = [a.ravel() for a in np.indices((6, 6))]
    for k, edge in enumerate(edges):
        a, b = edge.a, edge.b
        r, J, K = residual_jacobian(poses[a], poses[b], edge.target)
        sigma = np.r_[np.full(3, .015), np.full(3, np.pi/180.)]
        if edge.loop:
            sigma *= 2.
            distance = np.sum((r/sigma)**2)
            cost += .5*9.*np.log1p(distance/9.)
            weight = np.sqrt(.5/(1.+distance/9.))/sigma
        else:
            cost += np.sum((r/sigma)**2)
            weight = 1./sigma
        residuals.append(weight*r)
        for index, block in ((a, J), (b, K)):
            if not index:
                continue
            values.extend((weight[:, None]*block).ravel())
            rows.extend(6*k+ij)
            cols.extend(6*(index-1)+ik)
    jac = coo_matrix((values, (rows, cols)), shape=(6*len(edges), 6*(len(poses)-1))).tocsr()
    return cost, np.concatenate(residuals), jac


def solve(initial, edges, steps=12):
    if len(initial) < 2 or len(edges) < len(initial)-1:
        raise ValueError("need a connected input path")
    poses = [T.copy() for T in initial]
    cost, r, J = system(poses, edges)
    stamp, damping, accepted = cost, .001, 0
    for _ in range(steps):
        H = J.T @ J
        step = spsolve(H+diags(damping*np.maximum(1., H.diagonal())), -(J.T @ r))
        if not np.isfinite(step).all():
            raise ValueError("invalid graph solution")
        if np.max(np.abs(step)) < 1.e-7:
            break
        trial = [poses[0]]
        for pose, d in zip(poses[1:], step.reshape(-1, 6), strict=True):
            trial.append(pose @ motion(d[:3], d[3:]))
        new, z, M = system(trial, edges)
        if new < cost:
            poses, cost, r, J = trial, new, z, M
            accepted += 1
            damping = max(1.e-8, damping*.3)
        else:
            damping *= 10.
    return poses, dict(initial_cost=stamp, final_cost=cost, solved=accepted)
