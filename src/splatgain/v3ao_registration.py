"""A single correction for the recent submap and its sources.

Depth uncertainty is eliminated in the relative error of an RGB-D match.
Admission uses a separate subset of write observations. All transforms are T_wc.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Matches:
    now: np.ndarray
    old: np.ndarray
    ray_now: np.ndarray
    ray_old: np.ndarray
    scale: np.ndarray
    frame: np.ndarray

    def take(self, mask):
        return Matches(**{k: v[mask] for k, v in vars(self).items()})


def transform(points, T):
    return points@T[:3,:3].T+T[:3,3]


def precision(first, second, sigma, *, shared):
    """Profile both ray ranges. The remaining 3-D discrepancy is in meters."""
    n = len(first)
    if not (first.shape == second.shape == (n,3) and sigma.shape == (n,)):
        raise ValueError("bad rays")
    if (sigma <= 0.).any() or not all(np.isfinite(x).all() for x in (first,second,sigma)):
        raise ValueError("finite observations with positive uncertainty required")
    eye = np.eye(3)
    if not shared:
        return eye[None]/np.square(sigma[:, None, None])
    # Pixel localization plus a depth-dependent range displacement on each ray.
    sideways = .4*sigma
    vectors = np.stack((first, -second), 2)*sigma[:, None, None]
    covariance = np.square(sideways[:, None, None])*eye[None] + vectors@vectors.transpose(0,2,1)
    return np.linalg.inv(covariance)


def coordinates(matches, T):
    return transform(matches.now, T), matches.ray_now@T[:3,:3].T


def solution(matches, *, shared):
    if len(matches.now) < 16:
        return np.eye(4)
    T = np.eye(4)
    I = np.eye(3)
    for sigma in (4., 3., 2., 1.5, 1.5, 1.5):
        x, ray = coordinates(matches,T)
        W = precision(ray,matches.ray_old,matches.scale,shared=shared)
        y = x-matches.old
        innovation = (W@y[:,:,None])[:,:,0]
        residual = np.maximum(0., (y*innovation).sum(1))
        # Suppress gross changes while preserving midrange depth support.
        w = 1./(1.+residual/sigma**2)
        anchor = np.average(x, axis=0, weights=w)
        d = x-anchor
        J = np.empty((len(x),3,6))
        J[:,:,:3] = I
        J[:,:,3:] = np.cross(I[None],d[:,None]).transpose(0,2,1)
        H = np.sum(J.transpose(0,2,1)@(W*w[:,None,None])@J,axis=0)
        f = np.einsum("nka,nk,n->a",J,innovation,w)
        damping = np.maximum(np.diag(H)*.0001, 1.)
        step = np.linalg.solve(H+np.diag(damping),-f)
        step *= min(1., .055/max(1.e-10,np.linalg.norm(step[:3])), .03/max(1.e-10,np.linalg.norm(step[3:])))
        rot = Rotation.from_rotvec(step[3:]).as_matrix()
        change = np.eye(4)
        change[:3,:3] = rot
        change[:3,3] = anchor+step[:3]-rot@anchor
        T = change@T
    return T


def admit(validation, T):
    """Use non-fit observations to assess a common correction to the recent poses."""
    if len(validation.now)<24 or len(set(validation.frame))<3:
        return False, dict(before=0.,after=0.,supported=0)
    def risk(U):
        a = transform(validation.now, U)-validation.old
        d2 = (a*a).sum(1)/validation.scale**2
        return np.log1p(d2/4.)
    A, B = risk(np.eye(4)), risk(T)
    # Give the same weight to each independent sensor time, not to its feature count.
    by_frame = np.array([(A[validation.frame==k].mean(),B[validation.frame==k].mean())
                         for k in np.unique(validation.frame)])
    a, b = by_frame.mean(0)
    shift = np.linalg.norm(transform(validation.now, T)-validation.now, axis=1)
    reliable = (b < .97*a and (by_frame[:,1]<by_frame[:,0]).mean() >= .60
                and np.quantile(shift,.90)<.14 and Rotation.from_matrix(T[:3,:3]).magnitude()<.075)
    return bool(reliable), dict(before=float(a),after=float(b),supported=len(by_frame))


def rotate_field(g, T):
    h = g.copy()
    h[:,:3] = transform(g[:,:3].astype("d"), T)
    old = Rotation.from_quat(g[:,[4,5,6,3]])
    q = (Rotation.from_matrix(T[:3,:3])*old).as_quat()
    h[:,3:7] = q[:,[3,0,1,2]]
    return h
