"""A tangent covariance restriction from multi-view center and flank evidence."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


ANGLES = np.arange(8)*np.pi/4.
DIRS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=1)
RADIUS = 1.6
STRENGTH = 1.5


@dataclass
class Aperture:
    pressure: np.ndarray
    center: np.ndarray
    clear: np.ndarray
    witnesses: np.ndarray


def probe(center, quat, scale, T, K, images):
    """Use center-confirmed cameras only to test angular footprint overhang.

    Depth values are raw uint16 millimetres from mapping observations. A
    foreground observation in front of the Gaussian supplies no deletion vote.
    """
    n, v = len(center), len(T)
    if (center.shape != (n, 3) or quat.shape != (n, 4) or scale.shape != (n, 3)
            or v < 1 or T.shape != (v, 4, 4) or K.shape != (3, 3) or len(images) != v
            or not np.allclose(scale[:, 0], scale[:, 1], atol=2.e-6)):
        raise ValueError("need a circular tangent plane and calibrated write views")
    if not all(np.isfinite(x).all() for x in (center, quat, scale, T, K)) or (scale <= 0).any():
        raise ValueError("invalid geometry")
    axes = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    local = axes[:, :, :2]*scale[:, None, :2]
    rays = np.concatenate((center[:, None], center[:, None]+RADIUS*(DIRS[None]@local.transpose(0, 2, 1))), 1)
    agree, conflict, mass = np.zeros(n), np.zeros(n), np.zeros((n, 8))
    width = np.zeros_like(mass)
    for pose, z in zip(T, images, strict=True):
        if z.ndim != 2 or z.dtype != np.uint16:
            raise ValueError("expected unsigned millimetres")
        h, w = z.shape
        xyz = (rays-pose[:3, 3])@pose[:3, :3]
        depth = xyz[:, :, 2]
        ij = np.rint(xyz[:, :, :2]/np.maximum(depth, .1)[..., None]*K.diagonal()[:2]+K[:2, 2])
        x, y = ij.astype(int).transpose(2, 0, 1)
        ok = (depth > .1) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        d = .001*z[y.clip(0, h-1), x.clip(0, w-1)]
        ok &= (d >= .3) & (d <= 8.)
        tau = np.minimum(.15, .025+.008*depth**2)
        gap = (d-depth)/tau
        support = ok[:, 0]*(np.abs(gap[:, 0]) < 1.5)*np.exp(-.5*gap[:, 0]**2)
        clear = ok & (gap > 2.)
        agree += support
        conflict += clear[:, 0]
        # Hidden and unknown flanks cannot certify free space or provide support.
        usable = ok[:, 1:] & (gap[:, 1:] >= -1.5)
        width += support[:, None]*usable
        mass += support[:, None]*clear[:, 1:]
    pressure = mass/(1.+width)
    return Aperture(pressure, agree, conflict, width)


def revise(quat, log_scale, result, mode, strength=STRENGTH):
    """Apply same-area isotropic or cross-axis rival deformations in 3D."""
    if mode not in ("direction", "isotropic", "orthogonal", "none") or not 0 <= strength <= 4.:
        raise ValueError("unknown intervention")
    if mode == "none":
        return quat.copy(), log_scale.copy()
    if not np.allclose(log_scale[:, 0], log_scale[:, 1], atol=1.e-6):
        raise ValueError("tangential scales must agree before restriction")
    p = result.pressure
    if p.shape != (len(quat), 8) or not np.isfinite(p).all() or (p < 0.).any() or (p > 1.).any():
        raise ValueError("invalid evidence")
    # M=(2/8) sum p_j u_j u_j^T. Eigenvalues are in [0,1] by the tight frame identity.
    mxx = .25*(p@np.square(DIRS[:, 0]))
    myy = .25*(p@np.square(DIRS[:, 1]))
    mxy = .25*(p@(DIRS[:, 0]*DIRS[:, 1]))
    theta = .5*np.arctan2(2.*mxy, mxx-myy)
    average = .5*(mxx+myy)
    spacing = np.hypot(.5*(mxx-myy), mxy)
    if mode == "isotropic":
        spacing = spacing*0.
    if mode == "orthogonal":
        spacing = -spacing
    eigen = np.stack((average+spacing, average-spacing), 1).clip(0., 1.)
    normal = np.zeros((len(quat), 3))
    normal[:, 2] = theta
    result_quat = quat.copy()
    changed = np.abs(spacing) > 1.e-9
    if changed.any():
        before = Rotation.from_quat(quat[changed][:, [1, 2, 3, 0]])
        after = before*Rotation.from_rotvec(normal[changed])
        result_quat[changed] = after.as_quat()[:, [3, 0, 1, 2]]
    scale = log_scale.copy()
    scale[:, :2] -= strength*eigen
    assert np.isfinite(scale).all()
    return result_quat, scale
