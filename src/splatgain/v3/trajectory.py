"""Offline trajectory metrics for already matched camera-to-world poses."""
import numpy as np


def _poses(values):
    a = np.asarray(values)
    if a.ndim != 3 or a.shape[1:] != (4, 4) or len(a) < 2 or a.dtype.kind not in "iuf":
        raise ValueError("expected at least two real N x 4 x 4 poses")
    a = a.astype(np.float64, copy=False)
    r = a[:, :3, :3]
    if (not np.isfinite(a).all()
            or not np.allclose(a[:, 3], [0., 0., 0., 1.], atol=1.e-7, rtol=0)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1.e-5, rtol=0)
            or np.any(np.linalg.det(r) <= 0)):
        raise ValueError("poses must be finite proper rigid transforms")
    return r, a[:, :3, 3]


def _steps(r, p):
    # T_i^{-1} T_{i+1}, expressed in the camera frame at i.
    rt = r[:-1].transpose(0, 2, 1)
    return rt @ r[1:], (rt @ np.diff(p, axis=0)[..., None])[..., 0]


def evaluate(estimated, reference):
    """Compute metric ATE and consecutive-pair RPE from T_wc in metres.

    Inputs must have the same timestamps in the same order. The caller handles
    association, rejected frames and coverage. ATE fits one global SE(3) to
    camera centres, without scale. RPE uses every adjacent pair in the supplied
    sequence. Its interval is one matched step, not necessarily one second.
    """
    re, pe = _poses(estimated)
    rr, pr = _poses(reference)
    if len(pe) != len(pr):
        raise ValueError("estimated and reference poses must be paired")

    # Row-vector Kabsch. A negative determinant would allow a reflection.
    x, y = pe-pe.mean(0), pr-pr.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    residual = x @ (u @ vt) - y

    de, te = _steps(re, pe)
    dr, tr = _steps(rr, pr)
    # The rotation dr.T in dr.T @ (te-tr) preserves translation norm.
    rotation = dr.transpose(0, 2, 1) @ de
    skew = rotation-rotation.transpose(0, 2, 1)
    sine2 = np.linalg.norm(skew[:, [2,0,1], [1,2,0]], axis=1)
    cosine2 = np.trace(rotation, axis1=1, axis2=2)-1.
    angles = np.arctan2(sine2, cosine2)

    def rmse(errors):
        return float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))

    return dict(ate_rmse_m=rmse(residual), rpe_translation_rmse_m=rmse(te-tr),
                rpe_rotation_rmse_rad=rmse(angles[:, None]))
