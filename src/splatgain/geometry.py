"""NumPy reference geometry. Column-vector notation, radians, float64.

T_WC = (R, p) maps camera coordinates to world coordinates. A flow velocity
uses a body angular rate and a world translation rate on SO(3) x R^3.
The projection differential instead uses a right SE(3) pose perturbation
ordered as (body translation, body rotation).
"""
import numpy as np


def _array(x, name, shape=None):
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real")
    a = np.asarray(x, dtype=np.float64)
    if shape is not None and a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite numbers")
    return a


def _rotation(R):
    R = _array(R, "rotation", (3, 3))
    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(R) <= 0):
        raise ValueError("expected a proper rotation")
    return R


def _hat(v):
    """Cross-product matrix for vectors of shape (..., 3)."""
    x, y, z = np.moveaxis(v, -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(
        v.shape[:-1] + (3, 3)
    )


def so3_exp(w):
    """Rotation vector (3,) to (3,3) via Rodrigues' formula."""
    w = _array(w, "rotation vector", (3,))
    angle = np.hypot.reduce(w)
    if angle == 0:
        return np.eye(3)
    if not np.isfinite(angle):
        raise ValueError("rotation angle outside floating-point range")
    axis = _hat(w / angle)
    # Half-angle form avoids cancellation in 1 - cos(angle) near zero.
    return np.eye(3) + np.sin(angle) * axis + 2 * np.sin(angle / 2)**2 * (axis @ axis)


def so3_log(R):
    """Principal rotation vector with norm in [0, pi].

    At a half turn the sign is ambiguous. Choose the axis whose dominant
    component is positive when the skew part is at roundoff level.
    """
    R = _rotation(R)
    skew = (R - R.T) * 0.5
    v = skew[[2, 0, 1], [1, 2, 0]]
    sine = np.hypot.reduce(v)
    cosine = np.clip((np.trace(R) - 1) * 0.5, -1.0, 1.0)
    angle = np.arctan2(sine, cosine)
    if cosine < -0.9:
        # sym(R) - cos(theta) I = (1 - cos(theta)) n n^T. Its largest
        # diagonal gives a well conditioned axis even when sin(theta) vanishes.
        outer = 0.5 * (R + R.T) - cosine * np.eye(3)
        axis = outer[:, np.argmax(np.diag(outer))]
        axis = axis / np.linalg.norm(axis)
        if sine > 16 * np.finfo(float).eps and axis @ v < 0:
            axis = -axis
        return angle * axis
    if sine == 0:
        return np.zeros(3)
    return (angle / sine) * v


def flow_path(R0, p0, R1, p1, t):
    """Return (R_t, p_t, omega_body, v_world) for a coupled endpoint pair.

    R_t = R0 exp(t log(R0.T R1)), p_t = (1-t) p0 + t p1, 0 <= t <= 1.
    The targets satisfy R_t.T dR_t/dt = hat(omega_body), dp_t/dt = v_world.
    This constructs conditional training targets, without fitting a model.
    """
    t = float(_array(t, "t", ()))
    if not 0 <= t <= 1:
        raise ValueError("t must lie in [0, 1]")
    R0, R1 = _rotation(R0), _rotation(R1)
    p0, p1 = _array(p0, "p0", (3,)), _array(p1, "p1", (3,))
    omega = so3_log(R0.T @ R1)
    return R0 @ so3_exp(t * omega), (1 - t) * p0 + t * p1, omega, p1 - p0


def flow_step(R, p, omega_body, v_world, dt):
    """Single Lie-Euler step for a frozen velocity on SO(3) x R^3."""
    dt = float(_array(dt, "dt", ()))
    R, p = _rotation(R), _array(p, "p", (3,))
    omega = _array(omega_body, "omega_body", (3,))
    v = _array(v_world, "v_world", (3,))
    return R @ so3_exp(dt * omega), p + dt * v


def _camera(K, R, p, X):
    K = _array(K, "K", (3, 3))
    if K[0, 0] <= 0 or K[1, 1] <= 0 or K[1, 0] != 0 or not np.array_equal(K[2], [0, 0, 1]):
        raise ValueError("expected upper triangular pinhole intrinsics with positive focal lengths")
    X = _array(X, "world points")
    if X.shape[-1:] != (3,):
        raise ValueError("world points must have shape (..., 3)")
    # Row-batched equivalent of R.T @ (X - p).
    x = (X - _array(p, "p", (3,))) @ _rotation(R)
    if np.any(x[..., 2] <= 0):
        raise ValueError("camera depth must be positive for every point")
    uv = (x @ K[:2].T) / x[..., 2:3]
    return K, x, uv


def project(K, R, p, X):
    """Undistorted pinhole pixels (...,2) for world points (...,3)."""
    return _camera(K, R, p, X)[2]


def projection_jacobian(K, R, p, X):
    """Return d(pixel)/d(rho, theta) for T_WC Exp(xi) at zero, (...,2,6).

    The right perturbation yields dx_camera = -rho + hat(x_camera) theta.
    For an observed-minus-projected residual, negate the returned Jacobian.
    """
    K, x, uv = _camera(K, R, p, X)
    d_pixel = (K[:2] - uv[..., :, None] * K[2]) / x[..., 2, None, None]
    return np.concatenate((-d_pixel, d_pixel @ _hat(x)), axis=-1)
