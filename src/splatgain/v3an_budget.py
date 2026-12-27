"""Optical depth budget on fixed calibrated poses, plus a strict quantized map update."""
from pathlib import Path
from hashlib import sha256
import ctypes as C
import numpy as np
from .v3x_compact import normals, unpack


def bound(delta, beta=.5, eta=.04, eps=.1):
    delta = np.asarray(delta, float)
    if not np.isfinite(delta).all() or (delta <= eps).any() or not 0. < beta <= 1. or not 0 <= eta < eps:
        raise ValueError("invalid depth bound")
    return np.log1p(beta*(eps-eta)/(delta-eps))


def revise_peak(path, a, active, T, K, observations, *, beta=.5, eta=.04):
    n, m = len(a), len(T)
    if (a.shape != (n, 14) or active.shape != (n,) or active.dtype != bool or not 0 < n <= 2000000 or
            observations.shape != (m, 120, 160) or K.shape != (3, 3) or T.shape != (m, 4, 4)
            or not 0 < m <= 512 or not 0. < beta <= 1. or not 0 <= eta < .10):
        raise ValueError("invalid eligibility or field")
    if not all(np.isfinite(t).all() for t in (a, T, K, observations)):
        raise ValueError("nonfinite data")
    if (not np.allclose(T[:, :3, :3].transpose(0, 2, 1)@T[:, :3, :3], np.eye(3), atol=1.e-6)
            or not np.allclose(np.linalg.det(T[:, :3, :3]), 1.)
            or not np.allclose(T[:, 3], [0., 0., 0., 1.]) or min(K[0,0], K[1,1]) <= 0.
            or not np.allclose(a[:, 7], a[:, 8]) or not np.allclose(np.linalg.norm(a[:, 3:7], axis=1), 1., atol=1.e-5)
            or (a[:, 7:10] <= 0.).any() or (a[:, 10] < 0.).any() or (a[:, 10] >= .999).any()):
        raise ValueError("physical inputs required")
    v = np.rint(a[:, 10].astype("d")*255.)
    if not np.allclose(v/255., a[:, 10], atol=1.e-7, rtol=0.):
        raise ValueError("quantize once before applying the bound")
    field = np.ascontiguousarray(np.c_[a[:, :3], normals(a), a[:, 7], a[:, 9], v/255.], dtype="d")
    valid = np.ascontiguousarray(active, dtype="u1")
    poses = np.ascontiguousarray(T, dtype="d")
    k = np.array([K[0,0], K[1,1], K[0,2], K[1,2]], dtype="d")
    z = np.ascontiguousarray(observations, dtype="f")
    ratio, count = np.empty(n, dtype="d"), np.empty(5, dtype="i8")
    fn = C.CDLL(str(Path(path).resolve(strict=True))).optical_budget
    fn.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
                   C.c_int, C.c_double, C.c_double, C.c_void_p, C.c_void_p]
    fn.restype = C.c_int
    rc = fn(field.ctypes.data, n, valid.ctypes.data, poses.ctypes.data, k.ctypes.data,
            z.ctypes.data, m, beta, eta, ratio.ctypes.data, count.ctypes.data)
    if rc or count[3] or count[1] != count[4] or not ((ratio>=0.) & (ratio<=1.)).all():
        raise ArithmeticError((rc, count.tolist()))
    result = np.floor(v*ratio+1.e-10).astype("u1")
    assert np.array_equal(result[~active], v[~active]) and (result <= v).all()
    return result, dict(zip(("rays", "blocked", "already_safe", "violations", "residual"),
                            count.tolist(), strict=True))


def emit(base, prefix):
    """Change only the stored opacity bytes of the early field and the checksum."""
    before = unpack(base)
    if prefix.dtype != np.uint8 or prefix.ndim != 1 or len(prefix) > len(before):
        raise ValueError("invalid prefix")
    raw = bytearray(base[:-32])
    a = np.frombuffer(raw, "u1", offset=52)[::16]
    assert len(a) == len(before) and np.all(a[:len(prefix)] >= prefix)
    a[:len(prefix)] = prefix
    b = bytes(raw)+sha256(raw).digest()
    after = unpack(b)
    assert np.array_equal(before[:, :10], after[:, :10]) and np.array_equal(before[:, 11:], after[:, 11:])
    assert np.array_equal(before[len(prefix):], after[len(prefix):])
    return b
