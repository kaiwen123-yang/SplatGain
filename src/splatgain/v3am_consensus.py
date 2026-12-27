"""Calibrated CUDA surface refit. Keep the frozen geometry bitwise intact for color controls."""
import ctypes as C
from hashlib import sha256
from pathlib import Path
import numpy as np

from .v3x_compact import normals, unpack


def consensus_oracle(weights, selected, penalty, c, target, background=.05):
    """Independent scalar quadratic for unit testing, with a separate eliminated ray mean."""
    v, w = np.asarray(selected, float), np.asarray(weights, float)
    if (v.shape != w.shape or w.ndim != 2 or (v<0.).any() or (v>w).any() or
            (w.sum(1) > 1.+1.e-12).any() or (penalty<0.).any()):
        raise ValueError("visibility weights must satisfy 0 <= v <= w, sum(w) <= 1")
    d = penalty/np.maximum(v.sum(1), 1.e-100)
    q = np.diag(penalty@v)-v.T@(d[:, None]*v)
    H = w.T@w + q
    D = np.sum(w+np.maximum(0., penalty-1.)[:, None]*v, axis=0)
    obs = target-background*(1.-w.sum(1))
    cost = .5*np.sum((w@c-obs)**2)+.5*(c@q@c)
    return cost, H@c-w.T@obs, H, D


def color_bytes(original, colors):
    g = unpack(original)
    assert colors.shape == (len(g), 3)
    if not np.isfinite(colors).all() or (colors < 0.).any() or (colors > 1.).any():
        raise ValueError("invalid colors")
    blob = bytearray(original[:-32])
    rows = np.frombuffer(blob, "u1", offset=40).reshape(len(g), 16)
    rows[:, 13:] = np.rint(colors*255.).astype("u1")
    result = bytes(blob)+sha256(blob).digest()
    assert len(result) == len(original) and np.array_equal(g[:, :11], unpack(result)[:, :11])
    return result


def fit(lib_path, g, T, K, rgb, depth, *, optical=(0,1,12,1,1,1,3), tint=0, consensus=(0,0,0), ordered=None):
    n, m = len(g), len(T)
    actions = np.array((*optical, tint, *consensus), dtype="f")
    if (g.shape != (n,14) or T.shape != (m,4,4) or K.shape != (3,3) or
            rgb.shape != (m,120,160,3) or depth.shape != (m,120,160) or
            rgb.dtype != np.uint8 or depth.dtype != np.uint16 or actions.shape != (11,)):
        raise ValueError("layout error")
    if (not all(np.isfinite(v).all() for v in (g,T,K,actions)) or
            not np.allclose(np.linalg.norm(g[:,3:7],axis=1), 1., atol=1.e-5) or
            not np.allclose(g[:,7], g[:,8]) or not np.allclose(.2*g[:,7], g[:,9], rtol=.0015, atol=2.e-7) or
            not np.allclose(T[:,3,:], [0.,0.,0.,1.]) or not np.allclose(np.linalg.det(T[:,:3,:3]),1.,atol=1.e-5) or
            not np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3], np.eye(3), atol=1.e-5)
            or min(K[0,0], K[1,1]) <= 0. or (g[:,7:10] <= 0.).any()
            or (g[:,10:] < 0.).any() or (g[:,10:] > 1.).any()):
        raise ValueError("invalid surface or camera")
    if (not all(actions[k].is_integer() for k in (0,6,7,8,9))
            or (actions < 0.).any() or (actions > 500.).any() or actions[3] == 0.):
        raise ValueError("bad numerical settings")
    a = np.ascontiguousarray(np.c_[g[:,:3], normals(g), g[:,7], g[:,10:]], dtype="<f4")
    poses = np.ascontiguousarray(np.c_[T[:,:3,:3].reshape(m, 9), T[:,:3,3]], dtype="<f4")
    k = np.array([K[0,0], K[1,1], K[0,2], K[1,2]], dtype="<f4")
    color = np.ascontiguousarray(rgb)
    z = np.ascontiguousarray(depth, dtype="<u2")
    error = C.create_string_buffer(1024)
    library = C.CDLL(str(Path(lib_path).resolve(strict=True)))
    if ordered is None:
        fn = library.surface_refit
    else:
        option = np.asarray(ordered, dtype="<f4")
        if (option.shape != (11,) or not np.isfinite(option).all() or np.any(option < 0.)
                or np.any(option > 500.) or not all(v.is_integer() for v in option[:3])
                or option[2] not in (0., 1.)):
            raise ValueError("invalid ordered surface settings")
        actions = np.concatenate([actions, option])
        fn = library.surface_refit_ordered
    fn.argtypes = [C.c_void_p]*5+[C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_size_t]
    fn.restype = C.c_int
    status = fn(a.ctypes.data, poses.ctypes.data, k.ctypes.data, color.ctypes.data, z.ctypes.data,
                n,m,actions.ctypes.data,error,len(error))
    if status:
        raise RuntimeError(error.value.decode())
    result = g.copy()
    if optical[0] or optical[4] != 1. or ordered is not None:
        result[:,7:10] = a[:,6:7]*np.array([[1.,1.,.2]], dtype="f")
        result[:,10] = np.where(g[:,10] == 0., 0., a[:,7])
    else:
        assert np.array_equal(a[:,6], g[:,7]) and np.array_equal(a[:,7], g[:,10])
    result[:,11:] = a[:,8:]
    assert np.isfinite(result).all()
    return result
