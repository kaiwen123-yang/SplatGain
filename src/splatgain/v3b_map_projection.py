"""Differentiable bounded covariance projection with unmodified pinhole centres."""
from time import perf_counter
import numpy as np

from .tiled import NAMES, Tiled, project


def project_bounded(field, K, T_wc, size, blur_var=.09):
    """Return the native screen representation and a piecewise VJP context."""
    screen, ids, raw = project(field, K, T_wc, blur_var=blur_var)
    p, J0, _, axes, keep, R, n = raw
    h, w = size
    k = np.asarray(K)
    f = k.diagonal()[:2]
    c = k[:2, 2]+.5
    extent = np.array([w, h])
    lo, hi = -(c+.15*extent)/f, (1.15*extent-c)/f
    ratio = p[:, :2]/p[:, 2:]
    active = (ratio >= lo) & (ratio <= hi)
    J = J0.copy()
    J[:, :, 2] = -(f/p[:, 2:])*np.clip(ratio, lo, hi)
    L = J @ axes
    cov = L @ L.swapaxes(1, 2)+blur_var*np.eye(2)
    screen[:, 3:6] = cov[:, [0, 0, 1], [0, 1, 1]]
    return screen, ids, (p, J0, J, L, active, axes, keep, R, n)


def bounded_pullback(context, grad):
    """Pull a dL/dscreen vector through both the true mean and clipped axes.

    A clamped column stops lateral derivatives but keeps its inverse-z
    derivative. The mean is always differentiated at the true camera point.
    At an exact clipping boundary use the in-range one-sided derivative.
    """
    p, J0, J, L, active, axes, keep, R, n = context
    dS = grad[:, [3, 4, 4, 5]].reshape(-1, 2, 2).copy()
    dS[:, 0, 1] *= .5
    dS[:, 1, 0] *= .5
    dL = 2*dS @ L
    dJ = dL @ axes.swapaxes(1, 2)
    dA = J.swapaxes(1, 2) @ dL
    dp = (J0.swapaxes(1, 2) @ grad[:, :2, None])[..., 0]
    z = p[:, 2]
    diag = J[:, [0, 1], [0, 1]]
    dp[:, :2] -= active*dJ[:, :, 2]*diag/z[:, None]
    inv = (diag*dJ[:, [0, 1], [0, 1]]).sum(1)
    cross = ((1.+active)*dJ[:, :, 2]*J[:, :, 2]).sum(1)
    dp[:, 2] += grad[:, 2]-(inv+cross)/z
    torque = np.cross(axes.swapaxes(1, 2), dA.swapaxes(1, 2)).sum(1)
    out = dict(pose=np.r_[dp.sum(0), (np.cross(p, dp)+torque).sum(0)])
    for key, x in dict(center=dp @ R, rotation=torque @ R, log_scale=(axes*dA).sum(1),
                       opacity_logit=grad[:, 6], rgb=grad[:, 7:]).items():
        out[key] = np.zeros((n, *x.shape[1:]))
        out[key][keep] = x
    return out


class BoundedTiled(Tiled):
    """Same rasterizer and channels as Tiled, including hard depth for scoring."""

    def __call__(self, field, K, T_wc, size, upstream=None):
        start = perf_counter()
        h, w = map(int, size)
        if min(w, h) <= 0 or h*w > 16_000_000:
            raise ValueError("invalid image size")
        data, ids, ctx = project_bounded(field, K, T_wc, size, self.blur_var)
        projection_ms = (perf_counter()-start)*1000
        g = None
        if upstream is not None:
            upstream = np.ascontiguousarray(upstream, float)
            if upstream.shape != (h, w, 5) or not np.isfinite(upstream).all():
                raise ValueError("expected finite H x W x 5 upstream")
            g = np.zeros_like(data)
        output = np.empty((h, w, 6))
        stats = np.zeros(len(NAMES))
        arrays = (data, ids, output, upstream, g, stats)
        status = self.fn(w, h, len(data), *(x.ctypes.data if x is not None else None for x in arrays),
                         int(self.device == "cuda"))
        if status:
            raise RuntimeError(f"bounded rasterizer status {status}")
        begin = perf_counter()
        grad = None if g is None else bounded_pullback(ctx, g)
        end = perf_counter()
        report = dict(zip(NAMES, stats.tolist()), projection_ms=projection_ms,
                      post_ms=(end-begin)*1000, total_ms=(end-start)*1000, front=len(data))
        return output, grad, report


def ray(screen, ids, pixel, depth_limit=np.inf):
    """Actual ordered contributors, including very weak or fully absorbed terms."""
    x, y = pixel
    j = np.flatnonzero(screen[:, 2] <= depth_limit)
    p = screen[j]
    du, dv = x-p[:, 0], y-p[:, 1]
    a, b, c = p[:, 3:6].T
    det = a*c-b*b
    q = du*((c/det)*du-(b/det)*dv)+dv*((a/det)*dv-(b/det)*du)
    k = np.flatnonzero(q <= 64.)
    k = k[np.lexsort((ids[j[k]], p[k, 2]))]
    alpha = p[k, 6]*np.exp(-.5*q[k])
    through = np.r_[1., np.cumprod(1.-alpha)]
    return dict(id=ids[j[k]], uvz=p[k, :3], cov=p[k, 3:6], opacity=p[k, 6],
                distance2=q[k], alpha=alpha, before=through[:-1], after=through[1:],
                weight=alpha*through[:-1])
