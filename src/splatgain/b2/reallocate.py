"""Exploratory extension: one stable maximum per tile, then allocate spare slots."""
import numpy as np
from ..real.mapping import lift


def tiled_proposal(state, frame, cfg, render):
    pred, _ = render(state.points, frame.K, frame.pose, frame.size)
    z = frame.depth
    h, w = z.shape
    valid = (z >= cfg.min_z) & (z <= cfg.max_z)
    hit = np.isfinite(pred[..., 4])
    st = cfg.base_stride
    y, x = np.nonzero(valid[::st, ::st] & ~hit[::st, ::st])
    base = (w*y + x)*st
    # Maintain exactly the three-channel operation order of np.mean.
    error = np.mean((pred[..., :3] - frame.rgb)**2, axis=2)
    error[~(valid & hit)] = -1
    k = cfg.tile
    if h % k or w % k:
        error = np.pad(error, ((0, -h % k), (0, -w % k)), constant_values=-1)
    ny, nx = error.shape[0]//k, error.shape[1]//k
    tile = error.reshape(ny, k, nx, k).transpose(0, 2, 1, 3).reshape(ny*nx, k*k)
    offset = tile.argmax(1)
    ids = np.arange(len(offset))
    scores = tile[ids, offset]
    active = scores >= 0
    peaks = (ids//nx*k + offset//k)*w + ids%nx*k + offset%k
    peaks, scores = peaks[active], scores[active]
    order = np.lexsort((peaks, -scores))
    peaks = peaks[order]
    return dict(base=lift(frame, base, cfg.sigma_px, .78),
                extra=lift(frame, peaks[:cfg.quota], cfg.extra_sigma_px, .55),
                base_pixels=base, peak_pixels=peaks, peak_scores=scores[order]), pred


def refill(frame, action, prediction, slots):
    """Indices in the full B1 peak list, excluding all primary candidates."""
    n = len(action["extra"])
    idx = np.arange(n, len(action["peak_pixels"]))
    if slots <= 0 or len(idx) == 0:
        return idx[:0]
    y, x = np.unravel_index(action["peak_pixels"][idx], frame.size)
    depth, before = frame.depth, prediction[..., 4]
    use = before[y, x] > depth[y, x]+.10
    idx, y, x = idx[use], y[use], x[use]
    if not len(idx):
        return idx
    h, w = frame.size
    dy, dx = np.mgrid[-2:3, -2:3].reshape(2, -1)
    yy, xx = y[:, None]+dy, x[:, None]+dx
    inside = (yy >= 0) & (xx >= 0) & (yy < h) & (xx < w)
    yy, xx = yy.clip(0, h-1), xx.clip(0, w-1)
    z = depth[y, x, None]
    obs, old = depth[yy, xx], before[yy, xx]
    valid = inside & (obs >= .12) & (obs <= 8.)
    r = (valid & (abs(obs-z) <= .1) & (old > obs+.1)).sum(1)
    harm = (valid & (abs(obs-old) <= .1) & (obs > z+.1)).sum(1)
    score = r-harm
    qualified = (r >= 5) & (score > 0)
    return idx[qualified][np.argsort(-score[qualified], kind="stable")[:slots]]
