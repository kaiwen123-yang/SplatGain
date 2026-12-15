"""Candidate and directed graph features from the mapping camera only."""
import numpy as np

N_EDGES = 12
N_CONTROLS = 4
KEEP = 36
WIDTH = 16
CHANNELS = 13
HEADS = 2


def graph(uv, z):
    """Canonical ordering by distance then unordered pixel IDs. No label access."""
    n = len(z)
    i, j = np.triu_indices(n, 1)
    diff = uv[i] - uv[j]
    d2 = (diff * diff).sum(1)
    key = uv[:, 1].astype(np.int64) * (1 << 24) + uv[:, 0].astype(np.int64)
    # Fixed closest edge budget; pilot also compares far-away controls.
    order = np.lexsort((np.maximum(key[i], key[j]), np.minimum(key[i], key[j]), d2))
    ids = order[:N_EDGES]
    far = order[max(len(ids), len(order)-N_CONTROLS):]
    edges = np.column_stack([i[ids], j[ids]])
    controls = np.column_stack([i[far], j[far]])
    dz = (z[i[ids]] - z[j[ids]]) / .10
    # Soft, widened overlap proxy sigma=3 px; clip the log prior, not the labels.
    log_o = -np.minimum(d2[ids] / 36., 8.)
    attrs = np.stack([np.exp(log_o), np.clip(abs(dz), 0, 3)/3, np.tanh(dz), log_o], axis=1)
    return edges, attrs.astype(np.float32), controls


def features(frame, action, pred):
    """pred is the original pre-write render, reused in the online policy."""
    n = len(action["extra"])
    peak = action["peak_pixels"][:n]
    h, w = frame.size
    y, x = np.unravel_index(peak, frame.size)
    uv = np.column_stack([x, y])
    z = frame.depth[y, x]
    old = pred[y, x, 4]
    if not np.isfinite(old).all():
        raise ValueError("B1 optional peaks must be covered")
    # Local support for a sensor-consistent correction in the current view.
    dy, dx = np.mgrid[-2:3, -2:3].reshape(2, -1)
    yy, xx = y[:, None]+dy, x[:, None]+dx
    inside = (yy >= 0) & (xx >= 0) & (yy < h) & (xx < w)
    yy, xx = yy.clip(0, h-1), xx.clip(0, w-1)
    obs, before = frame.depth[yy, xx], pred[yy, xx, 4]
    valid = inside & (obs >= .12) & (obs <= 8.)
    supported = valid & (np.abs(obs-z[:, None]) <= .10)
    recover = supported & (before > obs+.10)
    damage = valid & (np.abs(before-obs) <= .10) & (z[:, None] < obs-.10)
    opportunity = (recover.sum(1) - damage.sum(1))/25.
    err = action["peak_scores"][:n]
    delta = (old-z)/.10
    f = np.column_stack([
        np.sqrt(err), np.log1p(z), np.tanh(delta), old > z+.10, old < z-.10,
        pred[y, x, 3], valid.mean(1), supported.mean(1), recover.mean(1), damage.mean(1),
        np.minimum(abs(delta), 4.)*.25, x/max(w-1, 1), y/max(h-1, 1)])
    edges, attrs, controls = graph(uv, z)
    return f.astype(np.float32), edges, attrs, controls, opportunity
