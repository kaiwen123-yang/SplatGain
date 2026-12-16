"""History-based review after speculative edits and before publication."""
from copy import copy
import numpy as np
import torch
from .anisotropic import Gaussians


def index(x):
    a = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError("one-dimensional integer indices required")
    return a.astype(np.int64, copy=False)


def evidence(field, rows, views):
    xyz = field.center.numpy()[rows].astype(float)
    colour = field.rgb.numpy()[rows].astype(float)
    supported, free, seen, cost = np.zeros((4, len(rows)))
    for f in views:
        h, w = f.size
        if min(h, w) < 3:
            raise ValueError("at least 3x3 depth needed")
        q = (xyz-f.pose[:3, 3]) @ f.pose[:3, :3]
        z = q[:, 2]
        uv = (q[:, :2]/np.maximum(z[:, None], .05))*np.diag(f.K)[:2]+f.K[:2, 2]
        x, y = np.rint(uv).astype(np.int64).T
        inside = (z > .05) & (x > 0) & (x < w-1) & (y > 0) & (y < h-1)
        x, y = x.clip(1, w-2), y.clip(1, h-2)
        d = f.depth[y, x].astype(float)
        valid = inside & np.isfinite(d) & (d >= .12) & (d <= 8.)
        thickness = .02+.004*d*d
        dz = z-d
        # A closer return may be occlusion. Free-space evidence requires
        # nine reliable depths behind the speculative foreground.
        low, high = d.copy(), d.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                depth = f.depth[y+dy, x+dx]
                np.minimum(low, depth, out=low)
                np.maximum(high, depth, out=high)
        visible = valid & (dz <= thickness)
        error = np.minimum(abs(dz), .15)+.035*abs(colour-f.rgb[y, x]).mean(axis=1)
        supported += valid & (abs(dz) < thickness)
        free += valid & (high <= 8.) & (z+.06+thickness < low)
        seen += visible
        cost += np.where(visible, error, 0.)
    return supported, free, cost/np.maximum(seen, 1)


def check(base, edit, first, child, rows, views, required):
    old = evidence(base, rows, views)
    passed = (first[rows] < 0) & (old[0] == 0) & (old[1] >= required)
    supported = passed.copy()
    for is_child, source in enumerate((first, child)):
        sel = source[rows] >= 0
        if not sel.any():
            continue
        ids = rows[sel]
        dst = source[ids]
        new = evidence(edit, dst, views)
        previous = [x[sel] for x in old]
        valid = (new[0] >= required) & (previous[0] >= required)
        good = (valid & (new[0] >= previous[0]) & (new[1] <= previous[1]) &
                (new[2] <= previous[2]+1.e-6))
        delta = edit.opacity_logit.numpy()[dst]-base.opacity_logit.numpy()[ids]
        scale = edit.log_scale.numpy()[dst]-base.log_scale.numpy()[ids]
        width = np.exp(base.log_scale.numpy()[ids, :2].max(1))
        shift = np.linalg.norm(edit.center.numpy()[dst]-base.center.numpy()[ids], axis=1)
        good &= (shift <= np.maximum(.005, width)) & (scale.max(1) <= .15)
        good &= (child[ids] >= 0) | ((delta >= -.6) & (scale.min(1) >= -.35))
        if not is_child:
            passed[sel], supported[sel] = good, valid
        else:
            passed[sel] &= good
            supported[sel] &= valid
    return passed, supported


FIELDS = ("center", "orientation", "opacity_logit", "log_scale", "rgb")


@torch.no_grad()
def review(trial, edited, gather, history, *, touched=None, min_support=2):
    """Return a selectively reverted SeedMap, output-to-trial gather and stats.

    History consists of ordered sensor Frames excluded from fitting this edit.
    A split must have one parent row followed by its child, as in write_ready.
    Only touched rows are eligible. Version and expiry checks belong to callers.
    A no-op returns trial by reference. Treat published maps as immutable.
    """
    n, m = len(trial.counts), len(edited.counts)
    views = list(history)
    if (type(min_support) is not int or min_support < 1 or
            any(b.time <= a.time for a, b in zip(views, views[1:])) or
            any(not np.isfinite(f.time) or f.mask is not None for f in views)):
        raise ValueError("expected ordered sensor witnesses without masks")
    parents = np.arange(n) if gather is None else index(gather)
    if len(parents) != m or np.any(parents < 0) or np.any(parents >= n):
        raise ValueError("invalid row gather")
    if trial.frames != edited.frames or trial.last_time != edited.last_time:
        raise ValueError("different integration horizons")
    rows = np.arange(n) if touched is None else np.unique(index(touched))
    if np.any(rows < 0) or np.any(rows >= n):
        raise ValueError("invalid touched rows")
    first, child = np.arange(n), np.full(n, -1, np.int64)
    if m != n or not np.array_equal(parents, first):
        multiplicity = np.bincount(parents, minlength=n)
        if np.any(multiplicity > 2):
            raise ValueError("expected at most one child per parent")
        first.fill(m)
        np.minimum.at(first, parents, np.arange(m))
        first[first == m] = -1
        np.maximum.at(child, parents, np.arange(m))
        child[child == first] = -1
    dropped, split = first[rows] < 0, child[rows] >= 0
    changed = dropped | split
    kept = ~dropped
    for key in FIELDS:
        old = getattr(trial.field, key).numpy()[rows[kept]]
        source = getattr(edited.field, key).numpy()
        new = source[first[rows[kept]]]
        if not np.isfinite(new).all() or not np.isfinite(source[child[rows[split]]]).all():
            raise ValueError("nonfinite edit")
        changed[kept] |= np.any(old != new, axis=tuple(range(1, old.ndim)))
    rows = rows[changed]
    accepted = np.zeros(len(rows), bool)
    supported = accepted.copy()
    if len(views) >= min_support:
        for k in range(0, len(rows), 32768):
            part = slice(k, k+32768)
            accepted[part], supported[part] = check(
                trial.field, edited.field, first, child, rows[part], views, min_support)
    ids = rows[accepted]
    stats = dict(reviewed=len(rows), accepted=len(ids), reverted=len(rows)-len(ids),
                 unsupported=int((~supported).sum()), witnesses=len(views),
                 approved_drop=int((first[ids] < 0).sum()), approved_split=int((child[ids] >= 0).sum()))
    if not len(ids):
        return trial, torch.arange(n), stats
    keep = np.ones(n, bool)
    keep[ids[first[ids] < 0]] = False
    extra = ids[child[ids] >= 0]
    origin = np.r_[np.flatnonzero(keep), extra]
    if not len(origin):
        raise ValueError("empty map edit")
    dest = np.full(n, -1, np.int64)
    dest[keep] = np.arange(keep.sum())
    replace = ids[first[ids] >= 0]
    fields = {}
    for key in FIELDS:
        values = getattr(trial.field, key).numpy()[origin].copy()
        proposal = getattr(edited.field, key).numpy()
        values[dest[replace]] = proposal[first[replace]]
        values[keep.sum():] = proposal[child[extra]]
        fields[key] = torch.from_numpy(values)
    result = copy(trial)
    result.counts = trial.counts[origin].copy()
    result.field = Gaussians(torch.arange(len(origin)), **fields)
    return result, torch.from_numpy(origin), stats


def confirm_pending(original, proposed, choices, history, cutoff):
    """Apply the same support predicate to delayed changes, before admitting them.

    These sparse rows are expressed in the same anchor epoch as the prediction.
    Undo remains an atomic reversion of its previously committed family.
    """
    from .v3_learn import split
    views = list(history)
    if (any(x.mask is not None or not np.isfinite(x.time) or x.time>=cutoff for x in views)
            or any(b.time<=a.time for a,b in zip(views,views[1:]))):
        raise ValueError('expected independent historical witnesses')
    labels=index(choices)
    n=len(labels)
    if original.shape!=(n,19) or proposed.shape!=(n,19) or not np.isin(labels,[1,2,3]).all():
        raise ValueError('invalid pending choices')
    if not n or len(views)<2:
        return torch.zeros(n,dtype=torch.bool)
    def field(p):
        return Gaussians(torch.arange(len(p)),p[:,:3],p[:,3:12].reshape(-1,3,3),
                         p[:,12:15],p[:,15],p[:,16:])
    rows=np.arange(n)
    first=np.where(labels==2,-1,rows)
    child=np.full(n,-1,np.int64)
    divide=labels==3
    child[divide]=n+np.arange(divide.sum())
    a,b=split(proposed[divide])
    q=proposed.clone()
    q[divide]=a
    passed,_=check(field(original),field(torch.cat((q,b))),first,child,rows,views,2)
    return torch.from_numpy(passed)
