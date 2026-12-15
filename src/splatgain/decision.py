"""CPU reference for finite insertions, paired transitions and admission."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


NEAR, CORRECT, FAR, MISS = range(4)


def first_hit(z, alpha, q=0.5):
    """Absolute opacity threshold over the last axis. No hit means +inf."""
    z, alpha = np.broadcast_arrays(np.asarray(z, float), np.asarray(alpha, float))
    if z.ndim == 0 or not 0 < q < 1:
        raise ValueError("Expected a splat axis and q in (0,1)")
    if not (np.isfinite(z).all() and (z > 0).all()
            and np.isfinite(alpha).all() and ((0 <= alpha) & (alpha <= 1)).all()):
        raise ValueError("Invalid depth or alpha")
    if z.shape[-1] == 0:
        return np.full(z.shape[:-1], np.inf)
    order = np.argsort(z, axis=-1, kind="stable")
    opacity = 1 - np.cumprod(1 - np.take_along_axis(alpha, order, axis=-1), axis=-1)
    depth = np.take_along_axis(z, order, axis=-1)
    return np.where(opacity >= q, depth, np.inf).min(axis=-1)


def _states(pred, truth, tol):
    if np.any((pred <= 0) | np.isnan(pred)):
        raise ValueError("Use +inf for a missing prediction")
    return np.select([np.isposinf(pred), pred < truth - tol, pred > truth + tol],
                     [MISS, NEAR, FAR], default=CORRECT)


def transitions(old, new, truth, tol=0.10):
    """4x4 counts. Invalid reference samples are excluded identically."""
    old, new, truth = (np.asarray(a, float) for a in (old, new, truth))
    if old.shape != new.shape or old.shape != truth.shape or not np.isfinite(tol) or tol < 0:
        raise ValueError("Unpaired rays or invalid tolerance")
    keep = np.isfinite(truth) & (truth > 0)
    if not keep.any():
        raise ValueError("No valid reference")
    a, b = (_states(y[keep], truth[keep], tol) for y in (old, new))
    return np.bincount(4 * a + b, minlength=16).reshape(4, 4)


def gains(counts):
    counts = np.asarray(counts, float)
    if (counts.shape != (4, 4) or not np.isfinite(counts).all()
            or counts.min() < 0 or counts.sum() <= 0):
        raise ValueError("Invalid transition table")
    p = counts / counts.sum()
    both = p[CORRECT, CORRECT]
    return float(p[:, CORRECT].sum() - both), float(p[CORRECT].sum() - both)


def tail_mean(values, beta, weights=None):
    """CVaR of losses. Fractionally consume the boundary atom."""
    x = np.asarray(values, float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, float)
    if (x.ndim != 1 or not x.size or x.shape != w.shape or not 0 <= beta < 1
            or not np.isfinite(x).all() or not np.isfinite(w).all()
            or (w < 0).any() or not 0 < w.sum() < np.inf):
        raise ValueError("Invalid finite distribution")
    order = np.argsort(-x, kind="stable")
    w = w[order] / w.sum()
    previous = np.r_[0., np.cumsum(w)[:-1]]
    mass = np.clip(1 - beta - previous, 0, w)
    return float(x[order] @ mass / (1 - beta))


@dataclass(frozen=True)
class Choice:
    ids: tuple
    score: float
    gain: float
    harm: float
    tail: float
    cost: float


def feasible(costs, budget):
    """Exponential enumeration only for small offline events."""
    c = np.asarray(costs, float)
    if (c.ndim != 1 or not np.isfinite(c).all() or (c <= 0).any()
            or not np.isfinite(budget) or budget < 0 or len(c) > 16):
        raise ValueError("Need <=16 actions with positive finite cost and finite budget")
    for n in range(len(c) + 1):
        for ids in combinations(range(len(c)), n):
            total = sum((float(c[i]) for i in ids), 0.)
            if total <= budget:
                yield ids, total


def decide(costs, budget, evaluate, *, penalty=0., beta=0.9, harm_cap=1.,
           price=0., weights=None):
    """evaluate(ids) returns [scenario, (G,H)] for the entire joint action.

    The same scenarios in the same order must be used for every subset.
    The implicit empty action has zero incremental gain, harm and cost.
    """
    if (not np.isfinite([price, penalty, beta, harm_cap]).all() or min(price, penalty) < 0
            or not 0 <= harm_cap <= 1 or not 0 <= beta < 1):
        raise ValueError("Invalid risk controls")
    best = Choice((), 0., 0., 0., 0., 0.)
    n = None
    for ids, cost in feasible(costs, budget):
        if not ids:
            continue
        x = np.asarray(evaluate(ids), float)
        if (x.ndim != 2 or x.shape[1] != 2 or not len(x)
                or not np.isfinite(x).all() or (x < 0).any()
                or (x.sum(1) > 1 + 1e-10).any() or n not in (None, len(x))):
            raise ValueError("Invalid paired scenarios")
        n = len(x)
        tail = tail_mean(x[:, 1], beta, weights)
        gain, harm = map(float, np.average(x, axis=0, weights=weights))
        if harm > harm_cap:
            continue
        score = gain - harm - penalty * tail - price * cost
        if (-score, cost, ids) < (-best.score, best.cost, best.ids):
            best = Choice(ids, score, gain, harm, tail, cost)
    return best


def update_price(price, measured, target, step):
    """Projected dual step for a time target. This does not enforce deadlines."""
    if (not np.isfinite([price, measured, target, step]).all()
            or min(price, measured, target, step) < 0):
        raise ValueError("Invalid resource observation")
    return max(0., price + step * (measured - target))


def robust_step(r, old, b, pose, center, spread, radius, max_step):
    """Worst-case local benefit after eliminating unconstrained old variables."""
    r, old, b, pose, center, spread = (np.asarray(x, float) for x in
                                       (r, old, b, pose, center, spread))
    if (not all(np.isfinite(x).all() for x in
                [r, old, b, pose, center, spread, np.array([radius, max_step])])
            or min(radius, max_step) < 0 or r.ndim != 1 or r.shape != b.shape
            or old.ndim != 2 or old.shape[0] != len(r) or center.ndim != 1
            or pose.shape != (len(r), len(center)) or spread.ndim != 2
            or spread.shape[0] != len(center)):
        raise ValueError("Invalid robust step inputs")
    pb = b - old @ np.linalg.lstsq(old, b, rcond=None)[0]
    d = pb @ pb
    if d <= np.finfo(float).eps * (b @ b):
        return 0., 0.
    s = pb @ (r - pose @ center) - radius * np.linalg.norm(spread.T @ pose.T @ pb)
    h = float(np.clip(s / d, 0., max_step))
    return h, float(2 * h * s - d * h**2)
