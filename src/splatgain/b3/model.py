"""Two probability heads on the same interaction backbone as B2."""
import numpy as np
from ..b2.network import init, forward
from .contribution import SCALE


def initialize(seed):
    p = init(seed)
    # Keep B2 initialization identical outside the two scalar readouts.
    p["unary"] = np.column_stack([p["unary"], np.random.default_rng(seed+1).normal(
        size=(len(p["unary"]), 1)) * .25]).astype(np.float32)
    p["unary_b"] = np.zeros(2, np.float32)
    return p


def predict(f, edges, attrs, params, risk, xp=np):
    logits, pair = forward(f, edges, attrs, params, "interaction", xp, dual=True)
    a, b = logits[..., 0] - 9., logits[..., 1]
    if xp is np:
        def sigmoid(x):
            return 1. / (1. + np.exp(-np.clip(x, -80., 80.)))
    else:
        sigmoid = xp.sigmoid
    e, positive = sigmoid(a), sigmoid(b)
    m = SCALE * (1.5 if risk else 1.) * e * (2.*positive - 1.)
    return m, pair, a, b


def objective(a, b, pairs, pos, neg, target_pairs):
    """Training-only Torch dependency. No division by an observed zero mass."""
    from torch.nn.functional import binary_cross_entropy_with_logits, softplus
    exposure = binary_cross_entropy_with_logits(a, pos+neg)
    sign = (pos*softplus(-b) + neg*softplus(b)).mean()
    return 1e4*(exposure+sign) + .05*(pairs-target_pairs).square().mean()


def select(m, edges, pair, pixel_ids, *, protect=24, keep=36):
    """Physical ID resolves equal costs identically with or without pair corrections."""
    m = np.asarray(m)
    n = len(m)
    if (m.ndim != 1 or len(pixel_ids) != n or not np.isfinite(m).all()
            or not 0 <= protect <= keep or not np.issubdtype(m.dtype, np.floating)):
        raise ValueError("bad scores or budget")
    if n <= keep:
        return np.arange(n)
    cost = m.copy()
    cost[:protect] = np.inf
    order = np.argsort(pixel_ids, kind="stable")
    if pair is not None:
        if len(pair) != len(edges) or not np.isfinite(pair).all():
            raise ValueError("bad pair scores")
        correction = np.zeros((n,n), dtype=cost.dtype)
        i, j = edges.T
        correction[i, j] = correction[j, i] = pair
    included = np.ones(n, bool)
    for _ in range(n-keep):
        idx = order[np.argmin(cost[order])]
        if pair is not None:
            cost -= correction[idx]
        cost[idx] = np.inf
        included[idx] = False
    return np.flatnonzero(included)
