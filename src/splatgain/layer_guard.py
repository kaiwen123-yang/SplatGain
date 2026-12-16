"""Rank proposed tangent expansions using RGB-D samples from a frozen prefix."""
import numpy as np

from .tiled import project


# A 1.25x isotropic expansion has maximum delta-alpha on this Mahalanobis ring.
# The actual anisotropic 3D tangents and pixel variance need not scale isotropically.
RADIUS = np.sqrt(2 * np.log(1.25 ** 2) / (1 - 1.25 ** -2))
ANGLES = np.arange(16) * (2 * np.pi / 16)
RING = RADIUS * np.stack((np.cos(ANGLES), np.sin(ANGLES)))
FIELDS = ("ids", "center", "log_scale", "orientation", "opacity_logit", "rgb")
RULES = ("random", "current", "history", "color", "valid", "joint")
DERIVATIVES = ("grad_now", "grad_all")
DIAGNOSTICS = ("mass", "missing", "color_valid", "color_unit")
LOCAL = ("tile_random", "tile_joint", "tile_valid")


def layers(depth, z, color_error, inside):
    """Split the annulus into nearer, compatible, farther and missing measurements."""
    if (depth.ndim != 2 or z.shape != (len(depth), 1) or inside.shape != depth.shape or
            inside.dtype != np.bool_ or color_error.shape != depth.shape or
            not np.isfinite(z).all() or np.any(z <= 0) or not np.isfinite(color_error).all() or
            np.any((color_error < 0) | (color_error > 1))):
        raise ValueError("invalid layer evidence")
    measured = inside & (depth >= .12) & (depth <= 8)
    far = measured & (depth > z + .10)
    near = measured & (depth < z - .10)
    same = measured & ~far & ~near
    missing = inside & ~measured
    residual = np.minimum(color_error / .25, 1.)
    # An observed surface nearer than this point may occlude it. Never treat
    # its color as direct evidence against this point or a zero as a surface.
    visible_color = residual * (inside & ~near)
    damage = far.astype(float) + residual * same
    return dict(far=far, near=near, same=same, missing=missing, color=visible_color,
                valid=damage, joint=damage + residual * missing, mass=inside,
                color_valid=visible_color * measured, color_unit=visible_color * measured)


def _evidence(field, view):
    original, ids, _ = project(field, view.K, view.pose)
    widened = field["log_scale"].astype(float).copy()
    widened[:, :2] += np.log(1.25)
    target, ids2, _ = project(dict(field, log_scale=widened), view.K, view.pose)
    if not np.array_equal(ids, ids2):
        raise ValueError("projection changed point identity")
    use = np.flatnonzero(((field["center"] - view.pose[:3, 3]) @ view.pose[:3, 2]) > .05)
    if not np.array_equal(ids, field["ids"][use]):
        raise ValueError("projection order drift")
    S = original[:, [3, 4, 4, 5]].reshape(-1, 2, 2)
    grown = target[:, [3, 4, 4, 5]].reshape(-1, 2, 2)
    mass = original[:, 6] * np.maximum(0., np.sqrt(np.linalg.det(grown)) - np.sqrt(np.linalg.det(S)))
    uv = original[:, :2, None] + np.linalg.cholesky(S) @ RING
    x, y = np.moveaxis(np.rint(uv).astype(np.int64), 1, 0)
    h, w = view.depth.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    error = np.abs(view.rgb[y, x] - original[:, None, 7:10]).mean(axis=2)
    evidence = layers(view.depth[y, x], original[:, 2:3], error, inside)
    result = {}
    for k, values in evidence.items():
        result[k] = np.zeros(len(field["ids"]))
        scale = 1. if k == "color_unit" else mass
        result[k][use] = scale * values.mean(axis=1)
    return result


def evidence(field, ids, window, decision_time):
    """Only candidate IDs and the last three actual input views. No reference channel."""
    if (len(window) != 3 or not window[0].time < window[1].time < window[2].time == decision_time or
            any(getattr(v, "mask", None) is not None for v in window)):
        raise ValueError("expected a causal triple of mapping frames")
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or
            np.any(ids < 0) or np.any(ids >= len(field["ids"])) or len(np.unique(ids)) != len(ids)
            or not np.array_equal(field["ids"][ids], ids)):
        raise ValueError("immutable candidate IDs required")
    local = {k: field[k][ids] for k in FIELDS}
    frames = [_evidence(local, v) for v in window]
    features = {k: np.mean([row[k] for row in frames], axis=0) for k in frames[0]}
    features.update(current=frames[-1]["far"], history=features["far"])
    return features


def color_derivative(field, view, backend):
    """d RGB SSE / d log tangent-scale times the proposed step. No depth gradients."""
    img = backend(field, view.K, view.pose, view.size)[0]
    upstream = np.zeros((*view.size, 5), dtype=float)
    upstream[..., :3] = 2 * (img[..., :3] - view.rgb)
    _, gradient, _ = backend(field, view.K, view.pose, view.size, upstream=upstream)
    return np.log(1.25) * gradient["log_scale"][:, :2].sum(axis=1)


def vetoes(code, features, seed, batch, *, group=RULES):
    """Exactly ceil(n/4) of the SAME expansion IDs, ties broken by a shared permutation."""
    if code.ndim != 1 or not np.issubdtype(code.dtype, np.integer) or np.any((code < 0) | (code > 6)):
        raise ValueError("one legal action per ID")
    ids = np.flatnonzero(code == 6)
    count = (len(ids) + 3) // 4
    rng = np.random.default_rng(np.random.SeedSequence([seed, batch, 804]))
    tie = rng.permutation(len(ids))
    if group not in (RULES, DERIVATIVES, DIAGNOSTICS):
        raise ValueError("unknown comparison group")
    result = {}
    for method in group:
        if method == "random":
            result[method] = np.sort(ids[tie[:count]])
            continue
        x = features[method]
        if x.shape != ids.shape or not np.isfinite(x).all() or (group != DERIVATIVES and np.any(x < 0)):
            raise ValueError("wrong evidence for expansion set")
        order = tie[np.argsort(-x[tie], kind="stable")]
        result[method] = np.sort(ids[order[:count]])
    return result


def tile_vetoes(code, groups, features, seed, batch):
    """Same overall budget, allocated to birth tiles by largest remainder."""
    ids = np.flatnonzero(code == 6)
    if (groups.shape != code.shape or not np.issubdtype(groups.dtype, np.integer)
            or np.any(groups[ids] < 0) or np.any(groups[ids] >= 48)):
        raise ValueError("every expansion requires one birth tile")
    labels = groups[ids]
    counts = np.bincount(labels, minlength=48)
    quotas = counts // 4
    extras = (len(ids) + 3) // 4 - quotas.sum()
    rng = np.random.default_rng(np.random.SeedSequence([seed, batch, 804]))
    tie = rng.permutation(len(ids))
    order = np.lexsort((rng.random(48), -(counts % 4)))
    quotas[order[:extras]] += 1
    result = {}
    for method in LOCAL:
        score = method.removeprefix("tile_")
        ranked = tie if score == "random" else tie[np.argsort(-features[score][tie], kind="stable")]
        blocked = np.zeros(len(ids), bool)
        for tile in np.flatnonzero(quotas):
            local = ranked[labels[ranked] == tile]
            blocked[local[:quotas[tile]]] = True
        result[method] = ids[blocked]
    return result
