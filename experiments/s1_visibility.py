"""Synthetic S1 ray operator. Fixed visibility order, float64, no model or images.

The last channel is a depth moment (sum w_i z_i, background z=0). It is
neither a conditional mean depth nor the B1 opacity-threshold surface.
Gradients are with respect to effective per-ray alpha at fixed samples,
not through depth sorting, rasterization, alpha clipping or pose changes.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def composite(alpha, samples, background):
    """Ordered near-to-far samples. Return output, weights including bg, dY/dalpha.

    Two linear scans after sorting, with no division by 1-alpha. The backward
    scan holds the color/depth one would see just behind the current sample.
    """
    a = np.asarray(alpha, dtype=np.float64)
    v = np.asarray(samples, dtype=np.float64)
    bg = np.asarray(background, dtype=np.float64)
    if (a.ndim != 1 or bg.ndim != 1 or v.shape != (a.size, bg.size)
            or not np.isfinite(a).all() or np.any((a < 0) | (a > 1))
            or not np.isfinite(v).all() or not np.isfinite(bg).all()):
        raise ValueError("Invalid opacity or sample array")
    trans = np.cumprod(np.r_[1., 1. - a])
    weights = np.r_[trans[:-1]*a, trans[-1]]
    behind = bg
    jac = np.empty_like(v)
    for i in range(a.size - 1, -1, -1):
        jac[i] = trans[i]*(v[i] - behind)
        behind = a[i]*v[i] + (1. - a[i])*behind
    return behind, weights, jac


def log_weight_softmax(weights, values):
    """Masked log weights as logits. An all-masked row has no softmax output."""
    weights, values = np.asarray(weights, dtype=float), np.asarray(values, dtype=float)
    if (weights.ndim != 1 or values.ndim != 2 or len(values) != len(weights)
            or not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError("Invalid attention inputs")
    keep = weights > 0
    if not keep.any():
        raise ValueError("All attention entries masked")
    logits = np.log(weights[keep])
    exp = np.exp(logits - logits.max())
    return np.sum((exp/exp.sum())[:, None]*values[keep], axis=0)


def reference(alpha, samples, background):
    """Independent front-to-back sum for the finite difference check."""
    background = np.asarray(background, dtype=np.float64)
    samples = np.asarray(samples, dtype=np.float64)
    y = np.zeros_like(background)
    t = 1.
    for a, v in zip(alpha, samples, strict=True):
        y += (a*t)*v
        t *= 1. - a
    return y + t*background


def finite_difference(alpha, samples, background, target, step):
    """Central differences of half squared loss for strictly interior alphas."""
    alpha = np.asarray(alpha, dtype=np.float64)
    if (not np.isfinite(step) or step <= 0 or not np.isfinite(alpha).all()
            or np.any((alpha < step) | (alpha > 1.-step))):
        raise ValueError("Finite difference would leave the alpha domain")

    def loss(x):
        err = reference(x, samples, background) - target
        return .5*np.sum(err**2)

    out = np.empty_like(alpha, dtype=np.float64)
    for i in range(len(alpha)):
        delta = np.zeros(len(alpha))
        delta[i] = step
        out[i] = (loss(alpha + delta) - loss(alpha - delta))/(2*step)
    return out


def run():
    seed, nrays, step, threshold = 2207, 512, 1.e-5, 1.e-8
    rng = np.random.default_rng(seed)
    errors = {k: [] for k in ("log_alpha_no_bg", "log_visible_no_bg",
                              "log_visible_with_bg", "reverse_depth")}
    exact, positive, numeric = [], [], []
    for j in range(nrays):
        n = 1 + j % 8
        a = rng.uniform(.03, .85, n)
        v = rng.random((n, 4))
        v[:, 3] = np.sort(v[:, 3])
        bg = np.r_[rng.random(3), 0.]
        target = reference(rng.uniform(.03, .85, n), v, bg)
        y, w, jac = composite(a, v, bg)
        ref = reference(a, v, bg)
        np.testing.assert_allclose(y, ref, atol=2.e-15, rtol=0.)
        errors["log_alpha_no_bg"].append(log_weight_softmax(a, v) - ref)
        errors["log_visible_no_bg"].append(log_weight_softmax(w[:-1], v) - ref)
        errors["log_visible_with_bg"].append(log_weight_softmax(w, np.vstack([v, bg])) - ref)
        errors["reverse_depth"].append(composite(a[::-1], v[::-1], bg)[0] - ref)
        exact.extend(np.sum(jac*(y-target), axis=1))
        # Positive allocation w_i*dL/dY is correct for value gradients. Here we
        # test the naive use of its projection onto v_i as an opacity gradient.
        positive.extend(w[:-1]*np.sum(v*(y-target), axis=1))
        numeric.extend(finite_difference(a, v, bg, target, step))

    fd = np.asarray(numeric)
    active = np.abs(fd) > threshold
    gradients = {}
    for name, est in (("signed_suffix", exact), ("value_allocation_proxy", positive)):
        err = np.abs(est-fd)
        gradients[name] = dict(max_abs=float(err.max()), mae=float(err.mean()),
                               wrong_sign=int(np.sum(np.sign(est)[active] != np.sign(fd[active]))))
    forward = {}
    for name, vals in errors.items():
        err = np.abs(vals)
        forward[name] = dict(rgb_mae=float(err[:, :3].mean()),
                             depth_moment_mae=float(err[:, 3].mean()), max_abs=float(err.max()))
    return dict(scope="synthetic fixed-order alpha compositing with RGB and depth moment",
                seed=seed, rays=nrays, samples_per_ray="1..8 cyclic",
                opacity_range=[.03, .85], channels="unit RGB, unit z, background z=0",
                target="same samples and background, independent opacities",
                forward=forward, loss="0.5 squared L2 over all four channels",
                finite_difference_step=step, derivatives=len(fd),
                sign_threshold=threshold, sign_support=int(active.sum()), gradients=gradients)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    report = run()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8", newline="") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))
