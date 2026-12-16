"""Damped least-squares reference for joint continuous and discrete map edits."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    correction: np.ndarray    # one row per legal action, absolute from linearisation point
    gain: np.ndarray          # relative to the best continuous-only solution
    evidence: np.ndarray      # B.T P r
    interaction: np.ndarray   # B.T P B


def profile_edits(residual, jacobian, changes, actions, ridge, weights=None) -> Profile:
    """Eliminate the continuous variables without forming an image-sized P.

    For each supplied binary row a solve
    min_x (||r - A x - B a||_W^2 + x.T diag(ridge) x) / 2.
    W is diagonal. B contains finite *prediction* changes from single edits.
    A must be common to every action. This linear model need not describe a
    joint re-render, especially after geometric or visibility changes.
    """
    r, A, B, masks, d = (np.asarray(v, dtype=np.float64)
                         for v in (residual, jacobian, changes, actions, ridge))
    w = np.ones_like(r) if weights is None else np.asarray(weights, dtype=np.float64)
    if (r.ndim != 1 or not r.size or A.ndim != 2 or B.ndim != 2 or masks.ndim != 2
            or A.shape != (r.size, d.size) or d.ndim != 1 or not d.size
            or B.shape != (r.size, masks.shape[1]) or not len(masks) or w.shape != r.shape):
        raise ValueError("incompatible observation, variable or action dimensions")
    if not all(np.isfinite(v).all() for v in (r, A, B, d, w)):
        raise ValueError("non-finite profile inputs")
    if (d <= 0).any() or (w < 0).any() or not ((masks == 0) | (masks == 1)).all():
        raise ValueError("need positive damping, nonnegative weights and binary actions")

    cross = A.T * w
    # All right hand sides share a solve. Only p x p and m x m Gram matrices
    # are needed, with p continuous degrees of freedom and m proposed edits.
    Y = np.column_stack((r, B))
    fit = np.linalg.solve(cross @ A + np.diag(d), cross @ Y)
    correction = fit[:, 0] - masks @ fit[:, 1:].T
    projected = B.T @ (w[:, None] * (Y - A @ fit))
    evidence, interaction = projected[:, 0], projected[:, 1:]
    gain = masks @ evidence - .5 * ((masks @ interaction) * masks).sum(axis=1)
    return Profile(correction, gain, evidence, interaction)
