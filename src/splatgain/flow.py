"""Two-dimensional conditional flow on a yaw/world-x subgroup, CPU reference."""
import numpy as np
import torch
from torch import Tensor, nn

from .geometry import flow_path, flow_step, so3_exp, so3_log

YAW_SCALE = 0.06  # radians
X_SCALE = 0.05  # meters


def _check_pair(x: Tensor, y: Tensor) -> None:
    if x.shape != y.shape or x.shape[-1:] != (2,):
        raise ValueError("Expected matching (..., 2) poses")


def pose_from_chart(x):
    """Convert normalized (yaw, world-x) to a product-group pose."""
    yaw, dx = np.asarray(x, dtype=np.float64)
    return so3_exp([0, 0, YAW_SCALE * yaw]), np.array([X_SCALE * dx, 0.0, 0.0])


def _wrap(yaw: Tensor) -> Tensor:
    return torch.atan2(torch.sin(yaw * YAW_SCALE), torch.cos(yaw * YAW_SCALE)) / YAW_SCALE


def conditional_path(start: Tensor, end: Tensor, t: Tensor):
    """Vectorized short-arc restriction of geometry.flow_path, away from the cut locus."""
    _check_pair(start, end)
    if t.shape != start.shape[:-1] + (1,):
        raise ValueError("Expected one scalar time per pair")
    diff = end - start
    velocity = torch.stack((_wrap(diff[..., 0]), diff[..., 1]), dim=-1)
    return yaw_step(start, velocity, t), velocity


def yaw_step(x: Tensor, velocity: Tensor, dt: Tensor | float) -> Tensor:
    """Restricted Lie-Euler step. The z-axis subgroup commutes."""
    _check_pair(x, velocity)
    new = x + dt * velocity
    return torch.stack((_wrap(new[..., 0]), new[..., 1]), dim=-1)


def reference_path(start, end, t):
    """Independent NumPy implementation for checking batched path and integration."""
    r0, p0 = pose_from_chart(start)
    r1, p1 = pose_from_chart(end)
    rt, pt, omega, v = flow_path(r0, p0, r1, p1, t)
    re, pe = flow_step(r0, p0, omega, v, t)
    np.testing.assert_allclose(re, rt, atol=1e-12)
    np.testing.assert_allclose(pe, pt, atol=1e-12)
    return (np.array([so3_log(rt)[2] / YAW_SCALE, pt[0] / X_SCALE]),
            np.array([omega[2] / YAW_SCALE, v[0] / X_SCALE]))


class ConditionalField(nn.Module):
    """Normalized body yaw rate and world x velocity at state, flow time, cue."""

    def __init__(self, width=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 2))

    def forward(self, x, t, cue):
        return self.net(torch.cat((x, t, cue), dim=-1))


def integrate(field, start: Tensor, cue: Tensor, steps: int) -> Tensor:
    """Explicit Lie-Euler integrator using a fixed number of field evaluations."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if cue.shape != start.shape[:-1] + (1,):
        raise ValueError("Expected one conditioning scalar per pose")
    x = start
    for i in range(steps):
        t = torch.full_like(cue, i / steps)
        x = yaw_step(x, field(x, t, cue), 1 / steps)
    return x


def energy_score(draws: Tensor, truth: Tensor) -> Tensor:
    """Unbiased finite-ensemble energy score in a common local Euclidean chart."""
    if draws.ndim != 3 or truth.shape != (draws.shape[0], draws.shape[2]):
        raise ValueError("Expected [batch, samples, dimensions] and [batch, dimensions]")
    m = draws.shape[1]
    if m < 2:
        raise ValueError("At least two independent samples required")
    err = torch.linalg.vector_norm(draws - truth[:, None], dim=-1).mean(1)
    pairwise = torch.cdist(draws, draws, compute_mode="donot_use_mm_for_euclid_dist")
    return err - pairwise.sum((1, 2)) / (2 * m * (m - 1))
