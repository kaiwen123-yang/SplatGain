"""A writing-view risk for competing Gaussian surfaces. No target camera service is used."""
import torch
from torch import nn


def surface_cost(z, d):
    # A short-range term resolves surfaces at the evaluation tolerance. The broad term
    # still supplies a gradient when neither candidate is close to a measurement.
    diff = z - d
    v = (diff / .085).square()
    return v / (1. + v) + .12 * torch.log1p((diff / .2).square())


def risk(old, new, target, rgb, method):
    """Soft expectation of a discrete loss vs. loss on the averaged depth."""
    z0, c0, a0 = old
    z1, c1, a1 = new
    allow = (target >= .3) & (target <= 8.)
    p0, p1 = (torch.sigmoid((a - .5) / .065) for a in (a0, a1))
    none = (1 - p0) * (1 - p1)
    if method == "marginal":
        geometric = (p1 * surface_cost(z1, target)
                     + (1 - p1) * p0 * surface_cost(z0, target) + 1.75 * none)
    elif method == "average":
        z = (p1 * z1 + (1 - p1) * p0 * z0) / (1 - none).clamp_min(.1)
        geometric = (1 - none) * surface_cost(z, target) + 1.75 * none
    else:
        raise ValueError(method)
    # Each delivered colour comes from the same two renderings as the depth.
    clear = (c1 - .05 * (1. - a1[..., None])) / a1.clamp_min(.35)[..., None]
    color = c0 + p1[..., None].detach() * .35 * (clear - c0)
    err = (color - rgb).square() + .08 * (color - rgb).abs()
    photo = err.mean() + .3 * (c0 - rgb).square().mean()
    geo = (geometric * allow).sum() / allow.sum().clamp_min(1)
    return geo + 2. * photo, geo.detach(), photo.detach()


class SurfaceEdits(nn.Module):
    """Trust region for every physical Gaussian; inactive rows remain valid."""
    def __init__(self, g, *, only_rgb=False):
        super().__init__()
        self.register_buffer("origin", g)
        self.only_rgb = only_rgb
        self.change = nn.Parameter(torch.zeros_like(g[:, :10]))

    def forward(self):
        b = self.origin
        d = torch.tanh(self.change)
        spatial = d[:, :7] * (0. if self.only_rgb else 1.)
        return torch.cat([b[:, :3] + .085 * spatial[:, :3], b[:, 3:7],
                          b[:, 7:10] * torch.exp(.75 * spatial[:, 3:6]),
                          (b[:, 10:11] + .55 * spatial[:, 6:7]).clamp(.001, .999),
                          (b[:, 11:14] + .30 * d[:, 7:10]).clamp(0., 1.)], 1)
