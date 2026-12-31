"""A shared pose, a compliant old surface and a competing candidate on each ray.

The linear solve is unconstrained. The renderer and quantized readback, not the
quadratic, decide whether a proposed edit actually helped.
"""
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F


class Solution(NamedTuple):
    twist: torch.Tensor
    old: torch.Tensor
    new: torch.Tensor
    force: torch.Tensor
    cross: torch.Tensor
    leverage: torch.Tensor
    leave_out: torch.Tensor


def eliminate(r, jac, b, weight, old_precision, new_precision, prior, damping, movable=True):
    """Minimize w(r-Jx-y-bu)^2 + l y^2 + m(u-p)^2 + x' D x per group.

    Units are fixed before entering this operator. The action prior p enters
    *before* elimination, as a complementary surface may absorb a camera outlier.
    """
    inv = (weight.reciprocal() + old_precision.reciprocal() + b.square() / new_precision).reciprocal()
    adj = r - b * prior
    if not movable:
        jac = jac * 0.
    jt = jac.transpose(-1, -2)
    A = (jt * inv[..., None, :]) @ jac + torch.diag_embed(damping)
    # solve_ex avoids one host synchronization for each small 6x6 system.
    solved = torch.linalg.solve_ex(A, jt, check_errors=False).result
    x = (solved @ (inv * adj).unsqueeze(-1)).squeeze(-1)
    corr = (jac @ x.unsqueeze(-1)).squeeze(-1)
    q = inv * (adj - corr)
    old = q / old_precision
    new = prior + b * q / new_precision
    # Normalized low-rank projection, including its diagonal. Removing row j
    # changes the other camera predictions according to its column.
    s = inv.sqrt()
    cross = (jac @ solved) * s[..., :, None] * s[..., None, :]
    h = cross.diagonal(dim1=-2, dim2=-1)
    leave_out = (adj - corr) / (1. - h).clamp_min(1.e-5)
    return Solution(x, old, new, q, cross, h, leave_out)


def fixed(r, j, b, evidence):
    # Columns 0,1 are old and new source support adjusted for free space.
    p0, p1 = evidence.unbind(-1)
    w = (.15 + .85 / (1. + (torch.minimum(r.abs(), (r-b).abs()) / 2.).square()))
    L = .4 + 4.*p0
    M = .6 + 2.*(1-p1)
    p = torch.sigmoid(3.*(p1-p0) + .55*(r.abs()-(r-b).abs()).clamp(-4, 4))
    return eliminate(r, j, b, w, L, M, p, r.new_full((len(r), 6), 4.))


class Attention(nn.Module):
    """Parameter-matched transport with optional low-rank influence in the attention logits."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.scale = nn.Parameter(torch.linspace(-1., 1., heads))
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width))

    def attend(self, q, k, v, kind, influence):
        if kind == "pool":
            weights = k.float().mean(-1, keepdim=True).softmax(-2).to(v.dtype)
            context = (weights * v).sum(-2, keepdim=True)
            y = context * (2.*torch.sigmoid(q))
        else:
            bias = None
            if kind == "joint" and influence is not None:
                bias = (self.scale[None, :, None, None] * influence[:, None]).to(q.dtype)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return y

    def forward(self, x, kind, influence):
        batch, points, width = x.shape
        q, k, v = self.proj(self.norm(x)).view(batch, points, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        y = self.attend(q, k, v, kind, influence)
        x = x + self.out(y.transpose(1, 2).reshape(batch, points, width))
        return x + self.ff(x)


class RaySolver(nn.Module):
    """Six layers. Use identical input features, latent width and final constrained map writer."""
    def __init__(self, kind, features, width=768, heads=12, layers=6, *, normalized=False):
        super().__init__()
        assert kind in ("joint", "pool", "outer", "plain") and layers % 2 == 0 and width % heads == 0
        self.kind = kind
        self.normalized = normalized
        self.input = nn.Sequential(nn.Linear(features+8, width), nn.LayerNorm(width))
        self.blocks = nn.ModuleList(Attention(width, heads) for _ in range(layers))
        self.precision = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 10)) for _ in range(2))
        self.feedback = nn.Linear(7, width)
        self.support = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        for h in (*self.precision, self.support):
            nn.init.normal_(h[-1].weight, std=.004)
            nn.init.zeros_(h[-1].bias)

    def forward(self, x, r, j, b, variant="live", return_state=False, graph=None):
        z = self.input(torch.cat((x, r[..., None], j, b[..., None]), -1))
        influence = None
        mid = len(self.blocks)//2
        for i, block in enumerate(self.blocks):
            z = block(z, self.kind, influence if variant != "nobias" else None)
            if (i+1) % mid:
                continue
            stage = (i+1)//mid - 1
            logits = self.precision[stage](z).float()
            with torch.autocast(device_type=z.device.type, enabled=False):
                vals = logits.sigmoid()
                w = .03 + 2.*vals[..., 0]
                lam = .08 + 6.*vals[..., 1]
                mu = .12 + 4.*vals[..., 2]
                prior = vals[..., 3]
                D = .15 + 15.*vals[..., 4:].mean(1)
                if graph is None:
                    answer = eliminate(r, j, b, w, lam, mu, prior, D, variant != "fixed")
                else:
                    from .v8_shared import solve
                    answer = solve(r, j, b, w, lam, mu, prior, D, graph, movable=variant != "fixed")
                motion = (j @ answer.twist[:, :, None]).squeeze(-1)
                err = r - motion - answer.old - b*answer.new
                signals = torch.stack([motion, answer.old, answer.new, answer.force, answer.leverage,
                                       answer.leave_out, err], -1).asinh()
                # Candidate signs flip constructive vs. conflicting action pairs.
                direction = b.tanh()
                if self.normalized:
                    # Cosine in the inverse damped camera information metric. Rows of
                    # low leverage should still express direction, but not self-attend.
                    scale = answer.leverage.clamp_min(1.e-5).rsqrt()
                    cross = answer.cross*scale[:, None, :]*scale[:, :, None]
                    pair = cross - torch.diag_embed(cross.diagonal(dim1=-2,dim2=-1))
                    influence = (pair * direction[:, :, None] * direction[:, None, :] * 2.).clamp(-2., 2.)
                else:
                    influence = (answer.cross * direction[:, :, None] * direction[:, None, :] * 8.).clamp(-4, 4)
            if stage == 0:
                if self.kind == "outer" or variant == "mute":
                    influence = None
                    # Equal-size workspace, but no intermediate solve returned to the network.
                    signals = logits[..., :7].tanh()
                elif variant == "swap":
                    signals = signals.roll(1, 1)
                    influence = influence.roll(1, 1).roll(1, 2)
                z = z + self.feedback(signals)
        result = answer, self.support(z).float()
        return (*result, z) if return_state else result
