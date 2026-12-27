"""Source-conditioned alternatives for actual old and new Gaussian edits.

Rows are [source frame, tile, old/new]. Each row pair can choose a finite
joint state. We eliminate all non-anchor cameras, including their response
to a hypothetical local replacement. No rays of evaluation cameras enter here.
"""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .v3ae_factors import BIRTH, parameterize


@dataclass
class Board:
    chol: torch.Tensor
    right: torch.Tensor
    white: torch.Tensor
    direct: torch.Tensor
    diag: torch.Tensor
    local: torch.Tensor
    available: torch.Tensor

    def to(self, device):
        return Board(**{k: v.to(device) for k, v in vars(self).items()})


def prepare(factors, active):
    """Whiten the sparse incidence rows by the global anchored camera precision."""
    p = parameterize(factors)
    if p.d.numel() % 2 or active.numel() != p.d.numel() or active.dtype != torch.bool:
        raise ValueError("need old/new support flags in source order")
    L = torch.linalg.cholesky(p.H[6:, 6:])
    right = torch.linalg.solve_triangular(L, p.f[6:, None], upper=False).flatten()
    R = torch.linalg.solve_triangular(L, p.U[:, 6:].T, upper=False).T.contiguous()
    block = R.reshape(-1, 2, R.size(1))
    own = block @ block.transpose(1, 2)
    diag = p.D.reshape(-1, 2)
    return Board(L, right, R, (p.d-R@right).reshape(-1, 2), diag, own, active.reshape(-1, 2))


def conditional(b, a, mode="joint"):
    """Local action quadratic after refitting the entire shared camera graph.

    Q = D - R R^T. At group i, remove R_i R_i^T a_i from the response to the
    current assignment. The 2x2 self term belongs in Q_ii, not a second time
    in the conditional drive. Sequential uses the camera at zero actions.
    """
    D = torch.diag_embed(b.diag)
    if mode == "sequential":
        return D, b.direct
    if mode not in ("joint", "linear", "shift"):
        raise ValueError("unknown conditional mode")
    influence = (b.white @ (b.white.T @ a.flatten())).reshape_as(a)
    if mode == "linear":
        return D, b.direct + influence
    drive = influence - (b.local @ a[..., None]).squeeze(-1)
    if mode == "shift":
        # A diagnostic with deliberately wrong cross-region attribution.
        drive = torch.roll(drive, 1, 0)
    return D-b.local, b.direct+drive


def options(b):
    """A missing candidate is the optical lower bound, never a quarter-strength splat."""
    removal = b.diag.new_tensor([0., .45, .9])
    admission = b.diag.new_tensor([-BIRTH, 0., 1.-BIRTH])
    states = torch.cartesian_prod(removal, admission)
    inactive = states != states[:1]
    valid = ~(inactive[None] & (~b.available[:, None])).any(-1)
    return states, valid


def energies(b, a, states, mode="joint"):
    Q, g = conditional(b, a, mode)
    return (.5*torch.einsum("ka,tab,kb->tk", states, Q, states) - g@states.T)


def camera(b, a, *, coupled=True):
    rhs = b.right-b.white.T@a.flatten() if coupled else b.right
    x = torch.linalg.solve_triangular(b.chol.T, rhs[:, None], upper=True).flatten()
    return torch.cat((b.right.new_zeros(6), x))


def relax(b, a, logits, states, valid, temperature, mode):
    """The temperature is relative to a positive within-tile curvature scale."""
    e = energies(b, a, states, mode)
    scale = .05*b.diag.sum(-1, keepdim=True)+.25
    energy = (e-e[:, :1])/scale
    scores = (logits-energy).masked_fill(~valid, -torch.inf)
    weights = (scores/temperature).softmax(-1)
    return weights@states, scores, weights, energy


def choose(b, *, mode="joint", rounds=2):
    if rounds < 1:
        raise ValueError("invalid refresh count")
    states, valid = options(b)
    a = torch.zeros_like(b.direct)
    for _ in range(rounds):
        score = -energies(b, a, states, mode)
        assignment = score.masked_fill(~valid, -torch.inf).argmax(-1)
        a = states[assignment]
    return camera(b, a, coupled=mode != "sequential"), a


class Block(nn.Module):
    def __init__(self, channels, heads, pool):
        super().__init__()
        self.heads, self.pool = heads, pool
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3*channels)
        self.proj = nn.Linear(channels, channels)
        self.ffn = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 4*channels),
                                 nn.GELU(), nn.Linear(4*channels, channels))

    def forward(self, x):
        frames, tokens, width = x.shape
        q, k, v = self.qkv(self.norm(x)).view(frames, tokens, 3, self.heads, -1).unbind(2)
        if self.pool:
            # Data-dependent mean pooling. The same Q, K and V projections are active.
            value = v*torch.sigmoid(q) + (v*torch.sigmoid(k)).mean(1, keepdim=True)
        else:
            value = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        x = x+self.proj(value.reshape(frames, tokens, width))
        return x+self.ffn(x)


class Revision(nn.Module):
    """Two physical decisions separated by three attention layers on either side.

    The physical message contains all nine conditional energies relative to
    keeping the old surface and declining the new candidate, the posterior,
    the old/new action, and the incremental effect of the camera re-solve.
    """
    kinds = ("joint", "plain", "pool", "external")

    def __init__(self, features, kind="joint", width=768, heads=12):
        super().__init__()
        if kind not in self.kinds or width % heads:
            raise ValueError("invalid network specification")
        self.kind = kind
        self.input = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width))
        self.message = nn.Sequential(nn.Linear(29, width), nn.LayerNorm(width))
        self.layers = nn.ModuleList(Block(width, heads, kind == "pool") for _ in range(6))
        self.heads = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 9)) for _ in range(2))
        for head in self.heads:
            nn.init.normal_(head[-1].weight, std=.002)
            nn.init.zeros_(head[-1].bias)

    def forward(self, b, features, *, temperature=.65, hard=False, intervention="none"):
        if intervention not in ("none", "blank", "shift", "fixed", "linear", "outside"):
            raise ValueError("unknown intervention")
        if temperature <= 0.:
            raise ValueError("invalid temperature")
        states, valid = options(b)
        empty = torch.zeros_like(b.direct)
        z = self.input(features)
        for layer in self.layers[:3]:
            z = layer(z)
        first = self.heads[0](z).flatten(0, 1).float()
        first = 4.*torch.tanh(first/4.)
        # The 'plain' control has a solver at the end but only independent-camera messages.
        mode = "joint"
        if self.kind == "plain" or intervention == "fixed":
            mode = "sequential"
        if intervention == "linear":
            mode = "linear"
        with torch.autocast(device_type=features.device.type, enabled=False):
            action, _, prob, e0 = relax(b, empty, first, states, valid, temperature, mode)
            new_e = energies(b, action, states, mode)
            scale = .05*b.diag.sum(-1, keepdim=True)+.25
            e1 = (new_e-new_e[:, :1])/scale
            response = e1-e0
            msg = torch.cat((prob, action, e0.asinh(), (response*32.).asinh()), dim=1)
            if self.kind == "external" or intervention == "blank":
                msg = torch.zeros_like(msg)
            if intervention == "shift":
                msg = msg.reshape(*features.shape[:2], -1).roll(1, dims=1).reshape_as(msg)
        z = z+self.message(msg.view(*features.shape[:2], -1))
        for layer in self.layers[3:]:
            z = layer(z)
        last = self.heads[1](z).flatten(0, 1).float()
        logits = first+4.*torch.tanh(last/4.)
        with torch.autocast(device_type=features.device.type, enabled=False):
            final_mode = "sequential" if intervention == "outside" else "joint"
            u, score, weights, _ = relax(b, action, logits, states, valid, temperature, final_mode)
            discrete = states[score.argmax(-1)]
            if hard:
                # Only the deployed decision is hard. On training steps use an
                # explicitly identified straight-through approximation if requested.
                u = discrete + (u-u.detach())
            x = camera(b, u, coupled=final_mode != "sequential")
        return x, u, dict(prob=weights, first=action, response=response, scores=score)
