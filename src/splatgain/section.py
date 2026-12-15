"""Tiny differentiable camera/map solve used only in the S1 section experiment.

Tensor shapes use batch N, measurements M, continuous DOFs D, edits E,
legal combinations K. No dense M x M projection is built.
"""
import torch
from torch import nn


def joint(r, A, B, actions, w, damping, *, independent=False, preselect=False):
    """Return relative gains and continuous solutions for every legal combination."""
    AtW = A.transpose(1, 2) * w[:, None]
    normal = AtW @ A + torch.diag_embed(damping)
    rhs = torch.cat((r.unsqueeze(-1), B), dim=2)
    sol = torch.linalg.solve(normal, AtW @ rhs)
    # A common factorization for both the residual and every edit.
    x = sol[:, :, 0][:, None] - actions @ sol[:, :, 1:].transpose(1, 2)
    projected = w.unsqueeze(-1) * (rhs if preselect else rhs - A @ sol)
    qH = B.transpose(1, 2) @ projected
    H = qH[:, :, 1:]
    if independent:
        H = torch.diag_embed(torch.diagonal(H, dim1=1, dim2=2))
    gain = ((qH[:, :, 0][:, None] - .5*(actions @ H))*actions).sum(-1)
    return gain, x


def remaining(r, A, B, actions, logits, x):
    """Recompute the proposal relative to the anchor. Never write a soft edit."""
    prob = logits.softmax(dim=-1)
    expected_x = (x * prob[..., None]).sum(1)
    return r - (A @ expected_x[..., None]).squeeze(-1) - (B @ (prob @ actions)[..., None]).squeeze(-1)


FACTORS = ("signed", "absolute", "shuffled")


def ray_factors(A, B, kind):
    """Return N x R x 4 incidence matrix, without forming an R x R affinity."""
    if kind not in FACTORS:
        raise ValueError(kind)
    f = torch.cat((A, B), dim=-1)
    f = f.reshape(len(f), -1, 2, 4).sum(2)
    if kind == "absolute":
        f = f.abs()
    if kind == "shuffled":
        # Fixed bijection on 24 rays. The analytic branch always sees true A,B.
        if f.size(1) != 24:
            raise ValueError("shuffled control requires 24 rays")
        f = f[:, (7*torch.arange(24, device=f.device)+3) % 24]
    return nn.functional.normalize(f, dim=1, eps=1.e-6)


def broadcast(f, value):
    """Ray-to-factor reduction, then signed broadcast back to the same rays."""
    return f @ (f.transpose(1, 2) @ value)


class Layer(nn.Module):
    def __init__(self, width, use_attention):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        if use_attention:
            self.read = nn.MultiheadAttention(width, 2, batch_first=True, dropout=0.)
        else:
            self.read = None
            self.row = nn.Sequential(nn.Linear(width, width*2), nn.GELU(),
                                     nn.Linear(width*2, width))
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*2),
                                nn.GELU(), nn.Linear(width*2, width))

    def forward(self, h, factors=None):
        v = self.norm(h)
        if factors is not None:
            # Reuse the MLP weights. No additional learned parameters.
            v = v + .25*broadcast(factors, v)
        h = h + (self.row(v) if self.read is None else
                 self.read(v, v, v, need_weights=False)[0])
        return h + self.ff(h)


class SectionModel(nn.Module):
    """Two residual blocks. Each solve uses ray confidences and shared damping."""
    def __init__(self, mode, width=16):
        super().__init__()
        if mode not in ("direct", "mlp_solve", "no_state", "joint", *FACTORS):
            raise ValueError(mode)
        self.mode = mode
        self.embed = nn.Linear(13, width)
        self.layers = nn.ModuleList([Layer(width, mode not in ("mlp_solve", *FACTORS)) for _ in range(2)])
        self.carry = nn.Linear(2, width, bias=False)
        self.readout = nn.Linear(width, 12 if mode == "direct" else 4)

    def forward(self, obs, actions, *, independent=False):
        r, A, B = obs["r"], obs["A"], obs["B"]
        z = self.embed(obs["features"])
        state = torch.zeros_like(r)
        factors = ray_factors(A, B, self.mode) if self.mode in FACTORS else None
        for k, layer in enumerate(self.layers):
            z = layer(z + self.carry(state.reshape(len(z), -1, 2)), factors)
            out = self.readout(z)
            if self.mode == "direct":
                a = out.mean(1)
                logits, x = a[:, :4], a[:, 4:].reshape(-1, 4, 2)
            else:
                w = .05 + 1.9 * out[..., :2].sigmoid().flatten(1)
                damping = .001 + .098 * out[..., 2:].mean(1).sigmoid()
                gain, x = joint(r, A, B, actions, w, damping, independent=independent)
                logits = gain / .025
            if k == 0 and self.mode not in ("no_state", "direct"):
                state = remaining(r, A, B, actions, logits, x)
        return logits, x
