"""Differentiable shared-pose elimination inside a small edit Transformer.

The observation groups store Gram matrices of [residual, A, B]. Each column
of B represents a complete discrete alternative, not an infinitesimal edit.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Solution:
    correction: torch.Tensor   # batch x alternatives x continuous variables
    evidence: torch.Tensor     # B^T P r
    interaction: torch.Tensor  # B^T P B
    gain: torch.Tensor


def eliminate(gram, weights, damping):
    """Profile the continuous coordinates for all alternatives in one solve.

    Inputs have shapes [N,G,1+D+K,1+D+K], [N,G], [N,D]. Gram matrices
    must be positive semidefinite, weights nonnegative and damping positive.
    All operations remain in the autograd graph.
    """
    d = damping.shape[-1]
    wgram = (gram * weights[..., None, None]).sum(1)
    a = slice(1, 1+d)
    b = slice(1+d, None)
    normal = wgram[:, a, a] + torch.diag_embed(damping)
    fit = torch.linalg.solve(normal, wgram[:, a, :])
    projected = wgram[:, b, :] - wgram[:, b, a] @ fit
    evidence, interaction = projected[:, :, 0], projected[:, :, b]
    correction = (fit[:, :, :1] - fit[:, :, b]).transpose(-1, -2)
    gain = evidence - .5*interaction.diagonal(dim1=-2, dim2=-1)
    return Solution(correction, evidence, interaction, gain)


def signed_edges(solution, legal):
    """Push signed residual evidence from other alternatives, excluding self."""
    Q = solution.interaction
    scale = (Q.diagonal(dim1=-2, dim2=-1).clamp_min(0.) + 1.e-4).sqrt()
    corr = Q / (scale[:, None, :]*scale[:, :, None])
    source = torch.tanh(solution.evidence/scale)
    valid = legal[:, None, :] & legal[:, :, None]
    diagonal = torch.eye(Q.shape[-1], dtype=torch.bool, device=Q.device)
    edge = (-corr*source[:, None, :]).masked_fill(~valid | diagonal, 0.)
    return edge / edge.abs().sum(-1, keepdim=True).clamp_min(1.)


class Mixer(nn.Module):
    """Parameter-matched pooled MLP, attention, or attention plus signed messages."""
    def __init__(self, mode, width, heads):
        super().__init__()
        if mode not in ("mlp", "plain", "signed") or width % heads:
            raise ValueError("unknown mixer or incompatible head width")
        self.mode, self.heads = mode, heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width*3)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                nn.GELU(), nn.Linear(2*width, width))

    def forward(self, x, valid, edges):
        y = self.norm(x)
        if self.mode == "mlp":
            pooled = (y * valid[..., None]).sum(1)/valid.sum(1, keepdim=True)
            q, k, v = self.qkv(y + pooled[:, None]).chunk(3, dim=-1)
            message = F.silu(q)*k + v
        else:
            n, length, width = x.shape
            d = width//self.heads
            q, k, v = self.qkv(y).view(n, length, 3, self.heads, d).permute(2, 0, 3, 1, 4)
            logits = (q @ k.transpose(-1, -2))/math.sqrt(d)
            attn = logits.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
            message = attn @ v
            if edges is not None:
                count = edges.shape[-1]
                signed = edges[:, None] @ v[:, :, -count:]
                message = message + F.pad(signed, (0, 0, length-count, 0))
            message = message.transpose(1, 2).reshape(n, length, width)
        x = x + self.out(message)
        return x + self.ff(x)


@dataclass(frozen=True)
class Prediction:
    logits: torch.Tensor
    solution: Solution
    weights: torch.Tensor
    damping: torch.Tensor


class ProfileNet(nn.Module):
    """S8-C uses 16 view/modality/strip groups and two shared translations."""
    def __init__(self, mode, counts, width=24, heads=3, depth=2):
        super().__init__()
        self.mode = mode
        self.register_buffer("counts", torch.as_tensor(counts, dtype=torch.float32))
        size = 3 + len(self.counts)
        self.group = nn.Linear(size*size + 3, width)
        self.action = nn.Linear(16*4 + len(self.counts) + 1, width)
        self.state = nn.Linear(4, width)
        self.blocks = nn.ModuleList(Mixer(mode, width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.trust = nn.Linear(width, 1)
        self.prior = nn.Linear(width, 2)
        self.offset = nn.Linear(width, 1)
        groups = torch.arange(16)
        coords = torch.stack((groups//8, (groups//4) % 2, (groups % 4)/1.5-1.), dim=-1)
        self.register_buffer("coords", coords)

    def forward(self, gram, legal, route="full"):
        if route not in ("full", "off", "wrong", "history"):
            raise ValueError("unknown intervention")
        n, groups = gram.shape[:2]
        valid = F.pad(legal, (groups, 0), value=True)
        weights = gram.new_ones(n, groups)
        damping = gram.new_full((n, 2), 1.e-4)
        sol = eliminate(gram, weights, damping)
        # Only the learned observation path is corrupted. The physical solve
        # always sees the original ray groups and frozen alternatives.
        observed = gram
        if route == "history":
            observed = torch.cat((gram[:, :8], gram[:, 8:12].flip(1), gram[:, 12:].flip(1)), 1)
        group = self.group(torch.cat((observed.flatten(2).asinh(), self.coords.expand(n, -1, -1)), -1))
        diag = observed[:, :, 3:, 3:].diagonal(dim1=-2, dim2=-1)
        each = torch.cat((observed[:, :, 3:, :3], diag[..., None]), -1)
        inputs = torch.cat((each.transpose(1, 2).flatten(2).asinh(), sol.interaction.asinh(),
                            self.counts.expand(n, -1)[..., None]), -1)
        action = self.action(inputs)
        for block in self.blocks:
            q = sol.interaction.diagonal(dim1=-2, dim2=-1)
            state = torch.cat((sol.correction, sol.evidence[..., None], q[..., None]), -1)
            action = action + self.state(state.asinh())
            edges = None
            if self.mode == "signed" and route != "off":
                edges = signed_edges(sol, legal)
                if route == "wrong":
                    # Rotate nonempty source identities among the legal slots.
                    slots = torch.arange(legal.shape[1], device=gram.device)
                    rotated = slots % (legal.sum(1, keepdim=True)-1).clamp_min(1) + 1
                    rotated = torch.where((slots > 0) & legal, rotated, slots)
                    edges = edges.gather(2, rotated[:, None, :].expand_as(edges))
            joined = block(torch.cat((group, action), 1), valid, edges)
            group, action = joined[:, :groups], joined[:, groups:]
            hidden = self.norm(group)
            weights = (2*torch.tanh(self.trust(hidden).squeeze(-1)/2)).exp()
            weights = weights/weights.mean(1, keepdim=True)
            damping = 1.e-4 + F.softplus(self.prior(hidden.mean(1))-3.)
            sol = eliminate(gram, weights, damping)
        bias = 3.*torch.tanh(self.offset(self.norm(action)).squeeze(-1))
        logits = (sol.gain - .025*self.counts + bias).masked_fill(~legal, -torch.inf)
        return Prediction(logits, sol, weights, damping)


def fit_loss(prediction, target, dx):
    """Training-only simulator labels. Test decisions use a hard argmax."""
    selection = F.cross_entropy(prediction.logits, target)
    cost = (prediction.solution.correction - dx[:, None]).square().sum(-1)
    motion = (prediction.logits.softmax(-1)*cost).sum(-1).mean()
    return selection + motion, selection, motion
