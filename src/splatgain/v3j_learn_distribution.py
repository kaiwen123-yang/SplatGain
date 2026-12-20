"""Exploratory, discrete future utility distributions for the same four edits."""
import torch
from torch import nn
import torch.nn.functional as F

from .v3_learn import Block
from .v3j_learn import BUDGET, exchange


ARMS = ('distribution', 'dist_plain', 'dist_mlp')
# mm of the same conditional renderer cost; avoid compressing sign before averaging.
BINS = (-128., -64., -32., -16., -8., -4., -2., -1., -.5, -.25, 0.,
         .25, .5, 1., 2., 4., 8., 16., 32., 64., 128.)


def encode(values):
    """Interpolate between adjacent bins, conserving the clipped first moment."""
    b = values.new_tensor(BINS)
    x = values.clamp(b[0],b[-1])
    hi = torch.searchsorted(b, x.contiguous()).clamp(1,len(b)-1)
    mass = ((x-b[hi-1])/(b[hi]-b[hi-1]))[..., None]
    return F.one_hot(hi-1,len(b)).float()*(1-mass) + F.one_hot(hi,len(b)).float()*mass


def decode(logits):
    return (logits.softmax(-1)*logits.new_tensor(BINS)).sum(-1)


class Forecast(nn.Module):
    def __init__(self, arm, width=768, depth=6, heads=12):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('wrong forecast')
        self.arm = arm
        self.register_buffer('bins', torch.tensor(BINS))
        self.config = dict(arm=arm, width=width, depth=depth, heads=heads)
        self.action = nn.Sequential(nn.Linear(19, 64), nn.SiLU(), nn.Linear(64, 64))
        self.embedding = nn.Linear(48+24+4*64, width)
        self.blocks = nn.ModuleList(Block(width, heads, 'mlp' if arm=='dist_mlp' else 'plain')
                                    for _ in range(depth))
        self.first = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*len(BINS)))
        self.feedback = nn.Linear(10, width)
        self.final = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*len(BINS)))
        for layer in (self.first[-1], self.final[-1]):
            nn.init.normal_(layer.weight, std=.001)
            nn.init.zeros_(layer.bias)

    def forward(self, data, *, disable=False, budget=BUDGET):
        valid = data['valid']
        group = torch.cat((data['current'], data['past'], valid[..., None].float()), -1)
        def precision():
            return torch.autocast(valid.device.type, enabled=valid.is_cuda, dtype=torch.bfloat16)
        m = len(self.blocks)//2
        with precision():
            features = self.action(group).flatten(1)
            h = self.embedding(torch.cat((data['static'], data['hist'], features), 1))
            for layer in self.blocks[:m]:
                h = layer(h, None, None)
            first = self.first(h).float().reshape(len(h), 4, -1)
        demand = (.5*(first.softmax(-1)*self.bins).sum(-1)).asinh()
        msg = exchange(demand, valid, data['affinity'], budget)
        if self.arm!='distribution' or disable:
            msg = torch.zeros_like(msg)
        with precision():
            h = h+self.feedback(msg)
            for layer in self.blocks[m:]:
                h = layer(h, None, None)
            out = self.final(h).float().reshape_as(first)+first
        return out, first
