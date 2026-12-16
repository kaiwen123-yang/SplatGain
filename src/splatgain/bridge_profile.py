"""Observation-only eight-variable profile block for the S8-C real windows."""
import torch
from torch import nn

from .learned_profile import Mixer, Prediction, eliminate, signed_edges
from .window import ACTIONS, LIMIT, RIDGE


def proposal(gram, legal, weights, damping, offset=0.):
    solution = eliminate(gram, weights, damping)
    magnitude = solution.gain.abs().sum(1, keepdim=True)/legal.sum(1, keepdim=True)
    logits = solution.gain/(10.+magnitude) + offset
    return Prediction(logits.masked_fill(~legal, -torch.inf), solution, weights, damping)


def analytic(gram, legal):
    return proposal(gram, legal, gram.new_ones(gram.shape[:2]),
                    gram.new_tensor(RIDGE).expand(len(gram), -1))


def inverse_loss(pred, target):
    """Expected error in the observable-window correction chart, no action labels."""
    x = pred.solution.correction
    bounds = x.new_tensor(LIMIT)
    residual = x.clamp(-bounds, bounds) - target[:, None, :]
    error = residual.square().sum(-1)
    return (pred.logits.softmax(-1)*error).sum(-1).mean()


class WindowNet(nn.Module):
    """Eight sensor groups, six pose and two old-surface coordinates, four masks."""
    def __init__(self, mode, width=24):
        super().__init__()
        self.mode = mode
        self.group = nn.Linear(13*13+8, width)
        self.action = nn.Linear(8*10+4+2, width)
        self.state = nn.Linear(10, width)
        self.blocks = nn.ModuleList(Mixer(mode, width, 3) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.trust = nn.Linear(width, 1)
        self.prior = nn.Linear(width, 8)
        self.bias = nn.Linear(width, 1)
        self.register_buffer("roles", torch.eye(8))
        self.register_buffer("bits", torch.tensor(ACTIONS, dtype=torch.float32))
        self.register_buffer("ridge", torch.tensor(RIDGE, dtype=torch.float32))

    def forward(self, gram, legal, route="full"):
        if route not in ("full", "off", "wrong"):
            raise ValueError("unknown route")
        n = len(gram)
        valid = torch.cat((legal.new_ones((n, 8)), legal), 1)
        initial = analytic(gram, legal)
        sol = initial.solution
        z = (gram/20.).asinh()
        groups = self.group(torch.cat((z.flatten(2), self.roles.expand(n, -1, -1)), -1))
        diagonal = z[:, :, 9:, 9:].diagonal(dim1=-2, dim2=-1)
        columns = torch.cat((z[:, :, 9:, :9], diagonal[..., None]), -1).transpose(1, 2)
        actions = self.action(torch.cat((columns.flatten(2), (sol.interaction/20.).asinh(),
                                         self.bits.expand(n, -1, -1)), -1))
        for block in self.blocks:
            q = sol.interaction.diagonal(dim1=-2, dim2=-1)
            state = torch.cat((sol.correction, sol.evidence[..., None]/20., q[..., None]/20.), -1)
            actions = actions + self.state(state.asinh())
            edges = None
            if self.mode == "signed" and route != "off":
                edges = signed_edges(sol, legal)
                if route == "wrong":
                    swapped = edges[:, :, [0, 2, 3, 1]]
                    edges = torch.where(legal.all(1)[:, None, None], swapped, edges)
            out = block(torch.cat((groups, actions), 1), valid, edges)
            groups, actions = out[:, :8], out[:, 8:]
            hidden = self.norm(groups)
            weights = (2*torch.tanh(self.trust(hidden).squeeze(-1)/2)).exp()
            weights = weights/weights.mean(1, keepdim=True)
            damping = self.ridge * (3*torch.tanh(self.prior(hidden.mean(1))/3)).exp()
            offset = 3*torch.tanh(self.bias(self.norm(actions)).squeeze(-1))
            pred = proposal(gram, legal, weights, damping, offset)
            sol = pred.solution
        return pred
