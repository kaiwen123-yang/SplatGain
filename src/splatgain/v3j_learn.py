"""Matched physical alternatives and a differentiable, budgeted action exchange.

Only measured inputs enter prepare(). Future witnesses are supplied to the
training code separately. All plans compete to write exactly K distinct IDs.
"""
import torch
from torch import nn
import torch.nn.functional as F

from .v3_learn import Block, composite
from .v3b_learn import cost, support
from .v3h_learn import history
from .v3i_learn import source_delta
from .v3_learn import edit


ARMS = ('joint', 'independent', 'plain', 'mlp', 'no_witness', 'myopic')
ACTIONS = ('restore', 'narrow', 'broaden', 'refit')
BUDGET = 64


def refit(p, v):
    """Match a compatible surface on the same ray, with a 5 cm robust gate."""
    T = v['T']
    xyz = (p[:, :3]-T[:3, 3]) @ T[:3, :3]
    depth = xyz[:, 2:3]
    ray = xyz / depth.clamp_min(.05)
    obs = v['obs']
    gap = obs[..., 3]-depth
    pix = v['uv']-v['lens'][2:]-ray[:, None, :2]*v['lens'][:2]
    w = v['inside'] * (obs[..., 3]>.12) * (depth>.05) * (gap.abs()<.05)
    w = w * (-pix.square().sum(-1)-.5*(gap/.025).square()).exp()
    delta = torch.cat((gap[..., None]*(ray @ T[:3, :3].T)[:, None],
                       obs[..., :3]-p[:, None, 16:]), -1)
    return (w[..., None]*delta).sum(1), w.sum(1, keepdim=True)


def alternatives(x, revision):
    """All alternatives edit exactly one Gaussian and allocate no new rows."""
    p = x['p']
    undo = edit(p, source_delta(revision))
    damp, expand, recenter = p.clone(), p.clone(), p.clone()
    damp[:, 12:14] -= .34
    damp[:, 15] -= 2.
    expand[:, 12:14] += .34
    expand[:, 15] += 1.
    a, w = refit(p, x['cur'])
    b, z = refit(p, x['old'])
    delta = (a+.5*b)/(1.+w+.5*z)
    recenter[:, :3] += delta[:, :3]
    recenter[:, 16:] += delta[:, 3:]
    props = torch.stack((undo, damp, expand, recenter), 1)
    valid = (props != p[:, None]).any(-1)
    # The inverse changes the physical source count even for coincident measurements.
    valid[:, 0] = revision[:, 9].bool()
    return props, valid


def view_effect(p, props, v):
    """Robust v3i utility plus signed, per-ray visibility and range features."""
    image, visibility = composite(p, v)
    z = image[..., 3]/image[..., 4].clamp_min(1e-4)
    ref = v['obs'][..., 3]
    valid = (ref>.12)*v['inside']
    depth = ((p[:, :3]-v['T'][:3, 3]) @ v['T'][:3, 2])[:, None]
    gap = (depth-ref)*valid
    col = (v['obs'][..., :3]-p[:, None, 16:]).abs().mean(-1)*valid
    base = cost(image, v)
    features = torch.cat((valid, visibility, image[..., 4], (gap/.025).asinh(),
                          ((z-ref)*valid/.05).asinh(), col/.15), 1)
    gains, responses = [], []
    for q in props.unbind(1):
        projected, contribution = composite(q, v)
        dz = projected[..., 3]/projected[..., 4].clamp_min(1.e-4)-z
        gains.append(base-cost(projected, v))
        responses.append(torch.cat(((dz*valid/.005).asinh(),
                                    (contribution-visibility)*valid), -1))
    return torch.stack(gains, 1), support(v), features, torch.stack(responses, 1)


def average(measurements, weights):
    total = sum(w*ok.float() for (_, ok, *_), w in zip(measurements, weights, strict=True))
    num = sum(w*gain*ok[:, None] for (gain, ok, *_), w in zip(measurements, weights, strict=True))
    return num/total.clamp_min(.5)[:, None], total > 0


@torch.no_grad()
def prepare(x, revision):
    history(x, 'full')
    if (revision.shape != (len(x['ids']), 12) or
            any(set(x[k]) != {'T','lens','uv','obs','inside','normal','pre','post'} for k in ('cur','old'))):
        raise ValueError('unexpected source or sensor packet')
    p = x['p']
    props, valid = alternatives(x, revision)
    cur, old = [view_effect(p, props, x[key]) for key in ('cur', 'old')]
    direct, observed = average([cur, old], [1., .5])
    base = x['cur']['T']
    xyz = (p[:, :3]-base[:3, 3]) @ base[:3, :3]
    rel = torch.cat((revision[:, :3] @ base[:3, :3]/.01,
                     revision[:, 3:6] @ base[:3, :3]/.01, revision[:, 6:9]/.1), 1)
    static = torch.cat((xyz, p[:, 12:14]+5., p[:, 15:], x['meta'], rel.asinh(), revision[:, 9:],
                        cur[2]), 1)
    def measure(m):
        return torch.cat(((m[0]*.5).asinh()[..., None], m[3]), -1)
    # For each input point, compare competing actions on a common projected
    # neighbourhood. This neighbourhood depends on measured geometry only.
    uv = x['cur']['uv'][:, 0]
    dist = ((uv[:, None]-uv[None])**2).sum(-1)
    depth = xyz[:, 2]
    dz = (depth[:, None]-depth[None]).abs()
    affinity = (-dist/128.-dz/.10).exp()
    affinity = affinity*(1.-torch.eye(len(p), device=p.device))
    affinity = affinity/affinity.sum(1, keepdim=True).clamp_min(1.)
    return dict(static=static.clamp(-8, 8), hist=old[2].clamp(-8, 8),
                current=measure(cur), past=measure(old), valid=valid, direct=direct,
                observed=observed, affinity=affinity), props


def exchange(score, valid, affinity, budget):
    """Entropy-regularized assignment incl. 'keep', shared one-edit/site cap.

    A single dual price makes the expected number of physical edits equal
    to the budget. The derivative includes the price response, not a constant
    threshold. No unobserved witness enters the computation.
    """
    value = score.masked_fill(~valid, -1.e4)
    marginal = value.logsumexp(-1)
    with torch.no_grad():
        lower, upper = marginal.min()-20., marginal.max()+20.
        for _ in range(20):
            price = .5*(lower+upper)
            more = (marginal-price).sigmoid().sum() > budget
            lower = torch.where(more, price, lower)
            upper = torch.where(more, upper, price)
        q = (marginal-price).sigmoid()
        w = q*(1.-q)
    price = price+((marginal-marginal.detach())*w).sum()/w.sum().clamp_min(1.e-6)
    mass = (marginal-price).sigmoid()
    assignment = mass[:, None]*value.softmax(-1)
    # Project demand for each operation back to the common local surface.
    neighbours = affinity @ assignment
    return torch.cat((assignment, neighbours, mass[:, None], (marginal-price)[:, None]), 1)


class Allocator(nn.Module):
    """Two attention stages separated by a differentiable action allocation."""
    def __init__(self, arm='joint', width=768, depth=6, heads=12):
        super().__init__()
        if arm not in ARMS or width % heads or depth < 2:
            raise ValueError('invalid allocation model')
        self.config = dict(arm=arm, width=width, depth=depth, heads=heads)
        self.arm = arm
        self.action = nn.Sequential(nn.Linear(19, 64), nn.SiLU(), nn.Linear(64, 64))
        self.embedding = nn.Linear(48+24+4*64, width)
        self.blocks = nn.ModuleList(Block(width, heads, 'mlp' if arm=='mlp' else 'plain')
                                    for _ in range(depth))
        self.first = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
        self.feedback = nn.Linear(10, width)
        self.final = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))
        for head in (self.first[-1], self.final[-1]):
            nn.init.normal_(head.weight, std=.001)
            nn.init.zeros_(head.bias)

    def forward(self, data, *, intervene=False, budget=BUDGET):
        valid = data['valid']
        hist, past = data['hist'], data['past']
        prior = (.5*data['direct']).asinh()
        if self.arm == 'no_witness':
            hist, past = torch.zeros_like(hist), torch.zeros_like(past)
            prior = data['current'][..., 0]
        if self.arm == 'plain':
            prior = torch.zeros_like(prior)
        groups = torch.cat((data['current'], past, valid[..., None].float()), -1)
        def precision():
            return torch.autocast(valid.device.type, enabled=valid.is_cuda, dtype=torch.bfloat16)
        m = len(self.blocks)//2
        with precision():
            features = self.action(groups).flatten(1)
            h = self.embedding(torch.cat((data['static'], hist, features), 1))
            for module in self.blocks[:m]:
                h = module(h, None, None)
            first = self.first(h).float()+.30*prior
        msg = exchange(first, valid, data['affinity'], budget)
        if self.arm in ('independent', 'plain', 'mlp') or intervene:
            msg = torch.zeros_like(msg)
        with precision():
            h = h + self.feedback(msg)
            for module in self.blocks[m:]:
                h = module(h, None, None)
            value = self.final(h).float()+first
        return value, first


def plan(data, props, score, *, budget=BUDGET, no_undo=False):
    """An unrestricted tie is resolved by stable site order, then action order."""
    valid = data['valid'].clone()
    if no_undo:
        valid[:, 0] = False
    if (score.shape != valid.shape or not torch.isfinite(score).all() or
            not 0 < budget <= int(valid.any(1).sum())):
        raise ValueError('invalid utilities or budget')
    value, best = score.masked_fill(~valid, -torch.inf).max(1)
    rank = value.argsort(descending=True, stable=True)
    act = torch.zeros_like(best)
    act[rank[:budget]] = best[rank[:budget]]+1
    selected = props[torch.arange(len(props), device=score.device), best]
    return dict(points=selected, revoke=(act == 1), act=act, defer=torch.zeros_like(best).bool(),
                logits=F.one_hot((act > 0).long(), 4).float())
