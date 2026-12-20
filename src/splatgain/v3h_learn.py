"""A differentiable camera and old-surface solve *between* two token stages.

Every structural column rejects a fresh birth or splits an old Gaussian.
Only exact shared integer rays carry an off-site response. Other Gaussians
on a ray remain the frozen, depth-sorted prefix and suffix of that site.
"""
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .v3_learn import Block, composite, inputs
from .v3b_learn import Decision, choose, hypotheses, support, witness


TRAIN = ('2_xyz', '2_desk', '3_long_office_household')
ARMS = ('joint', 'diag', 'plain', 'mlp', 'no_history', 'wrong_history')
MODES = ('full', 'diag', 'camera', 'camera_diag', 'raw', 'raw_diag')


def route_for(arm):
    if arm not in ARMS:
        raise ValueError('unknown training arm')
    return arm if arm in ('no_history', 'wrong_history') else 'full'


def history(x, route):
    if set(x) != {'ids', 'p', 'meta', 'cur', 'old'}:
        raise ValueError('only sensor fields allowed')
    if route == 'no_history':
        return dict(x, old=x['cur'])
    if route == 'wrong_history':
        # Keep projection, visibility and map, break only the history association.
        old = dict(x['old'])
        for k in ('obs', 'normal', 'inside'):
            old[k] = old[k].roll(len(x['p'])//2, 0)
        return dict(x, old=old)
    if route != 'full':
        raise ValueError('unknown history')
    return x


def incidence(uv, inside):
    """Look up each integer ray in each site's ordered 2x2 stencil."""
    d = uv.flatten(0, 1)[:, None] - uv[None, :, 0]
    valid = ((d >= 0) & (d <= 1)).all(-1)
    idx = (d[..., 0]+2*d[..., 1]).long().clamp(0, 3)
    valid = valid & inside.gather(1, idx.T).T.bool() & inside.flatten()[:, None].bool()
    return idx, valid


def stencil(x, view, axis, current):
    p, born = x['p'], x['meta'][:, 0].bool()
    img, vis = composite(p, view)
    obs = view['obs'][..., 3]
    def depth(rgba):
        return rgba[..., 3] / rgba[..., 4].clamp_min(1.e-4)
    z = depth(img)
    dropped = composite(p, view, 'drop')[0]
    split = composite(p, view, 'split')[0]
    alternative = torch.where(born[:, None, None], dropped, split)
    # An absent return is not a surface at z=0. Such changes are scored by
    # the later appearance/coverage witness, not a fictitious depth residual.
    b = (depth(alternative)-z).clamp(-.10, .10) * (alternative[..., 4] > .01)
    T = view['T']
    dz = axis @ T[:3, 2]
    c = (vis/img[..., 4].clamp_min(1.e-4)) * (dz * ~born)[:, None]
    idx, valid = incidence(view['uv'], view['inside'])
    def shared(response):
        return response.gather(1, idx.T).T * valid
    # Each site's frozen background yields its own local linearization.
    # Divide repeated pixel weights by multiplicity.
    pixel = F.pad((view['uv']-view['lens'][2:])/view['lens'][:2], (0, 1), value=1.)
    n = view['normal'][:, None].expand_as(pixel)
    scale = (n*pixel).sum(-1).flatten()
    A = torch.cat((n, torch.linalg.cross(pixel*z[..., None], n, dim=-1)), -1).reshape(-1, 6)
    r = (obs-z).flatten()*scale
    w = ((obs > .12)*view['inside']*vis).flatten() / valid.sum(1).clamp_min(1)
    w = .25*w/(1.+(r/.04).square())
    if not current:
        A, w = torch.zeros_like(A), .5*w
    return A, shared(c)*scale[:, None], shared(b)*scale[:, None], r, w


def system(x, with_history):
    v = x['cur']
    point = x['p'][:, :3] - v['T'][:3, 3]
    axis = point / (point @ v['T'][:3, 2]).clamp_min(.05)[:, None]
    terms = [stencil(x, v, axis, True)]
    if with_history:
        terms.append(stencil(x, x['old'], axis, False))
    return axis, tuple(torch.cat(r) for r in zip(*terms))


def reduced(J, B, r, w, damping):
    """Return B'Pr, B'PB and the block solution for [r B]. No dense P."""
    WJ = w[:, None]*J
    K = J.T @ WJ + torch.diag(damping)
    Y = torch.cat((r[:, None], B), 1)
    L, info = torch.linalg.cholesky_ex(K)
    z = torch.linalg.solve_triangular(L, WJ.T @ Y, upper=False)
    solution = torch.linalg.solve_triangular(L.T, z, upper=True)
    solution = solution.masked_fill((info != 0) | ~torch.isfinite(K).all(), torch.nan)
    result = B.T @ (w[:, None]*(Y-J @ solution))
    return result[:, 0], result[:, 1:], solution


def solve(terms, site, camera, mode):
    if mode not in MODES:
        raise ValueError('invalid intervention')
    A, C, B, r, w = terms
    if mode.startswith('raw'):
        A = torch.zeros_like(A)
    if mode.startswith(('camera', 'raw')):
        C = torch.zeros_like(C)
    a, d, initial = site.unbind(-1)
    w = w * (1.5*a.tanh()).exp().repeat_interleave(4).repeat(len(w)//(4*len(a)))
    damping = torch.cat((.25+F.softplus(camera), .05+F.softplus(d)))
    g, H, correction = reduced(torch.cat((A, C), 1), B, r, w, damping)
    base = g - .5*H.diagonal()
    # Expected marginal Bernoulli utility. Keep the exact same singleton
    # term in both models. Only the influence of OTHER decisions is removed.
    if mode.endswith('diag'):
        H = torch.diag(H.diagonal())
    prob = initial.sigmoid()
    for _ in range(2):
        cross = H @ prob - H.diagonal()*prob
        score = 4.*torch.tanh(25000.*(base-cross))
        prob = (initial+score).sigmoid()
    state = correction[:, 0] - correction[:, 1:] @ prob
    value = prob @ (base-.5*(H @ prob-H.diagonal()*prob))
    return state[:6], state[6:], score, prob, value


class JointOperator(nn.Module):
    """The profiled correction drives both the second stage and the write."""
    def __init__(self, arm='joint', width=768, depth=6, heads=12):
        super().__init__()
        self.route = route_for(arm)
        if depth < 2 or width % heads:
            raise ValueError('invalid encoder size')
        self.kind = arm if arm in ('plain', 'mlp') else 'geo'
        self.config = dict(arm=arm, width=width, depth=depth, heads=heads)
        self.mode = 'diag' if arm == 'diag' else 'full'
        self.embedding = nn.Linear(64, width)
        self.types = nn.Parameter(.02*torch.randn(6, width))
        self.blocks = nn.ModuleList(Block(width, heads, self.kind) for _ in range(depth))
        self.middle = nn.LayerNorm(width)
        self.site = nn.Linear(width, 3)
        self.camera = nn.Linear(width, 6)
        self.feedback = nn.Linear(9, width)
        self.norm = nn.LayerNorm(width)
        self.local = nn.Linear(width, 13+15)
        self.trained_recurrence = False

    def forward(self, x, tokens=1024, route=None, state=None, *, interaction=None, policy='full'):
        if state is not None or policy not in ('full', 'no_wait', 'no_pose', 'no_split', 'force_pose'):
            raise ValueError('unknown state or policy')
        mode = self.mode if interaction is None else interaction
        route = self.route if route is None else route
        x = history(x, route)
        past = route != 'no_history'
        n = len(x['p'])
        extra = tokens-5*n
        if not 1 <= extra <= 5:
            raise ValueError('wrong token count')
        with torch.no_grad():
            data, cam, nbr, bias, _, _ = inputs(x, 'full' if past else 'no_history')
            axis, terms = system(x, past)
        def group(t):
            return t[:n*5].reshape(n, 5, -1).mean(1)
        def precision():
            return torch.autocast(data.device.type, enabled=data.is_cuda, dtype=torch.bfloat16)
        half = len(self.blocks)//2
        with precision():
            h = self.embedding(data)+self.types[None, :5]
            c = self.embedding(cam)+self.types[5]
            h = torch.cat((h.flatten(0, 1), c.expand(extra, -1)))
            for block in self.blocks[:half]:
                h = block(h, nbr, bias)
            y = self.middle(h)
            site = self.site(group(y)).float()
            camera = self.camera(y[n*5:].mean(0)).float()
        pose, local, score, prob, value = solve(terms, site, camera, mode)
        pose = .003*(pose/.003).tanh()
        local = (local/.006).tanh()
        msg = torch.cat((torch.stack((score, prob, local), 1), (pose/.003).expand(n, -1)), 1)
        with precision():
            f = self.feedback(msg)
            h = h + torch.cat((f.repeat_interleave(5, dim=0), f.mean(0).expand(extra, -1)))
            for block in self.blocks[half:]:
                h = block(h, nbr, bias)
            out = self.local(group(self.norm(h))).float()
        delta = out[:, :13].tanh() + F.pad(axis*local[:, None], (0, 10))
        with torch.no_grad():
            p, q, r = hypotheses(x, delta, pose)
            now = witness(p, q, r, x['cur'])
            old = witness(p, q, r, x['old']) if past else torch.zeros_like(now)
            seen = torch.stack((support(x['cur']), support(x['old']) & past), 1)
            observed = torch.stack((now, old), 1)
            avg = (now+.5*old)/(seen[:, 0].float()+.5*seen[:, 1]).clamp_min(.5)[:, None]
        shift, wait, risk = out[:, 13:].chunk(3, -1)
        born = x['meta'][:, 0]
        zero = torch.zeros_like(born)
        structural = torch.stack((zero, born, 1.-born, zero, 1.-born), 1)
        forecast = (.35*avg + shift + score[:, None]*structural).clamp(-50., 50.)
        pred = torch.cat((forecast, wait.clamp(-40., 40.), F.softplus(risk-1.)), 1)
        logits, defer, pending, regret, gain, used_pose, action = choose(
            pred, observed, seen, x['meta'], pose, policy)
        return Decision(delta, logits, used_pose, -pose.new_ones(()), forecast, value, None,
                        defer, pending, regret, gain, action, pred, pose, observed, seen)


def load(path, device='cuda'):
    data = torch.load(Path(path), map_location='cpu', weights_only=True)
    if (data.get('format') != 'v3h-block-v1' or data.get('complete') is not True
            or data['scenes'] != list(TRAIN) or data['network']['arm'] != data['arm']
            or data['route'] != route_for(data['arm'])):
        raise ValueError('wrong model, route or training scenes')
    net = JointOperator(**data['network'])
    net.load_state_dict(data['model'], strict=True)
    net.label, net.seed = data['arm'], data['seed']
    return net.to(device).eval(), data['route'], data['tokens']
