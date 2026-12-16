"""Point/ray update network. All inputs are available by the current sensor time.

Each site edits one genuine Gaussian. The training raster freezes the other
contributors at that site. The ordinary full-map renderer evaluates hard edits.
T_wc maps camera to world. A left correction of T_cw moves a measured point
back by the inverse correction, in proportion to its fusion weight.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


def profile(A, r, B, weight, damping, proposal=None):
    """Diagonal local alternatives and a *single* shared camera per frame.

    B[i,k] is the effect on residual row i of local alternative k at site i.
    Report the exact g for each one-site alternative and an arbitrary joint
    proposal. P is never materialized. A: N x 6, B: N x K, w: N, lambda: 6.
    """
    WA = weight[:, None] * A
    K = A.T @ WA + torch.diag(damping)
    rhs = WA.T @ r
    rhs = torch.cat((rhs[:, None], WA.T), 1)
    # Positive damping makes K SPD, even for a single plane.
    L, status = torch.linalg.cholesky_ex(K)
    solved = torch.linalg.solve_triangular(
        L.T, torch.linalg.solve_triangular(L, rhs, upper=False), upper=True)
    # Device-side signal works inside a captured CUDA graph. The training
    # loop checks every objective and the live writer rejects poisoned edits.
    solved = solved.masked_fill((status != 0) | ~torch.isfinite(K).all(), torch.nan)
    x0 = solved[:, 0]
    Pr = weight * (r - A @ x0)
    Pii = weight - (WA * solved[:, 1:].T).sum(-1)
    gains = B * Pr[:, None] - .5 * B.square() * Pii[:, None]
    if proposal is None:
        return x0, gains, r.new_zeros(())
    b = (B * proposal).sum(-1)
    dx = solved[:, 1:] @ b
    Pb = weight * (b - A @ dx)
    return x0 - dx, gains, b @ (Pr - .5 * Pb)


def rot(v):
    """Rodrigues exponential, smooth also at zero."""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    skew = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))
    t = v.norm(dim=-1)[..., None, None] / math.pi
    return (torch.eye(3, device=v.device, dtype=v.dtype)
            + torch.sinc(t) * skew + .5 * torch.sinc(.5*t).square() * (skew @ skew))


def edit(p, d):
    """13 normalized increments. Points store center, axes, log std, logit, RGB."""
    R = rot(.08*d[:, 3:6]) @ p[:, 3:12].reshape(-1, 3, 3)
    return torch.cat((p[:, :3] + .006*d[:, :3], R.flatten(1),
                      p[:, 12:15] + .18*d[:, 6:9], p[:, 15:16] + .7*d[:, 9:10],
                      (p[:, 16:] + .10*d[:, 10:]).clamp(0, 1)), 1)


def split(p):
    """Conserve the centroid and optical thickness at coincident child centres."""
    j = p[:, 12:15].argmax(-1)
    axis = (j[:, None] == torch.arange(3, device=p.device)).to(p)
    offset = .60 * (p[:, 3:12].reshape(-1, 3, 3) @
                    (axis * p[:, 12:15].exp()).unsqueeze(-1)).squeeze(-1)
    opacity = -torch.expm1(.5 * F.logsigmoid(-p[:, 15:16]))
    rest = torch.cat((p[:, 3:12], p[:, 12:15] + math.log(.8)*axis,
                      torch.logit(opacity, eps=1e-6), p[:, 16:]), 1)
    return tuple(torch.cat((p[:, :3] + s*offset, rest), 1) for s in (-1., 1.))


def raster(p, view):
    """Differentiable anisotropic footprint at fixed integer rays, N x R."""
    T, lens, uv = view['T'], view['lens'], view['uv']
    x = (p[:, :3] - T[:3, 3]) @ T[:3, :3]
    z = x[:, 2:3].clamp_min(.05)
    xy = x[:, :2] / z
    basis = (T[:3, :3].T @ p[:, 3:12].reshape(-1, 3, 3)) * p[:, None, 12:15].exp()
    L = (basis[:, :2] - xy[:, :, None]*basis[:, 2:]) * (lens[:2]/z)[:, :, None]
    cov = L @ L.transpose(-1, -2)
    a = cov[:, 0, 0:1] + .09
    b = cov[:, 0, 1:2]
    c = cov[:, 1, 1:2] + .09
    du, dv = (uv - (xy*lens[:2] + lens[2:])[:, None]).unbind(-1)
    q = (c*du.square() + a*dv.square() - 2*b*du*dv) / (a*c-b.square()).clamp_min(1e-7)
    alpha = torch.sigmoid(p[:, 15:16]) * (-.5*q.clamp_min(0)).exp()
    rgba = torch.cat((p[:, 16:], z, torch.ones_like(z)), -1)
    return alpha[:, :, None] * rgba[:, None]


def composite(p, view, mode='edit'):
    """Prefix/suffix tensors are premultiplied [RGB, Z, opacity]."""
    if mode == 'split':
        a, b = split(p)
        x, y = raster(a, view), raster(b, view)
        front = x[..., 3:4] * y[..., 4:] <= y[..., 3:4] * x[..., 4:]
        s = torch.where(front, x+(1-x[..., 4:])*y, y+(1-y[..., 4:])*x)
    elif mode == 'drop':
        s = torch.zeros_like(view['pre'])
    else:
        s = raster(p, view)
    pre, post = view['pre'], view['post']
    img = pre + (1-pre[..., 4:])*(s + (1-s[..., 4:])*post)
    return img, s[..., 4]*(1-pre[..., 4])


def ray_cost(img, view):
    obs = view['obs']
    rgb = img[..., :3] + .05*(1-img[..., 4:])
    photometric = (rgb-obs[..., :3]).abs().mean(-1)
    z = img[..., 3] / img[..., 4].clamp_min(1e-4)
    valid = obs[..., 3] > .12
    depth = torch.log1p(((z-obs[..., 3])/.04).square()).clamp_max(9.)
    cost = photometric + valid*(.07*depth + .25*(1-img[..., 4]))
    return (cost*view['inside']).mean(-1)


def loss_at(p, views, mode='edit'):
    return sum(w*ray_cost(composite(p, v, mode)[0], v) for w, v in views)


def gradients(p, views):
    with torch.enable_grad():
        step = p.new_zeros(len(p), 13, requires_grad=True)
        cost = loss_at(edit(p.detach(), step), views)
        grad, = torch.autograd.grad(cost.sum(), step)
    return grad.detach()


def camera_terms(p, v):
    """Freeze correspondences. Linearize depth on the observed normal.

    The profile is exact for this first-order local model only. Rows without
    a depth return or a visible contribution have zero weight.
    """
    img, vis = composite(p, v)
    obs, T = v['obs'][:, 0], v['T']
    point = (p[:, :3] - T[:3, 3]) @ T[:3, :3]
    n = v['normal']
    ray = (v['uv'][:, 0] - v['lens'][2:])/v['lens'][:2]
    ray = F.pad(ray, (0, 1), value=1.)
    scale = (n*ray).sum(-1)
    A = torch.cat((n, torch.linalg.cross(point, n, dim=-1)), 1)
    def depth(m):
        return m[:, 0, 3] / m[:, 0, 4].clamp_min(1e-4)
    z = depth(img)
    err = scale*(obs[:, 3]-z)
    # Each independent candidate changes only its own frozen representative row.
    B = torch.stack([(depth(composite(p, v, k)[0])-z)*scale for k in ('drop','split')], 1)
    w = (obs[:, 3]>.12)*v['inside'][:, 0]*vis[:, 0]/(1+(err/.04).square())
    return A, err, B, w


@dataclass
class Update:
    delta: torch.Tensor
    logits: torch.Tensor
    pose: torch.Tensor
    propagation: torch.Tensor
    gains: torch.Tensor
    joint: torch.Tensor
    memory: torch.Tensor


class Block(nn.Module):
    """Parameter matched pooled MLP, ordinary or sparse geometric attention."""
    def __init__(self, width, heads, kind):
        super().__init__()
        self.kind, self.heads = kind, heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width*3)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*4),
                                nn.GELU(), nn.Linear(width*4, width))

    def forward(self, x, nbr, bias):
        h = self.norm(x)
        if self.kind == 'mlp':
            q, k, v = self.qkv(h+h.mean(0)).chunk(3, -1)
            y = F.silu(q)*k + v
        else:
            q, k, v = self.qkv(h).reshape(len(h), 3, self.heads, -1).permute(1, 2, 0, 3)
            if self.kind == 'plain':
                y = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
            elif self.kind == 'off':
                y = F.silu(q)*k + v
            else:
                m = nbr.shape[0]
                # Sparse Gaussian <-> ray/history/alternative edges plus kNN.
                keys, vals = k[:, nbr], v[:, nbr]
                scores = (q[:, :m, None]*keys).sum(-1)*q.shape[-1]**-.5 + bias.to(q)
                local = (scores.softmax(-1)[..., None]*vals).sum(-2)
                # A small shared camera queries all sites. No N x N mask.
                cam = F.scaled_dot_product_attention(q[:, m:][None], k[None], v[None])[0]
                y = torch.cat((local, cam), 1)
            y = y.transpose(0, 1).reshape_as(x)
        x = x+self.out(y)
        return x+self.ff(x)


def graph(points, vis, wrong=False, camera=True):
    """Site-local edges and four spatial neighbours, no all-pairs distance matrix."""
    n = len(points)
    ids = torch.arange(n, device=points.device)
    # Packet rows arrive in screen tile order. Refine a bounded stencil in 3D.
    candidates = (ids[:, None]+torch.arange(-8, 9, device=points.device)) % n
    dist = (points[:, None] - points[candidates]).square().sum(-1)
    dist = dist.masked_fill(candidates == ids[:, None], torch.inf)
    near = candidates.gather(1, dist.topk(4, largest=False).indices)
    local = 5*ids[:, None] + torch.arange(5, device=points.device)
    groups = [local, 5*near]
    if camera:
        groups.append(torch.full_like(ids[:, None], 5*n))
    idx = torch.cat(groups, -1)
    if wrong:
        vis = vis.roll(n//2)
    strength = vis.clamp_min(.01).log()
    # Compositing probabilities bias incoming Gaussian and history edges.
    weights = torch.stack((strength[:, 0], strength[:, 0], strength[:, 1],
                           strength[:, 0]*0, strength[:, 0]*0), -1)
    b = torch.cat((weights, strength[near, 0]), -1)
    if camera:
        b = F.pad(b, (0, 1))
    return idx.repeat_interleave(5, 0), b.repeat_interleave(5, 0)


def observations(p, v):
    img, vis = composite(p, v)
    gap = img[..., :4] - v['obs']
    return torch.cat((v['obs'][:, 0], gap.mean(1), vis.mean(-1, keepdim=True),
                      img[:, 0, 4:5], v['inside'][:, :1], v['normal']), 1)


def pad(x):
    return F.pad(x, (0, 64-x.shape[-1]))


def inputs(packet, route, p=None):
    """No future argument. Every field is from a sensor prefix."""
    p = packet['p'] if p is None else p
    cur, old = packet['cur'], packet['old']
    history = route != 'no_history'
    views = [(1., cur)] + ([(.5, old)] if history else [])
    grad = gradients(p, views)
    now = observations(p, cur)
    hist = observations(p, old) if history else torch.zeros_like(now)
    basis = old['T'][:3, :3].T
    motion = torch.cat((basis @ cur['T'][:3, :3],
                        basis @ (cur['T'][:3, 3:] - old['T'][:3, 3:])), 1)
    if not history:
        motion = torch.eye(3,4,device=p.device)
    meta = packet['meta']
    A, r, B, w = camera_terms(p, cur)
    camera = route != 'no_camera'
    if route in ('no_solve', 'no_camera'):
        A = A*0
    base, gains, _ = profile(A, r, B, w, w.new_full((6,), 2.))
    if route == 'no_competition':
        gains, B = gains*0, B*0
    # Token groups: active splat, measured ray, previous view, candidate, uncovered ray.
    gap = composite(p, cur, 'drop')[0][:, 0]
    origin = torch.cat((p, meta, (100.*grad).asinh()), 1)
    proposal = torch.cat((meta, now, gains*1e3, B, r[:, None], w[:, None]), 1)
    if route == 'no_competition':
        proposal = proposal*0
    features = torch.stack([pad(t) for t in (origin, now, hist, proposal,
                            torch.cat((gap, 1.-gap[:, 4:], now[:, :4]), 1))], 1)
    cam = pad(torch.cat((motion[:3].flatten(), 100*base, now.mean(0))))
    if not camera:
        cam = cam*0
    nbr, bias = graph(p[:, :3], torch.stack((now[:, 8], hist[:, 8]), 1),
                      route == 'wrong_visibility', camera)
    return features.clamp(-8, 8), cam, nbr, bias, (A,r,B,w), grad


class Operator(nn.Module):
    def __init__(self, kind='geo', width=256, depth=6, heads=8):
        super().__init__()
        if kind not in ('geo', 'plain', 'mlp', 'off') or width % heads:
            raise ValueError('unsupported encoder')
        self.kind = kind
        self.embedding = nn.Linear(64, width)
        self.types = nn.Parameter(.02*torch.randn(6, width))
        self.blocks = nn.ModuleList(Block(width, heads, kind) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.local = nn.Linear(width, 13+4+1+4)
        self.global_head = nn.Linear(width, 13)
        self.memory = nn.Linear(width, width)
        self.config = dict(kind=kind, width=width, depth=depth, heads=heads)

    def forward(self, packet, tokens, route='full', state=None, p=None):
        data, cam, nbr, bias, eq, _ = inputs(packet, route, p)
        n = len(data)
        if not 1 <= tokens-5*n <= 5:
            raise ValueError('wrong site count for token budget')
        amp = data.is_cuda
        with torch.autocast(device_type=data.device.type, enabled=amp, dtype=torch.bfloat16):
            x = self.embedding(data)+self.types[None, :5]
            c = self.embedding(cam)+self.types[5]
            if state is not None and route != 'no_history':
                c = c+self.memory(state)
            x = torch.cat((x.flatten(0, 1), c.expand(tokens-5*n, -1)))
            for block in self.blocks:
                x = block(x, nbr, bias)
            x = self.norm(x)
            h = x[n*5:].mean(0)
            out = self.local(x[:n*5].reshape(n, 5, -1).mean(1)).float()
            global_out = self.global_head(h).float()
        A,r,B,w = eq
        weight = w * (1.5*out[:, 17].tanh()).exp()
        prior = .25 + F.softplus(global_out[:6])
        # Claims on the same camera are re-estimated jointly, not per pixel.
        logits = out[:, 13:17]
        gains = .05*out[:, 18:22]
        claim = logits.softmax(-1)[:, 2:]
        x, sol, joint = profile(A, r, B, weight, prior, claim)
        logits = logits + F.pad((sol*1e3).clamp(-3, 3), (2, 0)) + 5*gains
        pose = .003*(x/.003 + .1*global_out[6:12]).tanh()
        if route == 'no_camera':
            pose = pose*0
        return Update(out[:, :13].tanh(), logits, pose, global_out[-1],
                      gains, joint, h.float())


def camera_delta(packet, pose):
    """Contribution of the latest projected measurement to its running mean."""
    T, p = packet['cur']['T'], packet['p']
    point = (p[:, :3] - T[:3, 3]) @ T[:3, :3]
    moved = (point-pose[:3]) @ rot(pose[3:]) - point
    shift = moved @ T[:3, :3].T * packet['meta'][:, 2:3]
    return F.pad(shift/.006, (0, 10))


def proposal(packet, result, p=None):
    p = packet['p'] if p is None else p
    return edit(p, result.delta + camera_delta(packet, result.pose))
