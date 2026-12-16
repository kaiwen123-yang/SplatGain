"""Windowed RGB-D Gaussian fitting on sealed sensor keyframes.

The optional gsplat backend is used only for differentiable optimisation.
All snapshot fields stay in SeedMap conventions. Query scoring is external.
"""
from copy import copy
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from .anisotropic import Gaussians


@dataclass
class Keyframes:
    K: torch.Tensor
    T: torch.Tensor
    rgb: torch.Tensor
    z: torch.Tensor
    uid: np.ndarray

    @classmethod
    def from_frames(cls, views, device="cuda"):
        if not views or any(f.mask is not None for f in views):
            raise ValueError("expected nonempty mapping observations without masks")
        if any(a.time >= b.time for a, b in zip(views, views[1:])):
            raise ValueError("keyframes must have strictly increasing times")
        def stack(xs):
            return torch.as_tensor(np.stack(xs), dtype=torch.float32, device=device)
        return cls(stack([f.K for f in views]), stack([np.linalg.inv(f.pose) for f in views]),
                   stack([f.rgb for f in views]), stack([f.depth for f in views]),
                   np.asarray([int(f.uid) for f in views]))

    def sample(self, ids):
        # Tensor indexing keeps an explicit view dimension for even one camera.
        i = torch.as_tensor(ids, dtype=torch.long, device=self.T.device)
        return Keyframes(self.K[i], self.T[i], self.rgb[i], self.z[i], self.uid[ids])


def schedule(views, n):
    """One pass over a shuffled set of recent, older and displaced cameras.

    Draw from recent, high-depth-support old frames and large baselines in
    turn. Avoid duplicate indices within one step and cycle each stratum.
    """
    if not views or n < 1:
        raise ValueError("empty optimisation schedule")
    count = len(views)
    recent = list(range(count-1, max(count-1-max(1, count//5), -1), -1))
    past = range(count-len(recent))
    d = np.array([np.linalg.norm(x.pose[:3, 3]-views[-1].pose[:3, 3]) for x in views])
    by_gap = sorted(past, key=lambda j: -d[j])
    wide = by_gap[:(len(by_gap)+1)//2]
    older = sorted(by_gap[len(wide):], key=lambda j: -np.count_nonzero(views[j].depth))
    strata = [s for s in (recent, older, wide) if s]
    return [[s[i % len(s)] for s in strata] for i in range(n)]


def parameters(model, device="cuda"):
    """Independent FP32 tensors. The old map is never modified in place."""
    from scipy.spatial.transform import Rotation
    p = {k: v.to(device, copy=True) for k, v in vars(model.field).items()
         if k not in ("ids", "orientation")}
    q = Rotation.from_matrix(model.field.orientation.numpy()).as_quat()
    p["quat"] = torch.as_tensor(q[:, [3, 0, 1, 2]].copy(), dtype=torch.float32, device=device)
    return p


@torch.no_grad()
def snapshot(model, p, counts=None, *, fixed_rotation=False):
    from scipy.spatial.transform import Rotation
    out = copy(model)
    data = {k: v.detach().to("cpu", copy=True).contiguous() for k, v in p.items()}
    if not all(torch.isfinite(v).all() for v in data.values()):
        raise FloatingPointError("nonfinite map")
    quat = data.pop("quat").numpy()
    if fixed_rotation:
        data["orientation"] = model.field.orientation.clone()
    else:
        axes = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
        data["orientation"] = torch.from_numpy(axes.astype(np.float32))
    out.field = Gaussians(torch.arange(len(quat)), **data)
    out.counts = model.counts.copy() if counts is None else counts.copy()
    if out.counts.shape != (len(quat),):
        raise ValueError("missing counts for structural edits")
    return out


def render(p, cameras):
    """gsplat RGB and accumulated Z. Add half a pixel for gsplat conventions."""
    from gsplat import rasterization
    K = cameras.K.clone()
    K[:, :2, 2] += .5
    h, w = cameras.z.shape[-2:]
    output, alpha, _ = rasterization(
        p["center"], p["quat"], p["log_scale"].exp(), p["opacity_logit"].sigmoid(),
        p["rgb"], cameras.T, K, w, h, packed=False, eps2d=.09, near_plane=.05,
        render_mode="RGB+D", backgrounds=K.new_full((len(K), 3), .05))
    return output[..., :3], output[..., 3], alpha.squeeze(-1)


def ssim_loss(a, b):
    """Five-pixel box SSIM, full RGB, ignore the two-pixel incomplete border."""
    fields = torch.cat((a, b, a*a, b*b, a*b), -1).permute(0, 3, 1, 2)
    mu, nu, aa, bb, ab = F.avg_pool2d(fields, 5, 1).chunk(5, 1)
    luma = (2*mu*nu+.01**2)/(mu.square()+nu.square()+.01**2)
    cov = ab-mu*nu
    var = aa-mu.square()+bb-nu.square()
    return (1-(luma*((2*cov+.03**2)/(var+.03**2))).mean())*.5


def robust(x, delta):
    return torch.sqrt(x.square()+delta*delta)-delta


def average(value, mask):
    return (value*mask).sum()/mask.sum().clamp_min(1)


def surface_loss(z, estimate, seen):
    """Penalise local slope errors within a measured surface, never across it."""
    loss = 0.
    for axis in (1, 2):
        dz = z.diff(dim=axis)
        both = seen.narrow(axis, 0, dz.size(axis)) & seen.narrow(axis, 1, dz.size(axis))
        loss = loss+.5*average(robust(estimate.diff(dim=axis)-dz, .01), both & (dz.abs() < .05))
    return loss


@dataclass
class Evidence:
    support: torch.Tensor
    free: torch.Tensor
    occluded: torch.Tensor
    boundary: torch.Tensor
    recent: torch.Tensor

    @property
    def conflict(self):
        # A missing or closer measurement casts no vote against an old centre.
        return (self.free-.35*self.support).relu()/(1+self.free+.5*self.support)

    def take(self, idx):
        return Evidence(**{k: x[idx] for k, x in vars(self).items()})


@torch.no_grad()
def evidence(centers, window):
    """Project each centre into historical observations without N x N storage."""
    n = len(centers)
    support, free, hidden, boundary, recent = centers.new_zeros((5, n)).unbind()
    h, w = window.z.shape[-2:]
    for j, (T, K, depth) in enumerate(zip(window.T, window.K, window.z)):
        p = centers @ T[:3, :3].T+T[:3, 3]
        z = p[:, 2]
        uv = p[:, :2]/z[:, None].clamp_min(.05)*K.diagonal()[:2]+K[:2, 2]
        x, y = uv.round().long().unbind(-1)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > .05)
        x, y = x.clamp(0, w-1), y.clamp(0, h-1)
        d = depth[y, x]
        valid = inside & (d > .12) & (d < 8)
        tolerance = .02+.005*d.square()
        close = valid & ((z-d).abs() <= tolerance)
        support += close
        hidden += valid & (z > d+tolerance)
        # A 5x5 neighbourhood must be entirely valid and behind the point
        # to count as evidence for measured free space.
        low = -F.max_pool2d(-depth[None, None], 5, 1, 2)[0, 0, y, x]
        high = F.max_pool2d(depth[None, None], 5, 1, 2)[0, 0, y, x]
        free += valid & (z+.06+.005*d.square() < low)
        boundary += close & ((high-low > .08) | (low <= .12))
        if j >= len(window.T)-5:
            recent += inside
    return Evidence(support, free, hidden, boundary, recent)


@torch.no_grad()
def calibrate(p, evidence):
    """Soften recurrent free-space violations. Keep unseen points unchanged."""
    conflict = evidence.conflict
    edge = evidence.boundary/(1+evidence.support)
    p["opacity_logit"].sub_(5*conflict)
    p["log_scale"][:, :2].sub_((.12*edge+.28*conflict)[:, None])


def objective(p, prior, cameras, arm, support=None):
    rgb, moment, opacity = render(p, cameras)
    z = cameras.z
    valid = (z >= .12) & (z <= 8.)
    rgb_error = .8*robust(rgb-cameras.rgb, .01).mean()+.2*ssim_loss(rgb, cameras.rgb)
    loss = rgb_error
    if arm >= 2:
        loss = loss+.025*average((1-opacity).square(), valid)
        loss = loss+.00025*(p["opacity_logit"]-prior["opacity_logit"]).square().mean()
    if arm >= 3:
        loss = loss+.012*(p["log_scale"]-prior["log_scale"]).square().mean()
        loss = loss+.002*(p["quat"]-prior["quat"]).square().mean()
    if arm >= 4:
        # Moment normalization uses only opacity-supported rays. Missing
        # measurements have no depth loss; opacity is separately constrained.
        estimate = moment/opacity.clamp_min(.15)
        seen = valid & (opacity.detach() > .15)
        residual = estimate-z
        loss = loss+1.5*average(robust(residual, .02), seen)
        loss = loss+.4*surface_loss(z, estimate, seen)
        loss = loss+40*(p["center"]-prior["center"]).square().mean()
    if arm >= 5:
        if support is None:
            raise ValueError("visibility evidence required")
        loss = loss+.10*(support.conflict*p["opacity_logit"].sigmoid()).mean()
        loss = loss+.7*average(robust((-residual-.04).relu(), .01), seen)
        # Preserve colour of well-supported points across the window.
        confidence = (support.support/(support.support+support.free+1))[:, None]
        loss = loss+.04*(confidence*(p["rgb"]-prior["rgb"]).square()).mean()
    return loss


class WindowAdam:
    """D1-D7. Static topology for one solve. D6/D7 use precomputed edits."""

    def __init__(self, p, arm, support=None):
        if arm not in range(1, 8):
            raise ValueError("choose D1 through D7")
        if arm >= 5 and support is None:
            raise ValueError("support required")
        self.p, self.arm, self.support = p, arm, support
        if arm >= 5:
            calibrate(p, support)
        self.prior = {k: v.detach().clone() for k, v in p.items()}
        rates = {"rgb": (1, .025), "opacity_logit": (2, .08),
                 "quat": (3, .0125), "log_scale": (3, .035), "center": (4, .00075)}
        groups = [{"params": [p[k].requires_grad_()], "lr": rate}
                  for k, (first, rate) in rates.items() if arm >= first]
        self.active = (support.recent > 0) if arm == 7 else None
        self.opt = torch.optim.Adam(groups, eps=1.e-10)

    def step(self, cameras):
        self.opt.zero_grad(set_to_none=True)
        loss = objective(self.p, self.prior, cameras, self.arm, self.support)
        loss.backward()
        if self.active is not None:
            for x in self.p.values():
                if x.grad is not None:
                    x.grad.mul_(self.active.reshape(-1, *([1]*(x.ndim-1))))
        self.opt.step()
        self.constrain()
        return loss.detach()

    @torch.no_grad()
    def constrain(self):
        p = self.p
        p["rgb"].clamp_(0., 1.)
        if self.arm >= 2:
            p["opacity_logit"].clamp_(-6., 5.)
        if self.arm >= 3:
            p["quat"].copy_(F.normalize(p["quat"], dim=-1))
            ref = self.prior["log_scale"]
            p["log_scale"].clamp_(ref-.8, ref+.55)
        if self.arm >= 4:
            ref = self.prior["center"]
            p["center"].clamp_(ref-.012, ref+.012)
