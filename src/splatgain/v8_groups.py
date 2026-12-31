"""Map-to-sensor ray bundles shared by geometry, pooled and attention controls."""
import torch
from torch.nn.functional import normalize

WIDTH = 48
GROUP = 64


def proposals(t, k, z, rgb, budget):
    """Uniform public RGB-D proposals, kept separate from the initial Gaussian map."""
    fx, fy, cx, cy = k
    n, h, w = z.shape
    stride = max(3, int((h*w*n/(3.*budget))**.5))
    row, col = torch.meshgrid(torch.arange(2, h-2, stride, device=z.device),
                              torch.arange(2, w-2, stride, device=z.device), indexing="ij")
    d = z[:, row, col]
    j, a, b = torch.where((d >= 300) & (d <= 8000))
    pick = torch.linspace(0, len(j)-1, min(budget, len(j)), device=z.device).long()
    assert len(pick) > 0
    i = j[pick]
    x, y = col[a[pick], b[pick]], row[a[pick], b[pick]]
    ray = torch.stack([(x-cx)/fx, (y-cy)/fy, torch.ones_like(x)], 1)
    dist = z[i, y, x].float() * .001
    r = t[i, :3, :3]
    v = (r @ ray[..., None]).squeeze(2)
    def diff(dx, dy):
        return (z[i, y+dy, x+dx]-z[i, y-dy, x-dx]).float() * .001
    dz = torch.stack([diff(2, 0), diff(0, 2)], 1)
    keep = dz.abs().amax(1) < (.035 + .018*dist)
    grad = -dz * z.new_tensor([fx, fy], dtype=dist.dtype) / (4.*dist[:, None])
    grad = grad * keep[:, None]
    normal = torch.cat([grad, 1.-(grad*ray[:, :2]).sum(1, keepdim=True)], 1)
    normal = normalize((r @ normal[..., None]).squeeze(-1), dim=1)
    normal = torch.where(normal[:, 2:] < 0, -normal, normal)
    nx, ny, nz = normal.unbind(-1)
    g = dist.new_zeros((len(i), 14))
    g[:, :3] = v * dist[:, None] + t[i, :3, 3]
    g[:, 3:7] = normalize(torch.stack([1.+nz, -ny, nx, torch.zeros_like(nx)], 1), dim=1)
    g[:, 7:9] = ((.006 + .48*stride*dist / fx).clamp(.004, .09))[:, None]
    g[:, 9] = g[:, 7] * .2
    g[:, 10] = .63
    g[:, 11:] = rgb[i, y, x].float() / 255.
    return g


def descriptor(g, e):
    w, x, y, z = g[:, 3:7].T
    normal = torch.stack([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)], 1)
    return torch.cat([g[:, 11:14], g[:, 10:11], (g[:, 7:10]*35).log1p(), normal,
                      e[:, :3].asinh()*.5, e[:, 3:6], (e[:, 6:9]/.04).asinh(), e[:, 13:14]*5], 1)


def representative(g, pose, k, h, w, tile):
    """One actual centre per image tile, selected without the measured depth."""
    fx, fy, cx, cy = k
    X = (g[:, :3] - pose[:3, 3]) @ pose[:3, :3]
    z = X[:, 2]
    u = fx*X[:, 0]/z.clamp_min(.1) + cx
    v = fy*X[:, 1]/z.clamp_min(.1) + cy
    cols, rows = w//tile, h//tile
    valid = (z >= .25) & (z <= 8.5) & (u >= 0) & (u < cols*tile) & (v >= 0) & (v < rows*tile)
    cell = (v.long()//tile * cols + u.long()//tile).clamp(0, rows*cols-1)
    dist = (u.remainder(tile)-tile*.5).square() + (v.remainder(tile)-tile*.5).square()
    criterion = (z + .008*dist + .15*(1.-g[:, 10])).masked_fill(~valid, torch.inf)
    best = z.new_full((rows*cols,), torch.inf).scatter_reduce_(0, cell, criterion, "amin")
    ids = torch.arange(len(z), device=z.device)
    first = torch.full_like(best, len(z), dtype=torch.long).scatter_reduce_(
        0, cell, torch.where(criterion == best[cell], ids, len(z)), "amin")
    return first.clamp_max(len(z)-1), best.isfinite(), torch.stack([u, v, z], 1)


def pack(g0, g1, e0, e1, t, k, z, rgb, *, tile=8, cap=0):
    """A group contains rays from the same camera. Padded rays are never introduced."""
    n, h, w = z.shape
    fx, fy, cx, cy = k
    if (e0 is None) != (e1 is None):
        raise ValueError("defer either both evidence streams or neither")
    if e0 is not None:
        f0, f1 = descriptor(g0, e0), descriptor(g1, e1)
    bundles = []
    gen = torch.Generator(device=z.device).manual_seed(529)
    for i in range(n):
        a, m, p = representative(g0, t[i], k, h, w, tile)
        b, v, q = representative(g1, t[i], k, h, w, tile)
        rays = (p[a, :2] + q[b, :2])*.5
        x = rays[:, 0].round().long().clamp(2, w-3)
        y = rays[:, 1].round().long().clamp(2, h-3)
        obs = z[i, y, x].float() * .001
        ix, = torch.where(m & v & (obs >= .30) & (obs <= 8.))
        count = len(ix)//GROUP
        if cap:
            count = min(cap, count)
        if not count:
            continue
        # Disperse rays across the frame to constrain the shared motion.
        ix = ix[torch.randperm(len(ix), generator=gen, device=z.device)[:count*GROUP]]
        a, b, x, y, obs = (h0[ix] for h0 in (a, b, x, y, obs))
        d0, d1 = p[a, 2], q[b, 2]
        col = rgb[i, y, x].float() / 255.
        delta = torch.stack([z[i,y,x+1]-z[i,y,x-1], z[i,y+1,x]-z[i,y-1,x]], 1).float()*.0005
        ray = torch.stack([(x-cx)/fx, (y-cy)/fy, torch.ones_like(obs)], 1)
        slope = (-delta * obs.new_tensor([fx, fy]) / d0[:, None]).clamp(-2., 2.)
        slope *= (delta.abs().amax(1) < .045)[:, None]
        # The normal satisfies n dot ray = 1. The twist uses 4 cm and .02 rad units.
        normal = torch.cat([slope, 1. - (slope*ray[:, :2]).sum(1, keepdim=True)], 1)
        jac = torch.cat([normal*.04, torch.linalg.cross(ray*d0[:, None], normal)*.02], 1)/.06
        f = torch.cat([d0[:, None]/4., col, (p[a, :2]-q[b, :2])/tile, slope*.5], 1)
        if e0 is not None:
            f = torch.cat([f0[a], f1[b], f], 1)
            assert f.shape[1] == WIDTH
        bundle = dict(x=f, r=((obs-d0)/.06).clamp(-10, 10), j=jac,
                      b=((d1-d0)/.06).clamp(-10, 10), ids=torch.stack([a, b], 1),
                      direction=ray @ t[i, :3, :3].T, camera=torch.full_like(a, i))
        bundles.append({k: val.reshape(count, GROUP, *val.shape[1:]) for k, val in bundle.items()})
    if not bundles:
        raise RuntimeError("no complete camera groups")
    packed = {k: torch.cat([b[k] for b in bundles]) for k in bundles[0]}
    assert torch.all(packed["camera"] == packed["camera"][:, :1]) and torch.isfinite(packed["x"]).all()
    return packed
