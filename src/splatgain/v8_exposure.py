"""Transport the *measured* effect of choosing a surface back to its visible 3D support."""
import torch
from splatgain.v7_observe import render


def utility(depth, d):
    """Continuous utility and two accuracy bands. The surface is assumed to be exposed."""
    e = (depth-d).abs()
    return (.55*(e <= .10) + .2*(e <= .02) + .25 / (1. + (e/.10)**2)
            - .15*(depth < d-.10) - .08*(depth > d+.10))


def votes(old, new, obs, rgb, rays):
    z, a = old
    zn, cn, an = new
    good = (obs >= .3) & (obs <= 8.)
    use = good & (an >= .25)
    old_reward = torch.where(a >= .5, utility(z, obs), -.25)
    delta = (utility(zn, obs) - old_reward) * use
    residual = obs-zn
    scale = (.025 + .005*obs.square()).clamp(.03, .14)
    near = use * (1./(1.+(residual/scale)**2)) * (residual.abs() < .24)
    shift = near * residual
    correction = rgb-cn
    # Shape and position changes are bounded; occluded points do not receive a
    # displacement or colour update from a different visible surface.
    return torch.cat([torch.stack([delta.relu(), (-delta).relu(), use, near], -1),
                      shift[..., None]*rays, near[..., None]*correction,
                      torch.stack([use & (zn < obs-.10), use & (zn > obs+.10),
                                   use & (old_reward >= .55), use & (a < .5),
                                   use & (residual.abs() <= .10)], -1)], -1)


def projection(g, views, K, h, w):
    """Differentiate only the linear coefficients. Return the unnormalized colour transport."""
    import gsplat
    x = g.new_zeros((len(g), 15))
    x[:, :3] = g[:, 11:14]
    x.requires_grad_(True)
    out, alpha, _ = gsplat.rasterization(
        g[:, :3].contiguous(), g[:, 3:7].contiguous(), g[:, 7:10].contiguous(),
        g[:, 10].contiguous(), x, views.contiguous(), K[None].repeat(len(views), 1, 1), w, h,
        packed=False, eps2d=.09, near_plane=.05, render_mode="RGB+ED")
    return out, alpha[..., 0], x


def gather(pair, t, k, z, rgb, ids, batch=4):
    """One data pass. A renderer input coefficient has derivative equal to its visibility."""
    fx, fy, cx, cy = k
    K = t.new_tensor([[fx, 0, cx+.5], [0, fy, cy+.5], [0, 0, 1.]])
    h, w = z.shape[1:]
    sy, sx = torch.meshgrid(torch.arange(h, device=t.device), torch.arange(w, device=t.device), indexing="ij")
    ray = torch.stack([(sx-cx)/fx, (sy-cy)/fy, torch.ones_like(sx)], 2)
    total = pair[1].new_zeros((len(pair[1]), 15))
    meta = total.new_zeros(7, dtype=torch.float64)
    for subset in ids.split(batch):
        V = torch.linalg.inv(t[subset])
        prev, alpha, _ = render(pair[0], V, K, h, w)
        pic, a, coeff = projection(pair[1], V, K, h, w)
        with torch.no_grad():
            d = z[subset].float() * .001
            rays = (ray.reshape(-1, 3) @ t[subset, :3, :3].transpose(1, 2)).view(len(subset), h, w, 3)
            c = pic[..., :3] / a[..., None].clamp_min(.25)
            val = votes((prev[..., 3], alpha[..., 0]), (pic[..., -1], c, a),
                        d, rgb[subset].float()/255., rays)
            old, new = prev[..., 3], pic[..., -1]
            valid = (d >= .3) & (d <= 8.)
            before = valid & (alpha[..., 0] >= .5) & ((old-d).abs() <= .1)
            after = valid & (a >= .5) & ((new-d).abs() <= .1)
            switch = a >= .5
            meta += torch.stack([valid.sum(), before.sum(), after.sum(), (valid & switch).sum(),
                                 (valid & switch & before & ~after).sum(), (valid & ~before & after).sum(),
                                 (valid & switch & (new < d-.10)).sum()])
        # Differentiate linear channels only. The votes are treated as fixed test signals.
        weight, = torch.autograd.grad(pic[..., :15], coeff, grad_outputs=val)
        total += weight
    assert torch.isfinite(total).all() and (total[:, :4] >= 0).all()
    return total, meta


def revise(g, total, kind):
    """Return actual Gaussian parameters. No per-ray auxiliary map survives export."""
    plus, minus, use, good = total[:, :4].T
    h = g.clone()
    contrast = (plus-minus) / (plus+minus+.04*use+1.)
    observed = use > 1.
    if kind == "remove":
        accept = observed & (contrast > 0)
        h[:, 10] *= accept
        return h
    if kind not in ("shape", "geometry", "combined"):
        raise ValueError(kind)
    # Shrink harmful footprints first. Reduce their opacity only with opposing evidence.
    quality = .5+.5*contrast
    h[:, 7:9] *= torch.where(observed, .50+.74*quality, .75)[:, None]
    h[:, 10] *= torch.where(observed, (.86+.66*contrast).clamp(.1, 1.10), .65)
    if kind != "shape":
        delta = total[:, 4:7]/(good+3.)[:, None]
        h[:, :3] += delta * (.035 / delta.norm(dim=1).clamp_min(.035))[:, None]
    if kind == "combined":
        color = total[:, 7:10]/(good+4.)[:, None]
        h[:, 11:] = (g[:, 11:] + .75*color.clamp(-.25,.25)).clamp(0., 1.)
    h[:, 10].clamp_(0., 1.)
    return h
