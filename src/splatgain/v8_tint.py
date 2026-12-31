"""Conditional colour correction on a fixed optical transport; positions never enter the update."""
import torch
from .v8_profiles import resolve


def raster(g, coeff, view, K, h, w):
    import gsplat
    out, alpha, _ = gsplat.rasterization(
        g[:, :3].contiguous(),g[:, 3:7].contiguous(),g[:, 7:10].contiguous(),
        g[:, 10].contiguous(),coeff,view.contiguous(),K[None].repeat(len(view),1,1),
        w,h,packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED",
        backgrounds=g.new_full((len(view),4),.05))
    a = alpha[...,0].detach()
    z = torch.where(a>=.5,out[...,4].detach(),0.).double()
    return z,out[...,:4],a


def correct(clouds, t, k, z, rgb, *, step=4, anchored=True, mode="near", batch=4):
    """One global update per pass, with the same masks throughout each linear solve."""
    assert len(clouds)==(2 if mode=="pair" else 3)
    intrinsic = t.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    inv = torch.linalg.inv(t)
    h,w = z.shape[1:]
    initial = [v[:,11:].clone()for v in clouds]
    colors = [torch.cat([c,torch.zeros_like(c[:,:1])],1) for c in initial]
    for j in range(step):
        coeff = [v.detach().requires_grad_(True) for v in colors]
        update = [torch.zeros_like(v)for v in colors]
        stats = z.new_zeros(3,dtype=torch.float64)
        for i in range(0,len(t),batch):
            ix = slice(i,i+batch)
            fields = [raster(g,a,inv[ix],intrinsic,h,w) for g,a in zip(clouds,coeff,strict=True)]
            if mode=="pair":
                z0, c0, a0 = fields[0]
                z1, c1, a1 = fields[1]
                active = a1 >= .5
                depth = torch.where(active,z1,torch.where(a0>=.5,z0,0.))
                clear = (c1-.05*(1.-a1[...,None]))/a1[...,None].clamp_min(.5)
                c = torch.where(active[...,None],torch.lerp(c0,clear,.35),c0)
            else:
                depth,c = resolve(*fields,mode)
            with torch.no_grad():
                e = rgb[ix].float()/255.-c[...,:3]
                d = z[ix].float()*.001
                weight = torch.ones_like(d)
                if anchored:
                    gap = (depth.float()-d).abs()
                    agree = 1./(1.+(gap/.08).square())
                    weight = torch.where(d>=.30,.12+.88*agree,.24)
                signal = torch.cat([e,torch.ones_like(d[...,None])],-1)*weight[...,None]
                stats += torch.stack([e.square().sum(dtype=torch.float64),
                                      (e.square()*weight[...,None]).sum(dtype=torch.float64),
                                      weight.sum(dtype=torch.float64)*3])
            grad = torch.autograd.grad(c,coeff,grad_outputs=signal)
            for total,delta in zip(update,grad,strict=True):
                total.add_(delta)
        with torch.no_grad():
            for old,now,change in zip(initial,colors,update,strict=True):
                den = change[:,3:4]
                assert torch.isfinite(change).all() and (den>=0).all()
                lam = (.08 if anchored else .005)*den+.025
                direction = (change[:,:3]+lam*(old-now[:,:3]))/(den+lam)
                now[:,:3] = (now[:,:3]+.95*direction).clamp(0.,1.)
            yield j+1,[v[:,:3].clone()for v in colors],stats.tolist()
