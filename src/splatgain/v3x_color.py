"""Fixed geometry colour adaptation with a diagonal upper model and a fourth VJP channel."""
import torch


def robust(delta, scale):
    energy = delta.square().sum(-1)
    if scale is None:
        return .5*energy,torch.ones_like(energy)
    t = torch.sqrt(1.+energy/(scale**2))
    return scale**2*(t-1.),1./t


def update(rgb, original, grad, curvature, strength):
    """Exact constrained diagonal minimizer, not component-wise independent residuals."""
    return (rgb-(grad+strength*(rgb-original))/(curvature[...,None]+strength)).clamp(0.,1.)


def dense_step(W, prior, rgb, obs, weight, background, scale=.18, strength=.025):
    # Dense unit-test reference. Production does not construct a per-pixel matrix.
    residual = W@rgb+background-obs
    _,factor = robust(residual, scale)
    rho = weight*factor
    return update(rgb,prior,W.T@(rho[:,None]*residual),W.T@rho,strength)


def stats(field, rgb, sensors, ids, *, robust_scale=.18, mode="depth", batch=3):
    """Compute the gradient and row-sum bound by differentiating RGB plus a dummy channel."""
    import gsplat
    color = torch.cat((rgb,torch.zeros_like(rgb[:,:1])),dim=-1).contiguous().detach().requires_grad_(True)
    center,rotation,scale,alpha = [v.contiguous() for v in (field[:,:3],field[:,3:7],field[:,7:10],field[:,10])]
    K = sensors.K.clone()
    K[:2,2] += .5
    g = torch.zeros_like(color)
    value = g.new_zeros((),dtype=torch.float64)
    for j in range(0,len(ids),batch):
        chunk = ids[j:j+batch]
        background = K.new_tensor([.05,.05,.05,0.])[None].expand(len(chunk),4).contiguous()
        with torch.enable_grad():
            raster, opacity, _ = gsplat.rasterization(
                center, rotation, scale, alpha, color, sensors.inv[chunk].contiguous(),
                K[None].expand(len(chunk),3,3).contiguous(), 160,120,
                packed=False,eps2d=.09/16.,near_plane=.05,render_mode="RGB+ED",backgrounds=background)
        pred = raster.detach().reshape(len(chunk),-1,5)
        residual = pred[...,:3]-sensors.rgb[chunk]
        cost, robust_weight = robust(residual,robust_scale)
        z = sensors.depth[chunk]
        valid = sensors.valid[chunk]
        if mode=="depth":
            zerr = (pred[...,4]-z).abs()
            rho = torch.where(valid,.07+.93*torch.exp(-.5*(zerr/(.04+.012*z.square()))**2),.12)
        elif mode=="uniform":
            rho = torch.ones_like(z)
        else:
            raise ValueError(mode)
        value += (cost*rho).sum(dtype=torch.float64)
        w = (robust_weight*rho)[...,None]
        # dL/dc and diag(W^T rho 1) are accumulated by the very same splat weights.
        vector = torch.cat((w*residual,w,torch.zeros_like(w)),dim=-1).view_as(raster)
        grad, = torch.autograd.grad(raster,color,grad_outputs=vector)
        g.add_(grad.detach())
    return value,g[:,:3],g[:,3]


def refine(field, sensors, *, steps=3, strength=.025, robust_scale=.18, mode="depth", batch=3):
    if steps<1 or strength<=0.:
        raise ValueError("need an iteration and a positive anchor precision")
    original = field[:,11:14].contiguous().detach()
    rgb = original
    ids = torch.arange(len(sensors.T),device=field.device)
    records = []
    for iteration in range(steps+1):
        f,gradient,denom = stats(field,rgb,sensors,ids,robust_scale=robust_scale,mode=mode,batch=batch)
        score = float(f+.5*strength*(rgb-original).square().sum(dtype=torch.float64))
        if not torch.isfinite(gradient).all() or not torch.isfinite(denom).all() or (denom<0.).any():
            raise ValueError("bad derivative")
        if records and score>records[-1]["objective"]+max(1.e-5,1.e-6*abs(score)):
            raise ValueError(("increased camera objective",records[-1]["objective"],score))
        records.append(dict(iteration=iteration,objective=score,observed=int((denom>0).sum()),
                            rgb_change=float((rgb-original).abs().mean())))
        if iteration<steps:
            rgb = update(rgb,original,gradient,denom,strength)
    return torch.cat((field[:,:11],rgb),1),records
