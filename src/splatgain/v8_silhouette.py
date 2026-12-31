"""Optimize only the foreground over a measured support plane, without object masks."""
import torch
from torch.nn import functional as F
from .v7_observe import render
from .v8_optics import surface_cost


def targets(st, signal, color):
    above = st["domain"] & (st["loc"][..., 2] > .020)
    # Restrict supervision to a neighbourhood of actually observed raised surfaces.
    band = F.max_pool2d(above[:,None].float(),17,1,8)[:,0]>0.
    known_back = st["on"] & ~above
    photo_valid = st["possible"] & band
    measured = (above | known_back) & band
    # Missing depth alone neither removes a surface nor creates a positive.
    floor = st["grid"][st["projected"]]
    return dict(above=above, stored=measured, support=known_back & band, rgb=color.float()/255.,
                cue=signal, depth=st["depth"], floor=floor, photo=photo_valid)


def draw_loss(pic, alpha, ref, mode):
    d = ref["depth"]
    fg = ref["above"]
    signal = ref["cue"]
    region = ref["stored"]
    mask = fg.float()
    if mode == "outline":
        # A thin, high-contrast cue at the projected centre can provide positive
        # evidence even at a depth hole. Background negatives require measured depth.
        mask = mask * (.12 + .88*signal)
        fill = ref["photo"] & ~region & (signal>.82)
        mask = torch.where(fill, signal, mask)
        region = region | fill
    elif mode != "range":
        raise ValueError(mode)
    a = alpha[...,0]
    err = (a-mask).square()
    denom = region.sum().clamp_min(1)
    occupancy = (err*region).sum()/denom
    correct = surface_cost(pic[...,3],d)
    shape = (correct * fg * a.detach() * mask).sum()/denom
    # Unpremultiply the constant canvas and evaluate the observed foreground over the plane.
    comp = pic[...,:3] + (1.-a[...,None])*(ref["floor"]-.05)
    delta = (comp - ref["rgb"]).abs().mean(-1)
    photo = (delta * ref["photo"]).sum() / ref["photo"].sum().clamp_min(1)
    return occupancy + .35*shape + (1.5*photo if mode=="outline" else 0.), occupancy, shape, photo


def edit(g, parameter):
    d = torch.tanh(parameter)
    position = g[:,:3] + .013*d[:,:3]
    scale = g[:,7:10] * torch.exp(.92*d[:,3:6])
    opacity = (g[:,10:11] + .65*d[:,6:7]).clamp(.002,.998)
    color = (g[:,11:] + .26*d[:,7:10]).clamp(0.,1.)
    return torch.cat([position,g[:,3:7],scale,opacity,color],1)


def optimize(g,t,k,truth,mode,steps=(24,96,288)):
    assert mode in ("range","outline")
    count = int((g[:,10]>0).sum())
    assert count>0 and (g[:count,10]>0).all()
    original = g[:count]
    param = torch.nn.Parameter(g.new_zeros((count,10)))
    optimizer = torch.optim.Adam([param],lr=.045,eps=1.e-9,fused=True)
    K = t.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    V = torch.linalg.inv(t)
    generator = torch.Generator(device=t.device).manual_seed(894)
    ids = torch.cat([torch.randperm(len(t),generator=generator,device=t.device)
                     for _ in range(3*steps[-1]//len(t)+1)])
    history = []
    for j in range(1,steps[-1]+1):
        if j in (97,193):
            optimizer.param_groups[0]["lr"] *= .5
        idx = ids[3*j-3:3*j]
        optimizer.zero_grad(set_to_none=True)
        field = edit(original,param)
        pic,opacity,_ = render(field,V[idx],K,*truth["depth"].shape[1:])
        data = {k:v[idx]for k,v in truth.items()}
        loss, pressure, shape, rgb = draw_loss(pic,opacity,data,mode)
        value = loss + .001*param.square().mean()
        value.backward()
        optimizer.step()
        history.append(torch.stack([loss,pressure,shape,rgb]).detach())
        if j in steps:
            with torch.no_grad():
                q = torch.cat([edit(original,param),g[count:]])
                h = torch.stack(history)
                assert torch.isfinite(q).all() and torch.isfinite(h).all()
                yield j,q,h.mean(0).tolist()
            history.clear()
