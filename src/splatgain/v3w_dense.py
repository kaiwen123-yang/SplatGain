"""Sensor-only ray packets and learned Schur updates for a persistent Gaussian field.

Coordinates use T_wc, depth in metres and RGB in [0,1]. The four sources are
strict predecessors. Only the experiment's readout process may use queries.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from .v3w_solve import eliminate


def transform(points, pose):
    return points @ pose[..., :3,:3].transpose(-1,-2) + pose[...,None,:3,3]


def tiles(x):
    b,n,c = x.shape
    assert n == 19200
    return x.reshape(b,12,10,16,10,c).transpose(2,3).reshape(b,192,100,c)


def raster(x):
    return x.reshape(len(x),12,16,10,10,-1).transpose(2,3).reshape(len(x),19200,-1)


def sources(T):
    """Three recent observations plus the closest old camera at least 12 writes back."""
    n = len(T)
    t = torch.arange(n,device=T.device)
    distance = torch.cdist(T[:,:3,3],T[:,:3,3]) + 1.5*(1-T[:,:3,2]@T[:,:3,2].T)
    distance = distance.masked_fill(t[None] > t[:,None]-12, torch.inf)
    val, old = distance.min(1)
    old = torch.where(val < 2.5,old,-1)
    return torch.stack([t-1,t-3,t-7,old],1)


@dataclass
class Observations:
    T: torch.Tensor
    inv: torch.Tensor
    K: torch.Tensor
    depth: torch.Tensor
    valid: torch.Tensor
    rgb: torch.Tensor
    xyz: torch.Tensor
    normal: torch.Tensor
    smooth: torch.Tensor
    edge: torch.Tensor
    rays: torch.Tensor
    history: torch.Tensor


def pack(depth, rgb, T, K):
    if depth.shape[1:]!=(120,160) or rgb.shape!=(*depth.shape,3):
        raise ValueError("expected paired 160 x 120 images")
    if K.shape != (3,3) or T.shape != (len(depth),4,4):
        raise ValueError("invalid intrinsics or trajectory")
    valid = (depth>=.30)&(depth<=8.)&depth.isfinite()
    d = torch.where(valid,depth,0.)
    yy,xx = torch.meshgrid(torch.arange(120,device=d.device),torch.arange(160,device=d.device),indexing="ij")
    rays = torch.stack(((xx-K[0,2])/K[0,0], (yy-K[1,2])/K[1,1], torch.ones_like(xx)),2)
    p = rays*d[...,None]
    u = p.roll(-1,2)-p.roll(1,2)
    v = p.roll(-1,1)-p.roll(1,1)
    n = F.normalize(torch.cross(u,v,dim=-1),dim=-1)
    hi = F.max_pool2d(d,3,1,1)
    lo = -F.max_pool2d(-d,3,1,1)
    smooth = valid & (lo>0.) & ((hi-lo)<.04+.03*d)
    smooth &= (xx>0)&(xx<159)&(yy>0)&(yy<119)&((n*rays).sum(-1)>.15)
    edge = (hi-lo).clamp(0.,.3)/.3
    fallback = torch.zeros_like(n)
    fallback[...,2] = 1
    n = torch.where(smooth[...,None],n,fallback)
    return Observations(T,torch.linalg.inv(T),K,d.flatten(1),valid.flatten(1),rgb.flatten(1,2),
                        p.flatten(1,2),n.flatten(1,2),smooth.flatten(1),edge.flatten(1),
                        rays.flatten(0,1),sources(T))


def packet(root, ii):
    """Prepare normal residuals. Store directional conflict separately from unknown depth."""
    refs = root.history[ii]
    idx = refs.clamp_min(0)
    trans = root.inv[idx] @ root.T[ii,None]
    q = root.xyz[ii]
    n = root.normal[ii]
    p = transform(q[:,None],trans)
    xy = p[...,:2]/p[...,2:].clamp_min(.1)
    pix = (xy*root.K.diagonal()[:2]+root.K[:2,2]).round().long()
    x,y = pix.unbind(-1)
    valid = (refs[...,None]>=0)&(p[...,2]>.1)&(x>=0)&(x<160)&(y>=0)&(y<120)&root.valid[ii,None]
    linear = (y*160+x).clamp(0,19199)
    ids = (idx[:,:,None]*19200+linear).transpose(1,2)
    nz = root.depth.flatten()[ids]
    valid = valid.transpose(1,2)&(nz>0.)
    dz = nz - p[...,2].transpose(1,2)
    tol = (.025+.009*q[...,2]**2).clamp_max(.15)
    old = root.xyz.view(-1,3)[ids.transpose(1,2)]
    original = transform(old,root.inv[ii,None]@root.T[idx])
    diff = original.transpose(1,2)-q[:,:,None,:]
    err = (diff*n[:,:,None]).sum(-1)
    rgb = root.rgb[ii]
    rgb_prev = root.rgb.view(-1,3)[ids]
    dc = (rgb_prev-rgb[:,:,None]).abs().mean(-1)
    prev_n = root.normal.reshape(-1,3)[ids.transpose(1,2)] @ trans[...,:3,:3]
    align = (prev_n.transpose(1,2)*n[:,:,None]).sum(-1).abs().clamp_max(1.)
    both = root.smooth[ii,:,None]&root.smooth.flatten()[ids]
    ratio = dz/tol[...,None]
    # No hard linking of a nearer occluder to a hidden layer.
    gate = valid & (ratio.abs()<=2.) & (dc<.36)
    loss = (err/tol[...,None]).square()+.15*(dc/.12).square()
    surface = torch.where(both, .25+.75*align.square(),.55)
    weight = surface*torch.exp(-.5*loss)*gate
    jac = torch.cat((n, torch.cross(q,n,dim=-1)),-1)
    prior = torch.stack((ratio.clamp(-3,3)/3.,dc,align,valid.float(),weight),-1)
    prior = torch.where(valid[...,None],prior,0.)
    bit = root.valid[ii].float()
    feat = torch.cat((root.rays[None,:,:2].expand(len(q),-1,-1), q[...,2:]/4.,n,rgb,bit[...,None],
                      root.smooth[ii].float()[...,None],root.edge[ii,:,None],prior.flatten(2)),2)
    assert feat.shape[-1]==32
    return dict(x=feat*bit[...,None],J=jac,err=err,prior=weight,ids=ids,color=rgb,old_rgb=rgb_prev,
                q=q,normal=n,visible=bit,edge=root.edge[ii],T=root.T[ii],tol=tol)


def fit(p, pred, pose, *, camera=True):
    # Keep six camera units comparable. Pose rotation is in radians.
    u = torch.tanh(pred)
    w = p["prior"] * (1.7*u[...,:4]).exp()
    birth = (1.6*u[...,4]).exp()
    tie = 1.8*(1.6*u[...,5]).exp()
    d = torch.cat([pose.new_ones(3),pose.new_full((3,),6.)])
    prior = p["visible"].sum(1).clamp_min(1.)[:,None]
    diagonal = .22*prior*d*(1.4*torch.tanh(pose)).exp()
    twist, old, incoming, precision = eliminate(p["J"],p["err"],w,birth,tie,diagonal,camera)
    return dict(twist=twist, old=old, incoming=incoming, precision=precision,
                mass=w.sum(-1),weight=w, birth=birth, tie=tie, channels=u)


def solve_packet(p, net=None, *, camera=True):
    if net is None:
        zero = p["x"].new_zeros((*p["x"].shape[:2],11))
        return fit(p,zero,zero[:,0,:6],camera=camera)
    z,local = net.tokens(tiles(p["x"]))
    raw, pose = net.heads_at(z,local,0)
    a = fit(p,raster(raw),pose,camera=camera)
    change = (p["J"]*a["twist"][:,None]).sum(-1)
    flux = torch.stack([a["old"], a["incoming"], change, a["old"]-a["incoming"]-change,
                        a["precision"]*.02],-1)
    cells = tiles(flux*50.)
    msg = torch.cat([cells.mean(2),cells.abs().amax(2),
                     50.*a["twist"][:,None].expand(-1,192,-1)],2)
    state = net.finish(z,torch.cat([msg,msg.mean(1,keepdim=True)],1))
    now, pose2 = net.heads_at(state,local,1)
    return fit(p, raster(raw+now), pose+pose2,camera=camera)


def points(p, result, *, simple=False):
    """Output new field, and source-addressed updates to older evidence."""
    y = result
    code = y["channels"]
    twist = y["twist"]
    T = p["T"]
    n = p["normal"]
    q = p["q"]
    xyz = q + twist[:,None,:3] + torch.cross(twist[:,None,3:].expand_as(q),q,dim=-1) + y["incoming"][...,None]*n
    v = y["weight"]
    avg = y["mass"].clamp_min(1.e-8)
    old_mean = (v*p["err"]).sum(-1)/avg
    old_delta = (y["old"]-old_mean)[...,None] * n
    old_shift = old_delta @ T[:,:3,:3].transpose(1,2)
    rgb_prior = (1.5*code[...,6]).exp()
    rgb = ((p["old_rgb"]*v[...,None]).sum(2)+p["color"]*rgb_prior[...,None])/(y["mass"]+rgb_prior)[...,None]
    # Thickness integrates overlapping support. The intact anchor remains a fallback.
    alpha = (1.45 + 2.2*code[...,7] - .4*torch.log1p(y["mass"])).sigmoid()
    width = (.66*(.55*code[...,8]).exp()).clamp(.32,1.4)
    axial = .2*(.65*code[...,9]).exp()
    share = v/avg[...,None]*(1.4*code[...,10]).exp()[...,None]
    if simple:
        xyz,rgb,alpha = q,p["color"],torch.full_like(alpha,.8)
        old_shift,share = torch.zeros_like(old_shift),torch.zeros_like(share)
    return dict(center=transform(xyz,T),rgb=rgb,alpha=alpha,width=width,axial=axial,
                normal=n@T[:,:3,:3].transpose(1,2),ids=p["ids"],change=old_shift,share=share,
                valid=p["visible"].bool(),mass=y["mass"],twist=twist)
