"""Block-deleted camera response for predicting how to modify a Gaussian layer."""
import torch
from torch import nn

from .v3w_solve import RaySolver
from .v3w_dense import fit,tiles,raster


def excluded(J, weight, mean, diagonal, group):
    """Delete one disjoint row block at a time without building an inverse."""
    b,n,_ = J.shape
    if n % group or weight.shape!=(b,n) or mean.shape!=(b,n):
        raise ValueError("invalid partition")
    q = n//group
    M = J.reshape(b,q,group,6)
    W = weight.reshape(b,q,group)
    Z = mean.reshape(b,q,group)
    weighted = M.transpose(-2,-1)*W[:,:,None,:]
    H = weighted@M
    F = weighted@Z[...,None]
    lhs = torch.diag_embed(diagonal)[:,None] + H.sum(1,keepdim=True)-H
    rhs = F.sum(1,keepdim=True)-F
    # The positive camera prior remains in every deletion.
    return torch.linalg.solve_ex(lhs,rhs,check_errors=False)[0][...,0]


def feedback(p,y,pose):
    J, weight, twist = p["J"],y["weight"],y["twist"]
    prec = y["precision"]
    mean = (weight*p["err"]).sum(-1)/y["mass"].clamp_min(1.e-8)
    d = torch.cat([pose.new_ones(3),pose.new_full((3,),6.)])
    diag = .22*p["visible"].sum(1).clamp_min(1.)[:,None]*d*torch.exp(1.4*pose.tanh())
    tiled = tiles(J)
    mass = tiles(prec[...,None])
    z = tiles(mean[...,None])
    cross = excluded(tiled.flatten(1,2),mass.flatten(1),z.flatten(1),diag,100)
    full = (tiled*twist[:,None,None]).sum(-1)
    withheld = (tiled*cross[:,:,None]).sum(-1)
    shared = full-withheld
    # Observed disagreement after deleting the current tile is not a future label.
    left = z[...,0]-withheld
    residual = z[...,0]-full
    volume = (weight*(p["err"]-mean[...,None]).square()).sum(-1)
    scatter = torch.sqrt(1.e-10+volume/y["mass"].clamp_min(1.e-8))
    channels = torch.stack((full,withheld,shared,left,residual,left.abs()-residual.abs(),
                            shared.abs(),(left*shared).sign()*shared.abs()),-1)
    physical = torch.stack((y["old"],y["incoming"],mean,scatter,.02*prec,
                           y["old"]-y["incoming"],.015*y["mass"],p["tol"]),-1)
    scales = channels.new_tensor([.002,.002,.0002,.012,.012,.0002,.0002,.0002])
    active = (mass>0).to(channels.dtype)
    feature = torch.cat(((channels/scales).asinh(),(tiles(physical)/.01).asinh()),-1)*active
    context = torch.cat((feature.mean(2),feature[...,:8].abs().amax(2)),dim=-1)
    return feature,context


class Influence(RaySolver):
    """The same observations, costs and initialization across communication variants."""
    def __init__(self,kind="attention",width=768,heads=12):
        super().__init__(kind,width,heads)
        self.message = nn.Sequential(nn.Linear(24,width),nn.LayerNorm(width))
        self.routed = nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,32))
        self.coverage = nn.Linear(3,32,bias=False)
        self.place = nn.Linear(6,width,bias=False)

    def forward(self,p,domain,*,intervene="none",camera=True):
        if intervene not in ("none","blind","shift"):
            raise ValueError("invalid intervention")
        z,local = self.tokens(tiles(p["x"]))
        # Coverage is identical for all providers and comes from the analytic support pass.
        x = tiles(domain)
        local = local + self.coverage(x)
        context = self.place(torch.cat((x.mean(2),x.amax(2)),2))
        z = z+torch.cat([context,context.mean(1,keepdim=True)],1)
        raw,pose = self.heads_at(z,local,0)
        initial = fit(p,raster(raw),pose,camera=camera)
        feat,stats = feedback(p,initial,pose)
        if self.kind=="external" or intervene=="blind":
            feat,stats = torch.zeros_like(feat),torch.zeros_like(stats)
        if intervene=="shift":
            feat,stats = feat.roll(37,1),stats.roll(37,1)
        # Spatial and global summaries see agreement and the deleted-block response.
        info = torch.cat((stats,stats.mean(1,keepdim=True)),1)
        out = self.finish(z,info)
        final,change = self.heads_at(out,local+self.routed(feat),1)
        return fit(p,raster(raw+final),pose+change,camera=camera)
