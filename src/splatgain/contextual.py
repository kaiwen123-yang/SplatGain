"""Matched message ablations and a local model with gated spatial corrections."""
import torch
from torch import nn
from torch.nn import functional as F

from .birth import COUNT
from .cohort import CohortModel,rule


def grid():
    i = torch.arange(COUNT,dtype=torch.float32)
    xy = torch.stack((i%8,i//8),-1)
    return -.5*(xy[:,None]-xy[None]).square().sum(-1)


class Remove(CohortModel):
    """Change one term. Keep even unused parameters to preserve initialization."""
    def __init__(self,ablation):
        super().__init__("coupled")
        if ablation not in ("none","feedback","spatial","conflict","reliability","agree","diagonal"):
            raise ValueError("unknown ablation")
        self.ablation = ablation

    def forward(self,x,counts):
        z = self.project(x.log1p().flatten(-2))
        rho = x[...,1].sum(2)/x[...,0].sum(2).clamp_min(1)
        keys = (counts>0)&(x[...,0].sum(2)>0)&(rho>0)
        empty = ~keys.any(1)
        prior = rule(x)
        u = F.normalize(prior,dim=-1,eps=1.e-5)
        sim = u@u.transpose(1,2)
        bias = (self.spatial if self.ablation!="spatial" else 0.) + (
            sim if self.ablation=="agree" else 0.*sim if self.ablation=="conflict" else -sim)
        if self.ablation!="reliability":
            bias = bias+rho.clamp_min(1.e-5).log()[:,None]
        bias = bias.masked_fill(~(keys|empty[:,None])[:,None],float("-inf"))
        if self.ablation=="diagonal":
            # Local-only self values, also at a row with no valid observation.
            mask = torch.eye(COUNT,device=x.device,dtype=torch.bool)
            bias = torch.zeros_like(bias).masked_fill(~mask,float("-inf"))
        bias = bias.repeat_interleave(self.heads,dim=0)
        for i,block in enumerate(self.blocks):
            z = block(z,bias)
            if self.ablation!="feedback" and i+1<len(self.blocks):
                g = F.softplus(self.head(z)).unflatten(-1,(6,2))
                err = prior-(g[...,0]-g[...,1])
                z = z+self.remaining(torch.asinh(err))*keys[...,None]/len(self.blocks)
        out = F.softplus(self.head(z)).unflatten(-1,(6,2))
        return out.masked_fill(empty[:,None,None,None],0.)


class Gated(CohortModel):
    """Zero-initialized correction after each full local block. No dropout or time leakage."""
    def __init__(self,route="cross",depth=6,width=32,heads=4):
        super().__init__("mlp",depth,width,heads)
        self.route = route
        self.gate = nn.Parameter(torch.zeros(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(depth))
        self.messages = nn.ModuleList(nn.MultiheadAttention(width,heads,batch_first=True) for _ in range(depth))
        self.register_buffer("spatial",grid())

    def forward(self,x,counts,route=None):
        route = self.route if route is None else route
        if route not in ("cross","self","off","wrong"):
            raise ValueError("unknown message route")
        z = self.project(x.log1p().flatten(-2))
        keys = (counts>0)&(x[...,0].sum(2)>0)
        empty = ~keys.any(1)
        valid = keys|empty[:,None]
        diag = torch.eye(COUNT,dtype=torch.bool,device=z.device)
        allowed = valid[:,None]&~diag
        # Single supported key has no neighbour. Force self there to keep a finite softmax.
        allowed = allowed|(diag&~allowed.any(2,keepdim=True))
        if route=="self":
            allowed = diag.expand_as(allowed)
        bias = self.spatial.masked_fill(~allowed,float("-inf")).repeat_interleave(self.heads,0)
        for i,block in enumerate(self.blocks):
            z = block(z,None)
            if route!="off":
                v = self.norms[i](z)
                msg = self.messages[i](v,v,v,attn_mask=bias,need_weights=False)[0]
                if route=="wrong":
                    msg = msg.roll(19,1)
                z = z+self.gate[i].tanh()*msg*keys[...,None]
        value = F.softplus(self.head(z)).unflatten(-1,(6,2))
        return value.masked_fill(empty[:,None,None,None],0.)


def objective(p,y,kind):
    if kind=="huber":
        return F.smooth_l1_loss(p,y,beta=.5)
    if kind=="poisson":
        # Mean score for non-negative, possibly fractional counts. No integer law assumed.
        return (p-y*torch.log(p.clamp_min(1.e-8))).mean()
    if kind=="square":
        return F.mse_loss(p,y)
    raise ValueError("unknown objective")
