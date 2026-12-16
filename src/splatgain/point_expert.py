"""Action-conditioned cross-view reads of the same Gaussian or a matched pointwise MLP."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .multiview import POINTS,FEATURES


def misalign(t):
    # Derange *observed* historical identities, preserving the mask and each view's evidence.
    parts = []
    for h in (0,1):
        z = t[:,:,h]
        valid = z[...,0]>0
        ids = torch.arange(POINTS,device=t.device)
        order = torch.where(valid,ids,POINTS).sort(1).values
        size = valid.sum(1,keepdim=True).clamp_min(1)
        rank = (valid.long().cumsum(1)-1+size//2)%size
        src = torch.where(valid,order.gather(1,rank),ids)
        parts.append(z.gather(1,src[...,None].expand_as(z)))
    return torch.stack((*parts,t[:,:,2]),2)


class PointExpert(nn.Module):
    def __init__(self,kind="attention",width=32):
        super().__init__()
        if kind not in ("attention","mlp") or width%4:
            raise ValueError("bad expert")
        self.kind = kind
        self.frame = nn.Sequential(nn.Linear(FEATURES,width),nn.GELU())
        self.temporal = nn.Sequential(nn.Linear(3*width+POINTS,width),nn.GELU())
        self.obs = nn.Sequential(nn.Linear(45,width),nn.GELU(),nn.Linear(width,width))
        self.action = nn.Parameter(.1*torch.randn(6,width))
        self.q = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width))
        self.kv = nn.Linear(width,2*width)
        self.out = nn.Linear(width,width)
        self.ff = nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),
                               nn.GELU(),nn.Linear(2*width,width)) for _ in range(2))
        self.head = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4))
        self.register_buffer("slots",torch.eye(POINTS))

    def forward(self,x,t,route="normal"):
        if t.shape!=(len(x),POINTS,3,FEATURES) or x.shape!=(len(x),3,15):
            raise ValueError("misaligned batch")
        if route=="wrong":
            t = misalign(t)
        elif route=="current":
            t = t.clone()
            t[:,:,:2] = 0.
        elif route not in ("off","normal","uniform"):
            raise ValueError("unknown intervention")
        mask = t[:,:,2,0]>0
        valid = mask.any(1)
        z = self.obs(x.flatten(1).log1p())[:,None]+self.action
        frame = self.frame(t.log1p())*(t[...,0:1]>0)
        points = self.temporal(torch.cat((frame.flatten(2),self.slots.expand(len(x),-1,-1)),2))
        keys,values = self.kv(points).chunk(2,-1)
        q = self.q(z)
        if self.kind=="mlp":
            pair = F.gelu(q[:,:,None]+keys[:,None])*values[:,None]
            msg = (pair*mask[:,None,:,None]).sum(2)/mask.sum(1)[:,None,None].clamp_min(1)
        else:
            a,b,c = (v.unflatten(-1,(4,-1)).transpose(1,2) for v in (q,keys,values))
            scores = (a@b.transpose(-2,-1))/math.sqrt(a.shape[-1])
            if route=="uniform":
                scores = torch.zeros_like(scores)
            scores = scores.masked_fill(~(mask|~valid[:,None])[:,None,None,:],float("-inf"))
            msg = (scores.softmax(-1)@c).transpose(1,2).flatten(-2)
        if route!="off":
            z = z+self.out(msg)*valid[:,None,None]
        for block in self.ff:
            z = z+block(z)
        return F.softplus(self.head(z)).unflatten(-1,(2,2))
