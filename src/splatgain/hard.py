"""Selective action queries over measured front, on-surface, far and unknown layers."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .surfaces import DIM


def shuffle_visible(v,mask):
    """Derange the values within a region while retaining keys, mask and actual value multiset."""
    ids = torch.arange(mask.shape[1],device=v.device)
    order = torch.where(mask,ids,len(ids)).sort(1).values
    length = mask.sum(1,keepdim=True).clamp_min(1)
    index = order.gather(1,(mask.long().cumsum(1)-1+length//2)%length)
    perm = torch.where(mask,index,ids)
    return v.gather(1,perm[...,None].expand_as(v))


class Expert(nn.Module):
    """Operates on N selected groups, never on fixed-size padded groups at deployment."""
    def __init__(self,mode="attention",width=32):
        super().__init__()
        if mode not in ("attention","mlp","uniform") or width%4:
            raise ValueError("unexpected expert")
        self.mode = mode
        self.local = nn.Sequential(nn.Linear(45,width),nn.GELU(),nn.Linear(width,width))
        self.embed = nn.Sequential(nn.Linear(DIM+8,width),nn.GELU(),nn.Linear(width,width))
        self.action = nn.Parameter(.1*torch.randn(6,width))
        self.q = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width))
        self.kv = nn.Linear(width,2*width)
        self.out = nn.Linear(width,width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),
                              nn.GELU(),nn.Linear(2*width,width)) for _ in range(2))
        self.readout = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4))
        self.register_buffer("slot",torch.cat((torch.eye(4).repeat_interleave(4,0),
                                               torch.eye(4).repeat(4,1)),1))

    def features(self,x,t,route="normal",context=None):
        if route not in ("normal","wrong","off","unordered","uniform"):
            raise ValueError("unknown message intervention")
        if x.shape!=(len(x),3,15) or t.shape!=(len(x),16,DIM):
            raise ValueError("shape mismatch")
        z = self.local(x.flatten(1).log1p())[:,None]+self.action
        if context is not None:
            z = z+context
        mask = t[...,0]>0
        valid = mask.any(1)
        slot = self.slot if route!="unordered" else torch.zeros_like(self.slot)
        h = self.embed(torch.cat((t.log1p(),slot.expand(len(t),-1,-1)),2))
        k,v = self.kv(h).chunk(2,-1)
        if route=="wrong":
            v = shuffle_visible(v,mask)
        q = self.q(z)
        if self.mode=="mlp":
            # Shared nonlinear query-key interaction and uniform aggregation. No attention.
            pair = F.gelu(q[:,:,None,:]+k[:,None,:,:])*v[:,None,:,:]
            msg = (pair*mask[:,None,:,None]).sum(2)/mask.sum(1)[:,None,None].clamp_min(1)
        else:
            heads = lambda a:a.unflatten(-1,(4,-1)).transpose(1,2)
            u,w,b = map(heads,(q,k,v))
            logits = (u@w.transpose(-2,-1))/math.sqrt(u.shape[-1])
            if self.mode=="uniform" or route=="uniform":
                logits = torch.zeros_like(logits)
            logits = logits.masked_fill(~(mask|~valid[:,None])[:,None,None,:],float("-inf"))
            msg = (logits.softmax(-1)@b).transpose(1,2).flatten(-2)
        if route!="off":
            z = z+self.out(msg)*valid[:,None,None]
        for block in self.blocks:
            z = z+block(z)
        return z

    def forward(self,x,t,route="normal"):
        z = self.features(x,t,route)
        return F.softplus(self.readout(z)).unflatten(-1,(2,2))


def score(forecast,objective="mean"):
    early,late = (forecast[...,0]-forecast[...,1]).unbind(-1)
    if objective=="mean":
        return (early+late)/2
    if objective=="early":
        return early
    if objective=="late":
        return late
    if objective=="floor":
        return torch.minimum(early,late)
    if objective=="guard":
        return ((early+late)/2).masked_fill(late<0.,-1.)
    raise ValueError("unknown utility")


def decide(forecast,objective="mean"):
    v = score(forecast,objective)
    return torch.cat((torch.full_like(v[:,:1],.1),v),1).argmax(1)
