"""Within-region action queries over measured depth states and historical frames."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .cohort import Block
from .rayrisk import feasible


def split_states(x):
    """Shape (...,3 frames,4 states,13). Far in/out are a signed balance, not transitions."""
    valid,_,good,near,miss,_ = x.unbind(-1)[:6]
    far = (valid-near-good-miss).clamp_min(0.)
    counts = torch.stack((near,good,far,miss),-1)
    a = x[...,6:].unflatten(-1,(6,8))
    win,loss,_,_,ns,ni,ms,mi = a.unbind(-1)
    # Conservation of valid predictions: dF=-(dC+dN+dM).
    df = loss-win+ns-ni+ms-mi
    enter = torch.stack((ni,win,df.relu(),mi),-2)
    leave = torch.stack((ns,loss,(-df).relu(),ms),-2)
    return torch.cat((counts[...,None],enter,leave),-1)


class LayerAttention(nn.Module):
    """Read a common set of twelve observations separately for each of six actions."""
    def __init__(self,mode="query",link="softplus",width=32):
        super().__init__()
        if mode not in ("query","pool","ordered") or link not in ("softplus","log") or width%4:
            raise ValueError("unknown decoder")
        self.mode,self.link = mode,link
        self.project = nn.Linear(3*54,width)
        self.blocks = nn.ModuleList(Block("mlp",width,4) for _ in range(6))
        self.norm = nn.LayerNorm(width)
        # Each query contains this action's own history and identity, plus full local evidence.
        self.query = nn.Linear(width+24+6,width)
        self.kv = nn.Linear(13+4+3,2*width)
        self.out = nn.Linear(width,width)
        self.head = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,6))
        self.register_buffer("actions",torch.eye(6))
        self.register_buffer("identity",torch.cat((torch.eye(4).repeat(3,1),
                                                   torch.eye(3).repeat_interleave(4,0)),1))
        self.register_buffer("allowed",feasible())
        # Which states can contribute directly to the signed utility? Rotation is unrestricted.
        self.register_buffer("prior",torch.tensor([[1,1,0,0],[1,1,0,0],[1,1,1,1],
                         [1,1,0,0],[1,1,0,0],[0,1,1,1]],dtype=torch.float32).repeat(1,3))

    def forward(self,x,c,local=None,edge=None,route=None):
        route = self.mode if route is None else route
        if route not in ("query","ordered","pool","wrong","zero","uniform"):
            raise ValueError("unknown route")
        b,k = c.shape
        z = self.project(x.log1p().flatten(-2))
        for block in self.blocks:
            z = block(z,None)
        hidden = self.norm(z).reshape(b*k,1,-1).expand(-1,6,-1)
        history = x[...,6:].reshape(b*k,3,6,8).transpose(1,2).flatten(-2)
        q = self.query(torch.cat((hidden,history.log1p(),self.actions.expand(b*k,-1,-1)),-1))
        states = split_states(x).reshape(b*k,12,13)
        kv = self.kv(torch.cat((states.log1p(),self.identity.expand(b*k,-1,-1)),-1))
        key,value = kv.chunk(2,-1)
        if route=="pool":
            # Pointwise nonlinear transform followed by fixed average; same tensors and weights.
            message = (F.gelu(key)*value).mean(1,keepdim=True).expand_as(q)
        elif route=="zero":
            message = torch.zeros_like(q)
        else:
            heads = lambda a:a.unflatten(-1,(4,-1)).transpose(1,2)
            qh,kh,vh = map(heads,(q,key,value))
            if route=="wrong":
                vh = vh.roll(5,2)
            logits = (qh@kh.transpose(-2,-1))/math.sqrt(qh.shape[-1])
            if route=="ordered" or (route=="wrong" and self.mode=="ordered"):
                logits = logits+self.prior
            if route=="uniform":
                logits = torch.zeros_like(logits)
            msg = logits.softmax(-1)@vh
            message = msg.transpose(1,2).flatten(-2)
        logits = self.head(q+self.out(message)).reshape(b,k,6,6)
        rate = logits.clamp(-15,7).exp() if self.link=="log" else F.softplus(logits)
        return rate.masked_fill(~self.allowed|~(c>0)[...,None,None],0.)
