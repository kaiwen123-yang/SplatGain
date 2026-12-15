"""Small six-layer baselines for delayed decisions on the current group of births."""
import torch
from torch import nn
from torch.nn import functional as F

from .birth import COUNT, MENU


def rule(x):
    """Sum weighted geometric effects before considering any learned score."""
    edits = x[...,6:].unflatten(-1,(len(MENU)-1,8))
    margin = (edits[...,2]-edits[...,3]).mean(2)
    return margin


def choose(score, counts):
    # A zero or tiny score never forces editing. The minimum gain is in proxy pixels.
    keep = torch.full_like(score[...,:1],.1)
    return torch.cat((keep,score),-1).argmax(-1).masked_fill(counts==0,0)


class Block(nn.Module):
    def __init__(self,kind,width,heads):
        super().__init__()
        self.local = kind=="mlp"
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.link = (nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
                     if self.local else nn.MultiheadAttention(width,heads,batch_first=True))
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),
                                nn.GELU(),nn.Linear(4*width,width))

    def forward(self,z,bias):
        v = self.norm(z)
        if self.local:
            y = self.link(v)
        else:
            y = self.link(v,v,v,need_weights=False,attn_mask=bias)[0]
        z = z+y
        return z+self.ff(z)


class CohortModel(nn.Module):
    """Each block revises an anchored proposal, with explicit evidence and reliability."""
    def __init__(self,kind="coupled",depth=6,width=32,heads=4):
        super().__init__()
        if kind not in ("mlp","attention","coupled") or width%heads or depth<=0:
            raise ValueError("invalid model specification")
        self.kind,self.heads = kind,heads
        self.project = nn.Linear(3*54,width)
        self.blocks = nn.ModuleList(Block(kind,width,heads) for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*(len(MENU)-1)))
        if kind=="coupled":
            self.remaining = nn.Linear(len(MENU)-1,width,bias=False)
            idx = torch.arange(COUNT,dtype=torch.float32)
            xy = torch.stack((idx%8,idx//8),-1)
            self.register_buffer("spatial",-.5*(xy[:,None,:]-xy[None,:,:]).square().sum(-1))

    def forward(self,x,counts):
        z = self.project(x.log1p().flatten(-2))
        keys = (counts>0)&(x[...,0].sum(2)>0)
        bias = x.new_zeros(len(x),COUNT,COUNT)
        if self.kind=="coupled":
            # Regions that would make opposite edits inspect one another's evidence.
            prior = rule(x)
            signs = F.normalize(prior,dim=-1,eps=1.e-5)
            conflict = -(signs@signs.transpose(1,2))
            reliability = x[...,1].sum(2)/x[...,0].sum(2).clamp_min(1)
            keys = keys & (reliability>0)
            bias = self.spatial+conflict+reliability.clamp_min(1.e-5).log()[:,None]
        skip = ~keys.any(1)
        bias = bias.masked_fill(~(keys|skip[:,None])[:,None],float("-inf"))
        bias = bias.repeat_interleave(self.heads,dim=0)
        for i,block in enumerate(self.blocks):
            z = block(z,bias)
            if self.kind=="coupled" and i+1<len(self.blocks):
                g = F.softplus(self.head(z)).unflatten(-1,(len(MENU)-1,2))
                err = prior-(g[...,0]-g[...,1])
                z = z+self.remaining(torch.asinh(err))*keys[...,None]/len(self.blocks)
        out = F.softplus(self.head(z)).unflatten(-1,(len(MENU)-1,2))
        return out.masked_fill(skip[:,None,None,None],0.)


def update(model,opt,batch):
    x,count,target = batch
    p = model(x,count)
    valid = count>0
    loss = F.smooth_l1_loss(p[valid],target[valid],beta=.5)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
    opt.step()
    return loss.detach(),norm.detach()
