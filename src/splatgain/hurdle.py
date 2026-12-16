"""Decompose deployment-time call value into change probability and conditional utility."""
import torch
from torch import nn
from torch.nn import functional as F
from .contextual import objective


class Hurdle(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(67,64),nn.GELU(),nn.Linear(64,48),nn.GELU(),nn.Linear(48,12))

    def forward(self,x,p,r):
        s = torch.cat((torch.full_like(p[:,:1,0],.1),p[...,0]-p[...,1]),1)
        rank = s.topk(2,dim=1).values
        z = torch.cat((x.flatten(1).log1p(),p.flatten(1).log1p(),
                       F.one_hot(s.argmax(1),7).to(p.dtype),(rank[:,:1]-rank[:,1:]).log1p(),
                       (r[:,None]*1000).log1p(),(r[:,None]>.025).to(x.dtype)),1)
        out = self.net(z).reshape(-1,2,2,3)
        logits = out[...,0]
        conditional = out[...,1:].clamp(-14,6).exp()
        legal = torch.stack((r<=.05,r<=.025),1)[:,None]
        probability = logits.sigmoid()*legal
        return probability[...,None]*conditional,logits,conditional


def loss(output,target,swaps):
    _,logits,rates = output
    p = F.binary_cross_entropy_with_logits(logits,swaps.float())
    terms = torch.stack((target.relu(),(-target).relu()),-1)
    return p+(objective(rates[swaps],terms[swaps],"poisson") if swaps.any() else 0.)
