"""A pre-expert estimate of potential gain and downside from local information only."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .correction import local_scores


def opportunity_target(base,labels,consensus=None):
    # Six choices x two clocks. Keep has exactly zero measured value.
    v = labels[...,0]-labels[...,1]
    if consensus is not None:
        b = consensus[...,0]-consensus[...,1]
        v = torch.where(v*b>0.,v,torch.zeros_like(v))
    v = F.pad(v,(0,0,1,0))
    i = local_scores(base).argmax(1)
    decision = v[torch.arange(len(i),device=i.device),i]
    return torch.cat((v.amax(1)-decision,(-decision).relu()),1)


class Opportunity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(65,48),nn.GELU(),nn.Linear(48,48),
                                 nn.GELU(),nn.Linear(48,4))

    def forward(self,x,rates):
        local = local_scores(rates)
        top = local.topk(2,dim=1).values
        gap = top[:,:1]-top[:,1:]
        features = torch.cat((x.flatten(1).log1p(),rates.flatten(1).log1p(),
                              F.one_hot(local.argmax(1),7).to(x.dtype),gap.log1p()),1)
        return torch.exp(self.net(features).clamp(-12,6))


def pick(pred,c,key,fraction=.25):
    if key not in ("regret","harm","utility") or not 0<=fraction<=1:
        raise ValueError("invalid gating")
    score = {"regret":pred[:,:2].mean(1),"harm":pred[:,2:].mean(1),
             "utility":pred.mean(1)}[key]
    candidates = torch.nonzero(c>0).flatten()
    size = int(math.ceil(fraction*len(candidates)))
    order = torch.argsort(score[candidates],descending=True,stable=True)
    return candidates[order[:size]].sort().values
