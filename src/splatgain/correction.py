"""Predict relative action preferences starting from a frozen local proposal."""
import torch
from torch import nn
from torch.nn import functional as F
from .hard import Expert


def local_scores(rates):
    return torch.cat((torch.full_like(rates[:,:1,0],.1),rates[...,0]-rates[...,1]),1)


class Correction(Expert):
    def __init__(self,mode,width=32):
        super().__init__(mode,width)
        self.baseline = nn.Linear(19,width)
        self.readout = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self,x,t,base,route="normal"):
        old = local_scores(base)
        identity = F.one_hot(old.argmax(1),7).to(x.dtype)
        context = self.baseline(torch.cat((base.flatten(1).log1p(),identity),1))
        z = self.features(x,t,route,context[:,None])
        return F.pad(self.readout(z),(0,0,1,0))+old[...,None]

    def adjust(self,x,t,base,route="normal",careful=False):
        v = self(x,t,base,route).mean(-1)
        old = local_scores(base).argmax(1)
        advantage = v.max(1).values-v.gather(1,old[:,None]).squeeze(1)
        return torch.where(advantage>(.05 if careful else 0.),v.argmax(1),old)


def correction_loss(scores,base,truth):
    """Compare each choice with the unmodified local decision, including abstention."""
    anchor = local_scores(base)
    index = anchor.argmax(1)
    def relative(v):
        return v-v[torch.arange(len(index),device=v.device),index][:,None,:]
    target = F.pad(truth[...,0]-truth[...,1],(0,0,1,0))
    delta = relative(target)
    estimate = relative(scores)
    mass = delta.abs().sqrt().clamp_max(3.)
    penalty = (scores-anchor[...,None]).square().mean()
    return (F.softplus(-estimate*delta.sign())*mass).sum()/mass.sum().clamp_min(1.)+.025*penalty
