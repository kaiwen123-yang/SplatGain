"""Exploratory visibility only. No replacement of the permanent map."""
import torch
from torch import nn
import torch.nn.functional as F
from splatgain.v3j_update import Layer

RANKS=(0,1,2,4,7,11,18,29)


def evidence(layers):
    """[H,W,J,7] packets contain RGB, colour alpha, Z, measured alpha, pose score."""
    rgb=layers[...,:3]
    a=layers[...,3]
    z=layers[...,4]
    hit=layers[...,5]>=.5
    prior=layers[...,6]
    support=hit.any(-1)
    order=torch.where(hit,z,torch.full_like(z,100)).sort(-1).values
    mid=torch.gather(order,-1,((hit.sum(-1,keepdim=True)-1)//2).clamp_min(0)).squeeze(-1)
    mid=torch.where(support,mid,torch.zeros_like(mid))
    delta=(z-mid[...,None]).clamp(-1,1)
    trust=prior*layers[...,5].square()
    # Suppress distant outliers relative to a supported median. No depth supplied by radiance.
    direct=trust/(1+(delta/(.07+.012*mid[...,None])).square())
    cweights=a*prior
    normalized=torch.cat([rgb,a[...,None],(z/6.).clamp(0,2)[...,None],layers[...,5:],
                         delta[...,None],hit.float()[...,None]],-1)
    H,W=z.shape[:2]
    x=torch.linspace(-1.,1.,W,device=rgb.device)[None,:,None].expand(H,W,1)
    y=torch.linspace(-1.,1.,H,device=rgb.device)[:,None,None].expand(H,W,1)
    feat=torch.cat([normalized.flatten(-2),x,y],-1)
    return feat,direct,cweights


def decide(layers,direct,cweights,logits=None):
    hit=layers[...,5]>=.5
    weight=direct
    if logits is not None:
        z,c=logits.float().chunk(2,-1)
        weight=weight*(4*z.tanh()).exp()
        cweights=cweights*(4*c.tanh()).exp()
    weight=weight*hit
    geom=weight/weight.sum(-1,keepdim=True).clamp_min(1.e-8)
    color=cweights/cweights.sum(-1,keepdim=True).clamp_min(1.e-8)
    depth=(layers[...,4]*geom).sum(-1)
    rgb=(layers[...,:3]*color[...,None]).sum(-2)
    return rgb,depth,hit.any(-1),layers[...,3].amax(-1)>.1


class Visibility(nn.Module):
    """A shared context assigns weights to measured splats without inventing new depths."""
    def __init__(self,d=768,heads=12,depth=6,isolated=False):
        super().__init__()
        self.isolated=isolated
        self.start=nn.Linear(74,d)
        self.body=nn.ModuleList([Layer(d,heads) for _ in range(depth)])
        self.output=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,32))
        self.fine=nn.Sequential(nn.Linear(106,96),nn.SiLU(),nn.Linear(96,16))
        nn.init.zeros_(self.fine[-1].weight)
        nn.init.zeros_(self.fine[-1].bias)

    def forward(self,x):
        H,W,_=x.shape
        features=F.adaptive_avg_pool2d(x.permute(2,0,1),(15,20)).flatten(1).T
        h=self.start(features)
        for layer in self.body:
            h=layer(h,self.isolated)
        y=self.output(h).T.reshape(1,32,15,20)
        context=F.interpolate(y.float(),size=(H,W),mode='bilinear',align_corners=False)
        return self.fine(torch.cat([x,context[0].permute(1,2,0)],-1))
