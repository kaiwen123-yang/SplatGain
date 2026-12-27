"""A two-stage Transformer conditioned on the responses of cameras and competing ray support."""
import torch
from torch import nn
from .v3ah_choices import Block, options, relax, energies, camera
from .v3au_rays import exchange

KINDS = ("joint","pose","ray","plain","pool","external")
MODES = ("mute","frozen","no_pose","wrong","no_price","isolated","outside","soft")
PRICE = 6.


def gain(d):
    # Maximize the probability of reaching, then terminating inside, the depth band.
    return d[:,0]-d[:,1]


def action(b, states, valid, a, logits, current, temperature, *,hard, switch):
    price = 0. if switch=="no_price" else PRICE
    coupled = switch!="outside"
    updated,score,prob,_ = relax(b,a,logits+price*gain(current),states,valid,temperature,
                                "joint" if coupled else "sequential")
    if hard and switch!="soft":
        updated = states[score.argmax(-1)]
    x = camera(b,updated,coupled=coupled)
    return x,updated,prob,score


def analytic(b,rays,*,use_price=True,mode="joint",temperature=.4):
    states,valid = options(b)
    zero,logits = torch.zeros_like(b.direct),torch.zeros_like(valid,dtype=b.direct.dtype)
    a,_,prob,_ = relax(b,zero,logits,states,valid,temperature,"joint")
    current,_ = exchange(rays,prob,mode=mode)
    return action(b,states,valid,a,logits,current,temperature,hard=True,
                  switch="none" if use_price else "no_price")[:2]


class Revision(nn.Module):
    """All six matched branches submit through the same final physical solver.

    Only the two messages in the middle are switched in the factorial controls.
    Both channels and all unconditioned inputs have the same size. One output
    posterior belongs to a joint tile, not one independent posterior per splat.
    """
    def __init__(self,features,kind="joint",width=768,heads=12):
        super().__init__()
        if kind not in KINDS or width%heads:
            raise ValueError("invalid network shape or ablation")
        self.kind=kind
        self.input=nn.Sequential(nn.Linear(features,width),nn.LayerNorm(width))
        self.message=nn.Sequential(nn.Linear(66,width),nn.LayerNorm(width))
        self.layers=nn.ModuleList(Block(width,heads,kind=="pool") for _ in range(6))
        self.heads=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,9)) for _ in range(2))
        for head in self.heads:
            nn.init.normal_(head[-1].weight,std=.002)
            nn.init.zeros_(head[-1].bias)

    def forward(self,b,features,rays,*,temperature=.4,hard=False,switch="none"):
        if switch not in ("none",*MODES) or temperature<=0. or hard and self.training:
            raise ValueError("unknown intervention or hard sampling in fitting")
        states,valid=options(b)
        z=self.input(features)
        for layer in self.layers[:3]:
            z=layer(z)
        first=4.*torch.tanh(self.heads[0](z).flatten(0,1).float()/4.)
        use_pose=self.kind not in ("ray","plain") and switch!="no_pose"
        use_ray=self.kind not in ("pose","plain") and switch!="frozen"
        with torch.autocast(device_type=features.device.type,enabled=False):
            zero=torch.zeros_like(b.direct)
            # The first posterior and the final solver are shared across all train-time arms.
            a,_,p,e0=relax(b,zero,first,states,valid,temperature,"joint")
            e=energies(b,a,states,"joint")
            response=(e-e[:,:1])/(.05*b.diag.sum(-1,keepdim=True)+.25)-e0
            static,count=exchange(rays,p,mode="frozen")
            current,_=exchange(rays,p,mode="alone" if switch=="isolated" else "joint")
            residual=current-static
            change=(residual*16.).asinh().flatten(1) if use_ray else torch.zeros_like(residual.flatten(1))
            movement=(response*32.).asinh() if use_pose else torch.zeros_like(response)
            if switch=="wrong":
                # Shift only the conditional messages. Keep local ray evidence at the right site.
                def shifted(x):
                    return x.reshape(*features.shape[:2],-1).roll(1,dims=1).reshape_as(x)
                movement,change=shifted(movement),shifted(change)
            message=torch.cat((p,a,e0.asinh(),movement,(static*8.).asinh().flatten(1),change,
                               count[:,None].log1p()),1)
            if self.kind=="external" or switch=="mute":
                message=torch.zeros_like(message)
        z=z+self.message(message.view(*features.shape[:2],-1))
        for layer in self.layers[3:]:
            z=layer(z)
        logits=first+4.*torch.tanh(self.heads[1](z).flatten(0,1).float()/4.)
        with torch.autocast(device_type=features.device.type,enabled=False):
            x,u,prob,score=action(b,states,valid,a,logits,current,temperature,hard=hard,switch=switch)
        return x,u,dict(prob=prob,scores=score,proposal=a,posterior=p,
                        movement=response,change=residual,gain=gain(current))
