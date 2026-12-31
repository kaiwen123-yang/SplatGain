"""Finite shared-camera elimination for competing physical Gaussian actions.

One message is the cross-derivative of two action probabilities. Its sign
depends on which common camera motions support the competing proposals.
"""
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from .v9_options import HYP,CAP,DIM,action_score
from .v9_strips import JITTER
from .v8_schur import Attention

TYPES=("conditional","plain","outer","pool")
SEEDS=(11,29,47)


class Distribution(NamedTuple):
    logits: torch.Tensor
    camera: torch.Tensor
    action: torch.Tensor
    cavity: torch.Tensor
    probability: torch.Tensor
    derivative: torch.Tensor


def partition(scores,valid):
    """Exactly marginalise the camera star, with log-potential zero for the background."""
    B,N,H,A=scores.shape
    if (H,A)!=(HYP,3)or valid.shape!=(B,N,3)or valid.dtype!=torch.bool:
        raise ValueError("invalid action dimensions")
    energy=scores.masked_fill(~valid[:,:,None],-1.e4)
    logits=F.pad(energy,(1,0))
    jitter=energy.new_tensor(JITTER)
    prior=-.5*jitter.square().sum(1)/(1.5**2)
    logz=logits.logsumexp(-1)
    # Subtract a common offset so adding old-only proposals cannot change motion.
    logz=logz-logz[...,:1]
    total=prior+logz.sum(1)
    camera=total.softmax(-1)
    cavity=(total[:,None]-logz).softmax(-1)
    probability=logits.softmax(-1)
    action=(probability*camera[:,None,:,None]).sum(2)
    outgoing=probability[...,2:].sum(-1)
    centre=outgoing-(outgoing*camera[:,None]).sum(-1,keepdim=True)
    covariance=(centre*camera[:,None])@centre.transpose(-1,-2)
    return Distribution(logits,camera,action,cavity,probability,covariance)


def group(valid,owner):
    if valid.ndim!=2 or owner.shape!=(len(valid),)or not len(owner):
        raise ValueError("empty action bank")
    ids,inv,n=owner.unique(sorted=True,return_counts=True,return_inverse=True)
    if int(n.max())>CAP or not valid.any(1).all():
        raise ValueError("missing option or excessive number of cells per camera")
    N=int(n.max())
    rank=owner.argsort(stable=True)
    pos=torch.arange(len(ids),device=owner.device)[:,None]*N+torch.arange(N,device=owner.device)
    live=pos%N<n[:,None]
    idx=torch.zeros_like(pos)
    idx[live]=rank
    return idx,live,ids


def restore(v,idx,mask):
    out=v[mask]
    return out[idx[mask].argsort()]


def pack(buf):
    ids,live,_=group(buf["valid"],buf["owner"])
    valid=buf["valid"][ids]&live[...,None]
    record=buf["x"][ids]*valid[:,:,None,:,None]
    observed=buf["obs"][ids]
    score=1.3*action_score(observed).asinh()
    start=score*valid[:,:,None]
    return dict(ids=ids,live=live,valid=valid,record=record,initial=start)


def decode(values,valid):
    """Retaining an incumbent has identical value for every incoming rotation."""
    v=values[...,:1,None].expand(*values.shape[:-1],HYP,1)
    return torch.cat([v,values[...,1:].reshape(*values.shape[:-1],HYP,2)],-1)*valid[:,:,None]


class Masked(Attention):
    def forward(self,x,kind,bias,live):
        B,P,D=x.shape
        q,k,v=self.proj(self.norm(x)).view(B,P,3,self.heads,-1).permute(2,0,3,1,4).unbind(0)
        if kind=="pool":
            weights=k.float().mean(-1).masked_fill(~live[:,None],-1.e4).softmax(-1).to(v.dtype)
            y=(weights[...,None]*v).sum(-2,keepdim=True)*(2.*q.sigmoid())
        else:
            mask=torch.zeros_like(live,dtype=q.dtype)[:,None,None].masked_fill(~live[:,None,None],-1.e4)
            if kind=="conditional" and bias is not None:
                mask=mask+(self.scale[None,:,None,None]*bias[:,None]).to(q.dtype)
            y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        x=x+self.out(y.transpose(1,2).reshape(B,P,D))
        return (x+self.ff(x))*live[...,None]


class Editor(nn.Module):
    def __init__(self,kind="conditional",width=768,heads=12,depth=6):
        super().__init__()
        if kind not in TYPES or depth%2 or width%heads:
            raise ValueError("invalid camera editor")
        self.kind=kind
        self.embed=nn.Sequential(nn.Linear(DIM*3*HYP+3,width),nn.LayerNorm(width))
        self.blocks=nn.ModuleList(Masked(width,heads)for _ in range(depth))
        self.return_message=nn.Linear(4+HYP,width)
        self.explain=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1+HYP*2))for _ in range(2))
        for h in self.explain:
            nn.init.normal_(h[-1].weight,std=.002)
            nn.init.zeros_(h[-1].bias)

    def forward(self,packet,variant="live"):
        valid,live=packet["valid"],packet["live"]
        x=torch.cat((packet["record"].flatten(2),valid.float()),-1)
        z=self.embed(x)*live[...,None]
        bias=None
        states=[]
        for i,module in enumerate(self.blocks):
            z=module(z,self.kind,bias,live)
            if (i+1)%(len(self.blocks)//2):
                continue
            raw=self.explain[len(states)](z).float()
            with torch.autocast(device_type=x.device.type,enabled=False):
                predicted=packet["initial"]+decode(raw,valid)
                answer=partition(predicted,valid)
                states.append(answer)
                if len(states)>1:
                    break
                # Scale a true cross derivative only after computing the probability.
                D=answer.derivative
                diagonal=D.diagonal(dim1=-2,dim2=-1)
                inv=(diagonal+.0025).rsqrt()
                bias=(D-torch.diag_embed(diagonal))*inv[:,:,None]*inv[:,None,:]*2.
                response=torch.cat([answer.action,answer.cavity],-1)
                if self.kind=="outer"or variant=="outer":
                    response=raw[...,:4+HYP].tanh()
                    bias=None
                elif variant=="mute":
                    bias=None
                elif variant=="reverse":
                    bias=-bias
                elif variant=="exchange":
                    # Permute only occupied slots, keeping the same padding and source.
                    count=live.long().sum(1,keepdim=True)
                    pos=torch.arange(live.shape[1],device=live.device)[None]
                    ix=torch.where(live,(pos+count//2)%count,pos)
                    bias=bias.gather(1,ix[:,:,None].expand_as(bias)).gather(2,ix[:,None].expand_as(bias))
                elif variant!="live":
                    raise ValueError("unknown feedback")
            z=z+self.return_message(response)*live[...,None]
        return tuple(states)


def supervised(states,target,valid):
    """Targets are independent fitting exposures and are never arguments to the editor."""
    stats=target.float()
    mask=valid[:,:,None].expand_as(stats[...,0])
    y=1.3*action_score(stats).asinh()
    teacher=partition(y,valid)
    ideal=(teacher.action*teacher.action.clamp_min(1.e-9).log()).sum(-1)
    live=valid.any(-1)
    parts=[]
    for ans in states:
        reg=F.smooth_l1_loss(ans.logits[...,1:].masked_fill(~mask,0.),y.masked_fill(~mask,0.),reduction="none")
        support=mask.float()*torch.where(stats[...,1]>0.,1.,.12)
        local=(support*reg).sum()/support.sum().clamp_min(1.)
        kl=ideal-(teacher.action*ans.action.clamp_min(1.e-9).log()).sum(-1)
        action=(kl*live).sum()/live.sum().clamp_min(1.)
        pose=(teacher.camera*(teacher.camera.clamp_min(1.e-9).log()-ans.camera.clamp_min(1.e-9).log())).sum(-1).mean()
        parts.append(torch.stack((local,action,pose)))
    components=parts[1]+.35*parts[0]
    return (components*components.new_tensor([1.,.6,.024])).sum(),parts[-1].detach()


def decide(ans,packet,margin=.08,variant="live"):
    """All sites of one incoming view use the same physical rotation."""
    ids,live=packet["ids"],packet["live"]
    turn=ans.camera.argmax(1)
    if variant=="zero":
        turn=torch.zeros_like(turn)
    elif variant=="wrong":
        turn=(turn+4)%HYP
    selected=turn[:,None,None,None].expand(-1,ids.shape[1],1,4)
    costs=ans.logits.gather(2,selected).squeeze(2)
    if variant=="no_adjust":
        costs[...,3]=-1.e4
    v,a=costs[...,1:].max(-1)
    best=torch.where(v>margin,1+a,0)
    return tuple(restore(x,ids,live)for x in (best,turn[:,None].expand_as(ids),v,a+1))
