"""Patch-local, layer-conditioned map registration with exact grouped optical feedback."""
import torch
from torch import nn
from torch.nn import functional as F
from .v3ah_choices import Block
from .v7_aperture_solve import solve
from .v7_aperture import STRIDE

MODELS=("joint","pooled","outer","both","retained")
CUES=("levels","views","render","camera","previous","insert","trust")
WIDTH=768


def physical(b):
    p=b["levels"].float()
    color=b["render"].float()
    delta=torch.stack([p[...,2]-color[...,3],p[...,5]-color[...,3],p[...,5]-p[...,2]],-1)
    x=torch.cat([p,color,b["camera"].float().flatten(-2)*5.,b["previous"].float().flatten(-2)*5.,
          b["insert"].float().flatten(-2)*5.,b["trust"][...,None].float(),delta*10.],-1)
    return x.asinh()


class Aperture(nn.Module):
    def __init__(self,kind="joint",width=WIDTH):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(kind)
        self.kind=kind
        self.pool=kind in ("pooled","both")
        self.external=kind in ("outer","both")
        self.embed=nn.Sequential(nn.Linear(59,128),nn.SiLU(),nn.Linear(128,192))
        self.choose=nn.Sequential(nn.Linear(57,128),nn.SiLU(),nn.Linear(128,64))
        self.read=nn.Sequential(nn.Linear(185,width),nn.LayerNorm(width))
        self.positions=nn.Parameter(torch.randn(1,STRIDE,width)*.04)
        self.layers=nn.ModuleList([Block(width,12,self.pool)for _ in range(6)])
        self.first=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,20))
        self.feedback=nn.Sequential(nn.Linear(48,256),nn.SiLU(),nn.Linear(256,width),nn.LayerNorm(width))
        self.refine=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,20))
        self.final=nn.Sequential(nn.Linear(48,128),nn.SiLU(),nn.Linear(128,7))
        for layer in (self.first,self.refine,self.final):
            nn.init.normal_(layer[-1].weight,std=.002)
            nn.init.zeros_(layer[-1].bias)

    def query(self,x,cues,blank):
        q=self.choose(x).float().unflatten(-1,(4,16))
        k,v=self.embed(cues).float().split((64,128),-1)
        k=k.unflatten(-1,(4,16))
        v=v.unflatten(-1,(4,32))
        valid=cues[...,0]>.5
        logits=(q.unsqueeze(-3)*k).sum(-1)/4.
        factor=(q.unsqueeze(-3)+k).sigmoid().repeat_interleave(2,-1)
        if self.pool or blank:
            logits=logits*0.
        attention=logits.masked_fill(~valid[...,None],-1.e4).softmax(-2)*valid[...,None]
        return (v*factor*attention[...,None]).sum(-3).flatten(-2)

    def forward(self,b,variant="live"):
        if variant not in ("live","mute","misplace","no_delete","no_tracks","uniform"):
            raise ValueError(variant)
        if set(b)!=set(CUES):
            raise ValueError("only sealed measurements may be used")
        x=physical(b)
        cues=b["views"]
        f,p,n=x.shape[:3]
        context=self.query(x,cues,variant=="uniform")
        if variant=="no_tracks":
            context=context*0.
        value=self.read(torch.cat([x,context],-1).flatten(0,1))
        value=value+self.positions.to(value.dtype)
        for block in self.layers[:3]:
            value=block(value)
        prior=self.first(value).float().reshape(f,p,n,-1)
        deleted=self.kind!="retained"and variant!="no_delete"
        with torch.autocast(device_type=x.device.type,enabled=False):
            if self.external or variant=="mute":
                message=x.new_zeros(f,p,n,28)
            else:
                message=solve(prior,b,deleted)["message"]
                if variant=="misplace":
                    message=message.roll(19,2)
        value=value+.58*self.feedback(torch.cat([prior,message],-1).flatten(0,1))
        for block in self.layers[3:]:
            value=block(value)
        updated=prior+self.refine(value).float().reshape(f,p,n,-1)
        with torch.autocast(device_type=x.device.type,enabled=False):
            solved=solve(updated,b,deleted)
        out=updated[...,:7]+self.final(torch.cat([updated,solved["message"]],-1)).float()
        return dict(layer=out[...,:3],cause=out[...,3:7],prior=prior,updated=updated,**solved)


def labels(y,variant):
    if variant=="mixed":
        phi=y["contributions"].float()
    else:
        pose=y["registration"].float()
        phi=torch.stack([pose,pose*0.,pose*0.],-1)*(1. if variant=="motion"else 0.)
    amount,role=phi.max(-1)
    gap=amount-phi.topk(2,-1).values[...,1]
    active=phi.sum(-1)>.006
    distinct=~active|(gap>.0015)
    return torch.where(active,role+1,0),distinct


def objective(out,target,variant):
    actual=target["label"].long()
    cause,usable=labels(target,variant)
    def cls(logits,label):
        return F.cross_entropy(logits.flatten(0,-2),label.flatten(),reduction="none",ignore_index=-1).view_as(label)
    foreground=actual==0
    rear=actual==1
    thin=(foreground&target["center"])|(rear&target["sides"])
    w=(.24+foreground.float()+3.5*rear.float()+2.1*thin.float())*(actual!=-1)
    layer=(cls(out["layer"],actual)*w).sum()/w.sum().clamp_min(1.)
    initial=(cls(out["prior"][...,:3],actual)*w).sum()/w.sum().clamp_min(1.)
    scale=usable*(.45+(cause>0).float())
    role=(cls(out["cause"],cause)*scale).sum()/scale.sum().clamp_min(1.)
    assigned=(cls(out["prior"][...,3:7],cause)*scale).sum()/scale.sum().clamp_min(1.)
    desired=target["pose"].float()*(variant!="real")
    camera=F.smooth_l1_loss(out["pose"],desired,beta=.35)
    # The optical support loss emphasises true foreground / gap pairs, without
    # assuming that every colour edge deserves a discontinuity.
    l=out["layer"][...,1]-out["layer"][...,0]
    a=l.unflatten(-1,(8,8))
    near=(foreground&target["center"]).unflatten(-1,(8,8))
    far=(rear&target["sides"]).unflatten(-1,(8,8))
    values=[]
    for sy,sx in ((0,3),(3,0),(3,3),(3,-3)):
        c=slice(max(0,-sy),8-max(0,sy))
        d=slice(max(0,-sx),8-max(0,sx))
        e=slice(max(0,sy),8-max(0,-sy))
        f=slice(max(0,sx),8-max(0,-sx))
        m=near[...,c,d]&far[...,e,f]
        h=far[...,c,d]&near[...,e,f]
        diff=a[...,e,f]-a[...,c,d]
        values.append(((F.softplus(.6-diff)*m+F.softplus(.6+diff)*h).sum(),(m|h).sum()))
    ranking=sum(t for t,n in values)/sum(n for t,n in values).clamp_min(16)
    loss=layer+.24*initial+.55*role+.15*assigned+.38*camera+.12*ranking
    return loss,torch.stack([loss,layer,role,camera,ranking]).detach()
