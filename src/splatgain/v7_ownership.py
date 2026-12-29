"""Patch-local visibility assignment and a camera-deleted exchange on physical splat IDs."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3ah_choices import Block
from .v7_system import precision
from .v7_graph import GraphUpdate,network_links
from .v7_cavity import solve

KINDS=("joint","pooled","outer","both","independent","disordered")
WIDTH=768
READOUT=16


def grouped(value,index,n):
    return value.new_zeros(n,value.size(-1)).index_add_(0,index,value)


def exchange(query,key,value,ids,valid,pool):
    """One vote per observing camera. Subtract the complete source camera at each old address."""
    frames,pixels,heads,r=query.shape
    n=frames*pixels
    key_id=ids.reshape(-1)
    camera=torch.arange(frames,device=ids.device)[:,None].expand_as(ids).reshape(-1)
    # IDs have already been compressed to at most one row per local position.
    unique,pair=torch.unique(camera*n+key_id,return_inverse=True)
    support=valid.reshape(-1,1).float()
    count=grouped(support,pair,n)
    weight=support/count[pair].clamp_min(1.)
    Q=F.softplus(query.float()).view(n,heads,r)+.02
    K=F.softplus(key.float()).view(n,heads,r)+.02
    V=value.float().view(n,heads,-1)
    gate=(query.float().sigmoid()+key.float().sigmoid()).mean(-1).view(n,heads,1)*.5
    if pool:
        Q=Q*0.+1.
        K=K*0.+1.
    # Same-camera repeats cannot validate each other, even if they have different pixel IDs.
    pairwise=K[...,None]*torch.cat([V*gate,torch.ones_like(gate)],-1)[:,:,None]
    moments=pairwise.flatten(1)*weight
    other=grouped(moments,key_id,n)[key_id]-grouped(moments,pair,n)[pair]
    # Every nonempty (camera, ID) bucket contributes exactly one unit. Count those
    # buckets directly; summing inverse multiplicities loses precision for repeated hits.
    present=(count[:len(unique)]>0).float()
    total=grouped(present,unique%n,n)[key_id]-present[pair]
    weighted=(other.view_as(pairwise)*Q[...,None]).sum(-2)
    result=weighted[...,:-1]/weighted[...,-1:].clamp_min(1.e-5)
    result=result*(total>.5)[:,:,None]*support[:,:,None]
    return result.reshape(frames,pixels,-1),total.clamp_min(0.).reshape(frames,pixels)


def head(raw,x,uv):
    p=raw[...,:4].softmax(-1)
    # The logit of a visible rear surface is distinct from the cause of the current residual.
    return dict(raw=raw,prob=p,open=raw[...,9],utility=raw[...,10:13],x=x,uv=uv,
             support=raw[...,13],birth=raw[...,14],opacity=raw[...,15])


class Ownership(nn.Module):
    def __init__(self,kind="joint",width=WIDTH):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind=kind
        self.pool=kind in ("pooled","both")
        self.outer=kind in ("outer","both")
        self.mode="native"
        self.layers=nn.ModuleList(Block(width,12,self.pool)for _ in range(6))
        self.sight=nn.Sequential(nn.Linear(41,128),nn.SiLU(),nn.Linear(128,96))
        self.input=nn.Sequential(nn.Linear(42+58+96,width),nn.LayerNorm(width))
        self.transport=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128))
        self.transfer=nn.Sequential(nn.Linear(65,width),nn.LayerNorm(width))
        self.motion=nn.Sequential(nn.Linear(41,160),nn.SiLU(),nn.Linear(160,width),nn.LayerNorm(width))
        self.rigid=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,13))for _ in range(2))
        self.pair=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64))
        self.first=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,40))
        self.feedback_layer=nn.Sequential(nn.Linear(40+64,width),nn.LayerNorm(width))
        self.action=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,READOUT))
        self.end=nn.Sequential(nn.Linear(6+2+3,64),nn.SiLU(),nn.Linear(64,READOUT))
        for h in (self.first,self.action,self.end,*self.rigid):
            nn.init.normal_(h[-1].weight,std=.002)
            nn.init.zeros_(h[-1].bias)

    def prior(self,z,b,j):
        h=self.rigid[j](z[:,-1]).float()
        u=b["motion"][:,23:29]*h[:,12:13].sigmoid()
        mu=u+1.8*h[:,:6].tanh()
        P=80.+1800.*h[:,6:12].sigmoid()
        return mu,P

    def inspect(self,z,sight,b):
        query=self.pair(z).float().unflatten(-1,(2,32))[...,None,:,:]
        key=sight[...,:64].float().unflatten(-1,(2,32))
        logits=4.*(F.normalize(key,dim=-1)*F.normalize(query,dim=-1)).sum(-1)
        if self.pool:
            logits=logits*0.
        mask=torch.stack([b["available"],b["known"]],-1).float()
        attn=logits.masked_fill(mask==0.,-1.e4).softmax(-2)*mask
        gate=(query.sigmoid()+key.sigmoid())*.5
        support=attn*mask.sum(-2,keepdim=True)*gate.mean(-1)
        appearance=(attn[...,None]*gate*sight[...,None,64:].float()).sum(-3).flatten(-2)
        return support,appearance

    def forward(self,b,variant="live"):
        if variant not in ("live","fixed","mute","permute","nocross","noimage","uniform"):
            raise ValueError(variant)
        n=b["id"].size(1)
        image=b["image"]
        sight=self.sight(b["views"])
        z=self.input(torch.cat([b["features"],image*0 if variant=="noimage"else image,sight.mean(-2)],-1))
        z=torch.cat([z,self.motion(b["motion"])[:,None]],1)
        for layer in self.layers[:2]:
            z=layer(z)
        x=self.transport(z[:,:n]).float().unflatten(-1,(4,32))
        q,k,v=x.split((8,8,16),-1)
        ids=b["id"].roll(31,1) if self.kind=="disordered" else b["id"]
        cross,mass=exchange(q,k,v,ids,b["match"],self.pool or variant=="uniform")
        reply=self.transfer(torch.cat([cross,mass.log1p()[...,None]],-1))
        if self.kind=="independent"or variant=="nocross":
            reply=reply*0.
        z=self.layers[2](torch.cat([z[:,:n]+.5*reply,z[:,n:]],1))
        raw=self.first(z[:,:n]).float()
        prior=self.prior(z,b,0)
        filters,visual=self.inspect(z[:,:n],sight,b)
        fixed=variant=="fixed"
        with torch.autocast(device_type=z.device.type,enabled=False):
            w=precision(b,raw,filters)
            message,energy=GraphUpdate.feedback(self,b,z[:,:n],raw,w,prior,fixed,"live")
            if self.outer or variant=="mute":
                message=message*0.
            if variant=="permute":
                message=message.roll(31,1)
        update=self.feedback_layer(torch.cat([raw+message.clamp(-18.,18.),visual],-1))
        z=torch.cat([z[:,:n]+.65*update,z[:,n:]],1)
        for layer in self.layers[3:]:
            z=layer(z)
        pred=raw[...,:READOUT]+self.action(z[:,:n]).float()
        second=self.prior(z,b,1)
        with torch.autocast(device_type=z.device.type,enabled=False):
            t=network_links(b,pred,precision(b,pred,filters),"live")
            response=solve(self.identity(b),t,second,fixed=fixed,mode=self.mode)
            pose=response["x"]
            uv=torch.stack([response["u"],response["v"]],-1)
            link=(pose[:,None]*b["L"]).sum(-1)-uv[...,0]+uv[...,1]
            condition=torch.stack([link,b["resid"]-link,mass.log1p()],-1)
            final=torch.cat([pose[:,None].expand_as(b["L"]),uv,condition],-1).asinh()
        out=head(pred+self.end(final).float(),pose,uv)
        out.update(first=raw,prior=prior[0],mean=second[0],energy=energy)
        return out

    def identity(self,b):
        if self.kind=="disordered":
            return dict(b,id=b["id"].roll(31,1))
        return b


class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(42+58+6*41+41,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),
                                nn.Linear(256,READOUT+6))
        self.kind="local"

    def forward(self,b,variant="live"):
        motion=b["motion"][:,None].expand(-1,b["features"].size(1),-1)
        features=torch.cat([b["features"],b["image"],b["views"].flatten(-2),motion],-1)
        raw=self.body(features).float()
        pose=raw[...,READOUT:].mean(1)
        pose=torch.cat([pose[:1]*0.,pose[1:]],0)
        out=head(raw[...,:READOUT],pose,raw[...,:2]*0.)
        out.update(first=out["raw"],prior=pose,mean=pose)
        return out
