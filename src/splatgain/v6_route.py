"""Interleave camera and surface attention. Credit is fixed during each solve."""
import torch
from torch import nn
from torch.nn import functional as F
from .v6_relation import RelationUpdate,lifted,write

VARIANTS=("route","gated","shuffled","external","frame","flat")


def order(b):
    """Local windows in space, independent of the observed camera order."""
    p=b["xyz"][:,:,1].flatten(0,1)
    # 21 bits per axis, 2 cm bins. x, y and z bits are interleaved.
    cell=(p*50).floor().long().clamp(-1048576,1048575)+1048576
    def spread(x):
        x=(x|(x<<32))&0x1f00000000ffff
        x=(x|(x<<16))&0x1f0000ff0000ff
        x=(x|(x<<8))&0x100f00f00f00f00f
        x=(x|(x<<4))&0x10c30c30c30c30c3
        return (x|(x<<2))&0x1249249249249249
    key=spread(cell[:,0])|(spread(cell[:,1])<<1)|(spread(cell[:,2])<<2)
    return key.masked_fill(~b["active"][:,:,1].flatten(),torch.iinfo(torch.int64).max).argsort(stable=True)


def profile_loss(d,pred,alpha,valid):
    """Penalize the worst of eight constraints of a *single* profile at a time."""
    vals=[]
    for r in (3,7):
        for dy,dx in ((0,r),(r,0),(r,r),(r,-r)):
            def side(x,s):
                return x.roll((s*dy,s*dx),(-2,-1))
            inside=valid.clone()
            inside[:,:r]=False
            inside[:,-r:]=False
            inside[:,:,:r]=False
            inside[:,:,-r:]=False
            parts=[]
            for s in (0,-1,1):
                z=side(d,s)
                v=side(pred,s)
                if s:
                    inside=inside&side(valid,s)&(z-d>.100001)
                    parts.append((.12-v+pred)/.1)
                parts.extend([((v-z).abs()-.08)/.1,(.6-side(alpha,s))/.35])
            worst=torch.stack(parts).amax(0)
            # Avoid making a single distant outlier dominate all the other terms.
            vals.append((torch.log1p(F.softplus(worst))*inside).sum()/inside.sum().clamp_min(1))
    return torch.stack(vals).mean()


class RouteUpdate(RelationUpdate):
    # Same learned capacity for all six trained controls.
    parameter_count=RelationUpdate.parameter_count+11*768

    def __init__(self,kind="route"):
        if kind not in VARIANTS:
            raise ValueError(kind)
        super().__init__("pooled" if kind in ("gated","flat") else "outside" if kind=="external" else "aligned")
        self.path=kind
        if kind=="flat":
            self.mode="average"
        self.support=nn.Linear(10,768)
        self.double_damping=False
        self.unprotected=False

    def forward(self,b,switch="on"):
        perm=order(b)
        if self.path=="shuffled":
            # Deterministic reassignment, retaining the same sequence and group sizes.
            perm=(perm*1543+97)%len(perm)
        return super().forward(dict(b,perm=perm),switch)

    def mix(self,b,z,start):
        if start==0:
            c=b["credit"][b["old"]]
            z=z+self.support(torch.log1p(c)*b["active"][:,:,0,None]/6)
        for j in range(start,start+3):
            if j in (1,2,4,5) and self.path!="frame":
                ix=b["perm"].roll(16 if j in (2,5) else 0)
                rows=z.flatten(0,1)[ix].reshape(-1,32,z.size(-1))
                y=self.layers[j](rows).flatten(0,1)
                z=torch.empty_like(y).index_copy_(0,ix,y).view_as(z)
            else:
                z=self.layers[j](z)
        return z

    def act(self,b,raw,q,switch):
        a=lifted(b,raw,q,switch)
        if self.unprotected:
            return a
        good,_,reveal=b["credit"][b["old"]][...,:3].unbind(-1)
        allow=((reveal-1.5*good)/(reveal+3.)).clamp(0,1)
        votes=b["weight"][:,:,1:].sum(-1)
        guard=(votes+.25)/(votes+.25+1.5*b["through"][:,:,1:].sum(-1))
        return torch.cat([a[:,:,:1]*allow[...,None],a[:,:,1:]*guard],-1)

    def finish(self,b,final,x,u,action,switch):
        if self.double_damping:
            return super().finish(b,final,x,u,action,switch)
        # v5_compete.apply applies .25 and .5 already. Return exactly the twist sent to transport.
        return write(b,final,x,u,action,switch)
