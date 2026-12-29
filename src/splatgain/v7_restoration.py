"""Differentiate induced changes from repairs on a measured reference surface.

A local scope is removed before testing which subsets need to be restored.
External controls see the same measurements and role bits. They have no
intermediate solution and no learned layer after the terminal solution.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .v7_ownership import head,exchange,WIDTH,READOUT
from .v7_competition import Competition,LocalCompetition,cues,system
from .v7_cavity import solve
from .v7_subsets import descriptor,neutral
from .v7_factorial import decompose

KINDS=("joint","pooled","outer","both","detached","untaught")


def components(r):
    # First four outputs locate perturbations. The next seven predict the signed
    # advantage over the initial state of each nonempty restoration subset.
    advantage=r[...,4:11]
    effect,_=decompose(-torch.cat([advantage[...,:1]*0.,advantage],-1))
    return dict(restoration=r[...,:4],predicted=advantage,effect=effect,
                shift=3.*torch.tanh(r[...,11:14]/3.),membership=r[...,14],weight=r[...,15])


def condition(data,terms,prior,fixed):
    # Conditional observations use the deleted site's pose, not its own posterior.
    r=solve(data,terms,prior,leave=True,fixed=fixed)
    pose,old=r["other"],r["old"]
    uncertainty=r["variance"][...,6,6].clamp_min(0.)
    response=descriptor(data,terms,pose,old,uncertainty)
    d=data["res_rgb"]-(data["J_rgb"]*pose[...,None,:]).sum(-1)
    u=data["old_rgb"]-data["B_rgb"]*old[...,None]
    return response,torch.stack([d,u],-1)


def calibrate(terms,role):
    W,Q,link,old,new=terms
    keep,c,m,n=role["restoration"].softmax(-1).unbind(-1)
    support=role["effect"].tanh()
    moved=role["membership"].sigmoid()
    # Priors stay positive even when disagreeing effects cancel.
    w=W*(.75+.60*c+.22*support[...,0])[...,None]
    q=Q*(.76+.48*m+.35*moved+.18*support[...,1])[...,None]
    adjusted=link*(1.07-.77*n)
    old=old*(1.50-.82*m-.37*moved)
    new=new*(1.18-.75*n-.12*support[...,2])
    return w,q,adjusted,old,new


class Restoration(Competition):
    def __init__(self,kind="joint",width=WIDTH):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__(kind if kind in KINDS[:4]else "outer"if kind=="detached"else "joint",width)
        self.kind=kind
        self.interpreter=nn.Sequential(nn.Linear(15,64),nn.SiLU(),nn.Linear(64,128))
        self.inquire=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128))
        self.message=nn.Sequential(nn.Linear(4*32,width),nn.LayerNorm(width))
        self.induced=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,16))
        # This end is applied before the terminal elimination in all five control types.
        self.end=nn.Sequential(nn.Linear(16+4+3,96),nn.SiLU(),nn.Linear(96,READOUT))
        for layer in (self.induced[-1],self.end[-1]):
            nn.init.normal_(layer.weight,std=.002)
            nn.init.zeros_(layer.bias)

    def read(self,z,record,uniform=False):
        code=self.interpreter(record)
        key,val=code.float().chunk(2,-1)
        a,b=self.inquire(z).float().chunk(2,-1)
        # Four role-conditioned queries inspect the same eight hypothetical restorations.
        q=a.unflatten(-1,(4,16))[...,None,:,:]
        k=key.unflatten(-1,(4,16))
        val=val.unflatten(-1,(4,16))
        temp=b.unflatten(-1,(4,16))[...,None,:,:]
        raw=(F.normalize(q,dim=-1)*F.normalize(k,dim=-1)).sum(-1)*4.
        if self.pool or uniform:
            raw=raw*0.
        weights=raw.softmax(-2)
        base=(q.sigmoid()+k.sigmoid())*.5
        high=val*base
        low=val*(temp-k).sigmoid()
        values=(weights[...,None]*torch.cat([high,low],-1)).sum(-3).flatten(-2)
        return self.message(values),weights

    def forward(self,b,variant="live"):
        allowed=("live","fixed","mute","permute","nocross","noimage","uniform","blind","novote","shuffle")
        if variant not in allowed:
            raise ValueError(variant)
        n=b["id"].size(1)
        raw_photo=b["evidence_rgb"]
        context=cues(b)
        sight=self.sight(b["views"])
        image=b["image"] if variant!="noimage"else b["image"]*0.
        z=self.input(torch.cat([b["features"],image,sight.mean(-2)],-1))
        radiance,mass=self.combine(z,raw_photo,0,uniform=variant=="uniform")
        z=z+.55*self.colour[0](torch.cat([radiance,context],-1))
        z=torch.cat([z,self.motion(b["motion"])[:,None]],1)
        for layer in self.layers[:2]:
            z=layer(z)
        h=self.transport(z[:,:n]).float().unflatten(-1,(4,32))
        q,k,v=h.split((8,8,16),-1)
        ids=b["id"].roll(29,1) if variant=="shuffle"else b["id"]
        cross,count=exchange(q,k,v,ids,b["match"],self.pool or variant=="uniform")
        reply=self.transfer(torch.cat([cross,count.log1p()[...,None]],-1))
        if variant=="nocross":
            reply=reply*0.
        z=self.layers[2](torch.cat([z[:,:n]+.5*reply,z[:,n:]],1))
        raw=self.first(z[:,:n]).float()
        prior=self.prior(z,b,0)
        weight,visual=self.inspect(z[:,:n],sight,b)
        fixed=variant=="fixed"
        with torch.autocast(device_type=z.device.type,enabled=False):
            if self.outer or variant=="mute":
                record,current=neutral(raw),None
            else:
                data,terms=system(b,raw,weight,mass,True)
                record,current=condition(data,terms,prior,fixed)
            if variant=="permute":
                record=record.roll(31,1)
                if current is not None:
                    current=current.roll(31,1)
            if variant=="blind":
                record=neutral(raw)
        update=self.feedback_layer(torch.cat([raw,visual],-1))
        body=z[:,:n]+.65*update
        condition_msg,attention=self.read(body,record,variant=="uniform")
        body=body+.52*condition_msg
        features,posterior=self.combine(body,raw_photo,1,corrected=current,uniform=variant=="uniform")
        body=body+.45*self.colour[1](torch.cat([features,context],-1))
        z=torch.cat([body,z[:,n:]],1)
        for layer in self.layers[3:]:
            z=layer(z)
        pred=raw[...,:READOUT]+self.action(z[:,:n]).float()
        second=self.prior(z,b,1)
        confidence=self.confidence(z[:,:n]).float()
        induced=self.induced(z[:,:n]).float()
        role=components(induced)
        feed=self.end(torch.cat([induced,confidence,role["effect"]],-1)).float()
        if variant!="novote":
            pred=pred+feed
        with torch.autocast(device_type=z.device.type,enabled=False):
            data,terms=system(b,pred,weight,posterior,True)
            if variant!="novote":
                terms=calibrate(terms,role)
            if self.kind=="detached":
                terms=tuple(x.detach()for x in terms)
                priors=tuple(x.detach()for x in second)
            else:
                priors=second
            result=solve(data,terms,priors,fixed=fixed)
            pose=result["x"]
            uv=torch.stack([result["u"],result["v"]],-1)
            delta=result["delta"][b["id"]]*b["match"][...,None]
        value=head(pred,pose,uv)
        value.update(first=raw,prior=prior[0],mean=second[0],confidence=confidence,
                     delta=delta,attention=attention,untaught=self.kind=="untaught",**role)
        return value


class LocalRestoration(LocalCompetition):
    def __init__(self):
        super().__init__()
        self.body[-1]=nn.Linear(256,READOUT+10+16)

    def forward(self,b,variant="live"):
        motion=b["motion"][:,None].expand(-1,b["id"].size(1),-1)
        x=torch.cat([b["features"],b["image"],b["views"].flatten(-2),motion,
                     b["evidence_rgb"].flatten(-3),cues(b)],-1)
        raw=self.body(x).float()
        pose=raw[...,READOUT:READOUT+6].mean(1)
        pose=torch.cat([pose[:1]*0.,pose[1:]],0)
        out=head(raw[...,:READOUT],pose,raw[...,:2]*0.)
        out.update(first=out["raw"],prior=pose,mean=pose,confidence=raw[...,READOUT+6:READOUT+10],
                   delta=raw[...,:3]*0.,**components(raw[...,READOUT+10:]))
        return out
