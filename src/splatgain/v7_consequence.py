"""Directly forecast the observed benefit and cost of optical interventions at other views."""
import torch
from torch import nn
import torch.nn.functional as F
from .v7_ownership import head,exchange,WIDTH,READOUT
from .v7_competition import cues,system
from .v7_restoration import Restoration,LocalRestoration,components,condition,calibrate
from .v7_cavity import solve
from .v7_subsets import neutral

KINDS=("joint","pooled","outer","both","blind","unsupervised")


class Forecast(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encode_rows=nn.Sequential(nn.Linear(73,128),nn.SiLU(),nn.Linear(128,64))
        self.operations=nn.Parameter(torch.randn(4,64)*.03)
        self.entry=nn.Sequential(nn.Linear(256,width),nn.LayerNorm(width))
        self.hidden=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128))
        self.questions=nn.Linear(64,64)
        self.answers=nn.Linear(64,128)
        self.summary=nn.Sequential(nn.Linear(64*3,96),nn.SiLU(),nn.Linear(96,11))
        self.inject=nn.Sequential(nn.Linear(44,96),nn.SiLU(),nn.Linear(96,16))
        nn.init.normal_(self.inject[-1].weight,std=.002)
        nn.init.zeros_(self.inject[-1].bias)

    def encode(self,x):
        return self.encode_rows(x)+self.operations

    def evaluate(self,x,state,mask,pool):
        # Query-specific competition between decreasing or increasing the same old
        # peak, adding the sampled near surface or adding the proposed back layer.
        hidden,q=self.hidden(x).float().chunk(2,-1)
        q=q[...,None,:]+self.questions(state).float()
        k,v=self.answers(state).float().chunk(2,-1)
        a=(q@k.transpose(-1,-2))*.125
        if pool:
            a=a*0.
        a=a.masked_fill(~mask[...,None,:],-1.e4).softmax(-1)*mask[...,None,:]
        routed=(a@(v*k.sigmoid()))*(.5+q.sigmoid())
        proposals=torch.cat([state,routed,hidden[...,None,:].expand_as(routed)],-1)
        forecast=self.summary(proposals).float()
        feedback=self.inject((forecast*mask[...,None]).flatten(-2)).float()
        return forecast,feedback


class Consequence(Restoration):
    def __init__(self,kind="joint",width=WIDTH):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__(kind if kind in KINDS[:4]else "joint",width)
        self.kind=kind
        self.utility=Forecast(width)

    # Keep the preregistered I computation unchanged in its own module.
    # Here the measured action alternatives enter both before attention and
    # after the conditional restoration message, before the terminal solve.
    def forward(self,b,variant="live"):
        if "unseen"in b:
            raise ValueError("supervision is not a model input")
        inputs=b["consequence"]
        usable=b["allowed"]
        if self.kind=="blind"or variant=="zero_offer":
            inputs=inputs*0.
        if variant=="wrong_offer":
            inputs=inputs.roll(23,1)
        if variant in ("zero_offer","wrong_offer"):
            variant="live"
        action_state=self.utility.encode(inputs)
        token=self.utility.entry((action_state*usable[...,None]).flatten(-2))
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
        z=torch.cat([z+.35*token,self.motion(b["motion"])[:,None]],1)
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
        outcome,context_update=self.utility.evaluate(z[:,:n],action_state,usable,self.pool)
        induced=self.induced(z[:,:n]).float()+.35*context_update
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
                     delta=delta,attention=attention,untaught=False,outcome=outcome,
                     no_future_loss=self.kind=="unsupervised",**role)
        return value


class LocalConsequence(LocalRestoration):
    def __init__(self):
        super().__init__()
        self.feed=nn.Sequential(nn.Linear(73*4,128),nn.SiLU(),nn.Linear(128,42))
        self.assess=nn.Sequential(nn.Linear(73+16+4+4,128),nn.SiLU(),nn.Linear(128,11))

    def forward(self,b,variant="live"):
        if "unseen"in b:
            raise ValueError("supervision is not a model input")
        witness=b["consequence"]
        if variant=="zero_offer":
            witness=witness*0.
        elif variant=="wrong_offer":
            witness=witness.roll(23,1)
        raw=super().forward(dict(b,features=b["features"]+.35*self.feed(witness.flatten(-2))))
        h=torch.cat([raw["raw"],raw["confidence"],raw["restoration"]],-1)
        panel=torch.cat([witness,h[...,None,:].expand(*witness.shape[:-1],h.size(-1))],-1)
        raw.update(outcome=self.assess(panel).float(),no_future_loss=False)
        return raw
