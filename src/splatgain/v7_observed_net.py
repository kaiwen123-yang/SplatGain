"""Direct re-registration evidence in the shared camera, splat and birth normal system."""
import torch
from torch import nn
from torch.nn import functional as F
from .v7_aperture_net import Aperture,physical,CUES,WIDTH,labels
from .v7_aperture_solve import joint

KINDS=("joint","pooled","outer","both","no_prior")
MEASURE=(*CUES,"measurement","correction","links","curvature")


def solve(raw,b,observed=True):
    raw=raw.float()
    z,alpha=b["render"].float()[...,3:].unbind(-1)
    p=b["levels"].float()
    front,back=p[...,2],p[...,5]
    valid=b["trust"]&(front>.25)
    body=raw[...,:3].softmax(-1)
    role=raw[...,3:7].softmax(-1)
    f=body[...,0]*(front>.25)
    r=body[...,1]*(back>front+.1)
    mass=(f+r).clamp_min(.001)
    sensor=b["measurement"].float()
    # The measured surface is optional. Around a hole a valid depth can still be a false near return.
    raw_difference=sensor[...,9].sinh()/25.+front-z
    trust=raw[...,20].sigmoid()*sensor[...,8]*observed/(1.+(.10*raw_difference*10.).square())
    mean=f*(front-z)+r*(back-z)
    difference=mean*(1.-trust)+trust*raw_difference
    support=(mass+trust*(1.-mass))*(.85-alpha).clamp_min(0.)
    y=torch.stack([difference+.025*raw[...,7].tanh(),support+.05*raw[...,8].tanh()],-1)
    weights=(.18+1.52*raw[...,9:11].sigmoid())*raw.new_tensor([8.,2.])*valid[...,None]
    A=b["camera"].float().clamp(-.8,.8)*weights[...,None]
    B=b["previous"].float().clamp(-1.5,1.5)*weights[...,None]
    additions=b["insert"].float().clamp(-1.5,1.5)
    mix=(r/mass)[...,None]
    new=(additions[...,0]*(1.-mix)+additions[...,1]*mix)*weights
    y=y.clamp(-.55,.55)*weights
    link=b["links"].float()
    absolute=b["correction"].float()
    rel=link[:,:6]
    trusted=(link[:,6:7]*5.).clamp(0.,1.)
    weights0=raw[...,21:24].mean((1,2))
    pi=torch.cat([weights0[:,:1]+2.6+trusted,weights0[:,1:2]-.7,weights0[:,2:]],-1).softmax(-1)
    prior=(pi[:,:1]*rel+pi[:,1:2]*absolute).clamp(-2.5,2.5)*observed
    prior=prior+.24*raw[...,14:20].mean((1,2)).tanh()
    pose_w=(12.+1600.*raw[...,13].mean((1,2)).sigmoid())[:,None].expand_as(prior)
    old_w=.48+10.*raw[...,11].mean(-1).sigmoid()*(1.-.7*role[...,2].mean(-1))
    old_w=old_w[...,None].expand(*old_w.shape,8)
    new_w=.28+6.*raw[...,12].sigmoid()*(1.-.7*role[...,3])
    res=joint(A,B,new,y,prior,pose_w,old_w,new_w)
    term=[res[k]for k in ("camera_motion","old_motion","admission","residual","prior_gap",
                       "other_camera","other_old","unseen","leverage")]
    res["message"]=torch.cat([*term,y,res["birth"][...,None],role,body],-1).asinh()
    return res


class Observed(Aperture):
    def __init__(self,kind="joint",width=WIDTH):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__("joint"if kind=="no_prior"else kind,width)
        self.kind=kind
        self.measure=nn.Sequential(nn.Linear(50,256),nn.SiLU(),nn.Linear(256,width),nn.LayerNorm(width))
        self.first=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,24))
        self.refine=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,24))
        self.feedback=nn.Sequential(nn.Linear(52,256),nn.SiLU(),nn.Linear(256,width),nn.LayerNorm(width))
        self.final=nn.Sequential(nn.Linear(52,128),nn.SiLU(),nn.Linear(128,7))
        for layer in (self.first,self.refine,self.final):
            nn.init.normal_(layer[-1].weight,std=.002)
            nn.init.zeros_(layer[-1].bias)

    def forward(self,b,variant="live"):
        if set(b)!=set(MEASURE)or variant not in ("live","mute","misplace","no_pose","no_tracks","no_image","uniform"):
            raise ValueError("expected direct RGB-D writes and no targets")
        permitted=self.kind!="no_prior"and variant!="no_pose"
        a=b["correction"].float()
        links=b["links"].float()
        curvature=b["curvature"].float().diagonal(dim1=-2,dim2=-1)
        frame=torch.cat([a,links,curvature,a-links[:,:6]],-1).asinh()*permitted
        measure=b["measurement"].float()
        if variant=="no_image":
            measure=measure*0.
            b=dict(b,measurement=measure)
        f,p,n=measure.shape[:3]
        physical_rows=physical(b)
        inputs=torch.cat([measure,frame[:,None,None].expand(-1,p,n,-1)],-1)
        context=self.query(physical_rows,b["views"],variant=="uniform")
        if variant=="no_tracks":
            context=context*0.
        features=self.read(torch.cat([physical_rows,context],-1).flatten(0,1))
        h=features+.77*self.measure(inputs.flatten(0,1))+self.positions.to(features.dtype)
        for block in self.layers[:3]:
            h=block(h)
        prior=self.first(h).float().reshape(f,p,n,-1)
        with torch.autocast(device_type=h.device.type,enabled=False):
            if self.external or variant=="mute":
                msg=prior.new_zeros(f,p,n,28)
            else:
                msg=solve(prior,b,permitted)["message"]
                if variant=="misplace":
                    msg=msg.roll(19,2)
        h=h+.58*self.feedback(torch.cat([prior,msg],-1).flatten(0,1))
        for block in self.layers[3:]:
            h=block(h)
        updated=prior+self.refine(h).float().reshape(f,p,n,-1)
        with torch.autocast(device_type=h.device.type,enabled=False):
            answer=solve(updated,b,permitted)
        out=updated[...,:7]+self.final(torch.cat([updated,answer["message"]],-1)).float()
        return dict(layer=out[...,:3],cause=out[...,3:],prior=prior,updated=updated,**answer)


def objective(out,y,variant):
    actual=y["label"].long()
    cause,usable=labels(y,variant)
    def ce(logits,truth,weight):
        loss=F.cross_entropy(logits.flatten(0,-2),truth.flatten(),reduction="none",ignore_index=-1)
        return (loss.reshape_as(truth)*weight).sum()/weight.sum().clamp_min(1.)
    special=((actual==0)&y["center"])|((actual==1)&y["sides"])
    valid=actual>=0
    weights=valid.float()*(1.+.5*special.float())
    layer=ce(out["layer"],actual,weights)
    prior=ce(out["prior"][...,:3],actual,weights)
    scale=usable.float()*(.5+(cause>0).float())
    role=ce(out["cause"],cause,scale)
    early=ce(out["prior"][...,3:7],cause,scale)
    correction=y["pose"].float()*(variant!="real")
    cam=F.smooth_l1_loss(out["pose"],correction,beta=.2)
    distribution=out["layer"].softmax(-1)
    error=(distribution-F.one_hot(actual.clamp_min(0),3).float()).square().sum(-1)
    brier=(error*valid).sum()/valid.sum().clamp_min(1.)
    loss=layer+.18*prior+.60*role+.18*early+.72*cam+.48*brier
    return loss,torch.stack([loss,layer,role,cam,brier]).detach()
