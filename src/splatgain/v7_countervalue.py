"""Predict consequences before changing a shared camera or a shared footprint.

A corruption label describes a cause. It cannot answer whether this *particular*
bounded action would make the currently visible surface better. Keep these
two labels separate. Only measured evidence enters forward().
"""
import torch
from torch import nn
from torch.nn import functional as F
from .v7_observed_net import Observed,MEASURE,WIDTH,physical,solve,objective as classify

KINDS=("joint","pooled","outer","both","scrambled","passive")
NAMES=("live","mute","shuffle","ungated","common","noold","nobirth","nopose")


def allocation(values):
    """Shapley contributions over three continuous proposals, averaged over the six orders."""
    if values.size(-1)!=8:
        raise ValueError("all eight subsets required")
    gains=[]
    for bit in (1,2,4):
        gains.append(sum((2 if i in (0,7^bit)else 1)*(values[...,i|bit]-values[...,i])
                         for i in range(8)if not i&bit)/6.)
    return torch.stack(gains,-1)


def alternatives(parts):
    """[..., actor, (depth, coverage)] in physical units. The empty set always costs no change."""
    camera,old,new=parts.unbind(-2)
    return torch.stack((torch.zeros_like(camera),camera,old,camera+old,new,
                        camera+new,old+new,camera+old+new),-2)


def projection(b,raw,pose,old,new):
    # This linear readout and its clipping rules are identical for all learned controls.
    A=b["camera"].float().clamp(-.8,.8)
    B=b["previous"].float().clamp(-1.5,1.5)
    J=b["insert"].float().clamp(-1.5,1.5)
    p=b["levels"].float()
    ratio=raw[...,:2].softmax(-1)[...,1]*(p[...,5]>p[...,2]+.1)
    add=J[...,0]*(1.-ratio[...,None])+J[...,1]*ratio[...,None]
    c=(A@pose[:,None,None,:,None]).squeeze(-1)
    o=(B@old[:,:,None,:,None]).squeeze(-1)
    n=add*new[...,None]
    return torch.stack([c,o,n],-2)


def preview(b,raw,answer):
    p=b["levels"].float()
    z,a=b["render"][...,3:5].float().unbind(-1)
    pose=answer["pose"].clamp(-1.5,1.5)
    old=answer["old"].clamp(-1.,.7)
    birth=answer["birth"].clamp(0.,1.)
    parts=projection(b,raw,pose,old,birth)
    change=alternatives(parts)
    # Only known first/second layer estimates. No target depth or object labels.
    dz,da=change.unbind(-1)
    depth=dz+z[...,None]
    cover=da+a[...,None]
    left=(depth-p[...,2,None])*(p[...,2,None]>.25)
    right=(depth-p[...,5,None])*(p[...,5,None]>p[...,2,None]+.1)
    message=torch.stack([10.*dz,4.*da,10.*left,10.*right,4.*(cover-.50)],-1)
    return dict(pose=pose,old=old,birth=birth,parts=parts,change=change,
                forecast=message.asinh().flatten(-2))


def route(b,prior,actors,scores,variant):
    values=scores-scores[...,:1]
    gain=allocation(values)
    if variant=="common":
        gain=gain.mean(2,keepdim=True).expand_as(gain)
    if variant=="shuffle":
        gain=gain.roll(19,2)
    q=torch.sigmoid(9.*(gain-.045))
    if variant=="ungated":
        q=q*0.+1.
    keep=b["trust"].float()*(b["levels"][...,2]>.25)
    # One decision per shared unknown, weighted by the projection it can actually change.
    def weighted(w,x,dims):
        return (w*x).sum(dims)/w.sum(dims).clamp_min(.00001)
    Z=b["camera"].float().square().sum((-2,-1)).clamp_max(1.)
    B=b["previous"].float().square().sum(-2).clamp_max(1.)
    active=weighted(keep*Z,q[...,0],(1,2))
    retire=weighted(keep[...,None]*B,q[...,1,None],2)
    deposit=keep*q[...,2]
    pose=actors["pose"]*active[:,None]*(variant!="nopose")
    old=actors["old"]*retire*(variant!="noold")
    birth=actors["birth"]*deposit*(variant!="nobirth")
    projected=projection(b,prior,pose,old,birth).sum(-2)
    return dict(pose=pose,old=old,birth=birth,step=projected,values=values,shares=gain,
                factors=q,action=actors["change"])


class Consequences(Observed):
    """A real routing decision between the two halves, followed by one common external readout."""
    def __init__(self,kind="joint",width=WIDTH):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__(kind if kind in ("pooled","outer","both")else "joint",width)
        self.kind=kind
        self.feedback=nn.Sequential(nn.Linear(92,256),nn.SiLU(),nn.Linear(256,width),nn.LayerNorm(width))
        self.value=nn.Sequential(nn.Linear(92,160),nn.SiLU(),nn.Linear(160,8))
        self.credit=nn.Sequential(nn.Linear(8,96),nn.SiLU(),nn.Linear(96,width),nn.LayerNorm(width))
        nn.init.normal_(self.value[-1].weight,std=.003)
        nn.init.zeros_(self.value[-1].bias)

    def forward(self,b,variant="live"):
        if set(b)!=set(MEASURE)or variant not in NAMES:
            raise ValueError("expected only the sealed sensor tensors")
        corr=b["correction"].float()
        track=b["links"].float()
        curve=b["curvature"].float().diagonal(dim1=-2,dim2=-1)
        frame=torch.cat([corr,track,curve,corr-track[:,:6]],-1).asinh()
        direct=b["measurement"].float()
        f,p,n=direct.shape[:3]
        extra=torch.cat([direct,frame[:,None,None].expand(-1,p,n,-1)],-1)
        x=physical(b)
        context=self.query(x,b["views"],False)
        z=self.read(torch.cat([x,context],-1).flatten(0,1))
        h=z+.77*self.measure(extra.flatten(0,1))+self.positions.to(z.dtype)
        for layer in self.layers[:3]:
            h=layer(h)
        state=self.first(h).float().reshape(f,p,n,-1)
        expose=not self.external and variant!="mute"
        with torch.autocast(device_type=h.device.type,enabled=False):
            if expose:
                now=solve(state,b,True)
                options=preview(b,state,now)
                msg=torch.cat([now["message"],options["forecast"]],-1)
                if self.kind=="scrambled":
                    msg=msg.roll(19,2)
            else:
                msg=state.new_zeros(f,p,n,68)
        signal=torch.cat([state,msg],-1)
        first=self.value(signal).float().tanh()
        # The early value also alters the input to the remaining attention blocks.
        h=h+.46*self.feedback(signal.flatten(0,1))+.28*self.credit((first-first[...,:1]).flatten(0,1))
        for layer in self.layers[3:]:
            h=layer(h)
        update=state+self.refine(h).float().reshape(f,p,n,-1)
        with torch.autocast(device_type=h.device.type,enabled=False):
            solution=solve(update,b,True)
            options=preview(b,update,solution)
        out=update[...,:7]+self.final(torch.cat([update,solution["message"]],-1)).float()
        value=self.value(torch.cat([update,solution["message"],options["forecast"]],-1)).float().tanh()
        mode="ungated"if self.kind=="passive"else variant
        with torch.autocast(device_type=h.device.type,enabled=False):
            choice=route(b,update,options,value,mode)
        return dict(layer=out[...,:3],cause=out[...,3:7],prior=state,updated=update,
             current=b["render"].float()[...,3:5],trusted=b["trust"],early=first,
             candidate_pose=options["pose"],**choice)


def cost(depth,opacity,truth):
    # Bounded depth, proximity to the 10 cm boundary and loss of coverage.
    error=(depth-truth).abs()
    return .055*torch.log1p(error.clamp_max(.5)/.035)+.07*torch.sigmoid((error-.10)/.018)+.16*F.relu(.68-opacity)


def objective(out,y,variant):
    # The ordinary intervention score is not the reward of a proposed repair on natural data.
    main,stats=classify(out,y,variant)
    with torch.autocast(device_type=out["layer"].device.type,enabled=False):
        truth=y["y"].float()
        valid=(truth>=.30)&(truth<=8.)&out["trusted"]
        focus=y["center"].float()+y["sides"].float()
        base=out["current"]
        before=cost(base[...,0],base[...,1],truth)
        counter=base[...,None,:]+out["action"].detach()
        changed=cost(counter[...,0],counter[...,1],truth[...,None])
        target=((before[...,None]-changed)/.075).tanh()
        strength=target.abs().amax(-1)
        weight=valid.float()*(.4+1.8*strength+1.6*focus)
        def mean(x):
            return (weight*x).sum()/weight.sum().clamp_min(1.)
        credit=F.smooth_l1_loss(out["values"],target,reduction="none",beta=.12).mean(-1)
        shares=F.smooth_l1_loss(out["shares"],allocation(target),reduction="none",beta=.06).mean(-1)
        step=base+out["step"]
        after=cost(step[...,0],step[...,1],truth)
        actual=mean((after-before+1.4*F.relu(after-before))/.12)
        loss=main+.68*mean(credit)+.83*mean(shares)+.34*actual
    return loss,torch.stack([loss.detach(),*stats[1:4],mean(credit).detach()])
