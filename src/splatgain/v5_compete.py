"""Visibility-constrained continuous alternatives, including an exact no-birth region."""
import torch
from torch import nn
from .v5_layers import LayerUpdate,eliminate,submit


def constraint(b,raw):
    # Shared response of foreground and two flanks to changing the centre peak.
    # e>0 means a measured layer is missing in front of the current readout.
    alpha,error,color=b["witness"].unbind(-1)
    supported=b["weight"][:,:,1:].sum(-1)
    reliable=supported/(1+supported)
    uncovered=((.68-alpha)/.36).clamp(0,1)
    closer=((error-.018)/.075).clamp(0,1)
    texture=((color-.045)/.15).clamp(0,1)
    old_bad=((-error-.025)/.085).clamp(0,1)*alpha
    need=torch.maximum(uncovered,closer)*(.25+.75*reliable)
    detail=(b["score"]>1).float()
    # A local three-ray image of the proposed centre. Off-axis probes have
    # attenuation exp(-0.5 (r/sigma)^2). The current width is model-dependent.
    near=b["xyz"][:,:,1]
    sides=b["xyz"][:,:,2:4]
    diff=(b["rays"][:,:,2:4]-b["rays"][:,:,1:2]).norm(dim=-1)
    focal=(near-b["origin"][:,None]).norm(dim=-1)/b["scale"][:,:,0].clamp_min(.0001)
    dist=diff*focal[...,None]
    sigma=.94*torch.exp(.95*raw[:,:,1,4].tanh())
    intercept=torch.exp(-.5*(dist/sigma[...,None]).square())
    depth=(sides-near[:,:,None])*b["rays"][:,:,1:2]
    separate=(depth.sum(-1)>.10).float()*b["active"][:,:,2:4]
    # Maximize each edit's linear utility minus movement cost and overlapping
    # support loss. Coordinate sweeps include a zero optimum on a whole interval.
    benefit=need+.24*texture*reliable-.12*(1-need)
    benefit=benefit+torch.cat([.4*detail[...,None],torch.zeros_like(need[...,1:])],-1)*reliable
    old=old_bad.amax(-1).unsqueeze(-1)
    gain=torch.cat([old-.1,benefit],-1)
    legal=torch.cat([b["active"][:,:,:1],b["eligible"]],-1)
    score=(gain+.38*raw[...,3].tanh())*legal
    spill=intercept*separate
    q=score.clamp(0,1)
    for _ in range(3):
        # Old removal is allowed only if measured through or effectively replaced.
        remove=(score[...,:1]+.2*q[...,1:2]*old).clamp(0,.9)*legal[...,:1]
        fg=(score[...,1:2]-(spill*(.7+q[...,2:])).sum(-1,keepdim=True)).clamp(0,1)
        rear=(score[...,2:]-.55*fg*spill-.3*separate).clamp(0,1)
        q=torch.cat([remove,fg,rear],-1)
    return q,gain


def solve(b,raw,fixed):
    q,gain=constraint(b,raw)
    # Weight old and new rows before eliminating depth offsets and the pose,
    # so changing an admission alters the shared Hessian and force.
    accepted=torch.cat([1-q[...,:1],q[...,1:]],-1)
    bundle=dict(b,weight=b["weight"]*accepted[...,None])
    x,u,m=eliminate(bundle,raw,fixed=fixed)
    return x,u,m,q,gain


def apply(b,raw,x,u,q,switch):
    orig=b["field"]
    n=len(orig)
    # Give old centres a separate prior. Do not move reliable background every time.
    g=submit(b,raw,x*.25,u*.5,switch)
    ids=b["old"].reshape(-1)
    enabled=b["active"][:,:,0].reshape(-1,1).float()
    quality=(q[:,:,0:1]+.08*q[:,:,1:2]).clamp(max=1.)
    num=orig.new_zeros(n,1).index_add_(0,ids,enabled)
    mix=orig.new_zeros(n,1).index_add_(0,ids,quality.reshape(-1,1)*enabled)/num.clamp_min(1)
    changed=orig+(g[:n]-orig)*mix
    rotated=torch.nn.functional.normalize(changed[:,3:7],dim=-1)
    changed=torch.cat([changed[:,:3],rotated,changed[:,7:]],1)
    extra=g[n:]
    action=q[:,:,1:].reshape(-1)[b["eligible"].reshape(-1)]
    new=torch.cat([extra[:,:10],extra[:,10:11]*action[:,None],extra[:,11:]],1)
    return torch.cat([changed,new],0)


class WitnessUpdate(LayerUpdate):
    def __init__(self,kind="joint",width=768,heads=12):
        super().__init__(kind,width,heads)
        self.observation=nn.Linear(9,width)
        self.response=nn.Sequential(nn.Linear(38,width),nn.LayerNorm(width))

    def forward(self,b,switch="on"):
        z=self.input(b["features"])+self.observation(b["witness"].flatten(-2))
        for layer in self.layers[:3]:
            z=layer(z)
        first=self.output[0](z).float().unflatten(-1,(4,11))
        with torch.autocast(device_type=z.device.type,enabled=False):
            if self.kind=="plain":
                msg=first.flatten(-2)[...,:38]
            else:
                _,_,m,a,gain=solve(b,first,getattr(self,"fixed_inner",False))
                msg=torch.cat([m,a,gain],-1)
            if switch=="shift":
                msg=msg.roll(1,1)
        if switch!="mute":
            z=z+self.response(msg).to(z.dtype)
        for layer in self.layers[3:]:
            z=layer(z)
        final=first+self.output[1](z).float().unflatten(-1,(4,11))
        with torch.autocast(device_type=z.device.type,enabled=False):
            x,u,_,q,_=solve(b,final,switch=="fixed")
            return apply(b,final,x,u,q,switch),x*.25,u*.5,final
