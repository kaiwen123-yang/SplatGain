"""Multi-surface edits with a differentiable pose response and no enumerated actions."""
import torch
from torch import nn
from torch.nn import functional as F
from .v3ah_choices import Block

KINDS=("joint","plain","pool")
SWITCHES=("on","mute","shift","fixed","round","front","retain")


def eliminate(b,raw,*,fixed=False):
    """Minimize sum w (e - J x - l u)^2 + a(u-m)^2 + 8 ||x||^2.

    x is one source-relative 6-vector shared by all its proposals. Other views
    serve as fixed witnesses in this linearization. Each ray has one offset u.
    Factor the 6x6 Schur complement, never a dense pixel covariance.
    """
    n=len(raw)
    w=b["weight"]*(.1+1.8*raw[...,0].sigmoid()[...,None])
    prior=1.+3*raw[...,1].sigmoid()
    mean=.5*raw[...,2].tanh()*b["active"]
    j=b["J"]
    t=b["derivative"]
    r=b["error"]
    h=prior+(t.square()*w).sum(-1)
    force=mean*prior+(w*t*r).sum(-1)
    cross=(j*(w*t)[...,None]).sum(-2)
    u0=force/h
    jj=j.reshape(n,-1,6)
    y=(jj.transpose(1,2)@(w*r).reshape(n,-1,1))
    H=jj.transpose(1,2)@(jj*w.reshape(n,-1,1))
    C=cross.reshape(n,-1,6)
    H=H-C.transpose(1,2)@(C/h.reshape(n,-1,1))
    y=y-C.transpose(1,2)@u0.reshape(n,-1,1)
    H=H+8*torch.eye(6,dtype=H.dtype,device=H.device)
    if fixed:
        x=torch.zeros_like(y[...,0])
    else:
        x=torch.linalg.solve(H,y).squeeze(-1)
        x=torch.cat([x[:1]*0,x[1:]],0)
    induced=(cross*x[:,None,None,:]).sum(-1)
    u=u0-induced/h
    delta=(j*x[:,None,None,None,:]).sum(-1)+t*u[...,None]
    after=(w*(r-delta).square()).sum(-1)+prior*(u-mean).square()
    gain=(w*r.square()).sum(-1)+prior*mean.square()-after
    msg=torch.cat([u,u0,induced/h,gain.asinh(),w.sum(-1),h.log(),
                   x[:,None].expand(-1,raw.size(1),-1)],-1)
    return x,u,msg


def multiply(a,b):
    av,bv=a[...,1:],b[...,1:]
    return torch.cat([a[...,:1]*b[...,:1]-(av*bv).sum(-1,keepdim=True),
                      a[...,:1]*bv+b[...,:1]*av+torch.cross(av,bv,dim=-1)],-1)


def transport(b,twist,offset):
    # Same bounded transform for every local element owned by this source.
    x=torch.tanh(twist)
    axis=.005*x[:,3:]
    q=F.normalize(torch.cat([torch.ones_like(axis[:,:1]),axis],-1),dim=-1)[:,None,None,:]
    pivot=b["origin"][:,None,None]
    p=b["xyz"]-pivot+b["rays"]*(.02*torch.tanh(offset))[...,None]
    v=2*torch.cross(q[...,1:].expand_as(p),p,dim=-1)
    shift=p+q[...,:1]*v+torch.cross(q[...,1:].expand_as(v),v,dim=-1)
    return pivot+shift+.02*x[:,None,None,:3],q


def submit(b,raw,x,u,switch):
    # Per-ray logits are continuous. There is no shared delete switch for an entire tile.
    field=b["field"]
    p,q=transport(b,x,u)
    ids=b["old"].flatten()
    active=b["active"][:,:,0].reshape(-1,1).float()
    old=field[ids]
    oldraw=raw[:,:,0].flatten(0,1)
    width=old[:,7:10]*torch.exp(.6*oldraw[:,4:7].tanh())
    alpha=old[:,10:11]*(1.-.85*torch.sigmoid(oldraw[:,3:4]-2.8))
    color=(old[:,11:]+.12*oldraw[:,8:11].tanh()).clamp(0.,1.)
    moved=multiply(q[:,:,0,:].expand(-1,b["old"].size(1),-1).reshape(-1,4),old[:,3:7])
    angle=.35*oldraw[:,7].tanh()
    zero=angle*0.
    moved=multiply(moved,torch.stack([angle.cos(),zero,zero,angle.sin()],-1))
    edit=torch.cat([p[:,:,0].reshape(-1,3),moved,width,alpha,color],-1)
    count=field.new_zeros(len(field),1).index_add_(0,ids,active)
    diff=torch.zeros_like(field).index_add_(0,ids,(edit-old)*active)/count.clamp_min(1.)
    revised=field+diff
    if switch=="retain":
        revised=field
    else:
        revised=torch.cat([revised[:,:3],F.normalize(revised[:,3:7],dim=-1),revised[:,7:]],-1)
    # Split the foreground along the estimated tangent; keep both flanks independent.
    r=raw[:,:,1:]
    angle=b["angle"][...,None]+.4*r[...,7].tanh()
    h=angle*.5
    z=torch.zeros_like(h)
    local=torch.stack([h.cos(),z,z,h.sin()],-1)
    world=multiply(q.expand_as(local),multiply(b["rot"][:,None,None,:].expand_as(local),local))
    base=r.new_tensor([[.94,2.3,.27],[1.65,2.4,.38],[1.65,2.4,.38]])
    shape=base*b["scale"][...,None].clamp_min(.0001)*torch.exp(.95*r[...,4:7].tanh())
    if switch=="round":
        radius=(shape[...,0:1]*shape[...,1:2]).sqrt()
        shape=torch.cat([radius,radius,shape[...,2:]],-1)
    bias=r.new_tensor([-.7,-1.8,-1.8])
    opacity=(r[...,3]+bias).sigmoid()*b["eligible"]
    if switch=="front":
        opacity=opacity*r.new_tensor([1.,0.,0.])
    rgb=(b["rgb"][:,:,1:]+.12*r[...,8:11].tanh()).clamp(0.,1.)
    extra=torch.cat([p[:,:,1:],world,shape,opacity[...,None],rgb],-1).reshape(-1,14)
    return torch.cat([revised,extra[b["eligible"].flatten()]],0)


class LayerUpdate(nn.Module):
    """Same backbone, dimensions and terminal solve across controlled branches."""
    def __init__(self,kind="joint",width=768,heads=12):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind=kind
        self.input=nn.Sequential(nn.Linear(62,width),nn.LayerNorm(width))
        self.layers=nn.ModuleList(Block(width,heads,kind=="pool")for _ in range(6))
        self.response=nn.Sequential(nn.Linear(30,width),nn.LayerNorm(width))
        self.output=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,44))for _ in range(2))
        for head in self.output:
            nn.init.normal_(head[-1].weight,std=.001)
            nn.init.zeros_(head[-1].bias)

    def forward(self,b,switch="on"):
        if switch not in SWITCHES:
            raise ValueError(switch)
        z=self.input(b["features"])
        for block in self.layers[:3]:
            z=block(z)
        first=self.output[0](z).float().unflatten(-1,(4,11))
        with torch.autocast(device_type=z.device.type,enabled=False):
            if self.kind=="plain":
                # No inner solve. Use a matched 30-channel feedforward projection.
                message=first.flatten(-2)[...,:30]
            else:
                _,_,message=eliminate(b,first)
            if switch=="shift":
                message=message.roll(1,1)
        adapted=self.response(message)
        if switch!="mute":
            z=z+adapted.to(z.dtype)
        for block in self.layers[3:]:
            z=block(z)
        final=first+self.output[1](z).float().unflatten(-1,(4,11))
        with torch.autocast(device_type=z.device.type,enabled=False):
            x,u,_=eliminate(b,final,fixed=switch=="fixed")
            return submit(b,final,x,u,switch),x,u,final
