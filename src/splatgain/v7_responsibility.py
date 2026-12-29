"""One-pass RGB-D updater with cross-fitted pose, old surface and birth hypotheses."""
import torch
from torch import nn
from torch.nn import functional as F
from .v3ah_choices import Block
from .v5_layers import multiply
from .v7_system import message,precision,schur

KINDS=("joint","pooled","outer","both","shuffled","unlabelled")
SWITCH=("live","fixed","retain","nobirth","mute","permute","neutral","protect")
WIDTH=768


def update(b,r,x,uv,variant):
    """Map a posterior to common per-camera rigid motion and continuous Gaussian edits."""
    p=r[...,:4].softmax(-1)
    stay,cam,old,new=p.unbind(-1)
    valid=b["legal"].float()
    support=b["confirm"].sum(-1)
    breach=b["conflict"].sum(-1)
    through=b["through"].sum(-1)
    stable=b["stable"].sum(-1)
    free=(through+.5)/(through+stable+1.)
    reliable=(support+.30)/(support+1.+2.*breach)
    # Respect uncertainty. Weak single rays cannot carry a fully opaque large surface.
    birth=valid*reliable*(new+.48*old+.08*cam)
    retire=b["match"]*old*free
    if variant=="retain":
        retire=retire*0
    if variant=="nobirth":
        birth=birth*0.
    if variant=="protect":
        retire=retire*((through>stable+1)&(support>1))
        birth=birth*((breach==0)&(support>=2))
    x=2.5*torch.tanh(x/2.5)
    v=.02*torch.tanh(uv[...,1])+.004*r[...,18].tanh()
    a=.005*x[:,3:]
    quat=F.normalize(torch.cat([torch.ones_like(a[:,:1]),a],1),dim=-1)[:,None]
    point=b["point"]-b["origin"][:,None]+v[...,None]*b["ray"]
    hv=2*torch.cross(quat[...,1:].expand_as(point),point,dim=-1)
    new_xyz=b["origin"][:,None]+point+quat[...,:1]*hv+torch.cross(quat[...,1:].expand_as(hv),hv,dim=-1)+.02*x[:,None,:3]
    angle=.5*b["angle"]+.4*r[...,13].tanh()
    zero=torch.zeros_like(angle)
    rot=multiply(quat,multiply(b["rot"][:,None],torch.stack([angle.cos(),zero,zero,angle.sin()],-1)))
    scale=b["scale"].clamp(.0001,.1)[...,None]*r.new_tensor([1.05,1.9,.36])*torch.exp(.86*r[...,10:13].tanh())
    opacity=birth*(.06+.9*r[...,9].sigmoid())
    color=(b["rgb"]+.095*r[...,14:17].tanh()).clamp(0,1)
    fresh=torch.cat([new_xyz,rot,scale,opacity[...,None],color],-1).flatten(0,1)
    # Contributions addressed to the same old primitive are reduced before writing.
    g=b["g"]
    mass=retire*(.2+.8*r[...,17].sigmoid())
    shift=.045*torch.tanh(uv[...,0]/2.)
    axis=b["ray"]*shift[...,None]
    delta=torch.cat([axis,.6*r[...,19:22].tanh(),
               (-.92*r[...,22:23].sigmoid()),.10*r[...,23:26].tanh()],-1)
    # Sum divided by observation count, including observations that say to stay.
    key=b["id"].flatten()
    change=g.new_zeros(len(g),10).index_add_(0,key,(delta*mass[...,None]).flatten(0,1))
    votes=g.new_zeros(len(g)).index_add_(0,key,b["match"].flatten().float())
    change=change/votes[:,None].clamp_min(1.)
    updated=torch.cat([g[:,:3]+change[:,:3],g[:,3:7],g[:,7:10]*torch.exp(change[:,3:6]),
                       g[:,10:11]*(1+change[:,6:7]),(g[:,11:]+change[:,7:]).clamp(0,1)],1)
    return torch.cat([updated,fresh],0),torch.stack([mass,opacity],-1)


class Responsibility(nn.Module):
    """Four-factor comparison. Backbone dimensions, heads and terminal solve are identical."""
    extra_switches=()

    def __init__(self,kind="joint",width=WIDTH,heads=12):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind=kind
        self.pool=kind in ("pooled","both")
        self.outer=kind in ("outer","both")
        self.layers=nn.ModuleList(Block(width,heads,self.pool) for _ in range(6))
        self.sight=nn.Sequential(nn.Linear(41,128),nn.SiLU(),nn.Linear(128,96))
        self.input=nn.Sequential(nn.Linear(42+96,width),nn.LayerNorm(width))
        self.q=nn.Linear(width,64)
        self.reply=nn.Sequential(nn.Linear(40+64,width),nn.LayerNorm(width))
        self.heads=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,n))for n in (40,26))
        for h in self.heads:
            nn.init.normal_(h[-1].weight,std=.002)
            nn.init.zeros_(h[-1].bias)

    def encode(self,b,z,variant):
        return z,None

    def prior(self,z,state,stage):
        return None

    def forward(self,b,variant="live",*,write=True):
        if variant not in SWITCH+self.extra_switches:
            raise ValueError(variant)
        sight=self.sight(b["views"])
        z=self.input(torch.cat([b["features"],sight.mean(-2)],-1))
        n=z.size(1)
        z,state=self.encode(b,z,variant)
        for layer in self.layers[:3]:
            z=layer(z)
        first=self.prior(z,state,0)
        r0=self.heads[0](z[:,:n]).float()
        q=self.q(z[:,:n]).unflatten(-1,(2,32))
        with torch.autocast(device_type=z.device.type,enabled=False):
            k=sight[...,:64].float().unflatten(-1,(2,32))
            v=sight[...,64:].float()
            q=q.float()
            gates=(k.sigmoid()+q[...,None,:,:].sigmoid())*.5
            score=(F.normalize(q,dim=-1)[...,None,:,:]*F.normalize(k,dim=-1)).sum(-1)*5
            mask=torch.stack([b["available"],b["known"]],-1).float()
            if self.pool:
                score=score*0.
            a=(score.masked_fill(mask==0,-1.e4).softmax(-2)*mask)
            evidence=(a[...,None]*gates*v[...,None,:]).sum(-3).flatten(-2)
            filters=a*mask.sum(-2,keepdim=True)*gates.mean(-1)
            fixed=variant=="fixed"
            mid=precision(b,r0,filters)
            msg,cost=message(b,mid,fixed=fixed,prior=first)
            if self.outer:
                # Same-size trained response path, insulated from both partial solves and their gradients.
                msg=torch.zeros_like(r0)
            elif variant=="mute":
                msg=msg*0
            elif variant=="permute" or self.kind=="shuffled":
                msg=msg.roll(17,1)
            values=torch.cat([r0+msg.clamp(-20,20),evidence],-1)
        changed=z[:,:n]+self.reply(values).to(z.dtype)
        z=torch.cat([changed,z[:,n:]],1) if z.size(1)!=n else changed
        for layer in self.layers[3:]:
            z=layer(z)
        terminal=self.prior(z,state,1)
        r=r0[...,:26]+self.heads[1](z[:,:n]).float()
        with torch.autocast(device_type=z.device.type,enabled=False):
            if variant=="neutral":
                r=torch.cat([r[...,:4]*0.,r[...,4:]],-1)
            weights=precision(b,r,filters)
            x,uv,_=schur(b,weights,fixed=fixed,prior=terminal)
            out=dict(raw=r,first=r0,x=x,uv=uv,cost=cost)
            if terminal is not None:
                out.update(mu=terminal[0],prec=terminal[1],initial=first[0])
            if write:
                out["field"],out["actions"]=update(b,r,x,uv,variant)
            return out
