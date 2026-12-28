"""Cross-view evidence selection inside the joint camera/geometry layer."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .v5_layers import LayerUpdate,eliminate
from .v5_compete import constraint,apply

KINDS=("aligned","average","pooled","permuted","internal","outside")
MODES=("on","uniform","mismatch","freeze","retain","thin","noextra","silent","round","nodrop")


def deletion(b,raw):
    """Unbiased-by-own-row residual in the fixed local linear system.

    The first source is gauge fixed. An individual row has diagonal leverage
    w*(l*l/h + v' S^-1 v), v=J-l*C/h. No matrix of pairwise rays is stored.
    """
    x,u,m=eliminate(b,raw)
    w=b["weight"]*(.1+1.8*raw[...,0].sigmoid()[...,None])
    h=1+3*raw[...,1].sigmoid()
    l,j=b["derivative"],b["J"]
    h=h+(w*l.square()).sum(-1)
    cross=(j*(w*l)[...,None]).sum(-2)
    adjusted=j-l[...,None]*(cross/h[...,None])[...,None,:]
    n=len(raw)
    jt=j.reshape(n,-1,6)
    c=cross.reshape(n,-1,6)
    S=jt.transpose(1,2)@(w.reshape(n,-1,1)*jt)-c.transpose(1,2)@(c/h.reshape(n,-1,1))
    inv=torch.linalg.inv(S+8*torch.eye(6,dtype=j.dtype,device=j.device))
    inv=torch.cat([inv[:1]*0.,inv[1:]])
    v=adjusted.reshape(n,-1,6)
    leverage=w*(l.square()/h[...,None]+((v@inv)*v).sum(-1).reshape_as(l))
    residual=b["error"]-(j*x[:,None,None,None]).sum(-1)-l*u[...,None]
    external=residual/(1-leverage).clamp_min(1.e-5)
    return external,leverage,residual,m


def evidence(b,raw):
    a,_=constraint(b,raw)
    admitted=torch.cat([1-a[...,:1],a[...,1:]],-1)
    return dict(b,weight=b["weight"]*admitted[...,None])


def lifted(b,raw,q,switch):
    """Use contradictory depth, not disappearance, to let old surfaces move."""
    support=b["weight"].sum(-1)
    through=b["through"].sum(-1)
    safe=through/(through+support+1)
    coverage=b["witness"][...,0]
    confirmed=(support[...,1:]/(support[...,1:]+1.5)).clamp(0,1)
    center=b["ridge"]
    # Old changes require cross-view pass-through, side births require depth support.
    retire=q[...,:1]*safe[...,:1].square()
    conf=(.12+.88*confirmed)*(1.-.55*coverage)
    damp=q[...,1:]*conf
    # A narrow, corroborated front can use its own optical mass.
    thin=(center&b["reliable"][:,:,1]).float()
    peak=.35+.60*raw[:,:,1,3].sigmoid()
    fg=torch.maximum(damp[...,0],thin*peak)
    rear=damp[...,1:]*(1.-.85*center[...,None])
    if switch=="thin":
        fg=fg*center
        rear=rear*0.
    if switch=="noextra":
        mask=torch.arange(q.size(1),device=q.device)<192
        fg=fg*mask
        rear=rear*mask[None,:,None]
        retire=retire*mask[None,:,None]
    act=torch.cat([retire,fg[...,None],rear],-1)
    if switch=="retain":
        act=torch.cat([torch.zeros_like(retire),act[...,1:]],-1)
    return act


def write(b,raw,x,u,act,switch):
    # Do not let an unrelated activated new centre unconditionally move stable old points.
    revised=apply(b,raw,x,u,act,"round" if switch=="round" else "on")
    old=b["field"]
    n=len(old)
    ids=b["old"].flatten()
    w=b["active"][...,0].flatten().float()
    agree=act[...,0].flatten()
    z=torch.zeros(n,device=raw.device,dtype=raw.dtype)
    prior=z.index_add(0,ids,w*agree)/z.index_add(0,ids,w).clamp_min(1.)
    gate=(prior*5).clamp(0,1)[:,None]
    before=old+(revised[:n]-old)*gate
    before=torch.cat([before[:,:3],F.normalize(before[:,3:7],dim=-1),before[:,7:]],-1)
    return torch.cat([before,revised[n:]],0)


class RelationUpdate(LayerUpdate):
    """Make each point select projected observations from other poses.

    The matched mean control uses the same projections and learned value gates.
    Frame attention and cross-observation selection are independently ablated.
    """
    parameter_count=42838120

    def __init__(self,kind="aligned",width=768,heads=12):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__("pool" if kind=="pooled" else "joint",width,heads)
        self.mode=kind
        self.observation=nn.Linear(9,width)
        self.query=nn.Linear(width,4*24)
        self.key_value=nn.Sequential(nn.Linear(23,48),nn.SiLU(),nn.Linear(48,48))
        self.response=nn.Sequential(nn.Linear(38+4*24,width),nn.LayerNorm(width))

    def mix(self,b,z,start):
        for layer in self.layers[start:start+3]:
            z=layer(z)
        return z

    def act(self,b,raw,q,switch):
        return lifted(b,raw,q,switch)

    def finish(self,b,final,x,u,action,switch):
        # Preserve the double damping of the original registered experiments.
        return write(b,final,.25*x,.50*u,action,switch)

    def forward(self,b,switch="on"):
        if switch not in MODES:
            raise ValueError(switch)
        z=self.input(b["features"])+self.observation(b["witness"].flatten(-2))
        z=self.mix(b,z,0)
        first=self.output[0](z).float().unflatten(-1,(4,11))
        with torch.autocast(device_type=z.device.type,enabled=False):
            e,h,d,m=deletion(evidence(b,first),first)
            residual=d if self.mode=="internal" or switch=="nodrop" else e
            if self.mode=="outside":
                residual=b["error"]
                h=torch.zeros_like(h)
                m=first.flatten(-2)[...,:30]
            v=torch.cat([b["witness_features"],torch.stack([residual/5,h,residual.abs()/5],-1)],-1)
            if self.mode=="permuted" or switch=="mismatch":
                # Wrong spatial association, preserve shape and all six witness slots.
                v=v.roll(1,1)
        query=self.query(z).unflatten(-1,(4,24))
        k,value=self.key_value(v).chunk(2,-1)
        with torch.autocast(device_type=z.device.type,enabled=False):
            q=F.normalize(query.float(),dim=-1)
            key=F.normalize(k.float(),dim=-1)
            score=(q[...,None,:]*key).sum(-1)*6.
            visible=b["visible"].float()
            if self.mode=="average" or switch=="uniform":
                score=score*0.
            attn=score.masked_fill(visible==0,-1.e4).softmax(-1)*visible
            # Common gated value path keeps the parameters trainable in the uniform control.
            content=value.float()*(key.sigmoid()+q[...,None,:].sigmoid())
            aggregate=(attn[...,None]*content).sum(-2)
            count=visible.sum(-1,keepdim=True)
            gated=dict(b,weight=b["weight"]*(.25+.75*count*attn))
            a,gain=constraint(gated,first)
            msg=torch.cat([m,a,gain,aggregate.flatten(-2)],-1)
        if switch!="silent":
            z=z+self.response(msg).to(z.dtype)
        z=self.mix(b,z,3)
        final=first+self.output[1](z).float().unflatten(-1,(4,11))
        with torch.autocast(device_type=z.device.type,enabled=False):
            qall,_=constraint(gated,final)
            action=self.act(gated,final,qall,switch)
            accepted=torch.cat([1.-action[...,:1],action[...,1:]],-1)
            x,u,_=eliminate(dict(gated,weight=gated["weight"]*accepted[...,None]),final,
                            fixed=switch=="freeze")
            output=self.finish(b,final,x,u,action,switch)
            return output,.25*x,.50*u,final
