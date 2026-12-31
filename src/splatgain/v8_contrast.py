"""Transport a signed response on value differences and train against joint three-ray events."""
import torch
from torch import nn
from torch.nn import functional as F
from .v8_schur import Attention
from .v8_residual import ConstrainedSolver,ProtectedEditor

RULES=("signed","absolute","shuffled","bias","plain","outer","pool","no_shape","bias_base")
CONTRAST=("signed","absolute","shuffled","no_shape")


def message(x,c,rule="signed"):
    """x is [batch,token,value]. Unsupported rows produce exactly zero."""
    if c.shape!=(x.shape[0],x.shape[1],x.shape[1]):
        raise ValueError("expected square conditional interaction per group")
    if rule=="absolute":
        c=c.abs()
    elif rule=="shuffled":
        c=c.roll((1,1),(1,2))
    elif rule not in ("signed","no_shape"):
        raise ValueError("unknown transport rule")
    norm=c.abs().sum(-1,keepdim=True)
    w=c/(.001+norm)
    return w@x-w.sum(-1,keepdim=True)*x


class ResponseAttention(Attention):
    def __init__(self,rule):
        super().__init__(768,12)
        self.rule=rule

    def attend(self,q,k,v,kind,influence):
        y=super().attend(q,k,v,kind,None)
        if influence is None:
            return y
        with torch.autocast(device_type=v.device.type,enabled=False):
            values=v.transpose(1,2).reshape(v.shape[0],v.shape[2],-1).float()
            flow=message(values,influence.float(),self.rule)
            flow=flow.reshape(v.shape[0],v.shape[2],v.shape[1],v.shape[3]).transpose(1,2)
            scale=.5*self.scale.float().tanh()[None,:,None,None]
            return (y.float()+scale*flow).to(v.dtype)


class ResponseSolver(ConstrainedSolver):
    def __init__(self,rule):
        super().__init__("odds")
        self.blocks=nn.ModuleList(ResponseAttention(rule)for _ in self.blocks)

    def relation(self,ans):
        return ans.odds


def editor(rule):
    if rule not in RULES:
        raise ValueError("unknown model")
    base=ProtectedEditor(rule if rule in ("plain","outer","pool")else "odds")
    if rule in CONTRAST:
        base.solver=ResponseSolver(rule)
    return base


def log_event(z,logmass,target):
    """Marginalise 2^3 independent layer choices in log space. Inputs end with (three rays, two depths)."""
    if z.shape!=logmass.shape or z.shape[-2:]!=(3,2) or target.shape!=z.shape[:-1]:
        raise ValueError("expected matched triplets and two alternatives")
    valid=F.logsigmoid((.10-(z-target.unsqueeze(-1)).abs())/.025)
    unary=valid+logmass
    centre=z[...,1,:]
    score=unary[...,1,:]
    for j in (0,2):
        # Row mode is the centre depth, column mode is the neighbouring depth.
        contrast=F.logsigmoid((z[...,j,None,:]-centre[...,None]-.1000001)/.025)
        score=score+torch.logsumexp(unary[...,j,None,:]+contrast,-1)
    return torch.logsumexp(score,-1)


def triplet_loss(old,new,depth,locations,weights):
    """Use the training target as a label. No locations are passed to the editor."""
    z0,_,a0=old
    z1,_,a1=new
    n=len(depth)
    def sample(x):
        return x.reshape(n,-1).gather(1,locations.reshape(n,-1)).view_as(locations)
    a,b=((sample(v)-.5)/.055 for v in (a0,a1))
    mass=torch.stack([F.logsigmoid(a)+F.logsigmoid(-b),F.logsigmoid(b)],-1)
    z=torch.stack([sample(z0),sample(z1)],-1)
    joint=log_event(z,mass,sample(depth))
    loss=torch.log1p((-joint).clamp_min(0.))
    return (loss*weights).sum()/weights.sum().clamp_min(1.)
