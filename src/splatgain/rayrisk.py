"""Local evidence, directed visibility messages and action-specific event rates."""
import torch
from torch import nn
from torch.nn import functional as F

from .cohort import Block
from .birth import COUNT


def feasible():
    # near, far, missing repaired; correct to near, far, missing
    retreat = [1,0,0,0,1,1]
    return torch.tensor([retreat,retreat,[1]*6,retreat,retreat,[0,1,1,1,0,0]],dtype=torch.bool)


def utility(rates,near_price=1.):
    if near_price<=0:
        raise ValueError("positive cost required")
    if rates.shape[-1]==2:
        if near_price!=1.:
            raise ValueError("near price requires disjoint risks")
        return rates[...,0]-rates[...,1]
    if rates.shape[-1]!=6:
        raise ValueError("invalid rate count")
    return rates[...,:3].sum(-1)-rates[...,3:].sum(-1)-(near_price-1.)*rates[...,3]


def intensity(z,link,allowed):
    """Nonnegative rates. Split uses two totals and two pairs of conditional logits."""
    if link=="softplus":
        return F.softplus(z)
    if link=="log":
        return z.clamp(-15.,7.).exp()
    if link=="scaled":
        return 16.*F.softplus(z-2.772588722239781)
    if link!="split" or z.shape[-1]!=6 or allowed.shape!=(6,6):
        raise ValueError("expected a six-event intensity model")
    total = F.softplus(z[...,:2])
    pair = z[...,2:].unflatten(-1,(2,2))
    logits = F.pad(pair,(0,1)).masked_fill(~allowed.unflatten(-1,(2,3)),float("-inf"))
    return (total[...,None]*logits.softmax(-1)).flatten(-2)


def rewire(x,valid):
    # Cyclically shift only the destinations that are valid and not self.
    index = torch.arange(x.shape[-1],device=x.device)
    active = valid[:,None,:]&~torch.eye(len(index),dtype=torch.bool,device=x.device)
    ranks = active.long().cumsum(-1)-1
    order = torch.where(active,index,len(index)).sort(-1).values
    n = active.sum(-1,keepdim=True).clamp_min(1)
    src = order.gather(-1,(ranks+n//2)%n).clamp_max(len(index)-1)
    return torch.where(active,x.gather(-1,src),x)


def routing(edge,valid,mode):
    """Each row reads evidence from the surfaces its own opacity can hide."""
    k = valid.shape[-1]
    eye = torch.eye(k,device=edge.device,dtype=torch.bool)
    if mode=="dense":
        eligible = valid[:,None,:]|eye
        return edge.new_zeros(eligible.shape).masked_fill(~eligible,float("-inf"))
    if mode not in ("physical","reverse","symmetric","wrong","self","plain"):
        raise ValueError("unknown message route")
    e = edge[...,0]+(0 if mode=="plain" else 4)*edge[...,1]
    if mode=="reverse":
        e = e.transpose(-2,-1)
    if mode=="symmetric":
        e = e+e.transpose(-2,-1)
    e = e.masked_fill(~valid[:,None,:]|eye,0.)
    if mode=="wrong":
        e = rewire(e,valid)
    if mode=="self":
        e = torch.zeros_like(e)
    # One self vote. Weak total evidence has proportionally little influence.
    e = e/e.sum(-1,keepdim=True).clamp_min(1.)
    e = e.masked_fill(eye,1.)
    return e.clamp_min(1.e-30).log().masked_fill(e<=0.,float("-inf"))


class Pointwise(nn.Module):
    """Same learnable count as width-d multi-head attention; all terms are local."""
    def __init__(self,d):
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self,x):
        return self.ff(x)*self.scale


class RayRisk(nn.Module):
    def __init__(self,mode="physical",events=6,mask=True,width=32,heads=4,local_features=True,
                 link="softplus"):
        super().__init__()
        if events not in (2,6) or width%heads or (events==2 and mask):
            raise ValueError("head specification")
        self.mode,self.events,self.heads = mode,events,heads
        self.local_features = local_features
        self.link = link
        self.project = nn.Linear(3*54+15,width)
        self.blocks = nn.ModuleList(Block("mlp",width,heads) for _ in range(6))
        self.read = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,6*events))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.gate = nn.Parameter(torch.full((3,width),.10))
        self.messages = nn.ModuleList(Pointwise(width) if mode=="local"
            else nn.MultiheadAttention(width,heads,batch_first=True) for _ in range(3))
        self.register_buffer("allowed",feasible() if mask else torch.ones((6,events),dtype=torch.bool))

    def forward(self,x,c,local,edge,route=None):
        route = self.mode if route is None else route
        if route!="off" and ((self.mode=="local")!=(route=="local")):
            raise ValueError("incompatible route")
        if not self.local_features:
            local = torch.zeros_like(local)
        z = self.project(torch.cat((x.flatten(-2),local),-1).log1p())
        valid = (c>0)&(x[...,0].sum(2)>0)
        if route not in ("local","off"):
            bias = routing(edge,valid,route).repeat_interleave(self.heads,0)
        for i,block in enumerate(self.blocks):
            z = block(z,None)
            if i%2 and route!="off":
                j = i//2
                h = self.norm[j](z)
                m = self.messages[j]
                msg = m(h) if route=="local" else m(h,h,h,attn_mask=bias,need_weights=False)[0]
                z = z+self.gate[j].tanh()*msg*valid[...,None]
        rates = intensity(self.read(z).unflatten(-1,(6,self.events)),self.link,self.allowed)
        return rates.masked_fill(~self.allowed|~(c>0)[...,None,None],0.)
