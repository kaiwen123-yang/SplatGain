"""Signed block interaction mediated by a constrained six-dimensional pose.

The camera response is exact at the current linearization, including the tangent
of an active sensor constraint. Candidate screening and the local action solve
use this tangent and are followed by an exact restricted camera solve.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .v3_learn import Block
from .v3z_schur import solve,system
from .v3z_guard import Profile,mm,trust_step,cost
from .v3z_layer import features
from .v3z_actions import emit,alter,tile,move


def response(H,S,t,x,multiplier):
    """d x*(b) / d b at a fixed active set. Zero in the degenerate singleton."""
    A = H+multiplier[...,None]*S
    u = mm(S,x)-t
    inverse = torch.linalg.solve_ex(A,torch.eye(6,dtype=A.dtype,device=A.device).expand_as(A),
                                    check_errors=False)[0]
    w = mm(inverse,u)
    ratio = (u*w).sum(-1).clamp_min(1.e-24)
    tangent = inverse-w[...,None]*w[:,None,:]/ratio[:,None,None]
    result = torch.where((multiplier>0)[...,None],tangent,inverse)
    singleton = t.square().sum(-1,keepdim=True)<1.e-26
    return torch.where(singleton[...,None],0.,result)


def local_model(G,weights,S,t,*,coupled=True):
    p = system(G,weights)
    profile = Profile(p["H"],S,t)
    x,lam = profile.camera(p["f"])
    R = response(p["H"],S,t,x,lam)
    C = R@p["U"].transpose(1,2)
    if not coupled:
        C = torch.zeros_like(C)
    s = p["d"]-mm(p["U"],x).view_as(p["d"])
    influence = (p["U"]*C.transpose(1,2)).sum(-1).view_as(s)
    baseline = p["L"].diagonal(dim1=-1,dim2=-2)
    diag = (baseline-influence).clamp_min(1.e-7)
    q = dict(p,s=s,free=x,effect=C,diag=diag,lam=lam,leverage=influence/baseline)
    return q,profile


def resolve(p,ctx,*,coupled=True):
    _,a = solve(p)
    b = p["f"]-mm(p["U"].transpose(1,2),a.flatten(1)) if coupled else p["f"]
    x,lam = ctx.camera(b)
    return x,a,lam


def interaction(p):
    """Curvature correction in old/old, old/new, new/old and new/new channels."""
    b,n,_ = p["s"].shape
    d = p["L"].diagonal(dim1=-1,dim2=-2).flatten(1).rsqrt()
    C = (p["U"]@p["effect"])*d[:,None,:]*d[:,:,None]
    return C.reshape(b,n,2,n,2).permute(0,2,4,1,3).reshape(b,4,n,n)


def head_bias(matrix,variant):
    if matrix.ndim!=3 or matrix.shape[0]!=4 or matrix.shape[1]!=matrix.shape[2]:
        raise ValueError("four block channels are required")
    n = matrix.shape[1]
    values = (64.*matrix).asinh().clamp(-3.,3.).float()
    if variant=="shift":
        values = values.roll(37,1).roll(37,2)
    elif variant=="inverse":
        values = -values
    elif variant=="blank":
        values = torch.zeros_like(values)
    elif variant!="signed":
        raise ValueError("invalid graph variant")
    values = values.masked_fill(torch.eye(n,device=values.device,dtype=torch.bool)[None],0.)
    blank = torch.zeros_like(values)
    return F.pad(torch.cat((values,-values,blank),0),(0,1,0,1))


def messages(p,x,a,lam):
    disp = mm(p["U"],x).view_as(a)
    nominal = mm(p["U"],p["free"]).view_as(a)
    local = torch.cat((a,p["s"].asinh(),p["diag"].log1p(),(32.*p["leverage"]).asinh(),
                       disp.asinh(),(disp-nominal).asinh()),2)
    info = torch.cat((x,p["free"],lam.log1p(),p["lam"].log1p()),1)
    return torch.cat([local,info[:,None].expand(-1,len(local[0]),-1)],-1).float()


def attention(block,x,bias):
    if block.kind=="mlp":
        return block(x,None,None)
    z = block.norm(x)
    q,k,v = block.qkv(z).reshape(len(x),3,12,-1).permute(1,2,0,3)
    f = F.scaled_dot_product_attention(q[None],k[None],v[None],attn_mask=bias[None])[0]
    x = x+block.out(f.transpose(0,1).reshape(len(x),-1))
    return x+block.ff(x)


class Interaction(nn.Module):
    def __init__(self,kind="signed",width=768):
        super().__init__()
        if kind not in ("signed","plain","pool","external") or width%12:
            raise ValueError("invalid graph model")
        self.kind = kind
        self.embed = nn.Sequential(nn.Linear(137,width),nn.LayerNorm(width))
        self.feedback = nn.Sequential(nn.Linear(26,width),nn.LayerNorm(width))
        self.camera = nn.Parameter(torch.randn(1,width)*.02)
        self.layers = nn.ModuleList(Block(width,12,"mlp" if kind=="pool" else "plain") for _ in range(6))
        self.predict = nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,6)) for _ in range(2))
        for p in self.predict:
            nn.init.normal_(p[-1].weight,std=.002)
            nn.init.zeros_(p[-1].bias)

    def forward(self,proposal,S,t,*,intervene="none"):
        if intervene not in ("none","blank","shift","inverse","blind","sequential"):
            raise ValueError("invalid intervention")
        gram,inputs,_ = proposal
        f = features(gram,inputs)
        sensor = torch.cat((t.asinh(),S.diagonal(dim1=-1,dim2=-2).log1p()),1).float()
        z = self.embed(torch.cat((f,sensor.expand(len(f),-1)),1))
        z = torch.cat((z,self.camera),0)
        for layer in self.layers[:3]:
            z = layer(z,None,None)
        g = gram[None].double()
        raw = self.predict[0](z[:-1]+.25*z[-1:])
        p,ctx = local_model(g,raw[None].double(),S,t)
        xc,a,lam = resolve(p,ctx)
        msg = messages(p,xc,a,lam)[0]
        graph = interaction(p)[0]
        if self.kind=="external" or intervene=="blind":
            msg = torch.zeros_like(msg)
        route = "signed" if self.kind=="signed" else "blank"
        if intervene in ("blank","shift","inverse"):
            route = intervene
        if intervene=="blind":
            route = "blank"
        bias = head_bias(graph,route)
        z = z+self.feedback(torch.cat((msg,msg.mean(0,keepdim=True)),0))
        for layer in self.layers[3:]:
            z = attention(layer,z,bias)
        final = raw+self.predict[1](z[:-1]+.25*z[-1:])
        couple = intervene!="sequential"
        q,ctx2 = local_model(g,final[None].double(),S,t,coupled=couple)
        x,action,mu = resolve(q,ctx2,coupled=couple)
        return dict(x=x,a=action[0].float(),weights=final,first=raw,
                    link_l1=graph.abs().mean().detach(),bias_rms=bias.square().mean().sqrt().detach(),
                    active=(mu[0,0]>0.).detach())


def write(state,proposal,response,*,dense=False):
    x,a = response["x"],response["a"]
    step = trust_step(x)[0].float()
    T = move(state.pose,step,limit=False)
    old = alter(state.field,proposal[2],a[:,0])
    w = a[tile(state.index),1]
    born = emit(state,T,w)
    if not dense:
        born = born[w>0.]
    return torch.cat([old,born],0),T,step
