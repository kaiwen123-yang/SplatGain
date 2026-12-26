"""Two-pass relinearization with measurement of the preview error against a finite edit."""
from dataclasses import replace
import torch
from torch import nn
from .v3_learn import Block
from .v3w_dense import tiles
from .v3z_actions import observations,propose,render,move,apply,STEP
from .v3z_schur import solve,system,curvature


@torch.no_grad()
def reproject(state,proposal):
    """All second-pass comparators receive this same new camera and recomputed visibility."""
    x = system(proposal[0][None])["free"][0]
    current = replace(state,pose=move(state.pose,x*x.new_tensor(STEP)))
    return current,propose(current)


def predicted(G,camera,a):
    # Each physical row is [J, B, r]. Evaluate ||r-Jx-Ba||^2 in the original metric.
    v = torch.cat((-camera.expand(len(a),-1),-a,torch.ones_like(a[:,:1])),1)
    return ((G@v[...,None])[...,0]*v).sum(-1).clamp_min(0.)


@torch.no_grad()
def inspect(state,proposal,camera,a):
    g,T = apply(state,proposal,camera,a)
    initial = render(state,state.field)
    visible = render(replace(state,pose=T),g)
    # Same robust weights as the linearization, now with actual visibility and sorting.
    _,r,b = observations(state,initial,visible,visible)
    error = r-b[:,:,0]
    e = tiles(error[None])[0]
    actual = e.square().sum((1,2))
    a0,a1 = initial[2],visible[2]
    diff = torch.stack((a1-a0,(a0<.5)&(a1>=.5),(a1<.5)&(a0>=.5)),1)
    change = tiles(diff[None])[0].mean(1)
    return actual,change,e.mean(1)


def features(G,x):
    d = G.diagonal(dim1=-1,dim2=-2).clamp_min(0.)
    root = torch.rsqrt(1.e-6+d)
    y = root[:,:,None]*G*root[:,None,:]
    a,b = torch.triu_indices(9,9,offset=1,device=G.device)
    ids = torch.arange(len(x),device=x.device)
    position = torch.stack(((ids%16-7.5)/8.,(ids//16-5.5)/6.),1)
    return torch.cat((x.asinh(),d.log1p(),y[:,a,b],position),1)


def intermediate(state,proposal,p,camera,a):
    G = proposal[0]
    ref = G[:,8,8].clamp_min(0.)
    approx = predicted(G,camera,a)
    cost,change,left = inspect(state,proposal,camera.detach(),a.detach())
    norm = (ref+1.).sqrt()
    disagreement = torch.stack((approx.log1p(),cost.log1p(),((cost-approx)/norm).asinh(),
                                ((ref-cost)/norm).asinh()),1)
    gradient = curvature(p,a[None])[0]-p["s"][0]
    movement = (p["U"]@camera[:,None])[0].reshape(-1,2)
    return torch.cat((a,p["s"][0].asinh(),p["diag"][0].log1p(),gradient.asinh(),
                      movement.asinh(),disagreement,change,left,
                      camera.expand(len(a),-1),p["free"].expand(len(a),-1)),1)


class Revising(nn.Module):
    def __init__(self,kind="attention",width=768,heads=12):
        super().__init__()
        if kind not in ("attention","pool","external") or width%heads:
            raise ValueError("unknown communication path")
        self.kind = kind
        self.embed = nn.Sequential(nn.Linear(125,width),nn.LayerNorm(width))
        self.msg = nn.Sequential(nn.Linear(34,width),nn.LayerNorm(width))
        self.camera = nn.Parameter(torch.randn(1,width)*.02)
        self.blocks = nn.ModuleList([Block(width,heads,"mlp" if kind=="pool" else "plain") for _ in range(6)])
        self.heads = nn.ModuleList([nn.Sequential(nn.LayerNorm(width),nn.Linear(width,6)) for _ in range(2)])
        for h in self.heads:
            nn.init.normal_(h[-1].weight,std=.002)
            nn.init.zeros_(h[-1].bias)

    def forward(self,state,proposal,*,intervene="none"):
        if intervene not in ("none","blind","shift","no_cross","no_preview"):
            raise ValueError("invalid message intervention")
        G,x,_ = proposal
        z = torch.cat((self.embed(features(G,x)),self.camera),0)
        for layer in self.blocks[:3]:
            z = layer(z,None,None)
        raw = self.heads[0](z[:-1]+.25*z[-1:])
        linked = intervene!="no_cross"
        p = system(G[None],raw[None],coupled=linked)
        camera,a = solve(p)
        signals = intermediate(state,proposal,p,camera[0],a[0])
        if self.kind=="external" or intervene=="blind":
            signals = torch.zeros_like(signals)
        if intervene=="shift":
            signals = signals.roll(37,0)
        if intervene=="no_preview":
            # Columns 10:22 are the actual versus predicted discrepancy and measured readout.
            signals = torch.cat((signals[:,:10],torch.zeros_like(signals[:,10:22]),signals[:,22:]),1)
        z = z+self.msg(torch.cat((signals,signals.mean(0,keepdim=True)),0))
        for layer in self.blocks[3:]:
            z = layer(z,None,None)
        final = raw+self.heads[1](z[:-1]+.25*z[-1:])
        p = system(G[None],final[None],coupled=linked)
        camera,a = solve(p)
        return camera[0],a[0],final
