"""Eliminate per-ray old and incoming surface offsets around a shared camera increment."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3_learn import Block


def eliminate(J, residual, weight, birth, tie, diagonal, camera=True):
    """Solve the full quadratic via six shared variables.

    J is [batch,sites,6]. residual and weight have one entry per source
    [batch,sites,views]. Offsets are measured along the anchor normal in metres.
    The no-support convention returns zero offsets for both surfaces.
    """
    mass = weight.sum(-1)
    moment = (weight*residual).sum(-1)
    denom = mass*birth + tie*(mass+birth)
    # Effective parallel sum, written without any 1/mass singularity.
    precision = mass*birth*tie/denom
    force = moment*birth*tie/denom
    jt = J.transpose(1,2)
    system = jt @ (J*precision[...,None]) + torch.diag_embed(diagonal)
    rhs = jt @ force[...,None]
    if camera:
        twist = torch.linalg.solve_ex(system,rhs,check_errors=False)[0][...,0]
    else:
        twist = torch.zeros_like(rhs[...,0])
    camera_shift = (J*twist[:,None,:]).sum(-1)
    # Definition below is the absolute old-surface offset from the linearization point.
    # dE/ds= (mass+tie)s - tie*b - moment - tie*J*xi = 0.
    old = ((birth+tie)*moment + birth*tie*camera_shift)/denom
    incoming = tie*(moment-mass*camera_shift)/denom
    old = torch.where(mass>0,old,torch.zeros_like(old))
    return twist, old, incoming, precision


class RaySolver(nn.Module):
    """A 6-layer solver. One token per image tile plus a camera token.

    The first three layers predict source, birth, and coupling precision. The
    next three condition on the resulting elimination for the second solve.
    The matched pooled model changes only the communication operator.
    """
    def __init__(self, kind="attention", width=768, heads=12, dim=32):
        super().__init__()
        if kind not in ("attention","pool","external") or width%heads:
            raise ValueError("unexpected solver variant")
        self.kind = kind
        self.heads = heads
        self.tile = nn.Sequential(nn.Linear(dim*2,width),nn.LayerNorm(width))
        self.camera = nn.Parameter(torch.randn(1,1,width)*.02)
        self.layers = nn.ModuleList([Block(width,heads,"mlp" if kind=="pool" else "plain") for _ in range(6)])
        self.embed = nn.Sequential(nn.Linear(dim,48),nn.SiLU(),nn.Linear(48,32))
        self.read = nn.ModuleList([nn.Linear(width,32) for _ in range(2)])
        self.ray = nn.ModuleList([nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,11)) for _ in range(2)])
        self.pose = nn.ModuleList([nn.Linear(width,6) for _ in range(2)])
        self.message = nn.Linear(16,width)
        for layer in (*self.pose, *(h[-1] for h in self.ray)):
            nn.init.normal_(layer.weight,std=.002)
            nn.init.zeros_(layer.bias)

    def layer(self, layer, x):
        v = layer.norm(x)
        if layer.kind=="mlp":
            q,k,t = layer.qkv(v+v.mean(1,keepdim=True)).chunk(3,-1)
            y = F.silu(q)*k + t
        else:
            n,l,d = x.shape
            q,k,t = layer.qkv(v).view(n,l,3,self.heads,-1).permute(2,0,3,1,4)
            y = F.scaled_dot_product_attention(q,k,t).transpose(1,2).reshape(n,l,d)
        x = x + layer.out(y)
        return x+layer.ff(x)

    def tokens(self, feat):
        # Rays in each tile are contiguous. Keep both the mean and local high responses.
        b = feat.shape[0]
        block = torch.cat([feat.mean(2),feat.amax(2)],-1)
        z = torch.cat((self.tile(block),self.camera.expand(b,-1,-1)),1)
        for layer in self.layers[:3]:
            z = self.layer(layer,z)
        return z,self.embed(feat)

    def heads_at(self, z, local, stage):
        p = self.read[stage](z[:,:-1])[:,:,None].expand_as(local)
        out = self.ray[stage](torch.cat((p,local),-1)).flatten(1,2).float()
        return out,self.pose[stage](z[:,-1]).float()

    def finish(self,z,stats):
        if self.kind=="external":
            stats = torch.zeros_like(stats)
        z = z+self.message(stats)
        for layer in self.layers[3:]:
            z = self.layer(layer,z)
        return z
