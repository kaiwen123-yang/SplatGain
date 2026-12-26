"""Learn the signed effects of feasible combinations after a shared geometric solve."""
import torch
from torch import nn
import torch.nn.functional as F

from .v3_learn import Block

ARMS = ("vjoint", "vpool", "vflat", "vadd", "vshort", "voff")
SEEDS = (11, 29, 47)
HORIZONS = (5,7,11,15)
WIDTH = 768
SCALE = (.04, .04, .15, .08, .02)


def inclusion(kind):
    """Zeta matrix of the three-switch Boolean lattice, with direct solution clamped to zero."""
    k = torch.arange(8)
    if kind == "vflat":
        Z = torch.eye(8)
    else:
        Z = ((k[:,None] & k[None]) == k[None]).float()
    Z[:,0] = 0.
    if kind == "vadd":
        Z[:,[3,5,6,7]] = 0.
    return Z


def mobius():
    z = inclusion("vjoint")
    z[0,0] = 1
    m = torch.linalg.inv(z)
    m[0,0] = 0
    return m


def targets(y):
    """All rates in percentage points, capped depth decrease in cm. Never feed this to the encoder."""
    valid = y[...,3].sum(-1).clamp_min(1)
    net = 100*(y[...,0]-y[...,1]).sum(-1)/valid
    edge = 100*(y[...,0,0]-y[...,0,1])/y[...,0,3].clamp_min(1)
    harm = 100*y[...,1,1]/y[...,1,3].clamp_min(1)
    depth = 100*y[...,2].sum(-1)/valid
    u = net + .08*edge - .08*harm + .25*depth
    values = torch.stack([u,net,edge,harm,depth],-1)
    return torch.asinh(values/values.new_tensor(SCALE))


def horizon_weights(t,arm):
    return t.new_tensor([1.,2.,0.,0.] if arm=="vshort" else [1.,2.,2.,1.]) / (3. if arm=="vshort" else 6.)


def price(v, arm):
    """Robust utility in transformed units, expressed relative to the direct branch."""
    return (v[...,0]*horizon_weights(v,arm)).sum(-1)


def choose(v, legal, arm):
    cost = price(v, arm).masked_fill(~legal,-torch.inf)
    # The first branch is D, always legal. A tie therefore keeps D.
    return cost.max(1)


class Marginal(nn.Module):
    """Three joint layers before and after eight physical alternatives are inserted.

    Keep one trunk per map state rather than expanding the whole trunk eight
    times. Read the effect of edits on other groups through the ray operator.
    """
    def __init__(self, arm, width=WIDTH, heads=12):
        super().__init__()
        if arm not in ARMS or width % heads or heads % 4:
            raise ValueError("invalid model or head layout")
        self.arm, self.heads = arm, heads
        kind = "mlp" if arm=="vpool" else "off" if arm=="voff" else "plain"
        self.embed = nn.Linear(344+24+12, width)
        self.view = nn.Linear(13, width)
        self.rel = nn.Linear(4*18, width, bias=False)
        self.bits = nn.Linear(3, width, bias=False)
        self.step = nn.Linear(24, width, bias=False)
        self.flow = nn.Linear(24, width, bias=False)
        self.action = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU())
        self.blocks = nn.ModuleList([Block(width,heads,kind) for _ in range(6)])
        self.readout = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,20))
        self.register_buffer("Z",inclusion(arm))
        self.register_buffer("bits_code", ((torch.arange(8)[:,None]>>torch.arange(3))&1).float())
        self.register_buffer("inverse",mobius())

    def block(self, m, x, mask, bias):
        h = m.norm(x)
        n,t,d = x.shape
        if m.kind in ("mlp","off"):
            if m.kind=="mlp":
                h = h + (h*mask[:,:,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None].clamp_min(1)
            q,k,v = m.qkv(h).chunk(3,-1)
            z = F.silu(q)*k + v
        else:
            q,k,v = m.qkv(h).reshape(n,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
            bias = bias.masked_fill(~mask[:,None,None,:], -torch.inf).to(q.dtype)
            z = F.scaled_dot_product_attention(q,k,v,attn_mask=bias).transpose(1,2).reshape(n,t,d)
        x = x + m.out(z)
        return x + m.ff(x)

    def forward(self,b):
        x, good, actions = b["x"], b["valid"], b["action"]
        n,t = x.shape[:2]
        rays = b["overlap"]
        relations = torch.cat((b["edges"],rays[:,None]),1)
        if self.arm=="voff":
            rays = torch.zeros_like(rays)
            relations = torch.zeros_like(relations)
        local = torch.cat([x,b["cue"],b["impact"]],-1)
        msg = (relations@x[:,None,:,-18:]).transpose(1,2).flatten(2)
        h = self.embed(local)+self.rel(msg)
        h = torch.cat((h,self.view(b["cam"])[:,None]),1)
        mask = F.pad(good,(0,1),value=True)
        bias = F.pad(relations,(0,1,0,1)).repeat(1,self.heads//4,1,1)
        for layer in self.blocks[:3]:
            h = self.block(layer,h,mask,bias)
        delta = actions-actions[:,:1]
        active = (actions[:,:,:,6:12].abs().sum(-1)>0)&good[:,None]
        changed = active.float()
        exposure = changed@rays.transpose(1,2)
        weights = (changed + .5*exposure)*good[:,None]
        denom = weights.sum(2,keepdims=True).clamp_min(1)
        motion = self.step(delta)
        spread = self.flow(rays[:,None]@delta)
        local_context = self.action(h[:,:t])[:,None]
        # Preserve which surface received which action. The mean alone erases swaps.
        links = (local_context*torch.tanh(motion)+motion+spread)
        summary = (links*weights[...,None]).sum(2)/denom
        tag = self.bits(self.bits_code)[None]
        z = torch.cat((h,summary+tag+h[:,t:t+1]),1)
        mask = torch.cat((mask,b["eligible"]),1)
        incidence = F.pad(weights,(0,1))
        share = (changed@changed.transpose(1,2)) / (denom*denom.transpose(1,2)).sqrt()
        cross = incidence[:,None].expand(-1,self.heads,-1,-1)
        A = torch.cat((bias,cross.transpose(2,3)),3)
        B = torch.cat((cross,share[:,None].expand(-1,self.heads,-1,-1)),3)
        extended = torch.cat((A,B),2)
        for layer in self.blocks[3:]:
            z = self.block(layer,z,mask,extended)
        terms = self.readout(z[:,t+1:]).float()
        terms = terms.masked_fill(~b["eligible"][...,None],0.)
        with torch.autocast(device_type=x.device.type,enabled=False):
            out = (self.Z@terms).reshape(n,8,4,5)
        return out,terms.reshape(n,8,4,5)


def objective(model,prediction,y,eligible):
    pred, coefficients = prediction
    target = targets(y.float())
    w = horizon_weights(target,model.arm)
    enabled = eligible.clone()
    enabled[:,0] = False

    def distance(x,t):
        err = F.smooth_l1_loss(x,t,reduction="none",beta=.3)
        cost = ((err[...,0] + .25*err[...,1:].mean(-1))*w).sum(-1)
        return (cost*enabled).sum()/enabled.sum().clamp_min(1)

    loss = distance(pred,target)
    if model.arm not in ("vflat","vadd"):
        exact = (model.inverse@target.flatten(2)).reshape_as(target)
        loss = loss + .12*distance(coefficients,exact)
    expected = price(target,model.arm)
    scores = price(pred,model.arm)
    dif = expected[:,:,None]-expected[:,None,:]
    valid = (dif>.02)&eligible[:,:,None]&eligible[:,None,:]
    pair = F.softplus(2.*(scores[:,None,:]-scores[:,:,None]))
    rank = (pair*valid*dif.clamp(0.,2.).sqrt()).sum()/valid.sum().clamp_min(1)
    return loss + .15*rank
