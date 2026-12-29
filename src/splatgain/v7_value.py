"""Value of a *specific* opacity intervention on a different set of views."""
import torch
from torch import nn
import torch.nn.functional as F
from .v7_material import MaterialUpdate
from .v7_responsibility import WIDTH
from .v7_marginal import score


def normalized(e):
    # Per-observation order is preserved. The reliability channel is the affected ray mass.
    scale=e[...,16:17].clamp_min(.025)
    return torch.cat([(e*5.).asinh(),(e/scale).asinh()],-1)


def summary(e):
    gains,harm=score(e.flatten(0,-2))
    return tuple(x.view(e.shape[:-1])for x in (gains,harm))


def prior(e):
    g,h=summary(e)
    return (g+.001).log()-(h+.006).log()


def output(a,e):
    # Separate potentially useful depth, destructive changes and support loss.
    prior_logit=prior(e).clamp(-5.,5.)
    return {"quality":a[...,0]+prior_logit,"value":a[...,1:],"analytic":prior_logit}


def normalized_target(label):
    g,h=summary(label)
    fix,breakage,found,lost=label[...,6:10].unbind(-1)
    y=torch.stack([g,h,fix,breakage,found,lost],-1)
    return g/(g+h+.005),torch.asinh(3.*y)


def value_loss(out,b,truth):
    # A single old address may be observed from several cameras. Count its action only once.
    target,counts=normalized_target(truth)
    active=b["eligible"]
    ids=b["id"].flatten()
    occ=target.new_zeros(len(b["g"])).index_add_(0,ids,active[...,0].flatten().float())
    number=torch.stack([occ[b["id"]].clamp_min(1.),torch.ones_like(b["id"])],-1)
    reliable=(1.-torch.exp(-truth[...,16]*8.))*(.35+counts[...,:2].sum(-1).clamp_max(3.))
    weight=active*reliable/number
    w=weight/weight.sum((0,1),keepdim=True).clamp_min(1.)
    p=out["quality"]
    gate=F.binary_cross_entropy_with_logits(p,target,reduction="none")
    amount=F.smooth_l1_loss(out["value"],counts,reduction="none",beta=.2).mean(-1)
    # For each action type compare the expected distribution of an edit across the entire window.
    # The pairwise differences survive global additive score offsets.
    bias=weight.clamp_min(1.e-7).log()
    logits=(p+bias).masked_fill(weight<=0,-1.e4)
    teach=(4.*target+bias).masked_fill(weight<=0,-1.e4).flatten(0,1).softmax(0)
    diff=teach*(teach.clamp_min(1.e-10).log()-logits.flatten(0,1).log_softmax(0))
    rank=(diff.sum(0)*(weight.sum((0,1))>0)).mean()
    return .5*(w*(gate+.65*amount)).sum()+.14*rank


class ValueUpdate(MaterialUpdate):
    """Split six training-only observer labels from four groups of writer evidence."""
    def __init__(self,kind="joint",width=WIDTH):
        super().__init__("joint"if kind in ("shuffled","unlabelled")else kind,width)
        self.control=kind
        self.tokens=nn.Sequential(nn.Linear(36,96),nn.SiLU(),nn.Linear(96,96))
        self.group=nn.Parameter(torch.randn(2,4,96)*.016)
        self.query=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64))
        self.merge=nn.Sequential(nn.Linear(128,width),nn.LayerNorm(width))
        self.estimate=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128))
        self.price=nn.Sequential(nn.Linear(64+64+36+10,128),nn.SiLU(),nn.Linear(128,7))
        nn.init.normal_(self.price[-1].weight,std=.002)
        nn.init.zeros_(self.price[-1].bias)

    def observations(self,b,variant):
        e=b["offer"]
        if self.control=="shuffled":
            e=e.roll(17,1)
        if variant=="uniform":
            e=e.mean(-2,keepdim=True).expand_as(e)
        return e

    def look(self,z,e):
        features=self.tokens(normalized(e))+self.group
        key,val=features.split([32,64],-1)
        q=self.query(z.float()).view(*z.shape[:2],2,1,32).float()
        mask=(e[...,16]>.0001)
        a=(F.normalize(q,dim=-1)*F.normalize(key.float(),dim=-1)).sum(-1)*4.
        if self.pool:
            a=a*0.
        target=a.masked_fill(~mask,-1.e4).softmax(-1)*mask
        confidence=.5*(key.sigmoid()+q.sigmoid()).mean(-1)
        return (val*(target*confidence)[...,None]).sum(-2)

    def material(self,b,local,variant):
        z=super().material(b,local,variant)
        obs=self.look(z,self.observations(b,variant))
        return z+.5*self.merge(obs.flatten(-2))

    def readout(self,b,z,raw,x,uv,world,variant):
        v=self.observations(b,variant)
        fine=self.look(z,v)
        # The same camera solve and the same sparse world displacement as the map head.
        change,uptake,support=world
        q=b["id"]
        axial=(b["L"]*x[:,None]).sum(-1)
        shift=(change[q]*b["ray"]).sum(-1)
        moved=x.norm(dim=-1,keepdim=True).expand_as(shift)
        p=torch.cat([raw[...,:4].softmax(-1),torch.stack([axial,moved,uv[...,1],shift,
                           uptake[q],support[q]],-1).asinh()],-1)
        latent=self.estimate(z.float()).view(*z.shape[:2],2,64).float()
        total=v.sum(-2)
        state=torch.cat([latent,fine,normalized(total),p[:,:,None].expand(-1,-1,2,-1)],-1)
        return output(self.price(state),total)


class PointValue(nn.Module):
    """Small local null model. Same write statistics, point measurements, epochs and supervision."""
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(42+2*4*36,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),
                                  nn.Linear(192,14))
        nn.init.normal_(self.layers[-1].weight,std=.002)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,b):
        v=b["offer"]
        h=self.layers(torch.cat([b["features"],normalized(v).flatten(-3)],-1)).float()
        return output(h.view(*h.shape[:2],2,7),v.sum(-2))
