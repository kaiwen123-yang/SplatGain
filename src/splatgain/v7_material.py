"""Sparse competition for shared old Gaussian identities across cameras."""
import torch
from torch import nn
from torch.nn import functional as F
from .v7_choice import OpticalUpdate,WIDTH
from .v7_system import conditional
from .v7_responsibility import update
from .v7_shared import solve,scatter
from .v7_catalog import DIM


class MaterialUpdate(OpticalUpdate):
    def __init__(self,kind="joint",width=WIDTH):
        super().__init__(kind,width)
        self.catalog=nn.Sequential(nn.Linear(DIM,64),nn.SiLU(),nn.Linear(64,64))
        self.match=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,65))
        self.restore=nn.Sequential(nn.Linear(64+3*DIM,width),nn.LayerNorm(width))
        self.scramble=kind=="shuffled"
        # In this family, only 3D addresses are permuted in the shuffled control.
        if self.scramble:
            self.kind="joint"

    def lookup(self,b,z,variant):
        observed=b["material"]
        if self.scramble:
            observed=observed.roll(17,1)
        keys=self.catalog(observed)
        q=self.match(z.float())
        null=q[...,64:65]
        if self.pool:
            score=keys.float().tanh().mean(-1)*0.
        else:
            score=(F.normalize(q[...,:64].float(),dim=-1)[:,:,None]*F.normalize(keys.float(),dim=-1)).sum(-1)*4.
        affinity=score-.8*observed[...,21]-.3*observed[...,22]-.6*observed[...,27]
        if variant=="uniform":
            affinity=affinity*0
        probabilities=torch.cat([affinity,null+1.],-1).softmax(-1)[...,:-1]
        evidence=(keys.float().sigmoid()+q[...,:64].float().sigmoid()[:,:,None])*.5
        gate=evidence.mean(-1)*probabilities
        content=(keys.float()*evidence*probabilities[...,None]).sum(-2)
        return observed,gate,content

    def material(self,b,local,variant):
        obs,_,features=self.lookup(b,local,variant)
        h=torch.cat([features,obs.mean(-2),obs.amax(-2),obs.amin(-2)],-1)
        return local+.60*self.restore(h)

    def matched(self,b,z,raw,variant):
        observed,gate,_=self.lookup(b,z,variant)
        p=raw[...,:4].softmax(-1)
        confidence=(1.-.98*p[...,3])*(.5+raw[...,6].sigmoid())*b["legal"]
        w=gate*confidence[...,None]
        ids=b["index"].roll(17,1) if self.scramble else b["index"]
        return dict(b,index=ids),w

    def feedback(self,b,z,r,terms,prior,fixed,variant):
        world,w=self.matched(b,z,r,variant)
        x,v,delta,support,info,alt=solve(world,terms,w,prior,iterations=2,exclude=True,fixed=fixed)
        cost,u,corr=conditional(b,terms,alt)
        obs=b["obs"]-(b["J"]*alt[...,None,:]).sum(-1)
        axial=(info[...,:3]*b["ray"]).sum(-1)
        link=(b["L"]*alt).sum(-1)
        msg=torch.cat([alt,axial[...,None],v[...,None],x[:,None]-alt,(cost-cost[...,:1]).asinh(),
              cost.asinh(),u,corr,link[...,None],(b["resid"]-link)[...,None],obs.asinh(),
              terms[0].sum(-1,keepdim=True),terms[1].sum(-1,keepdim=True)],-1)
        return msg+.4*F.pad(info.asinh(),(0,34)),cost

    def terminal(self,b,z,raw,w,prior,fixed,variant):
        world,mass=self.matched(b,z,raw,variant)
        x,v,delta,support=solve(world,w,mass,prior,iterations=3,fixed=fixed)
        p=raw[...,:4].softmax(-1)
        uptake=scatter(world["index"],(p[...,2:3]*mass)[...,None],len(b["g"]))[:,0]/support.clamp_min(.05)
        return x,torch.stack([v*0.,v],-1),(delta,uptake,support)

    def field(self,b,r,x,uv,variant,world):
        field,actions=update(b,r,x,uv,variant)
        if variant=="retain":
            return field,actions
        delta,uptake,support=world
        n=len(delta)
        move=uptake[:,None]*support[:,None]/(.50+support[:,None])*(delta/1.5).tanh()*.03
        old=field[:n]
        p=torch.cat([old[:,:3]+move,old[:,3:]],1)
        return torch.cat([p,field[n:]],0),actions
