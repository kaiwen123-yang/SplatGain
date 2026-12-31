"""Range-aware trust regions for an offline fit of a two-layer RGB-D map."""
import torch
from torch import nn
from torch.nn.functional import normalize
from .v8_witness import camera_set
from .v8_optics import risk,surface_cost


@torch.no_grad()
def sight(g,poses,labels,count=3):
    """Mean ray to cameras of both writing laps. No query camera enters the trust region."""
    origin=poses[:,:3,3]
    values=[]
    for part in g[:,:3].split(2048):
        ids=camera_set(part,poses,labels,count)
        vec=part[:,None]-origin[ids]
        dist=vec.norm(dim=-1).clamp_min(.01)
        direction=normalize((vec/dist[...,None]).mean(1),dim=-1)
        distance=dist.median(dim=1).values
        values.append(torch.cat((direction,distance[:,None]),1))
    return torch.cat(values)


def orient(base,v):
    """A unit quaternion in world coordinates left-multiplies the initial orientation."""
    delta=normalize(torch.cat((torch.ones_like(v[:,:1]),v*.14),1),dim=1)
    a,b=delta[:,:1],delta[:,1:]
    u,w=base[:,:1],base[:,1:]
    return torch.cat((a*u-(b*w).sum(1,keepdim=True),a*w+u*b+torch.linalg.cross(b,w)),1)


class Geometry(nn.Module):
    def __init__(self,field,directions,mode):
        super().__init__()
        self.register_buffer("base",field)
        self.register_buffer("near",directions)
        self.change=nn.Parameter(torch.zeros_like(field[:,:13]))
        self.mode=mode

    def forward(self):
        h=self.change.tanh()
        b=self.base
        delta=.085*h[:,:3]
        if self.mode!="base":
            ray=self.near[:,:3]
            limit=(.045+.009*self.near[:,3:4].square()).clamp(.085,.40)
            delta=delta+ray*((h[:,:3]*ray).sum(dim=1,keepdim=True)*(limit-.085))
        q=b[:,3:7] if self.mode in ("base","range") else orient(b[:,3:7],h[:,10:13])
        return torch.cat((b[:,:3]+delta,q,b[:,7:10]*torch.exp(.75*h[:,3:6]),
                          (b[:,10:11]+.55*h[:,6:7]).clamp(.001,.999),
                          (b[:,11:14]+.30*h[:,7:10]).clamp(0.,1.)),1)


def normal_band(error,sigma,tolerance):
    # Gaussian error model. This is a training surrogate, not a sensor calibration.
    scale=sigma*2.**.5
    return .5*(torch.erf((error+tolerance)/scale)-torch.erf((error-tolerance)/scale))


def distribution(old,new,target,rgb,enhance):
    cost,geo,photo=risk(old,new,target,rgb,"marginal")
    if not enhance:
        return cost,geo,photo
    sigma=(.019+.0027*target.square()).clamp(.02,.12)
    def loss(z):
        e=z-target
        return (1.30-normal_band(e,sigma,.10)-.30*normal_band(e,sigma,.02)
                +.20*torch.sigmoid((-.10-e)/sigma))
    p0=torch.sigmoid((old[2]-.5)/.065)
    p1=torch.sigmoid((new[2]-.5)/.065)
    value=p1*loss(new[0])+(1.-p1)*(p0*loss(old[0])+(1.-p0)*1.85)
    valid=(target>=.3)&(target<=8.)
    outcome=(value*valid).sum()/valid.sum().clamp_min(1)
    original=p1*surface_cost(new[0],target)+(1.-p1)*(
        p0*surface_cost(old[0],target)+(1.-p0)*1.75)
    geometric=(original*valid).sum()/valid.sum().clamp_min(1)
    return cost+.55*(outcome-geometric),.45*geo+.55*outcome.detach(),photo
