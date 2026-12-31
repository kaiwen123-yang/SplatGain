"""Competing thin Gaussian proposals and actual foreground costs on source projections."""
import torch
from .v9_strips import nominate,witnesses,assemble,JITTER,evidence

HYP=len(JITTER)
CAP=96
FLOOR=.70
DIM=20
ACT=("background","retain","birth","adjust")


def cell(x,unit=.04):
    q=torch.floor(x/unit).long()
    if q.abs().max()>=2**19:
        raise ValueError("outside the coordinate range")
    return (q[:,0]+2**19)*2**40+(q[:,1]+2**19)*2**20+(q[:,2]+2**19)


def compete(g,score,cam,group,cap):
    """An incumbent and one proposal per world cell, before any camera adjustment."""
    keys=cell(g[:,:3])
    _,i=keys.unique(return_inverse=True)
    n=int(i.max())+1
    r=score.argsort(descending=True,stable=True)
    best=i.new_full((n*2,),len(i)).scatter_reduce_(0,i[r]*2+group[r],torch.arange(len(i),device=i.device),"amin")
    slots=best.reshape(n,2)
    present=slots<len(i)
    ids=r[slots.clamp_max(len(i)-1)]
    rank=score[ids].masked_fill(~present,-1.).amax(1)
    # An old-only item does not depend on any of this camera's hypotheses.
    owner=cam[torch.where(present[:,1],ids[:,1],ids[:,0])]
    priority=(rank+.08*present.all(1)).argsort(stable=True,descending=True)
    rows=priority[owner[priority].argsort(stable=True)]
    location=owner[rows]
    first=i.new_full((len(group),),len(rows))
    pos=torch.arange(len(rows),device=i.device)
    first.scatter_reduce_(0,location,pos,"amin")
    keep=rows[(pos-first[location])<CAP]
    if len(keep)>cap:
        keep=keep[(rank[keep]+.08*present[keep].all(1)).argsort(descending=True,stable=True)[:cap]]
        keep=keep[owner[keep].argsort(stable=True)]
    final=ids[keep]
    valid=present[keep]
    final=torch.where(valid,final,final.flip(-1))
    return final,valid,owner[keep]


def combine(old,new):
    """A measured adjustment stays attached to the old axis and retains its opacity."""
    q=old.clone()
    q[...,:3]=.5*(old[...,:3]+new[...,:3])
    q[...,7:10]=(old[...,7:10]*new[...,7:10]).sqrt()
    q[...,11:14]=.5*(old[...,11:14]+new[...,11:14])
    return q


@torch.no_grad()
def proposals(t,k,z,c,labels,cap=8192):
    p=nominate(z,c)
    witness=witnesses(t,k,z,labels,p)
    zero=labels.new_zeros(len(t))
    ids=torch.arange(len(p["camera"]),device=z.device)
    base=assemble(p,t,k,ids,zero)[:,1].contiguous()
    score=evidence(witness[:,0]).sigmoid()
    pair,kept,owner=compete(base,score,p["camera"],labels[p["camera"]],cap)
    old,new=pair.unbind(-1)
    previous=base[old,None].expand(-1,HYP,-1)
    observed=torch.stack([assemble(p,t,k,new,zero+h)[:,1]for h in range(HYP)],1)
    merged=combine(previous,observed)
    bank=torch.stack((previous,observed,merged),2)
    masks=torch.cat([kept,kept.all(1,keepdim=True)],1)
    source=p["camera"][pair]
    assert ((labels[source[:,0]]==0)|~kept[:,0]).all()and ((labels[source[:,1]]==1)|~kept[:,1]).all()
    assert torch.equal(observed[:,0],base[new])or torch.allclose(observed[:,0],base[new],atol=3.e-6,rtol=0.)
    return bank,masks,owner,source


def neighbours(t,labels,owner,source,n=4):
    cost=torch.cdist(t[:,:3,3],t[:,:3,3])+1.4*(1.-t[:,:3,2]@t[:,:3,2].T)
    dist=cost[owner]
    dist.scatter_(1,source,torch.inf)
    groups=[]
    for j in (0,1):
        q=dist.masked_fill(labels[None]!=j,torch.inf)
        idx=q.argsort(stable=True)[:,:n]
        if idx.shape[1]!=n or not torch.isfinite(q.gather(1,idx)).all():
            raise ValueError("insufficient other camera samples")
        groups.append(idx)
    return torch.cat(groups,1)


def covariance(g):
    """Rotate diagonal squared scales to the world, with scalar-first quaternions."""
    w,x,y,z=torch.nn.functional.normalize(g[...,3:7],dim=-1).unbind(-1)
    R=torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                   2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                   2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).view(*g.shape[:-1],3,3)
    return (R*g[...,None,7:10].square())@R.transpose(-1,-2)


def project(g,view,k):
    """Batched pinhole footprint for one isolated Gaussian per option."""
    n=len(g)
    x=g[:,None,:,:3]@view[:,:,:3,:3].transpose(-2,-1)+view[:,:,:3,3,None].transpose(-1,-2)
    a,b,d=x.unbind(-1)
    inv=d.clamp_min(.10).reciprocal()
    u,v=k[0]*a*inv+k[2],k[1]*b*inv+k[3]
    q=torch.zeros_like(d)
    A=torch.stack([k[0]*inv,q,-k[0]*a*inv.square(),q,k[1]*inv,-k[1]*b*inv.square()],-1)
    A=A.reshape(n,len(view[0]),g.shape[1],2,3)@view[:,:,None,:3,:3]
    S=A@covariance(g)[:,None]@A.transpose(-2,-1)
    s,t,r=S[...,0,0]+.09,S[...,1,1]+.09,S[...,0,1]
    norm=(s*t-r.square()).clamp_min(1.e-7)
    return u,v,d,t/norm,s/norm,-r/norm


def columns(g,view,k,idx,z,c,parent):
    """Local footprint counts. The two proposal-source cameras are excluded by the caller."""
    _,h,w=z.shape
    u,v,d,ii,jj,ij=project(g,view,k)
    offset=torch.arange(-2,3,device=g.device)
    y,x=torch.meshgrid(offset,offset,indexing="ij")
    x=u.round().long()[...,None]+x.flatten()
    y=v.round().long()[...,None]+y.flatten()
    dx,dy=x-u[...,None],y-v[...,None]
    opacity=g[:,None,:,10,None]*torch.exp(-.5*(dx.square()*ii[...,None]+
                    dy.square()*jj[...,None]+2.*dx*dy*ij[...,None]).clamp_min(0.))
    d=d[...,None]
    inside=(x>=0)&(y>=0)&(x<w)&(y<h)&(d>=.3)&(d<=8.)
    ix=(idx[:,:,None,None]*h+y.clamp(0,h-1))*w+x.clamp(0,w-1)
    target=z.flatten()[ix]
    prior=parent.flatten()[ix]
    valid=inside&(target>=.3)&(target<=8.)
    supported=(opacity>=FLOOR)&valid
    allowed=(prior==0.)|(prior>=d-.1)
    edit=supported&allowed
    diff=d-target
    err=prior-target
    after=diff.abs()<=.10
    before=(prior>0.)&(err.abs()<=.10)
    near=diff<-.10
    was_near=(prior>0.)&(err<-.10)
    accurate=diff.abs()<=.02
    was_accurate=(prior>0.)&(err.abs()<=.02)
    gain=edit&after&~before
    harm=edit&~after&before
    blocked=edit&near&~was_near
    obs=c.reshape(-1,3)[ix].float()/255.
    colour=(obs-g[:,None,:,None,11:14]).abs().mean(-1)
    def sum2(a):
        return a.float().sum((1,3))
    def share(a):
        return sum2(a)/sum2(edit).clamp_min(1.)
    per_view=(edit&after).any(-1)
    middle=idx.shape[1]//2
    count=sum2(edit)
    sample=sum2(supported)
    vx=edit.float()
    # Counterfactual if this were the only thin element in front of the original map.
    cost=(after.float()-before.float()+.32*(accurate.float()-was_accurate.float())-
          .38*(near.float()-was_near.float())-.25*harm.float()-.035*colour)*vx
    target_gain=sum2(cost)
    independent=per_view[:,:middle].any(1)&per_view[:,middle:].any(1)
    support=sum2(edit&after)
    # Keep both the rate and the absolute observed effect.
    features=torch.stack((count.log1p(),sample.log1p(),sum2(valid).log1p(),share(gain),share(harm),
              share(blocked),share(edit&before),share(edit&after),share(edit&accurate),
              share(edit&(diff>.1)),share(edit&(prior==0.)),share(colour*vx),
              per_view.float().mean(1),independent.float(),share(vx*diff.clamp(-.3,.3))*3.,
              share(vx*err.clamp(-.3,.3))*3.,share(vx*opacity),
              target_gain/(1.+count),support.log1p(),sum2((edit&after)*opacity).log1p()),-1)
    return features,torch.stack((target_gain,count,sum2(gain),sum2(harm),sum2(blocked)),2)


@torch.no_grad()
def statistics(bank,t,k,z,c,parent,idx,batch=256):
    if c.shape!=(*z.shape,3)or parent.shape!=z.shape or len(bank)!=len(idx) or bank.shape[1:]!=(HYP,3,14):
        raise ValueError("inconsistent projection samples")
    matrices=torch.linalg.inv(t)
    # The incumbent is the same under all rotations of a different, incoming camera.
    compact=torch.cat((bank[:,:1,0],bank[:,:,1:].flatten(1,2)),1)
    groups=[]
    for first in range(0,len(bank),batch):
        sel=slice(first,first+batch)
        q=idx[sel]
        groups.append(columns(compact[sel],matrices[q],k,q,z,c,parent))
    def expand(p):
        return torch.cat((p[:,None,:1].expand(-1,HYP,-1,-1),p[:,1:].reshape(len(p),HYP,2,-1)),2)
    return tuple(expand(torch.cat(v))for v in zip(*groups,strict=True))


def action_score(stats):
    impact,count,_,_,_=stats.unbind(-1)
    return impact/(count+3.).sqrt()
