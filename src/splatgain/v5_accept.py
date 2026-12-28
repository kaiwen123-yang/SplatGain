"""Validate proposed changes on alternate source views, not evaluation cameras."""
import torch
import torch.nn.functional as F


def discrepancy(img,a,c,z):
    rgb=img[...,:3]+.05*(1.-a)
    pred=img[...,3]
    ok=a[...,0]>=.5
    valid=(z>=.3)&(z<=8.)
    delta=(pred-z).abs()
    good=ok&(delta<=.10)&valid
    # Prefer reducing genuine depth conflicts; neither a hole nor a false near surface is free.
    cost=(delta.clamp_max(.2)*3.+.6*(delta>.10)+.35*(delta>.02)+
           .35*(pred<z-.10)+.18*(rgb-c).abs().mean(-1))
    return good,torch.where(ok,cost,2.)*valid


def difference(old,changed,c,z,k,T):
    import gsplat
    h,w=z.shape[1:]
    V=torch.linalg.inv(torch.as_tensor(T,dtype=torch.float,device=old.device))
    K=old.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    def raster(g,views,C,Z):
        img,a,_=gsplat.rasterization(*(g[:,j].contiguous()for j in
                    (slice(0,3),slice(3,7),slice(7,10),10,slice(11,14))),
                    views,K[None].repeat(len(views),1,1),w,h,packed=False,
                    eps2d=.09,near_plane=.05,render_mode="RGB+ED")
        return discrepancy(img,a,C,Z)
    impact=[]
    for i in range(0,len(V),6):
        sl=slice(i,i+6)
        C=torch.as_tensor(c[sl].copy(),device=old.device).float()/255
        Z=torch.as_tensor(z[sl].astype("f"),device=old.device)/5000
        g0,a=raster(old,V[sl].contiguous(),C,Z)
        g1,b=raster(changed,V[sl].contiguous(),C,Z)
        reward=a-b-.65*(g0&~g1).float()
        impact.append(F.avg_pool2d(reward[:,None],5,1,2)[:,0])
    return torch.cat(impact),V,K


def alternatives(b,impact,V,K):
    """Each group uses its source and six nearby views. Count only other-camera agreement."""
    p=b["xyz"]
    n,h,w=impact.shape
    t=V[:,:3,:3]
    origin=b["origin"]
    distance=torch.cdist(origin,origin)+1.5*(1.-t[:,2]@t[:,2].T)
    distance.fill_diagonal_(torch.inf)
    index=distance.argsort(dim=-1,stable=True)[:,:6]
    index=torch.cat([torch.arange(n,device=p.device)[:,None],index],1)
    mat=V[index]
    xyz=torch.einsum("nicj,nvkj->nicvk",p,mat[:,:,:3,:3])+mat[:,None,None,:,:3,3]
    uv=xyz@K.T
    u,v=(uv[...,:2]/uv[...,2:].clamp_min(.001)).floor().long().unbind(-1)
    inside=(xyz[...,2]>.1)&(u>=0)&(v>=0)&(u<w)&(v<h)
    score=impact[index[:,None,None],v.clamp(0,h-1),u.clamp(0,w-1)]*inside
    other=score[...,1:]
    # No extra support from the admitting frame. Drop proposals contradicted by other views.
    valid=(b["weight"]>.05)&inside[...,1:]
    gain=other*valid
    gate=(gain.sum(-1)>0)&((gain>0).sum(-1)>=2)&((gain<0).sum(-1)<=(gain>0).sum(-1))
    return gate&b["active"],(score[...,0]>0)&b["active"],gain.sum(-1)


def rollback(b,g,mask):
    """An old Gaussian shared by several owners can be edited only with majority support."""
    n=len(b["field"])
    idx=b["old"].reshape(-1)
    count=lambda use:torch.zeros(n,device=g.device).index_add_(0,idx,use.flatten().float())
    old=b["active"][:,:,0]
    allow=2*count(mask[:,:,0]&old)>count(old)
    changes=torch.where(allow[:,None],g[:n],b["field"])
    keep=mask[:,:,1:].flatten()[b["eligible"].flatten()]
    assert len(keep)==len(g)-n
    return torch.cat([changes,g[n:][keep]],0),int(allow.sum())
