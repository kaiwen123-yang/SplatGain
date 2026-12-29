"""Relative-motion-consistent colour evidence at four competing depths, from writes only."""
import torch
from .v7_stereo import neighbours,match,verify,tests

CHANNELS=16
SLOTS=4
NOISE=.075


def samples(rgb,d,k,T,source,sites,dist,other):
    """Photometric axial and pose derivatives at fixed camera and pixel associations."""
    h,w=d.shape[-2:]
    O=T[:,:3,3];R=T[:,:3,:3]
    image=rgb.flatten(1,2)
    intensity=dist.new_tensor([.25,.55,.20])
    x,y=sites%w,sites//w
    r=torch.stack([(x-k[2])/k[0],(y-k[3])/k[1],torch.ones_like(dist[:,0])],-1)
    direction=(R[source]@r[...,None]).squeeze(-1)
    lever=dist[...,None]*direction[:,None]
    point=O[source,None]+lever
    Q=R[other]
    local=point[:,None]-O[other][:,:,None]
    camera=local@Q
    a,b,z=camera.unbind(-1)
    u=k[0]*a/z.clamp_min(.12)+k[2]
    v=k[1]*b/z.clamp_min(.12)+k[3]
    inside=(z>.14)&(u>1)&(u<w-2)&(v>1)&(v<h-2)&(dist[:,None]>.15)&(dist[:,None]<=8.)
    col=u.floor().long().clamp(1,w-3)
    row=v.floor().long().clamp(1,h-3)
    p=(u-col).clamp(0,1)[...,None];q=(v-row).clamp(0,1)[...,None]
    idx=row*w+col
    def read(off):
        return image[other[:,:,None],idx+off].float()/255.
    left,right,ll,rr=[read(i)for i in (0,1,w,w+1)]
    top=left+p*(right-left)
    bottom=ll+p*(rr-ll)
    c=top+q*(bottom-top)
    du=(((1.-q)*(right-left)+q*(rr-ll))*intensity).sum(-1)
    dv=((bottom-top)*intensity).sum(-1)
    current=image[source,sites].float()/255.
    difference=current[:,None,None]-c
    residual=(difference*intensity).sum(-1)/NOISE
    X=k[0]*du/z.clamp_min(.12)
    Y=k[1]*dv/z.clamp_min(.12)
    Z=-(a*X+b*Y)/z.clamp_min(.12)
    derivative=torch.stack([X,Y,Z],-1)@Q.transpose(-1,-2)
    # x uses 2 cm and .01 rad. The z offset follows the original non-unit ray.
    gradient=derivative*(.02/NOISE)
    axial=(gradient*direction[:,None,None]).sum(-1)
    pose=torch.cat([gradient,.5*torch.cross(lever[:,None].expand_as(gradient),gradient,dim=-1)],-1)
    ix=v.round().long().clamp(0,h-1)*w+u.round().long().clamp(0,w-1)
    observed=d.flatten(1)[other[:,:,None],ix]
    valid=inside&(observed>=.30)&(observed<=8.)
    delta=(observed-z)
    behind=valid&(delta<-.06)
    scale=(O[source,None]-O[other]).norm(dim=-1)[...,None]/z.clamp_min(.12)
    center=(residual*inside).clamp(-7.,7.)
    active=inside&~behind
    geom=torch.stack([center,difference.abs().mean(-1),du,dv,axial.asinh(),
          (delta*20.).clamp(-4.,4.)*valid,valid.float(),inside.float(),
          behind.float(),scale.clamp_max(2.),u-col,v-row,(delta.abs()<.03)*valid,
          (delta>.10)*valid,(gradient.square().sum(-1)).sqrt().log1p(),active.float()],-1)
    return geom*inside[...,None],pose*active[...,None],axial*active,center*active


@torch.no_grad()
def build(rgb,d,k,T,field,b):
    n,h,w=d.shape
    poses=d.new_tensor(T)
    layout=b["px"]
    f=torch.arange(n,device=d.device)[:,None].expand_as(layout)
    ids=(layout+f*h*w).flatten().int().contiguous()
    neighbours_all=neighbours(poses)
    points=match(ids,neighbours_all,rgb,d,k,poses)
    support=verify(ids,points,d,k,poses,neighbours_all)
    stereo=torch.cat([points,support],-1)
    flags=tests(stereo)
    # Photometry is evaluated on exactly the six neighbours used for the depth constraints.
    axis=poses[:,:3,2]
    distance=torch.cdist(poses[:,:3,3],poses[:,:3,3])+1.5*(1.-axis@axis.T)
    distance.fill_diagonal_(torch.inf)
    near=distance.argsort(dim=1,stable=True)[:,:6]
    peak=((field[b["id"],:3]-poses[:,None,:3,3])*axis[:,None]).sum(-1)*b["match"]
    levels=torch.stack([b["depth"],peak,b["proposal"][...,1],points[:,0].reshape_as(layout)],-1)
    records=[]
    for lo in range(0,len(ids),4096):
        sl=slice(lo,lo+4096)
        i=f.flatten()[sl]
        features,J,A,res=samples(rgb,d,k,poses,i,layout.flatten()[sl],levels.flatten(0,1)[sl],near[i])
        assert features.size(-1)==CHANNELS
        records.append((features,J[:,:,0].clamp(-14.,14.),A[:,:,0].clamp(-14.,14.),
                        A[:,:,1].clamp(-14.,14.),res[:,:,0],res[:,:,1]))
    names=("evidence_rgb","J_rgb","A_rgb","B_rgb","res_rgb","old_rgb")
    result={name:torch.cat(items).unflatten(0,layout.shape)for name,items in zip(names,zip(*records))}
    result["stereo"]=stereo.unflatten(0,layout.shape)
    result["mutual"]=flags["mutual"].reshape_as(layout)
    assert all(t.isfinite().all()for t in result.values())
    return result
