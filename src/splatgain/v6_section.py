"""Cross-view corroborated narrow surfaces and flank-only evidence, no reference queries."""
import torch
from torch.nn import functional as F
from .v5_layers import multiply


def sections(d,r):
    valid=(d>.30)&(d<8.)
    where=torch.zeros_like(d,dtype=torch.long)
    best=torch.zeros_like(d)
    for j,(y,x) in enumerate(((0,r),(r,0),(r,r),(r,-r))):
        a=d.roll((y,x),(-2,-1))
        b=d.roll((-y,-x),(-2,-1))
        diff=torch.minimum(a,b)-d
        good=valid&(diff>.100001)&(a<8)&(b<8)
        diff=torch.where(good,diff.clamp(max=.5),0.)
        where=torch.where(diff>best,j+1,where)
        best=torch.maximum(best,diff)
    where[:,:r]=0
    where[:,-r:]=0
    where[:,:,:r]=0
    where[:,:,-r:]=0
    return where


def sample(c,z,k,T,*,confirm=0,trace=None,prepared=None):
    import numpy as np
    from scipy.spatial.transform import Rotation
    dev="cuda"
    d=torch.tensor(z.astype("f")/5000.,device=dev) if prepared is None else prepared[0]
    h,w=d.shape[1:]
    code=[]
    for i in range(0,len(d),8):
        a=sections(d[i:i+8],3)
        b=sections(d[i:i+8],7)
        code.append(torch.where(a>0,a,torch.where(b>0,b+4,0)))
    mask=torch.cat(code)
    idx=(mask>0).nonzero()
    n,y,x=idx.unbind(-1)
    j=mask[n,y,x]-1
    step=j.new_tensor([[0,1],[1,0],[1,1],[1,-1]])[j%4]
    fx,fy,cx,cy=k
    radius=torch.where(j<4,3,7)
    dy,dx=(step*radius[:,None]).unbind(-1)
    depth=d[n,y,x]
    v=d.new_tensor(T)
    R=v[:,:3,:3]
    O=v[:,:3,3]
    # Confirm the near layer from a different writing camera, at most one pixel away.
    q=torch.stack([(x-cx)/fx,(y-cy)/fy,torch.ones_like(depth)],-1)
    xyz=O[n]+torch.bmm(R[n],q[...,None]).squeeze(-1)*depth[:,None]
    cost=torch.cdist(O,O)+1.5*(1-R[:,:,2]@R[:,:,2].T)
    cost.fill_diagonal_(float("inf"))
    neighbours=cost.argsort(dim=1,stable=True)[:,:6]
    confirmed=[]
    votes=[]
    for start in range(0,len(n),32768):
        sl=slice(start,start+32768)
        cam=neighbours[n[sl]]
        pos=torch.einsum("nki,nkij->nkj",xyz[sl,None]-O[cam],R[cam])
        u,vv,zz=pos.unbind(-1)
        xx=(u*fx/zz.clamp_min(.01)+cx).round().long()
        yy=(vv*fy/zz.clamp_min(.01)+cy).round().long()
        legal=(zz>.30)&(xx>=1)&(yy>=1)&(xx<w-1)&(yy<h-1)
        yy=yy.clamp(1,h-2)
        xx=xx.clamp(1,w-2)
        tol=(.01+.003*zz.square()).clamp_max(.04)
        residual=torch.stack([(d[cam,yy+a,xx+b]-zz).abs()for a,b in ((0,0),(-1,0),(1,0),(0,-1),(0,1))],-1)
        vote=(residual.amin(-1)<tol)&legal
        keep=(vote.sum(-1)>=2)&((residual[...,0]<tol)&legal).any(-1)
        accepted=keep
        if confirm:
            center=d[cam,yy,xx]
            joint=legal&((center-zz).abs()<=.03)&((O[cam]-O[n[sl]][:,None]).norm(dim=-1)>.02)
            for sign in (-1,1):
                u=x[sl]+sign*dx[sl]
                vv=y[sl]+sign*dy[sl]
                obs=d[n[sl],vv,u]
                unit=torch.stack([(u-cx)/fx,(vv-cy)/fy,torch.ones_like(obs)],-1)
                edge=O[n[sl]]+torch.bmm(R[n[sl]],unit[...,None]).squeeze(-1)*obs[:,None]
                vp=torch.einsum("nki,nkij->nkj",edge[:,None]-O[cam],R[cam])
                ex,ey,ez=vp.unbind(-1)
                a=(ex*fx/ez.clamp_min(.01)+cx).round().long()
                b=(ey*fy/ez.clamp_min(.01)+cy).round().long()
                flank_z=d[cam,b.clamp(0,h-1),a.clamp(0,w-1)]
                joint&=(a>=0)&(b>=0)&(a<w)&(b<h)&(ez>.30)
                joint&=((flank_z-ez).abs()<=.03)&(flank_z>center+.100001)
                if sign<0:
                    left=b*w+a
                else:
                    joint&=left!=b*w+a
            keep=keep&(joint.sum(1)>=confirm)
        if trace is not None:
            votes.append(torch.stack([accepted.long(),joint.sum(1) if confirm else torch.zeros_like(xx[:,0])],1))
        confirmed.append(keep)
    vote=torch.cat(confirmed) if confirmed else n.bool()
    flank=torch.zeros_like(d)
    for sign in (-1,1):
        ids=n[vote],(y+sign*dy)[vote],(x+sign*dx)[vote]
        flank[ids]=d[ids]
    # At most one new anisotropic Gaussian per 3 mm cell. Existing old centres are unchanged.
    yes=vote.nonzero().flatten()
    cell=(xyz[yes]*333.3333).round().long()
    if prepared is None:
        _,ix=torch.unique(cell,dim=0,return_inverse=True)
    else:
        assert cell.abs().amax()<(1<<20) if cell.numel() else True
        i0,i1,i2=(cell+(1<<20)).unbind(-1)
        key=(i0<<42)|(i1<<21)|i2
        _,ix=torch.unique(key,sorted=True,return_inverse=True)
    ids=ix.new_full((int(ix.max())+1 if len(ix) else 0,),len(vote))
    ids.scatter_reduce_(0,ix,yes,"amin")
    if trace is not None:
        trace.update(n=n,y=y,x=x,code=j,xyz=xyz,selected=ids,eligible=vote,
                     counts=torch.cat(votes) if votes else n.new_empty((0,2)))
    rot=Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]]
    half=torch.atan2(dy[ids].float(),dx[ids].float())*.5
    zero=torch.zeros_like(half)
    local=torch.stack([half.cos(),zero,zero,half.sin()],-1)
    quat=F.normalize(multiply(d.new_tensor(rot)[n[ids]],local),dim=-1)
    width=torch.where(j[ids]<4,.54,1.0)
    size=torch.stack([width,width*1.4,.25*torch.ones_like(width)],-1)*depth[ids,None]/float(np.sqrt(fx*fy))
    if prepared is None:
        color=torch.tensor(np.asarray(c)[n[ids].cpu().numpy(),y[ids].cpu().numpy(),x[ids].cpu().numpy()],
                           device=dev,dtype=d.dtype)/255.
    else:
        color=prepared[1][n[ids],y[ids],x[ids]].float()/255.
    new=torch.cat([xyz[ids],quat,size,torch.ones_like(half[:,None])*.78,color],1)
    return new,((flank*5000).round().cpu().numpy().astype("u2") if prepared is None else flank)


def restrict(field,stats,strength,axis=True):
    p=field.clone()
    # Each conflict already has measured backup at its flank. Require actual
    # projected support there, and saturate the dose after several observations.
    score=stats[:,6:9]/(stats[:,6:9]+stats[:,3:6]+.3)
    dose=stats[:,2:3]/(stats[:,2:3]+.5)
    if not axis:
        score=score.mean(1,keepdim=True)
    p[:,7:10]*=torch.exp(-strength*score*dose)
    return p
