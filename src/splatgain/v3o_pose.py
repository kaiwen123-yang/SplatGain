"""Observable camera directions and out-of-region validation before any motion is allowed."""
import numpy as np
import torch
from .v3n_profile import camera


def capped(delta,mm):
    x=np.array(delta,dtype=float,copy=True)
    if mm==0:return np.zeros(6)
    x[:3]*=min(1.,.001*mm/max(np.linalg.norm(x[:3]),1.e-12))
    x[3:]*=min(1.,np.deg2rad(mm/20.)/max(np.linalg.norm(x[3:]),1.e-12))
    return x


def design(v,image):
    a=image[...,4]
    z=image[...,3]/a.clamp_min(1e-5)
    uv=(v['uv']-v['lens'][2:])/v['lens'][:2]
    ray=torch.cat((uv,torch.ones_like(a[...,None])),2)
    n=v['normal'][:,None,:].expand_as(ray)
    along=(ray*n).sum(2)
    gt=v['obs'][...,3]
    good=(v['inside'].bool()&(gt>.3)&(gt<8.)&(a>=.5)&((gt-z).abs()<.12)&(along.abs()>.2))
    P=ray*z[...,None]
    A=torch.cat([n,torch.cross(P,n,dim=2)],-1)[good].double().numpy()
    r=((gt-z)*along)[good].double().numpy()
    px=v['uv'][good].numpy().astype(int)
    # Duplicate footprints from different edited UIDs must not count as independent witnesses.
    _,keep=np.unique(px[:,1]*160+px[:,0],return_index=True)
    return A[keep],r[keep],px[keep]


def step(A,r,px,baseline,depth):
    info=dict(rays=len(r),tiles=0,rank=0,parallax=baseline/max(.3,depth),votes=0,admitted=0,
              proposed_mm=0.,actual_mm=0.,improvement=0.,reason='support')
    zero=np.zeros(6)
    if len(r)<32:return zero,info
    cell=px[:,0]//20+8*(px[:,1]//20)
    folds=(px[:,0]>=80).astype(int)+2*(px[:,1]>=60)
    bins=np.bincount(cell,minlength=48)
    info['tiles']=int((bins>0).sum())
    if info['tiles']<8 or np.bincount(folds,minlength=4).min()<4:return zero,info
    scale=np.array([.004]*3+[.002]*3)
    D=A*scale
    def solve(mask):
        # Limit the leverage of any one cell and damp directions unsupported by the data.
        w=1./(.025**2+r[mask]**2)*np.minimum(1.,8/bins[cell[mask]])
        H=(D[mask].T*w)@D[mask]
        S,U=np.linalg.eigh(H)
        ok=S>=.12
        offset=scale*(U@((U.T@(D[mask].T@(w*r[mask])))*ok/(1+S)))
        if info['parallax']<.004:offset[:3]=0.
        return capped(offset,5.),int(ok.sum())
    dx,rank=solve(np.ones(len(r),bool))
    info.update(rank=rank,proposed_mm=1000*float(np.linalg.norm(dx[:3])))
    if rank<3:
        info['reason']='weak_geometry'
        return zero,info
    gains=[]
    for j in range(4):
        test=folds==j
        d,_=solve(~test)
        err=r[test]
        after=err-A[test]@d
        gain=np.mean(np.sqrt(err**2+.015**2)-np.sqrt(after**2+.015**2))
        gains.append(gain)
    info.update(votes=int((np.array(gains)>0.).sum()),improvement=1000.*float(np.mean(gains)))
    if info['votes']<3 or info['improvement']<=.025:
        info['reason']='held_region'
        return zero,info
    info.update(admitted=1,actual_mm=info['proposed_mm'],reason='accepted')
    return dx,info


def trust(v,image,first,middle):
    A,r,px=design(v,image)
    d=v['obs'][...,3].numpy()
    depth=float(np.median(d[d>.3])) if (d>.3).any() else 8.
    return step(A,r,px,float(np.linalg.norm(first[:3,3]-middle[:3,3])),depth)
