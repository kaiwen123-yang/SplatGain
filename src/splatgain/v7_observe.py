"""Write-only, pose-aware site observations. Neither labels nor readout cameras enter this file."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .v7_index import selected

COUNT=256
NEIGHBORS=6
STEPS=((1,0),(-1,0),(0,1),(0,-1),(3,0),(-3,0),(0,3),(0,-3))


def bins(score,rows,cols):
    """Exact maximum, lowest pixel address wins. Supports odd image sizes."""
    n,h,w=score.shape
    idx=torch.arange(h*w,device=score.device)
    tile=((idx//w*rows//h)*cols+(idx%w*cols//w))[None].expand(n,-1)
    weight=score.flatten(1)
    peak=weight.new_full((n,rows*cols),-1.e6).scatter_reduce_(1,tile,weight,"amax")
    pixels=torch.where(peak.gather(1,tile)==weight,idx,h*w)
    return tile.new_full((n,rows*cols),h*w).scatter_reduce_(1,tile,pixels,"amin")


def choose(z,rgb,ed,opacity):
    n,h,w=z.shape
    y,x=torch.meshgrid(torch.arange(h,device=z.device),torch.arange(w,device=z.device),indexing="ij")
    ok=(z>=.30)&(z<=8)&(x>=4)&(x<w-4)&(y>=4)&(y<h-4)
    jump=torch.zeros_like(z)
    grad=torch.zeros_like(z)
    for axis in (1,2):
        for distance in (-3,3):
            p=z.roll(distance,axis)
            jump+=((p-z>.1)&(p<=8)).float()+.15*(p==0)
            grad+=(p-z).abs().clamp_max(.05)
    # Mix disagreements, one-sided boundaries, appearance residuals and unexceptional rays.
    err=(ed-z).abs().clamp_max(.20)*5+(1-opacity).clamp(0,1)
    idx=(y*w+x)[None].expand(n,-1,-1)
    scramble=((idx*1664525+(torch.arange(n,device=z.device)[:,None,None]+3)*1013904223)&65535)/65536.
    edge=(jump.clamp_max(2)*.5+.18*err+.02*scramble)
    color=(rgb.float()/255.-rgb.roll(1,2).float()/255.).abs().mean(-1)
    conflict=err+.2*color+.02*scramble
    clean=scramble-.6*grad/.2
    loc=[]; active=[]
    for priority in (conflict,edge,clean,err*.45+color+scramble*.6):
        hit=bins(torch.where(ok,priority,-2.),8,8)
        active.append(ok.flatten(1).gather(1,hit))
        ok.flatten(1).scatter_(1,hit,False)
        loc.append(hit)
    return torch.cat(loc,1),torch.cat(active,1)


def render(g,inv,K,height,width):
    import gsplat
    cloud=[g[:,sl].contiguous() for sl in (slice(0,3),slice(3,7),slice(7,10),10,slice(11,14))]
    return gsplat.rasterization(*cloud,inv.contiguous(),K[None].repeat(len(inv),1,1),width,height,
       packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED",backgrounds=g.new_full((len(inv),3),.05))


def project(xyz,near,poses,K,z,c,rgb):
    """Local Jacobian of depth difference, including image motion on sloped surfaces."""
    n,h,w=z.shape
    R=poses[:,:3,:3]
    O=poses[:,:3,3]
    p=xyz[:,:,None]-O[near][:,None]
    cam=torch.einsum("ntvi,nvij->ntvj",p,R[near])
    a,b,d=cam.unbind(-1)
    uv=cam[...,:2]/d[...,None].clamp_min(.1)*K.diag()[:2]+K[:2,2]-.5
    x,y=uv.round().long().unbind(-1)
    legal=(x>0)&(x+1<w)&(y>0)&(y+1<h)&(d>.15)
    idx=(y*w+x).clamp(w+1,h*w-w-2)
    samples=torch.stack([z.flatten(1)[near[:,None],idx+shift]for shift in (0,-1,1,-w,w)],-1)
    obs=samples[...,0]
    good=legal&(obs>=.3)&(obs<=8.)
    difference=obs-d
    agree=good&(difference.abs()<(.012+.004*d.square()).clamp_max(.06))
    support=(samples[...,1:]-obs[...,None]).abs().amax(-1)<.035
    du=(samples[...,2]-samples[...,1])*.5*support
    dv=(samples[...,4]-samples[...,3])*.5*support
    # d - D(pi(p)) differentiated in camera coordinates, then expressed in world coordinates.
    nx=(-K[0,0]*du/d.clamp_min(.15)).clamp(-3,3)
    ny=(-K[1,1]*dv/d.clamp_min(.15)).clamp(-3,3)
    normal=torch.stack([nx,ny,1.-(nx*a+ny*b)/d.clamp_min(.15)],-1)
    vector=torch.einsum("ntvi,nvji->ntvj",normal,R[near])*good[...,None]
    axis=R[near][...,2][:,None].expand_as(vector)*good[...,None]
    colors=c.flatten(1,2)[near[:,None],idx].float()/255.
    error=(difference/.02).clamp(-10,10)*good
    # Include sources behind the point and in front of it, separately.
    diff=(samples-d[...,None]).clamp(-.20,.20)*5
    base=torch.cat([diff,(samples>0).float(),colors-rgb[:,:,None],uv-uv.round(),
         nx[...,None],ny[...,None],agree[...,None].float(),good[...,None].float()],-1)
    return dict(features=base*legal[...,None],J=vector,axis=axis,r=error,
           valid=good,agree=agree,through=good&(difference>.10),blocked=good&(difference<-.10))


def packet(c,z,k,T,g,*,strict=True,prepared=None,batch=4,samples=None,proposal=None):
    device="cuda"
    rot=torch.tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]],device=device,dtype=torch.float)
    t=torch.tensor(T,device=device,dtype=torch.float)
    inv=torch.linalg.inv(t)
    f=torch.as_tensor(g,device=device,dtype=torch.float)
    O=t[:,:3,3]
    R=t[:,:3,:3]
    fx,fy,cx,cy=k
    K=f.new_tensor([[fx,0,cx+.5],[0,fy,cy+.5],[0,0,1]])
    if prepared is None:
        depth=torch.as_tensor(z.astype("f")/5000.,device=device)
        rgb=torch.as_tensor(np.ascontiguousarray(c),device=device)
    else:
        depth,rgb=prepared
    n,h,w=z.shape
    near=torch.cdist(O,O)+1.5*(1.-R[:,:,2]@R[:,:,2].T)
    near.fill_diagonal_(torch.inf)
    near=near.argsort(dim=1,stable=True)[:,:NEIGHBORS]
    assert near.shape==(n,NEIGHBORS)
    results=[]
    for i in range(0,n,batch):
        sl=slice(i,i+batch)
        img,alpha,meta=render(f,inv[sl],K,h,w)
        if samples is None:
            ids,active=choose(depth[sl],rgb[sl],img[...,3],alpha[...,0])
        else:
            ids=samples[sl].contiguous()
            assert ids.dtype==torch.long and ids.shape[0]==len(img) and ids.ndim==2
            assert ids.min()>=0 and ids.max()<w*h
            active=torch.ones_like(ids,dtype=torch.bool)
        info=selected(meta,f[:,10].contiguous(),ids)
        measured=img.flatten(1,2).gather(1,ids[...,None].expand(-1,-1,4))
        opacity=alpha[...,0].flatten(1).gather(1,ids)
        err=(info[...,1]-measured[...,3]).abs()
        mismatch=torch.maximum(((info[...,0]-opacity).abs()).amax(),(err*(opacity>.1)).amax())
        results.append((ids,info,measured,opacity,mismatch[None],active))
    ids,info,measured,opacity,mismatch,active=(torch.cat(x)for x in zip(*results))
    if strict:
        assert mismatch.max()<1.e-4,float(mismatch.max())
    i=torch.arange(n,device=device)[:,None]
    y,x=ids//w,ids%w
    z0=depth[i,y,x]
    if proposal is not None:
        assert proposal.shape==depth.shape and proposal.device==depth.device
        z0=proposal[i,y,x]
    legal=active&(z0>=.3)&(z0<=8)&(x>=4)&(x<w-4)&(y>=4)&(y<h-4)
    center=rgb[i,y,x].float()/255.
    loc=torch.stack([(x-cx)/fx,(y-cy)/fy,torch.ones_like(z0)],-1)
    ray=loc@R.transpose(1,2)
    xyz=O[:,None]+z0[...,None]*ray
    address=info[...,3].long()
    key=f[address]
    peak=info[...,5]
    da=(peak-z0)
    match=legal&(info[...,4]>.02)&(opacity>.1)
    oldp=O[:,None]+peak[...,None]*ray
    co=project(xyz,near,t,K,depth,rgb,center)
    ob=project(oldp,near,t,K,depth,rgb,key[...,11:])
    neighbor=O[near]-O[:,None]
    baseline=neighbor[:,None].expand(-1,ids.size(1),-1,-1).clamp(-2,2)
    v=torch.cat([co["features"],ob["features"]*match[...,None,None],baseline],-1)
    patch=torch.stack([depth.flatten(1)[i,(ids+u+v*w).clamp(0,w*h-1)] for u,v in STEPS],-1)
    ed=measured[...,3]
    diff=torch.stack([z0/4,((ed-z0)*5).clamp(-1,1),opacity,info[...,2].clamp(0,1),info[...,4],
                (da*5).clamp(-1,1),info[...,6].clamp_max(20)*.1,info[...,8],
                ((info[...,9]-z0)*5).clamp(-1,1),legal.float(),match.float()],-1)
    global_features=torch.cat([diff,loc[...,:2],center,measured[...,:3]-center,
                 ((patch-z0[...,None])*5).clamp(-1,1),(patch>0).float(),
                 torch.log1p(key[...,7:10]*100)*match[...,None],key[...,10:11]*match[...,None],
                 (key[...,11:]-center)*match[...,None]],-1)
    assert global_features.shape[-1]==42 and v.shape[-1]==41
    # 2 cm for translation and surface offsets, .01 rad for camera rotations.
    normal=co["J"]
    j=torch.cat([normal,.5*torch.cross((xyz-O[:,None])[:,:,None].expand_as(normal),normal,dim=-1)],-1)
    eye=R[...,2][:,None].expand_as(ray)
    link=torch.cat([eye,.5*torch.cross(xyz-O[:,None],eye,dim=-1)],-1)
    axial=(normal*ray[:,:,None]).sum(-1)
    t_old=(ob["J"]*ray[:,:,None]).sum(-1)
    dx=(patch[...,1]-patch[...,0]).clamp(-1,1)
    dy=(patch[...,3]-patch[...,2]).clamp(-1,1)
    return dict(g=f,features=global_features,views=v,legal=legal,match=match,id=address,
           depth=z0,rgb=center,ray=ray,point=xyz,origin=O,rot=rot,px=ids,
           scale=z0/float(np.sqrt(fx*fy)),angle=torch.atan2(dy,dx),
           resid=(da/.02).clamp(-12.,12.)*match,
           J=j,L=link,A=axial,B=t_old,obs=co["r"],before=ob["r"],available=co["valid"]&legal[...,None],
           known=ob["valid"]&match[...,None],confirm=co["agree"],conflict=co["through"],
           through=ob["through"]&match[...,None],stable=ob["agree"]&match[...,None],
           opacity=opacity,ed=ed,main=info[...,4])
