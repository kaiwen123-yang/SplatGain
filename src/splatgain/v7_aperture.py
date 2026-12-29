"""Evidence for multiple layers at one world position and the rays in its immediate neighbourhood.

A source-only local reconstruction is registered against an existing optical field.
The local coordinate system does not depend on registration errors of that field.
"""
import torch
from torch.nn import functional as F
from .v7_virtual import correspondences,project

SIDE=8
COUNT=96
VIEWS=8
ATOMS=8
STRIDE=SIDE*SIDE


def tiles(p,number=COUNT):
    n,h,w,_=p.shape
    assert h%SIDE==w%SIDE==0 and 0<number<=h*w//STRIDE
    front,back=p[...,2],p[...,5]
    pair=(front>.3)&(back>front+.10)
    reliable=(p[...,10]>.01)&(p[...,3]>1)
    opening=pair.float()
    # High colour dispersion on the near explanation is evidence against a static coating.
    signal=(p[...,11]*10.).clamp_max(1.)+.25*reliable+.1*p[...,6].clamp_max(6)
    density=F.avg_pool2d((opening*(.5+signal))[:,None],SIDE,SIDE)[:,0]
    edge=F.max_pool2d(opening[:,None],SIDE,SIDE)[:,0]
    # Spread small groups across the frame without looking at an object mask.
    address=torch.arange(density[0].numel(),device=p.device)
    seed=torch.arange(n,device=p.device)[:,None]
    jitter=((address*1664525+(seed+37)*1013904223)&65535).float()/65536.
    score=(.35*edge+density).flatten(1)*(.60+.40*jitter)+.0001*jitter
    order=score.topk(number,dim=1).indices
    top=(order//(w//SIDE))*w*SIDE+(order%(w//SIDE))*SIDE
    idx=torch.arange(STRIDE,device=p.device)
    return top[...,None]+(idx//SIDE*w+idx%SIDE)


def assemble(d,rgb,k,T,Q,omit,number=COUNT):
    n=len(Q)
    begin=torch.arange(n,device=d.device)
    frames,layers,sites=[],[],[]
    for i in range(0,n,3):
        sl=slice(i,i+3)
        p=project(d,rgb,k,T,Q[sl],begin[sl],omit=omit)
        loc=tiles(p,number)
        near,_=correspondences(T,Q[sl],begin[sl],VIEWS,omit)
        layers.append(p.reshape(len(p),-1,16)[torch.arange(len(p),device=d.device)[:,None,None],loc])
        frames.append(near.long())
        sites.append(loc)
    return torch.cat(sites),torch.cat(layers),torch.cat(frames)


def samples(d,rgb,ev,k,T,pose,near,ids,p):
    h,w=d.shape[-2:]
    x=ids%w
    y=ids//w
    ray=torch.stack([(x-k[2])/k[0],(y-k[3])/k[1],torch.ones_like(x).float()],-1)
    depth=torch.stack([p[...,2],p[...,5]],-1)
    world=(ray@pose[:3,:3].T)[...,None,:]*depth[...,None]+pose[:3,3]
    rays=world[...,None,:]-T[near,:3,3]
    proj=torch.einsum("pslvi,vij->pslvj",rays,T[near,:3,:3])
    z=proj[...,2]
    uv=proj[...,:2]/z[...,None].clamp_min(.05)*p.new_tensor(k[:2])+p.new_tensor(k[2:])
    u,v=uv.unbind(-1)
    ok=(u>=3.)&(u<w-4)&(v>=3.)&(v<h-4)&(z>.2)&(depth[...,None]>.2)
    xy=uv.round().long()
    dx,dy=xy.unbind(-1)
    pixels=dy.clamp(3,h-4)*w+dx.clamp(3,w-4)
    view=near[None,None,None].expand_as(pixels)
    addr=view*h*w+pixels
    sensor=d.flatten()[addr]
    valid=(sensor>=.3)&(sensor<=8.)&ok
    colors=rgb.reshape(-1,3)
    delta=ids.new_tensor([0,-2,2,-2*w,2*w,-3,3,-3*w,3*w])
    values=colors[addr[...,None]+delta].float()/255.
    lum=values@p.new_tensor([.25,.55,.20])
    center=values[...,0,:]
    dist=(center-p[...,None,None,13:16]).abs().mean(-1)
    e=ev.view(-1,ev.shape[-1])[addr].float()
    active=(e[...,8]>.5)&((e[...,0]-z).abs()<.065)
    extra=torch.stack([e[...,5],e[...,6],e[...,7],e[...,10],e[...,13]],-1)
    position=(uv-xy.float())*2.
    fixed=torch.stack([ok.float(),valid.float(),
            torch.asinh((sensor-z)*40.)*valid,((sensor-z)>.1)&valid,
            ((z-sensor)>.1)&valid,dist,active.float(),e[...,11],e[...,12]],-1)
    item=torch.cat([fixed,center,lum[...,1:]-lum[...,:1],extra*active[...,None],position],-1)
    item=item.masked_fill(~ok[...,None],0.)
    baseline=(T[near,:3,3]-pose[:3,3])@pose[:3,:3]
    para=(uv[:,:,1]-uv[:,:,0]).div(8.).asinh()*ok.all(-2)[...,None]
    return torch.cat([item.transpose(2,3).flatten(-2),para,
                  (baseline*4.).asinh()[None,None].expand_as(rays[:,:,0])],-1)


def observe(d,rgb,ev,k,T,Q,omit=True,number=COUNT):
    poses=d.new_tensor(T)
    novel=d.new_tensor(Q)
    assert not omit or len(poses)==len(novel)
    ids,p,near=assemble(d,rgb,k,poses,novel,omit,number)
    if omit:
        assert not torch.any(near==torch.arange(len(near),device=d.device)[:,None])
    views=torch.stack([samples(d,rgb,ev,k,poses,novel[i],near[i],ids[i],p[i])for i in range(len(ids))])
    assert views.shape==(*ids.shape,VIEWS,59)and torch.isfinite(views).all()
    return dict(px=ids.int(),levels=p,views=views)

def optics(g,meta,px,targets,h,w,cap=160,*,addresses=False):
    """Top optical columns by total absorption. Linearize with projected support fixed."""
    from .v7_virtual_fit import capture
    batch,patches,count=px.shape
    assert targets.shape==(*px.shape,2)
    loc=px.long()+torch.arange(batch,device=g.device)[:,None,None]*h*w
    tape,limits=capture(g,meta,loc,cap)
    keep=limits<=cap
    ids,alpha,z=tape.unbind(-1)
    trans=(1.-alpha.clamp_max(.999)).cumprod(-1)
    begin=torch.cat([torch.ones_like(trans[...,:1]),trans[...,:-1]],-1)
    active=trans>1.e-4
    part=begin*alpha.clamp_max(.999)*active
    moment=(z*part).cumsum(-1)
    total=part.sum(-1).clamp(0.,1.)
    alive=1.-total
    raw=moment[...,-1]
    avg=raw/total.clamp_min(.05)
    cone=alpha*(alpha<.999)*active
    a=cone*alive[...,None]/(1.-alpha).clamp_min(.001)
    residual=raw[...,None]-moment
    dz=(cone*(begin*z-residual/(1.-alpha).clamp_min(.001))-a*avg[...,None])/total[...,None].clamp_min(.05)
    mass=g.new_zeros(batch*patches,len(g))
    ids=ids.long()
    mass.scatter_add_(1,ids.reshape(len(mass),-1),((part+.25*dz.abs())*keep[...,None]).reshape(len(mass),-1))
    chosen=mass.topk(ATOMS,1).indices.view(batch,patches,ATOMS)
    columns=[]
    for j in range(ATOMS):
        known=(ids==chosen[:,:,None,j,None])&keep[...,None]
        columns.append(torch.stack([(dz*known).sum(-1),(a*known).sum(-1)],-1))
    old=torch.stack(columns,-1)
    newborn=[]
    for target in targets.unbind(-1):
        front=z<target[...,None]
        depth0=(part*front*z).sum(-1)
        arrival=1.-(part*front).sum(-1)
        change=(target*arrival-(raw-depth0)-alive*avg)/total.clamp_min(.08)
        newborn.append(torch.stack([change,alive],-1)*(keep&(target>.25))[...,None])
    answer=old,torch.stack(newborn,-1),keep
    return (*answer,chosen)if addresses else answer


def registration(img,alpha,px,k):
    """Use local camera translation in cm and rotation in units of 5 mrad."""
    b,h,w=alpha.shape
    loc=px.long()+torch.arange(b,device=px.device)[:,None,None]*h*w
    u=(px%w-k[2])/k[0]
    v=(px//w-k[3])/k[1]
    z=img[...,3].reshape(-1)[loc].clamp(.25,8.)
    ax=torch.stack([-1./z,u*0,u/z,u*v,-1.-u.square(),v],-1)*k[0]
    ay=torch.stack([v*0,-1./z,v/z,1.+v.square(),-u*v,-u],-1)*k[1]
    az=torch.stack([u*0,v*0,u*0-1.,-z*v,z*u,v*0],-1)
    def grad(flat,offset,allow):
        l=flat[(loc-offset).clamp_min(0)]
        r=flat[(loc+offset).clamp_max(flat.numel()-1)]
        return .5*(r-l)*allow
    out=[]
    for index,f in enumerate((img[...,3],alpha)):
        x=grad(f.reshape(-1),1,(px%w>0)&(px%w<w-1))
        y=grad(f.reshape(-1),w,(px>=w)&(px<w*(h-1)))
        change=(az if not index else 0.)-ax*x[...,None]-ay*y[...,None]
        out.append(change*img.new_tensor([.01,.01,.01,.005,.005,.005]))
    return torch.stack(out,-2)


def coefficients(g,k,T,size,px,p,*,addresses=False):
    from .v7_replenish import camera
    from .v7_observe import render
    h,w=size
    K,V=camera(k,T,g)
    result=[]
    for j in range(0,len(V),2):
        sl=slice(j,j+2)
        ids=px[sl]
        img,a,meta=render(g,V[sl],K,h,w)
        optical=optics(g,meta,ids,p[sl][...,[2,5]],h,w,addresses=addresses)
        J=registration(img,a[...,0],ids,k)
        idx=torch.arange(len(img),device=g.device)[:,None,None]
        visible=torch.cat([img.reshape(len(img),-1,4)[idx,ids],a.reshape(len(img),-1,1)[idx,ids]],-1)
        result.append((visible,J,*optical))
    keys=("render","camera","previous","insert","trust")
    return dict(zip((*keys,"addresses")if addresses else keys,
                (torch.cat(seq)for seq in zip(*result,strict=True)),strict=True))
