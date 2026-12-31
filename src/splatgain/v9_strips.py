"""Gather whole occlusion sections from writing RGB-D and test them under common source rotations."""
import math
import numpy as np
import torch

# Deliberately independent of either evaluation radius.
OFFSETS=(1,2,4,6,8)
DIRECTIONS=((1,0),(0,1),(1,1),(1,-1))
JITTER=((0,0),(-2,0),(2,0),(0,-2),(0,2),(-2,-2),(2,-2),(-2,2),(2,2))
LIMIT=384


def nominate(depth,rgb,cap=LIMIT):
    """One nearest-background bracket per pixel. Do not impute missing depth."""
    n,h,w=depth.shape
    if rgb.shape!=(*depth.shape,3) or depth.dtype!=torch.float32 or rgb.dtype!=torch.uint8:
        raise ValueError("unaligned source observations")
    q=max(2,round(w*8/640))
    offsets=sorted({max(1,round(t*w/640))for t in OFFSETS})
    if q*2>=min(h,w)or cap<1:
        raise ValueError("invalid search grid")
    generator=torch.Generator(device=depth.device).manual_seed(20270101)
    frames=[]
    h0,w0=h-2*q,w-2*q
    for first in range(0,n,6):
        a=depth[first:first+6]
        def read(x,y):
            return a[:,q+y:q+y+h0,q+x:q+x+w0]
        d=read(0,0)
        valid=(d>=.30)&(d<=8.)
        tol=(.026+.005*d.square()).clamp_max(.115)
        need=(.085+.006*d.square()).clamp_max(.21)
        best=torch.zeros_like(d)
        record=torch.zeros_like(d,dtype=torch.int32)
        for index,(dx,dy)in enumerate(DIRECTIONS):
            span=[]
            for sign in (-1,1):
                distance=torch.zeros_like(record)
                possible=valid
                for step in offsets:
                    z=read(step*dx*sign,step*dy*sign)
                    far=possible&(z<=8.)&(z>d+need)&(distance==0)
                    distance=torch.where(far,step,distance)
                    possible=possible&((z>=d-tol)|(z<.3)|(z>8.))
                span.append(distance)
            l,r=span
            length=math.sqrt(dx*dx+dy*dy)
            continuity=sum(((read(sign*dy,-sign*dx)-d).abs()<=tol).float()for sign in (-1,1))
            priority=(1.+continuity)/(1.+((l+r).float()-1.)*length)
            take=(l>0)&(r>0)&(priority>best)
            record=torch.where(take,index*256+l*16+r,record)
            best=torch.where(take,priority,best)
        # Cover the image before adding a second sample in the same local area.
        score=best*(.85+.3*torch.rand(best.shape,device=d.device,generator=generator))
        rank=score.flatten(1)
        width=min(rank.shape[1],cap*4)
        values,position=torch.topk(rank,width,dim=1)
        ix=record.flatten(1).gather(1,position)
        x=position%w0+q
        y=position//w0+q
        tile=max(2,w//100)
        cols=(w+tile-1)//tile
        rows=(h+tile-1)//tile
        cell=y//tile*cols+x//tile
        order=torch.arange(width,device=d.device)[None].expand_as(position)
        lead=torch.full((len(d),rows*cols),width,device=d.device,dtype=torch.long)
        lead.scatter_reduce_(1,cell,order,"amin")
        score=values*torch.where(lead.gather(1,cell)==order,10.,1.)
        _,chosen=score.topk(min(cap,width),dim=1)
        f,u=torch.where(values.gather(1,chosen)>0.)
        item=chosen[f,u]
        i=first+f
        frames.append(torch.stack((i,x[f,item],y[f,item],ix[f,item].long()),1))
    choices=torch.cat(frames)
    if not len(choices):
        raise ValueError("no measured cross section")
    camera,x,y,code=choices.unbind(1)
    angle=code//256
    step=code%256
    left,right=step//16,step%16
    directions=torch.tensor(DIRECTIONS,device=depth.device,dtype=torch.long)[angle]
    coords=torch.stack([x,y],1)
    uv=torch.stack((coords-directions*left[:,None],coords,coords+directions*right[:,None]),1)
    j=uv[...,1]*w+uv[...,0]
    z=depth[camera[:,None],uv[...,1],uv[...,0]]
    colors=rgb[camera[:,None],uv[...,1],uv[...,0]].float()/255.
    assert (z>=.30).all()and (z<=8.).all()and ((z[:,[0,2]]-z[:,1,None])>.08).all()
    return dict(camera=camera,uv=uv,z=z,color=colors,angle=angle,step=torch.stack((left,right),1),pixel=j)


def rotation(k,offsets=JITTER):
    """A single rigid camera rotation with the requested first-order shift at the principal point."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray([[-y/k[1],x/k[0],0.] for x,y in offsets])).as_matrix()


def local(p,k):
    fx,fy,cx,cy=k
    uv=p["uv"].float()
    xy=(uv-uv.new_tensor([cx,cy]))/uv.new_tensor([fx,fy])
    return torch.cat((xy,torch.ones_like(xy[:,:,:1])),2)*p["z"][...,None]


def other_views(t,labels,num=4):
    cost=torch.cdist(t[:,:3,3],t[:,:3,3])+1.4*(1.-t[:,:3,2]@t[:,:3,2].T)
    cost.fill_diagonal_(torch.inf)
    result=[]
    for j in (0,1):
        if int((labels==j).sum())<=num:
            raise ValueError("not enough independent source exposures")
        result.append(cost.masked_fill(labels[None]!=j,torch.inf).argsort(dim=1,stable=True)[:,:num])
    ids=torch.cat(result,1)
    if (ids==torch.arange(len(t),device=t.device)[:,None]).any():
        raise ArithmeticError("a source cannot support itself")
    return ids


def witnesses(t,k,depth,labels,p,block=2048):
    """Reproject each proposed triplet into eight *other* cameras under nine shared pose hypotheses."""
    n,h,w=depth.shape
    assert n==len(t)==len(labels)
    near=other_views(t,labels)
    turns=t.new_tensor(rotation(k))
    coords=local(p,k)
    out=[]
    for i in range(0,len(coords),block):
        sel=slice(i,i+block)
        camera=p["camera"][sel]
        ids=near[camera]
        a=t[camera]
        b=t[ids]
        relative=b[:,:,:3,:3].transpose(-1,-2)@a[:,None,:3,:3]
        drift=(b[:,:,:3,:3].transpose(-1,-2)@(a[:,None,:3,3,None]-b[:,:,:3,3,None])).squeeze(-1)
        rotated=coords[sel,None]@turns.transpose(-1,-2)
        points=rotated[:,:,None]@relative[:,None].transpose(-1,-2)+drift[:,None,:,None]
        fx,fy,cx,cy=k
        z=points[...,2]
        u=(points[...,0]*fx/z.clamp_min(.10)+cx).round().long()
        v=(points[...,1]*fy/z.clamp_min(.10)+cy).round().long()
        valid=(z>=.3)&(z<=8.)&(u>=0)&(u<w)&(v>=0)&(v<h)
        pixel=v.clamp(0,h-1)*w+u.clamp(0,w-1)
        unique=(pixel[...,0]!=pixel[...,1])&(pixel[...,1]!=pixel[...,2])&(pixel[...,0]!=pixel[...,2])
        measured=depth.flatten(1)[ids[:,None,:,None],pixel]
        valid&=(measured>=.30)&(measured<=8.)
        tolerance=(.020+.004*z.square()).clamp_max(.10)
        distance=(measured-z)/tolerance
        support=torch.exp(-.5*distance.square())*valid
        # One likelihood for the whole bracket, conditional on the same projection.
        contrast=(measured[..., [0,2]]-measured[...,1,None]).amin(-1)
        peak=torch.sigmoid((contrast-.07)/.02)
        joint=support.prod(-1)*peak*unique
        central=support[...,1]
        free=valid[...,1]*(1.-central)*(measured[...,1]>z[...,1])
        occupied=valid[...,1]*(1.-central)*(measured[...,1]<z[...,1])
        parts=torch.stack([joint[:,:,:4].sum(-1),joint[:,:,4:].sum(-1),
                           central.sum(-1),free.sum(-1),occupied.sum(-1),
                           valid[...,1].sum(-1),valid.all(-1).sum(-1)],-1)
        out.append(parts)
    return torch.cat(out)


def assemble(p,t,k,ids,hypothesis,per_candidate=False):
    """Three anisotropic Gaussians per measured proposal. Rows are left, centre, right."""
    from scipy.spatial.transform import Rotation
    length=len(ids)
    if not length:
        raise ValueError("empty proposal set")
    cam=p["camera"][ids]
    angle=p["angle"][ids]
    z=p["z"][ids]
    directions=t.new_tensor(DIRECTIONS)[angle]
    left,right=p["step"][ids].float().unbind(1)
    norm=directions.norm(dim=1)
    # Place the foreground at the midpoint of the two half-pixel crossing intervals.
    centres=p["uv"][ids].float()
    centres[:,1]+=.5*(right-left)[:,None]*directions
    xy=(centres-centres.new_tensor(k[2:]))/centres.new_tensor(k[:2])
    v=torch.cat([xy,torch.ones_like(xy[...,0,None])],-1)*z[...,None]
    rotations=hypothesis[ids] if per_candidate else hypothesis[cam]
    rot=t[cam,:3,:3]@t.new_tensor(rotation(k))[rotations]
    X=v@rot.transpose(-1,-2)+t[cam,:3,3,None].transpose(1,2)
    yaw=torch.atan2(directions[:,1],directions[:,0])
    q=t.new_tensor(Rotation.from_matrix(rot.cpu().numpy()).as_quat()[:,[3,0,1,2]])
    a,b,c,d=q.unbind(1)
    u,m=torch.cos(yaw*.5),torch.sin(yaw*.5)
    orient=torch.stack([a*u-d*m,b*u+c*m,c*u-b*m,d*u+a*m],-1)
    g=t.new_zeros((length,3,14))
    g[:,:,:3]=X
    g[:,:,3:7]=orient[:,None]
    pixel=z/math.sqrt(k[0]*k[1])
    alpha=.89
    width=.5*(right+left-1)*norm
    spread=((width.square()/(2.*math.log(2.*alpha))-.09).clamp_min(.16)).sqrt()
    g[:,:,7]=pixel*1.45
    g[:,:,8]=pixel*2.10
    g[:,:,9]=pixel*.16
    g[:,1,7]=pixel[:,1]*spread
    g[:,1,8]=pixel[:,1]*2.25
    g[:,:,10]=alpha
    g[:,:,11:]=p["color"][ids]
    return g

def evidence(stats):
    """Positive measurements from each writing set, penalized by likely free space."""
    first,second,centre,free,_,_,_=stats.unbind(-1)
    complete=first+second
    # One high score needs repeated support, a reliable centre and few contradicted sights.
    support=(.25+complete)/(1.+free)
    ratio=(1.+centre)/(2.+centre+free)
    return torch.log(support)+torch.log(ratio)


def marginal(stats,p,k,width,height,cameras):
    """One pose per source, with an action marginal for every measured proposal.

    Each 32x32 image tile contributes at most one average log factor. Subtract
    that tile's contribution before testing its own proposals.
    """
    score=evidence(stats)
    pitch=32 if width==640 else 8
    cols=(width+pitch-1)//pitch
    rows=(height+pitch-1)//pitch
    uv=p["uv"][:,1]
    tile=(uv[:,1]//pitch)*cols+uv[:,0]//pitch
    camera=p["camera"]
    ident=camera*rows*cols+tile
    terms=torch.nn.functional.softplus(score)-math.log(2.)
    table=terms.new_zeros((cameras*rows*cols,len(JITTER))).index_add_(0,ident,terms)
    total=torch.bincount(ident,minlength=len(table))[:,None]
    table=table/total.clamp_min(1)
    costs=table.reshape(cameras,rows*cols,-1).sum(1)
    prior=-.5*score.new_tensor(JITTER).square().sum(1)/1.5**2
    full=costs+prior
    cavity=(full[camera]-table[ident]).softmax(-1)
    trust=(cavity*score.sigmoid()).sum(-1)
    return trust,full.argmax(1),cavity


def unique_order(p,t,k,scores):
    """Limit repeated copies of the same centre before occupying another measured cell."""
    camera=p["camera"]
    xyz=(t[camera,:3,:3]@local(p,k)[:,1,:,None]).squeeze(-1)+t[camera,:3,3]
    ix=torch.floor(xyz/.01).long()
    if ix.abs().max()>=2**19:
        raise ValueError("outside the registered coordinate range")
    key=(ix[:,0]+2**19)*2**40+(ix[:,1]+2**19)*2**20+ix[:,2]+2**19
    _,inverse=key.unique(return_inverse=True)
    order=scores.argsort(descending=True,stable=True)
    pos=torch.arange(len(scores),device=scores.device)
    first=torch.full_like(pos,len(scores)).scatter_reduce_(0,inverse[order],pos,"amin")
    retain=first[inverse[order]]==pos
    return torch.cat((order[retain],order[~retain]))


def ranks(p,stats,t,k,h,w):
    trust,correction,cavity=marginal(stats,p,k,w,h,len(t))
    score=evidence(stats)
    central=(1.+stats[:,0,2])/(2.+stats[:,0,2]+stats[:,0,3])
    # None of these rankings consults an evaluation image or location.
    methods={"centre":central,"fixed":score[:,0].sigmoid(),"individual":score.amax(1).sigmoid(),
             "shared":trust,"displaced":trust.roll(len(trust)//2)}
    orders={key:unique_order(p,t,k,value)for key,value in methods.items()}
    return orders,correction,score.argmax(1),trust,cavity
